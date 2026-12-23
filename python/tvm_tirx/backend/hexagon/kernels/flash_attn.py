# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""Flash attention on HMX (``HTP_OP_FLASH_ATTN_EXT``, the HMX path of ``flash-attn-ops.c``).

``O = softmax(scale * Q K^T + mask) V`` for every head, with f32 ``Q`` / ``O``
and f16 ``K`` / ``V`` / ``mask`` rows, as ggml stores them.  ``heads`` query
heads share ``kv_heads`` K / V heads (GQA: query head ``h`` reads KV head
``h // G``, ``G = heads // kv_heads``), and the ``G`` query heads of one KV
head go through the kernel together, as llama.cpp's HMX path does: their rows
are stacked, head after head, into one query block, so each K / V block is
moved and turned into tiles once for all ``G`` heads, and a decode step
(one query) fills ``G`` rows of a tile instead of one.  A mask of one head
serves every head (ggml's ``mask->ne[2] == 1``); with a mask per head the
heads go one at a time.

The stacked rows go in blocks of whole 32-row tiles (the last tile
zero-padded), as many as fit VTCM (:func:`layout`, llama.cpp's ``Br`` of
``hmx_fa_find_chunk_size``, ``G * Br`` rows); all of ``K`` and ``V`` stream
under each block, ``bc`` rows at a time, and each KV block is a three-stage
task of one shared ``hxl.stream``.  Worker 0 drives HMX
and the DMA, the team of HVX threads shares each stage:

0. K rows -> transposed fp16 tiles; then worker 0 starts HMX job QK,
   ``S = Q K^T`` (the softmax scale rides in the HMX column scales);
1. worker 0 pops QK; online softmax on HVX straight from the S tiles, a row
   pair per vector (new running max ``m``, ``P = exp(S - m)``, running sum
   ``l``, and each row's rescale ``alpha``); P tiles; V rows -> tiles; then
   worker 0 starts HMX job PV: ``P V``;
2. worker 0 pops PV; ``o = alpha * o + P V`` on HVX in f32.

Rows of at most ``ROW_TILES_IN_REGISTERS`` column tiles (``bc = 64``) go
through the softmax in f32, held in registers.  Longer rows take llama.cpp's
fp16 softmax: S in log2 units (the column scales carry log2 e), two passes
over each row pair's columns, 64 scores a vector, ``P = 2**(S - m)`` in fixed
point (:func:`hi.exp2_neg_f16`), reusing ``sp_tiles`` (3 stages instead of
separate double-buffered S and P tiles) via a tiny per-worker one-row-pair
staging buffer ``s_row`` so Pass 1 and Pass 2 keep disjoint load/store buffers
for LLVM software pipelining, with ``m`` / ``l`` / ``alpha`` stored flat at 4
bytes per row, row pairs split evenly across workers (``hi.split``) and
updated in 32-row batches (one ``exp_f32`` per 32 rows), plus early DMA slot
release for K, V and mask; see ``softmax_streamed``.

Stage ``k`` of block ``t`` runs in iteration ``t + k``, so HMX computes QK of
block ``t + 1`` while HVX runs the softmax of block ``t``, and PV of block ``t``
while HVX accumulates block ``t - 1`` and transposes ``K`` of block ``t + 2``.
The team meets at one barrier per stage (three per KV block); llama.cpp
fork-joins the HVX threads around the same steps (``fa_phase_k_interleave``,
``fa_phase_softmax_and_build_d``, ``fa_phase_v_interleave``).  The stream
drains at the end of a query block; the next block's ``Q`` rows land in the
f32 accumulator ``o`` on their way to fp16 tiles, so no other buffer holds
them.

Any head size and any number of keys: the head sizes are padded to a
multiple of 64 with zero columns of Q, K and V (llama.cpp's ``DK_pad``), and
keys that fill no whole KV block go in one last, short block, traced as a
second stream whose scores past the keys are clamped to "minus infinity".  K
and V may have different head sizes (``dv``, DeepSeek's MLA: 576 and 512).

K and V may also be stored as ggml stores a KV cache: ``bf16``, ``f8_e4m3``
or rows of ``q8_0`` / ``q4_0`` blocks.  Their rows then move as they are and
a fourth stage goes in front: the team converts the block's K and V rows to
fp16 rows (``hi.f16_from_bf16``, ``hi.f16_from_f8_e4m3``,
``hi.f16_from_quant_row``), which the stages above read one and two
iterations later.  llama.cpp has an int8 HMX path for q8_0 instead (W8A8).

llama.cpp keeps ``O`` in fp16 tiles and folds the rescale into the PV job (a
diagonal tile times ``O``, ``hmx_fa_o_update_tile``); here ``O`` stays in f32
on HVX, so both jobs are plain ``hmx_push`` and any number of query row tiles
works.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import dataclasses
import functools
import math

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon import hmx, quant
from tvm_tirx.backend.hexagon.kernels import blocking
from tvm_tirx.backend.hexagon.lite import idioms as hi
from tvm_tirx.ir import IntImm, prim

TILE = 32
#: The running max starts here and keys past the last one score this: "minus
#: infinity" that stays finite through qf32 arithmetic.  The mask's -inf becomes
#: -65504, the lowest finite half, before it is widened (as in llama.cpp), so a
#: masked key scores about -65504 (in the fp16 softmax exactly ``LOWEST_F16``).
#: A row whose first blocks are all masked collects junk that the first real
#: block's ``alpha = exp(m_old - m_new) = 0`` wipes out.
NEG_BIG = -1.0e30


#: Ring depth of the KV stream: a block keeps its slots for three stages, and one
#: more slot lets the next block's DMA run under the iteration before it.  K and V
#: that need converting take a fourth stage, so one more slot.
DEPTH = 4

#: A row of S of at most this many column tiles (``bc / 32``) stays in HVX
#: registers through an f32 softmax: the code that ran on the device at ``bc = 64``.
#: A longer row streams over its columns in fp16 (``softmax_streamed``), so the
#: registers it takes do not grow with ``bc``.  Held whole, rows of ``bc = 512``
#: spilled about 160 qf32 vectors, which LLVM 23 spills raw (see
#: ``codegen_hexagon.cc``); ``test_qf_spills.py`` checks that streamed rows spill none.
ROW_TILES_IN_REGISTERS = 2

#: With ``unroll=False``: a loop that LLVM neither unrolls nor software pipelines,
#: so its steps do not overlap.
ONE_STEP = {"codegen.disable_software_pipelining": True}

#: Annotations of the streamed softmax's two column loops (``unroll=False`` as well, so
#: LLVM does not unroll them).  None: LLVM software-pipelines them, the steps overlap.
#: On v79 at P4, ``bc = 512``, that is 8 + 17 packets per 128 scores (pass 1 + pass 2)
#: instead of 11 + 30 one step at a time (``ONE_STEP``); the f32 softmax took 22 + 174.
#: No qf value spills (``test_qf_spills.py``).
STREAM_STEPS: dict = {}

#: The streamed softmax computes ``2**x`` (:func:`hi.exp2_neg_f16`): the QK scales
#: carry log2 e, the mask is multiplied by it, and ``alpha = 2**(m_old - m_new)`` is
#: ``exp((m_old - m_new) ln 2)``.
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
#: f16 scores of masked keys and of keys past the last one: the lowest finite half,
#: so that ``x - m`` and the running max stay finite (llama.cpp's ``v_neg_inf``).
LOWEST_F16 = -65504.0
#: A mask value at or below this masks its key in the streamed softmax (llama.cpp's
#: ``v_threshold``); ``exp(-16)`` is 1e-7 of the row's largest weight.
MASKED_F16 = -16.0

#: Streamed rows with a mask skip the work of 32 x 32 blocks that the mask covers whole
#: (llama.cpp's ``tile_cmask``): stage 0 scans each KV block's mask into flags per row
#: tile and 32-key column tile (``scan_mask``); HMX leaves the blocks out of ``S = Q K^T``
#: and of ``P V`` (``hmx_push_masked``).  The softmax still walks every 64-key chunk
#: with a key: any branch around its column loops (a range per row tile, or skipping
#: a row tile with none) makes LLVM spill exp2's constants in Pass 2 (P4, ``bc = 2048``:
#: 16 or 17 packets per 128 scores, not 14).  With G > 1 heads it needs
#: ``INTERLEAVE_HEADS``.  False: every block, as before (for a device A/B run).
SKIP_MASKED_TILES = True
#: Streamed rows of G > 1 query heads stack token-major, as llama.cpp's do: row
#: ``i * G + g`` is position ``i`` of head ``g``.  A 32-row tile then holds 32 / G positions,
#: so more of its 32 x 32 blocks are masked whole (``SKIP_MASKED_TILES``), and with an even
#: G both rows of a tile row pair are one position: Pass 1 loads its mask row once.
#: False: head after head (row ``g * npos + i``), as before.
INTERLEAVE_HEADS = True
#: Chunk maxima one pass of ``scan_mask`` keeps in registers (64 keys a vector).
SCAN_CHUNKS = 4
#: Maximum query blocks tracked in the per-worker ``kb_span`` cache (``mask_heads == 1``
#: across multiple head groups); blocks past this fall back to scanning all KV blocks.
MAX_SPAN_QBLOCKS = 256
#: When it skips blocks, ``prepare_mask`` (parallel over query positions when fused, or
#: inline in ``scan_mask`` when ``G`` divides 32) writes each active mask chunk back ready
#: to add: ``mask * log2 e``, or ``PREPARED_MASKED_F16`` for a masked key, and with an even
#: ``G`` its halves interleaved (``vshuff``), so that ``vshuffe`` / ``vshuffo`` of one
#: vector give the mask of both rows of a tile row pair.  Pass 1 then only adds it: no
#: multiply, compare or mux per row pair, once a position instead of ``G`` times (P1,
#: ``bc = 1024``: 5 packets per 128 scores instead of 7).  False: Pass 1 masks raw rows.
PREPARE_MASK = True
#: A masked key in a prepared mask: finite after a score is added (``LOWEST_F16`` would
#: round to -inf for a negative score, and qf16 has no infinity), and far enough down
#: that ``2**(x - m)`` is 0 next to any key the row keeps.
PREPARED_MASKED_F16 = -32768.0
#: Fuse ``O = diag(alpha) * O + P * V`` into the PV HMX job on streamed rows (``bc >= 128``),
#: keeping ``O`` in fp16 HMX tiles (llama.cpp's ``hmx_fa_o_update_tile``).  Eliminates Stage 2
#: HVX ``accumulate`` (3-stage -> 2-stage pipeline, 1/3 fewer barriers), drops ``pv_tiles`` and
#: ``alpha``, and shrinks ``sp_tiles`` from 3 stages to 2.  False: keep 3-stage f32 ``o_acc``.
FUSE_HMX_O = True

#: How K and V may be stored.
KV_TYPES = ("f16", "bf16", "f8_e4m3", "q8_0", "q4_0")


#: How Q and K / V sit in DDR (``Out`` is always ``nq x heads x dv``, ggml's dst).
#: ``head_major``: ``heads x nq x d`` (test-backend-ops' default, contiguous
#: tensors); ``token_major``: ``nq x heads x d`` (llama.cpp's graphs: Q is a
#: permuted view of ``d x heads x tokens``, K / V views of the KV cache).
QKV_LAYOUTS = ("head_major", "token_major")


@dataclasses.dataclass(frozen=True)
class Layout:
    """How :func:`make_kernel` cuts the query rows to fit VTCM."""

    #: Row tiles (32 rows each) resident in VTCM at a time.
    m_tiles: int
    #: Query blocks per group of heads: ``K`` and ``V`` stream this many times.
    blocks: int
    #: VTCM bytes of the kernel.
    vtcm: int
    #: Query positions per block; each fills ``group`` stacked rows.
    q_rows: int = 0
    #: Query heads per group (they share a KV head and go through together).
    group: int = 1


def group_size(heads: int, kv_heads: int, mask_heads: int = 1) -> int:
    """The query heads that go through the kernel together: the ``G`` heads of a
    KV head, or one at a time when each head has its own mask."""
    if heads < 1 or kv_heads < 1 or heads % kv_heads:
        raise ValueError(f"{heads} query heads cannot share {kv_heads} KV heads evenly")
    if mask_heads not in (1, heads):
        raise ValueError(f"mask_heads={mask_heads}: a mask is for one head or for all {heads}")
    return heads // kv_heads if mask_heads == 1 else 1


def padded(d: int) -> int:
    """The head size the kernel computes with: ``d`` rounded up to 64."""
    return -(-d // 64) * 64


@dataclasses.dataclass(frozen=True)
class KvRow:
    """How a K or V row of one storage type sits in DDR and in its VTCM slot."""

    #: Element type in DDR and in the slot.
    dtype: str
    #: Elements per row in DDR.
    width: int
    #: Elements from one row of the slot to the next.
    pitch: int


def kv_row(kv_type: str, d: int) -> KvRow:
    """A row of ``d`` values stored as ``kv_type`` (``KV_TYPES``)."""
    if kv_type not in KV_TYPES:
        raise ValueError(f"unknown K/V type {kv_type!r}; expected one of {KV_TYPES}")
    dp = padded(d)
    if kv_type == "f16":
        return KvRow("float16", d, dp)
    if kv_type == "bf16":
        return KvRow("uint16", d, dp)
    if kv_type == "f8_e4m3":
        return KvRow("uint8", d, -(-dp // 128) * 128)
    if d % 32:
        raise ValueError(f"head size {d}: {kv_type} rows are blocks of 32 values")
    width = d // 32 * hi.QUANT_BLOCK_HALFWORDS[kv_type]
    return KvRow("uint16", width, -(-(width + 64) // 64) * 64)  # room for the unaligned loads


def interleaves_heads(bc: int, group: int) -> bool:
    """Whether the stacked rows of ``group`` heads go token-major (``INTERLEAVE_HEADS``)."""
    return bc // TILE > ROW_TILES_IN_REGISTERS and group > 1 and INTERLEAVE_HEADS


def skips_masked_tiles(bc: int, mask: bool, group: int) -> bool:
    """Whether the kernel skips fully masked 32 x 32 blocks (``SKIP_MASKED_TILES``)."""
    streamed = bc // TILE > ROW_TILES_IN_REGISTERS
    return streamed and mask and SKIP_MASKED_TILES and (group == 1 or interleaves_heads(bc, group))


def prepares_mask(bc: int, mask: bool, group: int) -> bool:
    """Whether active mask chunks are written back ready to add (``PREPARE_MASK``)."""
    return (
        skips_masked_tiles(bc, mask, group) and (FUSE_HMX_O or TILE % group == 0) and PREPARE_MASK
    )


def _sizes(
    mct: int,
    dk: int,
    dv: int,
    bc: int,
    mask: bool,
    kv_type: str,
    q_rows: int | None = None,
    workers: int = 6,
    skip: bool = False,
) -> dict[str, int]:
    """The VTCM buffers of :func:`make_kernel`, in bytes, by name."""
    dkp, dvp = padded(dk), padded(dv)
    rows, dkt, dvt, ct = mct * TILE, dkp // TILE, dvp // TILE, bc // TILE
    converted = kv_type != "f16"
    streamed = ct > ROW_TILES_IN_REGISTERS
    fused = streamed and FUSE_HMX_O
    depth = DEPTH + converted
    k_depth = 2 if streamed else depth
    v_depth = (2 if converted else 3) if streamed else depth
    mask_depth = (4 if converted else 3) if streamed else depth
    state_shape = (rows,) if streamed else (rows, 32)
    k_row, v_row = kv_row(kv_type, dk), kv_row(kv_type, dv)
    sizes = {
        "o_acc": hxl.vtcm_bytes((rows, max(dkp, dvp)), "float32"),
        "q_tiles": hxl.hmx_tiles_bytes(mct * dkt),
        "qk_scales": hxl.vtcm_bytes((128,), "float16", align=256),
        "pv_scales": hxl.vtcm_bytes((128,), "float16", align=256),
        "m_run": hxl.vtcm_bytes(state_shape, "float32"),
        "l_run": hxl.vtcm_bytes(state_shape, "float32"),
        "k": hxl.vtcm_bytes((bc, k_row.width), k_row.dtype, stages=k_depth, pitch=k_row.pitch),
        "v": hxl.vtcm_bytes((bc, v_row.width), v_row.dtype, stages=v_depth, pitch=v_row.pitch),
        "k_tiles": hxl.hmx_tiles_bytes(ct * dkt, stages=2),
        "v_tiles": hxl.hmx_tiles_bytes(dvt * ct, stages=2),
    }
    if fused:
        sizes["o_tiles"] = hxl.hmx_tiles_bytes(mct * dvt)
        sizes["d_tiles"] = hxl.hmx_tiles_bytes(mct, stages=2)
    else:
        sizes["alpha"] = hxl.vtcm_bytes(state_shape, "float32", stages=2)
        sizes["pv_tiles"] = hxl.hmx_tiles_bytes(mct * dvt, stages=2)
    if streamed:
        sizes["sp_tiles"] = hxl.hmx_tiles_bytes(mct * ct, stages=2 if fused else 3)
        sizes["s_row"] = workers * hxl.vtcm_bytes((ct, 64), "float16")
        sizes["w_mnew"] = workers * hxl.vtcm_bytes((32,), "float32")
        sizes["w_sums"] = workers * hxl.vtcm_bytes((32,), "float32")
        if not fused:
            sizes["w_alpha"] = workers * hxl.vtcm_bytes((32,), "float32")
        sizes["w_tmp"] = workers * hxl.vtcm_bytes((32,), "float32")
    else:
        sizes["s_tiles"] = hxl.hmx_tiles_bytes(mct * ct, stages=2)
        sizes["p_tiles"] = hxl.hmx_tiles_bytes(mct * ct, stages=2)
    if converted:
        sizes["k16"] = hxl.vtcm_bytes((bc, dkp), "float16", stages=2)
        sizes["v16"] = hxl.vtcm_bytes((bc, dvp), "float16", stages=3)
    if mask:
        mask_rows = rows if q_rows is None else q_rows
        sizes["mask"] = hxl.vtcm_bytes((mask_rows, bc), "float16", stages=mask_depth)
    if skip:
        sizes["tile_flags"] = hxl.vtcm_bytes((2 * mct,), "uint32", stages=4 if fused else 3)
        if fused:
            sizes["block_state"] = hxl.vtcm_bytes((32,), "int32")
    return sizes


def layout(
    nq: int | None,
    nkv: int | None,
    d: int,
    *,
    dv: int | None = None,
    bc: int = 64,
    mask: bool = False,
    kv_type: str = "f16",
    m_block: int | None = None,
    workers: int = 6,
    budget: int | None = None,
    heads: int = 1,
    kv_heads: int | None = None,
    mask_heads: int = 1,
) -> Layout:
    """The query blocks :func:`make_kernel` uses for each group of heads.

    ``budget`` is the VTCM to plan with (default ``hxl.vtcm_budget()``).  The
    fewest query blocks win, with the positions spread evenly over them;
    ``m_block`` (query positions, a multiple of 32) fixes the block.  A block
    of ``q_rows`` positions holds ``group * q_rows`` stacked rows.  ``nq=None``
    plans a runtime-``nq`` kernel (``blocks=0``), picking the largest block (or
    largest worker-aligned tile count on streamed rows) that fits ``budget``.
    ``bc`` stays as given: llama.cpp also searches it (``Bc``), with a cost
    model.  When nothing fits, the smallest block comes back and tracing the
    kernel reports the buffers.
    """
    dv = d if dv is None else dv
    if bc < 64 or bc % 64:
        raise ValueError(f"bc={bc} (keys per KV block) must be a multiple of 64")
    if m_block is not None and (m_block < TILE or m_block % TILE):
        raise ValueError(f"m_block={m_block} must be whole 32-row tiles")
    kv_row(kv_type, d), kv_row(kv_type, dv)  # checks the type and the head sizes
    group = group_size(heads, heads if kv_heads is None else kv_heads, mask_heads)
    budget = hxl.vtcm_budget() if budget is None else budget

    streamed = bc // TILE > ROW_TILES_IN_REGISTERS
    skip = skips_masked_tiles(bc, mask, group)

    def plan(br):  # br query positions per block
        mct = -(-group * br // TILE)
        sizes = _sizes(mct, d, dv, bc, mask, kv_type, q_rows=br, workers=workers, skip=skip)
        blocks = 0 if nq is None else -(-nq // br)
        return Layout(mct, blocks, sum(sizes.values()), br, group)

    if nq is None:
        if m_block is not None:
            return plan(m_block)
        hi_br = 1
        while plan(hi_br).vtcm <= budget:
            hi_br *= 2
        most = blocking.largest(hi_br, lambda br: plan(br).vtcm <= budget)
        if not most:
            return plan(1)
        best = plan(most)
        # Prefer worker-aligned m_tiles when it keeps >= 90% of VTCM (eliminates partial
        # softmax tail batches on P2/P3 192/36 and P4 71/18); otherwise align to the
        # row-pair step (3 for 6 workers) so P1 stays at 216/27 instead of 192/24.
        m_step = workers // math.gcd(workers, TILE // 2)
        if streamed and workers > 1 and best.m_tiles >= m_step:
            m_w = (best.m_tiles // workers) * workers
            m_aligned = m_w if m_w * 10 >= best.m_tiles * 9 else (best.m_tiles // m_step) * m_step
            br_aligned = min(most, (m_aligned * TILE) // group)
            if br_aligned >= 1:
                cand = plan(br_aligned)
                if cand.vtcm <= budget:
                    best = cand
        return best

    if m_block is not None:
        return plan(min(nq, m_block))
    most = blocking.largest(nq, lambda br: plan(br).vtcm <= budget)  # grows with br
    if not most:
        return plan(1)
    base = plan(blocking.balanced(nq, most))
    if not streamed or most == nq:
        return base

    def score(p: Layout):
        full, tail = divmod(nq, p.q_rows)
        m_tail = -(-group * tail // TILE) if tail else 0
        waves = full * -(-p.m_tiles // workers) + (-(-m_tail // workers) if tail else 0)
        tiles = full * p.m_tiles + m_tail
        return (waves * p.blocks, tiles, p.blocks)

    best = base
    candidates = {base.m_tiles}
    if workers > 1 and base.m_tiles >= workers:
        candidates.add((base.m_tiles // workers) * workers)
        candidates.add(-(-base.m_tiles // workers) * workers)
    for m_try in sorted(candidates):
        br_try = min(nq, (m_try * TILE) // group)
        if br_try >= 1:
            cand = plan(br_try)
            if cand.vtcm <= budget and score(cand) < score(best):
                best = cand
    return best


def _to_f16_row(dst, src, kv_type: str, d: int):
    """One K or V row ``src`` stored as ``kv_type`` -> the fp16 row ``dst`` (padded width)."""
    dp = dst.width or padded(d)
    if kv_type == "bf16":
        for j in range(dp // 64):
            dst.vstore(64 * j, hi.f16_from_bf16(src.vload(64 * j)))
    elif kv_type == "f8_e4m3":
        for j in range(-(-dp // 128)):
            lo, hi_ = hi.f16_from_f8_e4m3(src.vload(128 * j))
            dst.vstore(128 * j, lo)
            if 128 * j + 64 < dp:
                dst.vstore(128 * j + 64, hi_)
    else:
        for j in range(dp // 64):
            dst.vstore(64 * j, hi.f16_from_quant_row(src, j, d // 32, kv_type))


def make_kernel(
    nq: int | None,
    nkv: int | None,
    d: int,
    *,
    scale: float,
    dv: int | None = None,
    bc: int = 64,
    mask: bool = False,
    kv_type: str = "f16",
    m_block: int | None = None,
    workers: int = 6,
    budget: int | None = None,
    heads: int = 1,
    kv_heads: int | None = None,
    mask_heads: int = 1,
    qkv: str = "head_major",
    kv_head_rows: int | None = None,
):
    """Attention of ``heads`` query heads over ``kv_heads`` K / V heads (default
    ``heads``; GQA when fewer): ``nkv`` keys of head size ``d`` (any), values
    of ``dv`` (default ``d``), K and V stored as ``kv_type``; ``bc`` a
    multiple of 64.  Pass ``nq=None`` and/or ``nkv=None`` to make those axes
    runtime ``PrimVar`` dimensions unpacked from the input ``DLTensor`` shapes
    (in ``head_major`` with ``nkv=None`` and ``kv_head_rows=None``, the KV head
    stride is also unpacked from ``K.shape[0] / kv_heads`` so one compiled
    kernel serves any prompt length, KV length, and KV cache view).

    With ``qkv="head_major"`` ``Q`` is ``(heads * nq) x d`` f32 (head after
    head) and ``K`` / ``V`` are ``(kv_heads * nkv) x`` :func:`kv_row` rows;
    with ``"token_major"`` ``Q`` is ``nq x (heads * d)`` and ``K`` / ``V``
    ``nkv x (kv_heads * row)`` (:data:`QKV_LAYOUTS`).  ``Out`` is
    ``nq x (heads * dv)`` f32 and ``Mask`` ``(mask_heads * nq) x nkv`` f16,
    ``mask_heads`` 1 (every head) or ``heads``.  K / V rows are f16, bf16
    (as ``uint16``), f8_e4m3 (as ``uint8``) or ggml's q8_0 / q4_0 blocks (as
    ``uint16``).  The query positions go in :func:`layout`'s blocks for
    ``budget`` bytes of VTCM, or in blocks of ``m_block`` (a multiple of 32).

    ``kv_head_rows`` (``head_major`` only, default ``nkv``) is how many rows one
    K / V head takes, from one head's first row to the next head's: a KV cache
    view holds more rows than ``nkv`` per head (test-backend-ops' ``kv_view``
    allocates ``2 * nkv``), and ``K`` / ``V`` are then
    ``(kv_heads * kv_head_rows) x`` :func:`kv_row` rows, of which each head
    reads its first ``nkv``.
    """
    dv = d if dv is None else dv
    kv_heads = heads if kv_heads is None else kv_heads
    if qkv not in QKV_LAYOUTS:
        raise ValueError(f"unknown qkv layout {qkv!r}; expected one of {QKV_LAYOUTS}")
    dynamic_nq = nq is None
    dynamic_nkv = nkv is None
    if not dynamic_nkv:
        kv_head_rows = nkv if kv_head_rows is None else kv_head_rows
        if kv_head_rows < nkv:
            raise ValueError(f"kv_head_rows={kv_head_rows} is fewer than the {nkv} keys of a head")
        if kv_head_rows != nkv and qkv != "head_major":
            raise ValueError("kv_head_rows applies to the head_major layout only")
    elif kv_head_rows is not None and qkv != "head_major":
        raise ValueError("kv_head_rows applies to the head_major layout only")
    plan = layout(
        nq,
        nkv,
        d,
        dv=dv,
        bc=bc,
        mask=mask,
        kv_type=kv_type,
        m_block=m_block,
        workers=workers,
        budget=budget,
        heads=heads,
        kv_heads=kv_heads,
        mask_heads=mask_heads,
    )
    dkp, dvp = padded(d), padded(dv)  # the head sizes of the buffers and the HMX jobs
    mct, dkt, dvt, ct = plan.m_tiles, dkp // TILE, dvp // TILE, bc // TILE
    rows = mct * TILE  # stacked query rows of a block, with the padding of its last tile
    br, group = plan.q_rows, plan.group  # query positions per block; heads stacked in it
    n_groups, per_kv = heads // group, (heads // kv_heads) // group
    converted = kv_type != "f16"
    depth = DEPTH + converted
    k_row, v_row = kv_row(kv_type, d), kv_row(kv_type, dv)
    width = max(dkp, dvp)  # o holds the Q rows first
    streamed = ct > ROW_TILES_IN_REGISTERS  # fp16 softmax, flat 4B/row state
    fused = streamed and FUSE_HMX_O  # HMX-fused O = D*O + P*V into fp16 o_tiles (2-stage)
    sp_stages = 2 if fused else 3
    tf_stages = 4 if fused else 3
    k_depth = 2 if streamed else depth
    v_depth = (2 if converted else 3) if streamed else depth
    mask_depth = (4 if converted else 3) if streamed else depth
    state_shape = (rows,) if streamed else (rows, 32)
    token_major = qkv == "token_major"
    interleave = interleaves_heads(bc, group)  # stacked row i * G + g: position i of head g
    skip = skips_masked_tiles(bc, mask, group)  # leave fully masked 32 x 32 blocks out
    block_skip = fused and skip  # skip QK, softmax, V-tiles and PV on 100%-masked KV blocks
    cache_span = block_skip and mask_heads == 1 and n_groups > 1
    prepare = prepares_mask(bc, mask, group)  # prepare active mask chunks ready to add
    shared = interleave and group % 2 == 0  # both rows of a tile row pair: one position

    nq_sym = hxl.dynamic("nq", "int32") if dynamic_nq else nq
    nkv_sym = hxl.dynamic("nkv", "int32") if dynamic_nkv else nkv
    if dynamic_nkv:
        if kv_head_rows is None:
            kvh_rows_sym = nkv_sym if token_major else hxl.dynamic("kv_head_rows", "int32")
        else:
            kvh_rows_sym = kv_head_rows
        n_blocks_static, kv_tail_static = None, None
    else:
        kvh_rows_sym = kv_head_rows
        n_blocks_static, kv_tail_static = divmod(nkv, bc)

    def head_rows(t, head_stride, h, r0, n, w):
        """Rows ``r0 .. r0 + n - 1`` of head ``h`` of ``t`` (``w`` elements a row).

        ``head_major``: head ``h`` starts at row ``h * head_stride`` (``nq`` for
        ``Q``, ``kv_head_rows`` for ``K`` / ``V``); ``token_major``: at column
        ``h * w`` of every row."""
        if token_major:
            return hxl.rows(t, r0, n, cols=(h * w, w))
        return hxl.rows(t, h * head_stride + r0, n)

    def kv_shape(n_heads, w):
        return (nkv_sym, n_heads * w) if token_major else (n_heads * kvh_rows_sym, w)

    @hxl.kernel()
    def flash_attn(
        Q: hxl.Tensor((nq_sym, heads * d) if token_major else (heads * nq_sym, d), "float32"),
        K: hxl.Tensor(kv_shape(kv_heads, k_row.width), k_row.dtype),
        V: hxl.Tensor(kv_shape(kv_heads, v_row.width), v_row.dtype),
        Mask: hxl.Tensor((mask_heads * nq_sym, nkv_sym), "float16"),
        Out: hxl.Tensor((nq_sym, heads * dv), "float32"),
    ):
        # Every buffer is shared by the team: allocated before the entry.  Per query
        # row (or packed 32 rows per vector when streamed): the f32 output (first
        # the f32 Q rows), running max, running sum and the rescale of the two KV
        # blocks in flight.
        o_acc = hxl.vtcm((rows, width), "float32", name="o_acc")
        q_tiles = hxl.hmx_tiles(mct * dkt, name="q_tiles")
        qk_scales = hxl.vtcm((128,), "float16", name="qk_scales", align=256)
        pv_scales = hxl.vtcm((128,), "float16", name="pv_scales", align=256)
        m_run = hxl.vtcm(state_shape, "float32", name="m_run")
        l_run = hxl.vtcm(state_shape, "float32", name="l_run")
        if fused:
            o_tiles = hxl.hmx_tiles(mct * dvt, name="o_tiles")
            d_tiles = hxl.hmx_tiles(mct, stages=2, name="d_tiles")
        else:
            alpha = hxl.vtcm(state_shape, "float32", stages=2, name="alpha")
        # DMA slots and per-block tiles (two blocks are in flight on HMX).
        k_slots = hxl.vtcm(
            (bc, k_row.width), k_row.dtype, stages=k_depth, pitch=k_row.pitch, name="k"
        )
        v_slots = hxl.vtcm(
            (bc, v_row.width), v_row.dtype, stages=v_depth, pitch=v_row.pitch, name="v"
        )
        if converted:  # fp16 rows: K read one iteration later, V two
            k16 = hxl.vtcm((bc, dkp), "float16", stages=2, name="k16")
            v16 = hxl.vtcm((bc, dvp), "float16", stages=3, name="v16")
        if mask:
            # Mask rows of the block's query positions, shared by its stacked heads.
            mask_slots = hxl.vtcm((br, bc), "float16", stages=mask_depth, name="mask")
        k_tiles = hxl.hmx_tiles(ct * dkt, stages=2, name="k_tiles")  # [kv tile][d tile]
        v_tiles = hxl.hmx_tiles(dvt * ct, stages=2, name="v_tiles")  # [d tile][kv tile]
        if streamed:
            sp_tiles = hxl.hmx_tiles(mct * ct, stages=sp_stages, name="sp_tiles")
        else:
            s_tiles = hxl.hmx_tiles(mct * ct, stages=2, name="s_tiles")
            p_tiles = hxl.hmx_tiles(mct * ct, stages=2, name="p_tiles")
        if not fused:
            pv_tiles = hxl.hmx_tiles(mct * dvt, stages=2, name="pv_tiles")
        if skip:
            # Per row tile of a KV block: one 64-bit bitmask (two little-endian uint32s)
            # whose bit k is set when 32-key column tile k holds a kept key (4 blocks deep
            # when fused so scan_mask(t+2) never overlaps PV(t-1), else 3).
            tile_flags = hxl.vtcm((2 * mct,), "uint32", stages=tf_stages, name="tile_flags")
            if block_skip:
                # 4-slot ring indexed by t % 4 (disjoint between Stage 0(i) and start_pv(i-2)):
                # [0..3]: kept_any; [4]: o_tiles initialized for this query block;
                # [8..11]: bt0; [12..15]: bt1; [16..19]: bc0; [20..23]: bc1.
                block_state = hxl.vtcm((32,), "int32", name="block_state")
        hxl.device_entry(workers=workers)
        if streamed:
            # Per-worker 1-row-pair staging buffer (disjoint TBAA from sp_tiles so LLVM
            # software-pipelines Pass 1 and Pass 2) plus 32-row batch scratch vectors.
            s_row = hxl.vtcm((ct, 64), "float16", name="s_row")
            w_mnew = hxl.vtcm((32,), "float32", name="w_mnew")
            w_sums = hxl.vtcm((32,), "float32", name="w_sums")
            if not fused:
                w_alpha = hxl.vtcm((32,), "float32", name="w_alpha")
            w_tmp = hxl.vtcm((32,), "float32", name="w_tmp")
        if block_skip:
            pv_in_flight = hxl.local((1,), "int32", name="pv_in_flight")
            span_tmp = hxl.local((5,), "int32", name="span_tmp")
        if cache_span:
            # Per-query-block active KV-block span learned on head group 0 (0 VTCM bytes):
            # bit 29: valid, bit 28: tail active, bits 14..27: kb1, bits 0..13: kb0.
            kb_span = hxl.local((MAX_SPAN_QBLOCKS,), "uint32", name="kb_span")
            span_first = hxl.local((1,), "int32", name="span_first")
            span_last = hxl.local((1,), "int32", name="span_last")
            span_tail = hxl.local((1,), "int32", name="span_tail")
            kb_first_v = hxl.local((1,), "int32", name="kb_first")
            kb_count_v = hxl.local((1,), "int32", name="kb_count")
            do_tail_v = hxl.local((1,), "int32", name="do_tail")
        zero, neg = hi.splat_f32(0.0), hi.splat_f32(NEG_BIG)
        n_blocks = hi.let(nkv_sym // bc, name="n_blocks") if dynamic_nkv else n_blocks_static
        kv_tail = hi.let(nkv_sym % bc, name="kv_tail") if dynamic_nkv else kv_tail_static
        if skip:
            # A masked S job leaves the tiles of masked blocks as they were, and the softmax
            # reads some of them (and masks every score): zeros until a job writes them.
            with hxl.parallel(sp_stages * mct * ct) as i:
                for v in range(TILE // 2):
                    sp_tiles[i // (mct * ct)].vstore(i % (mct * ct), 64 * v, hxl.hvx.V_vzero())

        with hxl.leader():
            # Rows that stream take S in log2 units (their softmax is 2**x).
            hi.hmx_scales(qk_scales, scale * LOG2E if streamed else scale)
            hi.hmx_scales(pv_scales)
            if block_skip:
                # Zero padding lanes of tile_flags once so start_qk can OR whole HVX vectors.
                n_flag_vecs = (2 * mct + 31) // 32
                with hxl.serial(tf_stages) as st:
                    for v in range(n_flag_vecs):
                        tile_flags[st].vstore(32 * v, hxl.hvx.V_vzero())

            # Slot columns that no DMA writes (head padding, room for unaligned
            # loads) and rows a short block leaves: zeros, once.
            def zero_kv_slots():
                if streamed:
                    with hxl.serial(k_depth) as st, hxl.serial(bc) as i:
                        hi.row_map(lambda: hxl.hvx.V_vzero(), k_slots[st][i], [], n=k_row.pitch)
                    with hxl.serial(v_depth) as st, hxl.serial(bc) as i:
                        hi.row_map(lambda: hxl.hvx.V_vzero(), v_slots[st][i], [], n=v_row.pitch)
                else:
                    with hxl.serial(depth) as st, hxl.serial(bc) as i:
                        hi.row_map(lambda: hxl.hvx.V_vzero(), k_slots[st][i], [], n=k_row.pitch)
                        hi.row_map(lambda: hxl.hvx.V_vzero(), v_slots[st][i], [], n=v_row.pitch)

            if converted or dkp > d or dvp > dv or (not dynamic_nkv and kv_tail):
                zero_kv_slots()
            elif dynamic_nkv:
                with hxl.if_(kv_tail > 0):
                    with hxl.then_():
                        zero_kv_slots()
            if mask:
                if dynamic_nkv:
                    with hxl.if_(n_blocks == 0):
                        with hxl.then_():
                            with hxl.serial(mask_depth) as st, hxl.serial(br) as i:
                                hi.row_map(lambda: hxl.hvx.V_vzero(), mask_slots[st][i], [], n=bc)
                elif kv_tail and not n_blocks:  # the short block's columns past the keys
                    with hxl.serial(mask_depth) as st, hxl.serial(br) as i:
                        hi.row_map(lambda: hxl.hvx.V_vzero(), mask_slots[st][i], [], n=bc)

        def block(qh0, kvh, row0, npos, group_idx):
            """Query positions ``row0 .. row0 + npos - 1`` of heads ``qh0 .. qh0 + group - 1``
            (stacked: row ``g * npos + i``, or ``i * group + g`` when ``interleave``, is
            position ``row0 + i`` of head ``qh0 + g``) against all of ``K`` and ``V`` of head
            ``kvh``."""
            is_static_npos = isinstance(npos, int)
            if is_static_npos:
                nrows = group * npos
                mt = -(-nrows // TILE)
            else:
                nrows = hi.let(group * npos, name="nrows")
                mt = hi.let((nrows + TILE - 1) // TILE, name="mt")

            def stacked(g, width):
                """The ``npos`` stacked rows of head ``qh0 + g`` in ``o``."""
                if interleave:
                    return hxl.rows(o_acc, g, npos, cols=(0, width), step=group)
                return hxl.rows(o_acc, g * npos, npos, cols=(0, width))

            def position(row):
                """The query position (from ``row0``) of stacked row ``row``.  Padding rows
                read some mask row: the last one when blocks are skipped, which the scan of
                their row tile covers."""
                full_rows = is_static_npos and npos == rows
                if not (skip or interleave):
                    return row if full_rows else row % npos
                if group > 1:
                    return hxl.min(row // group, npos - 1)
                return row if full_rows else hxl.min(row, npos - 1)

            with hxl.leader():  # Q: DDR -> f32 rows of o (zero padding rows and columns)
                if block_skip:
                    block_state.store(4, 0)  # o_tiles has no accumulated block yet
                if not is_static_npos or nrows < mt * TILE:
                    with hxl.serial(nrows, mt * TILE) as i:
                        hi.row_map(lambda: zero, o_acc[i], [], n=width)
                if dkp > d:  # the vectors that hold columns past d, before Q lands
                    with hxl.serial(nrows) as i, hxl.serial(d // TILE, dkt) as c:
                        o_acc.vstore(i, c * TILE, zero)
                if streamed:
                    if token_major and interleave and d == width:
                        hi.copy(
                            hxl.Rows(o_acc.tensor, (), 0, npos, 0, group * d, group * d),
                            hxl.rows(Q, row0, npos, cols=(qh0 * d, group * d)),
                        )
                    else:
                        hi.copy_all(
                            [
                                (stacked(g, d), head_rows(Q, nq_sym, qh0 + g, row0, npos, d))
                                for g in range(group)
                            ]
                        )
                else:
                    for g in range(group):
                        hi.copy(
                            hxl.rows(o_acc, g * npos, npos, cols=(0, d)),
                            head_rows(Q, nq_sym, qh0 + g, row0, npos, d),
                        )
            hxl.barrier()
            hi.tiles_from_rows(q_tiles, o_acc, mt, dkt, parallel=True)  # fp16 tiles [r][d]
            if streamed:
                # m_run / l_run are disjoint from q_tiles and o_acc, so they share this
                # parallel phase; o_acc is overwritten directly by the first KV block's
                # accumulate (t == 0, first == 0) instead of pre-zeroed.
                with hxl.parallel(mt) as r:  # flat per-row state: 32 rows per vector
                    m_run.vstore(TILE * r, neg)
                    l_run.vstore(TILE * r, zero)
            else:
                hxl.barrier()
                with hxl.parallel(mt * TILE) as i:  # the per-row state
                    m_run.vstore(i, 0, neg)
                    l_run.vstore(i, 0, zero)
                    hi.row_map(lambda: zero, o_acc[i], [], n=width)
            hxl.barrier()

            def kv_blocks(count, first, valid=None):
                """KV blocks ``first .. first + count - 1`` through the shared stream;
                ``valid`` keys in a short last block (its scores past them are
                clamped to "minus infinity")."""
                keys = bc if valid is None else valid

                def k_src(t):
                    return head_rows(K, kvh_rows_sym, kvh, (first + t) * bc, keys, k_row.width)

                def v_src(t):
                    return head_rows(V, kvh_rows_sym, kvh, (first + t) * bc, keys, v_row.width)

                if streamed:
                    loads = [
                        (k_slots, k_src, 0),
                        (v_slots, v_src, 0 if converted else 1),
                    ]
                    if mask:
                        mask_row0 = row0 if mask_heads == 1 else qh0 * nq_sym + row0
                        loads.append(
                            (
                                mask_slots,
                                lambda t: hxl.rows(
                                    Mask, mask_row0, npos, cols=((first + t) * bc, keys)
                                ),
                                2 if converted else 1,
                            )
                        )
                else:
                    loads = [(k_slots, k_src), (v_slots, v_src)]
                    if mask:
                        mask_row0 = row0 if mask_heads == 1 else qh0 * nq_sym + row0
                        loads.append(
                            (
                                mask_slots,
                                lambda t: hxl.rows(
                                    Mask, mask_row0, npos, cols=((first + t) * bc, keys)
                                ),
                            )
                        )

                def convert(t, ins, outs):  # stage 0 of converted K / V, the team
                    with hxl.parallel(2 * bc) as u, hxl.if_(u < bc):
                        with hxl.then_():
                            _to_f16_row(k16[t % 2][u], ins[0][u], kv_type, d)
                        with hxl.else_():
                            _to_f16_row(v16[t % 3][u - bc], ins[1][u - bc], kv_type, dv)

                def k_rows(t, ins):
                    return k16[t % 2] if converted else ins[0]

                def v_rows(t, ins):
                    return v16[t % 3] if converted else ins[1]

                def reduce_block_flags(t):
                    """OR ``tile_flags[t % tf_stages]`` across all ``mt`` row tiles in HVX
                    (4 ops) and compute ``(kept_any, bt0, bt1, bc0, bc1)`` using HVX
                    ``Vuw_vcl0_Vuw``: whether the KV block has any kept key, its active
                    32-key column-tile span ``[bt0, bt1)``, and its active 64-key chunk
                    span ``[bc0, bc1)``.

                    Results pass through per-worker ``span_tmp`` so ``StmtSimplify`` does
                    not substitute ``R_vextract_VR(acc, ...)`` back into downstream loops
                    or outlined ``prepare_mask`` helpers (which must stay scalar-only)."""
                    flags_buf = tile_flags[t % tf_stages]
                    n_flag_vecs = (2 * mct + 31) // 32
                    acc = None
                    for v in range(n_flag_vecs):
                        vec = flags_buf.vload(32 * v)
                        if not is_static_npos or 32 * (v + 1) > 2 * mt:
                            lanes = hi.leading_lanes(2 * mt - 32 * v, "uint32")
                            vec = hxl.hvx.V_vmux_QVV(lanes, vec, hxl.hvx.V_vzero())
                        acc = hi.let(vec if acc is None else hxl.hvx.V_vor_VV(acc, vec))
                    # Even lanes hold lo masks (tiles 0..31), odd lanes hi masks (32..63);
                    # stride-8..64 rotates reduce both halves independently in 4 ops.
                    for shift in (8, 16, 32, 64):
                        acc = hi.let(hxl.hvx.V_vor_VV(acc, hxl.hvx.V_vror_VR(acc, shift)))
                    # Leading-zero counts of x (MSB) and x & -x (LSB) per 32-bit word lane;
                    # vcl0(0) == 32 on HVX (no UB on zero, lowers on both LLVM and C).
                    neg_acc = hxl.hvx.Vw_vsub_VwVw(hxl.hvx.V_vzero(), acc)
                    acc_lsb = hxl.hvx.V_vand_VV(acc, neg_acc)
                    clz_hi = hi.let(hxl.hvx.Vuw_vcl0_Vuw(acc))
                    clz_lo = hi.let(hxl.hvx.Vuw_vcl0_Vuw(acc_lsb))
                    c_hi0 = hi.let(hxl.hvx.R_vextract_VR(clz_hi, 0), name="c_hi0")
                    c_lo0 = hi.let(hxl.hvx.R_vextract_VR(clz_lo, 0), name="c_lo0")
                    zero_i = IntImm("int32", 0)
                    one_i = IntImm("int32", 1)
                    if ct <= 32:
                        kept_any = c_hi0 < 32
                        bt0 = prim.if_then_else(kept_any, 31 - c_lo0, zero_i)
                        bt1 = prim.if_then_else(kept_any, 32 - c_hi0, zero_i)
                    else:
                        c_hi1 = hi.let(hxl.hvx.R_vextract_VR(clz_hi, 4), name="c_hi1")
                        c_lo1 = hi.let(hxl.hvx.R_vextract_VR(clz_lo, 4), name="c_lo1")
                        blo_nz = c_hi0 < 32
                        bhi_nz = c_hi1 < 32
                        kept_any = (c_hi0 + c_hi1) < 64
                        bhi_t0 = prim.if_then_else(bhi_nz, 63 - c_lo1, zero_i)
                        blo_t1 = prim.if_then_else(blo_nz, 32 - c_hi0, zero_i)
                        bt0 = prim.if_then_else(blo_nz, 31 - c_lo0, bhi_t0)
                        bt1 = prim.if_then_else(bhi_nz, 64 - c_hi1, blo_t1)
                    span_tmp.store(0, prim.if_then_else(kept_any, one_i, zero_i))
                    span_tmp.store(1, bt0)
                    span_tmp.store(2, bt1)
                    kept_s = hi.let(span_tmp.load(0), name="kept")
                    bt0_s = hi.let(span_tmp.load(1), name="bt0")
                    bt1_s = hi.let(span_tmp.load(2), name="bt1")
                    bc1_v = prim.if_then_else(kept_s != 0, ((bt1_s - 1) >> 1) + 1, zero_i)
                    span_tmp.store(3, bt0_s >> 1)
                    span_tmp.store(4, bc1_v)
                    bc0_s = hi.let(span_tmp.load(3), name="bc0")
                    bc1_s = hi.let(span_tmp.load(4), name="bc1")
                    return kept_s != 0, bt0_s, bt1_s, bc0_s, bc1_s

                def prepare_mask(mask_rows, c_begin, c_end):
                    """Prepare active mask chunks ``[c_begin, c_end)`` in place so Pass 1 of
                    ``softmax_streamed`` only adds them.  Parallel over query positions so each
                    position has one owning worker for any ``G`` (including ``G = 6``)."""
                    n_ch = hi.let(c_end - c_begin, name="prep_ch")
                    with hxl.parallel(npos, annotations={"codegen_c.outline": True}) as pos_:
                        with hxl.serial(n_ch, unroll=False) as k_ch:
                            h = hi.let(c_begin + k_ch, name="h")
                            m = hi.let(mask_rows.vload(pos_, 64 * h))
                            mask_rows.vstore(pos_, 64 * h, ready_to_add(m))

                def transpose_k(t, ins, outs):  # the team: mask scan, active K^T tiles & mask prep
                    if not block_skip:
                        hi.tiles_from_rows(
                            k_tiles[t % 2], k_rows(t, ins), ct, dkt, transpose=True, parallel=True
                        )
                        if skip:
                            scan_mask(t, ins[2])
                        return
                    scan_mask(t, ins[2])
                    hxl.barrier()
                    kept_any, bt0, bt1, bc0, bc1 = reduce_block_flags(t)
                    slot = t % 4
                    with hxl.leader():
                        with hxl.if_(kept_any):
                            with hxl.then_():
                                block_state.store(slot, 1)
                                block_state.store(8 + slot, bt0)
                                block_state.store(12 + slot, bt1)
                                block_state.store(16 + slot, bc0)
                                block_state.store(20 + slot, bc1)
                            with hxl.else_():
                                block_state.store(slot, 0)
                    if cache_span:
                        with hxl.if_(group_idx == 0):
                            with hxl.then_():
                                with hxl.if_(kept_any):
                                    with hxl.then_():
                                        if valid is None:
                                            kb_idx = hi.let(first + t, name="kb_idx")
                                            with hxl.if_(kb_idx < span_first.load(0)):
                                                with hxl.then_():
                                                    span_first.store(0, kb_idx)
                                            with hxl.if_(kb_idx + 1 > span_last.load(0)):
                                                with hxl.then_():
                                                    span_last.store(0, kb_idx + 1)
                                        else:
                                            span_tail.store(0, 1)
                    with hxl.if_(kept_any):
                        with hxl.then_():
                            hi.tiles_from_rows(
                                k_tiles[t % 2],
                                k_rows(t, ins),
                                bt1 - bt0,
                                dkt,
                                row_offset=bt0,
                                transpose=True,
                                parallel=True,
                            )
                            if prepare:
                                prepare_mask(ins[2], bc0, bc1)

                def scan_mask(t, mask_rows):
                    """For each row tile ``r`` of the block, which 32-key column tiles hold a key
                    that some row of the tile keeps (``mask > MASKED_F16``, the softmax's test):
                    one 64-bit bitmask stored as two little-endian ``uint32`` words at
                    ``tile_flags[t % tf_stages][2 * r]`` and ``[2 * r + 1]`` (bit ``k`` = column
                    tile ``k``).  llama.cpp's ``fa_scan_mask_strip_hvx``.

                    Uses a non-unrolled loop over 4-chunk strips (``SCAN_CHUNKS = 4``, 8 column
                    tiles / 256 keys per pass) when ``valid is None`` and ``ct % 8 == 0``, or a
                    1-chunk loop otherwise, keeping peak HVX registers well under 32 with zero
                    stack spills.  Pure read-only when ``block_skip`` (``prepare_mask`` runs
                    separately over active chunks only)."""
                    flags_out = tile_flags[t % tf_stages]
                    inline_prep = prepare and not block_skip
                    with hxl.parallel(mt, annotations={"codegen_c.outline": True}) as r:
                        lowest = hi.splat_f16(LOWEST_F16)
                        p0 = hi.let(TILE * r // group, name="p0")
                        p1 = hi.let(hxl.min((TILE * r + TILE - 1) // group, npos - 1), name="p1")
                        flag_lo = hxl.local((1,), "uint32", name="flag_lo")
                        flag_lo.store(0, hxl.cast(0, "uint32"))
                        if ct > 32:
                            flag_hi = hxl.local((1,), "uint32", name="flag_hi")
                            flag_hi.store(0, hxl.cast(0, "uint32"))
                        if valid is None and ct % (2 * SCAN_CHUNKS) == 0:
                            acc = hxl.local((64 * SCAN_CHUNKS,), "float16", name="acc")
                            byte_weights = hi.const_vec(
                                [1 << k for k in range(8)] + [0] * 56, "uint16"
                            )
                            with hxl.serial(ct // (2 * SCAN_CHUNKS), unroll=False) as g:
                                for k in range(SCAN_CHUNKS):
                                    acc.vstore(64 * k, lowest)
                                with hxl.serial(p0, p1 + 1, unroll=False) as pos_:
                                    for k in range(SCAN_CHUNKS):
                                        m = mask_rows.vload(pos_, 64 * (SCAN_CHUNKS * g + k))
                                        if inline_prep:
                                            m = hi.let(m)
                                            mask_rows.vstore(
                                                pos_, 64 * (SCAN_CHUNKS * g + k), ready_to_add(m)
                                            )
                                        acc.vstore(
                                            64 * k, hxl.hvx.Vhf_vmax_VhfVhf(acc.vload(64 * k), m)
                                        )
                                b01 = hxl.hvx.W_vdeal_VVR(acc.vload(64), acc.vload(0), -32)
                                v01 = hi.let(
                                    hxl.hvx.Vhf_vmax_VhfVhf(
                                        hxl.hvx.V_lo_W(b01), hxl.hvx.V_hi_W(b01)
                                    )
                                )
                                b23 = hxl.hvx.W_vdeal_VVR(acc.vload(192), acc.vload(128), -32)
                                v23 = hi.let(
                                    hxl.hvx.Vhf_vmax_VhfVhf(
                                        hxl.hvx.V_lo_W(b23), hxl.hvx.V_hi_W(b23)
                                    )
                                )
                                b03 = hxl.hvx.W_vdeal_VVR(v23, v01, -16)
                                vec = hi.let(
                                    hxl.hvx.Vhf_vmax_VhfVhf(
                                        hxl.hvx.V_lo_W(b03), hxl.hvx.V_hi_W(b03)
                                    )
                                )
                                for width in (8, 4, 2):
                                    both = hxl.hvx.W_vdeal_VVR(vec, vec, -width)
                                    vec = hi.let(
                                        hxl.hvx.Vhf_vmax_VhfVhf(
                                            hxl.hvx.V_lo_W(both), hxl.hvx.V_hi_W(both)
                                        )
                                    )
                                kept = hxl.hvx.Q_vcmp_gt_VhfVhf(vec, hi.splat_f16(MASKED_F16))
                                bits = hi.let(
                                    hxl.hvx.V_vmux_QVV(kept, byte_weights, hxl.hvx.V_vzero())
                                )
                                for shift in (2, 4, 8):
                                    bits = hi.let(
                                        hxl.hvx.V_vor_VV(bits, hxl.hvx.V_vror_VR(bits, shift))
                                    )
                                bm = hi.let(
                                    hxl.cast(hxl.hvx.R_vextract_VR(bits, 0), "uint32") & 0xFF,
                                    name="bm",
                                )
                                if ct <= 32:
                                    bit = bm << hxl.cast(8 * g, "uint32")
                                    flag_lo.store(0, flag_lo.load(0) | bit)
                                else:
                                    with hxl.if_(g < 4):
                                        with hxl.then_():
                                            bit = bm << hxl.cast(8 * g, "uint32")
                                            flag_lo.store(0, flag_lo.load(0) | bit)
                                        with hxl.else_():
                                            bit = bm << hxl.cast(8 * (g - 4), "uint32")
                                            flag_hi.store(0, flag_hi.load(0) | bit)
                        else:
                            if valid is None:
                                live_ch = ct // 2
                            elif isinstance(valid, int):
                                live_ch = -(-keys // 64)
                            else:
                                live_ch = hi.let((keys + 63) // 64, name="live_ch")
                            acc1 = hxl.local((64,), "float16", name="acc1")
                            pair_weights = hi.const_vec([1, 2] + [0] * 62, "uint16")
                            with hxl.serial(live_ch, unroll=False) as h:
                                acc1.vstore(0, lowest)
                                with hxl.serial(p0, p1 + 1, unroll=False) as pos_:
                                    m = mask_rows.vload(pos_, 64 * h)
                                    if inline_prep:
                                        m = hi.let(m)
                                        mask_rows.vstore(pos_, 64 * h, ready_to_add(m))
                                    acc1.vstore(0, hxl.hvx.Vhf_vmax_VhfVhf(acc1.vload(0), m))
                                vec = acc1.vload(0)
                                if valid is not None:
                                    lanes = hi.leading_lanes(keys - 64 * h, "float16")
                                    vec = hi.let(hxl.hvx.V_vmux_QVV(lanes, vec, lowest))
                                for width in (32, 16, 8, 4, 2):
                                    both = hxl.hvx.W_vdeal_VVR(vec, vec, -width)
                                    vec = hi.let(
                                        hxl.hvx.Vhf_vmax_VhfVhf(
                                            hxl.hvx.V_lo_W(both), hxl.hvx.V_hi_W(both)
                                        )
                                    )
                                kept = hxl.hvx.Q_vcmp_gt_VhfVhf(vec, hi.splat_f16(MASKED_F16))
                                bits = hi.let(
                                    hxl.hvx.V_vmux_QVV(kept, pair_weights, hxl.hvx.V_vzero())
                                )
                                bits = hi.let(hxl.hvx.V_vor_VV(bits, hxl.hvx.V_vror_VR(bits, 2)))
                                pb = hi.let(
                                    hxl.cast(hxl.hvx.R_vextract_VR(bits, 0), "uint32") & 0x3,
                                    name="pb",
                                )
                                if ct <= 32:
                                    bit = pb << hxl.cast(2 * h, "uint32")
                                    flag_lo.store(0, flag_lo.load(0) | bit)
                                else:
                                    with hxl.if_(h < 16):
                                        with hxl.then_():
                                            bit = pb << hxl.cast(2 * h, "uint32")
                                            flag_lo.store(0, flag_lo.load(0) | bit)
                                        with hxl.else_():
                                            bit = pb << hxl.cast(2 * (h - 16), "uint32")
                                            flag_hi.store(0, flag_hi.load(0) | bit)
                        flags_out.store(2 * r, flag_lo.load(0))
                        flags_out.store(
                            2 * r + 1, flag_hi.load(0) if ct > 32 else hxl.cast(0, "uint32")
                        )

                def ready_to_add(m):
                    """Mask vector ``m`` as Pass 1 adds it when ``prepare``: ``m * log2 e``
                    where ``m > MASKED_F16``, else ``PREPARED_MASKED_F16`` (the compare reads
                    the mask's bits, so whatever qf16 makes of a -inf is muxed away); halves
                    interleaved when the rows of a pair share it (:func:`pair_mask`)."""
                    keep = hxl.hvx.Q_vcmp_gt_VhfVhf(m, hi.splat_f16(MASKED_F16))
                    scaled = hxl.hvx.Vhf_equals_Vqf16(
                        hxl.hvx.Vqf16_vmpy_VhfVhf(m, hi.splat_f16(LOG2E))
                    )
                    ready = hxl.hvx.V_vmux_QVV(keep, scaled, hi.splat_f16(PREPARED_MASKED_F16))
                    return hxl.hvx.Vh_vshuff_Vh(ready) if shared else ready

                def pair_mask(mask_rows, pos, h):
                    """The mask of a tile row pair (positions ``pos``) over 64-key chunk
                    ``h``, laid out like the pair's vectors of column tiles ``2 h`` and
                    ``2 h + 1``: each key's mask for row ``2 p`` then for row ``2 p + 1``.

                    One mask row when they share it: ``vshuffe`` / ``vshuffo`` of the row
                    with its halves interleaved (``prepare_mask`` stored it so when it prepares
                    the mask) copy each key to both lanes.  Two rows: ``vshuff``."""
                    if shared:
                        m = mask_rows.vload(pos[0], 64 * h)
                        m = hi.let(m if prepare else hxl.hvx.Vh_vshuff_Vh(m))
                        return (
                            hi.let(hxl.hvx.Vh_vshuffe_VhVh(m, m)),
                            hi.let(hxl.hvx.Vh_vshuffo_VhVh(m, m)),
                        )
                    both = hi.let(
                        hxl.hvx.W_vshuff_VVR(
                            mask_rows.vload(pos[1], 64 * h), mask_rows.vload(pos[0], 64 * h), -2
                        )
                    )
                    return hxl.hvx.V_lo_W(both), hxl.hvx.V_hi_W(both)

                def start_qk(t, ins, outs):  # worker 0: S = Q K^T
                    out_tiles = sp_tiles[t % sp_stages] if streamed else s_tiles[t % 2]
                    args = (
                        out_tiles.ptr(0, 0),
                        q_tiles.ptr(0, 0),
                        k_tiles[t % 2].ptr(0, 0),
                        qk_scales.ptr(0),
                        mt,
                        ct,
                        dkt,
                    )
                    if block_skip:
                        with hxl.if_(block_state.load(t % 4) != 0):
                            with hxl.then_():
                                hxl.hexagon.hmx_push_masked(
                                    *args, tile_flags[t % tf_stages].ptr(0), hmx.SKIP_COLUMNS
                                )
                        return
                    if skip:  # no S for the blocks the mask covers whole
                        flags = tile_flags[t % tf_stages].ptr(0)
                        hxl.hexagon.hmx_push_masked(*args, flags, hmx.SKIP_COLUMNS)
                    else:
                        hxl.hexagon.hmx_push(*args)

                def wait(t, ins, outs):  # worker 0: the block's oldest HMX job is done
                    if block_skip:
                        with hxl.if_(block_state.load(t % 4) != 0):
                            with hxl.then_():
                                hxl.hexagon.hmx_pop()
                    else:
                        hxl.hexagon.hmx_pop()

                def online_softmax(t, mask_rows):
                    """Updates each query row's running max and sum from the block's S
                    and writes ``P = exp(S - m)`` as tiles, a tile row pair (two query
                    rows) per task: held in registers if the row is short, else streamed."""
                    if streamed:
                        softmax_streamed(t, mask_rows)
                    else:
                        softmax_in_registers(t, mask_rows)

                def softmax_in_registers(t, mask_rows):
                    """All ``ct`` column vectors of both rows of the pair are live."""
                    s, p, a_out = s_tiles[t % 2], p_tiles[t % 2], alpha[t % 2]
                    with hxl.parallel(mt * (TILE // 2)) as u:  # a tile row pair: two query rows
                        r = hi.let(u // (TILE // 2), name="r")
                        pp = hi.let(u % (TILE // 2), name="pp")
                        pairs = [
                            hi.f32_from_tile_pair(s.vload(r * ct + c, 64 * pp)) for c in range(ct)
                        ]
                        probs = []
                        for half in (0, 1):
                            row = TILE * r + 2 * pp + half
                            x = [pair[half] for pair in pairs]  # this row of S: ct x 32 columns
                            if mask_rows is not None:
                                # The position of the row (padding rows read some mask row).
                                pos = row if (is_static_npos and npos == rows) else row % npos
                                for h in range(ct // 2):
                                    # -inf -> -65504 before widening, as llama.cpp does:
                                    # the widening is a qf32 multiply (no infinity in qf32).
                                    bits = hi.neg_inf_to_lowest_f16(mask_rows.vload(pos, 64 * h))
                                    for c, m in zip((2 * h, 2 * h + 1), hi.f16_to_f32(bits)):
                                        x[c] = hi.add_f32(x[c], m)
                            if valid is not None:  # scores of keys past the last one
                                for c in range(ct):
                                    if isinstance(valid, int):
                                        if c * TILE >= valid:
                                            x[c] = neg
                                        elif (c + 1) * TILE > valid:
                                            live = hi.leading_lanes(valid - c * TILE)
                                            x[c] = hi.select_f32(live, x[c], neg)
                                    else:
                                        live = hi.leading_lanes(valid - c * TILE)
                                        x[c] = hi.select_f32(live, x[c], neg)
                            m_old = m_run.vload(row, 0)
                            m_new = hi.max_f32(
                                m_old, hi.reduce_max_f32(functools.reduce(hi.max_f32, x))
                            )
                            e = [hi.exp_f32(hi.sub_f32(v, m_new)) for v in x]
                            a = hi.exp_f32(hi.sub_f32(m_old, m_new))
                            total = hi.reduce_sum_f32(functools.reduce(hi.add_f32, e))
                            m_run.vstore(row, 0, m_new)
                            l_old = l_run.vload(row, 0)
                            l_run.vstore(row, 0, hi.add_f32(hi.mul_f32(l_old, a), total))
                            a_out.vstore(row, 0, a)
                            probs.append(e)
                        for c in range(ct):
                            pair = hi.tile_pair_from_f32(probs[0][c], probs[1][c])
                            p.vstore(r * ct + c, 64 * pp, pair)

                def softmax_streamed(t, mask_rows):
                    """llama.cpp's fp16 softmax over ``sp_tiles`` with balanced row-pair
                    work split (``hi.split(mt * 16)``), a per-worker 1-row-pair staging
                    buffer ``s_row``, and 32-row batched ``exp_f32`` / state updates.

                    Each worker walks its contiguous row pairs in batches of up to 16 pairs
                    (32 rows).  For each pair: Pass 1 reads ``sp_tiles`` (read-only) and
                    ``mask`` and writes masked scores to ``s_row`` (contiguous, disjoint
                    TBAA from ``sp_tiles``); ``m_new`` is formed without calling
                    ``exp_f32`` and saved into ``w_mnew``; Pass 2 reads ``s_row``
                    (read-only) and writes ``P = 2**(S - m)`` to ``sp_tiles`` (write-only,
                    disjoint TBAA so LLVM software-pipelines Pass 2 at ~17 packets with
                    zero extra live registers across the column loop), saving the row sums
                    into ``w_sums``.  At the end of each batch, one ``hi.exp_f32`` updates
                    ``m_run``, ``alpha`` and ``l_run`` for all 32 rows at once."""
                    s = sp_tiles[t % sp_stages]
                    d_out = d_tiles[t % 2] if fused else None
                    a_out = None if fused else alpha[t % 2]

                    def write_diag_batch(a_vec, u0, n_pairs, *, aligned=False):
                        """Write ``n_pairs`` diagonal fp16 row-pair vectors from ``a_vec`` into
                        ``d_out`` starting at global row-pair ``u0``.  When misaligned
                        (``u0 % 16 != 0``), a single ``vror`` shifts every pair into its target
                        word position before the masked stores."""
                        diag_word_mask = hi.const_vec(
                            [0xFFFF if w % 2 == 0 else -0x10000 for w in range(32)], "int32"
                        )
                        diag_half_idx = hi.const_vec([w // 2 for w in range(32)], "int32")
                        a_dup = hi.tile_pair_from_f32(a_vec, a_vec)
                        a_masked = hi.let(hxl.hvx.V_vand_VV(a_dup, diag_word_mask))
                        if aligned:
                            r_tile = hi.let(u0 // (TILE // 2), name="r_tile")
                            with hxl.serial(TILE // 2, unroll=False) as p:
                                q_p = hxl.hvx.Q_vcmp_eq_VwVw(hxl.hvx.V_vsplat_R(p), diag_half_idx)
                                d_out.vstore(
                                    r_tile,
                                    64 * p,
                                    hxl.hvx.V_vmux_QVV(q_p, a_masked, hxl.hvx.V_vzero()),
                                )
                        else:
                            p0 = hi.let(u0 % (TILE // 2), name="p0")
                            rot = hi.let((128 - 8 * p0) & 127, name="rot")
                            a_rot = hi.let(hxl.hvx.V_vror_VR(a_masked, rot))
                            with hxl.serial(n_pairs, unroll=False) as k:
                                uk = hi.let(u0 + k, name="uk")
                                rk = hi.let(uk // (TILE // 2), name="rk")
                                pk = hi.let(uk % (TILE // 2), name="pk")
                                q_p = hxl.hvx.Q_vcmp_eq_VwVw(hxl.hvx.V_vsplat_R(pk), diag_half_idx)
                                d_out.vstore(
                                    rk,
                                    64 * pk,
                                    hxl.hvx.V_vmux_QVV(q_p, a_rot, hxl.hvx.V_vzero()),
                                )

                    if valid is None:
                        live_chunks = ct // 2
                    elif isinstance(valid, int):
                        live_chunks = -(-valid // 64)
                    else:
                        live_chunks = hi.let((valid + 63) // 64, name="live_chunks")
                    aligned_tiles = isinstance(mt, int) and mt % workers == 0
                    even_pairs = isinstance(mt, int) and (mt * (TILE // 2)) % workers == 0
                    if even_pairs:
                        u_count = (mt * (TILE // 2)) // workers
                        u_begin = hi.let(hxl.max(hxl.worker_id() * u_count, 0), name="begin")
                        n_batches = (u_count + (TILE // 2 - 1)) // (TILE // 2)
                    else:
                        u_begin, u_count = hi.split(mt * (TILE // 2))
                        n_batches = hi.let(
                            (u_count + (TILE // 2 - 1)) // (TILE // 2), name="n_batches"
                        )

                    def update_batch_full(u_batch, row0):
                        """32-row batch state update (``exp_f32`` + diagonal HMX tile write),
                        outlined away from Pass 2 so its ~17 constants never compete with
                        ``exp2_neg_f16`` for HVX registers."""
                        with hxl.serial(1, annotations={"codegen_c.outline": True}):
                            m_old = m_run.vloadu(row0)
                            m_new_v = w_mnew.vload(0)
                            m_run.vstoreu(row0, m_new_v)
                            step = hi.mul_f32(hi.sub_f32(m_old, m_new_v), hi.splat_f32(LN2))
                            a_vec = hi.exp_f32(step)
                            l_old = l_run.vloadu(row0)
                            l_run.vstoreu(
                                row0, hi.add_f32(hi.mul_f32(l_old, a_vec), w_sums.vload(0))
                            )
                            if fused:
                                write_diag_batch(
                                    a_vec,
                                    u_batch,
                                    TILE // 2,
                                    aligned=aligned_tiles,
                                )
                            else:
                                a_out.vstoreu(row0, a_vec)

                    def update_batch_tail(u_batch, row0, b_pairs):
                        """Partial (< 16 pairs) batch state update, outlined independently."""
                        with hxl.serial(1, annotations={"codegen_c.outline": True}):
                            zero_b = hi.splat_f32(0.0)
                            w_tmp.vstore(0, zero_b)
                            with hxl.serial(2 * b_pairs, unroll=False) as k:
                                w_tmp.store(k, m_run.load(row0 + k))
                            step = hi.mul_f32(
                                hi.sub_f32(w_tmp.vload(0), w_mnew.vload(0)),
                                hi.splat_f32(LN2),
                            )
                            a_tail = hi.exp_f32(step)
                            if not fused:
                                w_alpha.vstore(0, a_tail)
                            with hxl.serial(2 * b_pairs, unroll=False) as k:
                                w_tmp.store(k, l_run.load(row0 + k))
                            w_tmp.vstore(
                                0,
                                hi.add_f32(
                                    hi.mul_f32(
                                        w_tmp.vload(0),
                                        a_tail if fused else w_alpha.vload(0),
                                    ),
                                    w_sums.vload(0),
                                ),
                            )
                            with hxl.serial(2 * b_pairs, unroll=False) as k:
                                m_run.store(row0 + k, w_mnew.load(k))
                                if not fused:
                                    a_out.store(row0 + k, w_alpha.load(k))
                                l_run.store(row0 + k, w_tmp.load(k))
                            if fused:
                                write_diag_batch(a_tail, u_batch, b_pairs)

                    def run_batches(c_begin, c_end):
                        zero_start = isinstance(c_begin, int) and c_begin == 0
                        static_span = isinstance(c_begin, int) and isinstance(c_end, int)
                        n_ch = (
                            c_end - c_begin if static_span else hi.let(c_end - c_begin, name="n_ch")
                        )

                        def run_pairs(u_batch, b_pairs):
                            """Pass 1 + Pass 2 (``exp2_neg_f16``) for one batch of up to 16
                            row pairs, outlined without ``exp_f32`` so all 9 ``exp2`` constants
                            stay in HVX registers with zero stack reloads."""
                            with hxl.serial(
                                b_pairs, unroll=False, annotations={"codegen_c.outline": True}
                            ) as j:
                                lowest_j = hi.splat_f16(LOWEST_F16)
                                top = hxl.local((64,), "float16", name="top")
                                total = [
                                    hxl.local((32,), "int32", name=f"sum{half}") for half in (0, 1)
                                ]
                                u = hi.let(u_batch + j, name="u")
                                r = hi.let(u // (TILE // 2), name="r")
                                pp = hi.let(u % (TILE // 2), name="pp")
                                pair_rows = [TILE * r + 2 * pp + half for half in (0, 1)]
                                pos = [position(row) for row in pair_rows]

                                # Pass 1: masked scores sp_tiles -> s_row, and lane maxima.
                                top.vstore(0, lowest_j)
                                with hxl.serial(
                                    n_ch, unroll=False, annotations=STREAM_STEPS
                                ) as k_ch:
                                    h = k_ch if zero_start else hi.let(c_begin + k_ch, name="h")
                                    tiles = [r * ct + 2 * h + k for k in (0, 1)]
                                    x = [s.vload(tile, 64 * pp) for tile in tiles]
                                    if mask_rows is not None:
                                        for k, m in enumerate(pair_mask(mask_rows, pos, h)):
                                            if prepare:  # m * log2 e, or far down: add it
                                                added = hxl.hvx.Vqf16_vadd_VhfVhf(m, x[k])
                                                x[k] = hi.let(hxl.hvx.Vhf_equals_Vqf16(added))
                                                continue
                                            # The compare reads the mask's bits, so whatever the
                                            # qf16 arithmetic makes of a -inf is muxed away.
                                            keep = hxl.hvx.Q_vcmp_gt_VhfVhf(
                                                m, hi.splat_f16(MASKED_F16)
                                            )
                                            scaled = hxl.hvx.Vqf16_vmpy_VhfVhf(
                                                m, hi.splat_f16(LOG2E)
                                            )
                                            added = hxl.hvx.Vqf16_vadd_Vqf16Vhf(scaled, x[k])
                                            x[k] = hi.let(
                                                hxl.hvx.V_vmux_QVV(
                                                    keep,
                                                    hxl.hvx.Vhf_equals_Vqf16(added),
                                                    lowest_j,
                                                )
                                            )
                                    if valid is not None:  # keys past the last one: two lanes/key
                                        for k in (0, 1):
                                            live = hi.leading_lanes(
                                                2 * (valid - (2 * h + k) * TILE), "float16"
                                            )
                                            x[k] = hi.let(hxl.hvx.V_vmux_QVV(live, x[k], lowest_j))
                                    for k, v in enumerate(x):
                                        s_row.vstore(2 * k_ch + k, 0, v)
                                        top.vstore(0, hxl.hvx.Vhf_vmax_VhfVhf(top.vload(0), v))
                                peaks = hi.f32_from_tile_pair(hi.tile_pair_max_f16(top.vload(0)))
                                m_new = []
                                for half, row in enumerate(pair_rows):
                                    m_cur = hi.max_f32(hi.splat_f32(m_run.load(row)), peaks[half])
                                    m_new.append(m_cur)
                                    w_mnew.store(2 * j + half, hi.lane0(m_cur))
                                m_pair = hi.tile_pair_from_f32(*m_new)

                                # Pass 2: P = 2**(x - m) from s_row into sp_tiles, sums in qf32.
                                for half in (0, 1):
                                    total[half].vstore(0, hi.zero())
                                with hxl.serial(
                                    n_ch, unroll=False, annotations=STREAM_STEPS
                                ) as k_ch:
                                    h = k_ch if zero_start else hi.let(c_begin + k_ch, name="h")
                                    e = []
                                    for k in (0, 1):
                                        tile = r * ct + 2 * h + k
                                        e.append(
                                            hi.exp2_neg_f16(
                                                hi.sub_f16(s_row.vload(2 * k_ch + k, 0), m_pair)
                                            )
                                        )
                                        s.vstore(tile, 64 * pp, e[k])
                                    # Both column tiles' P, then even lanes (row 2p) low, odd high.
                                    both = hxl.hvx.Vqf16_vadd_VhfVhf(e[0], e[1])
                                    rows2 = hi.let(
                                        hxl.hvx.Wqf32_vmpy_Vqf16Vhf(both, hi.splat_f16(1.0))
                                    )
                                    for half, part in enumerate((hxl.hvx.V_lo_W, hxl.hvx.V_hi_W)):
                                        kept = total[half].vload(0)
                                        total[half].vstore(
                                            0, hxl.hvx.Vqf32_vadd_Vqf32Vqf32(kept, part(rows2))
                                        )
                                sums_ieee = [hi.from_qf32(total[half].vload(0)) for half in (0, 1)]
                                for half, vec in enumerate(sums_ieee):
                                    w_sums.store(2 * j + half, hi.lane0(hi.reduce_sum_f32(vec)))

                        with hxl.serial(n_batches, unroll=False) as b:
                            u_batch = hi.let(u_begin + (TILE // 2) * b, name="u_batch")
                            row0 = hi.let(2 * u_batch, name="row0")
                            if aligned_tiles:
                                run_pairs(u_batch, TILE // 2)
                                update_batch_full(u_batch, row0)
                            else:
                                b_pairs = hi.let(
                                    hxl.min(TILE // 2, u_count - (TILE // 2) * b), name="b_pairs"
                                )
                                with hxl.if_(b_pairs < TILE // 2):
                                    with hxl.then_():
                                        w_mnew.vstore(0, zero)
                                        w_sums.vstore(0, zero)
                                run_pairs(u_batch, b_pairs)
                                with hxl.if_(b_pairs == TILE // 2):
                                    with hxl.then_():
                                        update_batch_full(u_batch, row0)
                                    with hxl.else_():
                                        update_batch_tail(u_batch, row0, b_pairs)

                    if block_skip:
                        bc0 = hi.let(block_state.load(16 + (t % 4)), name="bc0")
                        bc1 = hi.let(block_state.load(20 + (t % 4)), name="bc1")
                        if valid is None and is_static_npos:
                            # Keep constant-bound Pass 1/2 loops for full blocks (preserves
                            # Hexagon software pipelining) and narrow to [bc0, bc1) on partial
                            # (e.g. causal diagonal) blocks.
                            with hxl.if_(prim.And(bc0 == 0, bc1 == ct // 2)):
                                with hxl.then_():
                                    run_batches(0, ct // 2)
                                with hxl.else_():
                                    run_batches(bc0, bc1)
                        else:
                            run_batches(bc0, bc1)
                    else:
                        run_batches(0, live_chunks if skip else ct // 2)

                def softmax(t, ins, outs):  # the team: P tiles and V tiles
                    def run_softmax():
                        online_softmax(t, ins[2] if mask else None)
                        column_major = lambda r, c: c * ct + r  # noqa: E731
                        if block_skip:
                            bt0 = hi.let(block_state.load(8 + (t % 4)), name="bt0")
                            bt1 = hi.let(block_state.load(12 + (t % 4)), name="bt1")
                            hi.tiles_from_rows(
                                v_tiles[t % 2],
                                v_rows(t, ins),
                                bt1 - bt0,
                                dvt,
                                row_offset=bt0,
                                index=column_major,
                                parallel=True,
                            )
                        else:
                            hi.tiles_from_rows(
                                v_tiles[t % 2],
                                v_rows(t, ins),
                                ct,
                                dvt,
                                index=column_major,
                                parallel=True,
                            )

                    if block_skip:
                        with hxl.if_(block_state.load(t % 4) != 0):
                            with hxl.then_():
                                run_softmax()
                    else:
                        run_softmax()

                def start_pv(t, ins, outs):  # worker 0: P V (or fused O = D*O + P*V)
                    in_p = sp_tiles[t % sp_stages] if streamed else p_tiles[t % 2]
                    if fused:

                        def push_first():
                            args = (
                                o_tiles.ptr(0, 0),
                                in_p.ptr(0, 0),
                                v_tiles[t % 2].ptr(0, 0),
                                pv_scales.ptr(0),
                                mt,
                                dvt,
                                ct,
                            )
                            if skip:
                                hxl.hexagon.hmx_push_masked(
                                    *args, tile_flags[t % tf_stages].ptr(0), hmx.SKIP_DOTS
                                )
                            else:
                                hxl.hexagon.hmx_push(*args)

                        def push_acc():
                            args = (
                                o_tiles.ptr(0, 0),
                                d_tiles[t % 2].ptr(0, 0),
                                in_p.ptr(0, 0),
                                v_tiles[t % 2].ptr(0, 0),
                                pv_scales.ptr(0),
                                mt,
                                dvt,
                                ct,
                            )
                            if skip:
                                hxl.hexagon.hmx_push_acc_masked(
                                    *args, tile_flags[t % tf_stages].ptr(0)
                                )
                            else:
                                hxl.hexagon.hmx_push_acc(*args)

                        if block_skip:
                            # Always retire any prior PV before pushing PV(t) or letting QK(t+1)
                            # sit behind it, so QK(t+1) stays at the FIFO head for wait(t+1).
                            with hxl.if_(pv_in_flight.load(0) != 0):
                                with hxl.then_():
                                    hxl.hexagon.hmx_pop()
                                    pv_in_flight.store(0, 0)
                            with hxl.if_(block_state.load(t % 4) != 0):
                                with hxl.then_():
                                    with hxl.if_(block_state.load(4) == 0):
                                        with hxl.then_():
                                            push_first()
                                            block_state.store(4, 1)
                                        with hxl.else_():
                                            push_acc()
                                    pv_in_flight.store(0, 1)
                            return

                        # Retire PV(t - 1) here (after softmax(t), right before PV(t)) so
                        # PV(t - 1) overlaps both transpose_k(t + 1) and softmax(t) + v_tiles(t)
                        # instead of stalling HVX ahead of softmax(t).
                        if not (isinstance(count, int) and count == 1):
                            with hxl.if_(t > 0):
                                with hxl.then_():
                                    hxl.hexagon.hmx_pop()

                        if isinstance(first, int):
                            if first == 0 and isinstance(count, int) and count == 1:
                                push_first()
                            elif first == 0:
                                with hxl.if_(t == 0):
                                    with hxl.then_():
                                        push_first()
                                    with hxl.else_():
                                        push_acc()
                            else:
                                push_acc()
                        else:
                            with hxl.if_(first == 0):
                                with hxl.then_():
                                    push_first()
                                with hxl.else_():
                                    push_acc()
                        return
                    args = (
                        pv_tiles[t % 2].ptr(0, 0),
                        in_p.ptr(0, 0),
                        v_tiles[t % 2].ptr(0, 0),
                        pv_scales.ptr(0),
                        mt,
                        dvt,
                        ct,
                    )
                    if skip:  # P of the blocks the mask covers whole is 0: leave them out
                        flags = tile_flags[t % tf_stages].ptr(0)
                        hxl.hexagon.hmx_push_masked(*args, flags, hmx.SKIP_DOTS)
                    else:
                        hxl.hexagon.hmx_push(*args)

                def accumulate(t, ins, outs):  # the team: o = alpha * o + P V
                    a, pv = alpha[t % 2], pv_tiles[t % 2]
                    if streamed:

                        def write_first():
                            with hxl.parallel(mt * (TILE // 2)) as u:
                                r = hi.let(u // (TILE // 2), name="r")
                                p = hi.let(u % (TILE // 2), name="p")
                                row = hi.let(TILE * r + 2 * p, name="row")
                                with hxl.serial(dvt, unroll=False) as c:
                                    pv0, pv1 = hi.f32_from_tile_pair(pv.vload(r * dvt + c, 64 * p))
                                    o_acc.vstore(row, TILE * c, pv0)
                                    o_acc.vstore(row + 1, TILE * c, pv1)

                        def add_next():
                            with hxl.parallel(mt * (TILE // 2)) as u:
                                r = hi.let(u // (TILE // 2), name="r")
                                p = hi.let(u % (TILE // 2), name="p")
                                row = hi.let(TILE * r + 2 * p, name="row")
                                a0 = hi.splat_f32(a.load(row))
                                a1 = hi.splat_f32(a.load(row + 1))
                                with hxl.serial(dvt, unroll=False) as c:
                                    pv0, pv1 = hi.f32_from_tile_pair(pv.vload(r * dvt + c, 64 * p))
                                    old0 = o_acc.vload(row, TILE * c)
                                    old1 = o_acc.vload(row + 1, TILE * c)
                                    o_acc.vstore(
                                        row, TILE * c, hi.add_f32(hi.mul_f32(old0, a0), pv0)
                                    )
                                    o_acc.vstore(
                                        row + 1, TILE * c, hi.add_f32(hi.mul_f32(old1, a1), pv1)
                                    )

                        if isinstance(first, int):
                            if first == 0 and isinstance(count, int) and count == 1:
                                write_first()
                            elif first == 0:
                                with hxl.if_(t == 0):
                                    with hxl.then_():
                                        write_first()
                                    with hxl.else_():
                                        add_next()
                            else:
                                add_next()
                        else:
                            with hxl.if_(first == 0):
                                with hxl.then_():
                                    write_first()
                                with hxl.else_():
                                    add_next()
                        return
                    hi.rows_from_tiles(
                        o_acc,
                        pv,
                        mt,
                        dvt,
                        combine=lambda old, new, row: hi.add_f32(
                            hi.mul_f32(old, a.vload(row, 0)), new
                        ),
                        parallel=True,
                    )

                if fused:
                    stages = [
                        hxl.stage(transpose_k, after=start_qk),
                        hxl.stage(softmax, before=wait, after=start_pv),
                    ]
                else:
                    stages = [
                        hxl.stage(transpose_k, after=start_qk),
                        hxl.stage(softmax, before=wait, after=start_pv),
                        hxl.stage(accumulate, before=wait),
                    ]
                if converted:
                    stages.insert(0, hxl.stage(convert))
                if block_skip:
                    with hxl.leader():
                        pv_in_flight.store(0, 0)
                # A shared stream ends at a barrier with every job retired and every DMA
                # done, so the next query block may reuse all of its buffers.
                stream_depth = 2 if streamed else depth
                hxl.stream(count, loads=loads, stages=stages, depth=stream_depth, shared=True)
                if fused:
                    with hxl.leader():
                        if block_skip:
                            with hxl.if_(pv_in_flight.load(0) != 0):
                                with hxl.then_():
                                    hxl.hexagon.hmx_pop()
                        else:
                            hxl.hexagon.hmx_pop()  # retire the stream's last fused PV job
                    hxl.barrier()

            if cache_span:

                def store_packed_span(qb_idx):
                    sf = hi.let(hxl.cast(span_first.load(0), "uint32"), name="sf")
                    sl = hi.let(hxl.cast(span_last.load(0), "uint32"), name="sl")
                    st = hi.let(hxl.cast(span_tail.load(0), "uint32"), name="st")
                    kb_span.store(
                        qb_idx,
                        hxl.cast(0x20000000, "uint32")
                        | (st << hxl.cast(28, "uint32"))
                        | (sl << hxl.cast(14, "uint32"))
                        | sf,
                    )

                qb = hi.let(row0 // br, name="qb")
                kb_first_v.store(0, 0)
                kb_count_v.store(0, n_blocks)
                if dynamic_nkv:
                    do_tail_v.store(
                        0,
                        prim.if_then_else(kv_tail > 0, IntImm("int32", 1), IntImm("int32", 0)),
                    )
                else:
                    do_tail_v.store(0, 1 if kv_tail else 0)
                with hxl.if_(group_idx == 0):
                    with hxl.then_():
                        span_first.store(0, n_blocks)
                        span_last.store(0, 0)
                        span_tail.store(0, 0)
                    with hxl.else_():
                        with hxl.if_(qb < MAX_SPAN_QBLOCKS):
                            with hxl.then_():
                                ent = hi.let(kb_span.load(qb), name="ent")
                                valid_bit = hxl.cast(0x20000000, "uint32")
                                tail_bit = hxl.cast(0x10000000, "uint32")
                                mask14 = hxl.cast(0x3FFF, "uint32")
                                zero_u = hxl.cast(0, "uint32")
                                with hxl.if_((ent & valid_bit) != zero_u):
                                    with hxl.then_():
                                        k0 = hi.let(hxl.cast(ent & mask14, "int32"), name="k0")
                                        k1 = hi.let(
                                            hxl.cast(
                                                (ent >> hxl.cast(14, "uint32")) & mask14, "int32"
                                            ),
                                            name="k1",
                                        )
                                        kb_first_v.store(0, k0)
                                        kb_count_v.store(0, hxl.max(k1 - k0, 0))
                                        do_tail_v.store(
                                            0,
                                            prim.if_then_else(
                                                (ent & tail_bit) != zero_u,
                                                IntImm("int32", 1),
                                                IntImm("int32", 0),
                                            ),
                                        )
                if dynamic_nkv or n_blocks:
                    kf = hi.let(kb_first_v.load(0), name="kf")
                    kc = hi.let(kb_count_v.load(0), name="kc")
                    with hxl.if_(kc > 0):
                        with hxl.then_():
                            kv_blocks(kc, kf)
                if dynamic_nkv or kv_tail:
                    with hxl.if_(do_tail_v.load(0) != 0):
                        with hxl.then_():
                            kv_blocks(1, n_blocks, kv_tail)
                with hxl.if_(group_idx == 0):
                    with hxl.then_():
                        with hxl.if_(qb < MAX_SPAN_QBLOCKS):
                            with hxl.then_():
                                if dynamic_nkv:
                                    with hxl.if_(n_blocks < 16384):
                                        with hxl.then_():
                                            store_packed_span(qb)
                                        with hxl.else_():
                                            kb_span.store(qb, hxl.cast(0, "uint32"))
                                elif n_blocks < 16384:
                                    store_packed_span(qb)
                                else:
                                    kb_span.store(qb, hxl.cast(0, "uint32"))
            elif dynamic_nkv:
                with hxl.if_(n_blocks > 0):
                    with hxl.then_():
                        kv_blocks(n_blocks, 0)
                with hxl.if_(kv_tail > 0):
                    with hxl.then_():
                        kv_blocks(1, n_blocks, kv_tail)
            else:
                if n_blocks:
                    kv_blocks(n_blocks, 0)
                if kv_tail:
                    kv_blocks(1, n_blocks, kv_tail)

            if fused:

                def finalize_fused_o():
                    with hxl.parallel(mt) as r:  # O = o_tiles / l -> f32 o_acc
                        w_tmp.vstore(0, hi.inverse_f32(l_run.vload(TILE * r)))
                        with hxl.serial(TILE // 2, unroll=False) as p:
                            row = hi.let(TILE * r + 2 * p, name="row")
                            inv0 = hi.splat_f32(w_tmp.load(2 * p))
                            inv1 = hi.splat_f32(w_tmp.load(2 * p + 1))
                            with hxl.serial(dvt, unroll=False) as c:
                                o0, o1 = hi.f32_from_tile_pair(o_tiles.vload(r * dvt + c, 64 * p))
                                o_acc.vstore(row, TILE * c, hi.mul_f32(o0, inv0))
                                o_acc.vstore(row + 1, TILE * c, hi.mul_f32(o1, inv1))

                if block_skip:
                    with hxl.if_(block_state.load(4) != 0):
                        with hxl.then_():
                            finalize_fused_o()
                        with hxl.else_():
                            with hxl.parallel(mt * TILE) as i:
                                hi.row_map(lambda: zero, o_acc[i], [], n=dvp)
                else:
                    finalize_fused_o()
                hxl.barrier()
                with hxl.leader():  # o_acc is free when worker 0 returns
                    if interleave and dv == width:
                        hi.copy(
                            hxl.rows(Out, row0, npos, cols=(qh0 * dv, group * dv)),
                            hxl.Rows(o_acc.tensor, (), 0, npos, 0, group * dv, group * dv),
                        )
                    else:
                        hi.copy_all(
                            [
                                (
                                    hxl.rows(Out, row0, npos, cols=((qh0 + g) * dv, dv)),
                                    stacked(g, dv),
                                )
                                for g in range(group)
                            ]
                        )
            elif streamed:
                with hxl.parallel(mt) as r:  # O = o / l: one inverse_f32 per 32 rows
                    w_tmp.vstore(0, hi.inverse_f32(l_run.vload(TILE * r)))
                    with hxl.serial(TILE, unroll=False) as j:
                        row = hi.let(TILE * r + j, name="row")
                        if is_static_npos and nrows == mt * TILE:
                            inv = hi.splat_f32(w_tmp.load(j))
                            hi.row_map(lambda v: hi.mul_f32(v, inv), o_acc[row], [o_acc[row]], n=dv)
                        else:
                            with hxl.if_(row < nrows):
                                with hxl.then_():
                                    inv = hi.splat_f32(w_tmp.load(j))
                                    hi.row_map(
                                        lambda v: hi.mul_f32(v, inv),
                                        o_acc[row],
                                        [o_acc[row]],
                                        n=dv,
                                    )
                hxl.barrier()
                with hxl.leader():  # o is free when worker 0 returns
                    if interleave and dv == width:
                        hi.copy(
                            hxl.rows(Out, row0, npos, cols=(qh0 * dv, group * dv)),
                            hxl.Rows(o_acc.tensor, (), 0, npos, 0, group * dv, group * dv),
                        )
                    else:
                        hi.copy_all(
                            [
                                (
                                    hxl.rows(Out, row0, npos, cols=((qh0 + g) * dv, dv)),
                                    stacked(g, dv),
                                )
                                for g in range(group)
                            ]
                        )
            else:
                with hxl.parallel(nrows) as i:  # O = o / l
                    inv = hi.inverse_f32(l_run.vload(i, 0))
                    hi.row_map(lambda v: hi.mul_f32(v, inv), o_acc[i], [o_acc[i]], n=dv)
                hxl.barrier()
                with hxl.leader():  # synchronous copies: o is free when worker 0 returns
                    for g in range(group):
                        hi.copy(
                            hxl.rows(Out, row0, npos, cols=((qh0 + g) * dv, dv)),
                            hxl.rows(o_acc, g * npos, npos, cols=(0, dv)),
                        )

        def heads_of(j):
            """Group ``j``: its first query head and its KV head."""
            qh0 = j * group if group > 1 else j
            kvh = j // per_kv if per_kv > 1 else j
            blocking.for_blocks(
                nq_sym, br, lambda row0, npos, _more: block(qh0, kvh, row0, npos, j)
            )

        if n_groups == 1:
            heads_of(0)
        else:
            with hxl.serial(n_groups) as j:
                heads_of(j)

    return flash_attn


#: test-backend-ops' ``FLASH_ATTN_EXT`` prefill cases used for the device comparison
#: (``make_test_cases_perf``): name -> (hsk = hsv, nh (KV heads), nr23[0] (G), kv, nb).
PREFILL_CASES = {
    "P1": (128, 8, 4, 4096, 4096),
    "P2": (256, 4, 6, 4096, 512),
    "P3": (256, 4, 6, 16384, 512),
    "P4": (64, 8, 8, 4096, 4096),
}

#: :data:`PREFILL_CASES` cut down until the harness runs each in 1-3 minutes, keeping
#: what decides the schedule of the device's kernels: the head size and ``G``, a ``bc``
#: whose rows stream through the softmax, at least ``DEPTH`` KV blocks per query block
#: (P3 also a short last block, as at ``bc = 384`` on the device), two query blocks of
#: which the second has padding rows, two KV heads, K / V views and test-backend-ops'
#: mask.  A change to the stages that is wrong on the device should not be clean here
#: (the device ran stage refactors that a single small case had passed).  name -> the
#: arguments of :func:`make_ggml_kernel`: hsk, nh, nr2, kv, nb, then keywords.
HARNESS_PREFILL_CASES = {
    "P1": (128, 2, 4, 1024, 45, {"bc": 256, "m_block": 32}),
    "P2": (256, 2, 6, 1024, 45, {"bc": 256, "m_block": 32}),
    "P3": (256, 2, 6, 1792, 45, {"bc": 384, "m_block": 32}),
    "P4": (64, 2, 8, 2048, 45, {"bc": 512, "m_block": 32}),
}


#: Device bisection after the prefill cases gave NaN on the phone while the harness is
#: clean: each step changes one thing from the one before (name -> the arguments of
#: :func:`make_ggml_kernel`: hsk, nh, nr2, kv, nb, then keywords).  1: one row tile
#: (as the decode case that passed on the device); 2: several row tiles in one HMX
#: job; 3: several query blocks; 4: two KV heads packed; 5: two KV heads as KV cache
#: views (the stride); 6: 5 on one thread; 7: P2 with one KV head; 8: 7 on one thread.
DEVICE_LADDER = {
    "L1": (64, 1, 4, 256, 8, {}),
    "L2": (64, 1, 4, 256, 64, {}),
    "L3": (64, 1, 4, 256, 64, {"m_block": 32}),
    "L4": (64, 2, 4, 256, 64, {"kv_view": False}),
    "L5": (64, 2, 4, 256, 64, {}),
    "L6": (64, 2, 4, 256, 64, {"workers": 1}),
    "L7": (256, 1, 6, 4096, 512, {}),
    "L8": (256, 1, 6, 4096, 512, {"workers": 1}),
}


def make_ggml_kernel(
    hsk: int,
    nh: int,
    nr2: int,
    kv: int | None = None,
    nb: int | None = None,
    *,
    hsv: int | None = None,
    kv_view: bool = True,
    mask: bool = True,
    **options,
):
    """The kernel for one of test-backend-ops' ``test_flash_attn_ext`` cases, by its
    parameters: ``nh`` KV heads, ``nr2`` query heads per KV head, ``kv`` keys, ``nb``
    queries, f16 K / V, ``permute = {0, 1, 2, 3}`` (head_major), ``nr23[1] = 1``.

    Pass ``kv=None`` and/or ``nb=None`` to trace a dynamic-shape kernel whose ``nkv`` /
    ``nq`` (and KV head stride ``K.shape[0] / nh``, accepting both ``kv_view=True`` and
    ``kv_view=False``) are read from the input ``DLTensor`` shapes at run time.

    With ``kv_view`` (the case's default) K and V are views of a buffer twice as
    long, so each KV head takes ``2 * kv`` rows (``k->nb[2] == 2 * kv * k->nb[1]``)
    and the K / V tensors handed to the kernel are ``(nh * 2 * kv) x hsk`` rows
    from ``k->data``.  ``Q`` is ``(nh * nr2 * nb) x hsk`` f32, ``Mask`` ``nb x kv``
    f16, ``Out`` (ggml's dst) ``nb x (nh * nr2 * hsv)`` f32.  The scale is ggml's
    ``1 / sqrt(hsk)``.  ``options`` go to :func:`make_kernel` (``workers``, ``bc``).
    """
    return make_kernel(
        nb,
        kv,
        hsk,
        scale=1.0 / float(np.sqrt(hsk)),
        dv=hsv,
        mask=mask,
        heads=nh * nr2,
        kv_heads=nh,
        kv_head_rows=None if kv is None else (2 * kv if kv_view else kv),
        **options,
    )


def window_mask(nq: int, nkv: int, bc: int = 64, shift: int = 0):
    """Causal for the last ``nq`` positions, plus a left trim of 0, 1/2, 1 or 3/2
    blocks: some rows lose whole KV blocks at the end, others at the start.
    ``shift`` rotates which rows get which trim (a different mask per head)."""
    m = np.full((nq, nkv), -np.inf, np.float16)
    for i in range(nq):
        m[i, ((i + shift) % 4) * bc // 2 : nkv - nq + i + 1] = 0
    return m


def ggml_mask(nq: int, nkv: int, *, blocks: int | None = None, seed: int = 0):
    """The mask test-backend-ops makes (``init_tensor_kq_mask``): U[-1, 1], then
    ``blocks`` blocks of 64 rows x 128 keys at random places, each all ``-inf`` or
    all ``0`` and cut at the edges; by default ``int(0.2 * nq * nkv / (64 * 128))``
    of them, as there."""
    rng = np.random.default_rng(seed)
    m = rng.uniform(-1.0, 1.0, (nq, nkv)).astype(np.float32)
    if blocks is None:
        blocks = int(0.2 * nq * nkv / (64 * 128))
    for _ in range(blocks):
        p1, p0 = int(rng.integers(nq)), int(rng.integers(nkv))
        m[p1 : p1 + 64, p0 : p0 + 128] = -np.inf if rng.integers(2) else 0.0
    return m.astype(np.float16)


def encode_kv(x, kv_type: str):
    """Rows of ``x`` stored as ``kv_type``, the way ggml stores a KV cache (:func:`kv_row`)."""
    x = np.asarray(x, np.float32)
    if kv_type == "f16":
        return x.astype(np.float16)
    if kv_type == "bf16":  # round to nearest even
        u = x.view(np.uint32)
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    if kv_type == "f8_e4m3":
        return _f8_e4m3_encode(x)
    return quant.block_rows(x, kv_type)


def decode_kv(rows, kv_type: str, d: int):
    """The values of :func:`encode_kv`'s rows as float64 (as the kernel reads them)."""
    rows = np.asarray(rows)
    if kv_type == "f16":
        return rows.astype(np.float64)
    if kv_type == "bf16":
        return (rows.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    if kv_type == "f8_e4m3":
        b = rows.astype(np.int64)
        sign = np.where(b & 0x80, -1.0, 1.0)
        e, m = (b >> 3) & 15, b & 7
        return sign * np.where(e == 0, m / 8 * 2.0**-6, (1 + m / 8) * 2.0 ** (e - 7))
    scale, q = quant.unpack_blocks(rows, kv_type)
    values = q.astype(np.float64) * scale.astype(np.float64)[..., None]
    return values.astype(np.float16).astype(np.float64).reshape(rows.shape[0], d)


def _f8_e4m3_encode(x):
    """The nearest e4m3 code of each value (saturating at 448, no NaN)."""
    codes = np.arange(256, dtype=np.uint8)
    codes = codes[(codes & 0x7F) != 0x7F]
    values = decode_kv(codes[None, :], "f8_e4m3", 0)[0]
    order = np.argsort(values, kind="stable")
    values, codes = values[order], codes[order]
    at = np.clip(np.searchsorted(values, x), 1, len(values) - 1)
    nearer = np.abs(values[at - 1] - x) <= np.abs(values[at] - x)
    return np.where(nearer, codes[at - 1], codes[at]).astype(np.uint8)


def inputs(
    nq: int,
    nkv: int,
    d: int,
    *,
    dv: int | None = None,
    mask: bool = False,
    kv_type: str = "f16",
    bc: int = 64,
    heads: int = 1,
    kv_heads: int | None = None,
    mask_heads: int = 1,
    qkv: str = "head_major",
    kv_head_rows: int | None = None,
    seed: int = 0,
):
    dv = d if dv is None else dv
    kv_heads = heads if kv_heads is None else kv_heads
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((nq, heads, d)).astype(np.float32)
    k, v = rng.standard_normal((nkv, kv_heads, d)), rng.standard_normal((nkv, kv_heads, dv))
    if qkv == "head_major":
        q, k, v = (x.transpose(1, 0, 2) for x in (q, k, v))
    masks = [window_mask(nq, nkv, bc, h) for h in range(mask_heads)]
    return {
        "Q": np.ascontiguousarray(q).reshape(q.shape[0], -1)
        if qkv == "token_major"
        else q.reshape(-1, d).copy(),
        "K": _encode_heads(k, kv_type, qkv, kv_head_rows),
        "V": _encode_heads(v, kv_type, qkv, kv_head_rows),
        "Mask": np.concatenate(masks) if mask else np.zeros((mask_heads * nq, nkv), np.float16),
        "Out": np.zeros((nq, heads * dv), np.float32),
    }


def _encode_heads(x, kv_type: str, qkv: str, head_rows: int | None = None):
    """A 3-D array of K / V values (heads and rows in ``qkv`` order) -> the 2-D tensor;
    ``head_rows`` rows a head (``head_major``), the rows past the keys filled with NaN
    so that a kernel reading them shows it."""
    a, b, w = x.shape
    if head_rows is not None and head_rows != b:
        x = np.concatenate([x, np.full((a, head_rows - b, w), np.nan)], axis=1)
        a, b = x.shape[:2]
    rows = encode_kv(x.reshape(a * b, w), kv_type)
    return rows.reshape(a, -1) if qkv == "token_major" else rows


def reference(
    Q,
    K,
    V,
    Mask,
    Out,
    *,
    scale,
    kv_type: str = "f16",
    heads: int = 1,
    kv_heads: int | None = None,
    qkv: str = "head_major",
    kv_head_rows: int | None = None,
    **_,
):
    """Exact attention in float64 for every head, K and V stored as ``kv_type`` (the
    kernel rounds K and V to fp16, then S, P and P V).  Each K / V head (head_major)
    takes ``K.shape[0] / kv_heads`` rows, ``kv_head_rows`` when given, of which its
    first ``nkv`` (``Mask.shape[1]``) are keys; the rest are never read."""
    kv_heads = heads if kv_heads is None else kv_heads
    nq, nkv = Out.shape[0], Mask.shape[1]
    if kv_head_rows is not None and qkv == "head_major" and K.shape[0] != kv_heads * kv_head_rows:
        raise ValueError(f"K has {K.shape[0]} rows, not {kv_heads} heads x {kv_head_rows}")
    d, dv = Q.size // (nq * heads), Out.shape[1] // heads
    mask_heads = Mask.shape[0] // nq

    def per_head(t, n_heads, n, w):  # -> n_heads x n x w (still encoded)
        if qkv == "token_major":
            return t.reshape(n, n_heads, -1).transpose(1, 0, 2)
        return t.reshape(n_heads, t.shape[0] // n_heads, -1)[:, :n]

    q = per_head(Q, heads, nq, d).astype(np.float64)
    k_rows, v_rows = per_head(K, kv_heads, nkv, d), per_head(V, kv_heads, nkv, dv)
    out = np.zeros((nq, heads * dv), np.float32)
    for h in range(heads):
        kvh = h // (heads // kv_heads)
        k = decode_kv(np.ascontiguousarray(k_rows[kvh]), kv_type, d)
        v = decode_kv(np.ascontiguousarray(v_rows[kvh]), kv_type, dv)
        m = Mask[(h if mask_heads > 1 else 0) * nq :][:nq].astype(np.float64)
        s = scale * (q[h] @ k.T) + m
        p = np.exp(s - s.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        out[:, h * dv : (h + 1) * dv] = p @ v
    return {"Out": out}
