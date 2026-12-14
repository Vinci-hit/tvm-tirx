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

One head: ``O = softmax(scale * Q K^T + mask) V`` with f32 ``Q`` / ``O`` and
f16 ``K`` / ``V`` / ``mask`` rows, as ggml stores them.  The query rows go in
blocks of whole 32-row tiles (the last tile zero-padded), as many as fit VTCM
(:func:`layout`, llama.cpp's ``Br`` of ``hmx_fa_find_chunk_size``); all of
``K`` and ``V`` stream under each block, ``bc`` rows at a time, and each KV
block is a three-stage task of one shared ``hxl.stream``.  Worker 0 drives HMX
and the DMA, the team of HVX threads shares each stage:

0. K rows -> transposed fp16 tiles; then worker 0 starts HMX job QK,
   ``S = Q K^T`` (the softmax scale rides in the HMX column scales);
1. worker 0 pops QK; online softmax on HVX straight from the S tiles, a row
   pair per vector (new running max ``m``, ``P = exp(S - m)``, running sum
   ``l``, and each row's rescale ``alpha``); P tiles; V rows -> tiles; then
   worker 0 starts HMX job PV: ``P V``;
2. worker 0 pops PV; ``o = alpha * o + P V`` on HVX in f32.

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

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon import quant
from tvm_tirx.backend.hexagon.kernels import blocking
from tvm_tirx.backend.hexagon.lite import idioms as hi

TILE = 32
#: The running max starts here and masked scores are clamped here: "minus
#: infinity" that stays finite through qf32 arithmetic.  A row whose first
#: blocks are all masked collects junk that the first real block's
#: ``alpha = exp(NEG_BIG - m) = 0`` wipes out.
NEG_BIG = -1.0e30


#: Ring depth of the KV stream: a block keeps its slots for three stages, and one
#: more slot lets the next block's DMA run under the iteration before it.  K and V
#: that need converting take a fourth stage, so one more slot.
DEPTH = 4

#: How K and V may be stored.
KV_TYPES = ("f16", "bf16", "f8_e4m3", "q8_0", "q4_0")


@dataclasses.dataclass(frozen=True)
class Layout:
    """How :func:`make_kernel` cuts the query rows to fit VTCM."""

    #: Query row tiles (32 rows each) resident in VTCM at a time.
    m_tiles: int
    #: Query blocks: ``K`` and ``V`` stream this many times.
    blocks: int
    #: VTCM bytes of the kernel.
    vtcm: int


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


def _sizes(mct: int, dk: int, dv: int, bc: int, mask: bool, kv_type: str) -> dict[str, int]:
    """The VTCM buffers of :func:`make_kernel`, in bytes, by name."""
    dkp, dvp = padded(dk), padded(dv)
    rows, dkt, dvt, ct = mct * TILE, dkp // TILE, dvp // TILE, bc // TILE
    converted = kv_type != "f16"
    depth = DEPTH + converted
    k_row, v_row = kv_row(kv_type, dk), kv_row(kv_type, dv)
    sizes = {
        "o_acc": hxl.vtcm_bytes((rows, max(dkp, dvp)), "float32"),
        "q_tiles": hxl.hmx_tiles_bytes(mct * dkt),
        "qk_scales": hxl.vtcm_bytes((128,), "float16", align=256),
        "pv_scales": hxl.vtcm_bytes((128,), "float16", align=256),
        "m_run": hxl.vtcm_bytes((rows, 32), "float32"),
        "l_run": hxl.vtcm_bytes((rows, 32), "float32"),
        "alpha": hxl.vtcm_bytes((rows, 32), "float32", stages=2),
        "k": hxl.vtcm_bytes((bc, k_row.width), k_row.dtype, stages=depth, pitch=k_row.pitch),
        "v": hxl.vtcm_bytes((bc, v_row.width), v_row.dtype, stages=depth, pitch=v_row.pitch),
        "k_tiles": hxl.hmx_tiles_bytes(ct * dkt, stages=2),
        "v_tiles": hxl.hmx_tiles_bytes(dvt * ct, stages=2),
        "s_tiles": hxl.hmx_tiles_bytes(mct * ct, stages=2),
        "p_tiles": hxl.hmx_tiles_bytes(mct * ct, stages=2),
        "pv_tiles": hxl.hmx_tiles_bytes(mct * dvt, stages=2),
    }
    if converted:
        sizes["k16"] = hxl.vtcm_bytes((bc, dkp), "float16", stages=2)
        sizes["v16"] = hxl.vtcm_bytes((bc, dvp), "float16", stages=3)
    if mask:
        sizes["mask"] = hxl.vtcm_bytes((rows, bc), "float16", stages=depth)
    return sizes


def layout(
    nq: int,
    nkv: int,
    d: int,
    *,
    dv: int | None = None,
    bc: int = 64,
    mask: bool = False,
    kv_type: str = "f16",
    m_block: int | None = None,
    budget: int | None = None,
) -> Layout:
    """The query blocks :func:`make_kernel` uses for one head.

    ``budget`` is the VTCM to plan with (default ``hxl.vtcm_budget()``).  The
    fewest query blocks win, with the rows spread evenly over them;
    ``m_block`` (rows, a multiple of 32) fixes the block.  ``bc`` stays as
    given: llama.cpp also searches it (``Bc``), with a cost model.  When
    nothing fits, one row tile per block comes back and tracing the kernel
    reports the buffers.
    """
    dv = d if dv is None else dv
    if bc < 64 or bc % 64:
        raise ValueError(f"bc={bc} (keys per KV block) must be a multiple of 64")
    if m_block is not None and (m_block < TILE or m_block % TILE):
        raise ValueError(f"m_block={m_block} must be whole 32-row tiles")
    kv_row(kv_type, d), kv_row(kv_type, dv)  # checks the type and the head sizes
    budget = hxl.vtcm_budget() if budget is None else budget
    mt = -(-nq // TILE)

    def plan(mct):
        sizes = _sizes(mct, d, dv, bc, mask, kv_type)
        return Layout(mct, -(-mt // mct), sum(sizes.values()))

    if m_block is not None:
        return plan(min(mt, m_block // TILE))
    most = blocking.largest(mt, lambda mct: plan(mct).vtcm <= budget)  # grows with mct
    return plan(blocking.balanced(mt, most) if most else 1)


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
    nq: int,
    nkv: int,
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
):
    """One attention head: ``nkv`` keys of head size ``d`` (any), values of ``dv``
    (default ``d``), K and V stored as ``kv_type``; ``bc`` a multiple of 64.

    ``Q`` is ``nq x d`` f32, ``Out`` ``nq x dv`` f32, ``Mask`` ``nq x nkv`` f16.
    ``K`` / ``V`` hold :func:`kv_row` rows: f16, bf16 (as ``uint16``),
    f8_e4m3 (as ``uint8``) or ggml's q8_0 / q4_0 blocks (as ``uint16``).
    The query rows go in :func:`layout`'s blocks for ``budget`` bytes of VTCM,
    or in blocks of ``m_block`` rows (a multiple of 32).
    """
    dv = d if dv is None else dv
    plan = layout(
        nq, nkv, d, dv=dv, bc=bc, mask=mask, kv_type=kv_type, m_block=m_block, budget=budget
    )
    dkp, dvp = padded(d), padded(dv)  # the head sizes of the buffers and the HMX jobs
    mct, dkt, dvt, ct = plan.m_tiles, dkp // TILE, dvp // TILE, bc // TILE
    n_blocks, kv_tail = divmod(nkv, bc)  # whole KV blocks; keys of the short last one
    rows = mct * TILE  # query rows of a block, with the padding of its last tile
    converted = kv_type != "f16"
    depth = DEPTH + converted
    k_row, v_row = kv_row(kv_type, d), kv_row(kv_type, dv)
    width = max(dkp, dvp)  # o holds the Q rows first

    @hxl.kernel()
    def flash_attn(
        Q: hxl.Tensor((nq, d), "float32"),
        K: hxl.Tensor((nkv, k_row.width), k_row.dtype),
        V: hxl.Tensor((nkv, v_row.width), v_row.dtype),
        Mask: hxl.Tensor((nq, nkv), "float16"),
        Out: hxl.Tensor((nq, dv), "float32"),
    ):
        # Every buffer is shared by the team: allocated before the entry.  Per query
        # row: the f32 output (first the f32 Q rows), running max, running sum
        # (splat vectors) and the rescale of the two KV blocks in flight.
        o_acc = hxl.vtcm((rows, width), "float32", name="o_acc")
        q_tiles = hxl.hmx_tiles(mct * dkt, name="q_tiles")
        qk_scales = hxl.vtcm((128,), "float16", name="qk_scales", align=256)
        pv_scales = hxl.vtcm((128,), "float16", name="pv_scales", align=256)
        m_run = hxl.vtcm((rows, 32), "float32", name="m_run")
        l_run = hxl.vtcm((rows, 32), "float32", name="l_run")
        alpha = hxl.vtcm((rows, 32), "float32", stages=2, name="alpha")
        # DMA slots and per-block tiles (two blocks are in flight on HMX).
        k_slots = hxl.vtcm(
            (bc, k_row.width), k_row.dtype, stages=depth, pitch=k_row.pitch, name="k"
        )
        v_slots = hxl.vtcm(
            (bc, v_row.width), v_row.dtype, stages=depth, pitch=v_row.pitch, name="v"
        )
        if converted:  # fp16 rows: K read one iteration later, V two
            k16 = hxl.vtcm((bc, dkp), "float16", stages=2, name="k16")
            v16 = hxl.vtcm((bc, dvp), "float16", stages=3, name="v16")
        if mask:
            mask_slots = hxl.vtcm((rows, bc), "float16", stages=depth, name="mask")
        k_tiles = hxl.hmx_tiles(ct * dkt, stages=2, name="k_tiles")  # [kv tile][d tile]
        v_tiles = hxl.hmx_tiles(dvt * ct, stages=2, name="v_tiles")  # [d tile][kv tile]
        s_tiles = hxl.hmx_tiles(mct * ct, stages=2, name="s_tiles")
        p_tiles = hxl.hmx_tiles(mct * ct, stages=2, name="p_tiles")
        pv_tiles = hxl.hmx_tiles(mct * dvt, stages=2, name="pv_tiles")
        hxl.device_entry(workers=workers)
        zero, neg = hi.splat_f32(0.0), hi.splat_f32(NEG_BIG)

        with hxl.leader():
            hi.hmx_scales(qk_scales, scale)
            hi.hmx_scales(pv_scales)
            # Slot columns that no DMA writes (head padding, room for unaligned
            # loads) and rows a short block leaves: zeros, once.
            if converted or dkp > d or dvp > dv or kv_tail:
                with hxl.serial(depth) as st, hxl.serial(bc) as i:
                    hi.row_map(lambda: hxl.hvx.V_vzero(), k_slots[st][i], [], n=k_row.pitch)
                    hi.row_map(lambda: hxl.hvx.V_vzero(), v_slots[st][i], [], n=v_row.pitch)
            if mask and kv_tail and not n_blocks:  # the short block's columns past the keys
                with hxl.serial(depth) as st, hxl.serial(rows) as i:
                    hi.row_map(lambda: hxl.hvx.V_vzero(), mask_slots[st][i], [], n=bc)

        def block(row0, nrows, _more):
            """Query rows ``row0 .. row0 + nrows - 1`` against all of ``K`` and ``V``."""
            mt = -(-nrows // TILE)

            with hxl.leader():  # Q: DDR -> f32 rows of o (zero padding rows and columns)
                if nrows < mt * TILE:
                    with hxl.serial(nrows, mt * TILE) as i:
                        hi.row_map(lambda: zero, o_acc[i], [], n=width)
                    if mask:  # padding query rows read a zero mask
                        with hxl.serial(depth) as s, hxl.serial(nrows, mt * TILE) as i:
                            hi.row_map(lambda: hxl.hvx.V_vzero(), mask_slots[s][i], [], n=bc)
                if dkp > d:  # the vectors that hold columns past d, before Q lands
                    with hxl.serial(nrows) as i, hxl.serial(d // TILE, dkt) as c:
                        o_acc.vstore(i, c * TILE, zero)
                hi.copy(hxl.rows(o_acc, 0, nrows, cols=(0, d)), hxl.rows(Q, row0, nrows))
            hxl.barrier()
            hi.tiles_from_rows(q_tiles, o_acc, mt, dkt, parallel=True)  # fp16 tiles [r][d]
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
                loads = [
                    (k_slots, lambda t: hxl.rows(K, (first + t) * bc, keys)),
                    (v_slots, lambda t: hxl.rows(V, (first + t) * bc, keys)),
                ]
                if mask:
                    loads.append(
                        (
                            mask_slots,
                            lambda t: hxl.rows(Mask, row0, nrows, cols=((first + t) * bc, keys)),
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

                def transpose_k(t, ins, outs):  # the team: K^T tiles
                    hi.tiles_from_rows(
                        k_tiles[t % 2], k_rows(t, ins), ct, dkt, transpose=True, parallel=True
                    )

                def start_qk(t, ins, outs):  # worker 0: S = Q K^T
                    hxl.hexagon.hmx_push(
                        s_tiles[t % 2].ptr(0, 0),
                        q_tiles.ptr(0, 0),
                        k_tiles[t % 2].ptr(0, 0),
                        qk_scales.ptr(0),
                        mt,
                        ct,
                        dkt,
                    )

                def wait(t, ins, outs):  # worker 0: the block's oldest HMX job is done
                    hxl.hexagon.hmx_pop()

                def online_softmax(t, mask_rows):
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
                                for h in range(ct // 2):
                                    masks = hi.f16_to_f32(mask_rows.vload(row, 64 * h))
                                    for c, m in zip((2 * h, 2 * h + 1), masks):
                                        x[c] = hi.add_f32(x[c], hi.max_f32(m, neg))
                            if valid is not None:  # scores of keys past the last one
                                for c in range(ct):
                                    if c * TILE >= valid:
                                        x[c] = neg
                                    elif (c + 1) * TILE > valid:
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

                def softmax(t, ins, outs):  # the team: P tiles and V tiles
                    online_softmax(t, ins[2] if mask else None)
                    column_major = lambda r, c: c * ct + r  # noqa: E731
                    hi.tiles_from_rows(
                        v_tiles[t % 2], v_rows(t, ins), ct, dvt, index=column_major, parallel=True
                    )

                def start_pv(t, ins, outs):  # worker 0: P V
                    hxl.hexagon.hmx_push(
                        pv_tiles[t % 2].ptr(0, 0),
                        p_tiles[t % 2].ptr(0, 0),
                        v_tiles[t % 2].ptr(0, 0),
                        pv_scales.ptr(0),
                        mt,
                        dvt,
                        ct,
                    )

                def accumulate(t, ins, outs):  # the team: o = alpha * o + P V
                    a = alpha[t % 2]
                    hi.rows_from_tiles(
                        o_acc,
                        pv_tiles[t % 2],
                        mt,
                        dvt,
                        combine=lambda old, new, row: hi.add_f32(
                            hi.mul_f32(old, a.vload(row, 0)), new
                        ),
                        parallel=True,
                    )

                stages = [
                    hxl.stage(transpose_k, after=start_qk),
                    hxl.stage(softmax, before=wait, after=start_pv),
                    hxl.stage(accumulate, before=wait),
                ]
                if converted:
                    stages.insert(0, hxl.stage(convert))
                # A shared stream ends at a barrier with every job retired and every DMA
                # done, so the next query block may reuse all of its buffers.
                hxl.stream(count, loads=loads, stages=stages, depth=depth, shared=True)

            if n_blocks:
                kv_blocks(n_blocks, 0)
            if kv_tail:
                kv_blocks(1, n_blocks, kv_tail)

            with hxl.parallel(nrows) as i:  # O = o / l
                inv = hi.inverse_f32(l_run.vload(i, 0))
                hi.row_map(lambda v: hi.mul_f32(v, inv), o_acc[i], [o_acc[i]], n=dv)
            hxl.barrier()
            with hxl.leader():  # a synchronous copy: o is free when worker 0 returns
                hi.copy(hxl.rows(Out, row0, nrows), hxl.rows(o_acc, 0, nrows, cols=(0, dv)))

        blocking.for_blocks(nq, rows, block)

    return flash_attn


def window_mask(nq: int, nkv: int, bc: int = 64):
    """Causal for the last ``nq`` positions, plus a left trim of 0, 1/2, 1 or 3/2
    blocks: some rows lose whole KV blocks at the end, others at the start."""
    m = np.full((nq, nkv), -np.inf, np.float16)
    for i in range(nq):
        m[i, (i % 4) * bc // 2 : nkv - nq + i + 1] = 0
    return m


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
    d, q = quant.quantize(x, kv_type)
    n, nb, _ = q.shape
    blocks = np.zeros((n, nb, 2 * hi.QUANT_BLOCK_HALFWORDS[kv_type]), np.uint8)
    blocks[:, :, :2] = d.view(np.uint8).reshape(n, nb, 2)
    if kv_type == "q8_0":
        blocks[:, :, 2:] = q.view(np.uint8)
    else:
        u = (q + 8).astype(np.uint8)
        blocks[:, :, 2:] = u[:, :, :16] | (u[:, :, 16:] << 4)
    return blocks.reshape(n, -1).view(np.uint16)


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
    blocks = rows.view(np.uint8).reshape(rows.shape[0], d // 32, -1)
    scale = blocks[:, :, :2].copy().view(np.float16).astype(np.float64)
    if kv_type == "q8_0":
        q = blocks[:, :, 2:].view(np.int8).astype(np.float64)
    else:
        lo, hi_ = blocks[:, :, 2:] & 0x0F, blocks[:, :, 2:] >> 4
        q = np.concatenate([lo, hi_], axis=-1).astype(np.float64) - 8
    return (q * scale).astype(np.float16).astype(np.float64).reshape(rows.shape[0], d)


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
    seed: int = 0,
):
    dv = d if dv is None else dv
    rng = np.random.default_rng(seed)
    return {
        "Q": rng.standard_normal((nq, d)).astype(np.float32),
        "K": encode_kv(rng.standard_normal((nkv, d)), kv_type),
        "V": encode_kv(rng.standard_normal((nkv, dv)), kv_type),
        "Mask": window_mask(nq, nkv, bc) if mask else np.zeros((nq, nkv), np.float16),
        "Out": np.zeros((nq, dv), np.float32),
    }


def reference(Q, K, V, Mask, Out, *, scale, kv_type: str = "f16", **_):
    """Exact attention in float64, K and V stored as ``kv_type`` (the kernel rounds K
    and V to fp16, then S, P and P V)."""
    k = decode_kv(K, kv_type, Q.shape[1])
    v = decode_kv(V, kv_type, Out.shape[1])
    s = scale * (Q.astype(np.float64) @ k.T) + Mask.astype(np.float64)
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return {"Out": (p @ v).astype(np.float32)}
