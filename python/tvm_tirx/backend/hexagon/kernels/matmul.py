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
"""f32 matrix multiply on HVX (``HTP_OP_MUL_MAT``, the ``matmul-hvx.c`` path).

ggml's convention: ``W`` is ``N x K`` (weights, ``src0``), ``X`` is ``M x K``
(activations, ``src1``), ``Y[m, n] = sum_k W[n, k] * X[m, k]`` is ``M x N``.

VTCM is 8 MiB, and both operands outgrow it: 512 tokens of ``k = 14336`` are
28 MiB of f32 activations.  So both kernels cut the product in two
directions, as llama.cpp does (``htp_mm_hmx_solve_2d_params_core`` in
``htp/matmul-ops.h`` picks an ``m`` chunk and an ``n`` chunk on the host):

* the activations in blocks of rows.  One block is resident in VTCM at a
  time, so VTCM does not grow with the token count;
* under each block, all of the weights, streamed in chunks of rows.

Every weight row therefore streams once per activation block, and the layout
(:func:`layout`, :func:`hmx_layout`) takes the fewest blocks the budget
(``hxl.vtcm_budget()``) allows, then the widest weight chunk.

``make_kernel``, per activation block:

* worker 0 copies the block of ``X`` to shared VTCM;
* the team splits the weight rows into chunks of ``nb``; each chunk streams
  DDR -> VTCM, every (weight row, activation row) pair is one dot product
  (qf32 multiply-accumulate over ``K``, then a lane reduction), and the
  ``rows x nb`` result block streams back into columns ``n0 .. n0+nb`` of the
  block's rows of ``Y`` with one strided 2-D DMA.

``make_hmx_kernel`` is the HMX path (``matmul-hmx-f16.c``,
``hmx_f16_mm_2d_pipelined``).  Per activation block of whole 32-row tiles:

* the block's activations stream DDR -> VTCM a slice of columns at a time and
  the team turns each slice into fp16 tiles while the next one is in flight;
  only the fp16 tiles of one block stay, the f32 rows pass through two small
  slots;
* the weights arrive pre-tiled (the host repack, ``htp-repack.cpp``) and
  stream through VTCM a chunk of ``nc`` column tiles at a time.  Each chunk
  is one HMX job; HVX turns the output tiles of job ``t - 1`` back into f32
  rows of ``Y`` while HMX runs job ``t``, and the weight DMA of a later chunk
  overlaps both.  Quantized weights (``Q4_0`` / ``Q8_0`` in llama.cpp's tiled
  format) stream the same way and HVX dequantizes each chunk into fp16 tiles
  before its job starts, while HMX still runs the previous one.

As in llama.cpp, one thread drives HMX and the DMA, and the whole team does
the HVX work: the activation tiles, the dequantization and the output
conversion are each split over the workers.  Between two activation blocks
the ring drains: the last jobs of a block retire before the next block's
activations replace the tiles they read.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import dataclasses

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon import quant
from tvm_tirx.backend.hexagon.kernels import blocking
from tvm_tirx.backend.hexagon.lite import idioms as hi

#: Weight rows per stream task that :func:`layout` tries, widest first.
NB_CHOICES = (8, 4, 2, 1)


@dataclasses.dataclass(frozen=True)
class Layout:
    """How :func:`make_kernel` cuts a product to fit VTCM."""

    #: Activation rows resident in VTCM at a time.
    m_block: int
    #: Weight rows per stream task.
    nb: int
    #: Activation blocks: every weight row streams this many times.
    blocks: int
    #: VTCM bytes of the kernel.
    vtcm: int


def layout(
    m: int,
    n: int,
    k: int,
    *,
    nb: int | None = None,
    m_block: int | None = None,
    workers: int = 6,
    budget: int | None = None,
) -> Layout:
    """The blocks :func:`make_kernel` uses for ``Y (m x n) = X (m x k) @ W (n x k)^T``.

    ``budget`` is the VTCM to plan with (default ``hxl.vtcm_budget()``).  The
    fewest activation blocks win, then the most weight rows per task; ``nb``
    or ``m_block`` fix one of the two.  When nothing fits, the smallest layout
    comes back and tracing the kernel reports the buffers.
    """
    if nb is not None and (nb < 1 or n % nb):
        raise ValueError(f"n={n} must be a multiple of the weight block nb={nb}")
    if m_block is not None and m_block < 1:
        raise ValueError(f"m_block={m_block}: a block holds at least one activation row")
    budget = hxl.vtcm_budget() if budget is None else budget

    def size(mb, c):
        return hxl.vtcm_bytes((mb, k), "float32") + workers * (
            hxl.vtcm_bytes((c, k), "float32", stages=2)
            + hxl.vtcm_bytes((mb, c), "float32", stages=2)
        )

    def plan(mb, c):
        return Layout(mb, c, -(-m // mb), size(mb, c))

    choices = [nb] if nb is not None else [c for c in NB_CHOICES if n % c == 0]
    best = None
    for c in choices:
        if m_block is not None:
            mb = min(m, m_block)
        else:
            most = blocking.largest(m, lambda mb, c=c: size(mb, c) <= budget)  # size grows with mb
            if not most:
                continue
            mb = blocking.balanced(m, most)
        cand = plan(mb, c)
        if best is None or (cand.blocks, -cand.nb) < (best.blocks, -best.nb):
            best = cand
    return best or plan(1, choices[-1])


def make_kernel(
    m: int,
    n: int,
    k: int,
    *,
    nb: int | None = None,
    m_block: int | None = None,
    workers: int = 6,
    budget: int | None = None,
):
    """``Y (m x n) = X (m x k) @ W (n x k)^T`` in float32; ``k % 32 == 0``.

    ``nb`` (weight rows per stream task, a divisor of ``n``) and ``m_block``
    (activation rows resident at a time) default to :func:`layout`'s choice
    for ``budget`` bytes of VTCM.
    """
    plan = layout(m, n, k, nb=nb, m_block=m_block, workers=workers, budget=budget)
    mb, nb = plan.m_block, plan.nb
    n_blocks = n // nb

    @hxl.kernel()
    def matmul(
        W: hxl.Tensor((n, k), "float32"),
        X: hxl.Tensor((m, k), "float32"),
        Y: hxl.Tensor((m, n), "float32"),
    ):
        x_vtcm = hxl.vtcm((mb, k), "float32", name="x")  # shared by the team
        hxl.device_entry(workers=workers)
        w_slots = hxl.vtcm((nb, k), "float32", stages=2, name="w")
        y_slots = hxl.vtcm((mb, nb), "float32", stages=2, name="y")
        begin, count = hi.split(n_blocks)

        def block(row0, nrows, more):
            """Rows ``row0 .. row0 + nrows - 1`` of ``X`` against all of ``W``."""
            hi.copy_shared(hxl.rows(x_vtcm, 0, nrows), hxl.rows(X, row0, nrows))

            def compute(t, ins, outs):
                (w,), (y,) = ins, outs
                with hxl.serial(nb) as j, hxl.serial(nrows) as i:
                    acc = hi.row_reduce(hi.mac_qf32, hi.zero(), [w[j], x_vtcm[i]])
                    y.store(i, j, hi.lane0(hi.reduce_sum_f32(hi.from_qf32(acc))))

            hxl.stream(
                count,
                loads=[(w_slots, lambda t: hxl.rows(W, (begin + t) * nb, nb))],
                stores=[(y_slots, lambda t: hxl.rows(Y, row0, nrows, cols=((begin + t) * nb, nb)))],
                compute=compute,
            )
            if more:  # every worker is done with these rows before worker 0 replaces them
                hxl.barrier()

        blocking.for_blocks(m, mb, block)

    return matmul


TILE = 32


WEIGHTS = ("f16", *quant.FORMATS)

#: Bytes of one f32 slot of the activation stream: a block's rows, this many
#: bytes of columns at a time (two slots; the slices become fp16 tiles).
ACT_SLOT_BYTES = 128 * 1024


@dataclasses.dataclass(frozen=True)
class HmxLayout:
    """How :func:`make_hmx_kernel` cuts a product to fit VTCM."""

    #: Activation row tiles (32 rows each) resident in VTCM at a time.
    m_tiles: int
    #: Output column tiles per HMX job (a weight chunk is ``nc`` x all of ``k``).
    nc: int
    #: Dot tiles (32 columns each) per DMA slice of the activations.
    act_tiles: int
    #: Activation blocks: every weight tile streams this many times.
    blocks: int
    #: VTCM bytes of the kernel.
    vtcm: int


def _hmx_sizes(mct, nc, kct, kt, weights, depth, w16_stages):
    """The VTCM buffers of :func:`make_hmx_kernel`, in bytes, by name."""
    sizes = {
        "act": hxl.hmx_tiles_bytes(mct * kt),
        "x": hxl.vtcm_bytes((mct * TILE, kct * TILE), "float32", stages=2),
        "scales": hxl.vtcm_bytes((128,), "float16", align=256),
        "y": hxl.vtcm_bytes((mct * TILE, nc * TILE), "float32", stages=depth),
        "out": hxl.hmx_tiles_bytes(mct * nc, stages=2),
    }
    if weights == "f16":
        sizes["w"] = hxl.hmx_tiles_bytes(nc * kt, stages=depth)
    else:
        sizes["wq"] = hxl.vtcm_bytes(
            (nc * kt, quant.TILE_BYTES[weights]),
            "uint8",
            stages=depth,
            pitch=quant.TILE_PITCH[weights],
        )
        sizes["w16"] = hxl.hmx_tiles_bytes(nc * kt, stages=w16_stages)
    return sizes


def hmx_layout(
    m: int,
    n: int,
    k: int,
    *,
    weights: str = "f16",
    nc: int | None = None,
    m_block: int | None = None,
    act_cols: int | None = None,
    depth: int = 3,
    w16_stages: int = 2,
    budget: int | None = None,
) -> HmxLayout:
    """The blocks :func:`make_hmx_kernel` uses for ``m`` tokens, ``n`` outputs, ``k``.

    ``budget`` is the VTCM to plan with (default ``hxl.vtcm_budget()``).  The
    fewest activation blocks win, then two column tiles per job over one;
    ``nc``, ``m_block`` (rows, a multiple of 32) and ``act_cols`` (columns per
    activation slice, a multiple of 32) fix a choice.  When nothing fits, the
    smallest layout comes back and tracing the kernel reports the buffers.
    """
    if weights not in WEIGHTS:
        raise ValueError(f"unknown weights {weights!r}; expected one of {WEIGHTS}")
    if n % TILE or (nc is not None and (nc < 1 or n % (TILE * nc))):
        raise ValueError(f"n={n} must be a multiple of {TILE * (nc or 1)}")
    if k % TILE and weights != "f16":
        raise ValueError(f"k={k}: {weights} weights come in blocks of 32, k must be a multiple")
    if m_block is not None and (m_block < TILE or m_block % TILE):
        raise ValueError(f"m_block={m_block} must be whole 32-row tiles")
    mt, kt = -(-m // TILE), -(-k // TILE)
    if act_cols is not None and (act_cols < TILE or act_cols % TILE or act_cols > kt * TILE):
        raise ValueError(f"act_cols={act_cols} must be whole 32-column tiles of k={k}")
    budget = hxl.vtcm_budget() if budget is None else budget

    def plan(mct, c):
        if act_cols is not None:
            kct = act_cols // TILE
        else:
            kct = max(1, min(kt, ACT_SLOT_BYTES // (mct * TILE * TILE * 4)))
        total = sum(_hmx_sizes(mct, c, kct, kt, weights, depth, w16_stages).values())
        return HmxLayout(mct, c, kct, -(-mt // mct), total)

    choices = [nc] if nc is not None else [c for c in (2, 1) if n % (TILE * c) == 0]
    best = None
    for c in choices:
        if m_block is not None:
            mct = min(mt, m_block // TILE)
        else:
            most = blocking.first_fit(mt, lambda mct, c=c: plan(mct, c).vtcm <= budget)
            if not most:
                continue
            mct = blocking.balanced(mt, most)
            if plan(mct, c).vtcm > budget:  # the slice width steps with the block
                mct = most
        cand = plan(mct, c)
        if best is None or (cand.blocks, -cand.nc) < (best.blocks, -best.nc):
            best = cand
    return best or plan(1, choices[-1])


def make_hmx_kernel(
    m: int,
    n: int,
    k: int,
    *,
    weights: str = "f16",
    nc: int | None = None,
    m_block: int | None = None,
    act_cols: int | None = None,
    depth: int = 3,
    w16_stages: int = 2,
    workers: int = 6,
    budget: int | None = None,
):
    """``Y (m x n) = X (m x k) @ W (n x k)^T`` on HMX: f32 activations, fp16 or quantized weights.

    ``Wt`` is ``W`` tiled by the host (:func:`hmx_inputs`): ``n/32 x ceil(k/32)``
    tiles, column tile major, either fp16 tiles in HMX layout (``weights="f16"``)
    or llama.cpp's ``q4_0`` / ``q8_0`` tiles (``hexagon.quant``) as its repacked
    tensor holds them: 576 / 1088 bytes each, back to back (the DMA pads each
    to 640 / 1152 bytes in VTCM, as llama.cpp's does).  ``n`` must
    be a multiple of 32 (of ``32 * nc``).  fp16 weights take any ``k``: the
    host pads ``W`` with zero columns to whole tiles, as llama.cpp pads flat
    weights in VTCM (``HTP_MM_FLAG_PAD_K``), and the last activation tile
    gets zeros past ``k``; quantized weights come in blocks of 32 along ``k``.

    The activations go in blocks of whole 32-row tiles (the last tile padded
    with zero rows), :func:`hmx_layout`'s choice for ``budget`` bytes of VTCM
    unless ``nc`` (column tiles per HMX job), ``m_block`` (rows per block)
    and ``act_cols`` (columns per activation slice) say otherwise.  Per block:

    * a shared ``hxl.stream`` over the slices of the block's columns: worker 0
      moves a slice of f32 rows into one of two slots, the team turns it into
      fp16 tiles while the next slice is in flight;
    * the chunk loop over the weights, a two-stage shared ``hxl.stream``, one
      barrier per stage:

      0. the team dequantizes chunk ``t`` into fp16 tiles ``w16[t % 2]``
         (quantized weights only); behind the next barrier worker 0 pushes
         HMX job ``t`` into output buffer ``t % 2`` and returns at once;
      1. one iteration later worker 0 pops job ``t``; behind that barrier it
         pushes job ``t + 1``, and the team converts job ``t``'s tiles while
         HMX computes the next chunk.

    Worker 0 drives HMX and every DMA (the chip has one HMX unit with one job
    queue); the ``workers`` HVX threads share the conversions, as llama.cpp
    runs them with ``work_queue_run``.

    ``depth=3`` (one slot more than the stages, the least a shared stream
    takes) lets the weight DMA of a chunk run under the iteration before it.
    ``w16_stages=1`` plants the bug of one dequant buffer (the harness reports
    it).
    """
    plan = hmx_layout(
        m,
        n,
        k,
        weights=weights,
        nc=nc,
        m_block=m_block,
        act_cols=act_cols,
        depth=depth,
        w16_stages=w16_stages,
        budget=budget,
    )
    mct, nc, kct = plan.m_tiles, plan.nc, plan.act_tiles
    kt, n_chunks = -(-k // TILE), n // (TILE * nc)
    full, tail = divmod(k, TILE)  # whole dot tiles; columns of the padded last one
    rows = mct * TILE  # activation rows of a block, with the padding of its last tile
    quantized = weights != "f16"
    if quantized:
        w_type = hxl.Tensor((n // TILE * kt, quant.TILE_BYTES[weights]), "uint8")
    else:
        w_type = hxl.Tensor((n // TILE * kt, 1024), "float16")

    @hxl.kernel()
    def matmul_hmx(Wt: w_type, X: hxl.Tensor((m, k), "float32"), Y: hxl.Tensor((m, n), "float32")):
        # Every buffer is shared by the team: allocated before the entry.
        x_slots = hxl.vtcm((rows, kct * TILE), "float32", stages=2, name="x")
        act = hxl.hmx_tiles(mct * kt, name="act")  # one block's activations, [r][d]
        scales = hxl.vtcm((128,), "float16", name="scales", align=256)
        if quantized:
            w_slots = hxl.vtcm(  # tiles back to back in DDR, a vector apart here
                (nc * kt, quant.TILE_BYTES[weights]),
                "uint8",
                stages=depth,
                pitch=quant.TILE_PITCH[weights],
                name="wq",
            )
            w16 = hxl.hmx_tiles(nc * kt, stages=w16_stages, name="w16")  # job t reads w16[t % 2]
        else:
            w_slots = hxl.hmx_tiles(nc * kt, stages=depth, name="w")
        y_slots = hxl.vtcm((rows, nc * TILE), "float32", stages=depth, name="y")
        out = hxl.hmx_tiles(mct * nc, stages=2, name="out")  # job t writes out[t % 2]
        hxl.device_entry(workers=workers)

        with hxl.leader():
            hi.hmx_scales(scales)

        def tiles_of(row0, nrows, mt, first, width, count, columns=None):
            """Dot tiles ``first ..`` of the block, ``count`` slices of ``width`` tiles:
            DDR -> an f32 slot -> fp16 tiles ``act[r][d]``.  ``columns`` moves
            fewer columns than the slice is wide (the padded last tile)."""

            def convert(t, ins, outs):
                hi.tiles_from_rows(
                    act,
                    ins[0],
                    mt,
                    width,
                    index=lambda r, c: r * kt + first + t * width + c,
                    parallel=True,
                )

            def cols(t):
                wide = width * TILE if columns is None else columns
                return hxl.rows(X, row0, nrows, cols=((first + t * width) * TILE, wide))

            hxl.stream(count, loads=[(x_slots, cols)], compute=convert, shared=True)

        def block(row0, nrows, _more):
            """Rows ``row0 .. row0 + nrows - 1`` of ``X`` against all of ``Wt``."""
            mt = -(-nrows // TILE)
            if nrows < mt * TILE:  # the zero rows that fill the last tile, in both slots
                with hxl.leader():
                    with hxl.serial(2) as s, hxl.serial(nrows, mt * TILE) as i:
                        with hxl.serial(kct) as d:
                            x_slots[s].vstore(i, d * TILE, hi.splat_f32(0.0))
            whole, rest = divmod(full, kct)
            if whole:
                tiles_of(row0, nrows, mt, 0, kct, whole)
            if rest:  # the columns that do not fill a slice
                tiles_of(row0, nrows, mt, whole * kct, rest, 1)
            if tail:  # k columns end inside a tile: zeros past k, as in the weights
                with hxl.leader():
                    with hxl.serial(2) as s, hxl.serial(mt * TILE) as i:
                        x_slots[s].vstore(i, 0, hi.splat_f32(0.0))
                tiles_of(row0, nrows, mt, full, 1, 1, columns=tail)

            def dequantize(t, ins, outs):  # the team: chunk t's weights -> fp16 tiles
                with hxl.parallel(nc * kt) as i:
                    hi.dequant_tile(w16[t % w16_stages], i, ins[0], i, weights)

            def start(t, ins, outs):  # worker 0: HMX job t
                w = w16[t % w16_stages] if quantized else ins[0]
                hxl.hexagon.hmx_push(
                    out[t % 2].ptr(0, 0), act.ptr(0, 0), w.ptr(0, 0), scales.ptr(0), mt, nc, kt
                )

            def wait(t, ins, outs):  # worker 0, one iteration later
                hxl.hexagon.hmx_pop()

            def convert(t, ins, outs):  # the team: job t's tiles -> f32 rows
                hi.rows_from_tiles(outs[0], out[t % 2], mt, nc, parallel=True)

            # A shared stream ends at a barrier with every job retired, so the next
            # block may replace the activation tiles.
            hxl.stream(
                n_chunks,
                loads=[(w_slots, lambda t: hxl.rows(Wt, t * nc * kt, nc * kt))],
                stores=[
                    (y_slots, lambda t: hxl.rows(Y, row0, nrows, cols=(t * nc * TILE, nc * TILE)))
                ],
                stages=[
                    hxl.stage(dequantize if quantized else None, after=start),
                    hxl.stage(convert, before=wait),
                ],
                depth=depth,
                shared=True,
            )

        blocking.for_blocks(m, rows, block)

    return matmul_hmx


def hmx_inputs(m: int, n: int, k: int, seed: int = 0, *, weights: str = "f16"):
    """Inputs of :func:`make_hmx_kernel`: ``W`` tiled as the host repacks it.

    ``weights="f16"``: fp16 tiles in HMX layout; ``"q4_0"`` / ``"q8_0"``: ``W``
    quantized with ggml's reference quantizer, in llama.cpp's tiled format.
    """
    from tvm_tirx.backend.hexagon import hmx  # pylint: disable=import-outside-toplevel

    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, k))
    if weights == "f16":  # k padded with zeros to whole tiles, as llama.cpp pads it
        padded = np.zeros((n, -(-k // TILE) * TILE))
        padded[:, :k] = w
        wt = hmx.tiles_from_matrix(padded.astype(np.float16).T, transpose=True)
    else:
        wt = quant.tiles(*quant.quantize(w, weights), weights)
    return {
        "Wt": wt,
        "X": rng.standard_normal((m, k)).astype(np.float32),
        "Y": np.zeros((m, n), np.float32),
    }


def hmx_reference(Wt, X, *, weights: str = "f16", **_):
    """fp16 inputs, f32 accumulate, fp16 output tiles: what the HMX jobs compute.

    Quantized weights enter as the dequantizer leaves them, ``fp16(q * d)``.
    """
    from tvm_tirx.backend.hexagon import hmx  # pylint: disable=import-outside-toplevel

    k = X.shape[1]
    kt = -(-k // TILE)
    if weights == "f16":
        # Tile c * kt + d is block (d, c) of W^T, i.e. W^T[32d:32d+32, 32c:32c+32].
        w_t = np.block(
            [[hmx.from_tile(Wt[c * kt + d]) for c in range(Wt.shape[0] // kt)] for d in range(kt)]
        )[:k]
    else:
        n = Wt.shape[0] // kt * TILE
        w_t = quant.dequantize(*quant.untile(Wt, weights, n, k)).T
    x16 = X.astype(np.float16).astype(np.float32)
    return {"Y": (x16 @ w_t.astype(np.float32)).astype(np.float16).astype(np.float32)}


#: Bytes of A rows one batched task streams at most (a slot; two are in flight).
BATCHED_SLOT_BYTES = 64 * 1024


def a_rows(m: int, k: int, n_mats: int, a_cols: int, a_stride: int) -> int:
    """Rows of the ``a_cols``-wide operand that holds ``n_mats`` matrices of ``m x k``."""
    last = (n_mats - 1) * a_stride + (m - 1) * a_cols + k  # one past the last element
    return -(-last // a_cols)


def make_batched(
    m: int,
    n: int,
    k: int,
    *,
    batches: int,
    ratio: int = 1,
    a_cols: int | None = None,
    a_stride: int | None = None,
    m_block: int | None = None,
    workers: int = 6,
):
    """ggml's batched ``mul_mat`` with broadcast, f16 ``A``: ``Y[b] = X[b] @ A[b // ratio]^T``.

    ``batches`` activation matrices ``X[b]`` (``n x k``, f32) and ``batches /
    ratio`` weight matrices ``A[q]`` (``m x k``, f16): ggml's ``ne12 = ratio *
    ne02`` broadcast, as grouped-query attention multiplies one K or V head by
    ``ratio`` query heads.  ``A`` is an ``a_cols``-wide operand: row ``i`` of
    matrix ``q`` starts ``q * a_stride + i * a_cols`` elements in (ggml's ``nb2``
    and ``nb1`` of a permuted or viewed ``src0``: KQ of a K cache stored token
    by token, ``[0, 2, 1, 3]``; KQV of a V cache with rows of ``2 * n_kv``).
    Default: contiguous matrices.  ``X`` is ``batches * n x k``, ``Y``
    ``batches * n x m`` (rows ``b * n + t``).

    All of ``X`` sits in shared VTCM (worker 0 copies it); the team splits
    ``(q, block of A rows)`` tasks; each block streams in, and one pass over an
    ``A`` row folds the ``ratio * n`` dot products it takes part in
    (``row_reduce`` with that many accumulators, f16 widened to f32), each
    reduced over its lanes and stored into a ``ratio * n x block`` tile that
    goes to ``Y`` as one DMA window.  This is the HVX path of a matrix-vector
    product (llama.cpp's ``flat_vec_dot_f16_f32``); HMX takes 32-row tiles of
    activations, mostly empty here.
    """
    if batches % ratio:
        raise ValueError(
            f"{batches} activation matrices do not share {batches // ratio or 1} weights"
        )
    n_mats, rows_per = batches // ratio, ratio * n
    a_cols = k if a_cols is None else a_cols
    a_stride = m * a_cols if a_stride is None else a_stride
    if any((q * a_stride) % a_cols + k > a_cols for q in range(n_mats)):
        raise ValueError(f"a row of k={k} from column {a_stride} % {a_cols} leaves the operand")
    budget = hxl.vtcm_budget()
    x_bytes = hxl.vtcm_bytes((batches * n, k), "float32")

    def size(mb):
        return x_bytes + workers * (
            hxl.vtcm_bytes((mb, k), "float16", stages=2)
            + hxl.vtcm_bytes((rows_per, mb), "float32", stages=2)
        )

    most = blocking.largest(m, lambda mb: size(mb) <= budget)
    slot = max(1, BATCHED_SLOT_BYTES // (hxl.vtcm_bytes((1, k), "float16")))
    mb = m_block or blocking.balanced(m, max(1, min(most or 1, slot)))
    n_blocks = -(-m // mb)

    @hxl.kernel()
    def batched(
        A: hxl.Tensor((a_rows(m, k, n_mats, a_cols, a_stride), a_cols), "float16"),
        X: hxl.Tensor((batches * n, k), "float32"),
        Y: hxl.Tensor((batches * n, m), "float32"),
    ):
        x_all = hxl.vtcm((batches * n, k), "float32", name="x")  # shared: every task reads it
        hxl.device_entry(workers=workers)
        hi.copy_shared(hxl.rows(x_all, 0, batches * n), hxl.rows(X, 0, batches * n))
        begin, count = hi.split(n_mats * n_blocks)

        def task(t):  # matrix, first row, rows
            g = begin + t
            q, i0 = g // n_blocks, (g % n_blocks) * mb
            return q, i0, (mb if m % mb == 0 else hxl.min(mb, m - i0))

        def a_src(t):
            q, i0, nr = task(t)
            base = q * a_stride
            return hxl.rows(A, base // a_cols + i0, nr, cols=(base % a_cols, k))

        def y_dst(t):
            q, i0, nr = task(t)
            return hxl.rows(Y, q * rows_per, rows_per, cols=(i0, nr))

        def fold(accs, a, *xs):
            return tuple(hi.add_f32(acc, hi.mul_f32(a, x)) for acc, x in zip(accs, xs))

        def compute(t, ins, outs):
            q, _, nr = task(t)
            xs = [x_all[q * rows_per + j] for j in range(rows_per)]
            with hxl.serial(nr) as r:
                zeros = tuple(hi.splat_f32(0.0) for _ in range(rows_per))
                accs = hi.row_reduce(fold, zeros, [ins[0][r], *xs], compute="float32")
                accs = accs if isinstance(accs, tuple) else (accs,)
                for j, acc in enumerate(accs):
                    hi.store_lane(outs[0][j], r, hi.reduce_sum_f32(acc))

        hxl.stream(
            count,
            loads=[(hxl.vtcm((mb, k), "float16", stages=2, name="a"), a_src)],
            stores=[(hxl.vtcm((rows_per, mb), "float32", stages=2, name="y"), y_dst)],
            compute=compute,
        )

    return batched


def batched_inputs(m, n, k, *, batches, ratio=1, a_cols=None, a_stride=None, seed=0):
    rng = np.random.default_rng(seed)
    a_cols = k if a_cols is None else a_cols
    a_stride = m * a_cols if a_stride is None else a_stride
    rows = a_rows(m, k, batches // ratio, a_cols, a_stride)
    return {
        "A": rng.standard_normal((rows, a_cols)).astype(np.float16),
        "X": rng.standard_normal((batches * n, k)).astype(np.float32),
        "Y": np.zeros((batches * n, m), np.float32),
    }


def batched_reference(m, n, k, *, batches, ratio=1, a_cols=None, a_stride=None):
    """The matrices taken out of ``A`` element by element, then multiplied in float64."""
    a_cols = k if a_cols is None else a_cols
    a_stride = m * a_cols if a_stride is None else a_stride

    def ref(A, X, Y, **_):
        flat = A.reshape(-1).astype(np.float64)
        x = X.astype(np.float64).reshape(batches, n, k)
        out = np.empty((batches, n, m))
        i, j = np.arange(m)[:, None], np.arange(k)[None, :]
        for b in range(batches):
            a = flat[(b // ratio) * a_stride + i * a_cols + j]  # m x k
            out[b] = x[b] @ a.T
        return {"Y": out.reshape(Y.shape).astype(np.float32)}

    return ref


def reference(W, X, **_):
    return {"Y": (X.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32)}


def inputs(m: int, n: int, k: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    return {
        "W": rng.standard_normal((n, k)).astype(np.float32),
        "X": rng.standard_normal((m, k)).astype(np.float32),
        "Y": np.zeros((m, n), np.float32),
    }
