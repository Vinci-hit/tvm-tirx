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
from tvm_tirx.ir import IntImm, prim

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
    m: int | None,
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
    max_m: int = 512,
) -> HmxLayout:
    """The blocks :func:`make_hmx_kernel` uses for ``m`` tokens, ``n`` outputs, ``k``.

    ``m=None`` plans a runtime-dynamic kernel sized to hold up to ``max_m``
    tokens per block (or ``m_block`` when specified) within ``budget`` bytes of
    VTCM.  ``budget`` is the VTCM to plan with (default ``hxl.vtcm_budget()``).
    The fewest activation blocks win, then two column tiles per job over one;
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
    if m is None:
        if not isinstance(max_m, int) or max_m < 1:
            raise ValueError(f"max_m={max_m!r} must be a positive int")
        plan_m = max(max_m, m_block or 0)
    else:
        if not isinstance(m, int) or m < 1:
            raise ValueError(f"m={m!r} must be a positive int or None")
        plan_m = m
    mt, kt = -(-plan_m // TILE), -(-k // TILE)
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
            mct = m_block // TILE if m is None else min(mt, m_block // TILE)
        else:
            most = blocking.first_fit(mt, lambda mct, c=c: plan(mct, c).vtcm <= budget)
            if not most:
                continue
            mct = most if m is None else blocking.balanced(mt, most)
            if plan(mct, c).vtcm > budget:  # the slice width steps with the block
                mct = most
        cand = plan(mct, c)
        if best is None or (cand.blocks, -cand.nc) < (best.blocks, -best.nc):
            best = cand
    return best or plan(1, choices[-1])


def make_hmx_kernel(
    m: int | None,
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
    max_m: int = 512,
):
    """``Y (m x n) = X (m x k) @ W (n x k)^T`` on HMX: f32 activations, fp16 or quantized weights.

    Pass ``m=None`` for a runtime-dynamic token count (read from ``X`` and
    ``Y``'s leading axis; VTCM block size planned for up to ``max_m`` rows).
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
    dynamic_m = m is None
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
        max_m=max_m,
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
    m_sym = hxl.dynamic("m", "int32") if dynamic_m else m

    @hxl.kernel()
    def matmul_hmx(
        Wt: w_type,
        X: hxl.Tensor((m_sym, k), "float32"),
        Y: hxl.Tensor((m_sym, n), "float32"),
    ):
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
            is_static = isinstance(nrows, int)
            mt = -(-nrows // TILE) if is_static else hi.let((nrows + TILE - 1) // TILE, name="mt")
            if is_static:
                if nrows < mt * TILE:  # the zero rows that fill the last tile, in both slots
                    with hxl.leader():
                        with hxl.serial(2) as s, hxl.serial(nrows, mt * TILE) as i:
                            with hxl.serial(kct) as d:
                                x_slots[s].vstore(i, d * TILE, hi.splat_f32(0.0))
            else:
                with hxl.if_(nrows < mt * TILE):
                    with hxl.then_():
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

        blocking.for_blocks(m_sym, rows, block)

    return matmul_hmx


W8A8_ROW_TILE = 64
W8A8_KGROUP_TILES = 64
W8A8_ACT_ROWS_CHOICES = (64, 32, 16, 8, 4)


@dataclasses.dataclass(frozen=True)
class W8A8Layout:
    """How :func:`make_w8a8_kernel` cuts a product to fit VTCM."""

    #: Activation 64-row tiles resident in VTCM at a time.
    m_tiles_64: int
    #: Output 32-column tiles per HMX job (even pairs use 64-col deep loads).
    nc: int
    #: Activation f32 rows per DMA slice during quantization (divides 64, multiple of 4).
    act_rows: int
    #: Activation blocks: every weight tile streams this many times.
    blocks: int
    #: VTCM bytes of the kernel.
    vtcm: int


def _w8a8_sizes(mct64, nc, act_rows, kt, weights, depth, w_i8_stages):
    """The VTCM buffers of :func:`make_w8a8_kernel`, in bytes, by name."""
    n_groups = -(-kt // W8A8_KGROUP_TILES)
    k_slot_cols = min(kt, W8A8_KGROUP_TILES) * TILE
    w_i8_tiles = (nc * kt + 1) & ~1
    return {
        "x": hxl.vtcm_bytes((act_rows, k_slot_cols), "float32", stages=2),
        "act": hxl.vtcm_bytes((mct64 * kt, 2048), "uint8", align=2048),
        "act_scales": hxl.vtcm_bytes((n_groups, mct64 * W8A8_ROW_TILE), "int32"),
        "wq": hxl.vtcm_bytes(
            (nc * kt, quant.TILE_BYTES[weights]),
            "uint8",
            stages=depth,
            pitch=quant.TILE_PITCH[weights],
        ),
        "w_i8": hxl.vtcm_bytes((w_i8_tiles, 1024), "uint8", stages=w_i8_stages, align=2048),
        "w_scales": hxl.vtcm_bytes((nc * n_groups, TILE), "float32", stages=2),
        "w_bias": hxl.vtcm_bytes((nc * n_groups * 4, TILE), "int32", stages=2, align=256),
        "out": hxl.vtcm_bytes((n_groups * mct64 * nc * 2, 2048), "uint8", stages=2, align=2048),
        "y": hxl.vtcm_bytes((mct64 * W8A8_ROW_TILE, nc * TILE), "float32", stages=depth),
    }


def w8a8_layout(
    m: int | None,
    n: int,
    k: int,
    *,
    weights: str = "q4_0",
    nc: int | None = None,
    m_block: int | None = None,
    act_rows: int | None = None,
    depth: int = 3,
    w_i8_stages: int = 2,
    budget: int | None = None,
    max_m: int = 512,
) -> W8A8Layout:
    """Plan the VTCM layout for :func:`make_w8a8_kernel` (W8A8 int8 HMX).

    Prefers paired even ``nc`` (64-col HMX deep loads = 2x MAC throughput) over
    unpaired ``nc=1``, then minimizes activation blocks (weight passes), then
    maximizes ``nc`` and ``act_rows``.
    """
    if weights not in quant.FORMATS:
        raise ValueError(f"W8A8 weights must be one of {quant.FORMATS}, got {weights!r}")
    if n % TILE or (nc is not None and (nc < 1 or n % (TILE * nc))):
        raise ValueError(f"n={n} must be a multiple of {TILE * (nc or 1)}")
    if k % TILE or k < TILE:
        raise ValueError(f"k={k}: {weights} weights come in blocks of 32, k must be a multiple")
    if m_block is not None and (m_block < W8A8_ROW_TILE or m_block % W8A8_ROW_TILE):
        raise ValueError(f"m_block={m_block} must be whole 64-row tiles")
    if act_rows is not None and act_rows not in W8A8_ACT_ROWS_CHOICES:
        raise ValueError(f"act_rows={act_rows} must be one of {W8A8_ACT_ROWS_CHOICES}")
    if m is None:
        if not isinstance(max_m, int) or max_m < 1:
            raise ValueError(f"max_m={max_m!r} must be a positive int")
        plan_m = max(max_m, m_block or 0)
    else:
        if not isinstance(m, int) or m < 1:
            raise ValueError(f"m={m!r} must be a positive int or None")
        plan_m = m
    mt64, kt = -(-plan_m // W8A8_ROW_TILE), k // TILE
    budget = hxl.vtcm_budget() if budget is None else budget

    def best_act_rows(mct64, c):
        if act_rows is not None:
            return act_rows
        for ar in W8A8_ACT_ROWS_CHOICES:
            if sum(_w8a8_sizes(mct64, c, ar, kt, weights, depth, w_i8_stages).values()) <= budget:
                return ar
        return None

    def make_plan(mct64, c, ar):
        vtcm = sum(_w8a8_sizes(mct64, c, ar, kt, weights, depth, w_i8_stages).values())
        return W8A8Layout(mct64, c, ar, -(-mt64 // mct64), vtcm)

    if nc is not None:
        choice_groups = [[nc]]
    else:
        even = [c for c in (8, 4, 2) if n % (TILE * c) == 0 and (c <= 2 or n // (TILE * c) >= 4)]
        choice_groups = [even, [1]] if even else [[1]]

    for choices in choice_groups:
        best = None
        for c in choices:
            if m_block is not None:
                mct64 = (
                    m_block // W8A8_ROW_TILE if m is None else min(mt64, m_block // W8A8_ROW_TILE)
                )
                ar = best_act_rows(mct64, c)
                if ar is None:
                    ar = act_rows or W8A8_ACT_ROWS_CHOICES[-1]
                cand = make_plan(mct64, c, ar)
                if best is None or (cand.blocks, -cand.nc, -cand.act_rows) < (
                    best.blocks,
                    -best.nc,
                    -best.act_rows,
                ):
                    best = cand
                continue
            most = blocking.first_fit(mt64, lambda r, c=c: best_act_rows(r, c) is not None)
            if not most:
                continue
            mct64 = most if m is None else blocking.balanced(mt64, most)
            ar = best_act_rows(mct64, c)
            if ar is None:
                mct64 = most
                ar = best_act_rows(mct64, c)
            cand = make_plan(mct64, c, ar)
            if best is None or (cand.blocks, -cand.nc, -cand.act_rows) < (
                best.blocks,
                -best.nc,
                -best.act_rows,
            ):
                best = cand
        if best is not None:
            return best
    fallback_nc = nc if nc is not None else 1
    return make_plan(1, fallback_nc, act_rows or W8A8_ACT_ROWS_CHOICES[-1])


def make_w8a8_kernel(
    m: int | None,
    n: int,
    k: int,
    *,
    weights: str = "q4_0",
    nc: int | None = None,
    m_block: int | None = None,
    act_rows: int | None = None,
    depth: int = 3,
    w_i8_stages: int = 2,
    workers: int = 6,
    budget: int | None = None,
    max_m: int = 512,
):
    """``Y (m x n) = X (m x k) @ W (n x k)^T`` on W8A8 int8 HMX (``q4_0`` / ``q8_0``).

    Uses the exact same DDR tensor ABI (``Wt``, ``X``, ``Y``) as
    :func:`make_hmx_kernel` and :func:`make_decode_kernel`, while running
    Hexagon's ``HMX_W8A8_2D`` int8 matrix unit (64x32 uint8 activations, paired
    64-column int8 weights = 4x MACs/tile vs fp16 HMX and 2x smaller activation
    / weight VTCM footprint).  Supports both static ``m`` and runtime dynamic
    ``m=None`` (sized to ``max_m``).
    """
    H = hxl.hvx
    dynamic_m = m is None
    plan = w8a8_layout(
        m,
        n,
        k,
        weights=weights,
        nc=nc,
        m_block=m_block,
        act_rows=act_rows,
        depth=depth,
        w_i8_stages=w_i8_stages,
        budget=budget,
        max_m=max_m,
    )
    mct64, nc, slice_rows = plan.m_tiles_64, plan.nc, plan.act_rows
    kt = k // TILE
    n_groups = -(-kt // W8A8_KGROUP_TILES)
    full_groups, tail_kt = divmod(kt, W8A8_KGROUP_TILES)
    n_chunks = n // (TILE * nc)
    rows = mct64 * W8A8_ROW_TILE
    k_slot_cols = min(kt, W8A8_KGROUP_TILES) * TILE
    w_i8_tiles = (nc * kt + 1) & ~1
    quads_per_slice = slice_rows // 4
    w_type = hxl.Tensor((n // TILE * kt, quant.TILE_BYTES[weights]), "uint8")
    m_sym = hxl.dynamic("m", "int32") if dynamic_m else m

    @hxl.kernel()
    def matmul_w8a8(
        Wt: w_type,
        X: hxl.Tensor((m_sym, k), "float32"),
        Y: hxl.Tensor((m_sym, n), "float32"),
    ):
        x_slots = hxl.vtcm((slice_rows, k_slot_cols), "float32", stages=2, name="x")
        act = hxl.vtcm((mct64 * kt, 2048), "uint8", align=2048, name="act")
        act_scales = hxl.vtcm((n_groups, rows), "int32", name="act_scales")
        w_slots = hxl.vtcm(
            (nc * kt, quant.TILE_BYTES[weights]),
            "uint8",
            stages=depth,
            pitch=quant.TILE_PITCH[weights],
            name="wq",
        )
        w_i8 = hxl.vtcm((w_i8_tiles, 1024), "uint8", stages=w_i8_stages, align=2048, name="w_i8")
        w_scales = hxl.vtcm((nc * n_groups, TILE), "float32", stages=2, name="w_scales")
        w_bias = hxl.vtcm((nc * n_groups * 4, TILE), "int32", stages=2, align=256, name="w_bias")
        out = hxl.vtcm((n_groups * mct64 * nc * 2, 2048), "uint8", stages=2, align=2048, name="out")
        y_slots = hxl.vtcm((rows, nc * TILE), "float32", stages=depth, name="y")
        hxl.device_entry(workers=workers)

        def quantize_groups(row0, nrows, n_active_slices, g_start, n_g, kt_cnt):
            """Stream and quantize ``n_g`` K-groups of ``kt_cnt`` K-tiles each."""
            k_cols = kt_cnt * TILE
            is_static = isinstance(nrows, int)
            whole_slices = is_static and (nrows % slice_rows == 0)

            def load_slice(t):
                g_off = t // n_active_slices if n_g > 1 else 0
                s = t % n_active_slices if n_g > 1 else t
                g = g_start + g_off
                sr0 = s * slice_rows
                if whole_slices:
                    nr = slice_rows
                elif is_static and n_active_slices == 1:
                    nr = nrows
                else:
                    nr = hxl.min(slice_rows, nrows - sr0)
                return hxl.rows(X, row0 + sr0, nr, cols=(g * W8A8_KGROUP_TILES * TILE, k_cols))

            def compute_slice(t, ins, _outs):
                g_off = hi.let(t // n_active_slices, name="g_off") if n_g > 1 else 0
                s = hi.let(t % n_active_slices, name="s") if n_g > 1 else t
                g = g_start + g_off
                kt_base = g * W8A8_KGROUP_TILES
                r_slice = hi.let(s * slice_rows, name="r_slice")
                rt = hi.let(r_slice // W8A8_ROW_TILE, name="rt")
                rg_base = hi.let((r_slice % W8A8_ROW_TILE) // 4, name="rg_base")
                tile_base = hi.let(rt * kt + kt_base, name="tbase")
                with hxl.parallel(quads_per_slice) as q:
                    r_abs = hi.let(r_slice + 4 * q, name="r_abs")
                    if whole_slices:
                        hi.w8a8_quantize_act_quad(
                            act,
                            act_scales,
                            ins[0],
                            tile_base=tile_base,
                            rg=rg_base + q,
                            g=g,
                            scale_row0=r_abs,
                            x_row0=4 * q,
                            kt_cnt=kt_cnt,
                            valid_rows=4,
                        )
                    else:
                        with hxl.if_(r_abs + 4 <= nrows):
                            with hxl.then_():
                                hi.w8a8_quantize_act_quad(
                                    act,
                                    act_scales,
                                    ins[0],
                                    tile_base=tile_base,
                                    rg=rg_base + q,
                                    g=g,
                                    scale_row0=r_abs,
                                    x_row0=4 * q,
                                    kt_cnt=kt_cnt,
                                    valid_rows=4,
                                )
                            with hxl.else_():
                                with hxl.if_(r_abs < nrows):
                                    with hxl.then_():
                                        hi.w8a8_quantize_act_quad(
                                            act,
                                            act_scales,
                                            ins[0],
                                            tile_base=tile_base,
                                            rg=rg_base + q,
                                            g=g,
                                            scale_row0=r_abs,
                                            x_row0=4 * q,
                                            kt_cnt=kt_cnt,
                                            valid_rows=nrows - r_abs,
                                        )
                                    with hxl.else_():
                                        v_zp = H.Vb_vsplat_R(0x80)
                                        with hxl.serial(kt_cnt) as k_i:
                                            act.vstore(tile_base + k_i, (rg_base + q) * 128, v_zp)
                                        for r_i in range(4):
                                            act_scales.store(g, r_abs + r_i, IntImm("int32", 0))

            hxl.stream(
                n_g * n_active_slices,
                loads=[(x_slots, load_slice)],
                compute=compute_slice,
                shared=True,
            )

        def block(row0, nrows, _more):
            """Rows ``row0 .. row0 + nrows - 1`` of ``X`` against all of ``Wt``."""
            is_static = isinstance(nrows, int)
            mt64 = (
                -(-nrows // W8A8_ROW_TILE)
                if is_static
                else hi.let((nrows + W8A8_ROW_TILE - 1) // W8A8_ROW_TILE, name="mt64")
            )
            n_active_slices = (
                -(-nrows // slice_rows)
                if is_static
                else hi.let((nrows + slice_rows - 1) // slice_rows, name="n_act_slices")
            )
            if full_groups:
                quantize_groups(row0, nrows, n_active_slices, 0, full_groups, W8A8_KGROUP_TILES)
            if tail_kt:
                quantize_groups(row0, nrows, n_active_slices, full_groups, 1, tail_kt)

            # Fill any trailing inactive 4-row quads inside the last 64-row tile with zp=0x80.
            pad_start_q = (
                n_active_slices * quads_per_slice
                if is_static
                else hi.let(n_active_slices * quads_per_slice, name="pad_q0")
            )
            total_q = mt64 * 16 if is_static else hi.let(mt64 * 16, name="total_q")

            def fill_pad_quads(pad_cnt):
                v_zp = H.Vb_vsplat_R(0x80)
                with hxl.parallel(pad_cnt) as pq:
                    q_abs = hi.let(pad_start_q + pq, name="q_abs")
                    rt = hi.let(q_abs // 16, name="pad_rt")
                    rg = hi.let(q_abs % 16, name="pad_rg")
                    with hxl.serial(kt) as k_i:
                        act.vstore(rt * kt + k_i, rg * 128, v_zp)
                    with hxl.serial(n_groups) as g_i:
                        for r_i in range(4):
                            act_scales.store(g_i, q_abs * 4 + r_i, IntImm("int32", 0))
                hxl.barrier()

            if is_static:
                if total_q > pad_start_q:
                    fill_pad_quads(total_q - pad_start_q)
            else:
                with hxl.if_(total_q > pad_start_q):
                    with hxl.then_():
                        fill_pad_quads(total_q - pad_start_q)

            def rescale_superblock(t, ins, ct, g, kt_cnt):
                kt_base = g * W8A8_KGROUP_TILES
                src_base = hi.let(ct * kt + kt_base, name="w_src_base")
                scale_idx = hi.let(ct * n_groups + g, name="w_sc_idx")
                bias_idx = hi.let(scale_idx * 4, name="w_b_idx")
                w_dst = w_i8[t % w_i8_stages]
                if nc == 1:
                    hi.w8a8_rescale_weight_superblock(
                        w_dst,
                        w_scales[t % 2],
                        w_bias[t % 2],
                        ins[0],
                        weights,
                        src_base=src_base,
                        dst_base=kt_base,
                        dst_stride=1,
                        scale_idx=scale_idx,
                        bias_idx=bias_idx,
                        kt_cnt=kt_cnt,
                    )
                elif nc % 2 == 0:
                    dst_base = hi.let(((ct // 2) * kt + kt_base) * 2 + (ct % 2), name="w_dst_base")
                    hi.w8a8_rescale_weight_superblock(
                        w_dst,
                        w_scales[t % 2],
                        w_bias[t % 2],
                        ins[0],
                        weights,
                        src_base=src_base,
                        dst_base=dst_base,
                        dst_stride=2,
                        scale_idx=scale_idx,
                        bias_idx=bias_idx,
                        kt_cnt=kt_cnt,
                    )
                else:
                    with hxl.if_(ct < nc - 1):
                        with hxl.then_():
                            dst_base = hi.let(
                                ((ct // 2) * kt + kt_base) * 2 + (ct % 2), name="w_dst_pair"
                            )
                            hi.w8a8_rescale_weight_superblock(
                                w_dst,
                                w_scales[t % 2],
                                w_bias[t % 2],
                                ins[0],
                                weights,
                                src_base=src_base,
                                dst_base=dst_base,
                                dst_stride=2,
                                scale_idx=scale_idx,
                                bias_idx=bias_idx,
                                kt_cnt=kt_cnt,
                            )
                        with hxl.else_():
                            dst_base = hi.let(ct * kt + kt_base, name="w_dst_odd")
                            hi.w8a8_rescale_weight_superblock(
                                w_dst,
                                w_scales[t % 2],
                                w_bias[t % 2],
                                ins[0],
                                weights,
                                src_base=src_base,
                                dst_base=dst_base,
                                dst_stride=1,
                                scale_idx=scale_idx,
                                bias_idx=bias_idx,
                                kt_cnt=kt_cnt,
                            )

            def rescale(t, ins, _outs):
                with hxl.parallel(nc * n_groups) as task:
                    ct = hi.let(task // n_groups, name="ct") if n_groups > 1 else task
                    g = hi.let(task % n_groups, name="g") if n_groups > 1 else 0
                    if tail_kt == 0:
                        rescale_superblock(t, ins, ct, g, W8A8_KGROUP_TILES)
                    elif full_groups == 0:
                        rescale_superblock(t, ins, ct, g, tail_kt)
                    else:
                        with hxl.if_(g < full_groups):
                            with hxl.then_():
                                rescale_superblock(t, ins, ct, g, W8A8_KGROUP_TILES)
                            with hxl.else_():
                                rescale_superblock(t, ins, ct, g, tail_kt)

            def start(t, _ins, _outs):
                hxl.hexagon.hmx_push_w8a8(
                    out[t % 2].ptr(0, 0),
                    act.ptr(0, 0),
                    w_i8[t % w_i8_stages].ptr(0, 0),
                    w_bias[t % 2].ptr(0, 0),
                    mt64,
                    nc,
                    kt,
                )

            def wait(_t, _ins, _outs):
                hxl.hexagon.hmx_pop()

            def convert(t, _ins, outs):
                hi.w8a8_rows_from_tiles(
                    outs[0],
                    out[t % 2],
                    act_scales,
                    w_scales[t % 2],
                    nrows,
                    mt64,
                    nc,
                    n_groups,
                    parallel=True,
                )

            hxl.stream(
                n_chunks,
                loads=[(w_slots, lambda t: hxl.rows(Wt, t * nc * kt, nc * kt))],
                stores=[
                    (y_slots, lambda t: hxl.rows(Y, row0, nrows, cols=(t * nc * TILE, nc * TILE)))
                ],
                stages=[
                    hxl.stage(rescale, after=start),
                    hxl.stage(convert, before=wait),
                ],
                depth=depth,
                shared=True,
            )

        blocking.for_blocks(m_sym, rows, block)

    return matmul_w8a8


@dataclasses.dataclass(frozen=True)
class DecodeLayout:
    """How :func:`make_decode_kernel` sizes per-worker weight streaming to fit VTCM."""

    #: Maximum activation rows supported by the kernel's VTCM staging.
    max_m: int
    #: K-tiles (32 columns each) streamed per DMA task per worker.
    k_chunk: int
    #: Number of K-chunks per 32-column output tile (1 means whole column tile per DMA).
    k_blocks: int
    #: Total VTCM bytes (shared activation staging + ``workers`` private rings).
    vtcm: int


def decode_layout(
    m: int | None,
    n: int,
    k: int,
    *,
    weights: str = "q4_0",
    workers: int = 6,
    max_m: int = 4,
    k_chunk: int | None = None,
    budget: int | None = None,
) -> DecodeLayout:
    """Plan the VTCM layout for :func:`make_decode_kernel` (small-batch HVX GEMV)."""
    if weights not in WEIGHTS:
        raise ValueError(f"unknown weights {weights!r}; expected one of {WEIGHTS}")
    if n % TILE:
        raise ValueError(f"n={n} must be a multiple of {TILE}")
    if k % TILE and weights != "f16":
        raise ValueError(f"k={k}: {weights} weights come in blocks of 32, k must be a multiple")
    if m is None:
        if not isinstance(max_m, int) or max_m < 1:
            raise ValueError(f"max_m={max_m!r} must be a positive int")
        max_rows = max_m
    else:
        if not isinstance(m, int) or m < 1:
            raise ValueError(f"m={m!r} must be a positive int or None")
        max_rows = m
    kt = -(-k // TILE)
    quantized = weights != "f16"
    if k_chunk is not None and (not isinstance(k_chunk, int) or not 1 <= k_chunk <= kt):
        raise ValueError(f"k_chunk={k_chunk!r} must be an int in 1..{kt}")
    budget = hxl.vtcm_budget() if budget is None else budget

    shared = hxl.vtcm_bytes((max_rows, kt * TILE), "float32") + hxl.vtcm_bytes(
        (max_rows * kt, 32), "int32"
    )
    if quantized:
        shared += hxl.vtcm_bytes((max_rows, kt), "int32")

    def size(kc):
        if quantized:
            w_bytes = hxl.vtcm_bytes(
                (kc, quant.TILE_BYTES[weights]),
                "uint8",
                stages=2,
                pitch=quant.TILE_PITCH[weights],
            )
        else:
            w_bytes = hxl.hmx_tiles_bytes(kc, stages=2)
        y_bytes = hxl.vtcm_bytes((max_rows, TILE), "float32", stages=2)
        return shared + workers * (w_bytes + y_bytes)

    if k_chunk is not None:
        kc = k_chunk
    else:
        most = blocking.largest(kt, lambda c: size(c) <= budget)
        kc = blocking.balanced(kt, most) if most else 1
    return DecodeLayout(max_rows, kc, -(-kt // kc), size(kc))


def make_decode_kernel(
    m: int | None,
    n: int,
    k: int,
    *,
    weights: str = "q4_0",
    workers: int = 6,
    max_m: int = 4,
    k_chunk: int | None = None,
    budget: int | None = None,
):
    """Low-latency HVX GEMV decode over the same tiled ``Wt`` as :func:`make_hmx_kernel`.

    Intended for small batches (``m = 1..max_m``, default ``max_m=4``) where
    32-row HMX padding and per-chunk team barriers waste bandwidth.  The team
    stages and packs ``X`` once (Q8_0 per-32-element blocks for ``q4_0`` /
    ``q8_0``, interleaved f16 word pairs for ``f16``), meets at a single
    barrier, and then splits the ``n // 32`` output column tiles across the
    ``workers`` independent per-worker DMA rings with zero barriers inside the
    weight loop.  ``q4_0`` and ``q8_0`` use ``Q6_Vw_vrmpyacc_VwVbVb`` directly
    on the tiled weights without dequantizing to fp16.
    """
    H = hxl.hvx
    dynamic_m = m is None
    plan = decode_layout(
        m,
        n,
        k,
        weights=weights,
        workers=workers,
        max_m=max_m,
        k_chunk=k_chunk,
        budget=budget,
    )
    max_rows, kc, k_blocks = plan.max_m, plan.k_chunk, plan.k_blocks
    kt, n_col_tiles = -(-k // TILE), n // TILE
    tail = k % TILE
    quantized = weights != "f16"
    if quantized:
        w_type = hxl.Tensor((n_col_tiles * kt, quant.TILE_BYTES[weights]), "uint8")
    else:
        w_type = hxl.Tensor((n_col_tiles * kt, 1024), "float16")
    m_sym = hxl.dynamic("m", "int32") if dynamic_m else m

    @hxl.kernel()
    def matmul_decode(
        Wt: w_type,
        X: hxl.Tensor((m_sym, k), "float32"),
        Y: hxl.Tensor((m_sym, n), "float32"),
    ):
        # Shared activation buffers: written once before the independent GEMV loop.
        x_raw = hxl.vtcm((max_rows, kt * TILE), "float32", name="x_raw")
        x_pack = hxl.vtcm((max_rows * kt, 32), "int32", name="x_pack")
        if quantized:
            xd = hxl.vtcm((max_rows, kt), "int32", name="xd")
        hxl.device_entry(workers=workers)

        uses_single = (not dynamic_m and m == 1) or dynamic_m
        uses_multi = (not dynamic_m and m > 1) or (dynamic_m and max_rows > 1)
        if quantized:
            w_slots = hxl.vtcm(
                (kc, quant.TILE_BYTES[weights]),
                "uint8",
                stages=2,
                pitch=quant.TILE_PITCH[weights],
                name="wq",
            )
        else:
            w_slots = hxl.hmx_tiles(kc, stages=2, name="w")
        # Keep loop-carried and call-spanning accumulators in IEEE float32 (never raw qf32):
        # HVX v79 drops 4 hidden qf32 bits on vmem stack stores, and QuIC clang's qfp spill
        # pass can miscompile spilled qf32 loop-carried PHIs.
        acc1 = hxl.local((TILE,), "float32", name="acc1") if uses_single else None
        acc = hxl.local((max_rows * TILE,), "float32", name="acc") if uses_multi else None
        y_slots = hxl.vtcm((max_rows, TILE), "float32", stages=2, name="y")

        # 1. Stage X once into shared VTCM and pack/quantize across all workers.
        if tail:
            with hxl.leader():
                with hxl.serial(m_sym) as r:
                    x_raw.vstore(r, (kt - 1) * TILE, hi.zero())
        hi.copy_shared(hxl.rows(x_raw, 0, m_sym, cols=(0, k)), hxl.rows(X, 0, m_sym))

        def pack_block(r, kb):
            vx = x_raw.vload(r, kb * TILE)
            if quantized:
                amax = hi.reduce_max_f32(hi.abs_f32(vx))
                d_a = hi.mul_f32(amax, hi.splat_f32(1.0 / 127.0))
                xd.store(r, kb, hi.let(H.R_vextract_VR(d_a, 0)))
                inv = hi.mul_f32(hi.inverse_f32_guard(amax), hi.splat_f32(127.0))
                v_s = hi.mul_f32(vx, inv)
                bias = H.V_vmux_QVV(
                    H.Q_vcmp_gt_VsfVsf(v_s, hi.zero()),
                    hi.splat_f32(0.5),
                    hi.splat_f32(-0.5),
                )
                v_i32 = hi.let(H.Vw_equals_Vsf(hi.add_f32(v_s, bias)))
                v_h = hi.let(H.Vh_vpack_VwVw_sat(v_i32, v_i32))
                v_b = hi.let(H.Vb_vpack_VhVh_sat(v_h, v_h))
                x_pack.vstore(r * kt + kb, 0, v_b)
            else:
                x_pack.vstore(r * kt + kb, 0, hi.f32_to_f16(vx, hi.zero()))

        if not dynamic_m and m == 1:
            with hxl.parallel(kt) as kb:
                pack_block(0, kb)
        else:
            with hxl.parallel(m_sym * kt) as u:
                pack_block(hi.let(u // kt, name="r"), hi.let(u % kt, name="kb"))
        hxl.barrier()

        # 2. Each worker independently streams its share of column tiles (0 barriers).
        c_begin, c_count = hi.split(n_col_tiles)

        def emit_zero_acc(single_row: bool):
            if single_row:
                acc1.vstore(0, H.V_vzero())
            else:
                with hxl.serial(m_sym) as r:
                    acc.vstore(r * TILE, H.V_vzero())

        def emit_dot_tile(w_buf, b, kb, single_row: bool):
            if weights == "q4_0":
                mask_0f, v_eight = H.Vb_vsplat_R(0x0F), H.Vb_vsplat_R(8)
                if single_row:
                    # Stream one nibble plane at a time so live HVX regs stay <= 10 (0 spills).
                    vb0 = hi.let(w_buf.vload(b, 0))
                    w_lo0 = hi.let(H.Vb_vsub_VbVb(H.V_vand_VV(vb0, mask_0f), v_eight))
                    w_hi0 = hi.let(H.Vb_vsub_VbVb(H.Vub_vlsr_VubR(vb0, 4), v_eight))
                    s0 = hi.let(H.Vw_vrmpy_VbVb(w_lo0, H.V_vsplat_R(x_pack.load(kb, 0))))
                    s1 = hi.let(H.Vw_vrmpy_VbVb(w_hi0, H.V_vsplat_R(x_pack.load(kb, 1))))
                    for p in range(1, 4):
                        vb = hi.let(w_buf.vload(b, 128 * p))
                        w_lo = hi.let(H.Vb_vsub_VbVb(H.V_vand_VV(vb, mask_0f), v_eight))
                        w_hi = hi.let(H.Vb_vsub_VbVb(H.Vub_vlsr_VubR(vb, 4), v_eight))
                        s0 = hi.let(
                            H.Vw_vrmpyacc_VwVbVb(s0, w_lo, H.V_vsplat_R(x_pack.load(kb, 2 * p)))
                        )
                        s1 = hi.let(
                            H.Vw_vrmpyacc_VwVbVb(s1, w_hi, H.V_vsplat_R(x_pack.load(kb, 2 * p + 1)))
                        )
                    dot_sf = hi.let(H.Vsf_equals_Vw(H.Vw_vadd_VwVw(s0, s1)))
                    v_dw = hi.f16_to_f32(w_buf.vload(b, quant.SCALES_AT["q4_0"]))[0]
                    d_comb = hi.mul_f32(v_dw, H.V_vsplat_R(xd.load(0, kb)))
                    term = hi.let(H.Vqf32_vmpy_VsfVsf(dot_sf, d_comb))
                    acc1.vstore(0, hi.from_qf32(H.Vqf32_vadd_Vqf32Vsf(term, acc1.vload(0))))
                else:
                    v_dw = hi.f16_to_f32(w_buf.vload(b, quant.SCALES_AT["q4_0"]))[0]
                    w_lo, w_hi = [], []
                    for p in range(4):
                        vb = hi.let(w_buf.vload(b, 128 * p))
                        w_lo.append(hi.let(H.Vb_vsub_VbVb(H.V_vand_VV(vb, mask_0f), v_eight)))
                        w_hi.append(hi.let(H.Vb_vsub_VbVb(H.Vub_vlsr_VubR(vb, 4), v_eight)))
                    with hxl.serial(m_sym, unroll=False) as r:
                        row_kb = r * kt + kb
                        s0 = hi.let(H.Vw_vrmpy_VbVb(w_lo[0], H.V_vsplat_R(x_pack.load(row_kb, 0))))
                        s1 = hi.let(H.Vw_vrmpy_VbVb(w_hi[0], H.V_vsplat_R(x_pack.load(row_kb, 1))))
                        for p in range(1, 4):
                            s0 = hi.let(
                                H.Vw_vrmpyacc_VwVbVb(
                                    s0, w_lo[p], H.V_vsplat_R(x_pack.load(row_kb, 2 * p))
                                )
                            )
                            s1 = hi.let(
                                H.Vw_vrmpyacc_VwVbVb(
                                    s1, w_hi[p], H.V_vsplat_R(x_pack.load(row_kb, 2 * p + 1))
                                )
                            )
                        dot_sf = hi.let(H.Vsf_equals_Vw(H.Vw_vadd_VwVw(s0, s1)))
                        d_comb = hi.mul_f32(v_dw, H.V_vsplat_R(xd.load(r, kb)))
                        term = hi.let(H.Vqf32_vmpy_VsfVsf(dot_sf, d_comb))
                        off = r * TILE
                        acc.vstore(off, hi.from_qf32(H.Vqf32_vadd_Vqf32Vsf(term, acc.vload(off))))
            elif weights == "q8_0":
                if single_row:
                    s = hi.let(H.Vw_vrmpy_VbVb(w_buf.vload(b, 0), H.V_vsplat_R(x_pack.load(kb, 0))))
                    for p in range(1, 8):
                        s = hi.let(
                            H.Vw_vrmpyacc_VwVbVb(
                                s, w_buf.vload(b, 128 * p), H.V_vsplat_R(x_pack.load(kb, p))
                            )
                        )
                    v_dw = hi.f16_to_f32(w_buf.vload(b, quant.SCALES_AT["q8_0"]))[0]
                    d_comb = hi.mul_f32(v_dw, H.V_vsplat_R(xd.load(0, kb)))
                    term = hi.let(H.Vqf32_vmpy_VsfVsf(H.Vsf_equals_Vw(s), d_comb))
                    acc1.vstore(0, hi.from_qf32(H.Vqf32_vadd_Vqf32Vsf(term, acc1.vload(0))))
                else:
                    v_dw = hi.f16_to_f32(w_buf.vload(b, quant.SCALES_AT["q8_0"]))[0]
                    wp = [w_buf.vload(b, 128 * p) for p in range(8)]
                    with hxl.serial(m_sym, unroll=False) as r:
                        row_kb = r * kt + kb
                        s = hi.let(H.Vw_vrmpy_VbVb(wp[0], H.V_vsplat_R(x_pack.load(row_kb, 0))))
                        for p in range(1, 8):
                            s = hi.let(
                                H.Vw_vrmpyacc_VwVbVb(s, wp[p], H.V_vsplat_R(x_pack.load(row_kb, p)))
                            )
                        d_comb = hi.mul_f32(v_dw, H.V_vsplat_R(xd.load(r, kb)))
                        term = hi.let(H.Vqf32_vmpy_VsfVsf(H.Vsf_equals_Vw(s), d_comb))
                        off = r * TILE
                        acc.vstore(off, hi.from_qf32(H.Vqf32_vadd_Vqf32Vsf(term, acc.vload(off))))
            else:

                def acc_f16_row(r):
                    row_kb = kb if single_row else r * kt + kb
                    prod0 = hi.let(
                        H.Wqf32_vmpy_VhfVhf(w_buf.vload(b, 0), H.V_vsplat_R(x_pack.load(row_kb, 0)))
                    )
                    lo_q = hi.let(H.V_lo_W(prod0))
                    hi_q = hi.let(H.V_hi_W(prod0))
                    for p in range(1, 16):
                        prod = hi.let(
                            H.Wqf32_vmpy_VhfVhf(
                                w_buf.vload(b, 64 * p), H.V_vsplat_R(x_pack.load(row_kb, p))
                            )
                        )
                        lo_q = hi.let(H.Vqf32_vadd_Vqf32Vqf32(lo_q, H.V_lo_W(prod)))
                        hi_q = hi.let(H.Vqf32_vadd_Vqf32Vqf32(hi_q, H.V_hi_W(prod)))
                    tile_qf = hi.let(H.Vqf32_vadd_Vqf32Vqf32(lo_q, hi_q))
                    if single_row:
                        acc1.vstore(0, hi.from_qf32(H.Vqf32_vadd_Vqf32Vsf(tile_qf, acc1.vload(0))))
                    else:
                        off = r * TILE
                        acc.vstore(
                            off, hi.from_qf32(H.Vqf32_vadd_Vqf32Vsf(tile_qf, acc.vload(off)))
                        )

                if single_row:
                    acc_f16_row(0)
                else:
                    with hxl.serial(m_sym, unroll=False) as r:
                        acc_f16_row(r)

        def emit_store_y(y_buf, single_row: bool):
            if single_row:
                y_buf.vstore(0, 0, acc1.vload(0))
            else:
                with hxl.serial(m_sym) as r:
                    y_buf.vstore(r, 0, acc.vload(r * TILE))

        def compute(t, ins, outs):
            w_buf, y_buf = ins[0], outs[0]
            if k_blocks == 1:
                kb0, k_cnt = 0, kt
            else:
                kb_idx = hi.let(t % k_blocks, name="kb_idx")
                kb0 = hi.let(kb_idx * kc, name="kb0")
                k_cnt = kc if kt % kc == 0 else hi.let(hxl.min(kc, kt - kb0), name="k_cnt")

            def run_mode(single_row: bool):
                if k_blocks == 1:
                    emit_zero_acc(single_row)
                else:
                    with hxl.if_(kb_idx == 0):
                        with hxl.then_():
                            emit_zero_acc(single_row)
                with hxl.serial(k_cnt, unroll=False) as b:
                    emit_dot_tile(w_buf, b, b if k_blocks == 1 else kb0 + b, single_row)
                if k_blocks == 1:
                    emit_store_y(y_buf, single_row)
                else:
                    with hxl.if_(kb_idx == k_blocks - 1):
                        with hxl.then_():
                            emit_store_y(y_buf, single_row)

            if (not dynamic_m and m == 1) or (dynamic_m and max_rows == 1):
                run_mode(True)
            elif not dynamic_m:
                run_mode(False)
            else:
                with hxl.if_(m_sym == 1):
                    with hxl.then_():
                        run_mode(True)
                    with hxl.else_():
                        run_mode(False)

        if k_blocks == 1:
            hxl.stream(
                c_count,
                loads=[(w_slots, lambda t: hxl.rows(Wt, (c_begin + t) * kt, kt))],
                stores=[
                    (y_slots, lambda t: hxl.rows(Y, 0, m_sym, cols=((c_begin + t) * TILE, TILE)))
                ],
                compute=compute,
            )
        else:
            m_expr = m_sym if dynamic_m else IntImm("int32", m_sym)

            def load_chunk(t):
                c = c_begin + t // k_blocks
                kb0 = (t % k_blocks) * kc
                cnt = kc if kt % kc == 0 else hxl.min(kc, kt - kb0)
                return hxl.rows(Wt, c * kt + kb0, cnt)

            def store_col(t):
                c = c_begin + t // k_blocks
                nr = prim.if_then_else((t % k_blocks) == (k_blocks - 1), m_expr, IntImm("int32", 0))
                return hxl.rows(Y, 0, nr, cols=(c * TILE, TILE))

            hxl.stream(
                c_count * k_blocks,
                loads=[(w_slots, load_chunk)],
                stores=[(y_slots, store_col)],
                compute=compute,
            )

    return matmul_decode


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


def decode_reference(Wt, X, *, weights: str = "f16", **_):
    """Exact f32 dequantize + f32 accumulate reference for :func:`make_decode_kernel`.

    Unlike :func:`hmx_reference`, quantized weights are dequantized directly in
    float32 (``q * d``, matching ggml's CPU ``dequantize_row_<fmt>``) and the
    output is not rounded through fp16.
    """
    from tvm_tirx.backend.hexagon import hmx  # pylint: disable=import-outside-toplevel

    k = X.shape[1]
    kt = -(-k // TILE)
    if weights == "f16":
        w_t = np.block(
            [[hmx.from_tile(Wt[c * kt + d]) for c in range(Wt.shape[0] // kt)] for d in range(kt)]
        )[:k]
        x_in = X.astype(np.float16).astype(np.float32)
    else:
        n = Wt.shape[0] // kt * TILE
        d, q = quant.untile(Wt, weights, n, k)
        w_t = (q.astype(np.float32) * d.astype(np.float32)[..., None]).reshape(n, k).T
        x_in = X.astype(np.float32)
    return {"Y": (x_in @ w_t.astype(np.float32)).astype(np.float32)}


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
