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
from tvm_tirx.ir import IntImm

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
W8A8_ACT_ROWS_CHOICES = (64, 48, 32, 24, 16, 12, 8, 4)
# Automatic search prefers 24 rows (6 workers x 4-row quad) so all workers stay
# busy without starving weight/output buffers, then steps down only if needed.
_W8A8_AUTO_ACT_ROWS = (24, 16, 12, 8, 4)


@dataclasses.dataclass(frozen=True)
class W8A8Layout:
    """How :func:`make_w8a8_kernel` cuts a product to fit VTCM."""

    #: Activation 64-row tiles resident in VTCM at a time.
    m_tiles_64: int
    #: Output 32-column tiles per HMX job (even pairs use 64-col deep loads).
    nc: int
    #: Activation f32 rows in the shared quantize staging buffer (multiple of 4).
    act_rows: int
    #: Activation blocks: every weight tile streams this many times.
    blocks: int
    #: VTCM bytes of the kernel.
    vtcm: int
    #: Pipeline stages for the activation quantize staging buffer (2 or 1).
    x_stages: int = 2


def _w8a8_split_rescale(n_col_tiles: int, nc: int, kt: int, workers: int) -> tuple[bool, int]:
    """Whether W8A8 weight rescaling splits remainder superblocks across ``workers``."""
    if workers <= 1 or n_col_tiles % nc != 0 or kt % W8A8_KGROUP_TILES != 0:
        return False, 0
    n_groups = kt // W8A8_KGROUP_TILES
    rem = (nc * n_groups) % workers
    if rem == 0 or workers % rem != 0:
        return False, 0
    if W8A8_KGROUP_TILES // (workers // rem) < 2:
        return False, 0
    return True, rem


def _w8a8_reuse_w_i8(
    nc: int,
    kt: int,
    w_i8_stages: int,
    workers: int,
    act_rows: int | None,
    x_stages: int | None,
) -> int:
    """Return K-groups per activation DMA chunk when reusing ``w_i8`` for staging, else 0."""
    if act_rows is not None or x_stages is not None or w_i8_stages < 2:
        return 0
    if kt % W8A8_KGROUP_TILES != 0:
        return 0
    n_groups = kt // W8A8_KGROUP_TILES
    w_i8_tiles = (nc * kt + 1) & ~1
    tiles_per_group_row = W8A8_KGROUP_TILES // 8
    max_groups = w_i8_tiles // (4 * workers * tiles_per_group_row)
    if max_groups < 1:
        return 0
    return min(n_groups, max_groups)


def _w8a8_sizes(
    mct64,
    nc,
    act_rows,
    kt,
    weights,
    depth,
    w_i8_stages,
    x_stages=2,
    *,
    reuse_w_i8: bool = False,
    split_rem: int = 0,
    workers: int = 6,
):
    """The VTCM buffers of :func:`make_w8a8_kernel`, in bytes, by name."""
    n_groups = -(-kt // W8A8_KGROUP_TILES)
    k_slot_cols = min(kt, W8A8_KGROUP_TILES) * TILE
    w_i8_tiles = (nc * kt + 1) & ~1
    sizes = {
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
    if not reuse_w_i8:
        sizes["x"] = hxl.vtcm_bytes((act_rows, k_slot_cols), "float32", stages=x_stages)
    if split_rem:
        sizes["w_part"] = hxl.vtcm_bytes((workers * 2 + split_rem, TILE), "int32")
    return sizes


def w8a8_layout(
    m: int | None,
    n: int,
    k: int,
    *,
    weights: str = "q4_0",
    nc: int | None = None,
    m_block: int | None = None,
    act_rows: int | None = None,
    depth: int = 2,
    w_i8_stages: int = 2,
    x_stages: int | None = None,
    workers: int = 6,
    budget: int | None = None,
    max_m: int = 512,
) -> W8A8Layout:
    """Plan the VTCM layout for :func:`make_w8a8_kernel` (W8A8 int8 HMX).

    Prefers paired even ``nc`` (64-col HMX deep loads = 2x MAC throughput) over
    unpaired ``nc=1``, allowing a short even tail chunk when ``nc`` does not
    divide ``n // 32``.  Minimizes activation blocks (weight passes), then
    weight-rescale wave count, then prefers keeping all workers busy during
    activation quantization (``act_rows >= 4 * workers``) and double-buffered
    activation staging (``x_stages=2``), then fewer stream chunks.
    """
    if weights not in quant.FORMATS:
        raise ValueError(f"W8A8 weights must be one of {quant.FORMATS}, got {weights!r}")
    if n % TILE or (nc is not None and (nc < 1 or nc > n // TILE)):
        raise ValueError(f"n={n} must be a multiple of {TILE} with 1 <= nc <= {n // TILE}")
    if k % TILE or k < TILE:
        raise ValueError(f"k={k}: {weights} weights come in blocks of 32, k must be a multiple")
    if m_block is not None and (m_block < W8A8_ROW_TILE or m_block % W8A8_ROW_TILE):
        raise ValueError(f"m_block={m_block} must be whole 64-row tiles")
    if act_rows is not None and act_rows not in W8A8_ACT_ROWS_CHOICES:
        raise ValueError(f"act_rows={act_rows} must be one of {W8A8_ACT_ROWS_CHOICES}")
    if x_stages is not None and x_stages not in (1, 2):
        raise ValueError(f"x_stages={x_stages!r} must be 1 or 2")
    if m is None:
        if not isinstance(max_m, int) or max_m < 1:
            raise ValueError(f"max_m={max_m!r} must be a positive int")
        plan_m = max(max_m, m_block or 0)
    else:
        if not isinstance(m, int) or m < 1:
            raise ValueError(f"m={m!r} must be a positive int or None")
        plan_m = m
    mt64, kt, n_col_tiles = -(-plan_m // W8A8_ROW_TILE), k // TILE, n // TILE
    n_groups = -(-kt // W8A8_KGROUP_TILES)
    budget = hxl.vtcm_budget() if budget is None else budget

    ar_choices = (act_rows,) if act_rows is not None else _W8A8_AUTO_ACT_ROWS
    xs_choices = (x_stages,) if x_stages is not None else (2, 1)

    def total_vtcm(mct64, c, ar, xs):
        reuse = _w8a8_reuse_w_i8(c, kt, w_i8_stages, workers, act_rows, x_stages) > 0
        _, split_rem = _w8a8_split_rescale(n_col_tiles, c, kt, workers)
        return sum(
            _w8a8_sizes(
                mct64,
                c,
                ar,
                kt,
                weights,
                depth,
                w_i8_stages,
                xs,
                reuse_w_i8=reuse,
                split_rem=split_rem,
                workers=workers,
            ).values()
        )

    def best_act_cfg(mct64, c):
        if _w8a8_reuse_w_i8(c, kt, w_i8_stages, workers, act_rows, x_stages) > 0:
            ar, xs = 4 * workers, 2
            return (ar, xs) if total_vtcm(mct64, c, ar, xs) <= budget else None
        # Prefer all 6 workers busy (ar >= 24) before double-buffered staging (x_stages=2).
        for ar in ar_choices:
            for xs in xs_choices:
                if total_vtcm(mct64, c, ar, xs) <= budget:
                    return ar, xs
        return None

    def make_plan(mct64, c, ar, xs):
        return W8A8Layout(mct64, c, ar, -(-mt64 // mct64), total_vtcm(mct64, c, ar, xs), xs)

    def score(cand: W8A8Layout):
        full_c, tail_c = divmod(n_col_tiles, cand.nc)
        waves = -(-(cand.nc * n_groups) // workers) * full_c
        if tail_c:
            waves += -(-(tail_c * n_groups) // workers)
        n_chunks = full_c + (1 if tail_c else 0)
        return (
            cand.blocks,
            waves,
            -min(cand.act_rows, 4 * workers),
            -cand.x_stages,
            n_chunks,
            -cand.nc,
            cand.m_tiles_64,
        )

    if nc is not None:
        choice_groups = [[nc]]
    else:
        # Even candidates: allow a non-divisor tail only when n_col_tiles is even
        # (so every tail chunk is also even and uses paired 64-col HMX loads).
        even = [
            c
            for c in (12, 8, 6, 4, 2)
            if c <= n_col_tiles
            and (n_col_tiles % c == 0 or (n_col_tiles % 2 == 0 and n_col_tiles >= 4 * c))
            and (c <= 2 or n_col_tiles >= 4 * c)
        ]
        choice_groups = [even, [1]] if even else [[1]]

    for choices in choice_groups:
        best = None
        for c in choices:
            if m_block is not None:
                mct64 = (
                    m_block // W8A8_ROW_TILE if m is None else min(mt64, m_block // W8A8_ROW_TILE)
                )
                cfg = best_act_cfg(mct64, c)
                if cfg is not None:
                    ar, xs = cfg
                elif _w8a8_reuse_w_i8(c, kt, w_i8_stages, workers, act_rows, x_stages) > 0:
                    ar, xs = 4 * workers, 2
                else:
                    ar, xs = ar_choices[-1], xs_choices[-1]
                cand = make_plan(mct64, c, ar, xs)
                if best is None or score(cand) < score(best):
                    best = cand
                continue
            most = blocking.first_fit(mt64, lambda r, c=c: best_act_cfg(r, c) is not None)
            if not most:
                continue
            for mct64 in range(most, 0, -1):
                cfg = best_act_cfg(mct64, c)
                if cfg is None:
                    continue
                cand = make_plan(mct64, c, *cfg)
                if best is None or score(cand) < score(best):
                    best = cand
        if best is not None:
            return best
    fallback_nc = nc if nc is not None else 1
    if _w8a8_reuse_w_i8(fallback_nc, kt, w_i8_stages, workers, act_rows, x_stages) > 0:
        return make_plan(1, fallback_nc, 4 * workers, 2)
    return make_plan(1, fallback_nc, ar_choices[-1], xs_choices[-1])


def make_w8a8_kernel(
    m: int | None,
    n: int,
    k: int,
    *,
    weights: str = "q4_0",
    nc: int | None = None,
    m_block: int | None = None,
    act_rows: int | None = None,
    depth: int = 2,
    w_i8_stages: int = 2,
    x_stages: int | None = None,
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
        x_stages=x_stages,
        workers=workers,
        budget=budget,
        max_m=max_m,
    )
    mct64, nc, slice_rows, x_st = plan.m_tiles_64, plan.nc, plan.act_rows, plan.x_stages
    kt = k // TILE
    n_col_tiles = n // TILE
    n_groups = -(-kt // W8A8_KGROUP_TILES)
    full_groups, tail_kt = divmod(kt, W8A8_KGROUP_TILES)
    n_chunks = -(-n_col_tiles // nc)
    has_nc_tail = (n_col_tiles % nc) != 0
    all_even_chunks = (nc % 2 == 0) and (n_col_tiles % 2 == 0)
    rows = mct64 * W8A8_ROW_TILE
    k_slot_cols = min(kt, W8A8_KGROUP_TILES) * TILE
    w_i8_tiles = (nc * kt + 1) & ~1
    x_k_groups = _w8a8_reuse_w_i8(nc, kt, w_i8_stages, workers, act_rows, x_stages)
    reuse_w_i8 = x_k_groups > 0
    split_rescale, split_rem = _w8a8_split_rescale(n_col_tiles, nc, kt, workers)
    split_parts = workers // split_rem if split_rescale else 1
    split_full_waves = (nc * n_groups) // workers if split_rescale else 0
    # Each participating worker streams independent 4*q-row slices from its own
    # disjoint rows of shared x_slots (or w_i8 during the disjoint activation phase).
    active_w = workers if reuse_w_i8 else min(workers, slice_rows // 4)
    w_rows = 4 if reuse_w_i8 else max(d for d in (64, 32, 16, 8, 4) if d * active_w <= slice_rows)
    quads_per_w = w_rows // 4
    w_type = hxl.Tensor((n_col_tiles * kt, quant.TILE_BYTES[weights]), "uint8")
    m_sym = hxl.dynamic("m", "int32") if dynamic_m else m

    @hxl.kernel()
    def matmul_w8a8(
        Wt: w_type,
        X: hxl.Tensor((m_sym, k), "float32"),
        Y: hxl.Tensor((m_sym, n), "float32"),
    ):
        x_slots = (
            None
            if reuse_w_i8
            else hxl.vtcm((slice_rows, k_slot_cols), "float32", stages=x_st, name="x")
        )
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
        w_part = (
            hxl.vtcm((workers * 2 + split_rem, TILE), "int32", name="w_part")
            if split_rescale
            else None
        )
        out = hxl.vtcm((n_groups * mct64 * nc * 2, 2048), "uint8", stages=2, align=2048, name="out")
        y_slots = hxl.vtcm((rows, nc * TILE), "float32", stages=depth, name="y")
        hxl.device_entry(workers=workers)

        def quantize_reused(row0, nrows, n_q_chunks):
            """Double-buffer wide K-chunks of ``X`` directly through ``w_i8[0..1]``."""
            tiles_per_grp = W8A8_KGROUP_TILES // 8
            x_row_tiles_1k = x_k_groups * tiles_per_grp
            x_row_bytes = x_row_tiles_1k * 1024
            n_k_chunks = -(-n_groups // x_k_groups)
            full_kc, rem_g = divmod(n_groups, x_k_groups)
            is_static = isinstance(nrows, int)
            whole_chunks = is_static and (nrows % 4 == 0)
            w_row0 = hi.let(hxl.worker_id() * 4, name="w_row0") if workers > 1 else 0
            x_tile_row0 = hi.let(w_row0 * x_row_tiles_1k, name="x_tr0") if workers > 1 else 0

            def push_span(slot, sr0, nr, g0, ng):
                col_f32 = g0 * W8A8_KGROUP_TILES * TILE
                width_f32 = ng * W8A8_KGROUP_TILES * TILE
                hxl.dma(
                    hxl.rows(w_i8[slot], w_row0, nr, cols=(0, width_f32 * 4), pitch=x_row_bytes),
                    hxl.rows(X, row0 + sr0, nr, cols=(col_f32, width_f32)),
                )

            def push_x(slot, task):
                c_idx = task // n_k_chunks if n_k_chunks > 1 else task
                kc = task % n_k_chunks if n_k_chunks > 1 else 0
                sr0 = c_idx * 4
                if whole_chunks:
                    nr = 4
                elif is_static and n_q_chunks == 1:
                    nr = nrows
                else:
                    nr = hxl.min(4, nrows - sr0)
                if rem_g == 0:
                    push_span(slot, sr0, nr, kc * x_k_groups, x_k_groups)
                else:
                    g_full = 0 if full_kc == 1 else kc * x_k_groups
                    with hxl.if_(kc < full_kc):
                        with hxl.then_():
                            push_span(slot, sr0, nr, g_full, x_k_groups)
                        with hxl.else_():
                            push_span(slot, sr0, nr, full_kc * x_k_groups, rem_g)

            def run_span(slot, r_abs, rt, rg, g0, ng):
                def emit_groups(valid_rows):
                    def run_one(dg):
                        g = g0 + dg
                        tile_base = hi.let(rt * kt + g * W8A8_KGROUP_TILES, name="tbase")
                        hi.w8a8_quantize_act_quad(
                            act,
                            act_scales,
                            w_i8[slot],
                            tile_base=tile_base,
                            rg=rg,
                            g=g,
                            scale_row0=r_abs,
                            x_row0=x_tile_row0,
                            kt_cnt=W8A8_KGROUP_TILES,
                            valid_rows=valid_rows,
                            x_row_tiles_1k=x_row_tiles_1k,
                            x_col_tiles_1k=dg * tiles_per_grp,
                        )

                    if ng == 1:
                        run_one(0)
                    else:
                        with hxl.serial(ng, unroll=False) as dg:
                            run_one(dg)

                if whole_chunks:
                    emit_groups(4)
                else:
                    with hxl.if_(r_abs + 4 <= nrows):
                        with hxl.then_():
                            emit_groups(4)
                        with hxl.else_():
                            emit_groups(nrows - r_abs)

            def run_x(slot, task):
                c_idx = hi.let(task // n_k_chunks, name="c_idx") if n_k_chunks > 1 else task
                kc = hi.let(task % n_k_chunks, name="kc") if n_k_chunks > 1 else 0
                r_abs = hi.let(c_idx * 4, name="r_abs")
                rt = hi.let(r_abs // W8A8_ROW_TILE, name="rt")
                rg = hi.let((r_abs % W8A8_ROW_TILE) // 4, name="rg")
                if rem_g == 0:
                    run_span(slot, r_abs, rt, rg, kc * x_k_groups, x_k_groups)
                else:
                    g_full = 0 if full_kc == 1 else kc * x_k_groups
                    with hxl.if_(kc < full_kc):
                        with hxl.then_():
                            run_span(slot, r_abs, rt, rg, g_full, x_k_groups)
                        with hxl.else_():
                            run_span(slot, r_abs, rt, rg, full_kc * x_k_groups, rem_g)

            total_tasks = n_k_chunks * n_q_chunks
            if workers == 1:
                begin, count = 0, total_tasks
            else:
                begin, count = hi.split(total_tasks, workers=workers)
            with hxl.if_(count > 0):
                with hxl.then_():
                    push_x(0, begin)
                    with hxl.if_(count > 1):
                        with hxl.then_():
                            push_x(1, begin + 1)
                    with hxl.serial(count) as t:
                        s = hi.let(t % 2, name="xs")
                        hxl.hexagon.dma_pop()
                        run_x(s, begin + t)
                        with hxl.if_(t + 2 < count):
                            with hxl.then_():
                                push_x(s, begin + t + 2)

        def quantize_groups(row0, nrows, n_q_chunks, g_start, n_g, kt_cnt):
            """Independently stream and quantize ``n_g`` K-groups of ``kt_cnt`` K-tiles."""
            k_cols = kt_cnt * TILE
            is_static = isinstance(nrows, int)
            whole_chunks = is_static and (nrows % w_rows == 0)
            w_row0 = hi.let(hxl.worker_id() * w_rows, name="w_row0") if active_w > 1 else 0

            def push_x(slot, task):
                g_off = task // n_q_chunks if n_g > 1 else 0
                c_idx = task % n_q_chunks if n_g > 1 else task
                g = g_start + g_off
                sr0 = c_idx * w_rows
                if whole_chunks:
                    nr = w_rows
                elif is_static and n_q_chunks == 1:
                    nr = nrows
                else:
                    nr = hxl.min(w_rows, nrows - sr0)
                hxl.dma(
                    hxl.rows(x_slots[slot], w_row0, nr, cols=(0, k_cols)),
                    hxl.rows(X, row0 + sr0, nr, cols=(g * W8A8_KGROUP_TILES * TILE, k_cols)),
                )

            def run_x(slot, task):
                g_off = hi.let(task // n_q_chunks, name="g_off") if n_g > 1 else 0
                c_idx = hi.let(task % n_q_chunks, name="c_idx") if n_g > 1 else task
                g = g_start + g_off
                kt_base = g * W8A8_KGROUP_TILES
                r_slice = hi.let(c_idx * w_rows, name="r_slice")

                def do_quad(q):
                    r_abs = hi.let(r_slice + 4 * q, name="r_abs") if quads_per_w > 1 else r_slice
                    rt = hi.let(r_abs // W8A8_ROW_TILE, name="rt")
                    rg = hi.let((r_abs % W8A8_ROW_TILE) // 4, name="rg")
                    tile_base = hi.let(rt * kt + kt_base, name="tbase")
                    x_r0 = w_row0 + 4 * q if quads_per_w > 1 else w_row0
                    if whole_chunks:
                        hi.w8a8_quantize_act_quad(
                            act,
                            act_scales,
                            x_slots[slot],
                            tile_base=tile_base,
                            rg=rg,
                            g=g,
                            scale_row0=r_abs,
                            x_row0=x_r0,
                            kt_cnt=kt_cnt,
                            valid_rows=4,
                        )
                    else:
                        with hxl.if_(r_abs + 4 <= nrows):
                            with hxl.then_():
                                hi.w8a8_quantize_act_quad(
                                    act,
                                    act_scales,
                                    x_slots[slot],
                                    tile_base=tile_base,
                                    rg=rg,
                                    g=g,
                                    scale_row0=r_abs,
                                    x_row0=x_r0,
                                    kt_cnt=kt_cnt,
                                    valid_rows=4,
                                )
                            with hxl.else_():
                                with hxl.if_(r_abs < nrows):
                                    with hxl.then_():
                                        hi.w8a8_quantize_act_quad(
                                            act,
                                            act_scales,
                                            x_slots[slot],
                                            tile_base=tile_base,
                                            rg=rg,
                                            g=g,
                                            scale_row0=r_abs,
                                            x_row0=x_r0,
                                            kt_cnt=kt_cnt,
                                            valid_rows=nrows - r_abs,
                                        )
                                    with hxl.else_():
                                        v_zp = H.Vb_vsplat_R(0x80)
                                        with hxl.serial(kt_cnt) as k_i:
                                            act.vstore(tile_base + k_i, rg * 128, v_zp)
                                        for r_i in range(4):
                                            act_scales.store(g, r_abs + r_i, IntImm("int32", 0))

                if quads_per_w == 1:
                    do_quad(0)
                else:
                    with hxl.serial(quads_per_w) as q:
                        do_quad(q)

            def run_worker():
                if active_w == 1:
                    begin, count = 0, n_g * n_q_chunks
                else:
                    begin, count = hi.split(n_g * n_q_chunks, workers=active_w)
                if x_st == 1:
                    with hxl.serial(count) as t:
                        push_x(0, begin + t)
                        hxl.hexagon.dma_pop()
                        run_x(0, begin + t)
                else:
                    with hxl.if_(count > 0):
                        with hxl.then_():
                            push_x(0, begin)
                            with hxl.if_(count > 1):
                                with hxl.then_():
                                    push_x(1, begin + 1)
                            with hxl.serial(count) as t:
                                s = hi.let(t % 2, name="xs")
                                hxl.hexagon.dma_pop()
                                run_x(s, begin + t)
                                with hxl.if_(t + 2 < count):
                                    with hxl.then_():
                                        push_x(s, begin + t + 2)

            if active_w < workers:
                with hxl.if_(hxl.worker_id() < active_w):
                    with hxl.then_():
                        run_worker()
            else:
                run_worker()

        def block(row0, nrows, _more):
            """Rows ``row0 .. row0 + nrows - 1`` of ``X`` against all of ``Wt``."""
            is_static = isinstance(nrows, int)
            mt64 = (
                -(-nrows // W8A8_ROW_TILE)
                if is_static
                else hi.let((nrows + W8A8_ROW_TILE - 1) // W8A8_ROW_TILE, name="mt64")
            )
            n_q_chunks = (
                -(-nrows // w_rows)
                if is_static
                else hi.let((nrows + w_rows - 1) // w_rows, name="n_q_chunks")
            )
            if reuse_w_i8:
                quantize_reused(row0, nrows, n_q_chunks)
            else:
                if full_groups:
                    quantize_groups(row0, nrows, n_q_chunks, 0, full_groups, W8A8_KGROUP_TILES)
                if tail_kt:
                    quantize_groups(row0, nrows, n_q_chunks, full_groups, 1, tail_kt)

            # Fill any trailing inactive 4-row quads inside the last 64-row tile with zp=0x80.
            pad_start_q = (
                n_q_chunks * quads_per_w
                if is_static
                else hi.let(n_q_chunks * quads_per_w, name="pad_q0")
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

            if is_static:
                if total_q > pad_start_q:
                    fill_pad_quads(total_q - pad_start_q)
            else:
                with hxl.if_(total_q > pad_start_q):
                    with hxl.then_():
                        fill_pad_quads(total_q - pad_start_q)
            # Single team barrier after all workers finish quantizing and padding activations.
            hxl.barrier()

            def cur_nc_of(t):
                return hxl.min(nc, n_col_tiles - t * nc) if has_nc_tail else nc

            def rescale_superblock(t, ins, ct, g, kt_cnt, cur_nc):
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
                elif all_even_chunks:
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
                    paired_end = cur_nc - (cur_nc % 2)
                    with hxl.if_(ct < paired_end):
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

            def rescale_subblock(t, ins, ct, g, kt_lo, kt_hi, wid, r_idx, p_idx):
                kt_base = g * W8A8_KGROUP_TILES
                src_base = hi.let(ct * kt + kt_base, name="w_src_sub")
                w_dst = w_i8[t % w_i8_stages]

                def store_partials(v_max_sf, v_sum_w, v_l1_w):
                    w_part.vstore(wid * 2, 0, v_sum_w)
                    w_part.vstore(wid * 2 + 1, 0, v_l1_w)
                    with hxl.if_(p_idx == 0):
                        with hxl.then_():
                            w_part.vstore(workers * 2 + r_idx, 0, v_max_sf)

                if nc == 1:
                    got = hi.w8a8_rescale_weight_range(
                        w_dst,
                        ins[0],
                        weights,
                        src_base=src_base,
                        dst_base=kt_base,
                        dst_stride=1,
                        kt_cnt=W8A8_KGROUP_TILES,
                        kt_lo=kt_lo,
                        kt_hi=kt_hi,
                    )
                    store_partials(*got)
                elif all_even_chunks:
                    dst_base = hi.let(((ct // 2) * kt + kt_base) * 2 + (ct % 2), name="w_dst_sub")
                    got = hi.w8a8_rescale_weight_range(
                        w_dst,
                        ins[0],
                        weights,
                        src_base=src_base,
                        dst_base=dst_base,
                        dst_stride=2,
                        kt_cnt=W8A8_KGROUP_TILES,
                        kt_lo=kt_lo,
                        kt_hi=kt_hi,
                    )
                    store_partials(*got)
                else:
                    paired_end = nc - (nc % 2)
                    with hxl.if_(ct < paired_end):
                        with hxl.then_():
                            dst_base = hi.let(
                                ((ct // 2) * kt + kt_base) * 2 + (ct % 2), name="w_dst_sp"
                            )
                            got = hi.w8a8_rescale_weight_range(
                                w_dst,
                                ins[0],
                                weights,
                                src_base=src_base,
                                dst_base=dst_base,
                                dst_stride=2,
                                kt_cnt=W8A8_KGROUP_TILES,
                                kt_lo=kt_lo,
                                kt_hi=kt_hi,
                            )
                            store_partials(*got)
                        with hxl.else_():
                            dst_base = hi.let(ct * kt + kt_base, name="w_dst_so")
                            got = hi.w8a8_rescale_weight_range(
                                w_dst,
                                ins[0],
                                weights,
                                src_base=src_base,
                                dst_base=dst_base,
                                dst_stride=1,
                                kt_cnt=W8A8_KGROUP_TILES,
                                kt_lo=kt_lo,
                                kt_hi=kt_hi,
                            )
                            store_partials(*got)

            def rescale(t, ins, _outs):
                if split_rescale:
                    wid = hxl.worker_id()
                    if split_full_waves > 0:
                        with hxl.serial(split_full_waves) as wv:
                            task = hi.let(wid * split_full_waves + wv, name="u_full")
                            ct = hi.let(task // n_groups, name="ct") if n_groups > 1 else task
                            g = hi.let(task % n_groups, name="g") if n_groups > 1 else 0
                            rescale_superblock(t, ins, ct, g, W8A8_KGROUP_TILES, nc)
                    r_idx = hi.let(wid // split_parts, name="r_idx") if split_rem > 1 else 0
                    p_idx = hi.let(wid % split_parts, name="p_idx")
                    u_rem = split_full_waves * workers + r_idx
                    ct_rem = hi.let(u_rem // n_groups, name="ct_rem") if n_groups > 1 else u_rem
                    g_rem = hi.let(u_rem % n_groups, name="g_rem") if n_groups > 1 else 0
                    kt_lo = hi.let((p_idx * W8A8_KGROUP_TILES) // split_parts, name="kt_lo")
                    kt_hi = hi.let(((p_idx + 1) * W8A8_KGROUP_TILES) // split_parts, name="kt_hi")
                    rescale_subblock(t, ins, ct_rem, g_rem, kt_lo, kt_hi, wid, r_idx, p_idx)
                    return
                cur_nc = hi.let(cur_nc_of(t), name="cur_nc") if has_nc_tail else nc
                with hxl.parallel(cur_nc * n_groups) as task:
                    ct = hi.let(task // n_groups, name="ct") if n_groups > 1 else task
                    g = hi.let(task % n_groups, name="g") if n_groups > 1 else 0
                    if tail_kt == 0:
                        rescale_superblock(t, ins, ct, g, W8A8_KGROUP_TILES, cur_nc)
                    elif full_groups == 0:
                        rescale_superblock(t, ins, ct, g, tail_kt, cur_nc)
                    else:
                        with hxl.if_(g < full_groups):
                            with hxl.then_():
                                rescale_superblock(t, ins, ct, g, W8A8_KGROUP_TILES, cur_nc)
                            with hxl.else_():
                                rescale_superblock(t, ins, ct, g, tail_kt, cur_nc)

            def start(t, _ins, _outs):
                if split_rescale:
                    for r_idx in range(split_rem):
                        u_rem = split_full_waves * workers + r_idx
                        w0 = r_idx * split_parts
                        v_max = hxl.reinterpret(
                            w_part.vload(workers * 2 + r_idx, 0), ty="float32x32"
                        )
                        v_sum = w_part.vload(w0 * 2, 0)
                        v_l1 = w_part.vload(w0 * 2 + 1, 0)
                        for p in range(1, split_parts):
                            v_sum = hi.let(H.Vw_vadd_VwVw(v_sum, w_part.vload((w0 + p) * 2, 0)))
                            v_l1 = hi.let(H.Vw_vadd_VwVw(v_l1, w_part.vload((w0 + p) * 2 + 1, 0)))
                        hi.w8a8_emit_scales_and_bias(
                            w_scales[t % 2],
                            w_bias[t % 2],
                            v_max,
                            v_sum,
                            v_l1,
                            weights,
                            scale_idx=u_rem,
                            bias_idx=u_rem * 4,
                        )
                hxl.hexagon.hmx_push_w8a8(
                    out[t % 2].ptr(0, 0),
                    act.ptr(0, 0),
                    w_i8[t % w_i8_stages].ptr(0, 0),
                    w_bias[t % 2].ptr(0, 0),
                    mt64,
                    cur_nc_of(t),
                    kt,
                )

            def wait(_t, _ins, _outs):
                hxl.hexagon.hmx_pop()

            def convert(t, _ins, outs):
                cur_nc = hi.let(cur_nc_of(t), name="cur_nc") if has_nc_tail else nc
                hi.w8a8_rows_from_tiles(
                    outs[0],
                    out[t % 2],
                    act_scales,
                    w_scales[t % 2],
                    nrows,
                    mt64,
                    cur_nc,
                    n_groups,
                    parallel=True,
                )

            def load_w(t):
                return hxl.rows(Wt, t * nc * kt, cur_nc_of(t) * kt)

            def store_y(t):
                y_cols = hi.let(cur_nc_of(t) * TILE, name="y_cols") if has_nc_tail else nc * TILE
                return hxl.rows(Y, row0, nrows, cols=(t * nc * TILE, y_cols))

            hxl.stream(
                n_chunks,
                loads=[(w_slots, load_w, 0)],
                stores=[(y_slots, store_y)],
                stages=[
                    hxl.stage(rescale, after=start),
                    hxl.stage(convert, before=wait),
                ],
                depth=depth,
                shared=True,
            )

        blocking.for_blocks(m_sym, rows, block)

    return matmul_w8a8


DECODE_PREFETCH_CHOICES = (16, 12, 8, 6, 4, 3, 2)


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
    #: Per-worker weight DMA prefetch depth (ring slots).
    n_prefetch: int = 2


def decode_layout(
    m: int | None,
    n: int,
    k: int,
    *,
    weights: str = "q4_0",
    workers: int = 6,
    max_m: int = 4,
    k_chunk: int | None = None,
    n_prefetch: int | None = None,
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
    kt, n_col_tiles = -(-k // TILE), n // TILE
    quantized = weights != "f16"
    if k_chunk is not None and (not isinstance(k_chunk, int) or not 1 <= k_chunk <= kt):
        raise ValueError(f"k_chunk={k_chunk!r} must be an int in 1..{kt}")
    if n_prefetch is not None and (not isinstance(n_prefetch, int) or n_prefetch < 1):
        raise ValueError(f"n_prefetch={n_prefetch!r} must be a positive int")
    budget = hxl.vtcm_budget() if budget is None else budget

    x_vecs = 9 if quantized else 16
    shared = hxl.vtcm_bytes((max_rows, kt * TILE), "float32") + hxl.vtcm_bytes(
        (max_rows * kt, x_vecs * TILE), "int32"
    )
    max_c = -(-n_col_tiles // workers)
    y_bytes = hxl.vtcm_bytes((max_rows, max_c * TILE), "float32")

    def size(kc, npref):
        packed = quantized and (kt % 2 == 0) and (kc % 2 == 0)
        if packed:
            w_bytes = hxl.vtcm_bytes(
                (kc // 2, 2 * quant.TILE_BYTES[weights]), "uint8", stages=npref
            )
        elif quantized:
            w_bytes = hxl.vtcm_bytes(
                (kc, quant.TILE_BYTES[weights]),
                "uint8",
                stages=npref,
                pitch=quant.TILE_PITCH[weights],
            )
        else:
            w_bytes = hxl.hmx_tiles_bytes(kc, stages=npref)
        return shared + workers * (w_bytes + y_bytes)

    min_pref = n_prefetch if n_prefetch is not None else 2
    if k_chunk is not None:
        kc = k_chunk
    else:
        # Prefer even k_chunk for quantized even-kt shapes so pairs stream contiguously (1D DMA).
        step = 2 if (quantized and kt % 2 == 0) else 1
        kc = None
        for cand in range(kt, 0, -step):
            if size(cand, min_pref) <= budget:
                kb = -(-kt // cand)
                bal = -(-kt // kb)
                if step == 2 and bal % 2:
                    bal += 1
                kc = bal if (bal <= kt and size(bal, min_pref) <= budget) else cand
                break
        if kc is None:
            most = blocking.largest(kt, lambda c: size(c, min_pref) <= budget)
            kc = blocking.balanced(kt, most) if most else 1

    k_blocks = -(-kt // kc)
    if n_prefetch is not None:
        npref = n_prefetch
    else:
        max_useful = max(2, max_c * k_blocks)
        npref = 2
        for cand in DECODE_PREFETCH_CHOICES:
            if cand <= max_useful and size(kc, cand) <= budget:
                npref = cand
                break
    return DecodeLayout(max_rows, kc, k_blocks, size(kc, npref), npref)


def make_decode_kernel(
    m: int | None,
    n: int,
    k: int,
    *,
    weights: str = "q4_0",
    workers: int = 6,
    max_m: int = 4,
    k_chunk: int | None = None,
    n_prefetch: int | None = None,
    budget: int | None = None,
):
    """Low-latency HVX GEMV decode over the same tiled ``Wt`` as :func:`make_hmx_kernel`.

    Intended for small batches (``m = 1..max_m``, default ``max_m=4``) where
    32-row HMX padding and per-chunk team barriers waste bandwidth.  The team
    stages and pre-splats ``X`` once into aligned HVX vectors (9 vectors per
    32-elem block for ``q4_0`` / ``q8_0``, 16 for ``f16``) via ``V_vdelta_VV``,
    eliminating scalar VTCM loads in the weight loop.  Workers then stream their
    column tiles independently through a deep loads-only prefetch ring (1D
    contiguous packed pairs for quantized even-``k`` shapes), compute with
    register-scalarized ``32x1`` / ``32x4`` / ``32x2`` v79 IEEE float loops,
    and write their output slice to DDR in one final 2D DMA.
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
        n_prefetch=n_prefetch,
        budget=budget,
    )
    max_rows, kc, k_blocks, npref = plan.max_m, plan.k_chunk, plan.k_blocks, plan.n_prefetch
    kt, n_col_tiles = -(-k // TILE), n // TILE
    max_c = -(-n_col_tiles // workers)
    tail = k % TILE
    quantized = weights != "f16"
    packed = quantized and (kt % 2 == 0) and (kc % 2 == 0)
    x_vecs = 9 if quantized else 16
    if quantized:
        w_type = hxl.Tensor((n_col_tiles * kt, quant.TILE_BYTES[weights]), "uint8")
    else:
        w_type = hxl.Tensor((n_col_tiles * kt, 1024), "float16")
    m_sym = hxl.dynamic("m", "int32") if dynamic_m else m
    n_acc = 4 if max_rows >= 4 else (2 if max_rows >= 2 else 1)

    @hxl.kernel()
    def matmul_decode(
        Wt: w_type,
        X: hxl.Tensor((m_sym, k), "float32"),
        Y: hxl.Tensor((m_sym, n), "float32"),
    ):
        # Shared activation staging: written once before the independent GEMV loop.
        x_raw = hxl.vtcm((max_rows, kt * TILE), "float32", name="x_raw")
        x_act = hxl.vtcm((max_rows * kt, x_vecs * TILE), "int32", name="x_act")
        hxl.device_entry(workers=workers)

        if packed:
            w_slots = hxl.vtcm(
                (kc // 2, 2 * quant.TILE_BYTES[weights]),
                "uint8",
                stages=npref,
                name="wq",
            )
        elif quantized:
            w_slots = hxl.vtcm(
                (kc, quant.TILE_BYTES[weights]),
                "uint8",
                stages=npref,
                pitch=quant.TILE_PITCH[weights],
                name="wq",
            )
        else:
            w_slots = hxl.hmx_tiles(kc, stages=npref, name="w")
        y_out = hxl.vtcm((max_rows, max_c * TILE), "float32", name="y_out")

        # Separate 1-vector local accumulators so codegen scalarizes every lane
        # into an HVX register (zero HVX_Vector[] stack arrays, zero qf32 spills).
        if quantized:
            acc_regs = [hxl.local((TILE,), "float32", name=f"acc{i}") for i in range(n_acc)]
            acc_lo = acc_hi = None
        else:
            acc_regs = None
            acc_lo = [hxl.local((TILE,), "float32", name=f"acclo{i}") for i in range(n_acc)]
            acc_hi = [hxl.local((TILE,), "float32", name=f"acchi{i}") for i in range(n_acc)]

        # 1. Stage X once into shared VTCM and pre-splat across all workers.
        if tail:
            with hxl.leader():
                with hxl.serial(m_sym) as r:
                    x_raw.vstore(r, (kt - 1) * TILE, hi.zero())
        hi.copy_shared(hxl.rows(x_raw, 0, m_sym, cols=(0, k)), hxl.rows(X, 0, m_sym))

        def pack_block(r, kb):
            vx = x_raw.vload(r, kb * TILE)
            row_kb = kb if (isinstance(r, int) and r == 0) else hi.let(r * kt + kb, name="xrow")
            if quantized:
                amax = hi.reduce_max_f32(hi.abs_f32(vx))
                d_a = hi.let(H.Vsf_vmpy_VsfVsf(amax, hi.splat_f32(1.0 / 127.0)))
                x_act.vstore(row_kb, 8 * TILE, d_a)
                inv = hi.let(H.Vsf_vmpy_VsfVsf(hi.inverse_f32_guard(amax), hi.splat_f32(127.0)))
                v_s = hi.let(H.Vsf_vmpy_VsfVsf(vx, inv))
                bias = H.V_vmux_QVV(
                    H.Q_vcmp_gt_VsfVsf(v_s, hi.zero()),
                    hi.splat_f32(0.5),
                    hi.splat_f32(-0.5),
                )
                v_i32 = hi.let(H.Vw_equals_Vsf(H.Vsf_vadd_VsfVsf(v_s, bias)))
                v_h = hi.let(H.Vh_vpack_VwVw_sat(v_i32, v_i32))
                v_b = hi.let(H.Vb_vpack_VhVh_sat(v_h, v_h))
                for g in range(8):
                    x_act.vstore(row_kb, g * TILE, hi.splat_lane_f32(v_b, g))
            else:
                v_hf = hi.f32_to_f16(vx, hi.zero())
                for p in range(16):
                    x_act.vstore(row_kb, p * TILE, hi.splat_lane_f32(v_hf, p))

        if not dynamic_m and m == 1:
            with hxl.parallel(kt) as kb:
                pack_block(0, kb)
        else:
            with hxl.parallel(m_sym * kt) as u:
                pack_block(hi.let(u // kt, name="r"), hi.let(u % kt, name="kb"))
        hxl.barrier()

        # 2. Each worker independently streams its column tiles (0 barriers).
        c_begin, c_count = hi.split(n_col_tiles)

        def emit_quant_scale_acc(v_scale_w, sums, row_kbs, v_one_f16):
            v_dw = hi.let(H.V_lo_W(H.Wsf_vmpy_VhfVhf(H.Vh_vshuff_Vh(v_scale_w), v_one_f16)))
            for i, (v_sum, x_kb) in enumerate(zip(sums, row_kbs)):
                v_comb = H.Vsf_vmpy_VsfVsf(v_dw, x_act.vload(x_kb, 8 * TILE))
                v_term = H.Vsf_vmpy_VsfVsf(H.Vsf_equals_Vw(v_sum), v_comb)
                acc_regs[i].vstore(0, H.Vsf_vadd_VsfVsf(acc_regs[i].vload(0), v_term))

        def emit_q4_planes(get_plane, row_kbs, mask_0f, v_eight):
            n_r = len(row_kbs)
            if n_r == 1:
                x_kb = row_kbs[0]
                for i in range(4):
                    vb = get_plane(i)
                    w_lo = hi.let(H.Vb_vsub_VbVb(H.V_vand_VV(vb, mask_0f), v_eight))
                    w_hi = hi.let(H.Vb_vsub_VbVb(H.Vub_vlsr_VubR(vb, 4), v_eight))
                    x0 = x_act.vload(x_kb, (2 * i) * TILE)
                    x1 = x_act.vload(x_kb, (2 * i + 1) * TILE)
                    if i == 0:
                        s0 = hi.let(H.Vw_vrmpy_VbVb(w_lo, x0))
                        s1 = hi.let(H.Vw_vrmpy_VbVb(w_hi, x1))
                    else:
                        s0 = hi.let(H.Vw_vrmpyacc_VwVbVb(s0, w_lo, x0))
                        s1 = hi.let(H.Vw_vrmpyacc_VwVbVb(s1, w_hi, x1))
                return [hi.let(H.Vw_vadd_VwVw(s0, s1))]
            sums = [None] * n_r
            for i in range(4):
                vb = get_plane(i)
                w_lo = hi.let(H.Vb_vsub_VbVb(H.V_vand_VV(vb, mask_0f), v_eight))
                w_hi = hi.let(H.Vb_vsub_VbVb(H.Vub_vlsr_VubR(vb, 4), v_eight))
                for r, x_kb in enumerate(row_kbs):
                    x0 = x_act.vload(x_kb, (2 * i) * TILE)
                    x1 = x_act.vload(x_kb, (2 * i + 1) * TILE)
                    if i == 0:
                        s = hi.let(H.Vw_vrmpy_VbVb(w_lo, x0))
                    else:
                        s = hi.let(H.Vw_vrmpyacc_VwVbVb(sums[r], w_lo, x0))
                    sums[r] = hi.let(H.Vw_vrmpyacc_VwVbVb(s, w_hi, x1))
            return sums

        def emit_q8_planes(get_plane, row_kbs):
            n_r = len(row_kbs)
            sums = [None] * n_r
            for g in range(8):
                v_w = get_plane(g)
                for r, x_kb in enumerate(row_kbs):
                    x_v = x_act.vload(x_kb, g * TILE)
                    if g == 0:
                        sums[r] = hi.let(H.Vw_vrmpy_VbVb(v_w, x_v))
                    else:
                        sums[r] = hi.let(H.Vw_vrmpyacc_VwVbVb(sums[r], v_w, x_v))
            return sums

        def run_rows(w_buf, c_local, kb_idx, kb0, k_cnt, row_exprs):
            n_r = len(row_exprs)
            row_bases = [
                0 if (isinstance(r_e, int) and r_e == 0) else hi.let(r_e * kt, name=f"xbase{i}")
                for i, r_e in enumerate(row_exprs)
            ]

            def x_kbs(kb):
                return [kb if rb == 0 else rb + kb for rb in row_bases]

            def load_w_vec(row, off):
                return hi.let(w_buf.vload(row, off)) if n_r > 1 else w_buf.vload(row, off)

            if quantized:
                if k_blocks == 1:
                    for i in range(n_r):
                        acc_regs[i].vstore(0, H.V_vzero())
                else:
                    with hxl.if_(kb_idx == 0):
                        with hxl.then_():
                            for i in range(n_r):
                                acc_regs[i].vstore(0, H.V_vzero())
                        with hxl.else_():
                            for i, r_e in enumerate(row_exprs):
                                acc_regs[i].vstore(0, y_out.vload(r_e, c_local * TILE))

                v_one_f16 = hi.splat_f16(1.0)
                if packed:
                    k_pairs = k_cnt // 2 if isinstance(k_cnt, int) else hi.let(k_cnt // 2)
                    if weights == "q4_0":
                        mask_0f, v_eight = H.Vb_vsplat_R(0x0F), H.Vb_vsplat_R(8)
                        with hxl.serial(k_pairs, unroll=False) as p:
                            kb_even = 2 * p if k_blocks == 1 else kb0 + 2 * p
                            kbs0 = x_kbs(kb_even)
                            sums0 = emit_q4_planes(
                                lambda i: hi.let(w_buf.vload(p, 128 * i)), kbs0, mask_0f, v_eight
                            )
                            v4 = hi.let(w_buf.vload(p, 512))
                            emit_quant_scale_acc(v4, sums0, kbs0, v_one_f16)
                            v_prev = [v4]

                            def next_q4(i):
                                v_next = hi.let(w_buf.vload(p, 128 * (5 + i)))
                                vb = hi.let(H.V_valign_VVR(v_next, v_prev[0], 64))
                                v_prev[0] = v_next
                                return vb

                            kbs1 = x_kbs(kb_even + 1)
                            sums1 = emit_q4_planes(next_q4, kbs1, mask_0f, v_eight)
                            emit_quant_scale_acc(H.V_vror_VR(v_prev[0], 64), sums1, kbs1, v_one_f16)
                    else:
                        with hxl.serial(k_pairs, unroll=False) as p:
                            kb_even = 2 * p if k_blocks == 1 else kb0 + 2 * p
                            kbs0 = x_kbs(kb_even)
                            sums0 = emit_q8_planes(lambda g: load_w_vec(p, 128 * g), kbs0)
                            v8 = hi.let(w_buf.vload(p, 1024))
                            emit_quant_scale_acc(v8, sums0, kbs0, v_one_f16)
                            v_prev = [v8]

                            def next_q8(g):
                                v_next = hi.let(w_buf.vload(p, 128 * (9 + g)))
                                v_w = hi.let(H.V_valign_VVR(v_next, v_prev[0], 64))
                                v_prev[0] = v_next
                                return v_w

                            kbs1 = x_kbs(kb_even + 1)
                            sums1 = emit_q8_planes(next_q8, kbs1)
                            emit_quant_scale_acc(H.V_vror_VR(v_prev[0], 64), sums1, kbs1, v_one_f16)
                else:
                    if weights == "q4_0":
                        mask_0f, v_eight = H.Vb_vsplat_R(0x0F), H.Vb_vsplat_R(8)
                        with hxl.serial(k_cnt, unroll=False) as b:
                            kbs = x_kbs(b if k_blocks == 1 else kb0 + b)
                            sums = emit_q4_planes(
                                lambda i: hi.let(w_buf.vload(b, 128 * i)), kbs, mask_0f, v_eight
                            )
                            emit_quant_scale_acc(
                                w_buf.vload(b, quant.SCALES_AT["q4_0"]), sums, kbs, v_one_f16
                            )
                    else:
                        with hxl.serial(k_cnt, unroll=False) as b:
                            kbs = x_kbs(b if k_blocks == 1 else kb0 + b)
                            sums = emit_q8_planes(lambda g: load_w_vec(b, 128 * g), kbs)
                            emit_quant_scale_acc(
                                w_buf.vload(b, quant.SCALES_AT["q8_0"]), sums, kbs, v_one_f16
                            )

                for i, r_e in enumerate(row_exprs):
                    y_out.vstore(r_e, c_local * TILE, acc_regs[i].vload(0))
            else:
                for i in range(n_r):
                    acc_lo[i].vstore(0, H.V_vzero())
                    acc_hi[i].vstore(0, H.V_vzero())
                with hxl.serial(k_cnt, unroll=False) as b:
                    kbs = x_kbs(b if k_blocks == 1 else kb0 + b)
                    aw = [
                        hi.let(H.W_vcombine_VV(acc_hi[i].vload(0), acc_lo[i].vload(0)))
                        for i in range(n_r)
                    ]
                    for p in range(16):
                        v_w = load_w_vec(b, 64 * p)
                        for i, x_kb in enumerate(kbs):
                            aw[i] = hi.let(
                                H.Wsf_vmpyacc_WsfVhfVhf(aw[i], v_w, x_act.vload(x_kb, p * TILE))
                            )
                    for i in range(n_r):
                        acc_lo[i].vstore(0, H.V_lo_W(aw[i]))
                        acc_hi[i].vstore(0, H.V_hi_W(aw[i]))
                if k_blocks == 1:
                    for i, r_e in enumerate(row_exprs):
                        y_out.vstore(
                            r_e,
                            c_local * TILE,
                            H.Vsf_vadd_VsfVsf(acc_lo[i].vload(0), acc_hi[i].vload(0)),
                        )
                else:
                    with hxl.if_(kb_idx == 0):
                        with hxl.then_():
                            for i, r_e in enumerate(row_exprs):
                                y_out.vstore(
                                    r_e,
                                    c_local * TILE,
                                    H.Vsf_vadd_VsfVsf(acc_lo[i].vload(0), acc_hi[i].vload(0)),
                                )
                        with hxl.else_():
                            for i, r_e in enumerate(row_exprs):
                                v_chunk = hi.let(
                                    H.Vsf_vadd_VsfVsf(acc_lo[i].vload(0), acc_hi[i].vload(0))
                                )
                                y_out.vstore(
                                    r_e,
                                    c_local * TILE,
                                    H.Vsf_vadd_VsfVsf(y_out.vload(r_e, c_local * TILE), v_chunk),
                                )

        def compute(t, ins, _outs):
            w_buf = ins[0]
            if k_blocks == 1:
                c_local, kb_idx, kb0, k_cnt = t, 0, 0, kt
            else:
                c_local = hi.let(t // k_blocks, name="c_local")
                kb_idx = hi.let(t % k_blocks, name="kb_idx")
                kb0 = hi.let(kb_idx * kc, name="kb0")
                k_cnt = kc if kt % kc == 0 else hi.let(hxl.min(kc, kt - kb0), name="k_cnt")

            def run_general():
                with hxl.serial(m_sym // 2) as rp:
                    run_rows(w_buf, c_local, kb_idx, kb0, k_cnt, [2 * rp, 2 * rp + 1])
                with hxl.if_((m_sym % 2) != 0):
                    with hxl.then_():
                        run_rows(w_buf, c_local, kb_idx, kb0, k_cnt, [m_sym - 1])

            if (not dynamic_m and m == 1) or (dynamic_m and max_rows == 1):
                run_rows(w_buf, c_local, kb_idx, kb0, k_cnt, [0])
            elif not dynamic_m and m == 4:
                run_rows(w_buf, c_local, kb_idx, kb0, k_cnt, [0, 1, 2, 3])
            elif not dynamic_m and m == 2:
                run_rows(w_buf, c_local, kb_idx, kb0, k_cnt, [0, 1])
            elif not dynamic_m:
                for r0 in range(0, m - 1, 2):
                    run_rows(w_buf, c_local, kb_idx, kb0, k_cnt, [r0, r0 + 1])
                if m % 2:
                    run_rows(w_buf, c_local, kb_idx, kb0, k_cnt, [m - 1])
            elif max_rows >= 4:
                with hxl.if_(m_sym == 1):
                    with hxl.then_():
                        run_rows(w_buf, c_local, kb_idx, kb0, k_cnt, [0])
                    with hxl.else_():
                        with hxl.if_(m_sym == 4):
                            with hxl.then_():
                                run_rows(w_buf, c_local, kb_idx, kb0, k_cnt, [0, 1, 2, 3])
                            with hxl.else_():
                                run_general()
            else:
                with hxl.if_(m_sym == 1):
                    with hxl.then_():
                        run_rows(w_buf, c_local, kb_idx, kb0, k_cnt, [0])
                    with hxl.else_():
                        run_general()

        if packed:
            pair_bytes = 2 * quant.TILE_BYTES[weights]
            kt_pairs, kc_pairs = kt // 2, kc // 2
            if k_blocks == 1:

                def load_w_packed(t):
                    return hxl.rows(
                        Wt,
                        (c_begin + t) * kt_pairs,
                        kt_pairs,
                        cols=(0, pair_bytes),
                        pitch=pair_bytes,
                    )

                hxl.stream(
                    c_count,
                    loads=[(w_slots, load_w_packed)],
                    compute=compute,
                    depth=npref,
                )
            else:

                def load_chunk_packed(t):
                    c = c_begin + t // k_blocks
                    p0 = (t % k_blocks) * kc_pairs
                    if kt_pairs % kc_pairs == 0:
                        cnt_p = kc_pairs
                    else:
                        cnt_p = hxl.min(kc_pairs, kt_pairs - p0)
                    return hxl.rows(
                        Wt,
                        c * kt_pairs + p0,
                        cnt_p,
                        cols=(0, pair_bytes),
                        pitch=pair_bytes,
                    )

                hxl.stream(
                    c_count * k_blocks,
                    loads=[(w_slots, load_chunk_packed)],
                    compute=compute,
                    depth=npref,
                )
        elif k_blocks == 1:
            hxl.stream(
                c_count,
                loads=[(w_slots, lambda t: hxl.rows(Wt, (c_begin + t) * kt, kt))],
                compute=compute,
                depth=npref,
            )
        else:

            def load_chunk(t):
                c = c_begin + t // k_blocks
                kb0 = (t % k_blocks) * kc
                cnt = kc if kt % kc == 0 else hxl.min(kc, kt - kb0)
                return hxl.rows(Wt, c * kt + kb0, cnt)

            hxl.stream(
                c_count * k_blocks,
                loads=[(w_slots, load_chunk)],
                compute=compute,
                depth=npref,
            )

        # 3. Flush this worker's entire output slice to DDR in one 2D DMA.
        with hxl.if_(c_count > 0):
            with hxl.then_():
                y_cols = hi.let(c_count * TILE, name="y_cols")
                hi.copy(
                    hxl.rows(Y, 0, m_sym, cols=(c_begin * TILE, y_cols)),
                    hxl.rows(y_out, 0, m_sym, cols=(0, y_cols)),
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
