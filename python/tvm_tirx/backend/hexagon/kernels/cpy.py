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
"""``cpy`` (``HTP_OP_CPY``, ``cpy-ops.c``): ``Y = X``, converted or transposed.

ggml's ``cpy`` / ``cont`` / ``dup`` is the op that only moves a tensor.
llama.cpp picks a path by what differs between the two sides, and so does
this module:

* same type and shape (``cpy_sameshape_sametype``): DMA does all of it, DDR to
  DDR, with no VTCM hop, no HVX and no team.  One descriptor moves up to
  65535 rows (its row count is 16 bits): ``hi.copy``, in such blocks;
* another float type (``cpy_sameshape_convert``): the identity of the
  element-wise unary kernel, whose row loop converts f16 <-> f32, over blocks
  of a worker's share of the rows, at most what fills a 32 KiB VTCM slot;
* a transposed source (``cpy_transpose``, what ``ggml_cont`` of a permuted
  view asks for): :func:`make_transposed`;
* f32 to ``q4_0``, or ``q4_0`` / ``q8_0`` to f32 (ggml's ``cpy`` to and from a
  quantized tensor, which llama.cpp's Hexagon backend does not take):
  :func:`make_quantized`, rows of ggml blocks streamed through VTCM like the
  float conversions.  Each ``q4_0`` block is one f32 vector in and 18 bytes
  out (:func:`~tvm_tirx.backend.hexagon.lite.idioms.q4_0_block_from_f32`,
  stored with ``vmemu`` in rising order); two blocks come back as two f32
  vectors (:func:`~tvm_tirx.backend.hexagon.lite.idioms.f32_from_quant_row`,
  ggml's values to the bit).

The transposition is where the hardware's gather comes in.  One ``vgather``
fills one HVX vector with 32 (f32) or 64 (f16) elements from anywhere in a
VTCM region: lane ``i`` gets the element ``offsets[i]`` bytes into it.  With
offsets one row apart that is a column of the staged tile, i.e. a row of the
transposed one::

    staged[g*L + 0]  . . x0  . .
    staged[g*L + 1]  . . x1  . .     vgather     turned[j]  ... | x0 x1 ... x(L-1) | ...
       ...                           ------->                     vector g of row j
    staged[g*L+L-1]  . . xL-1 . .
                         ^ column j

So a tile is: DMA in, one gather per (vector of rows, column), a
``scatter_release`` (gathers are asynchronous), DMA out; ``hxl.stream`` runs
the tiles.  The offsets are one constant vector (``hi.const_vec``); what moves
is the base address, and the limit ``Mu`` leaves out the rows that a short
last tile does not have.  ``buf.vgather`` computes both from the views.

Not covered: llama.cpp's ``packed`` layout for results with rows shorter than
a vector, its ``gather_rows`` path for narrow strided rows, and reshaping
copies.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon import quant
from tvm_tirx.backend.hexagon.kernels import elementwise
from tvm_tirx.backend.hexagon.lite import idioms as hi
from tvm_tirx.backend.hexagon.lite.memory import HALFWORD_REGION, MAX_DMA_ROWS, lanes, padded

#: One VTCM slot of the converting copy (llama.cpp ``HTP_COPY_VTCM_BLK_BYTES``):
#: big enough that a DMA descriptor moves many short rows at once.
BLOCK_BYTES = 32 * 1024

#: The staged tile of a transposition (llama.cpp ``HTP_COPY_TRANSPOSE_BLK_BYTES``).
TILE_BYTES = 64 * 1024

#: Element types ``vgather`` moves: 4 bytes with word offsets, 2 with halfword offsets.
TRANSPOSED_DTYPES = ("float32", "float16", "int32", "int16")


def _itemsize(dtype: str) -> int:
    return np.dtype(dtype).itemsize


def make_kernel(
    rows: int,
    cols: int,
    *,
    dtype: str = "float32",
    out_dtype: str | None = None,
    block: int | None = None,
    workers: int = 6,
):
    """``Y = X``, ``rows x cols``: ``X`` is ``dtype``, ``Y`` ``out_dtype`` (or ``dtype``).

    ``block`` is the rows per DMA descriptor: by default the descriptor's
    limit for a plain copy, and for a converting one a worker's share of the
    rows, at most what fills a 32 KiB slot.
    ``workers`` is the team of the converting copy; a plain copy is issued by
    one thread, as llama.cpp does it.
    """
    out_dtype = out_dtype or dtype
    if dtype in quant.FORMATS or out_dtype in quant.FORMATS:
        return make_quantized(
            rows, cols, dtype=dtype, out_dtype=out_dtype, block=block, workers=workers
        )
    if out_dtype != dtype:
        row_bytes = max(padded(cols, t) * _itemsize(t) for t in (dtype, out_dtype))
        block = block or max(1, min(-(-rows // workers), BLOCK_BYTES // row_bytes))
        return elementwise.make_unary(
            "cpy", rows, cols, dtype=dtype, out_dtype=out_dtype, block=block, workers=workers
        )
    block = block or MAX_DMA_ROWS

    @hxl.kernel()
    def cpy(X: hxl.Tensor((rows, cols), dtype), Y: hxl.Tensor((rows, cols), dtype)):
        hxl.device_entry(workers=1)  # nothing to compute: the DMA engine does the work
        hi.copy(hxl.rows(Y, 0, rows), hxl.rows(X, 0, rows), block=block)

    return cpy


#: (from, to) of :func:`make_quantized`.
QUANT_CONVERSIONS = (("float32", "q4_0"), ("q4_0", "float32"), ("q8_0", "float32"))


def quant_row(cols: int, fmt: str) -> tuple[int, int]:
    """``(width, pitch)`` in halfwords of a VTCM row of ``cols`` values in ggml ``fmt`` blocks.

    The pitch leaves a vector's room behind the last block: the loads and
    stores of a block are whole unaligned vectors.
    """
    if cols % quant.QK:
        raise ValueError(f"{fmt} rows are blocks of {quant.QK} values, got {cols} columns")
    width = cols // quant.QK * hi.QUANT_BLOCK_HALFWORDS[fmt]
    return width, padded(width + lanes("uint16"), "uint16")


def make_quantized(
    rows: int,
    cols: int,
    *,
    dtype: str = "float32",
    out_dtype: str = "q4_0",
    block: int | None = None,
    workers: int = 6,
):
    """``Y = X``, ``rows x cols`` values, one side in ggml's ``q4_0`` / ``q8_0`` blocks.

    A quantized side is a ``uint16`` tensor of ``rows x cols/32 * 9`` (``q4_0``)
    or ``* 17`` (``q8_0``) halfwords: ggml's row layout
    (:func:`~tvm_tirx.backend.hexagon.quant.block_rows`).  ``block`` and
    ``workers`` are as for the float conversions of :func:`make_kernel`.
    """
    if (dtype, out_dtype) not in QUANT_CONVERSIONS:
        raise ValueError(f"cpy {dtype} -> {out_dtype}: supported are {QUANT_CONVERSIONS}")
    quantize = out_dtype in quant.FORMATS
    fmt = out_dtype if quantize else dtype
    width, pitch = quant_row(cols, fmt)
    n_blocks, hw = cols // quant.QK, hi.QUANT_BLOCK_HALFWORDS[fmt]
    row_bytes = max(padded(cols, "float32") * 4, pitch * 2)
    block = block or max(1, min(-(-rows // workers), BLOCK_BYTES // row_bytes))
    f_side, q_side = ((rows, cols), "float32"), ((rows, width), "uint16")
    (x_shape, x_dtype), (y_shape, y_dtype) = (f_side, q_side) if quantize else (q_side, f_side)

    def convert(src, dst):
        if quantize:  # one block per f32 vector, stored over the scrap of the one before
            with hxl.serial(n_blocks) as b:
                dst.vstoreu(b * hw, hi.q4_0_block_from_f32(src.vload(b * quant.QK)))
            return
        pairs, odd = divmod(n_blocks, 2)
        if pairs:
            with hxl.serial(pairs) as p:
                lo, high = hi.f32_from_quant_row(src, p, n_blocks, fmt)
                dst.vstore(2 * quant.QK * p, lo)
                dst.vstore(2 * quant.QK * p + quant.QK, high)
        if odd:
            lo, _ = hi.f32_from_quant_row(src, pairs, n_blocks, fmt)
            dst.vstore(2 * quant.QK * pairs, lo)

    @hxl.kernel()
    def cpy_quant(X: hxl.Tensor(x_shape, x_dtype), Y: hxl.Tensor(y_shape, y_dtype)):
        hxl.device_entry(workers=workers)
        blocks = hi.row_blocks(rows, block)

        def slots(shape, dtype, name):
            q = dtype == "uint16"
            return hxl.vtcm(
                (block, shape[1]), dtype, stages=2, pitch=pitch if q else None, name=name
            )

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                convert(ins[0][r], outs[0][r])

        hxl.stream(
            blocks.count,
            loads=[(slots(x_shape, x_dtype, "x"), blocks.of(X))],
            stores=[(slots(y_shape, y_dtype, "y"), blocks.of(Y))],
            compute=compute,
        )

    return cpy_quant


def quantized_inputs(rows: int, cols: int, *, dtype="float32", out_dtype="q4_0", seed: int = 0):
    """Operands of :func:`make_quantized`: normal values, quantized on the quantized side."""
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((rows, cols)) * 4).astype(np.float32)
    if out_dtype in quant.FORMATS:
        return {"X": x, "Y": np.zeros((rows, quant_row(cols, out_dtype)[0]), np.uint16)}
    return {"X": quant.block_rows(x, dtype), "Y": np.zeros((rows, cols), np.float32)}


def dequantized_reference(fmt: str):
    """The reference of ``make_quantized(..., dtype=fmt, out_dtype="float32")``: exact."""
    return lambda X, Y, **_: {"Y": quant.dequantize_rows(X, fmt)}


def tile_shape(rows: int, cols: int, dtype: str = "float32") -> tuple[int, int]:
    """Source rows and columns of one tile, as ``htp_copy_transpose_layout_build`` picks them.

    About 64 KiB, and whole vectors of source rows (a gather takes one element
    from each of 32 or 64 rows): up to 256 rows, then the columns that fit, at
    most 1024 of f32 or 256 of f16, whose gather offsets are 16 bits.  A source
    with no more columns than a vector has lanes is staged with all of them,
    as many rows as fit.
    """
    size, width = _itemsize(dtype), lanes(dtype)
    if cols <= width:
        return min(TILE_BYTES // (cols * size) // width * width, padded(rows, dtype)), cols
    tile_rows = min(padded(rows, dtype), 256)
    fit = TILE_BYTES // (tile_rows * size) // width * width
    return tile_rows, min(fit, 1024 if size == 4 else 256, padded(cols, dtype))


def make_transposed(
    rows: int,
    cols: int,
    *,
    dtype: str = "float32",
    tile: tuple[int, int] | None = None,
    workers: int = 6,
):
    """``Y (cols x rows) = X (rows x cols)`` transposed, both ``dtype``.

    ``tile`` is ``(source rows, source columns)`` per tile, by default
    :func:`tile_shape`; the rows must be whole vectors.
    """
    if dtype not in TRANSPOSED_DTYPES:
        raise ValueError(f"a transposing copy moves {TRANSPOSED_DTYPES}, got {dtype!r}")
    size, width = _itemsize(dtype), lanes(dtype)
    tile_rows, tile_cols = tile or tile_shape(rows, cols, dtype)
    if tile_rows < width or tile_rows % width or tile_cols < 1:
        raise ValueError(
            f"a tile takes whole vectors of source rows ({width} of {dtype}) and at least one "
            f"column, got {tile_rows} x {tile_cols}"
        )
    # One more element per staged row than the tile is wide: the lanes of a gather
    # are a pitch apart, and llama.cpp keeps that off a multiple of the vector
    # size ("to avoid VTCM bank conflicts").
    pitch = tile_cols + 1
    if size == 2 and (width - 1) * pitch * size >= HALFWORD_REGION:
        raise ValueError(
            f"a tile of 2-byte elements takes at most 256 columns, got {tile_cols}: the "
            "offsets of its gathers are 16 bits"
        )
    n_row_tiles, n_col_tiles = -(-rows // tile_rows), -(-cols // tile_cols)

    def clip(block, total, start):
        return block if total % block == 0 else hxl.min(block, total - start)

    @hxl.kernel()
    def cpy_transposed(X: hxl.Tensor((rows, cols), dtype), Y: hxl.Tensor((cols, rows), dtype)):
        hxl.device_entry(workers=workers)
        begin, count = hi.split(n_row_tiles * n_col_tiles)
        staged = hxl.vtcm((tile_rows, tile_cols), dtype, stages=2, pitch=pitch, name="staged")
        turned = hxl.vtcm((tile_cols, tile_rows), dtype, stages=2, name="turned")
        # Lane i of a gather reads row i of the staged tile: offsets one pitch apart.
        down = hi.const_vec(
            [i * staged.pitch * size for i in range(width)], f"int{8 * size}", name="down"
        )

        def tile_of(t):  # first row, rows, first column, columns of this worker's tile t
            g = begin + t
            r0, c0 = (g // n_col_tiles) * tile_rows, (g % n_col_tiles) * tile_cols
            return r0, clip(tile_rows, rows, r0), c0, clip(tile_cols, cols, c0)

        def src(t):
            r0, nr, c0, nc = tile_of(t)
            return hxl.rows(X, r0, nr, cols=(c0, nc))

        def dst(t):
            r0, nr, c0, nc = tile_of(t)
            return hxl.rows(Y, c0, nc, cols=(r0, nr))

        def transpose(t, ins, outs):
            _, nr, _, nc = tile_of(t)
            with hxl.serial((nr + width - 1) // width) as g:  # one vector of source rows
                first = g * width
                with hxl.serial(nc) as j:  # a source column is a row of the result
                    column = hxl.rows(ins[0], first, hxl.min(width, nr - first), cols=(j, 1))
                    outs[0].vgather(j, first, column, down)
            hxl.hexagon.scatter_release(outs[0].ptr(0, 0))  # before DMA reads the tile

        hxl.stream(count, loads=[(staged, src)], stores=[(turned, dst)], compute=transpose)

    return cpy_transposed


def inputs(
    rows: int,
    cols: int,
    *,
    dtype: str = "float32",
    out_dtype: str | None = None,
    transposed: bool = False,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, cols)) * 100
    shape = (cols, rows) if transposed else (rows, cols)
    return {"X": x.astype(dtype), "Y": np.zeros(shape, out_dtype or dtype)}


def reference(X, Y, **_):
    return {"Y": X.astype(Y.dtype)}


def transposed_reference(X, **_):
    return {"Y": np.ascontiguousarray(X.T)}
