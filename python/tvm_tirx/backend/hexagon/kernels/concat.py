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
"""``concat`` (``HTP_OP_CONCAT``, ``concat-ops.c``): ``Y = concatenate([A, B], axis)``.

llama.cpp's own summary (``dma-copy.h``): concat "is two such copies into two
views of its destination", a same-type copy being DMA only.  A view of the
destination is a window ``hxl.rows(Y, r0, n, cols=(c0, width))``:

* ``axis=0``, ``B``'s rows after ``A``'s: ``Y[:ra] = A``, ``Y[ra:] = B``;
* ``axis=1``, ``B``'s columns after ``A``'s in every row: ``Y[:, :ca] = A``,
  ``Y[:, ca:] = B``.  One 2-D descriptor moves a whole side: its row size is
  the side's width and its destination stride is a row of ``Y``.

DDR to DDR, no VTCM, no HVX, no team (``hi.copy``; a descriptor moves at
most 65535 rows).  ggml tensors have up to four axes: concatenating
contiguous ones along any axis is this kernel on their flattened views, with
everything in front of the axis as the rows and the rest as the columns
(``axis=1``): :func:`ggml_view` gives those shapes.  The rows are the batches
of the concatenation, so they must be the axes *above* ggml's ``dim``: for
``A.ne = [11, 12, 13, 14]``, ``B.ne = [11, 7, 13, 14]``, ``dim = 1`` that is
``A = (182, 132)``, ``B = (182, 77)``; flattening to ``(11, 2184)`` and
``(11, 1274)`` keeps the element counts but joins the wrong pieces.

Quantized sides (ggml blocks) are rows of halfwords here: blocks move whole.

Not covered: sides of another type than the result (llama.cpp streams those
through VTCM and converts, like the converting ``cpy``), transposed sides and
its ``gather_rows`` path for narrow strided rows.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon import quant
from tvm_tirx.backend.hexagon.lite import idioms as hi
from tvm_tirx.backend.hexagon.lite.memory import MAX_DMA_ROWS


def out_shape(a_shape, b_shape, axis: int) -> tuple[int, int]:
    """The shape of ``concatenate([A, B], axis)`` for 2-D ``A`` and ``B``."""
    (ra, ca), (rb, cb) = a_shape, b_shape
    if axis == 0 and ca == cb:
        return ra + rb, ca
    if axis == 1 and ra == rb:
        return ra, ca + cb
    raise ValueError(
        f"concat of {tuple(a_shape)} and {tuple(b_shape)} along axis {axis}: the axis is 0 or "
        "1, and the sides agree in the other one"
    )


def ggml_view(
    ne_a, ne_b, dim: int, *, fmt: str | None = None
) -> tuple[tuple[int, int], tuple[int, int], int]:
    """``(a_shape, b_shape, axis)`` of ``make_kernel`` for ggml's ``concat(A, B, dim)``.

    ``ne_a``, ``ne_b`` are ggml's ``ne`` (innermost axis first) of contiguous
    sides; they agree on every axis but ``dim``.  Each row is one batch (one
    index of the axes above ``dim``), A's part of it and then B's.

    ``fmt`` (``"q4_0"``, ``"q8_0"``): the sides are ggml blocks of 32 values,
    which a concatenation moves whole, so it is one of ``uint16`` rows (a
    block is 9 or 17 halfwords; :func:`make_kernel` with ``dtype="uint16"``).
    """
    ne_a, ne_b = list(ne_a) + [1] * (4 - len(ne_a)), list(ne_b) + [1] * (4 - len(ne_b))
    if not 0 <= dim < 4:
        raise ValueError(f"concat dim {dim}: ggml has axes 0..3")
    if any(ne_a[i] != ne_b[i] for i in range(4) if i != dim):
        raise ValueError(f"concat of ne {ne_a} and {ne_b} along {dim}: other axes differ")
    if fmt is not None:
        if ne_a[0] % quant.QK or ne_b[0] % quant.QK:
            raise ValueError(
                f"{fmt} rows are blocks of {quant.QK} values: ne0 {ne_a[0]}, {ne_b[0]}"
            )
        hw = quant.BLOCK_BYTES[fmt] // 2
        ne_a[0], ne_b[0] = ne_a[0] // quant.QK * hw, ne_b[0] // quant.QK * hw
    rows = int(np.prod(ne_a[dim + 1 :]))
    return (rows, int(np.prod(ne_a[: dim + 1]))), (rows, int(np.prod(ne_b[: dim + 1]))), 1


def ggml_reference(A, B, *, dim: int):
    """ggml's ``concat`` on numpy arrays in ggml's axis order reversed (``ne[3]`` first)."""
    return np.concatenate([A, B], axis=A.ndim - 1 - dim)


def make_kernel(a_shape, b_shape, axis: int, *, dtype: str = "float32", block: int = MAX_DMA_ROWS):
    """``Y = concatenate([A, B], axis)`` for 2-D ``A`` and ``B`` of one ``dtype``.

    ``block`` is the rows per DMA descriptor (default: the descriptor's limit).
    """
    a_shape, b_shape = tuple(a_shape), tuple(b_shape)
    y_shape = out_shape(a_shape, b_shape, axis)
    b_origin = (a_shape[0], 0) if axis == 0 else (0, a_shape[1])

    @hxl.kernel()
    def concat(
        A: hxl.Tensor(a_shape, dtype),
        B: hxl.Tensor(b_shape, dtype),
        Y: hxl.Tensor(y_shape, dtype),
    ):
        hxl.device_entry(workers=1)  # nothing to compute: the DMA engine does the work
        for (r0, c0), side, (n, width) in (((0, 0), A, a_shape), (b_origin, B, b_shape)):
            # Y[r0 : r0 + n, c0 : c0 + width] = side
            hi.copy(hxl.rows(Y, r0, n, cols=(c0, width)), hxl.rows(side, 0, n), block=block)

    return concat


def inputs(a_shape, b_shape, axis: int, *, dtype: str = "float32", seed: int = 0):
    rng = np.random.default_rng(seed)
    return {
        "A": (rng.standard_normal(a_shape) * 100).astype(dtype),
        "B": (rng.standard_normal(b_shape) * 100).astype(dtype),
        "Y": np.zeros(out_shape(a_shape, b_shape, axis), dtype),
    }


def reference(A, B, Y, **_):
    axis = 0 if Y.shape[1] == A.shape[1] else 1
    return {"Y": np.concatenate([A, B], axis=axis)}
