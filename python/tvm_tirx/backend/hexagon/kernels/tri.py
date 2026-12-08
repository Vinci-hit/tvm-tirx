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
"""The triangles of a matrix, ``Y = tri(X)`` (llama.cpp ``tri_f32``, ggml's ``ggml_tri``).

``Y`` is ``X`` with zeros outside one triangle.  Row ``r`` of a matrix keeps
the columns on one side of an edge that moves with the row:

==============  =========  ===================
kind            ggml type  row ``r`` keeps
==============  =========  ===================
``upper_diag``  0          columns ``>= r``
``upper``       1          columns ``> r``
``lower_diag``  2          columns ``<= r``
``lower``       3          columns ``< r``
==============  =========  ===================

So this is the unary kernel with a function of the position: ``row_map(...,
index=True)`` hands the vector function the column in lane 0, and
``hi.leading_lanes(edge - column)`` is the predicate of the lanes left of the
edge, for any edge (none of the lanes, some, all).  Then one ``V_vmux_QVV``
with zero.  Three instructions for a vector whatever its place in the row;
llama.cpp's row function branches three ways per vector (copy, zero, or
``Q_vsetq_R`` and a mux) because ``Q_vsetq_R`` cannot express "all".

The mux moves bits, so f16 rows run on 64 lanes with no conversion (llama.cpp
has the f32 row function only).
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

H = hxl.hvx

#: kind -> (the columns left of the edge are kept, the edge of row r is at r + this).
KINDS = {
    "upper_diag": (False, 0),
    "upper": (False, 1),
    "lower_diag": (True, 1),
    "lower": (True, 0),
}


def make_kernel(
    kind: str,
    rows: int,
    cols: int,
    *,
    height: int | None = None,
    dtype: str = "float32",
    block: int = 2,
    workers: int = 6,
):
    """``Y = tri(X)`` for ``rows x cols`` values of ``dtype`` (float32 or float16).

    ``X`` is one matrix, or a stack of matrices of ``height`` rows each (ggml's
    leading dimensions): the edge of row ``r`` follows ``r mod height``.
    """
    keep_left, shift = KINDS[kind]
    if dtype not in ("float32", "float16"):
        raise ValueError(f"tri rows are float32 or float16, got {dtype!r}")
    height = rows if height is None else height
    if not 0 < height <= rows or rows % height:
        raise ValueError(f"{rows} rows are not a stack of matrices of {height} rows")

    @hxl.kernel()
    def tri(X: hxl.Tensor((rows, cols), dtype), Y: hxl.Tensor((rows, cols), dtype)):
        hxl.device_entry(workers=workers)
        x_slots = hxl.vtcm((block, cols), dtype, stages=2, name="x")
        y_slots = hxl.vtcm((block, cols), dtype, stages=2, name="y")
        blocks = hi.row_blocks(rows, block)

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                row = blocks.row0(t) + r
                edge = (row if height == rows else hxl.floormod(row, height)) + shift

                def keep(column, v):
                    left = hi.leading_lanes(edge - column, dtype)
                    kept, dropped = (v, H.V_vzero()) if keep_left else (H.V_vzero(), v)
                    return H.V_vmux_QVV(left, kept, dropped)

                hi.row_map(keep, outs[0][r], [ins[0][r]], index=True)

        hxl.stream(
            blocks.count,
            loads=[(x_slots, blocks.of(X))],
            stores=[(y_slots, blocks.of(Y))],
            compute=compute,
        )

    return tri


def reference(kind: str, *, height: int | None = None):
    """The numpy reference: ``np.triu`` / ``np.tril`` of every matrix of the stack."""
    keep_left, shift = KINDS[kind]

    def ref(X, Y, **_):
        rows, cols = X.shape
        r = (np.arange(rows) % (height or rows))[:, None]
        left = np.arange(cols)[None, :] < r + shift
        return {"Y": np.where(left == keep_left, X, 0).astype(Y.dtype)}

    return ref


def inputs(rows: int, cols: int, seed: int = 0, *, dtype: str = "float32"):
    rng = np.random.default_rng(seed)
    # No zeros in X, so a column that should have been dropped shows.
    x = rng.uniform(0.5, 2.0, (rows, cols)) * rng.choice([-1.0, 1.0], (rows, cols))
    return {"X": x.astype(dtype), "Y": np.zeros((rows, cols), dtype)}
