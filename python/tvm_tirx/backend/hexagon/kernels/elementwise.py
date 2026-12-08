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
"""Element-wise unary and binary ops (llama.cpp ``unary-ops.c`` / ``binary-ops.c``).

Both are one ``hxl.stream`` over row blocks plus one ``row_map`` per row; only
the per-vector function differs.  This is the shape of most of ggml-hexagon:
unary (silu, gelu, exp, neg, sigmoid, ...), binary (add, sub, mul, div),
glu, scale, clamp, cpy differ only in that function and in how many rows are
streamed in.

Rows may have any length (the last vector of a row is stored masked) and be
float32 or float16.  Unary ops compute in f32 whatever the rows hold
(``compute="float32"``), as llama.cpp's f16 unary paths do; ``cpy`` is the
identity unary, so a type change is all it does.  Binary ops on f16 rows use
v79's IEEE half arithmetic directly, 64 lanes per instruction.

``make_binary(..., broadcast=True)`` takes a single-row ``B`` (ggml's
``ne11 == 1`` broadcast): it is copied once to shared VTCM, like the weight
of ``rms_norm_mul``.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

UNARY = {
    "cpy": (lambda x: x, lambda x: x),
    "neg": (hi.neg_f32, lambda x: -x),
    "exp": (hi.exp_f32, np.exp),
    "sigmoid": (hi.sigmoid_f32, lambda x: 1 / (1 + np.exp(-x))),
    "silu": (hi.silu_f32, lambda x: x / (1 + np.exp(-x))),
}

#: op -> (f32 function, f16 function, numpy reference)
BINARY = {
    "add": (hi.add_f32, hi.add_f16, np.add),
    "sub": (hi.sub_f32, hi.sub_f16, np.subtract),
    "mul": (hi.mul_f32, hi.mul_f16, np.multiply),
}

DTYPES = ("float32", "float16")


def _check_dtype(*dtypes):
    for dtype in dtypes:
        if dtype not in DTYPES:
            raise ValueError(f"element-wise rows are float32 or float16, got {dtype!r}")


def make_unary(
    op: str,
    rows: int,
    cols: int,
    *,
    dtype: str = "float32",
    out_dtype: str | None = None,
    block: int = 2,
    workers: int = 6,
):
    """``Y = op(X)``, ``rows x cols``: ``X`` is ``dtype``, ``Y`` ``out_dtype`` (or ``dtype``)."""
    fn = UNARY[op][0]
    out_dtype = out_dtype or dtype
    _check_dtype(dtype, out_dtype)

    @hxl.kernel()
    def unary(X: hxl.Tensor((rows, cols), dtype), Y: hxl.Tensor((rows, cols), out_dtype)):
        hxl.device_entry(workers=workers)
        x_slots = hxl.vtcm((block, cols), dtype, stages=2, name="x")
        y_slots = hxl.vtcm((block, cols), out_dtype, stages=2, name="y")
        blocks = hi.row_blocks(rows, block)

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                hi.row_map(fn, outs[0][r], [ins[0][r]], compute="float32")

        hxl.stream(
            blocks.count,
            loads=[(x_slots, blocks.of(X))],
            stores=[(y_slots, blocks.of(Y))],
            compute=compute,
        )

    return unary


def make_binary(
    op: str,
    rows: int,
    cols: int,
    *,
    dtype: str = "float32",
    broadcast: bool = False,
    block: int = 2,
    workers: int = 6,
):
    """``C = op(A, B)`` on ``dtype`` rows; ``B`` is ``rows x cols``, or one row if ``broadcast``."""
    _check_dtype(dtype)
    fn = BINARY[op][0 if dtype == "float32" else 1]
    b_shape = (cols,) if broadcast else (rows, cols)

    @hxl.kernel()
    def binary(
        A: hxl.Tensor((rows, cols), dtype),
        B: hxl.Tensor(b_shape, dtype),
        C: hxl.Tensor((rows, cols), dtype),
    ):
        b_row = hxl.vtcm((cols,), dtype, name="b_row") if broadcast else None  # shared
        hxl.device_entry(workers=workers)
        if broadcast:
            hi.copy_shared(hxl.rows(b_row), hxl.rows(B))
        blocks = hi.row_blocks(rows, block)
        loads = [(hxl.vtcm((block, cols), dtype, stages=2, name="a"), blocks.of(A))]
        if not broadcast:
            loads.append((hxl.vtcm((block, cols), dtype, stages=2, name="b"), blocks.of(B)))
        c_slots = hxl.vtcm((block, cols), dtype, stages=2, name="c")

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                hi.row_map(fn, outs[0][r], [ins[0][r], b_row if broadcast else ins[1][r]])

        hxl.stream(blocks.count, loads=loads, stores=[(c_slots, blocks.of(C))], compute=compute)

    return binary


def unary_reference(op):
    ref = UNARY[op][1]
    return lambda X, Y, **_: {"Y": ref(X.astype(np.float64)).astype(Y.dtype)}


def binary_reference(op):
    ref = BINARY[op][2]
    return lambda A, B, C, **_: {
        "C": ref(A.astype(np.float64), B.astype(np.float64)).astype(C.dtype)
    }


def unary_inputs(
    rows: int, cols: int, seed: int = 0, *, dtype="float32", out_dtype=None, scale: float = 4.0
):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((rows, cols)) * scale).astype(dtype)
    return {"X": x, "Y": np.zeros((rows, cols), out_dtype or dtype)}


def binary_inputs(
    rows: int, cols: int, *, broadcast: bool = False, seed: int = 0, dtype: str = "float32"
):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((rows, cols)).astype(dtype)
    b = rng.standard_normal((cols,) if broadcast else (rows, cols)).astype(dtype)
    return {"A": a, "B": b, "C": np.zeros_like(a)}
