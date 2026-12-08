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

``make_binary(..., broadcast=True)`` takes a single-row ``B`` (ggml's
``ne11 == 1`` broadcast): it is copied once to shared VTCM, like the weight
of ``rms_norm_mul``.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

UNARY = {
    "neg": (hi.neg_f32, lambda x: -x),
    "exp": (hi.exp_f32, np.exp),
    "sigmoid": (hi.sigmoid_f32, lambda x: 1 / (1 + np.exp(-x))),
    "silu": (hi.silu_f32, lambda x: x / (1 + np.exp(-x))),
}

BINARY = {
    "add": (hi.add_f32, np.add),
    "sub": (hi.sub_f32, np.subtract),
    "mul": (hi.mul_f32, np.multiply),
}


def make_unary(op: str, rows: int, cols: int, *, block: int = 2, workers: int = 6):
    """``Y = op(X)`` for ``rows x cols`` float32."""
    fn = UNARY[op][0]

    @hxl.kernel()
    def unary(X: hxl.Tensor((rows, cols), "float32"), Y: hxl.Tensor((rows, cols), "float32")):
        hxl.device_entry(workers=workers)
        x_slots = hxl.vtcm((block, cols), "float32", stages=2, name="x")
        y_slots = hxl.vtcm((block, cols), "float32", stages=2, name="y")
        blocks = hi.row_blocks(rows, block)

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                hi.row_map(fn, outs[0][r], [ins[0][r]])

        hxl.stream(
            blocks.count,
            loads=[(x_slots, blocks.of(X))],
            stores=[(y_slots, blocks.of(Y))],
            compute=compute,
        )

    return unary


def make_binary(
    op: str, rows: int, cols: int, *, broadcast: bool = False, block: int = 2, workers: int = 6
):
    """``C = op(A, B)``; ``B`` is ``rows x cols``, or one row if ``broadcast``."""
    fn = BINARY[op][0]
    b_shape = (cols,) if broadcast else (rows, cols)

    @hxl.kernel()
    def binary(
        A: hxl.Tensor((rows, cols), "float32"),
        B: hxl.Tensor(b_shape, "float32"),
        C: hxl.Tensor((rows, cols), "float32"),
    ):
        b_row = hxl.vtcm((cols,), "float32", name="b_row") if broadcast else None  # shared
        hxl.device_entry(workers=workers)
        if broadcast:
            hi.copy_shared(hxl.rows(b_row), hxl.rows(B))
        blocks = hi.row_blocks(rows, block)
        loads = [(hxl.vtcm((block, cols), "float32", stages=2, name="a"), blocks.of(A))]
        if not broadcast:
            loads.append((hxl.vtcm((block, cols), "float32", stages=2, name="b"), blocks.of(B)))
        c_slots = hxl.vtcm((block, cols), "float32", stages=2, name="c")

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                hi.row_map(fn, outs[0][r], [ins[0][r], b_row if broadcast else ins[1][r]])

        hxl.stream(blocks.count, loads=loads, stores=[(c_slots, blocks.of(C))], compute=compute)

    return binary


def unary_reference(op):
    ref = UNARY[op][1]
    return lambda X, **_: {"Y": ref(X.astype(np.float64)).astype(np.float32)}


def binary_reference(op):
    ref = BINARY[op][1]
    return lambda A, B, **_: {
        "C": ref(A.astype(np.float64), B.astype(np.float64)).astype(np.float32)
    }


def unary_inputs(rows: int, cols: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, cols)).astype(np.float32) * 4
    return {"X": x, "Y": np.zeros_like(x)}


def binary_inputs(rows: int, cols: int, *, broadcast: bool = False, seed: int = 0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((rows, cols)).astype(np.float32)
    b = rng.standard_normal((cols,) if broadcast else (rows, cols)).astype(np.float32)
    return {"A": a, "B": b, "C": np.zeros_like(a)}
