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
"""Softmax over rows, with scale and optional additive mask (``HTP_OP_SOFTMAX``).

Reference: ``softmax-ops.c`` and ``hvx_fast_softmax_*`` in llama.cpp: per row,
``x * scale (+ mask)`` into the work row, max reduction, one fused pass of
``exp(x - max)`` that also sums, then a multiply by ``1 / sum``.  Without a
mask it is ``dma_pipe_io_run`` (one load, one store); with a mask
``dma_pipe_io2_run`` (two loads) -- here both are the same ``hxl.stream``.

Rows may have any length: the max and the sum keep their old lanes past the
row (``row_reduce``), and the last vector is stored masked.  The mask may be
float16, as ggml's KQ mask usually is (``HTP_SOFTMAX_KERNEL_MASK_F16``).
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi


def make_kernel(
    rows: int,
    cols: int,
    *,
    scale: float = 1.0,
    mask: bool = False,
    mask_dtype: str = "float32",
    block: int = 2,
    workers: int = 6,
):
    """``Y = softmax(X * scale + M)`` along the last axis, ``rows x cols`` float32.

    ``M`` (if ``mask``) is ``mask_dtype``, float32 or float16.
    """
    matrix = hxl.Tensor((rows, cols), "float32")
    mask_matrix = hxl.Tensor((rows, cols), mask_dtype)

    def body(X, Y, M=None):
        hxl.device_entry(workers=workers)
        blocks = hi.row_blocks(rows, block)
        loads = [(hxl.vtcm((block, cols), "float32", stages=2, name="x"), blocks.of(X))]
        if M is not None:
            loads.append((hxl.vtcm((block, cols), mask_dtype, stages=2, name="m"), blocks.of(M)))
        y_slots = hxl.vtcm((block, cols), "float32", stages=2, name="y")

        def compute(t, ins, outs):
            y = outs[0]
            with hxl.serial(blocks.nrows(t)) as r:
                s = hi.splat_f32(scale)
                if M is None:
                    hi.row_map(lambda v: hi.mul_f32(v, s), y[r], [ins[0][r]])
                else:
                    hi.row_map(
                        lambda v, m: hi.add_f32(hi.mul_f32(v, s), m),
                        y[r],
                        [ins[0][r], ins[1][r]],
                        compute="float32",
                    )
                mx = hi.reduce_max_f32(hi.row_reduce(hi.max_f32, hi.splat_f32(-np.inf), [y[r]]))

                def exp_and_sum(acc, v):
                    e = hi.exp_f32(hi.sub_f32(v, mx))
                    return hi.add_f32(acc, e), e

                total = hi.reduce_sum_f32(
                    hi.row_reduce(exp_and_sum, hi.splat_f32(0.0), [y[r]], outs=[y[r]])
                )
                inv = hi.inverse_f32(total)
                hi.row_map(lambda v: hi.mul_f32(v, inv), y[r], [y[r]])

        hxl.stream(blocks.count, loads=loads, stores=[(y_slots, blocks.of(Y))], compute=compute)

    if mask:

        def softmax(X: matrix, M: mask_matrix, Y: matrix):
            body(X, Y, M)
    else:

        def softmax(X: matrix, Y: matrix):
            body(X, Y)

    return hxl.kernel()(softmax)


def reference(X, M=None, scale: float = 1.0, **_):
    x = X.astype(np.float64) * scale
    if M is not None:
        x = x + M.astype(np.float64)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return {"Y": (e / e.sum(axis=1, keepdims=True)).astype(np.float32)}


def inputs(rows: int, cols: int, *, mask: bool = False, mask_dtype: str = "float32", seed: int = 0):
    rng = np.random.default_rng(seed)
    data = {"X": rng.standard_normal((rows, cols)).astype(np.float32) * 3}
    if mask:
        m = np.zeros((rows, cols), mask_dtype)
        m[np.triu_indices(rows, 1, cols)] = -np.inf  # causal mask
        data["M"] = m
    data["Y"] = np.zeros((rows, cols), np.float32)
    return data
