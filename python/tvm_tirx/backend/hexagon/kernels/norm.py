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
"""RMS norm times weight (llama.cpp ``HTP_OP_RMS_NORM_MUL``) in hexagon-lite.

Reference: ``unary_thread_rms_norm_mul`` + ``hvx_fast_rms_norm_mul_f32`` in
``ggml/src/ggml-hexagon/htp/`` (``unary-ops.c``, ``hvx-norm.h``):

* worker 0 copies the weight row to shared VTCM, the team meets at a barrier;
* each worker takes a contiguous range of row blocks and streams them
  DDR -> VTCM -> HVX -> VTCM -> DDR through a double-buffered ring;
* per row: sum of squares in qf32, lane reduction, ``rsqrt(mean + eps)`` on
  the vector, then ``y = (x * scale) * w``.

Rows may have any length and ``X`` / ``Y`` and ``W`` may each be float32 or
float16 (llama.cpp's ``rms_norm_apply_row_mul_f16_f32`` and friends): the
row loops compute in f32 and convert f16 rows on the way in and out.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi


def make_kernel(
    rows: int,
    cols: int,
    *,
    dtype: str = "float32",
    w_dtype: str = "float32",
    block: int = 2,
    eps: float = 1e-6,
    workers: int = 6,
):
    """Trace ``rms_norm_mul`` for ``rows x cols``: ``X``, ``Y`` are ``dtype``, ``W`` ``w_dtype``."""

    @hxl.kernel()
    def rms_norm_mul(
        X: hxl.Tensor((rows, cols), dtype),
        W: hxl.Tensor((cols,), w_dtype),
        Y: hxl.Tensor((rows, cols), dtype),
    ):
        w = hxl.vtcm((cols,), w_dtype, name="w")  # shared by the team
        hxl.device_entry(workers=workers)
        hi.copy_shared(hxl.rows(w), hxl.rows(W))
        x_slots = hxl.vtcm((block, cols), dtype, stages=2, name="x")
        y_slots = hxl.vtcm((block, cols), dtype, stages=2, name="y")
        blocks = hi.row_blocks(rows, block)

        def compute(t, ins, outs):
            (x,), (y,) = ins, outs
            with hxl.serial(blocks.nrows(t)) as r:
                sq = hi.row_reduce(
                    lambda acc, v: hi.mac_qf32(acc, v, v), hi.zero(), [x[r]], compute="float32"
                )
                mean = hi.mul_f32(hi.reduce_sum_f32(hi.from_qf32(sq)), hi.splat_f32(1.0 / cols))
                scale = hi.rsqrt_f32(hi.add_f32(mean, hi.splat_f32(eps)))
                hi.row_map(
                    lambda v, wv: hi.mul_f32(hi.mul_f32(v, scale), wv),
                    y[r],
                    [x[r], w],
                    compute="float32",
                )

        hxl.stream(
            blocks.count,
            loads=[(x_slots, blocks.of(X))],
            stores=[(y_slots, blocks.of(Y))],
            compute=compute,
        )

    return rms_norm_mul


def reference(X, W, Y, eps: float = 1e-6, **_):
    x = X.astype(np.float64)
    scale = 1 / np.sqrt((x * x).mean(axis=1, keepdims=True) + eps)
    return {"Y": (x * scale * W.astype(np.float64)).astype(Y.dtype)}


def inputs(rows: int, cols: int, seed: int = 0, *, dtype="float32", w_dtype="float32"):
    rng = np.random.default_rng(seed)
    return {
        "X": rng.standard_normal((rows, cols)).astype(dtype),
        "W": rng.standard_normal(cols).astype(w_dtype),
        "Y": np.zeros((rows, cols), dtype),
    }
