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

* worker 0 copies all of ``X`` (the small, reused operand) to shared VTCM;
* the team splits the weight rows into blocks of ``nb``; each block streams
  DDR -> VTCM, every (weight row, activation row) pair is one dot product
  (qf32 multiply-accumulate over ``K``, then a lane reduction), and the
  ``M x nb`` result block streams back into columns ``n0 .. n0+nb`` of ``Y``
  with one strided 2-D DMA.

The HMX path (``matmul-hmx-*.c``) uses the same stream with ``hmx_push`` /
``hmx_pop`` in ``compute``; it is the next step.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi


def make_kernel(m: int, n: int, k: int, *, nb: int = 8, workers: int = 6):
    """``Y (m x n) = X (m x k) @ W (n x k)^T`` in float32; ``k % 32 == 0``, ``n % nb == 0``."""
    if n % nb:
        raise ValueError(f"n={n} must be a multiple of the weight block nb={nb}")
    n_blocks = n // nb

    @hxl.kernel()
    def matmul(
        W: hxl.Tensor((n, k), "float32"),
        X: hxl.Tensor((m, k), "float32"),
        Y: hxl.Tensor((m, n), "float32"),
    ):
        x_vtcm = hxl.vtcm((m, k), "float32", name="x")  # shared by the team
        hxl.device_entry(workers=workers)
        hi.copy_shared(hxl.rows(x_vtcm, 0, m), hxl.rows(X, 0, m))

        w_slots = hxl.vtcm((nb, k), "float32", stages=2, name="w")
        y_slots = hxl.vtcm((m, nb), "float32", stages=2, name="y")
        begin, count = hi.split(n_blocks)

        def compute(t, ins, outs):
            (w,), (y,) = ins, outs
            with hxl.serial(nb) as j, hxl.serial(m) as i:
                acc = hi.row_reduce(hi.mac_qf32, hi.zero(), [w[j], x_vtcm[i]])
                y.store(i, j, hi.lane0(hi.reduce_sum_f32(hi.from_qf32(acc))))

        hxl.stream(
            count,
            loads=[(w_slots, lambda t: hxl.rows(W, (begin + t) * nb, nb))],
            stores=[(y_slots, lambda t: hxl.rows(Y, 0, m, cols=((begin + t) * nb, nb)))],
            compute=compute,
        )

    return matmul


def reference(W, X, **_):
    return {"Y": (X.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32)}


def inputs(m: int, n: int, k: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    return {
        "W": rng.standard_normal((n, k)).astype(np.float32),
        "X": rng.standard_normal((m, k)).astype(np.float32),
        "Y": np.zeros((m, n), np.float32),
    }
