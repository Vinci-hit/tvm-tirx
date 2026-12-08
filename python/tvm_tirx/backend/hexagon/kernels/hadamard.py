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
"""The Walsh-Hadamard transform of each row (llama.cpp ``HTP_OP_HADAMARD``).

A ``MUL_MAT`` whose matrix is hinted to be a Hadamard matrix
(``GGML_HINT_SRC0_IS_HADAMARD``) is never multiplied out: every row of the
other operand goes through the fast transform and comes out as ``H x /
sqrt(n)``, ``H`` the ``n x n`` Hadamard matrix in natural order
(``hadamard_f32`` / ``hadamard_f16`` in ``unary-ops.c``).  That is ``log2 n``
levels of additions and subtractions over the row in place of ``n`` dot
products.

The row length is a power of two, at least 32 (one f32 vector); ``X`` is
float32 or float16 and ``Y`` float32.  The kernel is the unary stream of row
blocks, and the row function is one idiom,
:func:`~tvm_tirx.backend.hexagon.lite.idioms.fwht_row`: the five levels
inside a vector are shuffles (``W_vshuff_VVR``), the rest are additions
between whole vectors of the output row in VTCM.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi


def make_kernel(rows: int, n: int, *, dtype: str = "float32", block: int = 2, workers: int = 6):
    """``Y[r] = H X[r] / sqrt(n)`` for ``rows`` rows of ``n`` elements of ``dtype``."""

    @hxl.kernel()
    def hadamard(X: hxl.Tensor((rows, n), dtype), Y: hxl.Tensor((rows, n), "float32")):
        hxl.device_entry(workers=workers)
        x_slots = hxl.vtcm((block, n), dtype, stages=2, name="x")
        y_slots = hxl.vtcm((block, n), "float32", stages=2, name="y")
        blocks = hi.row_blocks(rows, block)

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                hi.fwht_row(outs[0][r], ins[0][r])

        hxl.stream(
            blocks.count,
            loads=[(x_slots, blocks.of(X))],
            stores=[(y_slots, blocks.of(Y))],
            compute=compute,
        )

    return hadamard


def matrix(n: int):
    """The ``n x n`` Hadamard matrix in natural (Sylvester) order, entries ``+-1``."""
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def reference(X, Y, **_):
    n = X.shape[1]
    return {"Y": (X.astype(np.float64) @ matrix(n) / np.sqrt(n)).astype(Y.dtype)}


def inputs(rows: int, n: int, seed: int = 0, *, dtype: str = "float32"):
    rng = np.random.default_rng(seed)
    return {
        "X": rng.standard_normal((rows, n)).astype(dtype),
        "Y": np.zeros((rows, n), "float32"),
    }
