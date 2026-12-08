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
"""``roll`` (``HTP_OP_ROLL``, ``roll-ops.c``): ``Y = X`` shifted cyclically along its axes.

``Y[i, j] = X[(i - s1) mod rows, (j - s0) mod cols]``, numpy's
``np.roll(X, (s1, s0), axis=(0, 1))``.  The tensor is cut where it wraps:
two runs of rows times two runs of columns, each a window of ``X`` that
lands in a window of ``Y``.  That is llama.cpp's default path
(``roll_dma_contiguous``): four 2-D descriptors from one thread, DDR to DDR,
no VTCM, no HVX, no team.  ``hi.copy_wrapped`` writes them.

Not covered: llama.cpp's per-thread VTCM path (``roll_thread``), which it
only takes when a graph is split over several devices.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi
from tvm_tirx.backend.hexagon.lite.memory import MAX_DMA_ROWS


def make_kernel(rows: int, cols: int, shift, *, dtype: str = "float32", block: int = MAX_DMA_ROWS):
    """``Y = np.roll(X, shift, axis=(0, 1))``: ``shift = (rows down, columns right)``.

    ``block`` is the rows per DMA descriptor (default: the descriptor's limit).
    """
    down, right = shift

    @hxl.kernel()
    def roll(X: hxl.Tensor((rows, cols), dtype), Y: hxl.Tensor((rows, cols), dtype)):
        hxl.device_entry(workers=1)  # nothing to compute: the DMA engine does the work
        hi.copy_wrapped(Y, X, origin=(-down, -right), block=block)

    return roll


def inputs(rows: int, cols: int, *, dtype: str = "float32", seed: int = 0):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((rows, cols)) * 100).astype(dtype)
    return {"X": x, "Y": np.zeros_like(x)}


def reference(X, *, shift, **_):
    return {"Y": np.roll(X, shift, axis=(0, 1))}
