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
"""``fill`` (``HTP_OP_FILL``, ``fill-ops.c``): every element of ``Y`` set to one value.

The only HVX work is the first step.  Each worker splats the value into a
VTCM tile of its own (``hi.store_all``), at most 16 KiB, and from then on
only issues DMA writes from that tile over its share of the tensor
(``hi.fill``).  Every job reads the same bytes; what differs is where they
land.  llama.cpp's ``fill_thread_contiguous`` does the same with the tensor
seen as one run of bytes.  Here the tile is read as rows of ``Y``'s width,
as many as it holds, so a descriptor writes whole rows.

The value is a constant of the kernel, as it is an op parameter of the ggml
node.  Not covered: tensors whose rows are not contiguous in memory
(``fill_thread_strided``); a view of ``Y`` is filled with ``hi.fill`` on
that window, which is what the zero ``pad`` does.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

#: The largest tile (llama.cpp ``htp_kparams_solve_fill``).
TILE_BYTES = 16 * 1024

SPLAT = {"float32": hi.splat_f32, "float16": hi.splat_f16}


def tile_elems(rows: int, cols: int, dtype: str = "float32", workers: int = 6) -> int:
    """Elements of a worker's tile: its share of the tensor in whole vectors, at most 16 KiB."""
    size = np.dtype(dtype).itemsize
    share = -(-rows // workers) * cols * size
    return min(TILE_BYTES, -(-share // 128) * 128) // size


def make_kernel(rows: int, cols: int, value: float, *, dtype: str = "float32", workers: int = 6):
    """``Y[:, :] = value`` for a ``rows x cols`` tensor of ``dtype`` (float32 or float16)."""
    if dtype not in SPLAT:
        raise ValueError(f"fill writes {tuple(SPLAT)}, got {dtype!r}")
    workers = max(1, min(workers, rows))  # llama.cpp: no more threads than rows
    elems = tile_elems(rows, cols, dtype, workers)

    @hxl.kernel()
    def fill(Y: hxl.Tensor((rows, cols), dtype)):
        hxl.device_entry(workers=workers)
        tile = hxl.vtcm((elems,), dtype, name="tile")  # one per worker
        hi.store_all(tile, SPLAT[dtype](value))
        hi.fill(hxl.rows(Y, 0, rows), tile)

    return fill


def inputs(rows: int, cols: int, *, dtype: str = "float32", seed: int = 0):
    rng = np.random.default_rng(seed)  # what was there before must not show
    return {"Y": rng.standard_normal((rows, cols)).astype(dtype)}


def reference(Y, *, value: float, **_):
    return {"Y": np.full_like(Y, value)}
