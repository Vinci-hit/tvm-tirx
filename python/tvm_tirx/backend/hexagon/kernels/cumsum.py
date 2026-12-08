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
"""``cumsum`` (``HTP_OP_CUMSUM``, ``cumsum-ops.c``): the running sum along each row.

``Y[r, i] = X[r, 0] + ... + X[r, i]``.  A sum of everything before an element
looks serial, and across vectors it is: a vector needs the total of the ones
before it, the *carry*.  Inside a vector it is five shifted additions
(``hi.prefix_sum_f32``)::

    v                  x0   x1      x2        x3          ...
    + v moved up 1     x0   x0+x1   x1+x2     x2+x3       ...
    + that moved up 2  x0   x0+x1   x0+x1+x2  x0+..+x3    ...
    + ... 4, 8, 16

So a row is a scan: ``hi.row_reduce`` in element order, whose "accumulator"
is the carry (the vector's last lane in every lane, ``hi.splat_lane_f32``)
and whose output is the prefix sum plus the carry that came in.  13
instructions per f32 vector, the additions IEEE ones, as llama.cpp's
``hvx_prefix_scan_f32`` on v79.  (LLVM 23 lowers those to qf32 additions and
converts back between them: 18 instructions in the compiled loop.)

``X`` and ``Y`` may each be float32 or float16.  The sums are f32: f16 rows
are widened in element order, the carry stays f32 and only what is stored is
clamped to +-65504 and narrowed, as in llama.cpp's four row functions.

The team streams blocks of rows through VTCM, a row per scan.  Not written:
llama.cpp's column chunks for a row too long for VTCM (the carry crosses the
chunks as a scalar).
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi
from tvm_tirx.backend.hexagon.lite.memory import padded

H = hxl.hvx

_FLOATS = ("float32", "float16")

#: One VTCM slot of row blocks: many short rows per DMA descriptor (as the converting copy).
BLOCK_BYTES = 32 * 1024


def make_kernel(
    rows: int,
    cols: int,
    *,
    dtype: str = "float32",
    out_dtype: str | None = None,
    block: int | None = None,
    workers: int = 6,
):
    """``Y = cumsum(X)`` along the rows: ``X`` is ``rows x cols`` of ``dtype``, ``Y`` of
    ``out_dtype`` (or ``dtype``), each float32 or float16.

    ``block`` is the rows per DMA descriptor: by default a worker's share of the
    rows, at most what fills a 32 KiB slot.
    """
    out_dtype = out_dtype or dtype
    for name, kind in (("X", dtype), ("Y", out_dtype)):
        if kind not in _FLOATS:
            raise ValueError(f"{name} is float32 or float16, got {kind!r}")
    row_bytes = max(padded(cols, t) * np.dtype(t).itemsize for t in (dtype, out_dtype))
    block = block or max(1, min(-(-rows // workers), BLOCK_BYTES // row_bytes))

    def scan(carry, v):
        total = hi.let(H.Vsf_vadd_VsfVsf(hi.prefix_sum_f32(v), carry))
        stored = hi.clamp_f16_f32(total) if out_dtype == "float16" else total
        return hi.splat_lane_f32(total, -1), stored

    @hxl.kernel()
    def cumsum(X: hxl.Tensor((rows, cols), dtype), Y: hxl.Tensor((rows, cols), out_dtype)):
        hxl.device_entry(workers=workers)
        blocks = hi.row_blocks(rows, block)
        x_slots = hxl.vtcm((block, cols), dtype, stages=2, name="x")
        y_slots = hxl.vtcm((block, cols), out_dtype, stages=2, name="y")

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                hi.row_reduce(
                    scan, hi.zero(), [ins[0][r]], [outs[0][r]], compute="float32", ordered=True
                )

        hxl.stream(
            blocks.count,
            loads=[(x_slots, blocks.of(X))],
            stores=[(y_slots, blocks.of(Y))],
            compute=compute,
        )

    return cumsum


def reference(X, Y, **_):
    """``numpy.cumsum`` along the rows in float64; an f16 result saturates at +-65504."""
    y = np.cumsum(X.astype(np.float64), axis=1)
    if Y.dtype == np.float16:
        y = np.clip(y, -65504.0, 65504.0)
    return {"Y": y.astype(Y.dtype)}


def inputs(
    rows: int, cols: int, seed: int = 0, *, dtype: str = "float32", out_dtype: str | None = None
):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, cols)).astype(dtype)
    return {"X": x, "Y": np.zeros((rows, cols), out_dtype or dtype)}
