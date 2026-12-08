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
"""``pad`` (``HTP_OP_PAD``, ``pad-ops.c``): ``Y`` is ``X`` with a border around it.

``pads = ((top, bottom), (left, right))``, ggml's ``lp1, rp1, lp0, rp0``.

* ``mode="zero"`` (``ggml_pad`` / ``ggml_pad_ext``): ``X`` goes into the
  interior window of ``Y`` as one DDR to DDR copy, and the border is up to
  four windows written from a tile of zeros in VTCM (``hi.fill``), like
  ``fill``.  The only HVX instruction is the store that zeroes the tile.
* ``mode="circular"`` (``ggml_pad_ext_circular``): the border continues
  ``X`` cyclically, so ``Y`` is ``X`` read as if it repeated, starting
  ``top`` rows and ``left`` columns early.  ``hi.copy_wrapped``: up to nine
  window copies, no VTCM at all.

llama.cpp streams every row of ``Y`` through VTCM instead (DMA in, a splat of
zeros and an unaligned copy of the interior part, DMA out; for the circular
mode a plain copy in between).  The windows above move the same bytes with
DMA alone, from one thread; which is faster on the device is not measured.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.kernels.fill import TILE_BYTES
from tvm_tirx.backend.hexagon.lite import idioms as hi
from tvm_tirx.backend.hexagon.lite.memory import MAX_DMA_ROWS

MODES = ("zero", "circular")


def out_shape(rows: int, cols: int, pads) -> tuple[int, int]:
    """The shape of ``Y`` for ``pads = ((top, bottom), (left, right))``."""
    (top, bottom), (left, right) = pads
    if min(top, bottom, left, right) < 0:
        raise ValueError(f"pads are not negative, got {pads}")
    return rows + top + bottom, cols + left + right


def border(rows: int, cols: int, pads) -> list[tuple[int, int, int, int]]:
    """The border as windows ``(first row, rows, first column, columns)`` of ``Y``.

    The rows above and below ``X`` at their full width, then what is left
    and right of it.
    """
    (top, bottom), (left, right) = pads
    width = cols + left + right
    windows = [
        (0, top, 0, width),
        (top + rows, bottom, 0, width),
        (top, rows, 0, left),
        (top, rows, left + cols, right),
    ]
    return [w for w in windows if w[1] and w[3]]


def make_kernel(
    rows: int,
    cols: int,
    pads,
    *,
    mode: str = "zero",
    dtype: str = "float32",
    block: int = MAX_DMA_ROWS,
):
    """``Y = pad(X, pads)`` for a ``rows x cols`` ``X``.

    ``block`` is the rows per DMA descriptor of a window copy (default: the
    descriptor's limit).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    y_shape = out_shape(rows, cols, pads)
    (top, _), (left, _) = pads
    windows = border(rows, cols, pads)
    size = np.dtype(dtype).itemsize
    # Zeros for the largest window, in whole vectors, at most a fill tile.
    largest = max([n * w for _, n, _, w in windows], default=0) * size
    zeros_elems = min(TILE_BYTES, -(-largest // 128) * 128) // size

    @hxl.kernel()
    def pad(X: hxl.Tensor((rows, cols), dtype), Y: hxl.Tensor(y_shape, dtype)):
        hxl.device_entry(workers=1)  # nothing to compute: the DMA engine does the work
        if mode == "circular":
            hi.copy_wrapped(Y, X, origin=(-top, -left), block=block)
            return
        hi.copy(hxl.rows(Y, top, rows, cols=(left, cols)), hxl.rows(X, 0, rows), block=block)
        if windows:
            zeros = hxl.vtcm((zeros_elems,), dtype, name="zeros")
            hi.store_all(zeros, hi.zero())
            for r0, n, c0, width in windows:
                hi.fill(hxl.rows(Y, r0, n, cols=(c0, width)), zeros)

    return pad


def inputs(rows: int, cols: int, pads, *, dtype: str = "float32", seed: int = 0):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((rows, cols)) * 100).astype(dtype)
    # What was in Y before must not show: the border is written, not assumed.
    y = rng.standard_normal(out_shape(rows, cols, pads)).astype(dtype)
    return {"X": x, "Y": y}


def reference(X, *, pads, mode: str = "zero", **_):
    return {"Y": np.pad(X, pads, mode="wrap" if mode == "circular" else "constant")}
