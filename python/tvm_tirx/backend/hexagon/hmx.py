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
"""Semantics of the Hexagon HMX queue operators ``tirx.hexagon.hmx_push`` and ``hmx_pop``.

HMX is the matrix unit next to the HVX vector units: on SM8750 (v79) one
unit multiplies 32x32 fp16 tiles held in VTCM, like a tensor-core MMA whose
operands live in shared memory.  llama.cpp's ggml-hexagon backend drives it
from a dedicated thread that holds the HMX lock and takes jobs from a FIFO
(``htp/hmx-queue.h``); the matmul code pushes a job, keeps working on HVX and
DMA, and pops the job later.  These operators expose exactly that:

* ``hmx_push(out, act, wt, scales, n_row_tiles, n_col_tiles, n_dot_tiles)``
  queues one job and returns at once.  The job is llama.cpp's
  ``core_dot_chunk_fp16``: for every row tile ``r`` and column tile ``c``::

      out[r][c] = fp16(scale * sum_d act[r][d] @ wt[c][d] + bias)

  ``act`` holds ``n_row_tiles x n_dot_tiles`` tiles (row-tile major), ``wt``
  ``n_col_tiles x n_dot_tiles`` tiles (column-tile major, each tile indexed
  ``[k][n]``), ``out`` ``n_row_tiles x n_col_tiles`` tiles.  ``scales`` is
  256 bytes: 32 words, word ``n`` holding the fp16 scale (low half) and fp16
  bias (high half) of output column ``n``, then 128 zero bytes
  (``hmx_init_column_scales``).
* ``hmx_pop()`` waits for the oldest job and removes it (strict FIFO).

Tile layout (:func:`to_tile` / :func:`from_tile`): a tile is 2048 bytes, 32
rows by 32 columns of fp16 with row pairs interleaved: element ``(i, j)`` is
halfword ``(i // 2) * 64 + 2 * j + (i % 2)``.  This is what llama.cpp's
``hmx_interleave_*_to_tiles`` produce with ``vshuff(..., -2)``.

Event model, as for a DMA job: the job reads ``act``, ``wt`` and ``scales``
and writes ``out`` asynchronously; only the ``hmx_pop`` that retires it orders
the thread after it.  Tiles must be in VTCM and 2048-byte aligned, the scales
256-byte aligned.  At most :data:`MAX_JOBS` jobs are outstanding.

Threads: there is one unit and one queue for the chip, unlike the per-thread
DMA queues.  Any thread of a ``parallel_launch`` team may push or pop, and a
pop retires the oldest job whoever pushed it; but the runtime keeps the queue
in plain memory (llama.cpp's ``hmx_queue`` has a single producer), so two
threads' pushes and pops must be ordered by a barrier.  The usual shape is
llama.cpp's: one worker drives HMX, the team dequantizes and converts tiles,
with a barrier between the HVX writes and the push and between the pop and
the HVX reads of the output.

Precision: the harness accumulates in fp32 and rounds once to fp16 after
scale and bias.  The unit's real accumulator format is not public; compare
HMX outputs with a tolerance.  Not yet checked on a device.
"""

from __future__ import annotations

import numpy as np

from tvm_tirx import ir

TILE = 32
TILE_BYTES = TILE * TILE * 2
SCALES_BYTES = 256
#: Jobs that may be outstanding at once (``TIRX_HEXAGON_HMX_MAX_JOBS`` of the runtime).
MAX_JOBS = 16

PUSH_ARGS = ("out", "act", "wt", "scales", "n_row_tiles", "n_col_tiles", "n_dot_tiles")
HMX_PUSH = ir.Op.get("tirx.hexagon.hmx_push")
HMX_POP = ir.Op.get("tirx.hexagon.hmx_pop")
HMX_OPS = (HMX_PUSH, HMX_POP)


def is_hmx_call(expr) -> bool:
    return isinstance(expr, ir.Call) and any(expr.op.same_as(op) for op in HMX_OPS)


def _tile_index() -> np.ndarray:
    i, j = np.meshgrid(np.arange(TILE), np.arange(TILE), indexing="ij")
    return (i // 2) * 64 + 2 * j + (i % 2)


_INDEX = _tile_index()


def to_tile(matrix) -> np.ndarray:
    """A 32x32 matrix as the 1024 halfwords of an HMX tile."""
    m = np.asarray(matrix)
    if m.shape != (TILE, TILE):
        raise ValueError(f"an HMX tile is 32x32, got {m.shape}")
    out = np.empty(TILE * TILE, dtype=m.dtype)
    out[_INDEX] = m
    return out


def from_tile(halfwords) -> np.ndarray:
    """The 32x32 matrix held by the 1024 halfwords of an HMX tile."""
    h = np.asarray(halfwords).reshape(-1)
    if h.size != TILE * TILE:
        raise ValueError(f"an HMX tile has 1024 elements, got {h.size}")
    return h[_INDEX]


def tiles_from_matrix(matrix, transpose=False) -> np.ndarray:
    """Cut a matrix into tiles: ``[row_tile][col_tile]`` order, each tile in HMX layout.

    For weights pass the ``[K, N]`` matrix with ``transpose=True`` to get the
    ``[col_tile][dot_tile]`` order that ``hmx_push`` reads.
    """
    m = np.asarray(matrix)
    rows, cols = m.shape
    if rows % TILE or cols % TILE:
        raise ValueError(f"matrix shape {m.shape} is not a multiple of 32")
    blocks = m.reshape(rows // TILE, TILE, cols // TILE, TILE).transpose(0, 2, 1, 3)
    if transpose:
        blocks = blocks.transpose(1, 0, 2, 3)
    return np.stack([to_tile(b) for b in blocks.reshape(-1, TILE, TILE)])


def matrix_from_tiles(tiles, n_row_tiles, n_col_tiles) -> np.ndarray:
    """Inverse of :func:`tiles_from_matrix` (without ``transpose``)."""
    t = np.asarray(tiles).reshape(n_row_tiles, n_col_tiles, TILE * TILE)
    blocks = np.stack(
        [[from_tile(t[r, c]) for c in range(n_col_tiles)] for r in range(n_row_tiles)]
    )
    return blocks.transpose(0, 2, 1, 3).reshape(n_row_tiles * TILE, n_col_tiles * TILE)


def column_scales(scale=1.0, bias=0.0) -> np.ndarray:
    """The 256-byte scales area: per column an fp16 scale and bias, then zeros."""
    words = np.zeros(2 * TILE, dtype=np.float16)
    words[0 : 2 * TILE : 2] = scale
    words[1 : 2 * TILE : 2] = bias
    return np.concatenate([words.view(np.uint8), np.zeros(128, np.uint8)])


def compute(act, wt, scales, n_row_tiles, n_col_tiles, n_dot_tiles) -> np.ndarray:
    """The output tiles (fp16, HMX layout) of one job from raw operand bytes."""
    a = np.frombuffer(bytes(act), dtype=np.float16).reshape(n_row_tiles, n_dot_tiles, -1)
    w = np.frombuffer(bytes(wt), dtype=np.float16).reshape(n_col_tiles, n_dot_tiles, -1)
    sb = np.frombuffer(bytes(scales[:128]), dtype=np.float16).astype(np.float32)
    scale, bias = sb[0::2], sb[1::2]
    a_m = np.stack(
        [
            np.concatenate([from_tile(a[r, d]) for d in range(n_dot_tiles)], axis=1)
            for r in range(n_row_tiles)
        ]
    ).astype(np.float32)  # [r, 32, K]
    w_m = np.stack(
        [
            np.concatenate([from_tile(w[c, d]) for d in range(n_dot_tiles)], axis=0)
            for c in range(n_col_tiles)
        ]
    ).astype(np.float32)  # [c, K, 32]
    out = np.empty((n_row_tiles, n_col_tiles, TILE * TILE), dtype=np.float16)
    with np.errstate(all="ignore"):
        for r in range(n_row_tiles):
            for c in range(n_col_tiles):
                acc = a_m[r] @ w_m[c]
                out[r, c] = to_tile((acc * scale + bias).astype(np.float16))
    return out


__all__ = [
    "HMX_POP",
    "HMX_PUSH",
    "MAX_JOBS",
    "PUSH_ARGS",
    "SCALES_BYTES",
    "TILE_BYTES",
    "column_scales",
    "compute",
    "from_tile",
    "is_hmx_call",
    "matrix_from_tiles",
    "tiles_from_matrix",
    "to_tile",
]
