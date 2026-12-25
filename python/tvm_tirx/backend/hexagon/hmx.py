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
* ``hmx_push_masked(out, act, wt, scales, n_row_tiles, n_col_tiles,
  n_dot_tiles, flags, mode)`` queues the same job with some tiles left out
  (llama.cpp's ``tile_cmask`` of ``flash-attn-ops.c``).  ``flags`` holds
  :data:`FLAGS_BYTES` per row tile, one ``uint64`` bitmask whose bit ``k`` is
  set when tile ``k`` of that row takes part:

  - ``mode`` :data:`SKIP_COLUMNS`: output tile ``out[r][k]`` is computed;
    with a zero bit it is not written at all (``S = Q K^T`` of a 32x32 block
    of the attention mask that is all ``-inf``);
  - ``mode`` :data:`SKIP_DOTS`: dot tile ``k`` is in the sums of row ``r``;
    with a zero bit ``act[r][k]`` and ``wt[c][k]`` are not read (``P V``
    with the same masked blocks); a row with no dot tile stores
    ``fp16(bias)``, zero tiles for zero biases.

  The flagged index ``k`` stays below 64 (``n_col_tiles`` or ``n_dot_tiles``
  at most 64), and the job reads the flags while it runs, like its tiles.
* ``hmx_pop()`` waits for the oldest job and removes it (strict FIFO).

Tile layout (:func:`to_tile` / :func:`from_tile`): a tile is 2048 bytes, 32
rows by 32 columns of fp16 with row pairs interleaved: element ``(i, j)`` is
halfword ``(i // 2) * 64 + 2 * j + (i % 2)``.  This is what llama.cpp's
``hmx_interleave_*_to_tiles`` produce with ``vshuff(..., -2)``.

Event model, as for a DMA job: the job reads ``act``, ``wt`` and ``scales``
(and ``flags``) and writes ``out`` asynchronously; only the ``hmx_pop`` that
retires it orders the thread after it.  Tiles must be in VTCM and 2048-byte
aligned, the scales 256-byte aligned, the flags 8-byte aligned.  At most
:data:`MAX_JOBS` jobs are outstanding.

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
PUSH_MASKED_ARGS = (*PUSH_ARGS, "flags", "mode")
#: ``hmx_push_masked`` modes: which tiles a zero flag leaves out.
SKIP_COLUMNS = 0
SKIP_DOTS = 1
#: Bytes of ``flags`` per row tile: one ``uint64`` bitmask (bit ``k`` = tile ``k``).
FLAGS_BYTES = 8
#: Tiles a row's flags can name.
MAX_FLAGGED = FLAGS_BYTES * 8
#: W8A8 int8 HMX geometry (64x32 u8 activation tiles, 32x32 s8 weight tiles, 2048-elem K-groups).
W8A8_ROW_TILE = 64
W8A8_COL_TILE = 32
W8A8_K_TILE = 32
W8A8_ACT_TILE_BYTES = W8A8_ROW_TILE * W8A8_K_TILE
W8A8_WT_TILE_BYTES = W8A8_COL_TILE * W8A8_K_TILE
W8A8_BIAS_BANK_BYTES = 256
W8A8_KGROUP_TILES = 64
HMX_PUSH = ir.Op.get("tirx.hexagon.hmx_push")
HMX_PUSH_MASKED = ir.Op.get("tirx.hexagon.hmx_push_masked")
HMX_PUSH_ACC = ir.Op.get("tirx.hexagon.hmx_push_acc")
HMX_PUSH_ACC_MASKED = ir.Op.get("tirx.hexagon.hmx_push_acc_masked")
HMX_PUSH_W8A8 = ir.Op.get("tirx.hexagon.hmx_push_w8a8")
HMX_POP = ir.Op.get("tirx.hexagon.hmx_pop")
HMX_OPS = (
    HMX_PUSH,
    HMX_PUSH_MASKED,
    HMX_PUSH_ACC,
    HMX_PUSH_ACC_MASKED,
    HMX_PUSH_W8A8,
    HMX_POP,
)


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


def flag_bits(flags, n_row_tiles: int, n_flagged: int) -> np.ndarray:
    """Unpack ``n_row_tiles`` ``uint64`` bitmasks to a ``[n_row_tiles, n_flagged]`` bool mask."""
    masks = np.asarray(flags, dtype=np.uint64).reshape(-1)[:n_row_tiles]
    shifts = np.arange(n_flagged, dtype=np.uint64)
    return ((masks[:, None] >> shifts) & np.uint64(1)) != 0


def compute(
    act,
    wt,
    scales,
    n_row_tiles,
    n_col_tiles,
    n_dot_tiles,
    flags=None,
    mode=SKIP_COLUMNS,
    diag=None,
    acc_in=None,
) -> np.ndarray:
    """The output tiles (fp16, HMX layout) of one job from raw operand bytes.

    With ``flags`` (``n_row_tiles`` ``uint64`` bitmasks, bit ``k`` = take part),
    the job of ``hmx_push_masked``: in ``SKIP_COLUMNS`` mode the tiles of zero
    bits come back as zeros, for the caller to leave unwritten
    (:func:`written_tiles`); in ``SKIP_DOTS`` mode their dot tiles are left out
    of the sums, whatever their bytes hold.  With ``diag`` and ``acc_in``
    (``hmx_push_acc`` / ``hmx_push_acc_masked``), each tile accumulates
    ``diag[r] @ acc_in[r][c]`` before adding the dot tiles.
    """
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
    d_m = o_in = None
    if diag is not None:
        d_raw = np.frombuffer(bytes(diag), dtype=np.float16).reshape(n_row_tiles, -1)
        d_m = np.stack([from_tile(d_raw[r]) for r in range(n_row_tiles)]).astype(np.float32)
        o_raw = np.frombuffer(bytes(acc_in), dtype=np.float16).reshape(n_row_tiles, n_col_tiles, -1)
        o_in = np.stack(
            [[from_tile(o_raw[r, c]) for c in range(n_col_tiles)] for r in range(n_row_tiles)]
        ).astype(np.float32)
    out = np.zeros((n_row_tiles, n_col_tiles, TILE * TILE), dtype=np.float16)
    bits = None
    if flags is not None:
        flagged = n_dot_tiles if mode == SKIP_DOTS else n_col_tiles
        bits = flag_bits(flags, n_row_tiles, flagged)
    with np.errstate(all="ignore"):
        for r in range(n_row_tiles):
            cols = np.arange(n_dot_tiles * TILE)
            if bits is not None and mode == SKIP_DOTS:
                # Only the flagged dot tiles: a skipped tile may hold anything, even NaN.
                keep = np.flatnonzero(bits[r])
                cols = (keep[:, None] * TILE + np.arange(TILE)).reshape(-1)
            for c in range(n_col_tiles):
                if bits is not None and mode == SKIP_COLUMNS and not bits[r, c]:
                    continue
                acc = a_m[r][:, cols] @ w_m[c][cols, :]
                if d_m is not None:
                    acc = d_m[r] @ o_in[r, c] + acc
                out[r, c] = to_tile((acc * scale + bias).astype(np.float16))
    return out


def written_tiles(flags, n_row_tiles, n_col_tiles, mode) -> np.ndarray:
    """``[r, c]``: whether ``hmx_push_masked`` writes output tile ``(r, c)``."""
    if mode == SKIP_DOTS:
        return np.ones((n_row_tiles, n_col_tiles), dtype=bool)
    return flag_bits(flags, n_row_tiles, n_col_tiles)


def read_dot_tiles(flags, n_row_tiles, n_col_tiles, n_dot_tiles, mode):
    """``(act, wt)``: boolean ``[r, d]`` and ``[c, d]`` of the operand tiles a job reads."""
    if mode == SKIP_DOTS:
        act = flag_bits(flags, n_row_tiles, n_dot_tiles)
        wt = np.broadcast_to(act.any(axis=0), (n_col_tiles, n_dot_tiles))
        return act, wt
    live = flag_bits(flags, n_row_tiles, n_col_tiles)
    act = np.broadcast_to(live.any(axis=1)[:, None], (n_row_tiles, n_dot_tiles))
    wt = np.broadcast_to(live.any(axis=0)[:, None], (n_col_tiles, n_dot_tiles))
    return act, wt


def compute_w8a8(
    act,
    wt,
    bias,
    n_row_tiles_64: int,
    n_col_tiles: int,
    n_k_tiles: int,
) -> np.ndarray:
    """The output byte planes of one W8A8 int8 HMX job from raw operand bytes.

    Returns a ``uint8`` array of shape
    ``(n_groups, n_row_tiles_64, n_col_tiles, 2, 64, 32)``, where axis 3 is
    ``(hi, lo)`` bytes of each ``(acc + ib) >> shift`` 16-bit result.
    """
    if n_row_tiles_64 <= 0 or n_col_tiles <= 0 or n_k_tiles <= 0:
        return np.zeros((0, 0, 0, 2, W8A8_ROW_TILE, W8A8_COL_TILE), dtype=np.uint8)
    n_groups = (n_k_tiles + W8A8_KGROUP_TILES - 1) // W8A8_KGROUP_TILES
    a = np.frombuffer(bytes(act), dtype=np.uint8).reshape(
        n_row_tiles_64, n_k_tiles, W8A8_ROW_TILE, W8A8_K_TILE
    )
    wt_bytes = np.frombuffer(bytes(wt), dtype=np.int8)
    w_mats = np.empty((n_col_tiles, n_k_tiles, W8A8_K_TILE, W8A8_COL_TILE), dtype=np.int8)
    n_paired = n_col_tiles & ~1
    for j in range(n_paired):
        pair, sub = j >> 1, j & 1
        for kt in range(n_k_tiles):
            off = ((pair * n_k_tiles + kt) * 2 + sub) * W8A8_WT_TILE_BYTES
            tile = wt_bytes[off : off + W8A8_WT_TILE_BYTES].reshape(8, 32, 4)
            w_mats[j, kt] = tile.transpose(0, 2, 1).reshape(W8A8_K_TILE, W8A8_COL_TILE)
    if n_col_tiles & 1:
        j = n_col_tiles - 1
        for kt in range(n_k_tiles):
            off = (j * n_k_tiles + kt) * W8A8_WT_TILE_BYTES
            tile = wt_bytes[off : off + W8A8_WT_TILE_BYTES].reshape(8, 32, 4)
            w_mats[j, kt] = tile.transpose(0, 2, 1).reshape(W8A8_K_TILE, W8A8_COL_TILE)
    b_i32 = np.frombuffer(bytes(bias), dtype=np.int32).reshape(
        n_col_tiles, n_groups, 2, 2, W8A8_COL_TILE
    )
    out = np.zeros(
        (n_groups, n_row_tiles_64, n_col_tiles, 2, W8A8_ROW_TILE, W8A8_COL_TILE),
        dtype=np.uint8,
    )
    for g in range(n_groups):
        kt0 = g * W8A8_KGROUP_TILES
        kt1 = min(n_k_tiles, kt0 + W8A8_KGROUP_TILES)
        for i in range(n_row_tiles_64):
            a_g = a[i, kt0:kt1].transpose(1, 0, 2).reshape(W8A8_ROW_TILE, -1).astype(np.int64)
            for j in range(n_col_tiles):
                w_g = w_mats[j, kt0:kt1].reshape(-1, W8A8_COL_TILE).astype(np.int64)
                acc = a_g @ w_g
                hi_shift = (24 - (b_i32[j, g, 0, 0] >> 10)).astype(np.int64)
                ib_hi = b_i32[j, g, 0, 1].astype(np.int64)
                lo_shift = (24 - (b_i32[j, g, 1, 0] >> 10)).astype(np.int64)
                ib_lo = b_i32[j, g, 1, 1].astype(np.int64)
                out[g, i, j, 0] = np.clip((acc + ib_hi) >> hi_shift, 0, 255).astype(np.uint8)
                out[g, i, j, 1] = (((acc + ib_lo) >> lo_shift) & 0xFF).astype(np.uint8)
    return out


__all__ = [
    "FLAGS_BYTES",
    "HMX_POP",
    "HMX_PUSH",
    "HMX_PUSH_ACC",
    "HMX_PUSH_ACC_MASKED",
    "HMX_PUSH_MASKED",
    "HMX_PUSH_W8A8",
    "MAX_FLAGGED",
    "MAX_JOBS",
    "PUSH_ARGS",
    "PUSH_MASKED_ARGS",
    "SCALES_BYTES",
    "SKIP_COLUMNS",
    "SKIP_DOTS",
    "TILE_BYTES",
    "W8A8_ACT_TILE_BYTES",
    "W8A8_BIAS_BANK_BYTES",
    "W8A8_COL_TILE",
    "W8A8_KGROUP_TILES",
    "W8A8_K_TILE",
    "W8A8_ROW_TILE",
    "W8A8_WT_TILE_BYTES",
    "column_scales",
    "compute",
    "compute_w8a8",
    "flag_bits",
    "from_tile",
    "is_hmx_call",
    "matrix_from_tiles",
    "read_dot_tiles",
    "tiles_from_matrix",
    "to_tile",
    "written_tiles",
]
