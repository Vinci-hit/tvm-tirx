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
"""ggml block quantization and llama.cpp's tiled HMX weight format, host side.

A weight ``W`` (``n x k``, a row per output column) quantized with ggml's
``Q4_0`` or ``Q8_0`` keeps, per row, one block of 32 values with an fp16 scale
``d`` per 32 consecutive ``k``.  For the HMX matmul llama.cpp's host repack
(``htp-repack.cpp``, ``repack_to_tiled_grid_32``) regroups the blocks into
*tiles*: tile ``(c, b)`` holds the blocks ``b`` of rows ``32c .. 32c+31``, tiles
in ``[c][b]`` order:

* ``q4_0`` (576 bytes): four 128-byte planes, then the 32 row scales (fp16)
  at byte 512.  Plane ``p`` byte ``4 * row + j`` holds the 4-bit values of
  ``k = 8p + j`` (low nibble) and ``k = 8p + 4 + j`` (high nibble).
* ``q8_0`` (1088 bytes): eight planes, plane ``p`` byte ``4 * row + j``
  holding ``k = 4p + j``; scales at byte 1024.

In DDR the tiles lie back to back (:data:`TILE_BYTES`, llama.cpp's
``htp_tensor_get_tile_size``), so the repacked tensor takes exactly the
bytes of the ggml tensor (32 blocks of 18 or 34 bytes per tile).  In VTCM
each tile starts on a vector (:data:`TILE_PITCH`, ``htp_tensor_get_tile_padded_size``:
640 and 1152), so that the scales load with an aligned ``vmem``; the DMA
that brings the tiles in does the padding (source rows of 576 bytes,
destination rows 640 apart).

Four consecutive ``k`` of a row sit in one 32-bit word, so a plane unpacks
into HMX tile row pairs with a widening ``vunpack`` and a ``vdeal`` of words
(``hxl.idioms.tile_pairs_from_i8``), no table and no gather.

Everywhere else (a KV cache, a ``cpy`` to or from a quantized tensor, a
``concat``) the blocks stay in ggml's row layout: per row ``k / 32`` blocks of
the fp16 scale and then the values (``q4_0``: 16 bytes, value ``j`` in the
low nibble of byte ``j``, value ``j + 16`` in its high nibble, both biased by
8; ``q8_0``: 32 signed bytes).  Blocks are 18 and 34 bytes, whole halfwords,
so the kernels hold such rows as ``uint16`` (:func:`block_rows`).
"""

import numpy as np

QK = 32
#: Bytes of a tile, and from one tile to the next in DDR (``htp_tensor_get_tile_size``;
#: ``repack_to_tiled_grid_32`` places tile ``(c, b)`` at ``(c * k/32 + b) * TILE_BYTES``).
TILE_BYTES = {"q4_0": 576, "q8_0": 1088}
#: From one tile to the next in VTCM: whole vectors (``htp_tensor_get_tile_padded_size``).
TILE_PITCH = {"q4_0": 640, "q8_0": 1152}
#: Byte offset of the 32 fp16 row scales inside a tile.
SCALES_AT = {"q4_0": 512, "q8_0": 1024}
FORMATS = tuple(TILE_BYTES)


def _blocks(w) -> np.ndarray:
    w = np.asarray(w, dtype=np.float32)
    n, k = w.shape
    if k % QK:
        raise ValueError(f"k={k} is not a multiple of the block size {QK}")
    return w.reshape(n, k // QK, QK)


def quantize(w, fmt: str):
    """ggml's ``quantize_row_<fmt>_ref`` on every row of ``w``.

    Returns ``(d, q)``: the fp16 scales ``[n, k/32]`` and the signed integer
    values ``[n, k/32, 32]`` (``-8..7`` for ``q4_0``, ``-127..127`` for ``q8_0``)
    so that ``W ~ d * q``.
    """
    x = _blocks(w)
    if fmt == "q4_0":
        # The signed value of largest magnitude (the first, like the C loop) maps to -8.
        big = np.take_along_axis(x, np.abs(x).argmax(axis=-1)[..., None], axis=-1)[..., 0]
        d = big / np.float32(-8)
    elif fmt == "q8_0":
        d = np.abs(x).max(axis=-1) / np.float32(127)
    else:
        raise ValueError(f"unknown format {fmt!r}; expected one of {FORMATS}")
    with np.errstate(divide="ignore"):
        inv = np.where(d != 0, np.float32(1) / d, np.float32(0)).astype(np.float32)
    v = x * inv[..., None]
    if fmt == "q4_0":
        # (int8_t)(v + 8.5f): truncation, then MIN(15, .); stored biased by 8.
        q = np.minimum(15, (v + np.float32(8.5)).astype(np.int8)).astype(np.int8) - 8
    else:
        q = (np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))).astype(np.int8)  # roundf
    return d.astype(np.float16), q.astype(np.int8)


#: Bytes per block of 32 values in ggml's row layout.
BLOCK_BYTES = {"q4_0": 18, "q8_0": 34}


def block_rows(w, fmt: str) -> np.ndarray:
    """The rows of ``w`` quantized in ggml's row layout, as ``uint16`` (``n x k/32 * bytes/2``)."""
    d, q = quantize(w, fmt)
    return pack_blocks(d, q, fmt)


def pack_blocks(d, q, fmt: str) -> np.ndarray:
    """``quantize``'s ``(d, q)`` laid out as ggml's blocks, as ``uint16`` rows."""
    n, nb, _ = q.shape
    out = np.zeros((n, nb, BLOCK_BYTES[fmt]), np.uint8)
    out[:, :, :2] = np.asarray(d, np.float16).view(np.uint8).reshape(n, nb, 2)
    if fmt == "q8_0":
        out[:, :, 2:] = q.astype(np.int8).view(np.uint8)
    else:
        u = (q + 8).astype(np.uint8)
        out[:, :, 2:] = u[:, :, :16] | (u[:, :, 16:] << 4)
    return out.reshape(n, -1).view(np.uint16)


def unpack_blocks(rows, fmt: str):
    """Inverse of :func:`pack_blocks`: ``(d, q)``, fp16 ``[n, nb]`` and int8 ``[n, nb, 32]``."""
    rows = np.ascontiguousarray(rows)
    blocks = rows.view(np.uint8).reshape(rows.shape[0], -1, BLOCK_BYTES[fmt])
    d = blocks[:, :, :2].copy().view(np.float16)[..., 0]
    if fmt == "q8_0":
        q = blocks[:, :, 2:].view(np.int8)
    else:
        lo, hi = blocks[:, :, 2:] & 0x0F, blocks[:, :, 2:] >> 4
        q = np.concatenate([lo, hi], axis=-1).astype(np.int8) - 8
    return d, q.astype(np.int8)


def dequantize_rows(rows, fmt: str) -> np.ndarray:
    """ggml's ``dequantize_row_<fmt>`` of ggml-layout rows: ``q * d`` in f32 (exact)."""
    d, q = unpack_blocks(rows, fmt)
    w = q.astype(np.float32) * d.astype(np.float32)[..., None]
    return w.reshape(w.shape[0], -1)


def dequantize(d, q) -> np.ndarray:
    """``W`` as the HVX dequantizer leaves it in fp16 tiles: ``fp16(fp16(q) * d)``."""
    w = q.astype(np.float32) * np.asarray(d, np.float32)[..., None]
    return w.astype(np.float16).reshape(q.shape[0], -1)


def tiles(d, q, fmt: str) -> np.ndarray:
    """Repack ``quantize``'s output into llama.cpp's tiled format: ``[n/32 * k/32, TILE_BYTES]``."""
    n, kb, _ = q.shape
    if n % QK:
        raise ValueError(f"n={n} is not a multiple of {QK}")
    out = np.zeros((n // QK, kb, TILE_BYTES[fmt]), dtype=np.uint8)
    for c in range(n // QK):
        for b in range(kb):
            qq = q[QK * c : QK * (c + 1), b, :].astype(np.int16)  # [row, k]
            tile = out[c, b]
            if fmt == "q4_0":
                u = (qq + 8).astype(np.uint8)
                for p in range(4):
                    lo, hi = u[:, 8 * p : 8 * p + 4], u[:, 8 * p + 4 : 8 * p + 8]
                    tile[128 * p : 128 * (p + 1)] = (lo | (hi << 4)).reshape(-1)
            else:
                u = qq.astype(np.int8).view(np.uint8)
                for p in range(8):
                    tile[128 * p : 128 * (p + 1)] = u[:, 4 * p : 4 * p + 4].reshape(-1)
            at = SCALES_AT[fmt]
            tile[at : at + 2 * QK] = d[QK * c : QK * (c + 1), b].astype(np.float16).view(np.uint8)
    return out.reshape(-1, TILE_BYTES[fmt])


def untile(t, fmt: str, n: int, k: int):
    """Inverse of :func:`tiles`: ``(d, q)`` back from ``[n/32 * k/32, TILE_BYTES]`` tiles."""
    kb = k // QK
    t = np.asarray(t, dtype=np.uint8).reshape(n // QK, kb, TILE_BYTES[fmt])
    d = np.empty((n, kb), dtype=np.float16)
    q = np.empty((n, kb, QK), dtype=np.int8)
    at = SCALES_AT[fmt]
    for c in range(n // QK):
        rows = slice(QK * c, QK * (c + 1))
        for b in range(kb):
            tile = t[c, b]
            d[rows, b] = tile[at : at + 2 * QK].view(np.float16)
            if fmt == "q4_0":
                for p in range(4):
                    plane = tile[128 * p : 128 * (p + 1)].reshape(QK, 4)
                    q[rows, b, 8 * p : 8 * p + 4] = (plane & 0x0F).astype(np.int8) - 8
                    q[rows, b, 8 * p + 4 : 8 * p + 8] = (plane >> 4).astype(np.int8) - 8
            else:
                for p in range(8):
                    plane = tile[128 * p : 128 * (p + 1)].reshape(QK, 4)
                    q[rows, b, 4 * p : 4 * p + 4] = plane.view(np.int8)
    return d, q
