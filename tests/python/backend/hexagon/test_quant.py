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
"""ggml Q4_0 / Q8_0 quantization and llama.cpp's tiled HMX weight format, host side."""

import numpy as np
import pytest

import tvm_tirx.testing
from tvm_tirx.backend.hexagon import quant

# Literal transcriptions of the C references: ggml-quants.c quantize_row_{q4_0,q8_0}_ref
# (one block at a time, float32 arithmetic) and htp-repack.cpp's tile packers.


def q4_0_block(x):
    amax, big = 0.0, 0.0
    for v in x:
        if amax < abs(v):
            amax, big = abs(v), v
    d = np.float32(big) / np.float32(-8)
    inv = np.float32(1) / d if d else np.float32(0)
    qs = np.zeros(16, np.uint8)
    for j in range(16):
        x0 = int(np.trunc(np.float32(x[j]) * inv + np.float32(8.5)))
        x1 = int(np.trunc(np.float32(x[16 + j]) * inv + np.float32(8.5)))
        qs[j] = min(15, x0) | (min(15, x1) << 4)
    return np.float16(d), qs


def q8_0_block(x):
    d = np.float32(max(abs(v) for v in x)) / np.float32(127)
    inv = np.float32(1) / d if d else np.float32(0)
    v = np.float32(x) * inv
    return np.float16(d), (np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))).astype(np.int8)


def repack_4bit_wb_row(qs, tile, row):
    qs = [int(b) for b in qs]
    for j in range(4):
        tile[0 * 128 + row * 4 + j] = ((qs[4 + j] & 0x0F) << 4) | (qs[0 + j] & 0x0F)
        tile[1 * 128 + row * 4 + j] = ((qs[12 + j] & 0x0F) << 4) | (qs[8 + j] & 0x0F)
        tile[2 * 128 + row * 4 + j] = (qs[4 + j] & 0xF0) | (qs[0 + j] >> 4)
        tile[3 * 128 + row * 4 + j] = (qs[12 + j] & 0xF0) | (qs[8 + j] >> 4)


# htp-tensor.h HTP_TENSOR_TILE_SIZE_{Q4_0,Q8_0}: repack_to_tiled_grid_32 puts tile (ct, kt) at
# (ct * n_k_tiles + kt) * tile_size, unpadded, so the tensor is exactly ggml_nbytes.
C_TILE_SIZE = {"q4_0": 576, "q8_0": 1088}


def c_tiles(w, fmt):
    n, k = w.shape
    size = C_TILE_SIZE[fmt]
    matrix = np.zeros((n // 32) * (k // 32) * size, np.uint8)
    for c in range(n // 32):
        for b in range(k // 32):
            at = (c * (k // 32) + b) * size
            tile, scales = matrix[at : at + size], np.zeros(32, np.float16)
            for row in range(32):
                x = w[32 * c + row, 32 * b : 32 * b + 32]
                if fmt == "q4_0":
                    scales[row], qs = q4_0_block(x)
                    repack_4bit_wb_row(qs, tile, row)
                else:
                    scales[row], qs = q8_0_block(x)
                    for p in range(8):  # memcpy(tile + p * 128 + row * 4, b.qs + p * 4, 4)
                        at = p * 128 + row * 4
                        tile[at : at + 4] = qs[4 * p : 4 * p + 4].view(np.uint8)
            at = quant.SCALES_AT[fmt]
            tile[at : at + 64] = scales.view(np.uint8)
    return matrix


@pytest.mark.parametrize("fmt", quant.FORMATS)
def test_tiles_are_byte_identical_to_llama_cpp(fmt):
    w = np.random.default_rng(1).standard_normal((64, 96)).astype(np.float32)
    w[3, :32] = 0  # an all-zero block: d = 0, every value 0
    d, q = quant.quantize(w, fmt)
    tiles = quant.tiles(d, q, fmt)
    np.testing.assert_array_equal(tiles.reshape(-1), c_tiles(w, fmt))
    # the bytes of the ggml tensor: 32 blocks of 18 (q4_0) or 34 (q8_0) bytes per tile
    assert tiles.nbytes == w.size // 32 * {"q4_0": 18, "q8_0": 34}[fmt]
    d2, q2 = quant.untile(tiles, fmt, *w.shape)
    np.testing.assert_array_equal(d2, d)
    np.testing.assert_array_equal(q2, q)
    step = np.abs(d.astype(np.float32)).max()
    assert np.abs(quant.dequantize(d, q).astype(np.float32) - w).max() <= step * 1.5


def test_quantize_known_block():
    x = np.zeros((1, 32), np.float32)
    x[0, :4] = [-4.0, 1.0, 3.5, 0.5]
    d, q = quant.quantize(x, "q4_0")
    assert d[0, 0] == np.float16(0.5)  # the largest magnitude is -4 and maps to -8
    np.testing.assert_array_equal(q[0, 0, :4], [-8, 2, 7, 1])  # 3.5 / 0.5 = 7 is the top
    d, q = quant.quantize(x, "q8_0")
    np.testing.assert_array_equal(q[0, 0, :4], [-127, 32, 111, 16])  # roundf(x * 127 / 4)


def test_bad_shapes_and_formats():
    with pytest.raises(ValueError, match="block size"):
        quant.quantize(np.zeros((32, 40)), "q4_0")
    with pytest.raises(ValueError, match="unknown format"):
        quant.quantize(np.zeros((32, 32)), "q4_k")


if __name__ == "__main__":
    tvm_tirx.testing.main()
