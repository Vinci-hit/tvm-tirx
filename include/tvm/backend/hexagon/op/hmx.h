/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file tvm/backend/hexagon/op/hmx.h
 * \brief Hexagon HMX matrix unit: an asynchronous FIFO queue of fp16 tile matmuls.
 *
 * Modeled on llama.cpp's ggml-hexagon backend (htp/hmx-queue.h and
 * core_dot_chunk_fp16 in htp/hmx-mm-f16-kernels.h): the HMX unit is driven by
 * a dedicated thread that takes jobs from a FIFO; the kernel pushes a job and
 * pops it later, like the DMA queue. A job multiplies 32x32 fp16 tiles in VTCM.
 * See python/tvm_tirx/backend/hexagon/hmx.py for the tile layout and semantics.
 */
#ifndef TVM_BACKEND_HEXAGON_OP_HMX_H_
#define TVM_BACKEND_HEXAGON_OP_HMX_H_

#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>

namespace tvm {
namespace backend {
namespace hexagon {

/*!
 * \brief Queue an fp16 tile matmul on the HMX unit and return at once.
 *
 * For every row tile r and column tile c:
 *   out[r][c] = fp16(sum_d act[r][d] * wt[c][d] * scale + bias)
 * with per-column scale and bias from the 256-byte scales area.
 *
 * Arguments, in order:
 * - args[0]: out, Output tiles, n_row_tiles x n_col_tiles, 2048 bytes each.
 * - args[1]: act, Activation tiles, n_row_tiles x n_dot_tiles.
 * - args[2]: wt, Weight tiles, n_col_tiles x n_dot_tiles.
 * - args[3]: scales, 256 bytes: per output column, fp16 scale then fp16 bias.
 * - args[4]: n_row_tiles.
 * - args[5]: n_col_tiles.
 * - args[6]: n_dot_tiles.
 */
TVM_TIRX_DLL const Op& hmx_push_op();

/*!
 * \brief Queue an hmx_push job with some tiles left out, and return at once.
 *
 * llama.cpp's tile_cmask (flash-attn-ops.c): the 32x32 blocks of an attention mask
 * that are all -inf need neither S = Q K^T nor their share of P V.
 *
 * Arguments 0..6 as for hmx_push, then:
 * - args[7]: flags, 8 bytes per row tile in VTCM: one uint64 bitmask, bit k = tile k takes part.
 * - args[8]: mode. 0 (skip columns): out[r][k] is computed for a nonzero flag and
 *   left unwritten otherwise (n_col_tiles <= 64). 1 (skip dots): row r sums only
 *   the dot tiles k with nonzero flags, and a row with none stores fp16(bias)
 *   (n_dot_tiles <= 64).
 */
TVM_TIRX_DLL const Op& hmx_push_masked_op();

/*!
 * \brief Queue a fused accumulate HMX job: out[r][c] = fp16(scale * (diag[r] @ out[r][c] +
 *        sum_d act[r][d] @ wt[c][d]) + bias), updating out in place.
 *
 * Arguments: out, diag (n_row_tiles tiles), act, wt, scales, n_row_tiles, n_col_tiles, n_dot_tiles.
 */
TVM_TIRX_DLL const Op& hmx_push_acc_op();

/*!
 * \brief Masked variant of hmx_push_acc: sums only dot tiles whose bit is set in flags[r].
 *
 * Arguments: out, diag, act, wt, scales, n_row_tiles, n_col_tiles, n_dot_tiles, flags.
 */
TVM_TIRX_DLL const Op& hmx_push_acc_masked_op();

/*!
 * \brief Queue a W8A8 int8 tile matmul on the HMX unit and return at once.
 *
 * Processes n_groups = ceil(n_k_tiles / 64) superblocks of up to 64 K-tiles (2048 elements):
 * 64x32 uint8 activation tiles and paired 32x32 int8 weight tiles, writing 2x 2048-byte
 * (hi, lo) byte planes per (group, row_tile_64, col_tile).
 *
 * Arguments: out, act, wt, bias, n_row_tiles_64, n_col_tiles, n_k_tiles.
 */
TVM_TIRX_DLL const Op& hmx_push_w8a8_op();

/*!
 * \brief Wait for the oldest outstanding HMX job and remove it.
 */
TVM_TIRX_DLL const Op& hmx_pop_op();

}  // namespace hexagon
}  // namespace backend
}  // namespace tvm

#endif  // TVM_BACKEND_HEXAGON_OP_HMX_H_
