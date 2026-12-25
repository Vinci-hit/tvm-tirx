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
 * \file src/backend/hexagon/op/hmx.cc
 * \brief tirx.hexagon.hmx_push / hmx_push_masked / hmx_pop, lowered to calls of the runtime
 * shim.
 */
#include <tvm/backend/hexagon/op/hmx.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/op.h>
#include <tvm/target/target.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/attr.h>

#include <string>

namespace tvm {
namespace backend {
namespace hexagon {

using namespace tirx;

namespace {

// Arguments of hmx_push* that are pointers; the others are uint32 in the shim.
bool IsPointerArg(int index, bool has_diag) {
  return has_diag ? (index < 5 || index == 8) : (index < 4 || index == 7);
}

PrimExpr LowerHmx(const PrimExpr& e, const std::string& symbol, bool has_diag = false) {
  const CallObj* call = e.as<CallObj>();
  TVM_FFI_ICHECK(call != nullptr);
  ffi::Array<Expr> args = {StringImm(symbol)};
  int index = 0;
  for (const Expr& arg : call->args) {
    if (IsPointerArg(index, has_diag)) {
      args.push_back(arg);
    } else {
      args.push_back(prim::cast(arg.as_or_throw<PrimExpr>(), PrimType::UInt(32)));
    }
    ++index;
  }
  return Call(PrimType::Void(), call_extern_op(), args, std::nullopt, ffi::Array<Type>(), call->loc)
      .as_or_throw<PrimExpr>();
}

}  // namespace

const Op& hmx_push_op() {
  static const Op op = Op::Get("tirx.hexagon.hmx_push");
  return op;
}

const Op& hmx_push_masked_op() {
  static const Op op = Op::Get("tirx.hexagon.hmx_push_masked");
  return op;
}

const Op& hmx_push_acc_op() {
  static const Op op = Op::Get("tirx.hexagon.hmx_push_acc");
  return op;
}

const Op& hmx_push_acc_masked_op() {
  static const Op op = Op::Get("tirx.hexagon.hmx_push_acc_masked");
  return op;
}

const Op& hmx_push_w8a8_op() {
  static const Op op = Op::Get("tirx.hexagon.hmx_push_w8a8");
  return op;
}

const Op& hmx_pop_op() {
  static const Op op = Op::Get("tirx.hexagon.hmx_pop");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.hexagon.hmx_push",
        "Queue an fp16 tile matmul on the HMX unit and return at once: "
        "out[r][c] = fp16(sum_d act[r][d] * wt[c][d] * scale + bias).")
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Void())
      .signature(sig::arg("out", "Output tiles in VTCM, n_row_tiles x n_col_tiles."),
                 sig::arg("act", "Activation tiles in VTCM, n_row_tiles x n_dot_tiles."),
                 sig::arg("wt", "Weight tiles in VTCM, n_col_tiles x n_dot_tiles."),
                 sig::arg("scales", "256 bytes in VTCM: per column an fp16 scale and bias."),
                 sig::arg<IntExpr>("n_row_tiles", "Row tiles of the output."),
                 sig::arg<IntExpr>("n_col_tiles", "Column tiles of the output."),
                 sig::arg<IntExpr>("n_dot_tiles", "Tiles along the reduction."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .set_attr<FLowerIntrinsic>("hexagon.FLowerIntrinsic", [](PrimExpr e, Target) {
        return LowerHmx(e, "tirx_hexagon_hmx_push");
      });

  OpDef("tirx.hexagon.hmx_push_masked",
        "Queue the hmx_push job with tiles left out by flags: in mode 0 (skip columns) "
        "out[r][k] is computed only for a nonzero flag k of row tile r and is otherwise not "
        "written; in mode 1 (skip dots) only the dot tiles k with nonzero flags are summed.")
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Void())
      .signature(
          sig::arg("out", "Output tiles in VTCM, n_row_tiles x n_col_tiles."),
          sig::arg("act", "Activation tiles in VTCM, n_row_tiles x n_dot_tiles."),
          sig::arg("wt", "Weight tiles in VTCM, n_col_tiles x n_dot_tiles."),
          sig::arg("scales", "256 bytes in VTCM: per column an fp16 scale and bias."),
          sig::arg<IntExpr>("n_row_tiles", "Row tiles of the output."),
          sig::arg<IntExpr>("n_col_tiles", "Column tiles of the output."),
          sig::arg<IntExpr>("n_dot_tiles", "Tiles along the reduction."),
          sig::arg("flags",
                   "8 bytes per row tile in VTCM: one uint64 bitmask, bit k = tile k takes part."),
          sig::arg<IntExpr>("mode", "0: flags pick output column tiles; 1: dot tiles."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .set_attr<FLowerIntrinsic>("hexagon.FLowerIntrinsic", [](PrimExpr e, Target) {
        return LowerHmx(e, "tirx_hexagon_hmx_push_masked");
      });

  OpDef("tirx.hexagon.hmx_push_acc",
        "Queue a fused accumulate HMX job updating out in place: "
        "out[r][c] = fp16(scale * (diag[r] @ out[r][c] + sum_d act[r][d] @ wt[c][d]) + bias).")
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Void())
      .signature(sig::arg("out", "In-place output tiles in VTCM, n_row_tiles x n_col_tiles."),
                 sig::arg("diag", "Per-row-tile rescale tiles in VTCM, n_row_tiles tiles."),
                 sig::arg("act", "Activation tiles in VTCM, n_row_tiles x n_dot_tiles."),
                 sig::arg("wt", "Weight tiles in VTCM, n_col_tiles x n_dot_tiles."),
                 sig::arg("scales", "256 bytes in VTCM: per column an fp16 scale and bias."),
                 sig::arg<IntExpr>("n_row_tiles", "Row tiles of the output."),
                 sig::arg<IntExpr>("n_col_tiles", "Column tiles of the output."),
                 sig::arg<IntExpr>("n_dot_tiles", "Tiles along the reduction."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .set_attr<FLowerIntrinsic>("hexagon.FLowerIntrinsic", [](PrimExpr e, Target) {
        return LowerHmx(e, "tirx_hexagon_hmx_push_acc", true);
      });

  OpDef("tirx.hexagon.hmx_push_acc_masked",
        "Masked variant of hmx_push_acc: sums only dot tiles whose bit is set in flags[r].")
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Void())
      .signature(sig::arg("out", "In-place output tiles in VTCM, n_row_tiles x n_col_tiles."),
                 sig::arg("diag", "Per-row-tile rescale tiles in VTCM, n_row_tiles tiles."),
                 sig::arg("act", "Activation tiles in VTCM, n_row_tiles x n_dot_tiles."),
                 sig::arg("wt", "Weight tiles in VTCM, n_col_tiles x n_dot_tiles."),
                 sig::arg("scales", "256 bytes in VTCM: per column an fp16 scale and bias."),
                 sig::arg<IntExpr>("n_row_tiles", "Row tiles of the output."),
                 sig::arg<IntExpr>("n_col_tiles", "Column tiles of the output."),
                 sig::arg<IntExpr>("n_dot_tiles", "Tiles along the reduction."),
                 sig::arg("flags",
                          "8 bytes per row tile in VTCM: one uint64 bitmask, bit k = dot tile k."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .set_attr<FLowerIntrinsic>("hexagon.FLowerIntrinsic", [](PrimExpr e, Target) {
        return LowerHmx(e, "tirx_hexagon_hmx_push_acc_masked", true);
      });

  OpDef("tirx.hexagon.hmx_push_w8a8",
        "Queue a W8A8 int8 tile matmul on the HMX unit (64x32 u8 act, paired 32x32 s8 wt) "
        "and return at once.")
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Void())
      .signature(sig::arg("out", "Output planes in VTCM: [n_groups][nr64][nc][2] x 2048 B."),
                 sig::arg("act", "Activation tiles in VTCM: [nr64][nk] x 2048 B (64x32 u8)."),
                 sig::arg("wt", "Paired/single s8 weight tiles in VTCM: [nc][nk] x 1024 B."),
                 sig::arg("bias", "Bias banks in VTCM: [nc][n_groups][2] x 256 B."),
                 sig::arg<IntExpr>("n_row_tiles_64", "64-row activation tiles."),
                 sig::arg<IntExpr>("n_col_tiles", "32-column output tiles."),
                 sig::arg<IntExpr>("n_k_tiles", "32-element K tiles."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .set_attr<FLowerIntrinsic>("hexagon.FLowerIntrinsic", [](PrimExpr e, Target) {
        return LowerHmx(e, "tirx_hexagon_hmx_push_w8a8");
      });

  OpDef("tirx.hexagon.hmx_pop", "Wait for the oldest outstanding HMX job and remove it.")
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Void())
      .signature()
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .set_attr<FLowerIntrinsic>("hexagon.FLowerIntrinsic", [](PrimExpr e, Target) {
        return LowerHmx(e, "tirx_hexagon_hmx_pop");
      });
}

}  // namespace hexagon
}  // namespace backend
}  // namespace tvm
