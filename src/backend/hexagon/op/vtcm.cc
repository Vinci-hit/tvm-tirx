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
 * \file src/backend/hexagon/op/vtcm.cc
 * \brief tirx.hexagon.scatter_release, lowered to a call of the runtime shim.
 */
#include <tvm/backend/hexagon/op/vtcm.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/target/target.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/attr.h>

namespace tvm {
namespace backend {
namespace hexagon {

using namespace tirx;

const Op& scatter_release_op() {
  static const Op op = Op::Get("tirx.hexagon.scatter_release");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tirx.hexagon.scatter_release",
        "Wait until the calling thread's outstanding HVX scatters to VTCM are complete.")
      .set_attr(tvm::op_attr::kFixedReturnType, PrimType::Void())
      .signature(sig::arg("addr", "A VTCM address the scatters wrote, T.address_of(tensor[i])."))
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque)
      .set_attr<FLowerIntrinsic>("hexagon.FLowerIntrinsic", [](PrimExpr e, Target) {
        const CallObj* call = e.as<CallObj>();
        TVM_FFI_ICHECK(call != nullptr);
        ffi::Array<Expr> args = {StringImm("tirx_hexagon_scatter_release"), call->args[0]};
        return Call(PrimType::Void(), call_extern_op(), args, std::nullopt, ffi::Array<Type>(),
                    call->loc)
            .as_or_throw<PrimExpr>();
      });
}

}  // namespace hexagon
}  // namespace backend
}  // namespace tvm
