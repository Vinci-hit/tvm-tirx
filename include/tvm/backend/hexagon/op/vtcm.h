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
 * \file tvm/backend/hexagon/op/vtcm.h
 * \brief Hexagon operations on VTCM that are not plain loads and stores.
 *
 * HVX scatters (vscatter) write VTCM asynchronously: later vector loads of
 * the same bytes are not ordered after them. scatter_release waits for the
 * calling thread's outstanding scatters, like a fence; the gathers (vgather)
 * and scatters themselves are table instructions in T.hvx.
 */
#ifndef TVM_BACKEND_HEXAGON_OP_VTCM_H_
#define TVM_BACKEND_HEXAGON_OP_VTCM_H_

#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>

namespace tvm {
namespace backend {
namespace hexagon {

/*!
 * \brief Wait until the calling thread's outstanding scatters to VTCM are complete.
 *
 * Lowers to `vmem(addr):scatter_release` followed by a vector load of addr,
 * which stalls until the release completes.
 *
 * Arguments, in order:
 * - args[0]: addr, A VTCM address the scatters wrote, T.address_of(tensor[indices]).
 */
TVM_TIRX_DLL const Op& scatter_release_op();

}  // namespace hexagon
}  // namespace backend
}  // namespace tvm

#endif  // TVM_BACKEND_HEXAGON_OP_VTCM_H_
