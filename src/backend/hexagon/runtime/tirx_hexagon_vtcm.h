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
 * \file tirx_hexagon_vtcm.h
 * \brief C runtime shim that gives generated kernels their VTCM.
 *
 * The Hexagon code generator places every `global.vtcm` tensor of a kernel
 * at a static offset in one VTCM region, like the static __shared__ variables
 * of a CUDA kernel. The kernel asks this shim for the region's base:
 *
 *   [0, main_bytes)                      tensors of the launching thread
 *   [main_bytes + w * per_worker, ...)   tensors allocated in a parallel
 *                                        region, one copy for worker w
 *
 * The host owns VTCM (llama.cpp acquires it once per session and keeps
 * ctx->vtcm_base / ctx->vtcm_size) and binds it before running kernels:
 *
 *   tirx_hexagon_vtcm_bind(ctx->vtcm_base, ctx->vtcm_size);
 *   kernel(...);
 *
 * A kernel that needs more than the bound size aborts with a message rather
 * than writing past it.
 *
 * Status: plain C with no SDK dependency. Unit-tested on the host; not yet
 * run on a device.
 */
#ifndef TIRX_HEXAGON_VTCM_H_
#define TIRX_HEXAGON_VTCM_H_

#include <stdint.h>

#include "tirx_hexagon_parallel.h"

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Bind the VTCM region that kernels use; size in bytes. */
void tirx_hexagon_vtcm_bind(void* base, uint32_t size);

/*! \brief Unbind it. */
void tirx_hexagon_vtcm_unbind(void);

/*!
 * \brief Called at kernel entry: the base of the region, which must hold nbytes.
 */
void* tirx_hexagon_vtcm_acquire(uint32_t nbytes);

/*!
 * \brief Called at the entry of a parallel region's body on worker task_id: the base of
 *        that worker's copy of the region's tensors, at offset + task_id * per_worker.
 */
void* tirx_hexagon_vtcm_worker(uint32_t offset, uint32_t per_worker, int32_t task_id,
                               const TVMParallelGroupEnv* penv);

/*!
 * \brief Lowered tirx.hexagon.scatter_release: wait for the calling thread's
 *        outstanding HVX scatters, using the scatter-release store at addr and
 *        a vector load of addr that stalls until it completes. A no-op when not
 *        built for Hexagon HVX (host unit tests).
 */
void tirx_hexagon_scatter_release(void* addr);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TIRX_HEXAGON_VTCM_H_
