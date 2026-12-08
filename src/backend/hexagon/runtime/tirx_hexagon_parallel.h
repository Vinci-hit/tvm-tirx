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
 * \file tirx_hexagon_parallel.h
 * \brief Hexagon runtime for T.parallel_launch / T.parallel / T.cpu_parallel_barrier.
 *
 * The code generator lowers a parallel region (like CPU codegen does) to
 *
 *   TVMBackendParallelLaunch(lambda, closure, 0);      // the region
 *   TVMBackendParallelBarrier(task_id, penv);          // a barrier inside it
 *
 * and this file implements those two symbols for the DSP. In CUDA terms the
 * region is one thread block whose threads are the HVX hardware threads, and
 * the barrier is __syncthreads().
 *
 * Who runs the workers: the host binds a pool with tirx_hexagon_parallel_bind.
 * For llama.cpp that is its work_queue (see tirx_hexagon_llamacpp.c, which also
 * binds each worker's DMA queue, so dma_push in worker w uses ctx->dma[w]).
 * With no pool bound, the shim starts POSIX threads, which is what the host
 * unit tests use.
 *
 * A launch with num_task == 0 uses every thread of the pool. The barrier is a
 * sense-reversing spin barrier on C11 atomics; it has release/acquire
 * semantics, so stores before it are visible to every worker after it.
 *
 * Status: SDK-free C11. Unit-tested on the host with POSIX threads; the
 * work_queue glue builds only with the Hexagon SDK and is not run yet.
 */
#ifndef TIRX_HEXAGON_PARALLEL_H_
#define TIRX_HEXAGON_PARALLEL_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Same layout as TVMParallelGroupEnv in tvm/runtime/c_backend_api.h. */
typedef struct {
  void* sync_handle;
  int32_t num_task;
} TVMParallelGroupEnv;

typedef int (*FTVMParallelLambda)(int task_id, TVMParallelGroupEnv* penv, void* cdata);

/*! \brief One job of a pool: worker i of n runs it with data. */
typedef void (*tirx_hexagon_job_fn)(unsigned int n, unsigned int i, void* data);

/*!
 * \brief Run job on n workers of pool and return when all have finished; 0 on success.
 */
typedef int (*tirx_hexagon_pool_run_fn)(void* pool, tirx_hexagon_job_fn job, void* data,
                                        unsigned int n);

/*! \brief Use pool (n_threads workers) for parallel regions; run == NULL unbinds. */
void tirx_hexagon_parallel_bind(tirx_hexagon_pool_run_fn run, void* pool, unsigned int n_threads);

/*! \brief Number of workers a launch with num_task == 0 gets. */
unsigned int tirx_hexagon_parallel_num_threads(void);

int TVMBackendParallelLaunch(FTVMParallelLambda flambda, void* cdata, int num_task);
int TVMBackendParallelBarrier(int task_id, TVMParallelGroupEnv* penv);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TIRX_HEXAGON_PARALLEL_H_
