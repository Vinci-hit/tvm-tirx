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
 * \file tirx_hexagon_llamacpp.c
 * \brief Binds the TIRx runtime shims to a llama.cpp ggml-hexagon htp_context.
 *
 * Call tirx_hexagon_llamacpp_bind(ctx) on the DSP main thread before running
 * TIRx kernels from an op handler. Afterwards:
 *
 * - parallel regions run on ctx->hvx_queue (llama.cpp's work_queue): worker i
 *   is work_queue job i, and job 0 runs on the calling thread;
 * - dma_push / dma_pop / dma_wait in worker i use ctx->dma[i], the queue
 *   llama.cpp's own ops use on that thread; outside a parallel region they
 *   use ctx->dma[0];
 * - global.vtcm tensors live in [ctx->vtcm_base, ctx->vtcm_base + vtcm_size).
 *
 * Status: builds only with the Hexagon SDK and llama.cpp's htp headers (link
 * it into libggml-htp next to tirx_hexagon_dma.c). Not run on a device yet.
 */
#include <stdint.h>

#include "htp-ctx.h"
#include "tirx_hexagon_dma.h"
#include "tirx_hexagon_parallel.h"
#include "tirx_hexagon_vtcm.h"
#include "work-queue.h"

/*
 * Kernels built as a library reach the parallel runtime through these context
 * pointers, which TVM's module loader fills in. Inside llama.cpp there is no
 * loader, so bind fills them. They are weak so a kernel without parallel
 * regions still links.
 */
extern void* __TVMBackendParallelLaunch __attribute__((weak));
extern void* __TVMBackendParallelBarrier __attribute__((weak));

typedef struct {
  tirx_hexagon_job_fn job;
  void* data;
} trampoline_t;

static void trampoline(const htp_thread_t* th, unsigned int n, unsigned int i, void* data) {
  trampoline_t* t = (trampoline_t*)data;
  struct dma_queue_s* outer = NULL;
  if (i == 0) outer = th->dma_q;  // job 0 runs on the launching thread
  tirx_hexagon_dma_bind(th->dma_q);
  t->job(n, i, t->data);
  tirx_hexagon_dma_unbind();
  if (outer != NULL) tirx_hexagon_dma_bind(outer);
}

static int run_on_work_queue(void* pool, tirx_hexagon_job_fn job, void* data, unsigned int n) {
  trampoline_t t = {job, data};
  return work_queue_run((work_queue_t)pool, trampoline, &t, n) ? 0 : -1;
}

void tirx_hexagon_llamacpp_bind(struct htp_context* ctx) {
  tirx_hexagon_parallel_bind(run_on_work_queue, ctx->hvx_queue, ctx->n_threads);
  if (&__TVMBackendParallelLaunch != NULL)
    __TVMBackendParallelLaunch = (void*)TVMBackendParallelLaunch;
  if (&__TVMBackendParallelBarrier != NULL) {
    __TVMBackendParallelBarrier = (void*)TVMBackendParallelBarrier;
  }
  tirx_hexagon_vtcm_bind(ctx->vtcm_base, (uint32_t)ctx->vtcm_size);
  tirx_hexagon_dma_bind(ctx->dma[0]);
}

void tirx_hexagon_llamacpp_unbind(void) {
  tirx_hexagon_dma_unbind();
  tirx_hexagon_vtcm_unbind();
  tirx_hexagon_parallel_bind(NULL, NULL, 0);
}
