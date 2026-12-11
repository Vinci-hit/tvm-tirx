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
 *   is work_queue job i, and job 0 runs on the calling thread. The pool has
 *   ctx->n_hvx workers (the HVX contexts, 6 on SM8750), not ctx->n_threads
 *   (all hardware threads, 8 on SM8750): a launch with num_task == 0 gets
 *   one worker per HVX context;
 * - dma_push / dma_pop / dma_wait in worker i use ctx->dma[i], the queue
 *   llama.cpp's own ops use on that thread; outside a parallel region they
 *   use ctx->dma[0];
 * - global.vtcm tensors live in [ctx->vtcm_base, ctx->vtcm_base + vtcm_size);
 * - hmx_push / hmx_pop go to ctx->hmx_queue, whose thread holds the HMX lock;
 * - __TVMBackendSetDevice, which every kernel calls before it computes, points
 *   to a stub that returns 0 (there is one device and nothing to set).
 *
 * Status: builds with the Hexagon SDK and llama.cpp's htp headers (link it
 * into libggml-htp next to tirx_hexagon_dma.c). The user ran it on SM8750
 * (2026-12-10, llama.cpp d264076) with the n_hvx and SetDevice fixes below.
 * The host test tests/python/backend/hexagon/runtime/test_llamacpp_bind.py
 * builds it against mock htp headers.
 */
#include <stdint.h>

#include "hmx-queue.h"
#include "htp-ctx.h"
#include "tirx_hexagon_dma.h"
#include "tirx_hexagon_hmx.h"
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
extern void* __TVMBackendSetDevice __attribute__((weak));

/* Kernels call it as (device_type, device_id) before computing. */
static int set_device(int device_type, int device_id) {
  (void)device_type;
  (void)device_id;
  return 0;
}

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

static void hmx_worker(const htp_thread_t* th, void* data) {
  (void)th;
  tirx_hexagon_hmx_run((const tirx_hexagon_hmx_job*)data);
}

static int hmx_submit(void* queue, tirx_hexagon_hmx_job* job) {
  return hmx_queue_push((hmx_queue_t)queue, hmx_queue_make_desc(hmx_worker, job)) ? 0 : -1;
}

static void hmx_wait(void* queue) { (void)hmx_queue_pop((hmx_queue_t)queue); }

void tirx_hexagon_llamacpp_bind(struct htp_context* ctx) {
  /* hvx_queue runs n_hvx jobs at most; n_threads counts every hardware thread. */
  tirx_hexagon_parallel_bind(run_on_work_queue, ctx->hvx_queue, ctx->n_hvx);
  if (&__TVMBackendParallelLaunch != NULL)
    __TVMBackendParallelLaunch = (void*)TVMBackendParallelLaunch;
  if (&__TVMBackendParallelBarrier != NULL) {
    __TVMBackendParallelBarrier = (void*)TVMBackendParallelBarrier;
  }
  if (&__TVMBackendSetDevice != NULL) __TVMBackendSetDevice = (void*)set_device;
  tirx_hexagon_vtcm_bind(ctx->vtcm_base, (uint32_t)ctx->vtcm_size);
  tirx_hexagon_dma_bind(ctx->dma[0]);
  if (ctx->hmx_queue != NULL) tirx_hexagon_hmx_bind(hmx_submit, hmx_wait, ctx->hmx_queue);
}

void tirx_hexagon_llamacpp_unbind(void) {
  tirx_hexagon_hmx_bind(NULL, NULL, NULL);
  tirx_hexagon_dma_unbind();
  tirx_hexagon_vtcm_unbind();
  tirx_hexagon_parallel_bind(NULL, NULL, 0);
}
