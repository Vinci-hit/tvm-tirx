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

/*
 * Host test of tirx_hexagon_llamacpp_bind against the mock htp headers in
 * llamacpp_mock/: an htp_context like SM8750's (8 hardware threads, 6 HVX
 * contexts), a work queue of 6 workers that refuses more jobs, and a DMA
 * shim that records which queue each thread has bound.  Prints OK or the
 * first failed check.
 */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#include "htp-ctx.h"
#include "tirx_hexagon_dma.h"
#include "tirx_hexagon_parallel.h"
#include "tirx_hexagon_vtcm.h"

void tirx_hexagon_llamacpp_bind(struct htp_context* ctx);
void tirx_hexagon_llamacpp_unbind(void);

/* The context pointers a kernel calls through; TVM's loader would fill them. */
void* __TVMBackendParallelLaunch = NULL;
void* __TVMBackendParallelBarrier = NULL;
void* __TVMBackendSetDevice = NULL;

#define CHECK(cond)                                          \
  do {                                                       \
    if (!(cond)) {                                           \
      printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      exit(1);                                               \
    }                                                        \
  } while (0)

/* -- mock DMA shim: remembers the bound queue per thread -------------------- */

static __thread struct dma_queue_s* bound_dma = NULL;
void tirx_hexagon_dma_bind(struct dma_queue_s* q) { bound_dma = q; }
void tirx_hexagon_dma_unbind(void) { bound_dma = NULL; }

/* -- mock work queue: job 0 on the caller, the rest on threads ---------------- */

typedef struct {
  work_queue_t q;
  worker_callback_t cb;
  void* data;
  unsigned int n, i;
} job_t;

static void* job_main(void* p) {
  job_t* j = (job_t*)p;
  htp_thread_t th = {j->q->dma[j->i]};
  j->cb(&th, j->n, j->i, j->data);
  return NULL;
}

bool work_queue_run(work_queue_t q, worker_callback_t cb, void* data, unsigned int n) {
  if (n > q->max_jobs_seen) q->max_jobs_seen = n;
  if (n == 0 || n > q->n_workers) return false; /* the real queue has n_workers slots */
  pthread_t threads[HTP_MAX_NTHREADS];
  job_t jobs[HTP_MAX_NTHREADS];
  for (unsigned int i = 0; i < n; ++i) jobs[i] = (job_t){q, cb, data, n, i};
  for (unsigned int i = 1; i < n; ++i) pthread_create(&threads[i], NULL, job_main, &jobs[i]);
  job_main(&jobs[0]);
  for (unsigned int i = 1; i < n; ++i) pthread_join(threads[i], NULL);
  return true;
}

bool hmx_queue_push(hmx_queue_t q, hmx_queue_desc_t d) {
  (void)q;
  (void)d;
  return true;
}
void* hmx_queue_pop(hmx_queue_t q) {
  (void)q;
  return NULL;
}

/* -- the kernel side ---------------------------------------------------------- */

typedef int (*launch_fn)(FTVMParallelLambda, void*, int);
typedef int (*barrier_fn)(int, TVMParallelGroupEnv*);
typedef int (*set_device_fn)(int, int);

static struct dma_queue_s* seen_dma[HTP_MAX_NTHREADS];
static int seen_num_task[HTP_MAX_NTHREADS];
static int seen_tasks = 0;
static pthread_mutex_t seen_lock = PTHREAD_MUTEX_INITIALIZER;

static int body(int task_id, TVMParallelGroupEnv* penv, void* cdata) {
  (void)cdata;
  seen_dma[task_id] = bound_dma;
  seen_num_task[task_id] = penv->num_task;
  pthread_mutex_lock(&seen_lock);
  ++seen_tasks;
  pthread_mutex_unlock(&seen_lock);
  /* through the pointer, as generated code does */
  return ((barrier_fn)__TVMBackendParallelBarrier)(task_id, penv);
}

int main(void) {
  static struct dma_queue_s* dma[HTP_MAX_NTHREADS];
  static char fake_dma[HTP_MAX_NTHREADS]; /* distinct addresses stand for queues */
  for (int i = 0; i < HTP_MAX_NTHREADS; ++i) dma[i] = (struct dma_queue_s*)&fake_dma[i];
  struct mock_work_queue pool = {6, dma, 0};
  struct mock_hmx_queue hmx = {0};
  static uint8_t vtcm[1 << 16];
  struct htp_context ctx = {.n_threads = 8,
                            .n_hvx = 6,
                            .hvx_queue = &pool,
                            .hmx_queue = &hmx,
                            .vtcm_base = vtcm,
                            .vtcm_size = sizeof(vtcm)};
  for (int i = 0; i < HTP_MAX_NTHREADS; ++i) ctx.dma[i] = dma[i];

  tirx_hexagon_llamacpp_bind(&ctx);

  CHECK(tirx_hexagon_parallel_num_threads() == 6);
  CHECK(__TVMBackendParallelLaunch == (void*)TVMBackendParallelLaunch);
  CHECK(__TVMBackendParallelBarrier == (void*)TVMBackendParallelBarrier);
  CHECK(__TVMBackendSetDevice != NULL);
  CHECK(((set_device_fn)__TVMBackendSetDevice)(16, 0) == 0); /* kDLHexagon */
  CHECK(bound_dma == dma[0]);

  /* a default launch (num_task == 0) gets one worker per HVX context */
  CHECK(((launch_fn)__TVMBackendParallelLaunch)(body, NULL, 0) == 0);
  CHECK(pool.max_jobs_seen == 6);
  CHECK(seen_tasks == 6);
  for (int i = 0; i < 6; ++i) {
    CHECK(seen_num_task[i] == 6);
    CHECK(seen_dma[i] == dma[i]); /* worker i uses ctx->dma[i] */
  }
  CHECK(bound_dma == dma[0]); /* the launching thread's queue is back */

  /* VTCM comes from ctx's window */
  uint8_t* p = (uint8_t*)tirx_hexagon_vtcm_acquire(256);
  CHECK(p >= vtcm && p + 256 <= vtcm + sizeof(vtcm));

  tirx_hexagon_llamacpp_unbind();
  CHECK(bound_dma == NULL);
  printf("OK\n");
  return 0;
}
