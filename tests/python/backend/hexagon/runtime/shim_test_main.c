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

/* Host test driver for the SDK-free Hexagon runtime shims (run by test_runtime_shims.py). */
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tirx_hexagon_hmx.h"
#include "tirx_hexagon_parallel.h"
#include "tirx_hexagon_vtcm.h"

#define CHECK(c)                                                   \
  do {                                                             \
    if (!(c)) {                                                    \
      fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #c); \
      exit(1);                                                     \
    }                                                              \
  } while (0)

/* Each phase: every worker writes its slot, barrier, reads every slot. */
typedef struct {
  volatile int slots[16];
  atomic_int errors;
  int rounds;
} ring_t;

static int ring_lambda(int task_id, TVMParallelGroupEnv* penv, void* cdata) {
  ring_t* r = (ring_t*)cdata;
  int n = penv->num_task;
  for (int k = 0; k < r->rounds; ++k) {
    r->slots[task_id] = k * 100 + task_id;
    TVMBackendParallelBarrier(task_id, penv);
    for (int j = 0; j < n; ++j) {
      if (r->slots[j] != k * 100 + j) atomic_fetch_add(&r->errors, 1);
    }
    TVMBackendParallelBarrier(task_id, penv);
  }
  return 0;
}

static int count_lambda(int task_id, TVMParallelGroupEnv* penv, void* cdata) {
  (void)task_id;
  atomic_fetch_add((atomic_int*)cdata, 1);
  return penv->num_task > 0 ? 0 : 1;
}

static int failing_lambda(int task_id, TVMParallelGroupEnv* penv, void* cdata) {
  (void)penv;
  (void)cdata;
  return task_id == 2 ? -1 : 0;
}

/* A worker's VTCM copy: distinct per worker and inside the bound region. */
static uint8_t vtcm[4096];
static void* worker_base[16];
static int vtcm_lambda(int task_id, TVMParallelGroupEnv* penv, void* cdata) {
  (void)cdata;
  worker_base[task_id] = tirx_hexagon_vtcm_worker(1024, 512, task_id, penv);
  return 0;
}

/* A custom pool that runs jobs one after another (no barriers used with it). */
static int pool_calls = 0;
static int serial_pool(void* pool, tirx_hexagon_job_fn job, void* data, unsigned int n) {
  CHECK(pool == (void*)&pool_calls);
  ++pool_calls;
  for (unsigned int i = 0; i < n; ++i) job(n, i, data);
  return 0;
}

/* A fake HMX thread: records submitted jobs, completes them on wait. */
static tirx_hexagon_hmx_job* submitted[64];
static int n_submitted = 0, n_waited = 0;
static int fake_submit(void* queue, tirx_hexagon_hmx_job* job) {
  CHECK(queue == (void*)&n_submitted);
  submitted[n_submitted++] = job;
  return 0;
}
static void fake_wait(void* queue) {
  CHECK(queue == (void*)&n_submitted);
  ++n_waited;
}

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "all";
  if (strcmp(mode, "hmx_unbound") == 0) {
    tirx_hexagon_hmx_push(NULL, NULL, NULL, NULL, 1, 1, 1);
    return 0;
  }
  if (strcmp(mode, "hmx_pop_empty") == 0) {
    tirx_hexagon_hmx_pop();
    return 0;
  }
  if (strcmp(mode, "hmx_overflow") == 0) {
    tirx_hexagon_hmx_bind(fake_submit, fake_wait, &n_submitted);
    for (int i = 0; i <= TIRX_HEXAGON_HMX_MAX_JOBS; ++i) {
      tirx_hexagon_hmx_push(NULL, NULL, NULL, NULL, 1, 1, 1);
    }
    return 0;
  }
  if (strcmp(mode, "vtcm_overflow") == 0) {
    tirx_hexagon_vtcm_bind(vtcm, 256);
    tirx_hexagon_vtcm_acquire(512);
    return 0;
  }
  if (strcmp(mode, "vtcm_unbound") == 0) {
    tirx_hexagon_vtcm_acquire(16);
    return 0;
  }
  if (strcmp(mode, "vtcm_workers_overflow") == 0) {
    tirx_hexagon_vtcm_bind(vtcm, 2048);  // 1024 + 6 * 512 does not fit
    TVMBackendParallelLaunch(vtcm_lambda, NULL, 0);
    return 0;
  }
  /* Barrier: 4 and 6 workers, many rounds. */
  for (int n = 2; n <= 6; n += 2) {
    ring_t r;
    memset((void*)&r, 0, sizeof(r));
    r.rounds = 200;
    CHECK(TVMBackendParallelLaunch(ring_lambda, &r, n) == 0);
    CHECK(atomic_load(&r.errors) == 0);
  }
  /* num_task == 0: every default worker. */
  atomic_int count = 0;
  CHECK(TVMBackendParallelLaunch(count_lambda, &count, 0) == 0);
  CHECK(atomic_load(&count) == 6);
  CHECK(tirx_hexagon_parallel_num_threads() == 6);
  /* A failing worker makes the launch fail. */
  CHECK(TVMBackendParallelLaunch(failing_lambda, NULL, 4) != 0);
  /* VTCM. */
  tirx_hexagon_vtcm_bind(vtcm, sizeof(vtcm));
  CHECK(tirx_hexagon_vtcm_acquire(1024) == vtcm);
  CHECK(TVMBackendParallelLaunch(vtcm_lambda, NULL, 6) == 0);
  for (int i = 0; i < 6; ++i) CHECK(worker_base[i] == vtcm + 1024 + 512 * i);
  /* A bound pool is used instead of POSIX threads. */
  tirx_hexagon_parallel_bind(serial_pool, &pool_calls, 3);
  CHECK(tirx_hexagon_parallel_num_threads() == 3);
  count = 0;
  CHECK(TVMBackendParallelLaunch(count_lambda, &count, 0) == 0);
  CHECK(atomic_load(&count) == 3 && pool_calls == 1);
  tirx_hexagon_parallel_bind(NULL, NULL, 0);
  /* HMX: jobs go to the bound queue in order; descriptors stay valid until popped. */
  tirx_hexagon_hmx_bind(fake_submit, fake_wait, &n_submitted);
  int tiles[3];
  for (int i = 0; i < 3; ++i) tirx_hexagon_hmx_push(&tiles[i], NULL, NULL, NULL, 2, 3, 4 + i);
  CHECK(n_submitted == 3);
  for (int i = 0; i < 3; ++i) {
    CHECK(submitted[i]->out == &tiles[i] && submitted[i]->n_dot_tiles == (uint32_t)(4 + i));
    CHECK(submitted[i]->n_row_tiles == 2 && submitted[i]->n_col_tiles == 3);
  }
  for (int i = 0; i < 3; ++i) tirx_hexagon_hmx_pop();
  CHECK(n_waited == 3);
  tirx_hexagon_hmx_bind(NULL, NULL, NULL);
  printf("OK\n");
  return 0;
}
