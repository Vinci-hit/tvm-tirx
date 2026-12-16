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
 * \file tirx_hexagon_parallel.c
 * \brief Implementation of the parallel runtime; see tirx_hexagon_parallel.h.
 */
#include "tirx_hexagon_parallel.h"

#include <stdatomic.h>
#include <stddef.h>

#include "tirx_hexagon_fail.h"

#ifndef TIRX_HEXAGON_MAX_THREADS
#define TIRX_HEXAGON_MAX_THREADS 16
#endif

/* Default worker count when no pool is bound (SM8750 has 6 HVX contexts). */
#ifndef TIRX_HEXAGON_DEFAULT_THREADS
#define TIRX_HEXAGON_DEFAULT_THREADS 6
#endif

static tirx_hexagon_pool_run_fn pool_run = NULL;
static void* pool_handle = NULL;
static unsigned int pool_threads = 0;

void tirx_hexagon_parallel_bind(tirx_hexagon_pool_run_fn run, void* pool, unsigned int n_threads) {
  pool_run = run;
  pool_handle = pool;
  pool_threads = run != NULL ? n_threads : 0;
}

unsigned int tirx_hexagon_parallel_num_threads(void) {
  return pool_run != NULL ? pool_threads : TIRX_HEXAGON_DEFAULT_THREADS;
}

/* -- barrier ---------------------------------------------------------------- */

typedef struct {
  atomic_uint arrived;
  atomic_uint sense;
  unsigned int n;
} barrier_t;

int TVMBackendParallelBarrier(int task_id, TVMParallelGroupEnv* penv) {
  (void)task_id;
  barrier_t* b = (barrier_t*)penv->sync_handle;
#if defined(__hexagon__) && !defined(TIRX_HEXAGON_BARRIER_NO_SYNCHT)
  /* Drain this thread's outstanding stores (HVX stores into VTCM included) before
   * the others are let past: the team hands VTCM buffers from HVX threads to one
   * another and to HMX at barriers, and llama.cpp's HMX queue drains HMX stores
   * the same way (syncht in hmx_queue_process). */
  __asm__ __volatile__("syncht" ::: "memory");
#endif
  unsigned int sense = atomic_load_explicit(&b->sense, memory_order_relaxed);
  if (atomic_fetch_add_explicit(&b->arrived, 1, memory_order_acq_rel) + 1 == b->n) {
    atomic_store_explicit(&b->arrived, 0, memory_order_relaxed);
    atomic_store_explicit(&b->sense, sense ^ 1u, memory_order_release);
  } else {
    while (atomic_load_explicit(&b->sense, memory_order_acquire) == sense) {
#if defined(__hexagon__)
      __asm__ __volatile__("pause(#255)");
#endif
    }
  }
  return 0;
}

/* -- launch ------------------------------------------------------------------- */

typedef struct {
  FTVMParallelLambda flambda;
  void* cdata;
  TVMParallelGroupEnv env;
  barrier_t barrier;
  atomic_int status;
} launch_t;

static void run_task(unsigned int n, unsigned int i, void* data) {
  launch_t* l = (launch_t*)data;
  (void)n;
  if (l->flambda((int)i, &l->env, l->cdata) != 0) {
    atomic_store_explicit(&l->status, -1, memory_order_relaxed);
  }
}

#if !defined(TIRX_HEXAGON_NO_PTHREAD)
#include <pthread.h>

typedef struct {
  launch_t* launch;
  unsigned int n, i;
} pthread_arg_t;

static void* pthread_main(void* p) {
  pthread_arg_t* a = (pthread_arg_t*)p;
  run_task(a->n, a->i, a->launch);
  return NULL;
}

static int run_with_pthreads(launch_t* l, unsigned int n) {
  pthread_t threads[TIRX_HEXAGON_MAX_THREADS];
  pthread_arg_t args[TIRX_HEXAGON_MAX_THREADS];
  for (unsigned int i = 1; i < n; ++i) {
    args[i].launch = l;
    args[i].n = n;
    args[i].i = i;
    if (pthread_create(&threads[i], NULL, pthread_main, &args[i]) != 0) {
      tirx_hexagon_fail("tirx.hexagon.parallel: pthread_create failed");
    }
  }
  run_task(n, 0, l);  // the launching thread is worker 0
  for (unsigned int i = 1; i < n; ++i) pthread_join(threads[i], NULL);
  return 0;
}
#endif

int TVMBackendParallelLaunch(FTVMParallelLambda flambda, void* cdata, int num_task) {
  unsigned int n = num_task > 0 ? (unsigned int)num_task : tirx_hexagon_parallel_num_threads();
  if (n == 0 || n > TIRX_HEXAGON_MAX_THREADS) {
    tirx_hexagon_failf("tirx.hexagon.parallel: %u workers (max %d)", n, TIRX_HEXAGON_MAX_THREADS);
  }
  if (pool_run != NULL && n > pool_threads) {
    tirx_hexagon_failf("tirx.hexagon.parallel: %u workers but the pool has %u", n, pool_threads);
  }
  launch_t l;
  l.flambda = flambda;
  l.cdata = cdata;
  l.env.sync_handle = &l.barrier;
  l.env.num_task = (int32_t)n;
  atomic_init(&l.barrier.arrived, 0);
  atomic_init(&l.barrier.sense, 0);
  l.barrier.n = n;
  atomic_init(&l.status, 0);
  int rc;
  if (pool_run != NULL) {
    rc = pool_run(pool_handle, run_task, &l, n);
  } else {
#if !defined(TIRX_HEXAGON_NO_PTHREAD)
    rc = run_with_pthreads(&l, n);
#else
    tirx_hexagon_fail("tirx.hexagon.parallel: no worker pool bound");
    rc = -1;
#endif
  }
  return rc != 0 ? -1 : atomic_load_explicit(&l.status, memory_order_relaxed);
}
