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

typedef struct {
  int* dst;
  int a;
  int b;
} custom_hmx_args_t;

static void custom_hmx_body(const void* raw) {
  const custom_hmx_args_t* args = (const custom_hmx_args_t*)raw;
  *args->dst = args->a * 10 + args->b;
}

#ifdef TIRX_HEXAGON_HMX_TRACE
/* What the jobs issue, in order: 'b' bias, 'c' clear, 'd' a deep load of n tile pairs
 * of act (a) and wt (b), 's' a store to a.  Built with -DTIRX_HEXAGON_HMX_TRACE. */
#define MAX_TRACE 1024
static char trace_op[MAX_TRACE];
static const void* trace_a[MAX_TRACE];
static const void* trace_b[MAX_TRACE];
static uint32_t trace_n[MAX_TRACE];
static int n_trace = 0;
static uint64_t* clear_on_bias = NULL;
static size_t clear_on_bias_count = 0;
void tirx_hexagon_hmx_trace(char op, const void* a, const void* b, uint32_t n) {
  CHECK(n_trace < MAX_TRACE);
  if (op == 'b' && clear_on_bias != NULL) {
    memset(clear_on_bias, 0, clear_on_bias_count * sizeof(uint64_t));
    clear_on_bias = NULL;
  }
  trace_op[n_trace] = op;
  trace_a[n_trace] = a;
  trace_b[n_trace] = b;
  trace_n[n_trace] = n;
  ++n_trace;
}

#define T 1024 /* halfwords per tile */
static uint16_t act[66 * T], wt[3 * 64 * T], out[66 * T], diag[66 * T], scales[128];
static uint8_t w8_act[2 * 66 * 2048], w8_wt[3 * 66 * 1024], w8_out[2 * 2 * 3 * 2 * 2048],
    w8_bias[3 * 2 * 2 * 256];
static int at = 0; /* next trace entry to check */
static void expect(char op, const void* a, const void* b, uint32_t n) {
  CHECK(at < n_trace);
  if (trace_op[at] != op || trace_a[at] != a || trace_b[at] != b || trace_n[at] != n) {
    fprintf(stderr, "trace %d: got %c %p %p %u, want %c %p %p %u\n", at, trace_op[at], trace_a[at],
            trace_b[at], (unsigned)trace_n[at], op, a, b, (unsigned)n);
    exit(1);
  }
  ++at;
}

static int hmx_trace(void) {
  uint64_t flags[66];
  int pushes = 0;
  /* Unmasked: every tile. */
  tirx_hexagon_hmx_push(out, act, wt, scales, 1, 1, 1);
  ++pushes;
  expect('b', scales, NULL, 0);
  expect('c', NULL, NULL, 0);
  expect('d', act, wt, 1);
  expect('s', out, NULL, 0);
  /* SKIP_COLUMNS, 2 x 3 output tiles over 2 dot tiles: row 0 computes columns 0 and 2,
   * row 1 has only a bit past n_col_tiles so computes nothing; also clear source flags on
   * bias to verify they were preloaded before hmx_bias. */
  memset(flags, 0, sizeof(flags));
  flags[0] = (UINT64_C(1) << 0) | (UINT64_C(1) << 2);
  flags[1] = UINT64_C(1) << 3; /* past n_col_tiles: masked off */
  clear_on_bias = flags;
  clear_on_bias_count = 2;
  tirx_hexagon_hmx_push_masked(out, act, wt, scales, 2, 3, 2, flags, TIRX_HEXAGON_HMX_SKIP_COLUMNS);
  ++pushes;
  expect('b', scales, NULL, 0);
  expect('c', NULL, NULL, 0);
  expect('d', act, wt, 2);
  expect('s', out, NULL, 0);
  expect('c', NULL, NULL, 0);
  expect('d', act, wt + 2 * 2 * T, 2);
  expect('s', out + 2 * T, NULL, 0);
  /* SKIP_COLUMNS all-ones fast path (high bits past n_col_tiles ignored). */
  flags[0] = ~UINT64_C(0);
  tirx_hexagon_hmx_push_masked(out, act, wt, scales, 1, 3, 2, flags, TIRX_HEXAGON_HMX_SKIP_COLUMNS);
  ++pushes;
  expect('b', scales, NULL, 0);
  for (int c = 0; c < 3; ++c) {
    expect('c', NULL, NULL, 0);
    expect('d', act, wt + c * 2 * T, 2);
    expect('s', out + c * T, NULL, 0);
  }
  /* SKIP_COLUMNS bit 63 only. */
  flags[0] = UINT64_C(1) << 63;
  tirx_hexagon_hmx_push_masked(out, act, wt, scales, 1, 64, 1, flags,
                               TIRX_HEXAGON_HMX_SKIP_COLUMNS);
  ++pushes;
  expect('b', scales, NULL, 0);
  expect('c', NULL, NULL, 0);
  expect('d', act, wt + 63 * T, 1);
  expect('s', out + 63 * T, NULL, 0);
  /* SKIP_DOTS, 2 x 2 output tiles over 5 dot tiles: row 0 sums runs {0, 1} and {3};
   * row 1 has none and stores bias tiles. */
  flags[0] = (UINT64_C(1) << 0) | (UINT64_C(1) << 1) | (UINT64_C(1) << 3);
  flags[1] = UINT64_C(1) << 5; /* past n_dot_tiles: masked off */
  tirx_hexagon_hmx_push_masked(out, act, wt, scales, 2, 2, 5, flags, TIRX_HEXAGON_HMX_SKIP_DOTS);
  ++pushes;
  expect('b', scales, NULL, 0);
  for (int c = 0; c < 2; ++c) {
    expect('c', NULL, NULL, 0);
    expect('d', act, wt + c * 5 * T, 2);
    expect('d', act + 3 * T, wt + c * 5 * T + 3 * T, 1);
    expect('s', out + c * T, NULL, 0);
  }
  for (int c = 0; c < 2; ++c) {
    expect('c', NULL, NULL, 0);
    expect('s', out + (2 + c) * T, NULL, 0);
  }
  /* SKIP_DOTS all-ones run of 40 dot tiles: deep loads of 32 and 8 tile pairs. */
  flags[0] = (UINT64_C(1) << 40) - UINT64_C(1);
  tirx_hexagon_hmx_push_masked(out, act, wt, scales, 1, 1, 40, flags, TIRX_HEXAGON_HMX_SKIP_DOTS);
  ++pushes;
  expect('b', scales, NULL, 0);
  expect('c', NULL, NULL, 0);
  expect('d', act, wt, 32);
  expect('d', act + 32 * T, wt + 32 * T, 8);
  expect('s', out, NULL, 0);
  /* SKIP_DOTS upper-half run reaching bit 63 (33 tiles: 32 + 1). */
  flags[0] = ~UINT64_C(0) << 31;
  tirx_hexagon_hmx_push_masked(out, act, wt, scales, 1, 1, 64, flags, TIRX_HEXAGON_HMX_SKIP_DOTS);
  ++pushes;
  expect('b', scales, NULL, 0);
  expect('c', NULL, NULL, 0);
  expect('d', act + 31 * T, wt + 31 * T, 32);
  expect('d', act + 63 * T, wt + 63 * T, 1);
  expect('s', out, NULL, 0);
  /* SKIP_DOTS alternating bits (0x5555...) over 6 dot tiles: {0}, {2}, {4}. */
  flags[0] = UINT64_C(0x5555555555555555);
  tirx_hexagon_hmx_push_masked(out, act, wt, scales, 1, 1, 6, flags, TIRX_HEXAGON_HMX_SKIP_DOTS);
  ++pushes;
  expect('b', scales, NULL, 0);
  expect('c', NULL, NULL, 0);
  expect('d', act + 0 * T, wt + 0 * T, 1);
  expect('d', act + 2 * T, wt + 2 * T, 1);
  expect('d', act + 4 * T, wt + 4 * T, 1);
  expect('s', out, NULL, 0);
  /* More than 64 row tiles: two stripes, each preloaded before its hmx_bias. */
  memset(flags, 0, sizeof(flags));
  flags[0] = UINT64_C(1);
  flags[65] = UINT64_C(1);
  tirx_hexagon_hmx_push_masked(out, act, wt, scales, 66, 1, 1, flags,
                               TIRX_HEXAGON_HMX_SKIP_COLUMNS);
  ++pushes;
  expect('b', scales, NULL, 0);
  expect('c', NULL, NULL, 0);
  expect('d', act, wt, 1);
  expect('s', out, NULL, 0);
  expect('b', scales, NULL, 0);
  expect('c', NULL, NULL, 0);
  expect('d', act + 65 * T, wt, 1);
  expect('s', out + 65 * T, NULL, 0);
  /* Fused accumulate (unmasked): out[r][c] = diag[r] @ out[r][c] + act[r] @ wt[c]. */
  tirx_hexagon_hmx_push_acc(out, diag, act, wt, scales, 1, 2, 3);
  ++pushes;
  expect('b', scales, NULL, 0);
  for (int c = 0; c < 2; ++c) {
    expect('c', NULL, NULL, 0);
    expect('d', diag, out + c * T, 1);
    expect('d', act, wt + c * 3 * T, 3);
    expect('s', out + c * T, NULL, 0);
  }
  /* Fused accumulate (masked): row 0 sums runs {0, 1} and {3}; row 1 has mask == 0 so it
   * still applies diag[1] @ out[1][c] without reading act/wt; verify preloaded flags. */
  flags[0] = (UINT64_C(1) << 0) | (UINT64_C(1) << 1) | (UINT64_C(1) << 3);
  flags[1] = UINT64_C(1) << 5; /* past n_dot_tiles: masked off */
  clear_on_bias = flags;
  clear_on_bias_count = 2;
  tirx_hexagon_hmx_push_acc_masked(out, diag, act, wt, scales, 2, 2, 5, flags);
  ++pushes;
  expect('b', scales, NULL, 0);
  for (int c = 0; c < 2; ++c) {
    expect('c', NULL, NULL, 0);
    expect('d', diag, out + c * T, 1);
    expect('d', act, wt + c * 5 * T, 2);
    expect('d', act + 3 * T, wt + c * 5 * T + 3 * T, 1);
    expect('s', out + c * T, NULL, 0);
  }
  for (int c = 0; c < 2; ++c) {
    expect('c', NULL, NULL, 0);
    expect('d', diag + T, out + (2 + c) * T, 1);
    expect('s', out + (2 + c) * T, NULL, 0);
  }
  /* Fused accumulate (masked, all-ones fast path). */
  flags[0] = (UINT64_C(1) << 3) - UINT64_C(1);
  tirx_hexagon_hmx_push_acc_masked(out, diag, act, wt, scales, 1, 2, 3, flags);
  ++pushes;
  expect('b', scales, NULL, 0);
  for (int c = 0; c < 2; ++c) {
    expect('c', NULL, NULL, 0);
    expect('d', diag, out + c * T, 1);
    expect('d', act, wt + c * 3 * T, 3);
    expect('s', out + c * T, NULL, 0);
  }
  /* W8A8 paired 64-col, 2 row tiles, 66 K-tiles (group 0 = 64 split 32+32; group 1 = 2 tail). */
  tirx_hexagon_hmx_push_w8a8(w8_out, w8_act, w8_wt, w8_bias, 2, 2, 66);
  ++pushes;
  const uint32_t cvt_p_hi = 0x8001u, cvt_p_lo = 0x9002u, cvt_s_hi = 0xA001u, cvt_s_lo = 0xB002u;
  for (uint32_t g = 0; g < 2; ++g) {
    uint32_t kt_base = g * 64u;
    expect('B', w8_bias + (((size_t)0 * 2 + g) * 2 + 0) * 256u, NULL, 0);
    expect('B', w8_bias + (((size_t)0 * 2 + g) * 2 + 1) * 256u, NULL, 1);
    expect('B', w8_bias + (((size_t)1 * 2 + g) * 2 + 0) * 256u, NULL, 2);
    expect('B', w8_bias + (((size_t)1 * 2 + g) * 2 + 1) * 256u, NULL, 3);
    for (uint32_t i = 0; i < 2; ++i) {
      const uint8_t* a0 = w8_act + ((size_t)i * 66u + kt_base) * 2048u;
      const uint8_t* w0 = w8_wt + (size_t)kt_base * 2048u;
      size_t oidx = (((size_t)g * 2u + i) * 2u) * 2u;
      expect('C', NULL, NULL, 0);
      if (g == 0) {
        expect('P', a0, w0, 32);
        expect('P', a0 + 32u * 2048u, w0 + 32u * 2048u, 32);
      } else {
        expect('P', a0, w0, 2);
      }
      expect('S', w8_out + (oidx + 0u) * 2048u, NULL, cvt_p_hi);
      expect('S', w8_out + (oidx + 1u) * 2048u, NULL, cvt_p_lo);
      expect('S', w8_out + (oidx + 2u) * 2048u, NULL, cvt_s_hi);
      expect('S', w8_out + (oidx + 3u) * 2048u, NULL, cvt_s_lo);
    }
  }
  /* W8A8 odd nc=3: pair (0,1) uses 'P', trailing column 2 uses unpaired 'D' with banks 0..1. */
  tirx_hexagon_hmx_push_w8a8(w8_out, w8_act, w8_wt, w8_bias, 1, 3, 4);
  ++pushes;
  expect('B', w8_bias + 0u * 256u, NULL, 0);
  expect('B', w8_bias + 1u * 256u, NULL, 1);
  expect('B', w8_bias + 2u * 256u, NULL, 2);
  expect('B', w8_bias + 3u * 256u, NULL, 3);
  expect('C', NULL, NULL, 0);
  expect('P', w8_act, w8_wt, 4);
  expect('S', w8_out + 0u * 2048u, NULL, cvt_p_hi);
  expect('S', w8_out + 1u * 2048u, NULL, cvt_p_lo);
  expect('S', w8_out + 2u * 2048u, NULL, cvt_s_hi);
  expect('S', w8_out + 3u * 2048u, NULL, cvt_s_lo);
  expect('B', w8_bias + 4u * 256u, NULL, 0);
  expect('B', w8_bias + 5u * 256u, NULL, 1);
  expect('C', NULL, NULL, 0);
  expect('D', w8_act, w8_wt + 2u * 4u * 1024u, 4);
  expect('S', w8_out + 4u * 2048u, NULL, cvt_p_hi);
  expect('S', w8_out + 5u * 2048u, NULL, cvt_p_lo);
  CHECK(at == n_trace);
  for (int i = 0; i < pushes; ++i) tirx_hexagon_hmx_pop();
  printf("OK\n");
  return 0;
}
#undef T
#endif

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "all";
#ifdef TIRX_HEXAGON_HMX_TRACE
  if (strcmp(mode, "hmx_trace") == 0) return hmx_trace();
#endif
  if (strcmp(mode, "hmx_masked_mode") == 0) {
    tirx_hexagon_hmx_bind(fake_submit, fake_wait, &n_submitted);
    tirx_hexagon_hmx_push_masked(NULL, NULL, NULL, NULL, 1, 1, 1, NULL, 2);
    return 0;
  }
  if (strcmp(mode, "hmx_masked_too_many") == 0) {
    tirx_hexagon_hmx_bind(fake_submit, fake_wait, &n_submitted);
    tirx_hexagon_hmx_push_masked(NULL, NULL, NULL, NULL, 1, 65, 1, NULL,
                                 TIRX_HEXAGON_HMX_SKIP_COLUMNS);
    return 0;
  }
  if (strcmp(mode, "hmx_unbound") == 0) {
    tirx_hexagon_hmx_push(NULL, NULL, NULL, NULL, 1, 1, 1);
    return 0;
  }
  if (strcmp(mode, "hmx_custom_too_large") == 0) {
    uint8_t big[TIRX_HEXAGON_HMX_CUSTOM_ARG_BYTES + 1u];
    memset(big, 0, sizeof(big));
    tirx_hexagon_hmx_push_fn(custom_hmx_body, big, (uint32_t)sizeof(big));
    return 0;
  }
  if (strcmp(mode, "hmx_custom_null_fn") == 0) {
    tirx_hexagon_hmx_push_fn(NULL, NULL, 0u);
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
  /* A masked job carries its flags and mode to the HMX thread; a plain one none. */
  uint64_t flags[1] = {UINT64_C(1)};
  tirx_hexagon_hmx_push_masked(&tiles[0], NULL, NULL, NULL, 1, 2, 64, flags,
                               TIRX_HEXAGON_HMX_SKIP_DOTS);
  tirx_hexagon_hmx_push(&tiles[1], NULL, NULL, NULL, 1, 1, 1);
  CHECK(n_submitted == 5);
  CHECK(submitted[3]->flags == flags && submitted[3]->mode == TIRX_HEXAGON_HMX_SKIP_DOTS);
  CHECK(submitted[3]->n_dot_tiles == 64 && submitted[4]->flags == NULL);
  CHECK(submitted[3]->diag == NULL && submitted[4]->diag == NULL);
  tirx_hexagon_hmx_push_acc(&tiles[0], &tiles[2], NULL, NULL, NULL, 2, 3, 4);
  tirx_hexagon_hmx_push_acc_masked(&tiles[1], &tiles[2], NULL, NULL, NULL, 2, 3, 64, flags);
  tirx_hexagon_hmx_push_w8a8(&tiles[0], &tiles[1], &tiles[2], flags, 3, 4, 66);
  CHECK(n_submitted == 8);
  CHECK(submitted[5]->diag == &tiles[2] && submitted[5]->flags == NULL);
  CHECK(submitted[6]->diag == &tiles[2] && submitted[6]->flags == flags);
  CHECK(submitted[6]->mode == TIRX_HEXAGON_HMX_SKIP_DOTS);
  CHECK(submitted[7]->kind == TIRX_HEXAGON_HMX_KIND_W8A8 && submitted[7]->scales == flags);
  CHECK(submitted[7]->n_row_tiles == 3 && submitted[7]->n_col_tiles == 4);
  CHECK(submitted[7]->n_dot_tiles == 66 && submitted[6]->kind == TIRX_HEXAGON_HMX_KIND_FP16);
  /* Custom inline HMX job copies closure payload by value and executes via tirx_hexagon_hmx_run. */
  int custom_out = 0;
  custom_hmx_args_t cargs = {.dst = &custom_out, .a = 7, .b = 3};
  tirx_hexagon_hmx_push_fn(custom_hmx_body, &cargs, (uint32_t)sizeof(cargs));
  cargs.a = 99;
  cargs.b = 99;
  CHECK(n_submitted == 9 && submitted[8]->kind == TIRX_HEXAGON_HMX_KIND_CUSTOM);
  CHECK(submitted[8]->custom_fn == custom_hmx_body);
  tirx_hexagon_hmx_run(submitted[8]);
  CHECK(custom_out == 73);
  for (int i = 0; i < 6; ++i) tirx_hexagon_hmx_pop();
  tirx_hexagon_hmx_bind(NULL, NULL, NULL);
  /* Unbound custom inline HMX job runs synchronously on the caller without TIRX_HEXAGON_HMX_ASM. */
  custom_out = 0;
  cargs.a = 4;
  cargs.b = 2;
  tirx_hexagon_hmx_push_fn(custom_hmx_body, &cargs, (uint32_t)sizeof(cargs));
  CHECK(custom_out == 42);
  tirx_hexagon_hmx_pop();
  printf("OK\n");
  return 0;
}
