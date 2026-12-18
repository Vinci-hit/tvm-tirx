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
 * \file tirx_hexagon_hmx.c
 * \brief See tirx_hexagon_hmx.h.
 *
 * The job body follows core_dot_chunk_fp16 in llama.cpp
 * (ggml/src/ggml-hexagon/htp/hmx-mm-f16-kernels.h, MIT license).
 */
#include "tirx_hexagon_hmx.h"

#include <stddef.h>

#include "tirx_hexagon_fail.h"

#define TILE_ELEMS 1024u /* 32 x 32 fp16 */

/* syncht: wait until this thread's earlier loads and stores, HVX stores into VTCM
 * included, have completed. */
static inline void drain_memory(void) {
#if defined(__hexagon__)
  __asm__ __volatile__("syncht" ::: "memory");
#endif
}

static tirx_hexagon_hmx_submit_fn hmx_submit = NULL;
static tirx_hexagon_hmx_wait_fn hmx_wait = NULL;
static void* hmx_queue = NULL;

/* Ring of job descriptors: the HMX thread reads a job after the push returns. */
static tirx_hexagon_hmx_job jobs[TIRX_HEXAGON_HMX_MAX_JOBS];
static uint32_t pushed = 0, popped = 0;

void tirx_hexagon_hmx_bind(tirx_hexagon_hmx_submit_fn submit, tirx_hexagon_hmx_wait_fn wait,
                           void* queue) {
  if (pushed != popped) tirx_hexagon_fail("tirx.hexagon.hmx: bind with jobs outstanding");
  hmx_submit = submit;
  hmx_wait = wait;
  hmx_queue = queue;
}

#if defined(TIRX_HEXAGON_HMX_ASM)
static inline void hmx_bias(const void* scales) {
  __asm__ __volatile__("bias = mxmem2(%0)\n" ::"r"((uint32_t)(uintptr_t)scales));
}

static inline void hmx_clear(void) { __asm__ __volatile__("mxclracc.hf\n"); }

static inline void hmx_store(uint16_t* out) {
  __asm__ __volatile__("mxmem(%0, %1):after.hf = acc\n" ::"r"(out), "r"(0) : "memory");
}

/* One deep load multiplies n <= 32 tile pairs; range = bytes - 1. */
static inline void hmx_dot(const uint16_t* act, const uint16_t* wt, uint32_t n) {
  uint32_t range = 2048u * n - 1u;
  __asm__ __volatile__(
      "{\n"
      "  activation.hf = mxmem(%1, %0):deep\n"
      "  weight.hf = mxmem(%2, %0)\n"
      "}\n" ::"r"(range),
      "r"(act), "r"(wt));
}
#define TIRX_HEXAGON_HMX_HAS_BODY 1
#elif defined(TIRX_HEXAGON_HMX_TRACE)
/* Host builds of the shim's test: the instructions a job issues, in order, go to
 * tirx_hexagon_hmx_trace, which the test defines. */
void tirx_hexagon_hmx_trace(char op, const void* a, const void* b, uint32_t n);
static inline void hmx_bias(const void* scales) { tirx_hexagon_hmx_trace('b', scales, NULL, 0); }
static inline void hmx_clear(void) { tirx_hexagon_hmx_trace('c', NULL, NULL, 0); }
static inline void hmx_store(uint16_t* out) { tirx_hexagon_hmx_trace('s', out, NULL, 0); }
static inline void hmx_dot(const uint16_t* act, const uint16_t* wt, uint32_t n) {
  tirx_hexagon_hmx_trace('d', act, wt, n);
}
#define TIRX_HEXAGON_HMX_HAS_BODY 1
#endif

#ifdef TIRX_HEXAGON_HMX_HAS_BODY
static void dot_tiles(const uint16_t* act, const uint16_t* wt, uint32_t n) {
  while (n > 0) {
    uint32_t step = n > 32 ? 32 : n;
    hmx_dot(act, wt, step);
    act += step * TILE_ELEMS;
    wt += step * TILE_ELEMS;
    n -= step;
  }
}

/* SKIP_DOTS: row tile `row` against every column tile, summing only the dot tiles of
 * nonzero flags.  The runs of flagged tiles are found once for the row. */
static void row_flagged_dots(const uint16_t* row, const uint16_t* wt, uint16_t* out,
                             const uint16_t* flags, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
  uint8_t start[TIRX_HEXAGON_HMX_FLAGS_PER_ROW / 2 + 1];
  uint8_t len[TIRX_HEXAGON_HMX_FLAGS_PER_ROW / 2 + 1];
  uint32_t runs = 0;
  for (uint32_t k = 0; k < n_dot_tiles;) {
    if (flags[k] == 0) {
      ++k;
      continue;
    }
    uint32_t first = k;
    while (k < n_dot_tiles && flags[k] != 0) ++k;
    start[runs] = (uint8_t)first;
    len[runs] = (uint8_t)(k - first);
    ++runs;
  }
  const size_t dot_stride = (size_t)n_dot_tiles * TILE_ELEMS;
  for (uint32_t c = 0; c < n_col_tiles; ++c) {
    const uint16_t* col = wt + c * dot_stride;
    hmx_clear();
    for (uint32_t i = 0; i < runs; ++i) {
      dot_tiles(row + start[i] * TILE_ELEMS, col + start[i] * TILE_ELEMS, len[i]);
    }
    hmx_store(out + (size_t)c * TILE_ELEMS);
  }
}
#endif

void tirx_hexagon_hmx_run(const tirx_hexagon_hmx_job* job) {
#ifdef TIRX_HEXAGON_HMX_HAS_BODY
  const size_t dot_stride = (size_t)job->n_dot_tiles * TILE_ELEMS;
  const uint16_t* wt = (const uint16_t*)job->wt;
  hmx_bias(job->scales);
  for (uint32_t r = 0; r < job->n_row_tiles; ++r) {
    const uint16_t* row = (const uint16_t*)job->act + r * dot_stride;
    uint16_t* out = (uint16_t*)job->out + (size_t)r * job->n_col_tiles * TILE_ELEMS;
    const uint16_t* flags =
        job->flags == NULL ? NULL : job->flags + (size_t)r * TIRX_HEXAGON_HMX_FLAGS_PER_ROW;
    if (flags != NULL && job->mode == TIRX_HEXAGON_HMX_SKIP_DOTS) {
      row_flagged_dots(row, wt, out, flags, job->n_col_tiles, job->n_dot_tiles);
      continue;
    }
    for (uint32_t c = 0; c < job->n_col_tiles; ++c, out += TILE_ELEMS) {
      if (flags != NULL && flags[c] == 0) continue; /* SKIP_COLUMNS: left as it is */
      hmx_clear();
      dot_tiles(row, wt + c * dot_stride, job->n_dot_tiles);
      hmx_store(out);
    }
  }
  /* llama.cpp's HMX queue drains the HMX stores into VTCM after each job (syncht in
   * hmx_queue_process) before hmx_pop returns, and tirx_hexagon_hmx_push drains a
   * job it runs itself, so the job does not.  Define TIRX_HEXAGON_HMX_SYNCHT for a
   * queue that does not drain them. */
#ifdef TIRX_HEXAGON_HMX_SYNCHT
  drain_memory();
#endif
#else
  (void)job;
  tirx_hexagon_fail(
      "tirx.hexagon.hmx: built without TIRX_HEXAGON_HMX_ASM (HMX needs the Hexagon SDK clang)");
#endif
}

/* Inlined, so each push function drains its stores before it hands the job over. */
static inline __attribute__((always_inline)) void enqueue(
    void* out, const void* act, const void* wt, const void* scales, uint32_t n_row_tiles,
    uint32_t n_col_tiles, uint32_t n_dot_tiles, const uint16_t* flags, uint32_t mode) {
  if (pushed - popped >= TIRX_HEXAGON_HMX_MAX_JOBS) {
    tirx_hexagon_failf("tirx.hexagon.hmx: more than %d jobs outstanding",
                       TIRX_HEXAGON_HMX_MAX_JOBS);
  }
  tirx_hexagon_hmx_job* job = &jobs[pushed % TIRX_HEXAGON_HMX_MAX_JOBS];
  job->out = out;
  job->act = act;
  job->wt = wt;
  job->scales = scales;
  job->n_row_tiles = n_row_tiles;
  job->n_col_tiles = n_col_tiles;
  job->n_dot_tiles = n_dot_tiles;
  job->flags = flags;
  job->mode = mode;
  ++pushed;
  /* The job reads tiles that HVX code of this thread may have stored just now.  The
   * HVX memory model (sequentially consistent with the scalar core) says nothing
   * about HMX, which reads VTCM on its own, so let those stores complete before HMX
   * can start.  This covers this thread only: the other workers of a team drain
   * theirs at the barrier before the push (TVMBackendParallelBarrier). */
  drain_memory();
  if (hmx_submit == NULL) {
    tirx_hexagon_hmx_run(job);
    drain_memory(); /* the HMX stores, before this thread's HVX loads read them */
  } else if (hmx_submit(hmx_queue, job) != 0) {
    tirx_hexagon_fail("tirx.hexagon.hmx: the HMX queue is full");
  }
}

void tirx_hexagon_hmx_push(void* out, const void* act, const void* wt, const void* scales,
                           uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
  enqueue(out, act, wt, scales, n_row_tiles, n_col_tiles, n_dot_tiles, NULL, 0);
}

void tirx_hexagon_hmx_push_masked(void* out, const void* act, const void* wt, const void* scales,
                                  uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles,
                                  const uint16_t* flags, uint32_t mode) {
  if (mode > TIRX_HEXAGON_HMX_SKIP_DOTS) {
    tirx_hexagon_failf("tirx.hexagon.hmx: masked job mode %u", (unsigned)mode);
  }
  uint32_t flagged = mode == TIRX_HEXAGON_HMX_SKIP_DOTS ? n_dot_tiles : n_col_tiles;
  if (flagged > TIRX_HEXAGON_HMX_FLAGS_PER_ROW) {
    tirx_hexagon_failf("tirx.hexagon.hmx: %u flagged tiles a row, at most %d", (unsigned)flagged,
                       TIRX_HEXAGON_HMX_FLAGS_PER_ROW);
  }
  enqueue(out, act, wt, scales, n_row_tiles, n_col_tiles, n_dot_tiles, flags, mode);
}

void tirx_hexagon_hmx_pop(void) {
  if (pushed == popped) tirx_hexagon_fail("tirx.hexagon.hmx: hmx_pop with no outstanding job");
  if (hmx_wait != NULL) hmx_wait(hmx_queue);
  ++popped;
}
