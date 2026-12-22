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
/* Row bitmasks preloaded per stripe before hmx_bias so hot HMX loops never read VTCM flags. */
#define HMX_MASK_STRIPE 64u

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
static inline __attribute__((always_inline)) void dot_tiles(const uint16_t* act, const uint16_t* wt,
                                                            uint32_t n) {
  if (n <= 32u) {
    if (n > 0) hmx_dot(act, wt, n);
    return;
  }
  while (n > 0) {
    uint32_t step = n > 32u ? 32u : n;
    hmx_dot(act, wt, step);
    act += (size_t)step * TILE_ELEMS;
    wt += (size_t)step * TILE_ELEMS;
    n -= step;
  }
}

static inline uint64_t full_tile_mask(uint32_t n) {
  return n >= 64u ? ~UINT64_C(0) : ((UINT64_C(1) << n) - UINT64_C(1));
}

static inline void run_skip_columns_row(const uint16_t* row, const uint16_t* wt, uint16_t* out,
                                        uint64_t mask, uint32_t n_col_tiles, uint32_t n_dot_tiles,
                                        uint64_t full_mask) {
  if (mask == 0) return;
  const size_t dot_stride = (size_t)n_dot_tiles * TILE_ELEMS;
  if (mask == full_mask) {
    for (uint32_t c = 0; c < n_col_tiles; ++c, out += TILE_ELEMS) {
      hmx_clear();
      dot_tiles(row, wt + (size_t)c * dot_stride, n_dot_tiles);
      hmx_store(out);
    }
    return;
  }
  while (mask != 0) {
    uint32_t c = (uint32_t)__builtin_ctzll((unsigned long long)mask);
    hmx_clear();
    dot_tiles(row, wt + (size_t)c * dot_stride, n_dot_tiles);
    hmx_store(out + (size_t)c * TILE_ELEMS);
    mask &= mask - UINT64_C(1);
  }
}

/* SKIP_DOTS: row tile `row` against every column tile, summing only runs of set bits
 * in `mask`.  A row with mask == 0 stores bias tiles. */
static inline void run_skip_dots_row(const uint16_t* row, const uint16_t* wt, uint16_t* out,
                                     uint64_t mask, uint32_t n_col_tiles, uint32_t n_dot_tiles,
                                     uint64_t full_mask) {
  const size_t dot_stride = (size_t)n_dot_tiles * TILE_ELEMS;
  if (mask == 0) {
    for (uint32_t c = 0; c < n_col_tiles; ++c, out += TILE_ELEMS) {
      hmx_clear();
      hmx_store(out);
    }
    return;
  }
  if (mask == full_mask) {
    for (uint32_t c = 0; c < n_col_tiles; ++c, out += TILE_ELEMS) {
      hmx_clear();
      dot_tiles(row, wt + (size_t)c * dot_stride, n_dot_tiles);
      hmx_store(out);
    }
    return;
  }
  for (uint32_t c = 0; c < n_col_tiles; ++c, out += TILE_ELEMS) {
    const uint16_t* col = wt + (size_t)c * dot_stride;
    hmx_clear();
    uint64_t m = mask;
    while (m != 0) {
      uint32_t start = (uint32_t)__builtin_ctzll((unsigned long long)m);
      uint64_t inv = ~(m >> start);
      uint32_t len = inv == 0 ? (64u - start) : (uint32_t)__builtin_ctzll((unsigned long long)inv);
      dot_tiles(row + (size_t)start * TILE_ELEMS, col + (size_t)start * TILE_ELEMS, len);
      uint32_t next = start + len;
      m = next >= 64u ? 0 : (m & (~UINT64_C(0) << next));
    }
    hmx_store(out);
  }
}

/* Fused accumulate: out[r][c] = diag_tile @ out[r][c] + sum_{k in mask} row[k] @ wt[c][k]. */
static inline void run_acc_row(const uint16_t* diag_tile, const uint16_t* row, const uint16_t* wt,
                               uint16_t* out, uint64_t mask, uint32_t n_col_tiles,
                               uint32_t n_dot_tiles, uint64_t full_mask) {
  const size_t dot_stride = (size_t)n_dot_tiles * TILE_ELEMS;
  if (mask == 0) {
    for (uint32_t c = 0; c < n_col_tiles; ++c, out += TILE_ELEMS) {
      hmx_clear();
      hmx_dot(diag_tile, out, 1u);
      hmx_store(out);
    }
    return;
  }
  if (mask == full_mask) {
    for (uint32_t c = 0; c < n_col_tiles; ++c, out += TILE_ELEMS) {
      hmx_clear();
      hmx_dot(diag_tile, out, 1u);
      dot_tiles(row, wt + (size_t)c * dot_stride, n_dot_tiles);
      hmx_store(out);
    }
    return;
  }
  for (uint32_t c = 0; c < n_col_tiles; ++c, out += TILE_ELEMS) {
    const uint16_t* col = wt + (size_t)c * dot_stride;
    hmx_clear();
    hmx_dot(diag_tile, out, 1u);
    uint64_t m = mask;
    while (m != 0) {
      uint32_t start = (uint32_t)__builtin_ctzll((unsigned long long)m);
      uint64_t inv = ~(m >> start);
      uint32_t len = inv == 0 ? (64u - start) : (uint32_t)__builtin_ctzll((unsigned long long)inv);
      dot_tiles(row + (size_t)start * TILE_ELEMS, col + (size_t)start * TILE_ELEMS, len);
      uint32_t next = start + len;
      m = next >= 64u ? 0 : (m & (~UINT64_C(0) << next));
    }
    hmx_store(out);
  }
}
#endif

void tirx_hexagon_hmx_run(const tirx_hexagon_hmx_job* job) {
#ifdef TIRX_HEXAGON_HMX_HAS_BODY
  const size_t dot_stride = (size_t)job->n_dot_tiles * TILE_ELEMS;
  const uint16_t* wt = (const uint16_t*)job->wt;
  const uint16_t* diag = (const uint16_t*)job->diag;
  if (job->flags == NULL) {
    hmx_bias(job->scales);
    if (diag == NULL) {
      for (uint32_t r = 0; r < job->n_row_tiles; ++r) {
        const uint16_t* row = (const uint16_t*)job->act + (size_t)r * dot_stride;
        uint16_t* out = (uint16_t*)job->out + (size_t)r * job->n_col_tiles * TILE_ELEMS;
        for (uint32_t c = 0; c < job->n_col_tiles; ++c, out += TILE_ELEMS) {
          hmx_clear();
          dot_tiles(row, wt + (size_t)c * dot_stride, job->n_dot_tiles);
          hmx_store(out);
        }
      }
    } else {
      for (uint32_t r = 0; r < job->n_row_tiles; ++r) {
        const uint16_t* diag_tile = diag + (size_t)r * TILE_ELEMS;
        const uint16_t* row = (const uint16_t*)job->act + (size_t)r * dot_stride;
        uint16_t* out = (uint16_t*)job->out + (size_t)r * job->n_col_tiles * TILE_ELEMS;
        for (uint32_t c = 0; c < job->n_col_tiles; ++c, out += TILE_ELEMS) {
          hmx_clear();
          hmx_dot(diag_tile, out, 1u);
          dot_tiles(row, wt + (size_t)c * dot_stride, job->n_dot_tiles);
          hmx_store(out);
        }
      }
    }
  } else {
    const uint32_t flagged =
        job->mode == TIRX_HEXAGON_HMX_SKIP_DOTS ? job->n_dot_tiles : job->n_col_tiles;
    const uint64_t full_mask = full_tile_mask(flagged);
    uint64_t row_masks[HMX_MASK_STRIPE];
    for (uint32_t r0 = 0; r0 < job->n_row_tiles; r0 += HMX_MASK_STRIPE) {
      if (r0 > 0) drain_memory();
      uint32_t nr = job->n_row_tiles - r0;
      if (nr > HMX_MASK_STRIPE) nr = HMX_MASK_STRIPE;
      for (uint32_t i = 0; i < nr; ++i) {
        row_masks[i] = job->flags[r0 + i] & full_mask;
      }
      hmx_bias(job->scales);
      for (uint32_t i = 0; i < nr; ++i) {
        uint32_t r = r0 + i;
        const uint16_t* row = (const uint16_t*)job->act + (size_t)r * dot_stride;
        uint16_t* out = (uint16_t*)job->out + (size_t)r * job->n_col_tiles * TILE_ELEMS;
        if (diag != NULL) {
          run_acc_row(diag + (size_t)r * TILE_ELEMS, row, wt, out, row_masks[i], job->n_col_tiles,
                      job->n_dot_tiles, full_mask);
        } else if (job->mode == TIRX_HEXAGON_HMX_SKIP_DOTS) {
          run_skip_dots_row(row, wt, out, row_masks[i], job->n_col_tiles, job->n_dot_tiles,
                            full_mask);
        } else {
          run_skip_columns_row(row, wt, out, row_masks[i], job->n_col_tiles, job->n_dot_tiles,
                               full_mask);
        }
      }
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
static inline __attribute__((always_inline)) void enqueue(const tirx_hexagon_hmx_job* spec) {
  if (pushed - popped >= TIRX_HEXAGON_HMX_MAX_JOBS) {
    tirx_hexagon_failf("tirx.hexagon.hmx: more than %d jobs outstanding",
                       TIRX_HEXAGON_HMX_MAX_JOBS);
  }
  tirx_hexagon_hmx_job* job = &jobs[pushed % TIRX_HEXAGON_HMX_MAX_JOBS];
  *job = *spec;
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
  tirx_hexagon_hmx_job job = {
      .out = out,
      .act = act,
      .wt = wt,
      .scales = scales,
      .n_row_tiles = n_row_tiles,
      .n_col_tiles = n_col_tiles,
      .n_dot_tiles = n_dot_tiles,
      .flags = NULL,
      .mode = 0,
      .diag = NULL,
  };
  enqueue(&job);
}

void tirx_hexagon_hmx_push_masked(void* out, const void* act, const void* wt, const void* scales,
                                  uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles,
                                  const uint64_t* flags, uint32_t mode) {
  if (mode > TIRX_HEXAGON_HMX_SKIP_DOTS) {
    tirx_hexagon_failf("tirx.hexagon.hmx: masked job mode %u", (unsigned)mode);
  }
  uint32_t flagged = mode == TIRX_HEXAGON_HMX_SKIP_DOTS ? n_dot_tiles : n_col_tiles;
  if (flagged > TIRX_HEXAGON_HMX_FLAGS_PER_ROW) {
    tirx_hexagon_failf("tirx.hexagon.hmx: %u flagged tiles a row, at most %d", (unsigned)flagged,
                       TIRX_HEXAGON_HMX_FLAGS_PER_ROW);
  }
  tirx_hexagon_hmx_job job = {
      .out = out,
      .act = act,
      .wt = wt,
      .scales = scales,
      .n_row_tiles = n_row_tiles,
      .n_col_tiles = n_col_tiles,
      .n_dot_tiles = n_dot_tiles,
      .flags = flags,
      .mode = mode,
      .diag = NULL,
  };
  enqueue(&job);
}

void tirx_hexagon_hmx_push_acc(void* out, const void* diag, const void* act, const void* wt,
                               const void* scales, uint32_t n_row_tiles, uint32_t n_col_tiles,
                               uint32_t n_dot_tiles) {
  tirx_hexagon_hmx_job job = {
      .out = out,
      .act = act,
      .wt = wt,
      .scales = scales,
      .n_row_tiles = n_row_tiles,
      .n_col_tiles = n_col_tiles,
      .n_dot_tiles = n_dot_tiles,
      .flags = NULL,
      .mode = TIRX_HEXAGON_HMX_SKIP_DOTS,
      .diag = diag,
  };
  enqueue(&job);
}

void tirx_hexagon_hmx_push_acc_masked(void* out, const void* diag, const void* act, const void* wt,
                                      const void* scales, uint32_t n_row_tiles,
                                      uint32_t n_col_tiles, uint32_t n_dot_tiles,
                                      const uint64_t* flags) {
  if (n_dot_tiles > TIRX_HEXAGON_HMX_FLAGS_PER_ROW) {
    tirx_hexagon_failf("tirx.hexagon.hmx: %u flagged tiles a row, at most %d",
                       (unsigned)n_dot_tiles, TIRX_HEXAGON_HMX_FLAGS_PER_ROW);
  }
  tirx_hexagon_hmx_job job = {
      .out = out,
      .act = act,
      .wt = wt,
      .scales = scales,
      .n_row_tiles = n_row_tiles,
      .n_col_tiles = n_col_tiles,
      .n_dot_tiles = n_dot_tiles,
      .flags = flags,
      .mode = TIRX_HEXAGON_HMX_SKIP_DOTS,
      .diag = diag,
  };
  enqueue(&job);
}

void tirx_hexagon_hmx_pop(void) {
  if (pushed == popped) tirx_hexagon_fail("tirx.hexagon.hmx: hmx_pop with no outstanding job");
  if (hmx_wait != NULL) hmx_wait(hmx_queue);
  ++popped;
}
