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

#ifdef TIRX_HEXAGON_HMX_ASM
static void dot_tiles(const uint16_t* act, const uint16_t* wt, uint32_t n) {
  /* One deep load multiplies up to 32 tile pairs; range = bytes - 1. */
  while (n > 0) {
    uint32_t step = n > 32 ? 32 : n;
    uint32_t range = 2048u * step - 1u;
    __asm__ __volatile__(
        "{\n"
        "  activation.hf = mxmem(%1, %0):deep\n"
        "  weight.hf = mxmem(%2, %0)\n"
        "}\n" ::"r"(range),
        "r"(act), "r"(wt));
    act += step * TILE_ELEMS;
    wt += step * TILE_ELEMS;
    n -= step;
  }
}
#endif

void tirx_hexagon_hmx_run(const tirx_hexagon_hmx_job* job) {
#ifdef TIRX_HEXAGON_HMX_ASM
  const size_t dot_stride = (size_t)job->n_dot_tiles * TILE_ELEMS;
  __asm__ __volatile__("bias = mxmem2(%0)\n" ::"r"((uint32_t)(uintptr_t)job->scales));
  for (uint32_t r = 0; r < job->n_row_tiles; ++r) {
    const uint16_t* row = (const uint16_t*)job->act + r * dot_stride;
    uint16_t* out = (uint16_t*)job->out + (size_t)r * job->n_col_tiles * TILE_ELEMS;
    for (uint32_t c = 0; c < job->n_col_tiles; ++c) {
      __asm__ __volatile__("mxclracc.hf\n");
      dot_tiles(row, (const uint16_t*)job->wt + c * dot_stride, job->n_dot_tiles);
      __asm__ __volatile__("mxmem(%0, %1):after.hf = acc\n" ::"r"(out), "r"(0) : "memory");
      out += TILE_ELEMS;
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

void tirx_hexagon_hmx_push(void* out, const void* act, const void* wt, const void* scales,
                           uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles) {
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

void tirx_hexagon_hmx_pop(void) {
  if (pushed == popped) tirx_hexagon_fail("tirx.hexagon.hmx: hmx_pop with no outstanding job");
  if (hmx_wait != NULL) hmx_wait(hmx_queue);
  ++popped;
}
