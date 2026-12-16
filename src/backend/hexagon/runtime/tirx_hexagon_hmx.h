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
 * \file tirx_hexagon_hmx.h
 * \brief C runtime shim behind tirx.hexagon.hmx_push / hmx_pop.
 *
 * A job is one call of llama.cpp's core_dot_chunk_fp16: for every row tile r
 * and column tile c, clear the accumulator, multiply-accumulate the
 * n_dot_tiles activation tiles of row r with the weight tiles of column c,
 * and store the result tile with the per-column scale and bias.
 *
 * The HMX unit must be locked by the thread that runs the jobs. In llama.cpp
 * that is the HMX queue's thread: tirx_hexagon_llamacpp_bind() routes jobs to
 * ctx->hmx_queue. Unbound, hmx_push runs the job at once on the calling
 * thread, which then must hold the HMX lock.
 *
 * The HMX instructions are not in upstream LLVM; the job body is assembled only
 * when TIRX_HEXAGON_HMX_ASM is defined (build with the Hexagon SDK's clang).
 * Otherwise running a job aborts with a message.
 *
 * Status: not run on a device yet.
 */
#ifndef TIRX_HEXAGON_HMX_H_
#define TIRX_HEXAGON_HMX_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Jobs that may be outstanding at once (pushed and not yet popped). */
#define TIRX_HEXAGON_HMX_MAX_JOBS 16

typedef struct {
  void* out;
  const void* act;
  const void* wt;
  const void* scales;
  uint32_t n_row_tiles;
  uint32_t n_col_tiles;
  uint32_t n_dot_tiles;
} tirx_hexagon_hmx_job;

/*! \brief Run one job on the calling thread, which holds the HMX lock. */
void tirx_hexagon_hmx_run(const tirx_hexagon_hmx_job* job);

/*! \brief Hands a job to the HMX thread; returns 0 on success. */
typedef int (*tirx_hexagon_hmx_submit_fn)(void* queue, tirx_hexagon_hmx_job* job);
/*! \brief Waits for the oldest submitted job. */
typedef void (*tirx_hexagon_hmx_wait_fn)(void* queue);

/*! \brief Route jobs to an HMX thread (NULL functions: run them inline). */
void tirx_hexagon_hmx_bind(tirx_hexagon_hmx_submit_fn submit, tirx_hexagon_hmx_wait_fn wait,
                           void* queue);

/*!
 * \brief Lowered tirx.hexagon.hmx_push.
 *
 * Runs syncht first, so that the job reads what this thread's HVX code stored
 * into VTCM before the push (HMX is outside the HVX memory model).
 */
void tirx_hexagon_hmx_push(void* out, const void* act, const void* wt, const void* scales,
                           uint32_t n_row_tiles, uint32_t n_col_tiles, uint32_t n_dot_tiles);

/*! \brief Lowered tirx.hexagon.hmx_pop. */
void tirx_hexagon_hmx_pop(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TIRX_HEXAGON_HMX_H_
