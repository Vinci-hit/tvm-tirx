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

/* Mock of llama.cpp's ggml-hexagon htp-ctx.h: only the fields that
 * tirx_hexagon_llamacpp.c reads, for the host test of the bind. */
#ifndef MOCK_HTP_CTX_H_
#define MOCK_HTP_CTX_H_

#include <stddef.h>
#include <stdint.h>

#include "hmx-queue.h"
#include "work-queue.h"

#define HTP_MAX_NTHREADS 8

struct htp_context {
  uint32_t n_threads; /* every hardware thread */
  uint32_t n_hvx;     /* HVX contexts: the size of hvx_queue's pool */
  work_queue_t hvx_queue;
  hmx_queue_t hmx_queue;
  struct dma_queue_s* dma[HTP_MAX_NTHREADS];
  uint8_t* vtcm_base;
  size_t vtcm_size;
};

#endif
