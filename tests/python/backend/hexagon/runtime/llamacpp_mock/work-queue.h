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

/* Mock of llama.cpp's work-queue.h: a pool of n_workers that runs job i of n
 * on worker i with that worker's DMA queue, as the real one does. */
#ifndef MOCK_WORK_QUEUE_H_
#define MOCK_WORK_QUEUE_H_

#include <stdbool.h>

struct dma_queue_s;

typedef struct {
  struct dma_queue_s* dma_q;
} htp_thread_t;

typedef void (*worker_callback_t)(const htp_thread_t* th, unsigned int n, unsigned int i,
                                  void* data);

typedef struct mock_work_queue {
  unsigned int n_workers;   /* jobs beyond this fail, like the real queue */
  struct dma_queue_s** dma; /* dma[i] is worker i's queue */
  unsigned int max_jobs_seen;
}* work_queue_t;

bool work_queue_run(work_queue_t q, worker_callback_t cb, void* data, unsigned int n);

#endif
