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

/* Mock of llama.cpp's hmx-queue.h (the bind only stores the queue). */
#ifndef MOCK_HMX_QUEUE_H_
#define MOCK_HMX_QUEUE_H_

#include <stdbool.h>

#include "work-queue.h"

typedef void (*hmx_worker_t)(const htp_thread_t* th, void* data);
typedef struct {
  hmx_worker_t fn;
  void* data;
} hmx_queue_desc_t;
typedef struct mock_hmx_queue {
  int unused;
}* hmx_queue_t;

static inline hmx_queue_desc_t hmx_queue_make_desc(hmx_worker_t fn, void* data) {
  hmx_queue_desc_t d = {fn, data};
  return d;
}
bool hmx_queue_push(hmx_queue_t q, hmx_queue_desc_t d);
void* hmx_queue_pop(hmx_queue_t q);

#endif
