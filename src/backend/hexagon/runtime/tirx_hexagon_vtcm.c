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
 * \file tirx_hexagon_vtcm.c
 * \brief Implementation of the VTCM shim; see tirx_hexagon_vtcm.h.
 */
#include "tirx_hexagon_vtcm.h"

#include <stdio.h>
#include <stdlib.h>

#include "tirx_hexagon_fail.h"

static uint8_t* tirx_hexagon_vtcm_base = NULL;
static uint32_t tirx_hexagon_vtcm_size = 0;

void tirx_hexagon_vtcm_bind(void* base, uint32_t size) {
  tirx_hexagon_vtcm_base = (uint8_t*)base;
  tirx_hexagon_vtcm_size = size;
}

void tirx_hexagon_vtcm_unbind(void) {
  tirx_hexagon_vtcm_base = NULL;
  tirx_hexagon_vtcm_size = 0;
}

static uint8_t* bound(void) {
  if (tirx_hexagon_vtcm_base == NULL) tirx_hexagon_fail("tirx.hexagon.vtcm: no VTCM bound");
  return tirx_hexagon_vtcm_base;
}

void* tirx_hexagon_vtcm_acquire(uint32_t nbytes) {
  uint8_t* base = bound();
  if (nbytes > tirx_hexagon_vtcm_size) {
    tirx_hexagon_failf("tirx.hexagon.vtcm: kernel needs %u bytes, %u bound", nbytes,
                       tirx_hexagon_vtcm_size);
  }
  return base;
}

void* tirx_hexagon_vtcm_worker(uint32_t offset, uint32_t per_worker, int32_t task_id,
                               const TVMParallelGroupEnv* penv) {
  uint8_t* base = bound();
  int32_t num_task = penv != NULL ? penv->num_task : 1;
  uint64_t need = (uint64_t)offset + (uint64_t)per_worker * (uint64_t)num_task;
  if (task_id < 0 || task_id >= num_task) {
    tirx_hexagon_failf("tirx.hexagon.vtcm: worker %d of %d", (int)task_id, (int)num_task);
  }
  if (need > tirx_hexagon_vtcm_size) {
    tirx_hexagon_failf("tirx.hexagon.vtcm: %d workers need %llu bytes, %u bound", (int)num_task,
                       (unsigned long long)need, tirx_hexagon_vtcm_size);
  }
  return base + offset + (uint64_t)per_worker * (uint64_t)task_id;
}

void tirx_hexagon_scatter_release(void* addr) {
#if defined(__hexagon__) && defined(__HVX__)
  __asm__ __volatile__(
      "vmem(%0+#0):scatter_release\n"
      "v0 = vmem(%0+#0)\n" ::"r"(addr)
      : "v0", "memory");
#else
  (void)addr;
#endif
}
