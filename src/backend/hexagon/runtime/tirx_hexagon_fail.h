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
 * \file tirx_hexagon_fail.h
 * \brief Fatal-error reporting shared by the SDK-free runtime shims.
 *
 * Messages go to stderr and the process aborts. Define TIRX_HEXAGON_FAIL_HOOK
 * to a function of type void(const char*) to route them elsewhere (FARF on a
 * device build).
 */
#ifndef TIRX_HEXAGON_FAIL_H_
#define TIRX_HEXAGON_FAIL_H_

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

static inline void tirx_hexagon_fail(const char* what) {
#ifdef TIRX_HEXAGON_FAIL_HOOK
  TIRX_HEXAGON_FAIL_HOOK(what);
#else
  fprintf(stderr, "%s\n", what);
  fflush(stderr);
#endif
  abort();
}

static inline void tirx_hexagon_failf(const char* fmt, ...) {
  char buf[256];
  va_list args;
  va_start(args, fmt);
  vsnprintf(buf, sizeof(buf), fmt, args);
  va_end(args);
  tirx_hexagon_fail(buf);
}

#endif  // TIRX_HEXAGON_FAIL_H_
