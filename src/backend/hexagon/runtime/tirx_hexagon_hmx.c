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
#define W8A8_ACT_TILE_BYTES 2048u /* 64 x 32 u8 */
#define W8A8_WT_TILE_BYTES 1024u  /* 32 x 32 s8 */
#define W8A8_OUT_CM_RANGE (0x3Fu << 5)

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

static inline uint32_t hmx_w8a8_act_range(uint32_t n_tiles) {
  return W8A8_ACT_TILE_BYTES * n_tiles - 1u;
}

static inline uint32_t hmx_w8a8_wt_range(uint32_t n_bytes) {
  return ((n_bytes - 128u) & ~127u) | 0x7Fu;
}

static inline void hmx_w8a8_bias(const void* addr, uint32_t bank) {
  uint32_t rs = ((uint32_t)(uintptr_t)addr & ~255u) | (bank & 3u);
  __asm__ __volatile__("bias = mxmem2(%0)\n" ::"r"(rs) : "memory");
}

static inline void hmx_w8a8_clear(void) { __asm__ __volatile__("mxclracc\n" ::: "memory"); }

static inline void hmx_w8a8_dot_64c(const uint8_t* act, const uint8_t* wt, uint32_t n_kt) {
  uint32_t a_r = hmx_w8a8_act_range(n_kt);
  uint32_t w_r = hmx_w8a8_wt_range(n_kt * (2u * W8A8_WT_TILE_BYTES));
  __asm__ __volatile__(
      "{\n"
      "  activation.ub = mxmem(%0, %1):deep:cm\n"
      "  weight.b = mxmem(%2, %3):deep\n"
      "}\n" ::"r"(act),
      "r"(a_r), "r"(wt), "r"(w_r)
      : "memory");
}

static inline void hmx_w8a8_dot_32c(const uint8_t* act, const uint8_t* wt, uint32_t n_kt) {
  uint32_t a_r = hmx_w8a8_act_range(n_kt);
  uint32_t w_r = hmx_w8a8_wt_range(n_kt * W8A8_WT_TILE_BYTES);
  __asm__ __volatile__(
      "{\n"
      "  activation.ub = mxmem(%0, %1):deep:cm\n"
      "  weight.b = mxmem(%2, %3)\n"
      "}\n" ::"r"(act),
      "r"(a_r), "r"(wt), "r"(w_r)
      : "memory");
}

static inline void hmx_w8a8_cvt_store(uint8_t* out, uint32_t ctrl) {
  uint32_t range = W8A8_OUT_CM_RANGE;
  __asm__ __volatile__("cvt.ub = acc(%0)\n" ::"r"(ctrl) : "memory");
  __asm__ __volatile__("mxmem(%0, %1):cm = cvt\n" ::"r"(out), "r"(range) : "memory");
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
static inline void hmx_w8a8_bias(const void* addr, uint32_t bank) {
  tirx_hexagon_hmx_trace('B', addr, NULL, bank);
}
static inline void hmx_w8a8_clear(void) { tirx_hexagon_hmx_trace('C', NULL, NULL, 0); }
static inline void hmx_w8a8_dot_64c(const uint8_t* act, const uint8_t* wt, uint32_t n_kt) {
  tirx_hexagon_hmx_trace('P', act, wt, n_kt);
}
static inline void hmx_w8a8_dot_32c(const uint8_t* act, const uint8_t* wt, uint32_t n_kt) {
  tirx_hexagon_hmx_trace('D', act, wt, n_kt);
}
static inline void hmx_w8a8_cvt_store(uint8_t* out, uint32_t ctrl) {
  tirx_hexagon_hmx_trace('S', out, NULL, ctrl);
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

static inline uint32_t hmx_w8a8_cvt_ctrl(uint32_t bank, uint32_t frac_only, uint32_t sat_mode,
                                         uint32_t retain_acc) {
  return (1u << 15) | ((frac_only & 1u) << 14) | ((bank & 3u) << 12) | ((sat_mode & 1u) << 1) |
         (retain_acc & 1u);
}

/* W8A8 int8 HMX dot-product chunk over all superblocks g = 0..n_groups-1 (matches
 * core_dot_chunk_w8a8_sm in llama.cpp htp/hmx-mm-w8a8-kernels.h, MIT license). */
static void run_w8a8(const tirx_hexagon_hmx_job* job) {
  const uint32_t n_row_tiles_64 = job->n_row_tiles;
  const uint32_t n_col_tiles = job->n_col_tiles;
  const uint32_t n_k_tiles = job->n_dot_tiles;
  if (n_row_tiles_64 == 0 || n_col_tiles == 0 || n_k_tiles == 0) return;
  const uint32_t kg_tiles = TIRX_HEXAGON_HMX_W8A8_KGROUP_TILES;
  const size_t bank_bytes = TIRX_HEXAGON_HMX_W8A8_BIAS_BANK_BYTES;
  const uint32_t n_groups = (n_k_tiles + kg_tiles - 1u) / kg_tiles;
  const uint32_t tail_tiles = n_k_tiles - (n_groups - 1u) * kg_tiles;
  uint8_t* vtcm_out = (uint8_t*)job->out;
  const uint8_t* vtcm_act = (const uint8_t*)job->act;
  const uint8_t* vtcm_wt = (const uint8_t*)job->wt;
  const uint8_t* vtcm_bias = (const uint8_t*)job->scales;

#if (defined(__HVX_ARCH__) && __HVX_ARCH__ >= 79) || defined(TIRX_HEXAGON_HMX_TRACE)
  const uint32_t cvt_p_hi = hmx_w8a8_cvt_ctrl(0u, 0u, 0u, 1u);
  const uint32_t cvt_p_lo = hmx_w8a8_cvt_ctrl(1u, 0u, 1u, 0u);
  const uint32_t cvt_s_hi = hmx_w8a8_cvt_ctrl(2u, 0u, 0u, 1u);
  const uint32_t cvt_s_lo = hmx_w8a8_cvt_ctrl(3u, 0u, 1u, 0u);
#else
  const uint32_t cvt_p_hi = hmx_w8a8_cvt_ctrl(0u, 0u, 0u, 1u);
  const uint32_t cvt_p_lo = hmx_w8a8_cvt_ctrl(0u, 0u, 1u, 0u);
  const uint32_t cvt_s_hi = cvt_p_hi;
  const uint32_t cvt_s_lo = cvt_p_lo;
#endif

  for (uint32_t g = 0; g < n_groups; ++g) {
    const uint32_t kt_base = g * kg_tiles;
    const uint32_t tiles_in_group = (g + 1u == n_groups) ? tail_tiles : kg_tiles;

    for (uint32_t j = 0; j + 1u < n_col_tiles; j += 2u) {
      const uint8_t* wt_pair_base =
          vtcm_wt + ((size_t)(j >> 1) * n_k_tiles + kt_base) * (2u * W8A8_WT_TILE_BYTES);
      const uint8_t* bias_p_hi =
          vtcm_bias + (((size_t)(j + 0u) * n_groups + g) * 2u + 0u) * bank_bytes;
      const uint8_t* bias_p_lo =
          vtcm_bias + (((size_t)(j + 0u) * n_groups + g) * 2u + 1u) * bank_bytes;
      const uint8_t* bias_s_hi =
          vtcm_bias + (((size_t)(j + 1u) * n_groups + g) * 2u + 0u) * bank_bytes;
      const uint8_t* bias_s_lo =
          vtcm_bias + (((size_t)(j + 1u) * n_groups + g) * 2u + 1u) * bank_bytes;

#if (defined(__HVX_ARCH__) && __HVX_ARCH__ >= 79) || defined(TIRX_HEXAGON_HMX_TRACE)
      hmx_w8a8_bias(bias_p_hi, 0u);
      hmx_w8a8_bias(bias_p_lo, 1u);
      hmx_w8a8_bias(bias_s_hi, 2u);
      hmx_w8a8_bias(bias_s_lo, 3u);
#endif

      for (uint32_t i = 0; i < n_row_tiles_64; ++i) {
        const uint8_t* act_base =
            vtcm_act + ((size_t)i * n_k_tiles + kt_base) * W8A8_ACT_TILE_BYTES;
        const size_t out_idx = (((size_t)g * n_row_tiles_64 + i) * n_col_tiles + j) * 2u;
        uint8_t* out_p_hi = vtcm_out + (out_idx + 0u) * W8A8_ACT_TILE_BYTES;
        uint8_t* out_p_lo = vtcm_out + (out_idx + 1u) * W8A8_ACT_TILE_BYTES;
        uint8_t* out_s_hi = vtcm_out + (out_idx + 2u) * W8A8_ACT_TILE_BYTES;
        uint8_t* out_s_lo = vtcm_out + (out_idx + 3u) * W8A8_ACT_TILE_BYTES;

        hmx_w8a8_clear();
        /* weight.b:deep processes 2048 B/tile; cap each single-packet range to 32 tiles (64 KB). */
        for (uint32_t kt = 0; kt < tiles_in_group; kt += 32u) {
          uint32_t n_kt = tiles_in_group - kt;
          if (n_kt > 32u) n_kt = 32u;
          hmx_w8a8_dot_64c(act_base + (size_t)kt * W8A8_ACT_TILE_BYTES,
                           wt_pair_base + (size_t)kt * (2u * W8A8_WT_TILE_BYTES), n_kt);
        }
#if (defined(__HVX_ARCH__) && __HVX_ARCH__ >= 79) || defined(TIRX_HEXAGON_HMX_TRACE)
        hmx_w8a8_cvt_store(out_p_hi, cvt_p_hi);
        hmx_w8a8_cvt_store(out_p_lo, cvt_p_lo);
        hmx_w8a8_cvt_store(out_s_hi, cvt_s_hi);
        hmx_w8a8_cvt_store(out_s_lo, cvt_s_lo);
#else
        hmx_w8a8_bias(bias_p_hi, 0u);
        hmx_w8a8_cvt_store(out_p_hi, cvt_p_hi);
        hmx_w8a8_bias(bias_p_lo, 0u);
        hmx_w8a8_cvt_store(out_p_lo, cvt_p_lo);
        hmx_w8a8_bias(bias_s_hi, 0u);
        hmx_w8a8_cvt_store(out_s_hi, cvt_s_hi);
        hmx_w8a8_bias(bias_s_lo, 0u);
        hmx_w8a8_cvt_store(out_s_lo, cvt_s_lo);
#endif
      }
    }

    if (n_col_tiles & 1u) {
      const uint32_t j = n_col_tiles - 1u;
      const uint8_t* wt_base = vtcm_wt + ((size_t)j * n_k_tiles + kt_base) * W8A8_WT_TILE_BYTES;
      const uint8_t* bias_hi = vtcm_bias + (((size_t)j * n_groups + g) * 2u + 0u) * bank_bytes;
      const uint8_t* bias_lo = vtcm_bias + (((size_t)j * n_groups + g) * 2u + 1u) * bank_bytes;

#if (defined(__HVX_ARCH__) && __HVX_ARCH__ >= 79) || defined(TIRX_HEXAGON_HMX_TRACE)
      hmx_w8a8_bias(bias_hi, 0u);
      hmx_w8a8_bias(bias_lo, 1u);
#endif

      for (uint32_t i = 0; i < n_row_tiles_64; ++i) {
        const uint8_t* act_base =
            vtcm_act + ((size_t)i * n_k_tiles + kt_base) * W8A8_ACT_TILE_BYTES;
        const size_t out_idx = (((size_t)g * n_row_tiles_64 + i) * n_col_tiles + j) * 2u;
        uint8_t* out_hi = vtcm_out + (out_idx + 0u) * W8A8_ACT_TILE_BYTES;
        uint8_t* out_lo = vtcm_out + (out_idx + 1u) * W8A8_ACT_TILE_BYTES;

        hmx_w8a8_clear();
        hmx_w8a8_dot_32c(act_base, wt_base, tiles_in_group);
#if !((defined(__HVX_ARCH__) && __HVX_ARCH__ >= 79) || defined(TIRX_HEXAGON_HMX_TRACE))
        hmx_w8a8_bias(bias_hi, 0u);
#endif
        hmx_w8a8_cvt_store(out_hi, cvt_p_hi);
#if !((defined(__HVX_ARCH__) && __HVX_ARCH__ >= 79) || defined(TIRX_HEXAGON_HMX_TRACE))
        hmx_w8a8_bias(bias_lo, 0u);
#endif
        hmx_w8a8_cvt_store(out_lo, cvt_p_lo);
      }
    }
  }
}
#endif

void tirx_hexagon_hmx_run(const tirx_hexagon_hmx_job* job) {
  if (job->kind == TIRX_HEXAGON_HMX_KIND_CUSTOM) {
    if (job->custom_fn == NULL) {
      tirx_hexagon_fail("tirx.hexagon.hmx: custom job has NULL function");
    }
    job->custom_fn((const void*)job->custom_arg);
#ifdef TIRX_HEXAGON_HMX_SYNCHT
    drain_memory();
#endif
    return;
  }
#ifdef TIRX_HEXAGON_HMX_HAS_BODY
  if (job->kind == TIRX_HEXAGON_HMX_KIND_W8A8) {
    run_w8a8(job);
#ifdef TIRX_HEXAGON_HMX_SYNCHT
    drain_memory();
#endif
    return;
  }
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
      .kind = TIRX_HEXAGON_HMX_KIND_FP16,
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
      .kind = TIRX_HEXAGON_HMX_KIND_FP16,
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
      .kind = TIRX_HEXAGON_HMX_KIND_FP16,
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
      .kind = TIRX_HEXAGON_HMX_KIND_FP16,
  };
  enqueue(&job);
}

void tirx_hexagon_hmx_push_w8a8(void* out, const void* act, const void* wt, const void* bias,
                                uint32_t n_row_tiles_64, uint32_t n_col_tiles, uint32_t n_k_tiles) {
  tirx_hexagon_hmx_job job = {
      .out = out,
      .act = act,
      .wt = wt,
      .scales = bias,
      .n_row_tiles = n_row_tiles_64,
      .n_col_tiles = n_col_tiles,
      .n_dot_tiles = n_k_tiles,
      .flags = NULL,
      .mode = 0,
      .diag = NULL,
      .kind = TIRX_HEXAGON_HMX_KIND_W8A8,
  };
  enqueue(&job);
}

void tirx_hexagon_hmx_push_fn(tirx_hexagon_hmx_fn fn, const void* arg, uint32_t arg_bytes) {
  if (fn == NULL) tirx_hexagon_fail("tirx.hexagon.hmx: push_fn with NULL function");
  if (arg_bytes > TIRX_HEXAGON_HMX_CUSTOM_ARG_BYTES) {
    tirx_hexagon_failf("tirx.hexagon.hmx: custom arg %u bytes, at most %u", (unsigned)arg_bytes,
                       (unsigned)TIRX_HEXAGON_HMX_CUSTOM_ARG_BYTES);
  }
  if (arg_bytes > 0u && arg == NULL) {
    tirx_hexagon_fail("tirx.hexagon.hmx: push_fn with NULL arg");
  }
  tirx_hexagon_hmx_job job = {
      .kind = TIRX_HEXAGON_HMX_KIND_CUSTOM,
      .custom_fn = fn,
  };
  if (arg_bytes > 0u) {
    uint8_t* dst = (uint8_t*)job.custom_arg;
    const uint8_t* src = (const uint8_t*)arg;
    for (uint32_t i = 0; i < arg_bytes; ++i) dst[i] = src[i];
  }
  enqueue(&job);
}

void tirx_hexagon_hmx_pop(void) {
  if (pushed == popped) tirx_hexagon_fail("tirx.hexagon.hmx: hmx_pop with no outstanding job");
  if (hmx_wait != NULL) hmx_wait(hmx_queue);
  ++popped;
}
