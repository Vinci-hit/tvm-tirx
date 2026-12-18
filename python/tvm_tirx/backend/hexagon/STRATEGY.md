<!--- Licensed to the Apache Software Foundation (ASF) under one -->
<!--- or more contributor license agreements.  See the NOTICE file -->
<!--- distributed with this work for additional information -->
<!--- regarding copyright ownership.  The ASF licenses this file -->
<!--- to you under the Apache License, Version 2.0 (the -->
<!--- "License"); you may not use this file except in compliance -->
<!--- with the License.  You may obtain a copy of the License at -->

<!---   http://www.apache.org/licenses/LICENSE-2.0 -->

<!--- Unless required by applicable law or agreed to in writing, -->
<!--- software distributed under the License is distributed on an -->
<!--- "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY -->
<!--- KIND, either express or implied.  See the License for the -->
<!--- specific language governing permissions and limitations -->
<!--- under the License. -->

# Hexagon Backend Strategy & Engineering Guardrails

Adopted after PR #40 (2026-12-18) following SM8750 / HTP0 real-device profiling of
`FLASH_ATTN_EXT` prefill and an audit of PRs #1–#40 (39.1k LOC). Every contributor and AI agent
working on `backend/hexagon` MUST follow these rules.

## 1. Diagnosis of PRs #1–#40

- **Misallocated verification effort**: 34.7% of all added code (13.6k LOC across
  `python/tvm_tirx/backend/hexagon/harness/`, `rust/tirx-hexagon-harness/`, and harness tests)
  went into CPU-side simulation/verification, while only 4.2% (1.6k LOC) went into C++ Hexagon
  codegen and runtime. Yet the real device bugs (`qf32` lack of infinity, LLVM 23 `V30` clobber
  and raw `qf32` spills, multi-worker memory visibility, DDR tile packing, VTCM blowups on real
  shapes) were invisible to the CPU harness, and PR #40 was the very first `[PERF]` PR.
- **Static-shape lock-in**: All 19 kernel modules under `kernels/` bake tensor dimensions (`nq`,
  `nkv`, `m`, `rows`, `cols`) as trace-time Python constants, requiring 57 precompiled `.o`
  kernels and brittle shape-matching C gates in `llama.cpp`. This cannot serve real LLM inference
  with variable prompt length or growing KV caches.
- **Black-box HMX shim**: `tirx.hexagon.hmx_push` lowers to a single hardcoded matmul loop in
  `src/backend/hexagon/runtime/tirx_hexagon_hmx.c`, preventing HMX-fused `O = diag(alpha)*O + P*V`,
  W8A8 int8 HMX, and mask-based 32x32 tile skipping.
- **Horizontal sprawl without hardware perf closure**: ~54 ggml ops were written and checked for
  static VTCM fit (`test_perf_shapes.py`), but only 13 small-shape ops passed device double-proof
  and only 4 FA prefill shapes have real-device timing.

## 2. Hard Rules (Effective Immediately)

1. **Freeze CPU harness expansion.**
   - Do **NOT** add new features to `python/tvm_tirx/backend/hexagon/harness/` or
     `rust/tirx-hexagon-harness/` (bugfixes that unblock an active kernel PR only).
   - Move instruction-semantics, machine-code, and cycle-level validation toward Qualcomm's
     Hexagon SDK (`hexagon-sim`) and scripted SM8750 device regression.
2. **Stop adding new static-shape kernels.**
   - Do **NOT** add new op modules under `python/tvm_tirx/backend/hexagon/kernels/` until the two
     critical LLM ops below beat native HTP on SM8750 and support dynamic shapes.
   - Do **NOT** treat `test_perf_shapes.py` ("fits VTCM") as a performance milestone.
3. **Focus exclusively on the two high-leverage LLM kernels first:**
   - **Priority 1 — `FLASH_ATTN_EXT` (prefill & decode)**:
     - Phase 1 (pure Python / DSL, immediate):
       - Pack `m_run` / `l_run` / `alpha` to 4 B/row (32 rows per HVX vector) and compute `alpha`
         and `1/l` once per 32-row tile instead of once per row (32x fewer `exp_f32` /
         `inverse_f32` calls).
       - Reclaim VTCM bloat: in-place `sp_tiles` (`stages=3` instead of separate `s_tiles(2)` +
         `p_tiles(2)`), per-load early DMA release (`k` depth 2, `v`/`mask` depth 3), and batched
         GQA `Q`/`Out` DMA pushes (`hi.copy_all`).
       - Run on-device A/B ablation of `syncht` in `TVMBackendParallelBarrier` and
         `tirx_hexagon_hmx_push` (originally added while chasing LLVM 23's `V30` bug).
     - Phase 2 (HMX IR & algorithm):
       - Expose composable HMX primitives (accumulator-preserving / fused `D*O + P*V` into fp16
         `O` tiles, plus W8A8 int8 HMX) instead of a fixed matmul-only C loop.
       - Add causal / `-inf` block and 32x32 tile skipping (2x speedup on real causal prefill).
         HMX side done (`hmx_push_masked` + `scan_mask`, `SKIP_MASKED_TILES`); still open: the
         softmax's column skipping (a branch around its column loops makes LLVM 23 spill exp2's
         constants in Pass 2) and skipping whole KV blocks the mask covers.
       - Switch GQA stacking to token-outer (`r = tq * G + g`) or share mask loads across the `G`
         heads of a token, and add an analytical `(Br, Bc)` cost model.  Token-outer done
         (`INTERLEAVE_HEADS`; with `G | 32` the scan prepares the mask once a position,
         `PREPARE_MASK`); the cost model is open.
   - **Priority 2 — HMX `MUL_MAT` (`f16`, `q4_0`, `q8_0`)**:
     - Complete real-device correctness + perf closure for the repacked 576B/1088B `q4_0`/`q8_0`
       kernels against native HTP across decode (`m = 1..8`) and prefill (`m = 512`), then close
       any throughput gap before touching smaller ops.
4. **Make dynamic shapes mandatory for production readiness.**
   - Before integrating additional ops into `llama.cpp`, make the primary axes (`nq`, `nkv` for
     FA; `m` for `MUL_MAT`) runtime `PrimVar` arguments with fixed VTCM tile sizes (`Br`, `Bc`,
     `m_block`) so one compiled kernel handles arbitrary prompt/KV lengths without per-shape `.o`
     explosion.
5. **Tighten the hardware/toolchain loop.**
   - Every `[PERF]` PR must state: (a) what concrete hardware bottleneck it targets, (b) its
     compile-time checks (`test_machine_verifier.py`, `test_qf_spills.py`, HVX packet count or
     VTCM layout delta), and (c) the exact single-variable device test to confirm the gain.
   - Never claim a speedup before SM8750 measurement; separate clean/poison/fallback correctness
     gates from perf sweeps.
   - Track upgrading the bundled LLVM beyond 23.1.x (to include upstream `#243763`, reserving
     `V30`) so `BuildHexagon` can drop `-disable-handle-qfp=true` and eliminate the fragile
     zero-qf-spill invariant.
