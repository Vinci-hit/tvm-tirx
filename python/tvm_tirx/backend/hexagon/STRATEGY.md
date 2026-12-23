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
   - **Priority 1 — `FLASH_ATTN_EXT` prefill (CLOSED on SM8750 at `bd7d30f15`, R25)**:
     - **SDK C codegen backend (`backend="c"`, `codegen_c.py`)**: lowers TIRx Hexagon kernels to
       C11 (`Q6_*` HVX intrinsics + `__restrict__` VTCM pointers + targeted `noinline` loop
       helpers) compiled by Qualcomm's `hexagon-clang`, bypassing upstream LLVM 23's `V30` /
       `qf32`-spill bugs while keeping `backend="llvm"` intact as default.
     - **Dynamic shapes**: `nq`, `nkv`, and `kv_head_rows` are runtime `PrimVar` arguments (3
       dynamic kernels cover P1–P4 plus arbitrary prompt/KV lengths and unaligned tails such as
       `nb=511`).
     - **Algorithm & HMX/HVX pipeline**: packed 32-row state, in-place `sp_tiles`, 64-bit bitmask
       `tile_flags` packed in HVX (`Vuw_vcl0_Vuw`), fused fp16 HMX `O = diag(alpha)*O + P*V`
       (`hmx_push_acc_masked`), token-major GQA with inline `PREPARE_MASK`, block-level causal
       skipping + cross-head `kb_span` cache in shared VTCM, and zero-spill `scan_mask` & `exp2`
       loops (12–14 packets/iter, deepest worker stack chain 6.0–6.9 KB).
     - **Verified SM8750 results (`workers=6`, `-b HTP0`, 9/9 clean gates `bad_elements=0`)**:
       - Random mask (vs native): P1 `55.554 ms` (**1.14×**), P2 `7.415 ms` (**1.96×**),
         P3 `26.328 ms` (**2.07×**), P4 `bc=2048` `88.157 ms` (**1.22×**),
         P4 `bc=1024` `92.564 ms` (**1.16×**).
       - Real `4096×4096` causal mask (vs native): P1 `35.921 ms` (**1.26×**),
         P4 `bc=1024` `57.437 ms` (**1.05×**), P4 `bc=2048` `58.709 ms` (**1.02×**).
     - Further FA prefill tuning is paused unless a new workload demands it; FA decode remains
       deferred behind `MUL_MAT`.
   - **Priority 2 — HMX `MUL_MAT` (`f16`, `q4_0`, `q8_0`) (ACTIVE)**:
     - Step 1: Complete real-device SM8750 baseline via `backend="c"` for the repacked
       576B/1088B `q4_0`/`q8_0` and `f16` kernels (`m=4096, k=14336`, `n=1, 8, 512`) with
       clean/poison/fallback proof against native HTP `MM_SELECT=3` (W8A8/HVX) and `MM_SELECT=2`
       (fp16 HMX) (see `MUL_MAT_DEVICE_TEST.md`).
     - Step 2: Add runtime dynamic `m` (token count), close `f16` & `MM_SELECT=2` fp16 HMX gaps,
       add decode HVX path (`m <= 4`) if HMX lags on GEMV, and implement W8A8 int8 HMX
       (`q4_0`/`q8_0`) to beat native `MM_SELECT=3` before touching smaller ops.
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
