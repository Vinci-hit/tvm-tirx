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
   - **Priority 2 — HMX `MUL_MAT` (`f16`, `q4_0`, `q8_0`) (CLOSED on SM8750 at `b39159cf6` Decode / `611627b0e` Prefill)**:
     - **Dynamic `m` + dual execution paths**: dynamic token count `m` (`max_m=512` W8A8 int8 HMX
       Prefill, `max_m=4` 6-worker private-ring HVX Decode GEMV), compiled via `backend="c"` +
       Qualcomm SDK `hexagon-clang`, all 15 exported kernels within the 8 MiB SM8750 VTCM budget.
     - **Verified SM8750 Decode results (`b39159cf6`, `workers=6`, `-b HTP0`, 16/16 clean, 0/0 NaN/Inf, max rel L2 `0.0198%`)**:
       - **15/16 shapes faster than native HTP** (median 7.873× faster than Stage 1C): up to
         **1.570×** (`Q8_0 4×4096×14336`), **1.469×** (`Q8_0 4×4096×4096`), **1.393×**
         (`F16 4×4096×4096`), **1.248×** (`Q4_0 4×4096×14336`); only `F16 1×4096×4096` tied at
         `0.976×`. (`F16 1/4×4096×14336` excluded as unsupported by native host `supports_op`.)
     - **Verified SM8750 W8A8 Prefill results (`611627b0e`, `workers=6`, `-b HTP0`, `FWHT=0`, 12/12 clean, 0/0 NaN/Inf, max rel L2 `0.7448%`)**:
       - **8/12 shapes faster than native HTP (`FWHT=0`)**, including **all `M=512` shapes**
         (`Q4_0 512×4096×4096` `0.5903 ms` **1.122×** / 29.10 TOPS, `Q4_0 512×14336×4096`
         `1.4932 ms` **1.105×** / 40.27 TOPS, `Q4_0 512×4096×14336` `2.4003 ms` **1.096×** /
         25.05 TOPS, `Q8_0 512×4096×4096` `0.6544 ms` **1.043×**, `Q8_0 512×4096×14336`
         `2.6437 ms` **1.024×**), plus `Q4_0 128×4096×14336` (**1.014×**) and
         `Q8_0 128×4096×4096` (**1.013×**); 7-group output epilogue matches native's 10
         packets/group-quad with zero vector stack spills.
   - **Agent-Native Hexagon IR Closure (post-Priority 2)**:
     - **Inline HMX IR** (`hxl.hmx_task` + `hxl.hmx.*` + generic `tirx_hexagon_hmx_push_fn`):
       breaks the black-box HMX C shim so arbitrary HMX kernels and fusions are authored in TIRx,
       checked by the host harness, and lowered to `-mhmx` inline assembly by `codegen_c.py`.
       Verified bit-exact on SM8750 silicon at `eb5aa9c36` (`10/10` pass): measured pure-VTCM HMX
       peaks of **`63.514 TOPS` (INT8)** and **`16.048 TFLOPS` (FP16)**, and static pre-quantized
       W8A8 matmul reaching **`55.77 TOPS` (`87.80%` peak) + `63.32 GB/s` DDR** on
       `512×14336×4096`. Extended at `e6e9c5b00` (`12/12` pass on SM8750, `0/0` vector spills
       across all `49` functions) to a 4-family drone perception suite: static W8A8 `Conv2d 3×3`
       hitting **`57.90 TOPS` (`91.16%` INT8 peak)** on `128×128×256→256`, `DepthwiseConv2d 3×3`
       (`193–219 GOPS`), `GridSample 2-D` (`1.55–1.58 GSamples/s`), and `Stereo CostVolume`
       (`0.83 ms` on `128×256×64, D=64`).
     - **Arbitrary-op & low-level control primitives**: multi-view VTCM arena aliasing
       (`hxl.vtcm_arena` / `VBuf.view_as` with alias-safe `__restrict__` and harness race checks),
       irregular 1D/2D DMA (`hxl.dma_1d`, `hxl.dma_2d`), `hxl.vscatter`/`scatter_release`/`l2fetch`,
       first-class loop controls (`hxl.serial(..., unroll=, pipeline=, outline=)`, `hxl.outlined`),
       and opt-in `allow_extern=True` escape hatches (`hxl.extern`, `hxl.inline_asm*`).
     - **Agent guardrails & ASM loop feedback**: static HVX `qf32`/`qf16` vs IEEE `sf`/`hf` format
       checker (`hvx_check.py`) and structured `hexagon-llvm-objdump` loop/stack/spill analyzer
       (`inspect_asm.py`).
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
