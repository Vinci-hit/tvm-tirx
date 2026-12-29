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

# Proven High-Performance Hexagon Operator Library (SM8750 Blueprints)

> **Mandatory maintenance rule**: Whenever a new operator is verified on SM8750
> (`qcom/sm8750`, HTP0, 6 HVX workers, 8 MiB VTCM) and meets performance parity or
> beats baseline, add its architectural blueprint, disassembly profile, and verified
> numbers here. Agents authoring new operators MUST inspect the closest blueprint
> below and reuse its proven VTCM, pipeline, and HVX/HMX idioms before designing from
> scratch.

---

## Quick Selector: Which Blueprint Should I Clone?

| New Operator Class | Closest Proven Blueprint | Core Pattern to Reuse |
| --- | --- | --- |
| Attention / GQA / block-sparse / multi-stage HMX + HVX online reduction | **Blueprint 1 (`FLASH_ATTN_EXT` Prefill)** | 3-stage shared stream, 64-bit `tile_flags` (`Vuw_vcl0_Vuw`), fused `O = D@O + P@V`, outlined `scan_mask`/`exp2` |
| Quantized Prefill GEMM / linear / MoE Prefill / MatMul + epilogue fusion | **Blueprint 2 (`MUL_MAT` W8A8 Prefill)** + **Blueprint 5 (Inline HMX IR)** | Dynamic `m`, `x_stages=2` VTCM arena reuse, split-superblock rescale with manual SWP + `pipeline=False`, `early_release=True`, L1D `da_l1` + `qf32` epilogue, `hxl.hmx_task` |
| Memory-bound Decode / GEMV / narrow batch (`m <= 4`) / quantized projection | **Blueprint 3 (`MUL_MAT` HVX Decode)** | 1 shared pre-splat (`V_vdelta_VV`) + 1 barrier, then 6-worker 0-barrier private DMA rings, scalarized IEEE f32 locals, `vrmpyacc` / `Wsf_vmpyacc_WsfVhfVhf` |
| Elementwise / RMSNorm / LayerNorm / Softmax / RoPE / FWHT / Transpose / Gather-Scatter | **Blueprint 4 (HVX Streaming & Data-Movement Library)** | Private-ring `hxl.stream` + `hi.row_blocks` + `hi.row_map` / `hi.row_reduce` / `vgather` / `vscatter` |
| Custom HMX fusion or irregular/ragged/MoE/Paged-KV ops | **Blueprint 5 (Inline HMX IR & Agent Primitives)** | `hxl.hmx_task` + `hxl.hmx.*`, `hxl.vtcm_arena` + `view_as`, `hxl.dma_1d` / `dma_2d`, opt-in `hxl.extern` / `inline_asm*` |

---

## Blueprint 1 — `FLASH_ATTN_EXT` Prefill (HMX + HVX Multi-Stage Fusion)

- **Source**: [../kernels/flash_attn.py](../kernels/flash_attn.py)
- **Verified commit**: `bd7d30f15` (R25, SM8750, `workers=6`, `-b HTP0`, `backend="c"`)
- **Verified SM8750 results (9/9 clean correctness, `bad_elements=0`)**:
  - **Random mask (vs native HTP)**: P1 `55.554 ms` (**1.14×**), P2 `7.415 ms` (**1.96×**), P3 `26.328 ms` (**2.07×**), P4 `bc=2048` `88.157 ms` (**1.22×**), P4 `bc=1024` `92.564 ms` (**1.16×**).
  - **Real `4096×4096` causal mask (vs native HTP)**: P1 `35.921 ms` (**1.26×**), P4 `bc=1024` `57.437 ms` (**1.05×**), P4 `bc=2048` `58.709 ms` (**1.02×**).
- **Disassembly & Stack Profile**:
  - `scan_mask` & `exp2` hot loops: **12–14 packets/iter**, zero vector stack spills.
  - Deepest worker stack chain: **6.0–6.9 KB** (isolated via `codegen_c.outline` / `hxl.outlined()`).
- **Key Architectural Recipes**:
  1. **Dynamic axes**: `nq`, `nkv`, `kv_head_rows` are runtime `PrimVar`s (3 dynamic `.o` kernels cover all P1–P4 shapes plus unaligned tails like `nb=511`).
  2. **Token-major GQA + inline mask prep**: Pack 32-row state, reuse `sp_tiles` in place, and fold `PREPARE_MASK` into `scan_mask`.
  3. **64-bit bitmask `tile_flags` (`Vuw_vcl0_Vuw`)**: Eliminates scalar VTCM `memuh` stalls on the HMX thread; block-level causal skipping + cross-head `kb_span` cache in shared VTCM.
  4. **Fused HMX output update**: `O = diag(alpha) @ O + P @ V` (originally `hmx_push_acc_masked`; for any new fused variant, author directly with `hxl.hmx_task` + `hxl.hmx.dot_hf(diag, out, 1)` + `dot_hf(P, V, nd)` + `store_hf(out)`).

---

## Blueprint 2 — `MUL_MAT` W8A8 Int8 HMX Prefill (`q4_0`, `q8_0`)

- **Source**: [../kernels/matmul.py](../kernels/matmul.py) (`w8a8_layout`, `make_w8a8_kernel`) + [../lite/idioms.py](../lite/idioms.py) (`w8a8_quantize_act_quad`, `w8a8_rescale_weight_range`, `w8a8_rows_from_tiles`)
- **Verified commit**: `611627b0e` (Stage 1F, SM8750, `workers=6`, `-b HTP0`, `backend="c"`, `FWHT=0`)
- **Verified SM8750 results (12/12 clean, 0/0 CPU/HTP NaN/Inf, max rel L2 `0.7448% < 1.5%`)**:
  - **8/12 shapes faster than native HTP (`FWHT=0`)**, **all `M=512` shapes winning**:
    - `Q4_0 512×4096×4096`: `0.5903 ms` vs `0.6621 ms` (**1.122×**, **29.10 TOPS**)
    - `Q4_0 512×14336×4096`: `1.4932 ms` vs `1.6497 ms` (**1.105×**, **40.27 TOPS**)
    - `Q4_0 512×4096×14336`: `2.4003 ms` vs `2.6304 ms` (**1.096×**, **25.05 TOPS**)
    - `Q4_0 128×4096×14336`: `1.0113 ms` vs `1.0256 ms` (**1.014×**, **14.86 TOPS**)
    - `Q8_0 512×4096×4096`: `0.6544 ms` vs `0.6828 ms` (**1.043×**, **26.25 TOPS**)
    - `Q8_0 128×4096×4096`: `0.4030 ms` vs `0.4084 ms` (**1.013×**, **10.66 TOPS**)
    - `Q8_0 512×4096×14336`: `2.6437 ms` vs `2.7080 ms` (**1.024×**, **22.75 TOPS**; **>1.6× vs native `FWHT=1`**)
- **Disassembly & VTCM Profile (`Q4_0 / Q8_0 4096×14336`, `m_block=256, nc=2, x_stages=2`)**:
  - VTCM: `7,270,400 B` (`Q4_0`) / `8,187,904 B` (`Q8_0`), both double-buffered inside 8 MiB via `w_i8` activation-staging reuse.
  - Weight rescale hot loops (manual `v_m_next` SWP + `pipeline=False, unroll=False`): **27 pkts/iter** (`Q4_0`), **24–26 pkts/iter** (`Q8_0`).
  - Activation quantize Pass 1 / Pass 2 (`unroll=False`): **5 / 12 pkts/K-tile**, `0/0` stack `vmem`.
  - 7-group output epilogue (`row_parallel` + L1D `da_l1` + `qf32` chain): **10 pkts/group-quad**, **0 vector stack spills/reloads**.
- **Key Architectural Recipes**:
  1. **3-way split-superblock weight rescaling (`w_part`, 1,792 B, 0 extra barriers)**: Balances 2 remainder superblocks across all 6 workers (`149–150` tiles/worker vs `192`).
  2. **`early_release=True` in `hxl.stream`**: Pops output DDR stores at `BARRIER_1` (`k == last`), completely hiding `Y[i-2]` writes under `rescale(i)`.
  3. **VTCM scratchpad reuse**: Stages up to 4 activation K-groups inside `w_i8` before weight rescaling begins (for new kernels, express cleanly via `buf.view_as(...)`).
  4. **L1D scale staging + `qf32` accumulation**: Stage `da_l1 = hxl.local((n_groups, 32), "int32")` once outside the `nc` loop, accumulate in `qf32`, convert once via `hi.from_qf32`.

---

## Blueprint 3 — `MUL_MAT` HVX Decode GEMV (`q4_0`, `q8_0`, `f16`)

- **Source**: [../kernels/matmul.py](../kernels/matmul.py) (`decode_layout`, `make_decode_kernel`)
- **Verified commit**: `b39159cf6` (Stage 1D, SM8750, `workers=6`, `-b HTP0`, `backend="c"`)
- **Verified SM8750 results (16/16 clean, 0/0 CPU/HTP NaN/Inf, max rel L2 `0.0198% < 0.5%`)**:
  - **15/16 shapes faster than native HTP** (median **7.873×** faster than Stage 1C):
    - `Q8_0 4×4096×14336`: **1.570×** vs native
    - `Q8_0 4×4096×4096`: **1.469×** vs native
    - `F16 4×4096×4096`: **1.393×** vs native
    - `Q4_0 4×4096×14336`: **1.248×** vs native
    - Only `F16 1×4096×4096` tied at `0.976×`. (`F16 1/4×4096×14336` excluded as unsupported by native host `supports_op`.)
- **Key Architectural Recipes**:
  1. **Zero-barrier hot loop**: One shared activation staging + `Q6_V_vdelta_VV` pre-splat + 1 barrier, then 6 workers slice output columns and run **independent private DMA rings** (`n_prefetch` deep) with **zero barriers** inside the compute loop.
  2. **Scalarized IEEE f32 accumulators**: Constant-indexed `hxl.local` accumulators compile to SSA `HVX_Vector acc0, ...` registers (no `HVX_Vector acc[]` stack array, no `qf32` conversion spills).
  3. **v79 dot/FMA instructions**: `Q6_Vw_vrmpyacc_VwVbVb` + `Q6_V_valign_VVR` + `Q6_Vsf_vmpy_VsfVsf` for `q4_0`/`q8_0`; `Q6_Wsf_vmpyacc_WsfVhfVhf` for `f16`; register-resident `m == 1` fast branch.

---

## Blueprint 4 — HVX Streaming, Norm, Softmax, RoPE, FWHT & Data-Movement Kernels

All verified cleanly in the host harness (exact numerics + race check + `0xFF` poison check) and ready as modular starting points (upgrade static axes to dynamic `PrimVar`s and export via `backend="c"` when deploying on SM8750):

| Module | Operator Family | Reusable Patterns / Idioms Demonstrated |
| --- | --- | --- |
| [../kernels/elementwise.py](../kernels/elementwise.py) | Unary/binary elementwise (`add`, `mul`, `silu`, `gelu`, `sigmoid`, `tanh`, `clamp`, ...) | Canonical private-ring `hxl.stream` + `hi.row_blocks` + `hi.row_map` |
| [../kernels/norm.py](../kernels/norm.py) | `rms_norm`, `layer_norm`, fused `add + norm + glu` | 2-pass row reduction (`hi.row_reduce` with `hi.mac_qf32` + `hi.rsqrt_f32`) |
| [../kernels/softmax.py](../kernels/softmax.py) | `softmax` (masked, scaled) | 3-pass max/exp/div row streaming (`hi.reduce_max_f32`, `hi.exp_f32`) |
| [../kernels/rope.py](../kernels/rope.py) | `rope` (NEOX & normal, f32/f16) | `hi.deinterleave_f32` / `hi.interleave_f32` / `hi.rotate_f32` / `hi.sincos_f32` |
| [../kernels/hadamard.py](../kernels/hadamard.py) | `hadamard` (FWHT) | `hi.fwht32_pair` + multi-level in-place VTCM butterfly (`W_vshuff_VVR`) |
| [../kernels/reduce.py](../kernels/reduce.py), [../kernels/cumsum.py](../kernels/cumsum.py) | `sum`, `mean`, `argmax`, `cumsum` | `hi.reduce_argmax_f32`, `hi.prefix_sum_f32` |
| [../kernels/cpy.py](../kernels/cpy.py), [../kernels/concat.py](../kernels/concat.py), [../kernels/get_rows.py](../kernels/get_rows.py), [../kernels/set_rows.py](../kernels/set_rows.py) | Transpose, quantize/dequantize (`q4_0`/`q8_0`), indexed row gather/scatter | `buf.vgather` + `hxl.scatter_release`, `hi.q4_0_block_from_f32`, pure-DMA window copies |

---

## Blueprint 5 — Inline HMX IR & Custom/Irregular Primitives (`894dd1ea3`)

- **Reference implementations**:
  - [../../../../tests/python/backend/hexagon/codegen/test_inline_hmx.py](../../../../tests/python/backend/hexagon/codegen/test_inline_hmx.py): FP16 matmul, fused in-place `O = D @ O + A @ W`, and paired 64-col + odd 32-col W8A8 int8 matmul authored purely with `with hxl.hmx_task():` + `hxl.hmx.*` (zero C shim changes, full harness race+numeric verification, `-mhmx` C codegen).
  - [../../../../tests/python/backend/hexagon/codegen/test_agent_primitives.py](../../../../tests/python/backend/hexagon/codegen/test_agent_primitives.py): Multi-view `hxl.vtcm_arena` + `view_as` (alias-safe `__restrict__` + cross-view race checks), `hxl.dma_1d` / `hxl.dma_2d`, `hxl.vscatter` + `hxl.scatter_release`, `hxl.l2fetch`, `hxl.serial(..., unroll=, pipeline=, outline=)`, `hxl.outlined()`, and opt-in `allow_extern=True` (`hxl.extern`, `hxl.inline_asm`, `hxl.inline_asm_expr`).
- **Status**: Verified on host harness + Qualcomm SDK Clang 21.0.04 v79 (`b09ad098b`: Runtime shim 20/20, Inline HMX 5/5, Agent primitives 5/5, HVX checker & `inspect_asm` 5/5, C codegen 13/13; `inspect_asm` CLI confirmed `0 B` stack frames and `17 / 13 / 42` decoded HMX ops across `inline_fp16` / `inline_fused` / `inline_w8a8`). Once a new fused operator (e.g. `MUL_MAT + SiLU/SwiGLU`) is benchmarked on SM8750, promote it to its own numbered Blueprint above.
