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
| Narrow-row Gated RMSNorm (`RMS_NORM_MUL_GLU`, F32 input + F16 gate, F32/F16 out) | **Blueprint 6 (Batched F32 Gated RMS + Full-Half LUT)** | 8-row batching, 4-row shared vectorized `rsqrt`, 256 KiB full binary16 bit-pattern SiLU LUT (`Wuw_vunpack_Vuh` + `vgather` + `scatter_release`), late FP16 narrowing |
| Drop-in HMX W8A8 `W_DEQ` / `O_PROC` (`IQ4_NL`, `Q5_0`, `Q8_0`; SwiGLU / down+ADD / QKVZ) | **Blueprint 7 (HMX W8A8 Drop-In `W_DEQ` & 2-Pass VTCM `O_PROC`)** | `Vb_vlut32_VbVbR_nomatch` doubled 16-entry LUT, `Q5_0` 0-spill high-bit merge, 2-pass worker-private `Y` reuse for SwiGLU (eliminates helper calls & indirect store) |
| Online block Hadamard rotation (`H64`/`H128`) fused into activation quantization | **Blueprint 8 (In-Place VTCM `H64`/`H128` Rotation in `A_QUANT`)** | Interleaved `[0,32,1,33,...]` FP16 pair layout + `W_vshuff_VVR` fused butterfly, fold `1/sqrt(b)` into scale, clamp + non-interleaving `Vb_vpacke_VhVh`, zero extra DMA/VTCM |
| Causal depthwise temporal conv + SiLU + per-head Q/K RMSNorm (SSM/GDN prefill) | **Blueprint 9 (Fused 4-Tap SSM Conv + SiLU + Per-Head Q/K Norm)** | Balanced `qf32` 4-tap tree (no FMA), dual-sign SiLU LUT with 8 independent gather slots, 64-token `view_as` double-buffered arena, tail re-DMA for exact `StateOut` |
| Flat packed quantized embedding gather (`Q5_0 GET_ROWS`, residency reduction) | **Blueprint 10 (Flat `Q5_0 GET_ROWS` on HTP0)** | `vdelta` `qh` broadcast + dual-page `vlut16`/`vlut16or` exact half `q-16`, direct `Wsf_vmpy_VhfVhf` to F32, +128 B raw tail guard |
| Offline static pre-quantized W8A8 matmul (`u8 x s8 -> u8`) / pure-VTCM HMX peak microbenchmarks (vision/drone/ViT) | **Blueprint 11 (Static W8A8 HMX & Pure-VTCM Peaks)** | Pure inline HMX IR (`hxl.hmx_task` + `dot_w8a8_64c` + single-byte `cvt_store_u8` via banks 0/2, `retain_acc=0`), 1-worker double-buffered `hxl.stream`, zero HVX overhead |
| Static W8A8 `Conv2d 3x3` (drone perception / vision backbones, high arithmetic intensity) | **Blueprint 12 (Static W8A8 `Conv2d 3x3`: HVX Shift + Inline HMX)** | 6-worker HVX `3x V_valign_VVR` horizontal zero-padded shift + vertical-direct 3-row Inline HMX `dot_w8a8_64c` + `cvt_store_u8`, shared depth-3 stream, zero DDR im2col |
| Drone / embedded vision HVX ops (`DepthwiseConv2d 3x3`, `GridSample 2-D`, `Stereo CostVolume`) | **Blueprint 13 (Drone Perception HVX Suite)** | `Ww_vaddacc_WwVhVh` + `Vh_vsat_VwVw` + non-unrolled `kh` (DWConv); VTCM-pinned feature map + `vgather`/`scatter_release` (GridSample); outlined staging + `Vw_vrmpyacc_VwVbVb` (Stereo) |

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
- **Status**: **SM8750 silicon-verified** (`eb5aa9c36`: `10/10` correctness pass across pure-VTCM INT8/FP16 HMX peak benchmarks and 6 static W8A8 matmul shapes; see **Blueprint 11** below), plus host harness + Qualcomm SDK Clang 21.0.04 v79 gates (`b09ad098b`: Runtime shim 20/20, Inline HMX 5/5, Agent primitives 5/5, HVX checker & `inspect_asm` 5/5, C codegen 13/13; `inspect_asm` CLI confirmed `0 B` stack frames and `17 / 13 / 42` decoded HMX ops across `inline_fp16` / `inline_fused` / `inline_w8a8`).

---

## Blueprint 6 — Narrow-Row Gated RMSNorm (`RMS_NORM_MUL_GLU`, F32 Reduction + Full-Half Bit-Pattern SiLU LUT)

- **Target / ABI**: `ggml-hexagon` `RMS_NORM_MUL_GLU` on SM8750 (`workers=6`, `backend="c"`), narrow-row `ne=[128, 16, 512, 1]`, repeated `W=[128]`, supporting dense and strided GDN-view byte strides (`X: 4:512:8192:4194304`, `Z: 2:256:16384:8388608`), outputting F32 or F16.
- **Verified SM8750 results (3-round interleaved DSP means, `stock -> TIRx`, `118/118` FP64 gate pass)**:
  - **GDN-view**: F32 **`821.875 -> 188.361 us` (`4.363x`)**; F16 **`237.680 -> 158.889 us` (`1.496x`)**.
  - **Dense**: F32 **`837.500 -> 203.333 us` (`4.119x`)**; F16 **`244.042 -> 170.528 us` (`1.431x`)**.
  - **Strided**: F32 **`831.639 -> 210.278 us` (`3.955x`)**; F16 **`251.361 -> 186.306 us` (`1.349x`)**.
  - **Accuracy**: F32 `maxAbs = 5.795e-6`, `maxRel = 3.319e-7`; F16 worst `1 ULP` vs direct FP64-to-binary16 RNE and **`3,009,364 / 3,009,364` subnormals preserved** (vs stock F16 `4,911 ULP` and `1,273 / 2,992` subnormals on round 1 — stock F16 is not a same-accuracy baseline). Release-host single-op F32 drop-in check: `821.625 -> 189.000 us` (`4.347x`, single-op).
  - **Full-model 12-prompt Prefill** (`op1_only` merged into stock v79, 3 quantization tiers, zero CPU splits, `106,530` identical Decode signatures): confirmed **`4.415–4.434x`** (`M1` F32) and **`1.482–1.499x`** (`M2` F16) gated RMS speedups with zero collateral slowdown, allowing pure-F32 `M1` to beat stock F16 `M2` across all 3 rounds (`-670..-688 ms` vs. stock `M1`; see `PM-022`).
- **Disassembly & VTCM Profile**:
  - F32 / F16 main loops: `360 / 344` packets per 8 rows (`L/S = 9/3`, `12/0`), tail `80 / 78` packets/row (`L/S = 3/0`, `5/0`), frames `7,168 / 6,656 B`, zero calls in hot loops (replaces per-row SiLU math with LUT gather).
  - Incremental VTCM: **`286,720 B`** (`262,144 B` shared 65,536-entry full binary16 SiLU LUT + `6 x 8-slot` private gather scratch `24,576 B`, plus `<= 127 B` alignment), zero new cross-worker barriers.
- **Key Architectural Recipes**:
  1. **8-row batching + 4-row shared `rsqrt`**: Reduce each F32 row with `W_vshuff_VVR` + rotate, pack four row sums into one vectorized `rsqrt` (`0x5F3759DF` + 3 Newton steps), and reuse `W` across all 8 rows (tail rows reuse slot 0). Do **not** shrink batch size to chase `0/0` spills (see `PM-016`).
  2. **Full binary16 bit-pattern SiLU LUT without narrowing `X`**: DMA the `256 KiB` LUT once per op, index directly by raw 16-bit half bits of `Z` (`Wuw_vunpack_Vuh -> <<2 -> vgather`), and always call `scatter_release` after dependent gather loads.
  3. **Late F16 narrowing**: Keep multiplication in F32 and narrow only at the final write (`Vqf32_vmpy_VsfVsf -> W_vcombine_VV -> Vhf_equals_Wqf32 -> Vh_vdeal_Vh`); wrap outer loop in `hxl.serial(..., unroll=False, pipeline=False)` with static 8-row unrolling inside.
- **Scope & Non-Claims**: Best for narrow-row, repeated-weight gated norms where `256 KiB` LUT DMA amortizes across many rows; unsupported widths (e.g. `ne0=192`) fall back bit-identically to stock.

---

## Blueprint 7 — HMX W8A8 Drop-In `W_DEQ` & 2-Pass VTCM `O_PROC` (`IQ4_NL`, `Q5_0`, `Q8_0`)

- **Target / ABI**: Drop-in replacement of HVX weight rescale (`W_DEQ`) and output epilogue (`O_PROC`: plain, residual `+ADD`, and fused `SwiGLU`) under the existing `hmx-w8a8` tile ABI on SM8750 (`workers=6`, `backend="c"`).
- **Verified SM8750 results (3-round interleaved DSP medians, `stock -> TIRx`, `87/87` bit-exact vs stock across `74,668,032` F32 elements including `M=301` tails and `256x` SwiGLU stress; `maxAbs = RMSE = 0`)**:
  - **SwiGLU `(512, 2048, 6144)`**: `IQ4_NL` **`1473 -> 1281 us` (`1.150x`)**; `Q5_0` **`1463 -> 1270 us` (`1.152x`)**; `Q8_0` **`1431 -> 1248 us` (`1.147x`)**.
  - **`down+ADD` `(512, 6144, 2048)`**: `IQ4_NL` **`571 -> 542 us` (`1.054x`)**; `Q5_0` **`567 -> 533 us` (`1.064x`)**; `Q8_0` `554 -> 543 us` (`1.020x`).
  - **`QKVZ` `(512, 2048, 8192)`**: `IQ4_NL` **`611 -> 556 us` (`1.099x`)**; `Q5_0` **`596 -> 557 us` (`1.070x`)**; `Q8_0` `630 -> 625 us` (`1.008x`).
  - **`out` `(512, 2048, 2048)`**: `IQ4_NL` `250 -> 244 us` (`1.025x`); `Q5_0` `252 -> 249 us` (`1.012x`); `Q8_0` `249 -> 250 us` (`0.996x`, no stable gain).
- **Disassembly & VTCM Profile**:
  - `W_DEQ`: `IQ4_NL` 2K/tail `36 -> 34` pkts (`0/0` L/S), split `33 -> 33` (`1/0 -> 0/0`); `Q5_0` 2K/tail `33 -> 37` / `31 -> 37`, 2K L/S **`2/0 -> 0/0`**, frame **`640 -> 0 B`**; `Q8_0` `24` pkts unchanged.
  - `O_PROC`: plain `21/24 -> 17` pkts; residual `39` pkts (3 groups + ADD fused); GLU `103` (gate/SiLU) + `23` (up/mul) pkts per `4 x 32` quad, **`0/0` hot-loop vector L/S**, eliminating 2 stock GLU helper calls and 1 indirect store.
  - **Zero extra VTCM, DDR traffic, or barriers** (preserves stock ping-pong buffers and `W_DEQ(i) || HMX(i-1)` / `O_PROC(i-1)` schedule).
- **Key Architectural Recipes**:
  1. **Doubled `vlut32` for `IQ4_NL` & bit-exact `Q5_0` high-bit merge**: Duplicate the 16-entry `IQ4_NL` table into both halves of `Vb_vlut32_VbVbR_nomatch` (`Vub_vlsr` for high nibble); for `Q5_0`, reuse `qh` with `0x80` sign predicate and preserve exact `(a*m + 64 - hi_bit) >> 7` saturation order.
  2. **2-pass worker-private `Y` reuse for SwiGLU**: Write 4 rows of `gate/SiLU` into the existing worker-private VTCM `Y` slice on pass 1, then decode `up`, read `Y`, multiply, and overwrite in place on pass 2 before UDMA drains (shares `DW` across 4 rows; do not split into paired half-groups, see `PM-016`).
  3. **Bit-exact SiLU & loop control**: Accumulate 3 groups in `qf32`, add residual before converting to IEEE; implement SiLU with `Vw_equals_Vsf` trunc-to-zero, `hi.inverse_f32`, and strict `+/-87` clamps; use `unroll=False, pipeline=False` and NT stores only on aligned plain/residual paths.
- **Scope & Non-Claims**: Isolated-op results (not full-model Prefill measurements); applies only under the matching `hmx-w8a8` tile ABI, group count, and `FWHT=0` fast path.

---

## Blueprint 8 — In-Place VTCM Online Hadamard Rotation (`H64`/`H128`) Fused into `A_QUANT`

- **Target / ABI**: Raw-pointer leaf kernels embedded directly inside `hmx-w8a8` Prefill (`M=512 Q8_0`) and HVX Decode (`M=1 IQ4_NL` / `Q5_0`) activation quantization on SM8750 (`N=2048, K=2048/6144`, `workers=6`, `backend="c"`).
- **Verified SM8750 results (`48/48` routing + numeric gates clean, `0` NaN/Inf; host F32 butterfly `maxAbs = 1.001e-5`)**:
  - **Prefill `M=512 Q8_0` (`stock H32 -> TIRx H64`, DSP means)**: `78x` single-channel spike `K=2048`: `351.67 -> 332.53 us` (`1.058x`), `K=6144`: `809.33 -> 778.85 us` (`1.039x`); Gaussian `K=2048`: `354.25 -> 328.86 us` (`1.077x`), `K=6144`: `812.61 -> 778.88 us` (`1.043x`). Unrotated `FWHT=0` remains faster (`242.75 / 543.57` spike, `245.94 / 540.10` Gaussian).
  - **Prefill `78x` spike `K=6144` SQNR**: `22.68 dB` (`FWHT=0`) -> `33.75 dB` (native `H32`) -> **`35.89 dB` (`H64`, `+13.21 dB`, `maxAbs 0.53117 -> 0.12206`)** / **`36.69 dB` (`H128`, `+14.01 dB`)**; Gaussian unchanged (`37.38 -> 37.36 dB`).
  - **Decode `M=1` (`unrotated stock -> TIRx H64`, DSP means)**: `IQ4_NL` spike `55.98 -> 56.26 us`, `134.01 -> 134.63 us`; `Q5_0` spike `70.06 -> 68.71 us`, `173.27 -> 172.94 us` (**every `H64` Decode per-round delta `< 3 us`**, completely hidden under DDR weight bandwidth; note native `FWHT=1` skips Decode rotation).
- **Disassembly & VTCM Profile**:
  - Prefill `H64` / `H128`: 4 rotation loops `[28,27,27,28]` / `[30,30,29,29]` pkts per 128 lanes, pack `27` pkts/iter, **`0 B` frame, `0/0` vector stack L/S**.
  - Decode `H64` / `H128`: `159 / 161` pkts per 128 lanes, `64 B` scalar frame, `4` scalar stack loads, **`0/0` vector L/S**, zero leaf calls.
  - **Zero extra VTCM, DMA, barriers, or `L2FETCH`**: identical total VTCM to stock (`Q8 3.43/7.82 MB`, `IQ4 3.64/5.55 MB`, `Q5 4.82/7.32 MB`).
- **Key Architectural Recipes**:
  1. **Interleaved FP16 pair butterfly**: Hold two FP16 vectors in `[0, 32, 1, 33, ...]` order and use `W_vshuff_VVR` to fuse pair swap with the next butterfly stage (`H64` = 6 half add/sub stages + 7 pair shuffles).
  2. **Safe in-place VTCM prefix overwrite**: Read all 128 F32 lanes into registers first, write compact rotated FP16 into the safe prefix of the same VTCM buffer, then quantize/pack in pass 2.
  3. **Scale folding & ABI-safe packing**: Fold `1/sqrt(b)` into `amax / (127 * sqrt(b))`, compute `trunc(x * inv + 128.5)`, clamp `[1, 255]`, and pack with **non-interleaving `Vb_vpacke_VhVh`** (never `Vub_vsat_VhVh`, see `PM-017`). In Decode, merge 4 max groups via `vdeal`/`vshuff`, share **one** vectorized reciprocal, and pack Q8 scale/codes via `vror`/`vdelta`.
- **Scope & Non-Claims**: Requires offline matching normalized block rotation on weights `W`, half finite-range guard `|x| <= 511`, and proven read-before-overwrite non-aliasing; synthetic spike/Gaussian results do not replace full-model calibration/KL verification.

---

## Blueprint 9 — Fused 4-Tap Causal SSM Conv + SiLU + Per-Head Q/K RMSNorm (`B3b` Prefill)

- **Target / ABI**: `tok-prefill+l2norm` (`SSM_CONV` prefill fusion) for hybrid SSM/GDN layers on SM8750 (`workers=6`, `backend="c"`): dynamic `m >= 3`, strided FP16 `X[m, 8192]` reading only `[0, 6144)`, `Q/K[m, 16x128]`, `Y[m, 6144]` writing `[4096, 6144)`, F32 `W[6144, 4]`, `State[6144, 3]`.
- **Verified SM8750 results (3-round interleaved DSP means, 72 samples/arm, `17/17` gates clean)**:
  - **13/13 shapes faster than hand-written stock `B3b`**: `m=64` `108.68 -> 98.74 us` (`1.101x`), `m=183` `251.14 -> 185.64 us` (`1.353x`), `m=301` `390.08 -> 277.61 us` (`1.405x`), `m=482` `603.51 -> 406.86 us` (`1.483x`), **`m=512` `640.22 -> 428.93 us` (`1.493x`)**.
  - **Accuracy**: `V/Q/K` **bit-exact vs stock** (`maxAbs` vs FP64 `0.02046 / 0.000880 / 0.000805`); `StateOut` **bit-exact vs independent FP64 F32 reference** including `m=3` (eliminating a `6,143`-element stock bug) and stateful `301 -> 211` continuation.
- **Disassembly & VTCM Profile**:
  - VTCM cut by **57.4%**: **`1,529,856 B`** vs stock `3,590,400 B` (`32 KiB` LUT + private gather slots per worker; 64-token double-buffered `view_as` arena shared across Q/K/V and 2/3-head shards).
  - Hot loops: 4-tap conv `7` pkts/iter; SiLU main **`49` pkts / 8 vectors** (vs stock `54` / 2 vectors), tail `20`; 4-head / 1-head RMS `83 / 61` pkts.
  - **Zero vector stack spills across all 48 functions in the object (`0/0` L/S)**; worker/body scalar frames `72 / 176 B` (vs stock norm `1,024 B` frame with `3/0, 9/0, 2/0` L/S).
- **Key Architectural Recipes**:
  1. **Balanced `qf32` 4-tap tree + 8-slot dual-sign SiLU LUT**: Accumulate 4 taps via `Wqf32_vmpy_VhfVhf` + balanced `qf32` tree + `Vhf_equals_Wqf32` (no FMA) with 3 fixed-index history vectors; build a dual-sign SiLU LUT matching stock exp/reciprocal math and issue 8 independent gather slots per main iteration.
  2. **Bit-exact QFloat pair tie rounding**: Clone the raw QFloat via `hi.let(V_equals_V(q))` before `W_vcombine_VV -> Vhf_equals_Wqf32 -> Vh_vdeal_Vh` (see `PM-020`), and outline the main epilogue with `hxl.serial(..., pipeline=False, unroll=False, outline=True)`.
  3. **Balanced head rotation & explicit tail re-DMA**: Rotate `3/3/3/3/2/2` head shards per section so every worker processes 8 heads total; always re-DMA the final 3 active rows of `X` and `scatter_release` before writing `StateOut` so `m < 4` tails never depend on pipelined tail registers.
- **Scope & Non-Claims**: Weighted `718.600 -> 485.032 ms` (`-32.50%`) across 1,224 archived calls is an isolated-op extrapolation (`m=301` weight 0), not a full-model measurement; active-row `L2FETCH` was enabled in release without an isolated on/off A/B. Full-model integration (`PM-022`) confirmed `1,224/1,224` in-place hits with zero fallback, yet `m=512` ran `639.2–640.8 us` vs. stock `632.6–633.2 us` under cold-DDR/SLC thrashing (same ELF ran `456–481 us` isolated); do not assume isolated `-32.5%` transfers without full-model verification.

---

## Blueprint 10 — Flat Packed `Q5_0 GET_ROWS` on HTP0 (Residency Blueprint)

- **Target / ABI**: Flat packed vocabulary gather on SM8750 (`W[2048, 248320]`, `64 x 22 = 1,408 B/row`, I32 IDs, F32 output `[m, 2048]`, `workers=6`, `backend="c"`).
- **Verified SM8750 results (`21/21` direct + `7/7` natural scheduler placement with zero CPU fallback, `maxAbs = relL2 = 0`)**:
  - DSP medians (`stock warm single-thread CPU -> TIRx DSP`): `m=1` `0.365 -> 17–18 us`, `m=4` `1.406 -> 17 us`, `m=16` `5.625 -> 24 us`, `m=64` `22.422 -> 43 us`, `m=512` `184.531 -> 219.50 us` (`1.190x` slower DSP; HTP wall `346.20 us`).
  - **Value proposition**: Eliminates `token_embd=Q5_0` CPU fallback splits while reducing embedding payload from `515.31 MiB` (`Q8_0`) to **`333.44 MiB` (`-181.88 MiB`)**; **not** a micro-latency win over warm CPU lookup.
- **Disassembly & VTCM Profile**:
  - `14` packets per 32-element `Q5_0` block, `0/0` vector L/S in the hot loop (outer worker still spills).
  - Total VTCM: `464,384 B` (`2,048 B` shared IDs via `hi.copy_shared` + `6 x 2` private slots of `5,760 B` raw + `32,768 B` output, including `+128 B` tail guard on raw slots for safe `vmemu`).
- **Key Architectural Recipes**:
  1. **Dual-page `vlut16`/`vlut16or` + direct F32 product**: Unpack nibbles with `vror` + mask/shift + `vmux`/`vlalign`, broadcast `qh` via `vdelta`, attach bit 5 via mask/`vandor`, decode exact half `q-16` with `vlut16` + `vlut16or`, and compute `Wsf_vmpy_VhfVhf` directly to F32 (never round an intermediate FP16 product).
  2. **Clean streaming & guards**: Split output rows across 6 workers (`hi.split`), stream full rows via `hxl.stream` (`pipeline=False, unroll=False`, no explicit `L2FETCH`), and validate ID bounds (`m <= 512`, `cols <= 8192`) in the caller.
- **Scope & Non-Claims**: Payload reduction (`-181.88 MiB`) is weight table size, not measured process RSS; tied `MATMUL` requiring repacked weights cannot share the flat table directly.

---

## Blueprint 11 — Static Pre-Quantized W8A8 HMX MatMul & Pure-VTCM HMX Peak Benchmarks (`6ce914c45` / `e9b4ae035`)

- **Source**: [../kernels/static_w8a8.py](../kernels/static_w8a8.py) + [../../../../tests/python/backend/hexagon/codegen/test_static_w8a8.py](../../../../tests/python/backend/hexagon/codegen/test_static_w8a8.py)
- **Verified commits**: `eb5aa9c36` (pure-VTCM peaks), `6ce914c45` (direct 1-worker Roofline `G1/G2/G4/G5/G6`), `e9b4ae035` (6-worker A-resident Split-K `G3`) on SM8750 HTP0, `backend="c"`, Inline HMX IR (`hxl.hmx_task` + `tirx_hexagon_hmx_push_fn`)
- **Verified SM8750 Silicon HMX Ceilings (pure-VTCM delta `r64 - r1` / `r32 - r1`, 3-round medians, DSP qtimer)**:
  - **INT8 W8A8 HMX Peak**: **`63.514 TOPS`** (`512x512x2048`, 63 delta reps = `67.6457 GOPS`, DSP delta `1.065050 ms`, Host delta `1.065688 ms`; `0 / 262,144` byte mismatches vs CPU `int64` reference, `r1 == r64` bit-exact).
  - **FP16 HMX Peak**: **`16.048 TFLOPS`** (`512x512x1024`, 31 delta reps = `16.6430 GFLOP`, DSP delta `1.037100 ms`, Host delta `1.037284 ms`; CPU/HTP NaN/Inf `0/0`, `max_abs = 0.01453`, `rel_L2 = 2.09e-4`, `r1 == r32` bit-exact across `524,288 B`).
  - Ratio `63.514 / 16.048 = 3.958x` matches the architectural `4.0x` INT8 vs FP16 MAC ratio.
- **Verified SM8750 Static Pre-Quantized W8A8 MatMul (`u8 x s8 -> u8`, 3-round medians, `0` byte mismatches across all `13,369,344` elements incl. `0`/`255` saturation; Roofline = `min(63.514 TOPS, 63.5 GB/s * AI)`)**:
  - `512x14336x4096` (`direct, 1w, nc=16, depth=2`, `6.62 MiB`): DSP **`1.096 ms`** / Host `1.104 ms` -> **`54.85 TOPS` (`98.07%` Roofline)**, `62.28 GB/s` DDR.
  - `512x4096x4096` (`direct, 1w, nc=8, depth=3`, `5.41 MiB`): DSP **`0.335 ms`** / Host `0.337 ms` -> **`51.33 TOPS` (`98.82%` Roofline)**, `62.75 GB/s` DDR (`1.046x` DSP / `1.063x` Host vs `eb5aa9c36`).
  - `128x4096x4096` (`direct, 1w, nc=16, depth=3`, `6.72 MiB`): DSP **`0.268 ms`** / Host `0.269 ms` -> **`16.04 TOPS` (`105.04%` of `63.5 GB/s` model)**, `66.70 GB/s` logical (`1.060x` / `1.084x`).
  - `512x2048x2048` (`direct, 1w, nc=8, depth=3`, `2.90 MiB`): DSP **`0.098 ms`** / Host `0.099 ms` -> **`43.69 TOPS` (`101.05%` of `63.5 GB/s` model)**, `64.16 GB/s` logical (**`1.248x` DSP / `1.338x` Host**).
  - `256x1024x1024` (`direct, 1w, nc=8, depth=3, chunks=4`, `1.20 MiB`): DSP **`0.0259 ms`** / Host `0.0262 ms` -> **`20.70 TOPS` (`96.00%` Roofline)**, `60.96 GB/s` DDR (**`1.704x` DSP / `2.075x` Host** vs `eb5aa9c36`).
  - `512x4096x14336` (`A-resident Split-K 4x3584, 6w, nc=2, depth=2`, `7.92 MiB`): DSP **`1.562 ms`** / Host `1.574 ms` -> **`38.51 TOPS` (`68.77%` Roofline)**, `43.67 GB/s` min DDR (**`1.371x` faster** than `eb5aa9c36` `blocks=2` `2.141 ms`).
- **Disassembly & Key Architectural Recipes**:
  - All FFI entries, outlined HVX fold helpers (`0 B` frames), and HMX helpers (`8–48 B` frames) have **`0/0` vector stack spills**.
  - **Zero-bubble direct ring (`workers=1`, `96–105%` Roofline across `26 us – 1.1 ms`)**: Load all bias banks `B` once into VTCM, issue `B + A + W[0..depth-1]` back-to-back with zero blocking `dma_flush` or dummy DMAs, and use `depth=3` on small/medium GEMMs.
  - **A-resident 6-worker Split-K (`k_splits >= 2`, `PM-025`/`PM-026`)**: When `A` fits in VTCM but `A + 2*W` exceeds 8 MiB, keep `A` resident (1 pass of `W`), preload 4 constant extraction bias banks (`sh=24/16/8/0`, `ib=1<<27`) once outside the row loop, finish all 4 primary `cvt_store_u8` reads (ending with `retain_acc=0` to pop primary -> secondary) before secondary, and fold 4-byte partials via `Wuh_vunpack_Vub` / `Wh_vunpackoor_WhVb` / `Wuw_vunpack_Vuh` / `Ww_vunpackoor_WwVh` across 6 HVX workers in parallel with HMX and UDMA.
- **Scope & Non-Claims**: Static `u8 x s8 -> u8` assumes offline-quantized/packed HMX tiles and per-channel `(shift, bias)` banks (as in vision/drone static quantization); comparisons against dynamic `llama.cpp` `Q8_0`/`Q4_0` Prefill (`2.03x` on `512x4096x4096`, `1.63x` on `512x14336x4096`, `2.82x` on `512x4096x14336` vs default `FWHT=1`) quantify the dynamic-quantization format tax rather than equal-work kernel speedups.

---

## Blueprint 12 — Static Pre-Quantized W8A8 `Conv2d 3x3` (Zero-Halo HVX Shift + Inline HMX, `e9b4ae035`)

- **Source**: [../kernels/conv2d_w8a8.py](../kernels/conv2d_w8a8.py) + [../../../../tests/python/backend/hexagon/codegen/test_conv2d_w8a8.py](../../../../tests/python/backend/hexagon/codegen/test_conv2d_w8a8.py)
- **Verified commit**: `e9b4ae035` (SM8750, HTP0, `workers=6`, `backend="c"`, Inline HMX IR + 6-worker zero-halo HVX horizontal shift)
- **Verified SM8750 Silicon Results (`5/5` bit-exact `0` byte mismatches across `8,912,896` output pixels vs. packed CPU `int64` reference, 3-round interleaved DSP qtimer / Host medians)**:
  - `128x128x256->256` (`RING32, hs=8, 16 strips`, `4,957,824 B` VTCM): DSP **`0.3266 ms`** / Host `0.3286 ms` -> **`59.18 TOPS` (`93.17%` of same-chip `63.514 TOPS` INT8 HMX peak)**, `27.50 GB/s` DDR (`1.022x` vs `e6e9c5b00`).
  - `64x64x256->256` (`FULL66, hs=8, 8 strips`, `4,400,768 B` VTCM): DSP **`0.0907 ms`** / Host `0.0913 ms` -> **`53.29 TOPS` (`83.90%` peak)**, `29.65 GB/s` DDR (`1.059x` vs `e6e9c5b00`).
  - `128x128x128->128` (`FULL130, hs=16, 8 strips`, `7,627,392 B` VTCM): DSP **`0.0982 ms`** / Host `0.0989 ms` -> **`49.19 TOPS` (`77.45%` peak)**, `44.21 GB/s` DDR (`1.030x` vs `e6e9c5b00`).
  - `64x64x128->128` (`FULL66, hs=8, 8 strips`, `2,056,832 B` VTCM): DSP **`0.0372 ms`** / Host `0.0375 ms` -> **`32.44 TOPS` (`51.08%` peak)**, `32.15 GB/s` DDR (`1.020x` vs `e6e9c5b00`; ~18 us fixed 6-worker launch/sync floor on a 19 us Roofline op).
  - `128x128x64->64` (`FULL130, hs=16, 8 strips`, `3,780,736 B` VTCM): DSP **`0.0509 ms`** / Host `0.0513 ms` -> **`23.73 TOPS` (`66.02%` DDR Roofline)**, `41.93 GB/s` DDR (`0.908x` vs `e6e9c5b00` `0.0462 ms` / `72.7%` because `depth=2` serializes `load_x` ahead of `shift` on this pure BW-bound shape).
- **Disassembly & Key Architectural Recipes**:
  - **Zero vector stack spills (`0/0` L/S)** across all 47 functions in the combined v79 object.
  - **Zero-duplicate-halo disjoint X streaming + two shift modes**: Every input row is DMA'd from DDR and shifted by 6 HVX workers (`3x V_valign_VVR`, branchless valid-row loop + one-time constant pad fill) **exactly once**. When `H + 2` fits in VTCM (`FULL`), lay out `x_shift` as `(w64, row + 1, kw, cin)` so `(kh = 0, 1, 2)` is one contiguous `3 * nk_row` HMX deep load; for larger feature maps (`128x128x256->256`), use power-of-two `RING32` (`g % 32` bitwise AND) plus 1 pad row.
  - **Split-weight prologue overlap + 6-worker barrel-SMT HVX (`PM-026`)**: Keep `workers=6` so barrel-SMT HVX shift stays hidden behind HMX; on strip 0 when `C_out >= 128`, load the first half of weights and launch HMX immediately while the second half loads.
- **Scope & Non-Claims**: Static `u8 x s8 -> u8` `3x3` stride-1 same-pad layout with `Cin/Cout` multiples of 64 and offline-packed `(shift, bias)` banks; DDR GB/s is logical tensor bytes divided by DSP median time, not hardware bus PMU counters.

---

## Blueprint 13 — Drone Perception HVX Suite: `DepthwiseConv2d 3x3`, `GridSample 2-D`, `Stereo CostVolume` (`e6e9c5b00`)

- **Source**: [../kernels/drone_ops.py](../kernels/drone_ops.py) + [../../../../tests/python/backend/hexagon/codegen/test_drone_ops.py](../../../../tests/python/backend/hexagon/codegen/test_drone_ops.py)
- **Verified commit**: `e6e9c5b00` (SM8750, HTP0, `workers=6`, `backend="c"`, pure HVX 6-worker streaming)
- **Verified SM8750 Silicon Results (`7/7` clean correctness, `0/0` vector stack spills across all workers & `0 B`-frame outlined helpers, 3-round interleaved DSP qtimer / Host medians)**:
  - **`DepthwiseConv2d 3x3` (`u8 x s8 -> u8`, `0` byte mismatches across `3,670,016` elements)**:
    - `64x64x128` (`985,216 B` VTCM): DSP **`0.0481 ms`** / Host `0.0482 ms` -> `196.26 GOPS`, `21.85 GB/s` DDR.
    - `64x64x256` (`1,970,432 B` VTCM): DSP **`0.0976 ms`** / Host `0.0980 ms` -> `193.47 GOPS`, `21.54 GB/s` DDR.
    - `128x128x128` (`1,968,256 B` VTCM): DSP **`0.1720 ms`** / Host `0.1728 ms` -> `219.44 GOPS`, `24.40 GB/s` DDR.
  - **`GridSample 2-D` (BEV / spatial warping, bilinear `f32`, `max_abs <= 4.77e-7`, `rel_L2 <= 6.63e-8`, `0/0` NaN/Inf across interior/boundary/OOB coords)**:
    - `64x64x64, N_out=4,096` (`429,056 B` VTCM): DSP **`0.1657 ms`** / Host `0.1664 ms` -> **`1,582.19 MSamples/s`**, `12.86 GB/s` DDR.
    - `64x128x128, N_out=16,384` (`1,707,008 B` VTCM): DSP **`0.6779 ms`** / Host `0.6813 ms` -> **`1,546.83 MSamples/s`**, `12.57 GB/s` DDR.
  - **`Stereo CostVolume` (disparity correlation `int8 x int8 -> int32`, `0` int32 mismatches across `2,621,440` elements, all `387,072` `x < d` elements exact `0`)**:
    - `64x128x64, D=64` (`675,840 B` VTCM): DSP **`0.1980 ms`** / Host `0.1988 ms` -> `338.85 / 255.46 GOPS` (nominal / valid `x >= d`), `15.88 GB/s` DDR.
    - `128x256x64, D=64` (`1,314,816 B` VTCM): DSP **`0.8302 ms`** / Host `0.8348 ms` -> `323.32 / 283.54 GOPS`, `15.16 GB/s` DDR.
- **Disassembly & Key Architectural Recipes**:
  1. **`DepthwiseConv2d 3x3`**: Use `Wh_vmpy_VubVb` (`u8 x s8` exact in `i16`) + **`Ww_vaddacc_WwVhVh`** (accumulates directly into `i32` in `[0::4, 2::4, 1::4, 3::4]` lane order) + zero-shuffle **`Vh_vsat_VwVw` + `Vub_vsat_VhVh`** (matching packed `pack_dw_bias_shift`), with non-unrolled `hxl.serial(3, unroll=False, pipeline=False) as kh`. Cuts ~3x ALU ops and eliminates `8/8` LICM spills (`PM-023`); all 3 outlined helpers (`_o0/_o1/_o2`) compile to `0 B` stack frames and `7–16` loop packets.
  2. **`GridSample 2-D`**: Pin the spatial feature map once in shared VTCM, stream `(x, y)` coordinates across 6 private worker rings, execute 4-corner `vgather` + `scatter_release` + bilinear IEEE `f32` interpolation inside a single `0 B`-frame `28`-packet outlined loop (`_o0`).
  3. **`Stereo CostVolume`**: Outline **both** the `r_pad` zero-fill staging loop (`_o0`: `0 B` frame, `7–11` pkts) and the disparity correlation loop (`_o1`: `0 B` frame, `1:63–65` + `0:9` pkts) using `Vw_vrmpyacc_VwVbVb` so `_p0_worker` contains zero bare HVX instructions (eliminating caller-saved HVX spills across outlined calls, see `PM-024`).
- **Scope & Non-Claims**: Verified standalone SM8750 kernels (`6` HVX workers); DDR GB/s is logical tensor bytes divided by DSP median time. GridSample pins the full feature map in shared VTCM (bounded by 8 MiB budget).
