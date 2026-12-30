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

# Hexagon Failure & Anti-Pattern Knowledge Base (Postmortems)

> **Mandatory maintenance rule**: Whenever an agent or contributor encounters a new
> hardware trap, compiler/toolchain quirk, correctness failure, or measured SM8750
> performance regression, append a new `PM-NNN` entry here before closing the task.
> Every agent authoring a Hexagon kernel MUST scan this registry first so no mistake
> is ever repeated.

---

## Entry Template (Copy for New Failures)

```markdown
### PM-NNN — Short title (component / commit)
- **Symptom**: What failed (exact error, NaN pattern, disassembly anomaly, or perf delta).
- **Root cause**: Verified hardware, compiler, ABI, or scheduling cause.
- **Do instead**: The proven fix / pattern.
- **Guardrail**: Automated test, static check, or rule preventing recurrence.
```

---

## Compiler & Codegen Pitfalls

### PM-001 — Upstream LLVM 23 QFloat spills clobber live `V30` and spill raw `qf32` (FA R1–R15)
- **Symptom**: Complex HVX kernels compiled via `backend="llvm"` (LLVM 23.1.1) produced wrong outputs when `qf32` live ranges spilled, because LLVM's Hexagon QFloat spill workaround clobbered live `V30` or spilled unnormalized `qf32` values.
- **Root cause**: Upstream LLVM 23.1.1 lacks `#243763` (`V30` reservation) and emits fragile QFloat spill sequences under high register pressure.
- **Do instead**: Use `backend="c"` (`codegen_c.py` + Qualcomm SDK `hexagon-clang -O3`) for all production/performance kernels; keep `backend="llvm"` intact as default for compatibility tests.
- **Guardrail**: `test_codegen_c.py` SDK compilation gate; `test_qf_spills.py` for LLVM path.

### PM-002 — LLVM O3 `ArgumentPromotionPass` breaks pass-by-value HVX vectors (LLVM backend `28dbda1c2`)
- **Symptom**: `*_compute_` helpers had vector pointer arguments promoted to by-value `<32 x i32>`, emitting `{ call ; v1 = vmemu }` and silently miscomputing.
- **Root cause**: LLVM O3 argument promotion interacted badly with Hexagon HVX ABI lowering on helper calls.
- **Do instead**: Keep the LLVM backend fix in place; in `backend="c"`, `codegen_c.py` forbids passing `HVX_Vector` parameters into outlined `noinline` helpers and inlines constant vectors at use sites.
- **Guardrail**: `test_codegen_c.py` asserts `"HVX_Vector" not in sig` for every outlined helper; `test_hexagon_llvm_bugs.py`.

### PM-003 — Qualcomm SDK Clang 21 silently drops `llvm.loop.pipeline.disable` (`95ace8be5` → `1be9b55ac`)
- **Symptom**: Manual software-pipelined W8A8 weight rescale loops still triggered Clang's software pipeliner and showed 0 `llvm.loop.pipeline.disable` metadata entries in `-S -emit-llvm` output.
- **Root cause**: Qualcomm SDK Clang 21.0.04 drops `llvm.loop.pipeline.disable` from LLVM IR whenever `#pragma clang loop pipeline(disable)` is combined on the same loop with `interleave(disable)` or `vectorize(disable)`.
- **Do instead**: Use `hxl.serial(..., pipeline=False, unroll=False)`. `codegen_c.py` emits `#pragma clang loop pipeline(disable) unroll(disable)` alone with no `interleave` or `vectorize` pragma.
- **Guardrail**: `test_codegen_c.py` compiles generated C with SDK `hexagon-clang -O3 -S -emit-llvm` and asserts `"llvm.loop.pipeline.disable"` is present in LLVM IR.

### PM-004 — Aliased VTCM pointers marked `__restrict__` risk C11 strict-aliasing UB (`894dd1ea3`)
- **Symptom**: Reusing a single VTCM pool via multiple `decl_tensor` typed views and passing sibling views into the same worker/outlined C function would annotate both parameters `__restrict__`, allowing Clang to reorder loads/stores across the shared memory.
- **Root cause**: Treating every `TensorVar` parameter as independent without tracking its backing allocation root.
- **Do instead**: Always carve reused VTCM pools with `hxl.vtcm_arena(nbytes)` and `buf.view_as(shape, dtype, byte_offset=...)`. `codegen_c.py` tracks `alias_root` and automatically strips `__restrict__` whenever >= 2 views of the same root enter the same function.
- **Guardrail**: `test_agent_primitives.py::test_vtcm_arena_multi_view_harness_and_alias_safe_codegen`.

---

## Numerical & HVX Format Pitfalls

### PM-005 — `qf32` loop accumulator consumed as IEEE `sf` produces 4,089/4,096 NaNs (`cfe9ae37c` → `0e8e043d7`)
- **Symptom**: On SM8750, `Q4_0` Decode `M=1` returned 4,089/4,096 `0x7fffffff` NaNs (even with 1 worker) and `M=4` had 3 isolated `0x74800001` (`8.1e31`) outliers.
- **Root cause**: A `qf32` accumulator (`v19.qf32`) was stored/reloaded through a loop-carried local slot and read by an IEEE `sf` add (`v26.sf`) without `Vsf_equals_Vqf32`. Because `HVX_Vector` erases `qf32` vs `sf` at the C/IR type level, it compiled cleanly.
- **Do instead**:
  1. Never mix `qf32`/`qf16` with `sf`/`hf` without explicit conversion (`Vsf_equals_Vqf32` / `Vhf_equals_Vqf16`).
  2. For register-tight v79 Decode loops, keep accumulators in scalarized IEEE f32 `hxl.local` tensors using native v79 IEEE ops (`Vsf_vadd_VsfVsf`, `Vsf_vmpy_VsfVsf`, `Wsf_vmpyacc_WsfVhfVhf`).
- **Guardrail**: `hvx_check.py` (enabled by default in `@hxl.kernel(check_hvx_formats=True)`) statically catches cross-iteration `qf32`/`qf16` vs `sf`/`hf` mismatches and `qf_to_ddr` before codegen (`test_hvx_check_and_inspect_asm.py`).

### PM-006 — Float32 NMSE overflows to `Inf / Inf = NaN` and falsely prints `OK` (Stage 1C probe)
- **Symptom**: `Q4_0` Decode `M=4` had 3 elements equal to `8.11e31` (true relative L2 `5.19e28`), yet the host test harness printed `OK` and passed!
- **Root cause**: The original checker squared `(float)(htp - cpu)` in `float32` before adding to `double`; `(8.11e31)^2` overflowed `float32` to `Inf`, making `Inf / Inf = NaN`, and `NaN > threshold` evaluated to `false`.
- **Do instead**: Always cast both HTP and CPU FP32 elements to `float64` (`double`) **before** subtraction, squaring, and summation; explicitly count and gate CPU and HTP NaN/Inf separately (`0/0` required).
- **Guardrail**: Mandatory device correctness protocol in `AGENT_PLAYBOOK.md` Section 2 Stage D.

### PM-007 — `qf32` / `qf16` lack IEEE infinity (FA R1–R15)
- **Symptom**: `-inf` attention mask values passed into `qf16`/`qf32` arithmetic produced garbage/NaNs instead of preserving `-inf`.
- **Root cause**: Qualcomm QFloat formats do not represent `+/-inf`.
- **Do instead**: Clamp or mux mask lanes in IEEE `hf`/`sf` (or use finite sentinels and `V_vmux_QVV` with bit predicates) before any QFloat operation.
- **Guardrail**: `flash_attn.py` finite sentinel + predicate mux pattern; `harness` `0xFF` poison-fill re-run.

---

## Memory, Pipeline & Synchronization Pitfalls

### PM-008 — Missing `syncht` before HMX push or cross-worker barrier (FA R5–R18)
- **Symptom**: Multi-worker runs saw stale VTCM data on SM8750 even though host race checks and single-worker runs passed.
- **Root cause**: HMX reads VTCM outside the HVX memory model, and Hexagon atomic acquire/release does not drain buffered HVX VTCM stores without an explicit `syncht`.
- **Do instead**: Always drain stores with `syncht` before handing VTCM buffers to HMX (`enqueue` in `tirx_hexagon_hmx.c`) or across workers (`TVMBackendParallelBarrier` in `tirx_hexagon_parallel.c`).
- **Guardrail**: `test_runtime_shims.py::test_dsp_build_drains_stores_before_the_handover` disassembles DSP `.o` and asserts `syncht` precedes `callr` / `memw_locked` for every push & barrier function.

### PM-009 — `early_release` popping output stores at `k == 0` stalls all 6 workers (`1be9b55ac` → `611627b0e`)
- **Symptom**: `Q4_0`/`Q8_0` `K=14336` W8A8 Prefill lagged native HTP by 15–25% despite matching weight-rescale and epilogue packet counts.
- **Root cause**: In a single per-worker UDMA FIFO, output DDR stores `Y[i-2]` sit behind the large weight load `W[i]` (`~975 KB` on `Q8_0`). Popping `Y[i-2]` at stage 0 (`BARRIER_0`) stalled all 6 workers before `rescale(i)` could start.
- **Do instead**: Pop `early_release` stores at the **last** stage (`k == last`, `BARRIER_1` in `lite/pipeline.py`) so `Y[i-2]`'s DDR writes complete in parallel with `rescale(i)` while keeping `y_slots` 100% race-free. Unlocked **+26–30% speedup** on `512×4096×14336` in Stage 1F!
- **Guardrail**: `test_lite.py -k early_release` (18 tests verifying FIFO ordering and zero races across depths/stages).

### PM-010 — `col_parallel` in `w8a8_rows_from_tiles` regressed `K=4096` by `+122 to +422 µs` (`1be9b55ac` → `611627b0e`)
- **Symptom**: Switching `w8a8_rows_from_tiles` from `row_parallel` to `col_parallel` slowed `512×4096×4096` by `+122 µs` and `512×14336×4096` by `+422 µs` (`+5.6 µs/chunk`).
- **Root cause**: Each worker independently reloaded `act_scales` (6× redundant loads + 8 stack `memw`), hit 6-way VTCM bank conflicts writing narrow adjacent column slices of the same rows, and inflated the loop from 32 to 42 packets/iter.
- **Do instead**: Keep `row_parallel` so each worker owns whole rows (sharing `act_scales` across all `nc` columns with zero row bank conflicts). For `n_groups > 2` (`K=14336`), stage per-group scales once into L1D (`da_l1 = hxl.local((n_groups, 32), "int32")`) outside the `nc` loop and accumulate in `qf32` (matches native's 10 packets/group-quad with 0 vector spills).
- **Guardrail**: Verified in Stage 1F disassembly (`10` packets/group-quad, `0/0` vector stack spills) and SM8750 benchmark (`+1.142×` median over Stage 1E).

### PM-011 — HMX thread scalar `memuh` stalls on per-tile flags (FA R10–R14)
- **Symptom**: Mask-skipping HMX jobs were slower than expected on SM8750 because the HMX thread executed scalar `memuh` VTCM loads inside the tile loop.
- **Root cause**: Per-tile byte/halfword flag arrays force scalar VTCM reads on the HMX thread between HMX packets.
- **Do instead**: Pack flags into 64-bit bitmasks (`uint64_t` per row tile) inside HVX (`Vuw_vcl0_Vuw`), preload up to 64 row bitmasks per stripe into scalar registers/stack before `hmx_bias`, and dispatch contiguous runs of up to 32 tiles per deep load.
- **Guardrail**: `flash_attn.py` bitmask packing + `shim_test_main.c::hmx_trace` (`clear_on_bias` preload check).

### PM-012 — Greedy `m_block` planning starves activation double-buffering (`x_stages=1`) (`6b59eb8c9`)
- **Symptom**: On `Q4_0 512×4096×14336`, the planner picked `m_block=320, x_stages=1` (2 weight passes, single-buffered) instead of `m_block=256, x_stages=2` (same 2 weight passes, double-buffered), causing avoidable DMA stalls.
- **Root cause**: Maximizing `m_block` greedily within 8 MiB without preferring `x_stages=2` when `ceil(max_m / m_block)` (weight pass count) is identical.
- **Do instead**: Score VTCM layouts primarily by `(weight_passes, x_stages >= 2, -nc_balance, ...)` and reuse dead VTCM buffers (e.g. `w_i8` via `view_as`) to keep `x_stages=2` inside 8 MiB.
- **Guardrail**: `test_kernels.py::test_matmul_w8a8_layout_fits_sm8750_budget`.

---

## Instruction Selection & Benchmarking Pitfalls

### PM-013 — Missing FMA (`Wsf_vmpyacc_WsfVhfVhf`) and `vdelta` pre-splat in Decode (`cfe9ae37c` → `b39159cf6`)
- **Symptom**: Initial Decode kernels ran at `0.15×` of native HTP (`Stage 1C`), and an intermediate F16 Decode build failed to emit `vmpyacc` in its hot loops.
- **Root cause**: Relying on separate widening + `qf32` add instead of v79 `Wsf_vmpyacc_WsfVhfVhf` (for F16) and `Vw_vrmpyacc_VwVbVb` + `V_vdelta_VV` pre-splat + scalarized IEEE f32 locals (for Q4_0/Q8_0).
- **Do instead**: Always inspect generated loops with `inspect_asm.py` / `objdump` **before** running SM8750 benchmarks; verify FMA / `vrmpyacc` / `vmem(r29) == 0` statically. Switching to these patterns delivered a **7.873×** median Decode speedup (**15/16 wins vs native**, up to `1.570×`).
- **Guardrail**: `test_codegen_c.py::test_emit_c_dynamic_matmul_and_decode` asserts `Q6_V_vdelta_VV`, `Q6_Wsf_vmpyacc_WsfVhfVhf`, `Q6_Vw_vrmpyacc_VwVbVb`, and `"HVX_Vector acc[" not in dec_c`.

### PM-014 — Host dispatch gates, graph fusion, and HTP0 contention distort device benchmarks
- **Symptom**: (a) `F16 Decode 1×4096×14336` was rejected by `llama.cpp` host `supports_op` (`10.5 MiB > 8 MiB`) before ever reaching TIRx (`5.98 MiB`); (b) multi-op test graphs triggered host op fusion bypassing the tested kernel; (c) external FastRPC jobs on HTP0 silently inflated latencies.
- **Root cause**: Benchmarking through default fused test drivers without checking host dispatch eligibility or HTP0 exclusivity.
- **Do instead**:
  1. Verify the target symbol is actually dispatched (check `supports_op` / kernel entry logs).
  2. Benchmark with a dedicated single-node `fixed-matmul` / single-op graph, identical deterministic inputs, warmups, and iteration counts across TIRx and baseline.
  3. Check HTP0 exclusivity before and between rounds; pause on contention, never kill external processes, and never count contended samples.
- **Guardrail**: Mandatory benchmarking protocol in `AGENT_PLAYBOOK.md` Section 2 Stage D.

### PM-015 — `hexagon-llvm-objdump --mcpu=hexagonv79` decodes HMX ops as `<unknown>` without `--mattr=+hmx` (`a274708bd`)
- **Symptom**: Disassembling a compiled `-mhmx` v79 object with `hexagon-llvm-objdump -d --no-show-raw-insn --mcpu=hexagonv79` emitted 72 `<unknown>` instructions, causing HMX mnemonic assertions and `inspect_asm` HMX counts to read 0 even though SDK `hexagon-clang` 21.0.04 compiled all inline HMX ops cleanly.
- **Root cause**: Unlike `hexagon-clang` (which enables HMX via `-mhmx`), `hexagon-llvm-objdump` does not enable the HMX subtarget feature by default on `--mcpu=hexagonv79`.
- **Do instead**: Always pass `--mattr=+hmx` alongside `--mcpu=hexagonv79` when disassembling HMX objects (drops `<unknown>` to 0 and decodes `mxclracc.hf`, `activation.hf`, `mxclracc`, `activation.ub`, `cvt.ub`, etc.). `inspect_asm.inspect_object` and the `inspect_asm` CLI now default to `mattr="+hmx"` (with automatic fallback for upstream `llvm-objdump`).
- **Guardrail**: `test_inline_hmx.py::test_sdk_hexagon_clang_compiles_inline_hmx_v79` and `inspect_asm.py` default `--mattr=+hmx`.

---

## Fusion, Quantization & Bandwidth Pitfalls (SM8750 LLM Operators)

### PM-016 — Eliminating vector stack spills does not guarantee lower latency, and `vgather` still requires `scatter_release` (Gated RMS & HMX SwiGLU `O_PROC`)
- **Symptom**:
  1. On F16 strided Gated RMS (`[128, 16, 512]`), reducing batching from 8 rows to 4 rows regressed `157.125 -> 172.375 us`, `vdelta` re-layout regressed `161.375 -> 167.438 us`, and a zero-vector-spill packed-extract variant regressed severely (`159.750 -> 225.562 us`).
  2. On HMX W8A8 FFN SwiGLU `O_PROC`, a `paired-NT` variant achieved `0/0` vector L/S across two 91-packet subloops and `87/87` bit-exactness yet regressed wall time (`1527.5 -> 1667.9 us`, `1504.1 -> 1660.7 us`, `1475.9 -> 1636.1 us`).
  3. Omitting `scatter_release` after a same-thread `vgather` load triggered `scatter_unreleased` failures.
- **Root cause**: (1) `R_vextract -> V_vsplat` introduced expensive vector-to-scalar-to-vector round-trips that outweighed saving a handful of stack reloads. (2) Splitting SwiGLU into paired half-groups duplicated plane fetches and `DW` scale decoding. (3) Completing a dependent load from a VTCM gather slot does not release Hexagon's scatter/gather hardware unit.
- **Do instead**: Measure latency alongside spill counts rather than chasing `0/0` spills blindly: keep 8-row batching + shared 256 KiB DMA LUT + private gather slots (and always issue `scatter_release` before returning/reusing); for SwiGLU `O_PROC`, run a 2-pass sequence reusing the worker-private VTCM `Y` slice so four rows share `DW` decoding once.
- **Guardrail**: Audit inner-loop packets, outer-wrapper frame/fallback paths, and same-workload timing together (note: eliminating `Q5_0` `W_DEQ` 2K spills `2/0 -> 0/0` grew loop packets `33 -> 37`, so packet count alone is not cycle count).

### PM-017 — Verify host/skel packed-tile ABI before debugging arithmetic; avoid `Vub_vsat_VhVh` on 4-row W8A8 quads (Online `H64`/`H128` in `A_QUANT`)
- **Symptom**:
  1. Mixing a precompiled host DSO with a newly compiled DSP skel caused `832` arithmetic NaNs on `IQ4_NL` (`K=6144`) in **both** stock tags and `H64`/`H128` (while `Q5_0` ran), unrelated to uninitialized poison.
  2. An early HMX `A_QUANT` pack produced `226`-code mismatches against the host gate.
  3. Early Decode `H64` issuing four separate reciprocals generated a `512 B` stack frame with `2` hot-loop vector reloads (and `7` reloads in a `vror`/chunk experiment).
- **Root cause**: (1) The mismatched host planned VTCM (`6,144,000 B`) assuming a `640 B` packed-tile stride while the skel used `576 B` (`5,554,176 B` VTCM budget). (2) `Vub_vsat_VhVh` interleaves half-vectors, breaking the 4-row W8A8 quad byte layout. (3) Separate per-group reciprocals blew HVX register pressure.
- **Do instead**: Always pair same-source host and DSP skel builds and run a stock-baseline smoke check before attributing NaNs to kernel math; clamp to `[1, 255]` and pack with non-interleaving `Vb_vpacke_VhVh`; share one vectorized reciprocal across four Decode max groups (`vdeal`/`vshuff`). Keep cleanup trap state inside the device lock so aborted runs never leave stale device directories blocking redeployment.
- **Guardrail**: Enforce stock smoke, packed-tile stride, dispatch routing, canary/poison, and **per-round** (not only mean) timing gates (`H128` Gaussian `Q5_0 K=6144` averaged `< 3 us` delta yet hit `+5.61 us` DSP / `+7.73 us` host on one round).

### PM-018 — Lower bpw, zero vector spills, and aggressive `L2FETCH` do not guarantee Decode bandwidth wins over native `vlut32` (`IQ4_NL` & 2.5-bpw VQ)
- **Symptom**: On SM8750 Decode `m=1` full-vocab head (`K=2048, N=248320`):
  1. Native `stock IQ4_NL` ran `4165.75 us` (`63.95 GiB/s` packed payload rate), beating both TIRx `IQ4_NL` (`5164.83 us`, `51.58 GiB/s`) and a `2.5-bpw` 2D-VQ prototype (`4488.17 us`, `32.98 GiB/s`, **7.74% slower despite 44.44% fewer weight bytes**).
  2. Enabling `L2FETCH` (`p=1/2/4`) **regressed** head latency dramatically: TIRx `IQ4_NL` jumped `5164.83 -> 10543.58 / 10357.00 / 9857.33 us` (~2x slower); VQ jumped `4488.17 -> 5797.42 / 5764.92 / 5473.25 us`.
  3. Off-grid `IQ4_NL` matched stock `8/8` bit-for-bit, yet both arms missed raw-FP32-input reference (`head maxAbs = 5.577e-3`).
- **Root cause**: (1) Native `vlut32` produces dequantized bytes directly, whereas TIRx `vlut16` added byte-assembly work and 2.5-bpw VQ (`8 B` indices + `2 B` scale per 32 weights) required two byte-dot paths plus merge (`27-29` / `26` packets/iter despite `0` spills), shifting the bottleneck from DDR bandwidth to HVX unpack compute. (2) Large `L2FETCH` hints (`72 KiB` IQ4 / `40 KiB` VQ per chunk) contended with double-buffered UDMA traffic. (3) Off-grid discrepancy came from native FP16/Q8 activation quantization itself.
- **Do instead**: Keep native `stock IQ4_NL` for streaming `m=1` Decode GEMV; default to `p0` double-buffered DMA without `L2FETCH` unless an explicit on/off SM8750 benchmark proves a win; verify stock equivalence and raw-input reference separately. For flat `Q5_0 GET_ROWS`, position it as HTP0 residency savings (`333.44 MiB` vs `515.31 MiB` Q8) rather than faster than warm CPU lookup.
- **Guardrail**: Clearly label `packed_bytes / isolated_dsp_us` as payload rate (not hardware DDR PMU counters), never compare batched VQ wall time against single-RPC wall time, never claim full-model `tok/s` from isolated-op extrapolations, and validate that codebook-reference accuracy (`1.60e-5`) is not conflated with quantized-model quality.

### PM-019 — Binary16 subnormal preservation and cross-op fusion are orthogonal gates (`GDN Phase5` & `GDN + Gated RMS`)
- **Symptom**:
  1. On `16 x 128` GDN Phase5 (`T=8/64/301/512`, `scale=0.0883883461`), stock `F16` zeroed **`42,303 / 146,767` (28.82%)** representable IEEE binary16 subnormals, driving an end-to-end 7.3x KL cliff on HTP0; an exact F32-accumulate + integer-RNE kernel (`A1`) zeroed `0 / 146,767` (`<= 1 FP16 ULP`), yet ran slower (`727.83` vs `612.58 us` stock F32 at `T=512`).
  2. Micro-benchmark wins (`1.551 -> 1.330 us` for 64 rows in VTCM) did not translate to full `T=512` GDN speedup (`612.58 -> 616.03 us`).
  3. Fusing `GDN Phase5 + Gated RMS` (`B-F32`) eliminated `8 MiB/layer` (`144 MiB` over 18 layers) of logical score DDR traffic yet **regressed `T=512` by `+46.4%` (`1426.42 -> 2088.75 us`)** and regressed `T=64/301` (`242.97 -> 320.75 us`, `890.33 -> 1278.92 us`).
- **Root cause**: (1) `scale=1.0` preserved all `2046` signed stress subnormals on both arms, proving the bug is **not** global half FTZ but `qf16` scaled-epilogue underflow (and scaling a raw `qf32` sum leaves cancellation residuals magnified by downstream RMSNorm). (2) Inlining a 71-packet SiLU, 11-packet `z=+/-0` fix (8 store / 8 reload if kept inside SiLU), and 25-packet narrowing pass inside the HMX/HVX GDN scheduler broke parallelism far more than removing 8 MiB of score traffic saved — whereas `stock GDN F32` only cost `+11 us` over `stock GDN F16` (`612.58` vs `601.58 us`).
- **Do instead**:
  - **Architecture**: Prefer **decoupled `stock GDN F32` (`612.6 us`) + Blueprint 6 TIRx Gated RMS (`188.4 us` F32 / `158.9 us` F16) = `801 / 771 us`**, beating both fused `B-F32` (`2089 us`) and even buggy native F16 (`~840 us`).
  - **Exact subnormal-preserving F32 -> binary16 RNE idiom** (when F16 output is required, verified on silicon across `253,948` inputs / `0` mismatches): widen half via `* 1.0h` to `qf32`, add, convert to IEEE `sf`, then scale; narrow via integer RNE from biased exponent `e` and 24-bit significand `sig`: `s = min(31, 126 - min(e, 113))`, `q = (sig + (1 << (s - 1)) - 1 + ((sig >> s) & 1)) >> s`, assemble `q + (max(e - 113, 0) << 10)` (preserving carry into exponent), clamp infinity `0x7c00`, map NaN `0x7e00`, OR sign, pack with `Vh_vpacke_VwVw`, and masked-store 64 B tails. Outline `z=+/-0` fixups to avoid register spills.
- **Guardrail**: Never test subnormal preservation at `scale=1.0` only; include realistic fractional scales, tie cases, cancellation cases, and `0-64` row tails; never promote a micro-kernel win or logical byte-reduction calculation without full-op SM8750 silicon timing.

### PM-020 — Never duplicate an LLVM QFloat operand across a pair narrow, and never harvest short-tail SSM history from pipelined tail registers (`B3b` Conv+SiLU+Norm)
- **Symptom**:
  1. Two captured silicon bit-replays matched bit-for-bit through `SiLU` and `qcoeff`, then diverged specifically at the `QFloat pair -> FP16` narrowing step.
  2. On a `m=3` short-tail stress test, stock `B3b` duplicated one convolution tap, corrupting `6,143` `StateOut` elements (`maxAbs = 31.90625`), while the explicit re-DMA TIRx kernel had `0` error.
- **Root cause**: (1) Reusing the same LLVM QFloat operand on both halves of a pair narrow induces an extra `QFloat -> FP32 -> QFloat` round-trip, and narrowing one half then copying FP16 erases the other half's distinct tie-rounding. (2) Software-pipelined tail registers do not preserve chronological tap order when the final chunk has fewer than 4 tokens (`m < 4`).
- **Do instead**: Explicitly clone the raw QFloat via `hi.let(V_equals_V(q))` before `W_vcombine_VV -> Vhf_equals_Wqf32 -> Vh_vdeal_Vh` to preserve bit-exact pair tie-rounding; always build `StateOut` by explicitly re-DMA'ing the last 3 active rows of `X` and widening/scattering after `scatter_release`, independent of the main pipeline tail.
- **Guardrail**: Pin a reference v79 skel for dual bit-exact replay against unrounded FP64 (not RMSE alone); test `m=3`, cross-chunk boundaries, stateful self-feedback (`301 -> 211`), NaN-filled unread columns (`[6144, 8192)`), and poisoned unwritten output slices.

### PM-021 — Unreduced state traffic caps streaming Decode speedup, and synthetic standalone-op benchmarks misrepresent fused production graphs (`GDN_TG` Decode)
- **Symptom**: On SM8750 `T=1` single-sequence 18-layer `GDN_TG` (`18.00 MiB` active F32 state across 18 independent slots = `36 MiB` logical read+write/token), TIRx regressed against stock across all 4 paired rounds: `A32` (`GDN_TG + state CPY`) `885.824 -> 1137.188 us` (`-251.408 us`, `39.69 -> 30.92 GiB/s`) and synthetic `B32` (`+ standalone Gated RMS`) `996.728 -> 1231.559 us` (`-233.413 us`).
- **Root cause**: (1) `16 x 128 x 128` F32 state (`1 MiB/layer`, `36 MiB` R+W per token) cannot be compressed by intra-row register reuse or next-head `L2FETCH`, and stock already double-buffers whole-head DMAs. Even after eliminating every vector stack spill (`76 packets / 2 rows`, `0/0` vector L/S via outlined widen helper and single-tile SiLU `unroll=False, pipeline=False`), wall latency remained slower than stock. (2) In the real production Decode graph (`F16` attention entry), `Gated RMS` is **already fused into the downstream `MUL_MAT + ADD + RMS_NORM + MUL + SILU + MUL` op** — subtracting standalone `B` from `A` on a synthetic benchmark fabricates non-existent dispatch savings.
- **Do instead**: Retain stock `GDN_TG` for `T=1` Decode; before authoring any Decode fusion, inspect the actual production scheduler graph (dtypes + existing op fusions) and confirm the target op is not already fused downstream. Always audit the **entire linked worker ELF** (not just one inner loop) and verify dispatch counts (e.g., avoid diagnostic `ggml_set_output(attention_view)` probes that break `GDN+CPY` fusion from 18 into 36+36 ops).
- **Guardrail**: Gate on linked ELF + disassembly hashes, full-path stack audits, actual production graph fusion signatures, 64-step autonomous state feedback (`< 1e-5` on `A32/B32`; note `B-F16` failed host gate on step 1 and reached `9.77e-4` at step 64), and multi-slot cold-state rotation (never loop on 1 warm L2 state slot).

### PM-022 — Isolated warm-cache wins, unbenchmarked host-lowered dtype branches, and multi-op DSO bloat do not automatically transfer to full-model LLM Prefill
- **Symptom** (measured on SM8750 across 3 quantization tiers — 4-bit `IQ4_NL`, 5-bit `Q5_0`, and 8-bit `Q8_0` — on a 2B hybrid GDN+Attention LLM, 12-prompt Prefill, 3-round interleaved non-profile timing, zero CPU splits):
  1. **Unbenchmarked host-lowered dtype branch**: Full-model host lowering routed `FFN gate/up` to **F16 output**, bypassing Blueprint 7's F32-only SwiGLU `O_PROC`. Adding a newly written F16 SwiGLU branch that passed `87/87` bit-exact accuracy and hit `1,564/1,564` times without isolated F16 latency benchmarking regressed full-model `FFN gate/up` by **`+568..+572 ms` (`+40%`: `1,411..1,441 -> 1,980..2,013 ms`)**.
  2. **Isolated warm-cache vs. full-model cold-DDR floor**: Using the **exact same linked v79 ELF** (6 HVX workers, `1,529,856 B` VTCM, matching dtypes/strides, `1,224/1,224` in-place hits with zero fallback), Blueprint 9 (`B3b` `m=512`) ran `456–481 us` in isolated single-op testing yet **`639.2–640.8 us`** in full-model execution (virtually tied with stock `632.6–633.2 us`, `718.3–720.1 ms` vs. stock `708.9–709.6 ms`). The added `73,728 B` in-place snapshot + serial DMA wait cannot explain the `160–185 us/call` gap; full-model L2/SLC thrashing by surrounding `MUL_MAT` layers exposed a cold-DDR/DMA latency floor.
  3. **Collateral multi-op slowdown & strict-gate contradiction**: The 3-op merged DSO (`OP-1 + OP-2 + OP-6`, i.e., Blueprints 6 + 7 + 9) also induced **`+99.5..+106.9 ms`** of slowdown across **untouched** ops (`GATED_DELTA_NET+CPY +33 ms`, `ssm_out +20..22 ms`, `FLASH_ATTN_EXT +9 ms`, `ADD +8..9 ms`, `SOFTPLUS +7 ms`, `QKVZ +6 ms`, `ROPE +5 ms`). Furthermore, gating `m=3` `StateOut` simultaneously against both FP64 and stock deadlocked because stock `B3b` has a real `6,144/6,143`-element duplicate-history bug at `m=3`.
- **Contrast (what DID transfer 1:1 to full-model)**: Stripping `OP-2` and `OP-6` and merging **Blueprint 6 (`op1_only`) alone** completely eliminated the `+100 ms` collateral slowdown and delivered full-model gated RMS speedups of **`4.415–4.434x` (F32 `M1`)** and **`1.482–1.499x` (F16 `M2`)** with zero Decode regression (`106,530` identical Decode signatures) and `414/414` bit-exact raw logits match vs. the 3-op build. All 3 quantization tiers in full-F32 `OP1_M1` beat stock F16 `STOCK_M2` across all 3 rounds (`-10.2..-19.8 ms` over 12 prompts; `-670..-688 ms` vs. `STOCK_M1`), and `OP1_M2` saved another `57.3–73.6 ms` (`<500 ms/prompt` on Q5/Q8).
- **Root cause**: (1) Isolated single-op micro-benchmarks loop over small buffers that remain hot in L2/SLC, exaggerating compute/VTCM savings on ops whose full-model latency is already DDR/DMA-bound (`B3b` at `~633 us`), whereas truly compute-bound ops sitting far above the memory floor (`Gated RMS` F32 at `~822 us`) transfer 1:1 into full-model wall-clock gains. (2) Newly added output-dtype branches and bundled large multi-op kernels can regress unseen stock fast paths or perturb full-DSO cache/scheduling behavior.
- **Do instead**:
  - Audit actual **full-model production graph dtypes, in-place aliasing (`state_in == state_out`), and per-op profile share** before writing or merging kernels.
  - Benchmark **every newly added dtype branch** against stock for that exact dtype before full-model integration.
  - Merge kernels **incrementally (minimal verified set)** and require full-model interleaved non-profile wall-clock + full per-op profile accounting (including untouched ops) + full-vocab KL/Top-1/ΔNLL parity before replacing stock.
  - When stock has a proven boundary bug (e.g., `B3b` `m=3`), explicitly record a narrow known-stock-bug waiver while enforcing dual stock+FP64 bit-exactness on all other shapes (`m >= 4`) and FP64 + in-place/out-of-place bit-exactness on `m=3`.
- **Guardrail**: Never extrapolate isolated warm-cache micro-benchmark speedups directly into full-model wall-clock claims, and never ship a multi-op bundle without verifying each op's marginal full-model contribution and confirming zero collateral regression on untouched ops.

### PM-023 — Python-unrolled `3x3` DWConv lets Clang LICM hoist 17+ loop-invariant vectors and spill `8/8` (`cf716a85e` → `f53ac4b53`)
- **Symptom**: `DepthwiseConv2d 3x3` (`64x64x128`) passed all host harness checks (`0` numerical/race/poison errors), yet Qualcomm SDK Clang 21 v79 `inspect_asm` reported a `1,280 B` stack frame and **`8/8` vector stack spills/reloads** inside `__tirx_tirx_dwconv_3x3_64x64x128_o0` (`loop0`, `34` packets).
- **Root cause**: Unrolling all `9` spatial taps (`kh in 0..2, kw in 0..2`) at Python trace time exposed `9` loop-invariant weight vectors plus `4` bias + `4` shift vectors (`17` invariant HVX vectors), plus `6` sliding input row vectors and `Ww_vunpack_Vh` `HVX_VectorPair` intermediates — exceeding Hexagon's 32 HVX registers once Clang's LICM hoisted all loop-invariant loads outside the horizontal `x` loop. (Host `kernel.check()` operates on virtual SSA values with infinite registers and cannot see post-Clang physical register spills.)
- **Do instead**:
  1. Replace `Ww_vunpack_Vh` + `Vw_vadd` with **`Wh_vmpy_VubVb` + `Ww_vaddacc_WwVhVh`** (accumulates directly into `i32` in `[0::4, 2::4, 1::4, 3::4]` lane order) followed by zero-shuffle **`Vh_vsat_VwVw` + `Vub_vsat_VhVh`** (with matching offline-packed `pack_dw_bias_shift`), cutting ~3x ALU/register pressure.
  2. Keep the vertical tap loop un-unrolled via `hxl.serial(3, unroll=False, pipeline=False) as kh`, blocking Clang from unrolling and LICM-hoisting all 9 weight vectors simultaneously. Result: **`0 B` stack frame and `0/0` vector spills** across all 3 `DepthwiseConv2d` shapes on v79.
- **Guardrail**: Always pair host `kernel.check()` with SDK v79 `inspect_asm` asserting `stack_vmem_stores == 0` and `stack_vmem_loads == 0` across **all** functions in the compiled object (see `test_drone_ops.py`).

### PM-024 — Bare HVX ops left inside `_p0_worker` alongside an outlined call spill caller-saved HVX registers (`f53ac4b53` → `e6e9c5b00`)
- **Symptom**: After eliminating all `DepthwiseConv2d` spills, `Stereo CostVolume` (`64x128x64, D=64`) still failed v79 `inspect_asm` with `1` vector stack store and `1` reload (`384 B` stack frame, `181` HVX insns, no hardware loop) inside `__tirx_tirx_costvol_64x128x64_d64_p0_worker`, even though the heavy correlation loop `_o1` had `0 B` frame and `0/0` spills.
- **Root cause**: The small `r_pad` zero-fill staging loop (`with hxl.serial(n_cg) as cg:`) sat directly in `_p0_worker` without `outline=True`. Clang `-O3` fully unrolled it inside `_p0_worker` and kept `z = H.V_vzero()` live across the subsequent outlined `_o1` call. Because all 32 Hexagon HVX vector registers (`v0..v31`) are **caller-saved** in the Hexagon ABI, Clang spilled and reloaded `v0` around the call.
- **Do instead**: Outline **every** HVX compute/staging loop inside a worker (`with hxl.serial(..., unroll=False, pipeline=False, outline=True):`) so `_p0_worker` contains **only** DMA stream orchestration, scalar index arithmetic, and calls to `0 B`-frame outlined helpers. Result: **`0/0` vector stack spills across all 49 functions** in the combined 12-kernel drone perception v79 object (`e6e9c5b00`).
- **Guardrail**: `test_drone_ops.py` scans every function in the linked/compiled v79 object (including `*_p0_worker` and FFI wrappers) and reports all functions with nonzero `stack_vmem_stores` or `stack_vmem_loads` in one pass.

### PM-025 — HMX W8A8 `cvt.ub = acc(ctrl)` advances primary -> secondary on `retain_acc=0`, not by `bank >= 2` (`9709fab98`)
- **Symptom**: On SM8750P silicon, Split-K W8A8 GEMM (`512x4096x14336`) matched **100% of primary columns (`c % 64 < 32`)** yet mismatched `681,759 / 2,097,152` elements (`32.51%`, exclusively on secondary columns `c % 64 >= 32`), even though the host harness passed `22/22`.
- **Root cause**: On Hexagon v79 HMX, `bank` (`(ctrl >> 12) & 3`) selects only the bias bank (`0..3`) and does **not** select primary vs. secondary accumulator halves. Instead, the 64-column W8A8 accumulator acts as a 2-half output queue reset by `clear_i8()`: `retain_acc=1` keeps the current half at the front, and `retain_acc=0` pops primary (`cols 0..31`) to expose secondary (`cols 32..63`). Interleaving secondary `cvt_store_u8` calls before primary was popped with `retain_acc=0` read primary's top 3 bytes into secondary. The host harness previously modeled `bank < 2` instead of `retain_acc`.
- **Do instead**: Always finish **all** `cvt_store_u8` reads of primary (`cols 0..31`) first (`retain_acc=1`, ending with `retain_acc=0` to pop primary -> secondary), then perform all `cvt_store_u8` reads of secondary (`cols 32..63`, ending with `retain_acc=0`). When bias banks are shared across halves (e.g. 4-byte Split-K extraction), preload all 4 banks (`0..3`) once outside the row loop and reuse banks `0..3` on both halves (cutting 64 `bias_i8` loads per task down to 4).
- **Guardrail**: `harness/interp.py` now tracks `_InlineHmxState.i8_half` (`0 -> 1 -> 2` on `retain_acc=0`, reset on `clear_i8()`, erroring if reading past drained half 2), so interleaved primary/secondary `cvt_store_u8` bugs fail host tests immediately.

### PM-026 — Hexagon HTP is barrel-SMT: never run HVX-active kernels on `workers=1` (`6ce914c45`)
- **Symptom**: On SM8750P silicon, switching zero-halo Conv2d 3x3 (`C1–C5`) and Split-K W8A8 GEMM (`G3`, `512x4096x14336`) to `workers=1` regressed every HVX-active kernel (`C3` `46.2 -> 92.4 us`, `C4` `101.2 -> 166.6 us`, `G3` `2.14 -> 3.32 ms` = `32.3%` Roofline), even as pure-HMX/DMA GEMMs (`G1, G2, G4, G5, G6`) hit **`96.0%–105.0%` Roofline** on `workers=1`.
- **Root cause**: Hexagon v79 HTP is a 6-thread barrel-SMT VLIW core: a single hardware thread executes HVX packets at only ~`440 MHz` (~1/6 aggregate HVX throughput, `~163 ns` per shifted tile, `~50 ns` per 4-byte Split-K vector). On `workers=1`, HVX alone took `~3.28 ms` on `G3` and `167 us` on `C4`, turning an HMX/DDR-bound kernel into an HVX-bound kernel.
- **Do instead**: Use `workers=1` **only** for pure-HMX/DMA kernels with zero hot-loop HVX (e.g., direct static W8A8 GEMM); use **`workers=6`** (`hxl.parallel(..., outline=True)`) for any kernel executing HVX loops (`Conv2d` horizontal shift, `Split-K` HVX fold) so HVX runs 6x faster and stays completely hidden behind HMX and UDMA.
- **Guardrail**: Measure HVX packet throughput against ~`440 MHz/thread` (~`2.6 GHz` across 6 threads) before deciding worker count; default `make_conv2d_3x3_kernel` and `_make_splitk_w8a8_kernel` to `workers=6`.
