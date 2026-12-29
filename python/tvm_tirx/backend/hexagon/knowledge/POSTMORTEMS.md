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
