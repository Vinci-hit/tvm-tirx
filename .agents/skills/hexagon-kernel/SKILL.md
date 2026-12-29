---
name: hexagon-kernel
description: Author, verify, and optimize high-performance Qualcomm Hexagon (SM8750 / v79) HVX and inline HMX kernels in tvm-tirx using hexagon-lite (hxl), backend="c", hvx_check, harness, and inspect_asm.
---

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

# Hexagon Kernel Authoring Skill (`tvm-tirx`)

Use this skill whenever writing, debugging, or tuning a Qualcomm Hexagon kernel in `tvm-tirx`.

## Mandatory Reading Order
1. Read `python/tvm_tirx/backend/hexagon/AGENT_PLAYBOOK.md` (SM8750 v79 hardware card, 4-stage SOP, 4 operator archetypes, SDK Clang 21 & v79 pitfall summary).
2. Read `python/tvm_tirx/backend/hexagon/knowledge/PROVEN_KERNELS.md` (verified SM8750 high-performance operator blueprints — clone the closest proven architecture before writing from scratch).
3. Read `python/tvm_tirx/backend/hexagon/knowledge/POSTMORTEMS.md` (failure & anti-pattern registry — check all `PM-NNN` entries so no historical pitfall is repeated).
4. Consult `python/tvm_tirx/backend/hexagon/STRATEGY.md`, `lite/README.md`, and `lite/idioms.py` for guardrails and existing idioms.

## Non-Negotiable Rules
1. **Dynamic shapes first**: expose variable token/sequence dimensions (`m`, `nq`, `nkv`) as runtime `PrimVar`s; never proliferate static-shape `.o` kernels for LLM ops.
2. **Primary performance backend**: target `backend="c"` (`codegen_c.py` + Qualcomm SDK `hexagon-clang -O3 -mhvx -mhmx`) on `qcom/sm8750` (6 HVX workers, 1 HMX, 8 MiB VTCM). Keep `backend="llvm"` default intact.
3. **Never add black-box HMX C shims**: write custom HMX loops and fusions in TIRx using `with hxl.hmx_task():` + `hxl.hmx.*` (`bias_hf/clear_hf/dot_hf/store_hf`, `bias_i8/clear_i8/dot_w8a8_64c/dot_w8a8_32c/cvt_store_u8`) + `hxl.hmx_pop()`.
4. **Never hand-cast raw VTCM pointers to alias buffers**: use `hxl.vtcm_arena(nbytes)` + `buf.view_as(shape, dtype, byte_offset=...)` so `codegen_c.py` preserves alias-safe `__restrict__` and `harness` catches cross-view races.
5. **Respect SDK Clang 21 pragma rules**: use `hxl.serial(..., pipeline=False, unroll=False)` for manual software pipelining (`codegen_c.py` omits `interleave`/`vectorize` pragmas so `llvm.loop.pipeline.disable` survives).
6. **Follow the 4-stage closed loop**:
   - **Trace**: `@hxl.kernel()` runs VTCM budget + `check_well_formed` + `check_contract` + `check_hvx_formats` (`qf32`/`qf16` vs IEEE `sf`/`hf` static check).
   - **Host verify**: `kernel.check(inputs, expected).require_clean()` (numerics + DMA/HMX/VTCM race check + `0x00`/`0xFF` uninitialized-byte check).
   - **Compile & inspect ASM**: `linker.export_objects(..., backend="c")` then `python -m tvm_tirx.backend.hexagon.inspect_asm <obj> --mcpu hexagonv79 --json` — verify zero `vmem(r29)` spills, zero non-stack scalar `memw` stalls in hot `loop0`s, bounded stack frame, and target packets/iter.
   - **Device gate**: cast FP32 to `double` before subtraction/squaring/summation, report separate CPU vs HTP NaN/Inf counts, and verify HTP0 exclusivity before/between timing rounds.
7. **Do not expand `harness/` or `rust/tirx-hexagon-harness/`** beyond minimal bugfixes unblocking active kernel work.
8. **Keep the knowledge base alive (mandatory)**:
   - Whenever you encounter a new failure, compiler quirk, correctness trap, or measured perf regression, append a `PM-NNN` entry to `python/tvm_tirx/backend/hexagon/knowledge/POSTMORTEMS.md`.
   - Whenever you verify a new high-performance operator on SM8750, record its blueprint, disassembly metrics, and verified numbers in `python/tvm_tirx/backend/hexagon/knowledge/PROVEN_KERNELS.md`.
