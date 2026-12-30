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

# Hexagon Agent Playbook & SM8750 Performance Knowledge Base

This is the operational manual for AI agents authoring, verifying, and optimizing
Qualcomm Hexagon kernels in `tvm-tirx` (`hexagon-lite` / `hxl` + `backend="c"`).
Read this together with:

1. [knowledge/PROVEN_KERNELS.md](knowledge/PROVEN_KERNELS.md) — **Proven High-Performance Operator Library** (verified SM8750 blueprints to clone/adapt before designing from scratch).
2. [knowledge/POSTMORTEMS.md](knowledge/POSTMORTEMS.md) — **Failure & Anti-Pattern Registry** (every real SM8750/SDK/compiler failure distilled into concrete rules; **mandatory to append new failures**).
3. [STRATEGY.md](STRATEGY.md) and [lite/README.md](lite/README.md).

> **Living Knowledge Base Rule**: Every task that discovers a new failure/regression
> MUST append a `PM-NNN` entry to [knowledge/POSTMORTEMS.md](knowledge/POSTMORTEMS.md).
> Every task that verifies a new high-performance operator on SM8750 MUST add its
> blueprint and verified numbers to [knowledge/PROVEN_KERNELS.md](knowledge/PROVEN_KERNELS.md).

---

## 1. SM8750 (Hexagon v79) Hardware Quick-Reference Card

| Resource | SM8750 (`qcom/sm8750`) Value | Hard Constraint / Rule |
| --- | --- | --- |
| HVX hardware threads | **6** (`workers=6`) | Each worker owns 1 HVX context (32 × 128 B vector regs) + 1 private UDMA FIFO queue |
| HMX matrix unit | **1** shared unit (`hmx_queue`) | Driven by 1 producer (`hxl.leader()`), 16-job ring (`TIRX_HEXAGON_HMX_MAX_JOBS`), `syncht` before push |
| VTCM capacity | **8 MiB** (`8,388,608 B`, minus `128 B` guard = `hxl.vtcm_budget()`) | Static layout: `shared_vtcm + workers * private_vtcm <= budget` |
| HVX vector width | **128 B** (`32×f32/i32`, `64×f16/i16`, `128×i8/u8`) | Aligned `vmem` requires 128 B alignment; use `vloadu`/`vstoreu` for unaligned offsets |
| HMX tile geometry | FP16: **32×32** (`2048 B`, row-pair interleaved); W8A8: **64×32 u8** act (`2048 B`), **32×32 s8** wt (`1024 B`, paired `2048 B`) | Tiles 2048 B aligned; scales/bias banks 256 B aligned; deep-load cap **32 tile pairs/packet** (64 KB) |
| UDMA descriptor | 16-bit `row_size` (`<= 65,535 B`), 16-bit `nrows` (`<= 65,535`) | Single FIFO per worker thread; DDR is reached **only** via DMA |
| Compilation path | **`backend="c"`** (`codegen_c.py` + Qualcomm SDK `hexagon-clang -O3 -mhvx -mhmx`) | Primary performance path; keep `backend="llvm"` compatible where possible |

---

## 2. Standard 4-Stage Agent Authoring Loop (SOP)

Always execute these four stages in order. Never skip directly to device timing.

### Stage A — Size VTCM & Dynamic Axes Before Writing Compute
1. Make variable batch/sequence/token dimensions runtime `PrimVar`s (never bake `m`, `nq`, `nkv` as static constants for production LLM ops).
2. Solve tile sizes (`m_block`, `nc`, `k_chunk`, `depth`) against `hxl.vtcm_budget(target)` using `hxl.vtcm_bytes(...)` / `hxl.hmx_tiles_bytes(...)`.
3. When double-buffering is tight against 8 MiB, reuse dead scratchpad regions at zero extra VTCM cost via `hxl.vtcm_arena(nbytes)` and `buf.view_as(shape, dtype, byte_offset=...)`.

### Stage B — Trace with Automatic 4-Gate Static Verification
Decorating with `@hxl.kernel()` runs **four static gates immediately at trace time**:
1. **VTCM budget check** (`VTCMOverflowError` with largest-buffer breakdown);
2. **TIRx scoping / SSA well-formedness** (`check_well_formed=True`, catches loop/branch-local bindings used out of scope);
3. **IR contract** (`check_ir=True`, enforces DDR-only-via-DMA, no tile ops, VTCM-only `vgather`/`vscatter`/HMX; set `allow_extern=True` only when intentionally using `hxl.extern` / `hxl.inline_asm*`);
4. **HVX float format checker** (`check_hvx_formats=True`, catches `qf32`/`qf16` vs IEEE `sf`/`hf` mismatches across SSA values, branches, and loop-carried `hxl.local` accumulators, plus raw QFloat DMA'd to IEEE DDR).

### Stage C — Host Correctness, Race & Uninitialized-Byte Check
Run `kernel.check(inputs, expected, rtol=..., atol=...)` on the host before compiling for DSP:
- Verifies **exact numerical output**, **DMA/HMX/vgather/vscatter happens-before races** (including across aliased `view_as` VTCM buffers), **queue protocol**, and **automatic `0x00`/`0xFF` poison-fill re-runs** (`uninitialized_dependency`).
- Require `report.require_clean()` (verdict `clean`, zero findings).

### Stage D — SDK C Compile, Closed-Loop ASM Inspection & Device Gate
1. Export via `linker.export_objects(kernels, out_dir, target="qcom/sm8750", backend="c")` with `HEXAGON_CLANG` set (`-Wall -Wextra -Wno-unused-parameter`).
2. Run the built-in loop/stack/spill analyzer right after every compile:
   ```bash
   python -m tvm_tirx.backend.hexagon.inspect_asm /path/to/kernel.o --mcpu hexagonv79 --json
   ```
   Verify for every hot function and `loop0`:
   - `stack_frame_bytes` stays comfortably within the DSP worker stack budget (aim `< 8 KiB`);
   - `stack_vmem_stores == 0` and `stack_vmem_loads == 0` (no vector register spilling in hot loops);
   - `non_stack_scalar_loads == 0` in inner HVX loops (no VTCM scalar-load stalls);
   - `packets` per iteration matches the hardware resource bound (count HVX slot/multiply/load ops);
   - Expected `hmx_insns` / `hvx_insns` are emitted.
3. On SM8750 (`adb`, `-b HTP0`, `workers=6`):
   - **Correctness gate first**: cast FP32 outputs to **`double`** before subtraction, squaring, and summation; report separate CPU vs HTP NaN/Inf counts, `max_abs`, and relative L2 (`||HTP - CPU||_2 / ||CPU||_2`). Never rely on float32 NMSE alone (huge outliers overflow float32 square to `Inf/Inf = NaN`, bypassing `err > thresh`).
   - **Timing**: verify HTP0 is idle before timing and between rounds; never terminate external processes and never include contended samples; take 3-round interleaved median with identical single-op invocation and warmups against baseline.

---

## 3. Four Canonical Operator Archetypes

### Archetype 1 — Streaming HVX Row-wise / Reduction Ops
Use `hxl.stream` with private per-worker VTCM double buffers (`stages=2`) and `hi.row_blocks`:
```python
import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

@hxl.kernel()
def unary_op(X: hxl.Tensor((rows, cols), "float32"), Y: hxl.Tensor((rows, cols), "float32")):
    hxl.device_entry(workers=6)
    x_slots = hxl.vtcm((block, cols), "float32", stages=2)
    y_slots = hxl.vtcm((block, cols), "float32", stages=2)
    blocks = hi.row_blocks(rows, block)

    def compute(t, ins, outs):
        with hxl.serial(blocks.nrows(t)) as r:
            hi.row_map(hi.silu_f32, outs[0][r], [ins[0][r]])

    hxl.stream(
        blocks.count,
        loads=[(x_slots, blocks.of(X))],
        stores=[(y_slots, blocks.of(Y))],
        compute=compute,
    )
```

### Archetype 2 — 0-Barrier Private-Ring Decode / GEMV (`m <= 4`)
Stage/pack shared activations once before a single `hxl.barrier()`, then split output columns across 6 workers where **each worker drives its own private DMA ring with zero barriers in the K/N hot loop**:
- Keep row accumulators in small constant-indexed `hxl.local` tensors so `codegen_c.py` scalarizes them to SSA `HVX_Vector` locals (zero stack `HVX_Vector[]` arrays).
- Accumulate in IEEE f32 (`Vsf_vadd_VsfVsf`, `Vsf_vmpy_VsfVsf`, `Wsf_vmpyacc_WsfVhfVhf`) to eliminate per-iteration `qf32` conversion and register spills.
- Reference implementation: `matmul.make_decode_kernel` in [kernels/matmul.py](kernels/matmul.py).

### Archetype 3 — Inline HMX IR + HVX Fused Prefill / Matrix Ops
Allocate shared VTCM buffers before `hxl.device_entry(workers=6)`, use `hxl.stream(..., shared=True, early_release=True)` (or explicit `hxl.barrier()` + `with hxl.leader():`), and author arbitrary HMX programs directly in TIRx with `with hxl.hmx_task():`:
```python
with hxl.leader():
    with hxl.hmx_task():
        hxl.hmx.bias_hf(scales.ptr(0, 0))
        with hxl.serial(nr) as r:
            with hxl.serial(nc) as c:
                hxl.hmx.clear_hf()
                # Example fusion: O = D @ O + A @ W without any hardcoded C shim
                hxl.hmx.dot_hf(diag.ptr(r, 0), out.ptr(r * nc + c, 0), 1)
                hxl.hmx.dot_hf(act.ptr(r * nd, 0), wt.ptr(c * nd, 0), nd)
                hxl.hmx.store_hf(out.ptr(r * nc + c, 0))
    hxl.hmx_pop()
```
- W8A8 int8 atomic ops: `hxl.hmx.bias_i8(ptr, bank)`, `hxl.hmx.clear_i8()`, `hxl.hmx.dot_w8a8_64c(act, wt_pair, n_kt)`, `hxl.hmx.dot_w8a8_32c(act, wt, n_kt)`, `hxl.hmx.cvt_ctrl(bank, frac_only=, sat_mode=, retain_acc=)`, `hxl.hmx.cvt_store_u8(out, ctrl)`.
- Full examples: [tests/python/backend/hexagon/codegen/test_inline_hmx.py](../../../../tests/python/backend/hexagon/codegen/test_inline_hmx.py).

### Archetype 4 — Irregular / Sparse / MoE / Paged-KV / Novel Ops
Combine raw VTCM arena overlays, byte-addressed 1D/2D DMA, VTCM gathers/scatters, cache prefetches, and opt-in escape hatches:
```python
@hxl.kernel(allow_extern=True)
def custom_sparse(X: hxl.Tensor((rows, cols), "int32"), Y: hxl.Tensor((rows, cols), "int32")):
    pool = hxl.vtcm_arena(65536, align=2048, name="pool")
    a = pool.view_as((4, 32), "int32", byte_offset=0, name="a")
    b = pool.view_as((4, 32), "int32", byte_offset=2048, name="b")
    hxl.device_entry(workers=6)
    with hxl.leader():
        hxl.l2fetch(hxl.address_of(X[0, 0]), 128, height=4, stride_bytes=128)
        hxl.dma_2d(a.ptr(0, 0), hxl.address_of(X[0, 0]), 128, cols * 4, 128, 4)
        hxl.hexagon.dma_wait(0)
    hxl.barrier()
    with hxl.parallel(4, outline=True) as r:
        off = hi.const_vec([4 * i for i in range(32)])
        hxl.vscatter(hxl.rows(b, r, 1), off, a.vload(r, 0))
        hxl.scatter_release(b.ptr(r, 0))
        # Controlled escape hatch for scalar Q6_R_* intrinsics or custom asm:
        val = hxl.inline_asm_expr("%0 = add(%1, #1)", "=r", r, dtype="int32")
        b.vstore(r, 0, hxl.hvx.Vw_vadd_VwVw(b.vload(r, 0), hxl.hvx.V_vsplat_R(val)))
    hxl.barrier()
    with hxl.leader():
        hxl.dma_1d(hxl.address_of(Y[0, 0]), b.ptr(0, 0), 512)
        hxl.hexagon.dma_wait(0)
    hxl.barrier()
```

---

## 4. SM8750 + Qualcomm SDK Clang 21 Performance & Pitfall Knowledge Base

Every rule below comes directly from SM8750 silicon measurements and disassembly audits:

1. **SDK Clang 21 `pipeline(disable)` pragma trap**
   - *Pitfall*: Combining `#pragma clang loop pipeline(disable)` with `interleave(disable)` or `vectorize(disable)` on the same loop causes Qualcomm SDK Clang 21 to silently drop `llvm.loop.pipeline.disable` from LLVM IR.
   - *Rule*: Always use `hxl.serial(..., pipeline=False, unroll=False)` — `codegen_c.py` emits `#pragma clang loop pipeline(disable) unroll(disable)` alone. Use manual software pipelining (`v_next` preload + `pipeline=False`) when Clang's automatic software pipeliner overflows HVX registers (e.g. weight rescaling).
2. **QFloat (`qf32`/`qf16`) vs IEEE (`sf`/`hf`) discipline**
   - *Pitfall*: `qf32`/`qf16` have no infinity and different bit layout from IEEE `sf`/`hf`. Feeding a `qf32` loop accumulator into `Vsf_*` produces silent NaNs on hardware.
   - *Rule*: Rely on `check_hvx_formats=True` (enabled by default); initialize accumulators with `hxl.hvx.V_vzero()` (valid zero in both formats); convert once after the reduction (`hi.from_qf32` / `Vhf_equals_Vqf16`). For register-tight v79 Decode loops, prefer native v79 IEEE ops (`Vsf_vadd_VsfVsf`, `Vsf_vmpy_VsfVsf`, `Wsf_vmpyacc_WsfVhfVhf`) over `qf32`.
3. **Eliminate vector stack spills (`vmem(r29)`) and isolate worker stack frames (`PM-023`, `PM-024`)**
   - *Pitfall*: Indexing a `hxl.local` vector array with a runtime variable forces `HVX_Vector arr[N]` onto the stack; Python-unrolling multi-tap loops (e.g. `3×3` DWConv) lets Clang LICM hoist 17+ invariant vectors (`8/8` spills); leaving even a tiny HVX zero-fill loop directly inside `_p0_worker` alongside an outlined call forces caller-saved HVX spills across the call (`1/1` spill).
   - *Rule*: Keep loop-carried vector locals constant-indexed so `codegen_c.py` scalarizes them to SSA `HVX_Vector` variables. Use `hxl.serial(..., unroll=False, pipeline=False)` to block excessive LICM hoisting (and prefer `Ww_vaddacc_WwVhVh` + `Vh_vsat_VwVw` for `u8×s8` DWConv). Outline **every** HVX compute/staging loop (`outline=True` / `with hxl.outlined():`) so `_p0_worker` contains only DMA stream orchestration + calls to `0 B`-frame helpers.
4. **Eliminate VTCM scalar-load stalls in hot HVX loops**
   - *Pitfall*: Repeated scalar `memw`/`memuh` reads from VTCM inside an inner HVX loop stall the vector pipe.
   - *Rule*: Either load aligned 128 B vectors with `vload` + `Q6_R_vextract_VR`, or stage small scale tables (e.g. per-group activation scales) into an L1D stack `hxl.local` buffer once outside the inner column loop.
5. **UDMA FIFO serialization & `early_release`**
   - *Pitfall*: All DMAs of one worker share a single FIFO queue; popping an output store at stage 0 (`BARRIER_0`) stalls the entire team behind DDR writes while large weight loads finish.
   - *Rule*: Use `hxl.stream(..., shared=True, early_release=True)` (which pops stores at the last stage `BARRIER_1`, hiding output DDR writes under weight rescale/dequant). When parallelizing output epilogues over small `nc`, prefer `row_parallel` over `col_parallel` to share activation scale loads and avoid 6-way row bank conflicts.
6. **VTCM aliasing safety (`view_as`)**
   - *Rule*: Always carve reused scratchpads via `buf.view_as(...)` rather than ad-hoc casts. `codegen_c.py` tracks `alias_root` and automatically drops `__restrict__` whenever two views of the same pool enter the same function (preventing C11 strict-aliasing UB while keeping `__restrict__` on all disjoint buffers), and `harness` catches cross-view races on the shared `Allocation`.
7. **Harness & host testing discipline**
   - *Rule*: Every non-escape-hatch kernel must pass `kernel.check(...)` with verdict `clean` (including the automatic `0x00`/`0xFF` uninitialized-byte check). For kernels using `hxl.extern` / `hxl.inline_asm*`, isolate the pure-TIRx scheduling/DMA logic so it can be race-checked, and verify the full compiled `.o` with `hexagon-clang -Wall -Wextra` + `inspect_asm` + device reference check.
8. **Measure latency vs. spill removal, and always `scatter_release` after `vgather` (`PM-016`)**
   - *Pitfall*: Chasing `0/0` vector stack spills by shrinking batch size or replacing stack reloads with `R_vextract -> V_vsplat` or duplicated `DW` decoding can regress SM8750 latency by 10–40%; omitting `scatter_release` after a same-thread `vgather` load causes `scatter_unreleased`.
   - *Rule*: Keep batched reductions/LUT gathers (e.g., 8-row Gated RMS, 2-pass worker-private `Y` SwiGLU), always issue `scatter_release` before reusing/returning gather slots, and always pair disassembly audits with same-workload SM8750 timing.
9. **Subnormal-preserving FP32→FP16 narrowing & QFloat pair tie-rounding (`PM-019`, `PM-020`)**
   - *Pitfall*: Scaled `qf16` epilogues silently wipe IEEE binary16 subnormals (`28.8%` loss at fractional scales, triggering large end-to-end LLM KL cliffs); reusing the same LLVM QFloat operand across both halves of a pair narrow drops half-specific tie rounding.
   - *Rule*: Widen half via `* 1.0h` → `qf32` → `sf` before scaling; use either late `Vqf32_vmpy_VsfVsf → W_vcombine_VV → Vhf_equals_Wqf32 → Vh_vdeal_Vh` (cloning identical QFloat inputs via `hi.let(V_equals_V(q))`) or the verified integer RNE formula in `PM-019`, and test fractional scales + `m < 4` short tails (re-DMA trailing rows for exact SSM `StateOut`).
10. **Bandwidth roofline, `L2FETCH`, and fusion discipline (`PM-017`, `PM-018`, `PM-019`, `PM-021`)**
    - *Pitfall*: Lower bpw (2.5-bpw VQ) can invert Decode GEMV into HVX unpack-compute bound (`-7.7%` vs `stock IQ4_NL` at `63.95 GiB/s`); large `L2FETCH` hints can ~2x regress double-buffered UDMA Decode; blindly fusing large ops into an HMX/HVX scheduler (`GDN + Gated RMS`) can regress `+46.4%`; synthetic benchmarks miss existing production downstream fusions.
    - *Rule*: Pair same-source host/skel builds first, verify actual production graph topology & fused signatures before optimizing, default to `L2FETCH` off unless proven by on/off SM8750 A/B, and compare decoupled fast kernels against fused prototypes on full-op silicon timings.
11. **Validate production graph dtypes, cold-DDR full-model transfer, and minimal-set merging (`PM-022`)**
    - *Pitfall*: Host lowering can route ops to unbenchmarked output-dtype branches (e.g., F16 SwiGLU regressing `+40%` / `+568..+572 ms` despite `87/87` bit-exactness); warm-cache isolated wins (`B3b` `456–481 us`) can hit a cold-DDR/SLC floor in full-model Prefill (`639.2–640.8 us` vs. stock `632.6–633.2 us`); multi-op DSO bundles can induce `+100 ms` collateral slowdown on untouched ops.
    - *Rule*: Audit actual lowered full-model dtypes and in-place aliasing (`state_in == state_out`) before authoring or merging, benchmark every newly added dtype branch against same-dtype stock, merge kernels incrementally (minimal verified set), and require full-model interleaved non-profile wall-clock timing plus full per-op profile accounting (including untouched ops) before replacing stock.
12. **HMX `retain_acc` output-queue discipline & barrel-SMT worker count (`PM-025`, `PM-026`)**
    - *Pitfall*: On v79 HMX, `cvt.ub = acc(ctrl)` advances primary (`cols 0..31`) -> secondary (`cols 32..63`) only on `retain_acc=0` (not via `bank >= 2`), so interleaving secondary reads before popping primary corrupts secondary columns; running HVX loops on `workers=1` throttles barrel-SMT HVX to ~`440 MHz` (~1/6 aggregate throughput).
    - *Rule*: Always drain all primary `cvt_store_u8` reads (ending with `retain_acc=0`) before secondary; use `workers=1` **only** for pure-HMX/DMA kernels (`96–105%` Roofline on direct static W8A8 GEMM) and `workers=6` for any kernel executing HVX loops (`Conv2d`, `Split-K`).

---

## 5. Key Files & Verification Commands

| Component | Path |
| --- | --- |
| DSL entry, loops, escape hatches | [lite/entry.py](lite/entry.py) |
| VTCM, arena `view_as`, DMA, gather/scatter, `l2fetch` | [lite/memory.py](lite/memory.py) |
| Inline HMX IR (`hmx_task`, `hmx.*`) | [lite/hmx_ir.py](lite/hmx_ir.py) |
| DMA / HMX pipeline (`stream`, `early_release`) | [lite/pipeline.py](lite/pipeline.py) |
| HVX idioms library | [lite/idioms.py](lite/idioms.py) |
| 541-op HVX/Hexagon ISA table | [hvx/table.py](hvx/table.py) |
| IR contract & HVX format static checker | [lite/contract.py](lite/contract.py), [hvx_check.py](hvx_check.py) |
| Hexagon C11 code generator (`backend="c"`) | [codegen_c.py](codegen_c.py) |
| ASM loop / stack / spill / HMX inspector | [inspect_asm.py](inspect_asm.py) |
| Failure & anti-pattern knowledge base | [knowledge/POSTMORTEMS.md](knowledge/POSTMORTEMS.md) |
| Proven SM8750 operator blueprint library | [knowledge/PROVEN_KERNELS.md](knowledge/PROVEN_KERNELS.md) |
| Runtime shims (parallel, VTCM, DMA, HMX) | [src/backend/hexagon/runtime/](../../../../src/backend/hexagon/runtime/) |
| Reference production kernels | [kernels/flash_attn.py](kernels/flash_attn.py), [kernels/matmul.py](kernels/matmul.py) |

Core verification commands (set `HEXAGON_CLANG` to Qualcomm SDK `hexagon-clang`):
```bash
# Runtime shims (host + DSP syncht + v79 HMX asm)
pytest -v tests/python/backend/hexagon/runtime/test_runtime_shims.py

# Inline HMX IR, agent primitives, HVX format check & inspect_asm
pytest -v tests/python/backend/hexagon/codegen/test_inline_hmx.py \
          tests/python/backend/hexagon/codegen/test_agent_primitives.py \
          tests/python/backend/hexagon/codegen/test_hvx_check_and_inspect_asm.py \
          tests/python/backend/hexagon/codegen/test_codegen_c.py

# Inspect compiled object loops, stack depth, spills, and HMX ops
python -m tvm_tirx.backend.hexagon.inspect_asm path/to/kernel.o --mcpu hexagonv79
```
