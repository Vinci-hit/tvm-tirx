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

# hexagon-lite authoring guide

hexagon-lite (`hxl`) is the source language for Hexagon kernels in this tree. It is
a traced, instruction-level DSL over TIRx, built the way
[tirx-lite](https://github.com/mlc-ai/TIRx-kernels/tree/main/tirx_kernels/tirx_lite)
is built for CUDA: TIRx is the IR, the library is the abstraction, and there are no
tile ops.

```python
# No `from __future__ import annotations` in a kernel module: hxl reads live annotations.
import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi


def make_silu(rows, cols, block=2):
    @hxl.kernel()
    def silu(X: hxl.Tensor((rows, cols), "float32"), Y: hxl.Tensor((rows, cols), "float32")):
        hxl.device_entry(workers=6)                       # 6 HVX threads on SM8750
        x_slots = hxl.vtcm((block, cols), "float32", stages=2)
        y_slots = hxl.vtcm((block, cols), "float32", stages=2)
        blocks = hi.row_blocks(rows, block)               # this worker's row blocks

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                hi.row_map(hi.silu_f32, outs[0][r], [ins[0][r]])

        hxl.stream(blocks.count, loads=[(x_slots, blocks.of(X))],
                   stores=[(y_slots, blocks.of(Y))], compute=compute)

    return silu


report = make_silu(13, 64).check(inputs, reference)   # races, DMA protocol, numerics
```

`@hxl.kernel` returns an `hxl.Kernel`: `.func` is the TIRx `Function` (what the
harness and the compiler read), `.check(inputs, expected)` / `.run(inputs)` run the
correctness harness with the kernel's team size, `.compile()` / `.llvm_ir()` build
for the chip (default `qcom/sm8750`).

## Three layers

| Layer | hexagon-lite | tirx-lite (CUDA) |
| --- | --- | --- |
| Instructions, 1 call = 1 instruction | `hxl.hvx.*` (541 HVX/cache rows), `hxl.hexagon.*` (DMA, HMX, cache), `hxl.hmx.*` (inline HMX IR ops) | `txl.ptx.*`, `txl.cuda.*` |
| Primitive: entry & control | `@hxl.kernel`, `device_entry(workers=)`, `worker_id()`, `num_workers()`, `barrier()`, `leader()`, `parallel(n, outline=)`, `serial(..., unroll=, pipeline=, outline=)`, `outlined()`, `hmx_task()`, `hmx_pop()`, opt-in `extern()` / `inline_asm()` / `inline_asm_expr()` | `@txl.kernel`, `device_entry(launch=)`, `cta_id()`, `specialize` |
| Primitive: memory | `vtcm(shape, dtype, stages=, align=, pitch=)`, `vtcm_arena(nbytes)`, `buf.view_as(shape, dtype, byte_offset=)`, `hmx_tiles(count, stages=)`, `vtcm_budget()`, `vtcm_bytes(...)`, `buf[stage]`, `vload/vstore/vloadu/vstoreu/load/store/ptr`, `rows(...)`, `view.take(...)`, `dma(dst, src)`, `dma_1d(...)`, `dma_2d(...)`, `buf.vgather(...)`, `vscatter(...)`, `scatter_release(...)`, `l2fetch(...)` | `smem_pool().alloc`, `tile[stage]`, `ptr_to`, `mma_desc` |
| Primitive: pipeline | `stream(n, loads=, stores=, compute= \| stages=[...], depth=, shared=, early_release=)`, `stage(work, before=, after=)`, `copies(n, dst=, src=)` | `RingState`, `Pipeline`/`PipelineState` |
| Library & verification | `hxl.idioms`, `hxl.check_contract`, `hxl.check_hvx_formats`, `codegen_c` (`backend="c"`), `inspect_asm` | `txl.idioms` |

Primitives exist only for what the ISA has no word for. Everything else is either
an instruction or an idiom: a plain Python function over instructions whose
docstring lists the exact sequence it expands to. For SM8750 v79 performance tuning
rules, operator archetypes, and the 4-stage agent workflow, see
[../AGENT_PLAYBOOK.md](../AGENT_PLAYBOOK.md).

## Authoring contract

Checked when the kernel is traced (`hxl.contract` and `hxl.check_hvx_formats`); a
violation raises `hxl.ContractError` or `hxl.HVXFormatError` with the source line.

- DDR (`global` scope: the kernel's tensor parameters) is reached only by DMA.
  Compute reads and writes VTCM (`hxl.vtcm`) or registers (`hxl.local`).
- No tile ops; `call_extern` / `inline_asm*` escape hatches are rejected by default
  so the harness sees all work, and may be enabled explicitly via
  `@hxl.kernel(allow_extern=True)` (DDR and VTCM rules remain enforced).
- VTCM sizes are static and must fit the chip (shared + workers x private). Reuse
  dead VTCM space via `hxl.vtcm_arena` / `buf.view_as(...)` at zero extra VTCM cost.
- Vector accesses are aligned `vmem`: the element index is a multiple of the lanes
  (32 for f32, 64 for f16). `hxl.vtcm` pads every row to whole vectors, so any row
  width works; a masked `vmem` store (`vmem_QRIV`) may only target VTCM. The
  unaligned form is asked for by name (`vloadu` / `vstoreu`, one `vmemu`) and must
  stay inside its row.
- `vgather`, `vscatter`, and inline HMX (`hxl.hmx.*`) operands must reside in VTCM.
- HVX QFloat (`qf32` / `qf16`) and IEEE float (`sf` / `hf`) vectors must not be
  mixed without explicit conversion (`Vsf_equals_Vqf32` / `Vhf_equals_Vqf16`), and
  raw QFloat VTCM buffers cannot be DMA'd directly to IEEE DDR outputs.

## Primitives

**entry.** `hxl.device_entry(workers=N)` opens the team: everything after it runs on
every worker (SPMD, like a CUDA block whose threads are the HVX hardware threads).
`hxl.worker_id()` is `threadIdx.x`; `hxl.barrier()` is `__syncthreads()`. VTCM
allocated *before* the entry is shared by the team; *after* it, private per worker.
`with hxl.leader():` runs its body on worker 0 only, with no barrier (`if
(threadIdx.x == 0)`): what one thread does for all, such as shared DMA or driving
HMX. `with hxl.parallel(n) as i:` shares a loop: each worker runs a contiguous chunk
of the iterations (an OpenMP `for` inside the region, llama.cpp's range from `ith` /
`nth`), with no barrier at the end. For one worker both are plain code. A barrier or
a shared loop inside `hxl.leader()` is rejected when the kernel is traced: the rest
of the team never gets there. A kernel's ABI is its function's annotated parameters.
When the tensors depend on how the kernel is made (an optional weight, one input or
two), `hxl.kernel(operands={"X": hxl.Tensor(...), ...})(fn)` gives the ABI as a dict,
in ABI order, and calls `fn` with the tensors by name, so `fn` can give the optional
ones a default of `None`.

**memory.** `hxl.vtcm((block, cols), "float32", stages=2)` gives a buffer with a
leading stage axis; `buf[s]` is one stage, `buf[s][r]` one row. Each row is padded
to whole 128-byte vectors (llama.cpp's `hex_round_up(row_size, 128)`): `buf.shape`
stays `(stages, block, cols)` and `buf.pitch` is the padded row, so a row of 100
floats takes 128 and its last vector never reaches the next row. `buf.vload(r, c)`
and `buf.vstore(r, c, v)` are one aligned `vmem` each (the value is reinterpreted to
the buffer's element type, so qf32 or integer results store without a cast);
`buf.vstore(r, c, v, count=k)` writes only the first `k` elements
(`vmem_QRIV(Q_vsetq_R(k * size), ...)`, llama.cpp's `hvx_vec_store_a`), and
`buf.vstore(r, c, v, mask=q)` the elements that any predicate `q` names.
`buf.vloadu(r, c)` and `buf.vstoreu(r, c, v)` are the same vector at any element,
one `vmemu` each, for a position that the data's shape decides and not the vector
size (see "Unaligned vectors" below).
`hxl.rows(t, r0, n, cols=(c0, w))` names `n` rows of a tensor or view;
`hxl.dma(dst, src)` emits one `dma_push` whose strides, row size and row count come
from the two views, so they cannot disagree. `n` and `w` may be run-time values (the
short last block of a tensor); a run-time width must be the same expression on both
sides. A column window that is known when the kernel is traced must lie inside the
row. `view.take(first, n, cols=(c0, w))` is a window of a window, counted from the
view's own first row and column: how a copy in blocks steps through any view.
`hxl.hmx_tiles(count, stages=)` is a `(count, 1024)` fp16 buffer of HMX
tiles, 2048-byte aligned in the VTCM arena; `buf.ptr(i, 0)` is tile `i` as
`hmx_push` takes it.

**The VTCM budget.** SM8750 has 8 MiB of VTCM for the whole kernel: every
`hxl.vtcm` buffer, a per-worker one times the workers. `@hxl.kernel` adds them up
when it traces and raises `hxl.VTCMOverflowError` (a `ValueError` that names the
three largest buffers and carries the `session`, whose `vtcm_report()` lists all of
them) for a kernel that asks for more than the target has. That check costs nothing
and needs no device, but it only sees the shape the kernel was built at: a buffer
that holds all of an operand passes at a test's shape and fails at a model's. So a
buffer must not grow with a tensor dimension. A kernel whose operand outgrows VTCM
cuts it into blocks and sizes the blocks to the budget before it allocates anything,
as llama.cpp solves its chunk sizes on the host (`htp-kparams.cpp`):
`hxl.vtcm_budget()` is the bytes to plan with (the target's capacity less
llama.cpp's 128-byte guard), `hxl.vtcm_bytes(shape, dtype, stages=, align=)` and
`hxl.hmx_tiles_bytes(count, stages=)` are what the same `hxl.vtcm` / `hxl.hmx_tiles`
call will take. `kernels/matmul.py` (`layout`, `hmx_layout`) is the example: a block
of activation rows resident at a time, all of the weights streamed under each block.
`tests/python/backend/hexagon/lite/test_perf_shapes.py` builds every kernel at the
shapes of llama.cpp's `test-backend-ops perf` and checks the budget: a kernel is
done when its cases there fit, not when its harness cases pass.

`buf.vgather(r, c, region, offsets)` is one `vgather` into the vector at `(r, c)`:
lane `i` gets the element `offsets[i]` bytes into `region`, an `hxl.rows` view of
VTCM. It is to the gather what `hxl.dma` is to the DMA descriptor: the base address,
the limit `Mu` (the view's last byte; a lane whose offset lies past it keeps what it
held) and the form (`vgather_ARMVw` with 32 word offsets for 4-byte elements,
`_ARMVh` with 64 halfword offsets for 2-byte ones, `_AQRM..` with `mask=`) come from
the two views. `hxl.vtcm(..., pitch=p)` sets the distance between rows instead of
padding them to vectors, for a buffer that only DMA and gathers address: the lanes of
a gather down a column are one pitch apart, and llama.cpp keeps that off a multiple
of the vector size ("pad row pitch by 1 element to avoid VTCM bank conflicts").

**pipeline.** `hxl.stream(n, loads=[(slots, src)], stores=[(slots, dst)],
compute=fn, depth=2)` is llama.cpp's `dma_pipe_*_run`: tasks `0..n-1` move
DDR -> VTCM -> HVX -> VTCM -> DDR through a ring of `depth` slots. `src(t)` and
`dst(t)` return the DDR rows of task `t`; `compute(t, ins, outs)` gets the stage
views. The protocol issues every push and pop (dummy pushes keep the pops uniform),
so a missing pop, a reused in-flight slot or a missing flush cannot be written.
Loads only (reductions) and stores only (generators) are the same call. `src(t)`
may read memory: `get_rows` loads its row index from VTCM inside `src`, so each DMA
descriptor takes a data-dependent source row.

`hxl.copies(n, dst=, src=, in_flight=8)` is the ring without slots, for copies that
need no compute (same-type `get_rows` and `set_rows`, the pieces of a fill): one push
per task, then `dma_wait(in_flight)` so at most `in_flight` jobs are outstanding (the
queue holds 255), then a flush. It is llama.cpp's push-until-full loop.

With `stages=[f0, f1, ...]` instead of `compute=` the stream is a software
pipeline: stage `k` of task `t` runs in iteration `t + k`, and an iteration runs
its stages in order, stage 0 of the newest task first. A stage typically starts an
asynchronous HMX job that a later stage of the same task pops, so HMX works on
task `t` while HVX finishes older tasks (llama.cpp's `hmx_f16_mm_2d_pipelined`).
A task keeps its slots from its first stage to its last, so `depth >= len(stages)`;
its store and refill are pushed after its last stage. HMX jobs retire in push
order like DMA jobs, so the pops of a kernel's own jobs line up by construction.
A slot is free for the next DMA only when its task is done, so the default
`depth = len(stages) + 1` lets each load run under the iteration before it.

`shared=True` runs one stream for the whole team instead of one per worker: the
slots are shared VTCM, worker 0 issues every DMA push and pop, and every worker runs
every stage and does its share of it (`hxl.parallel`). What worker 0 alone does
around a stage goes into the stage's hooks, `hxl.stage(work, before=, after=)`:
`before` waits for what the stage reads (`hmx_pop`), `after` starts what consumes
its results (`hmx_push`). The protocol puts one barrier in front of each stage,
with `before` ahead of it and the `after` of the stage that just ended behind it:

```
for i in range(n + K):                  # K stages
    for k in range(K):                  # stage k runs task t = i - k
        worker 0:  before_k(t)          # k == 0: first the DMA pops of task i
        barrier
        worker 0:  after_(k-1)(t + 1)   # k == 0: after_(K-1)(i - K), then that
                                        #   task's stores and the refill of its slots
        everyone:  work_k(t)
worker 0:  dma_flush()
barrier                                 # the stream is over for everyone
```

So the team meets once per stage, where llama.cpp's `work_queue_run` forks and joins
around each one, and the barrier between the team's tiles and the job that reads
them, or between a pop and the team's reads, is not the kernel's to forget. A task's
stores are pushed one barrier after its last stage, so a shared stream needs
`depth >= len(stages) + 1`. In a stream per worker the hooks just run around their
stage, in order.

The HMX matmul is two stages, with the job's output tiles double-buffered:

```python
out = hxl.hmx_tiles(mt * nc, stages=2)                    # job t writes out[t % 2]

def start(t, ins, outs):                                  # worker 0: HMX job t
    hxl.hexagon.hmx_push(out[t % 2].ptr(0, 0), act.ptr(0, 0), ins[0].ptr(0, 0),
                         scales.ptr(0), mt, nc, kt)

def wait(t, ins, outs):                                   # worker 0, an iteration later
    hxl.hexagon.hmx_pop()

def convert(t, ins, outs):                                # the team: tiles -> f32 rows
    hi.rows_from_tiles(outs[0], out[t % 2], mt, nc, parallel=True)

hxl.stream(n_chunks, loads=[(w_slots, weights)], stores=[(y_slots, results)],
           stages=[hxl.stage(after=start), hxl.stage(convert, before=wait)],
           depth=3, shared=True)
```

One output buffer instead of two still produces the right numbers in the
interpreter (HMX output lands at its pop), but the harness reports the HMX write
racing the HVX read of the previous result. With quantized weights stage 0 has work
of its own: the team dequantizes the chunk into fp16 tiles, and `after` pushes the
job that reads them. Flash attention is three stages with two HMX jobs per KV block:

```python
stages=[hxl.stage(transpose_k, after=start_qk),           # K tiles; then S = Q K^T
        hxl.stage(softmax, before=wait, after=start_pv),  # P and V tiles; then P V
        hxl.stage(accumulate, before=wait)]               # o = alpha * o + P V
```

## HMX and the team

The chip has one HMX unit and one job queue, next to six HVX threads that each have
their own DMA queue. llama.cpp drives HMX from one thread and fork-joins the HVX
threads around each job for the dequantization and the tile conversions
(`work_queue_run`); a kernel here does the same in SPMD form. Worker 0 pushes and
pops every job, the team writes the operand tiles and reads the results with
`hxl.parallel` (or `parallel=True` on the conversions), and a barrier hands the work
over each time: one between the team's writes and the push, one between the pop and
the team's reads. In a shared stream that is the stage hooks (push in `after`, pop
in `before`) and the protocol's one barrier per stage: two per chunk for the matmul,
three per KV block for flash attention. Outside a stream it is `with hxl.leader():`
and `hxl.barrier()` by hand, as for the query tiles ahead of attention's KV loop.
Any worker may push or pop, and a pop retires the oldest job whoever pushed it, but
the runtime does not lock the queue: two workers that use it with no barrier in
between race on it. The harness reports each of these mistakes:

| Mistake | Finding |
| --- | --- |
| a push inside the stage (under `hxl.leader()`) instead of in its `after`: no barrier since the team's operand writes | `read_write` on the operand (HMX reads it at the push) |
| a pop inside the stage instead of in its `before`: no barrier ahead of the team's reads | `write_read` on the output tiles |
| every worker pushes or pops (neither a hook nor `hxl.leader()`) | `hmx_queue_race` |
| one operand or output buffer for the two jobs in flight | `read_write` or `write_read` on it |
| a job never popped, or popped twice | `hmx_outstanding_at_exit`, `hmx_pop_empty` |
| more than 16 jobs outstanding | `hmx_queue_overflow` |

### Inline HMX IR, C Backend & Agent Closed-Loop Inspection

Instead of calling one of the legacy hardcoded matmul shims (`hmx_push*`), new HMX
kernels and fusions should open `with hxl.hmx_task():` and emit atomic HMX IR ops
(`hxl.hmx.bias_hf`, `clear_hf`, `dot_hf`, `store_hf`, `bias_i8`, `clear_i8`,
`dot_w8a8_64c`, `dot_w8a8_32c`, `cvt_ctrl`, `cvt_store_u8`), retired with
`hxl.hmx_pop()`. In `backend="c"`, `codegen_c.py` outlines the task body into a
`-mhmx` function with `__restrict__` VTCM pointers and submits it through
`tirx_hexagon_hmx_push_fn`; the host harness simulates the exact HMX accumulator,
bias banks, and FIFO race model.

For SM8750 peak performance, export kernels with
`linker.export_objects(..., target="qcom/sm8750", backend="c")` (Qualcomm SDK
`hexagon-clang`), then inspect stack depth, hardware-loop packet counts, vector
spills, and HMX instruction counts with
`python -m tvm_tirx.backend.hexagon.inspect_asm <obj> --mcpu hexagonv79`. See
[../AGENT_PLAYBOOK.md](../AGENT_PLAYBOOK.md) for full patterns and tuning rules.

## Idioms (`hxl.idioms`)

- f32 through qf32: `add_f32 sub_f32 mul_f32 max_f32 neg_f32 mac_qf32 to_qf32 from_qf32`
- f16, 64 lanes of IEEE half arithmetic (v79): `add_f16 sub_f16 mul_f16 splat_f16`
- constants and lanes: `splat_f32 zero lane0`, and `const_vec(values, dtype)`, a
  vector literal: one value per lane, known when the kernel is traced (the offsets of
  a gather, rope's frequencies, a lookup table). No instruction: the compiler puts the
  128 bytes into the object's constant data, like llama.cpp's `static const` tables.
  `leading_lanes(count, dtype)` is the predicate of the first `count` lanes for a
  count that is a run-time value: a splat and a compare with the lane numbers, right
  for none of the lanes, some or all (`Q_vsetq_R` cannot say "all", `Q_vsetq2_R`
  cannot say "none"). `one_lane(i, dtype)` is the predicate of lane `i` alone, the
  same way
- f16 <-> f32: `f16_to_f32 f32_to_f16` (element order) and
  `f16_to_f32_shuff f32_to_f16_shuff` (even and odd elements, no shuffle instruction:
  right whenever the computation in between is lane-wise)
- reductions over the 32 lanes, the result in every lane: `reduce_sum_f32
  reduce_max_f32`, and `reduce_argmax_f32(value, index)`, the largest value with the
  index that came with it (of equal ones the smallest index). Along the lanes:
  `prefix_sum_f32` (lane `k` gets the sum of lanes 0 to `k`) and
  `splat_lane_f32(v, lane)` (one lane in every lane)
- math (ports of llama.cpp `htp/hvx-*.h`): `exp_f32 inverse_f32 rsqrt_f32 sqrt_f32
  log_f32 erf_f32 sincos_f32 floor_f32 truncate_f32 ceil_f32`, and `div_f32`, a
  multiply by `inverse_f32_guard` (a division by zero gives 0)
- activations: `sigmoid_f32` (llama.cpp's fast sigmoid with its range guard;
  `fast_sigmoid_f32` is the part without), `silu_f32 tanh_f32 gelu_f32 gelu_quick_f32`
  on top of it, `gelu_erf_f32 softplus_f32`, and the ones that are a few bit or compare
  instructions: `abs_f32 neg_f32 relu_f32 step_f32 sgn_f32 clamp_f32 leaky_relu_f32
  min_f32 max_f32`. `scale_offset_f32(x, scale, offset)` is one multiply and add, and
  `clamp_f16_f32` saturates f32 lanes to the f16 range before they are narrowed. On
  f16 lanes, 64 per instruction: `abs_f16 neg_f16 relu_f16 step_f16 clamp_f16`. A
  scalar argument (a bound, a slope, a scale) is a Python float or a float32 scalar
  parameter of the kernel
- lanes: `deinterleave_f32` / `interleave_f32` (even and odd elements of 64, one
  `vdeal` / `vshuff` of words), `rotate_f32(x0, x1, c, s)` (rope's rotation) and
  `fwht32_pair(a, b, scale)` (the Walsh-Hadamard transform of two vectors at once:
  five levels of two `W_vshuff_VVR`, a qf32 add and a subtract)
- rows: `row_map(fn, out, ins)` and `row_reduce(fn, init, ins, outs=())` loop over the
  vectors of one VTCM row of any width. The last, partial vector is computed whole
  (its lanes past the row hold padding) and stored masked; in a reduction those lanes
  keep the old accumulator (`V_vmux_QVV` with `Q_vsetq_R`), so any lane-wise `fn` is
  exact, whatever its neutral element. `compute="float32"` lets `fn` see f32 vectors
  for f16 and bf16 rows: with only 16-bit rows the halves are the even and odd
  elements (no shuffle; a bf16 is the high half of an f32, so its even elements are
  a shift and its odd ones a mask, and it goes back rounded to nearest even with
  integer operations, ggml's `ggml_compute_fp32_to_bf16` to the bit), next to f32
  rows they are elements 0-31 and 32-63.
  `row_map(..., index=True)` calls `fn(i, *vectors)` with the row element that is in
  lane 0, for a function of the position; `row_reduce` with a tuple for `init` folds
  several accumulators in one pass (`fn` gets the tuple and returns one), and with
  `ordered=True` it hands `fn` the row in element order, f16 rows included (a scan,
  an argmax). `store_all(view, v)` stores one vector everywhere in a VTCM view
  (llama.cpp's `hvx_splat_a`: the tile of a fill), `store_lane(view, i, v)` one
  element of a row (a result that is one number per row), `repeat_row(row, n, reps)`
  repeats a row's first `n` elements along it with unaligned stores
  (`repeat_pitch(n, reps, dtype)` is the row length that takes), and
  `fwht_row(dst, src)` is the Walsh-Hadamard transform of a row of a power of two of
  elements
- work: `split(n)`, `row_blocks(rows, block)`; `blocks.of(tensor, cols=)` is the
  window of block `t`, all columns or a column window (one half of a GLU's rows), and
  `blocks.per_row(tensor)` the block's elements of a 1-D tensor with one number per
  row
- copies: `copy_shared(dst, src)` (worker 0 copies into shared VTCM, the team waits
  at a barrier), and three that are DMA alone, each ending in a `dma_wait(0)`:
  `copy(dst, src)` (a window from a window, in blocks of at most 65535 rows),
  `copy_wrapped(dst, src, origin)` (the source read cyclically in both directions,
  cut into runs by `wrap_runs`) and `fill(dst, tile)` (a window written from a tile
  of one value, split over the team)
- HMX: `tiles_from_rows(tiles, src, row_tiles, col_tiles, transpose=, index=)` and
  `rows_from_tiles(dst, tiles, row_tiles, col_tiles, index=, combine=)` convert VTCM
  rows to and from fp16 tiles (llama.cpp's `hmx_f16_transfer_act` / `_output`);
  `parallel=True` splits the tile row pairs over the team.
  f32 rows convert through qf32 with no shuffle (`tile_pair_from_f32` /
  `f32_from_tile_pair`); f16 rows interleave a row pair with one `vshuff`; with
  `transpose=True` f16 rows become the tiles of their transpose (K for `Q K^T`) by a
  32 x 32 word transpose, `transpose_words_32`, five `vshuff` rounds per tile pair.
  `index(r, c)` places tile `(r, c)` (e.g. column-major for V), and `combine(old, new,
  row)` folds a result into the rows instead of overwriting them (`o = alpha * o +
  P V`).
- quantized weights: `dequant_tile(dst, i, src, r, fmt)` turns one `q4_0` / `q8_0`
  tile into an fp16 HMX tile: nibbles split with `vand` / `vlsr`, then per int8 plane
  `tile_pairs_from_i8` (`vunpack`, a `vdeal` of words, `vconv`, a qf16 multiply by
  `tile_scales`); no table, no gather.
- HMX jobs: `hmx_scales(buf, scale=)` fills the per-column scales, and `hmx_matmul`
  is one synchronous job (push, then pop); a pipelined kernel pushes in one stage of
  a staged stream and pops in a later one (on a team: in their `after` and `before`).

## Rows that end mid-vector

A row of 100 floats is three vectors and 4 elements. The kernel loads the fourth
vector whole (it lies in the row's padding), computes on all 32 lanes, and must keep
the 28 garbage lanes out of every result: a masked store, and no reduction or
cross-lane move over them. The row loops do both. The harness checks the rest: VTCM
that nothing has written starts as `0x00`; when a run reads such bytes, it runs the
kernel again with them `0xFF` (NaN in every float format) and reports
`uninitialized_dependency` for each output that changes. A sum over the unmasked
padding is right in the first run (zeros), so the numbers alone would not show it.

## Gathers

`vgather` is an indexed load of a whole vector, VTCM to VTCM: 32 or 64 elements from
anywhere in a region, one instruction. With offsets a row apart it reads a column,
which is how a tile is transposed (`cpy` of a permuted tensor, below):

```python
staged = hxl.vtcm((tile_rows, tile_cols), dtype, stages=2, pitch=tile_cols + 1)
turned = hxl.vtcm((tile_cols, tile_rows), dtype, stages=2)
down = hi.const_vec([i * staged.pitch * size for i in range(lanes)], "int32")

def transpose(t, ins, outs):                    # nr x nc: this tile, maybe a short one
    with hxl.serial((nr + lanes - 1) // lanes) as g:        # a vector of source rows
        with hxl.serial(nc) as j:                           # a column: a row of the result
            column = hxl.rows(ins[0], g * lanes, hxl.min(lanes, nr - g * lanes), cols=(j, 1))
            outs[0].vgather(j, g * lanes, column, down)
    hxl.hexagon.scatter_release(outs[0].ptr(0, 0))          # llama.cpp's hvx_gather_sync

hxl.stream(count, loads=[(staged, src)], stores=[(turned, dst)], compute=transpose)
```

Gathers (and scatters) run in the background, like DMA and HMX jobs. An HVX load of
a gather's destination waits for it; scalar code, DMA, HMX and other workers do not,
so `scatter_release` goes between the gathers and whatever reads their result or
overwrites their source. The harness models each gather as an asynchronous actor:

| Mistake | Finding |
| --- | --- |
| no `scatter_release` before the stream stores the tile and refills its source | `scatter_unreleased`, `write_read` on the result, `read_write` on the source |
| offsets in elements instead of bytes | `mismatch` |
| a region that ends early, so lanes are left out | `uninitialized_dependency`, `mismatch` |
| a region or destination in DDR | rejected when traced (`buf.vgather`), or `gather_not_vtcm` from the contract for a bare `hxl.hvx.vgather_*` |

Offsets of 2-byte elements are 16 bits: `buf.vgather` rejects a region that may span
more than 32768 bytes (llama.cpp's bound), so give a run-time row count a static
bound (`hxl.min(64, ...)`).

## Copies and fills by DMA alone

A 2-D DMA descriptor is a window copy: a row count, a row size, and a stride of its
own on each side. An operator that only moves data is therefore some windows of the
result written from some windows of the source, and `hi.copy(dst, src)` writes one
(in blocks of rows when it has more than the 65535 a descriptor can count):

| Operator | Windows |
| --- | --- |
| `cpy` of one type | all of `Y` from all of `X` |
| `concat` | each input into its part of `Y` |
| `roll` | `X` cut where it wraps: two runs of rows x two of columns |
| circular `pad` | the same with a larger `Y`: three runs x three for a border no wider than `X` |
| `fill` | `Y` from a VTCM tile of one value |
| zero `pad` | `X` into the interior of `Y`, and up to four border windows from a tile of zeros |

`hi.copy_wrapped(dst, src, origin=(r, c))` is the cyclic read: `dst[i, j] =
src[(r + i) mod R, (c + j) mod C]`. `hi.wrap_runs` cuts each axis where the source
wraps, and each pair of a row run and a column run is one window copy. So `cpy`,
`concat`, `roll` and the circular `pad` are DDR to DDR descriptors from one thread,
with no VTCM, no HVX and no team. In CUDA terms the DMA engine is a strided `memcpy`
that runs beside the kernel, and these kernels only queue copies.

`hi.fill(dst, tile)` uses the other freedom of a descriptor: its two sides need not
have the same stride. A tile that holds one value reads as rows of any width, so one
descriptor writes `tile // width` rows of the window from the tile's first elements,
and a row wider than the tile goes in tile-sized pieces. The tile is a 1-D VTCM
buffer that `hi.store_all(tile, hi.splat_f32(v))` fills once, which is the only HVX
work. The pieces are split over the team, each worker with a tile of its own
(llama.cpp's `fill_thread_contiguous`, 16 KiB at most); many jobs that read the same
bytes do not race.

The symbolic check proves every descriptor of the one-thread kernels in range and in
bounds, for tensors too large to run (100000 rows are two descriptors). It does not
bound a team's worker id yet, so it proves `fill` for one worker and leaves a team's
`fill` to the run.

```python
hxl.device_entry(workers=workers)
tile = hxl.vtcm((elems,), dtype)                 # after the entry: one per worker
hi.store_all(tile, hi.splat_f32(value))
hi.fill(hxl.rows(Y, 0, rows), tile)              # this worker's share of the pieces
```

| Mistake | Finding |
| --- | --- |
| only the tile's first vector stored | `uninitialized_dependency` (the jobs read all of it) |
| one tile for the team, stored by every worker | `write_write`, `write_read` on the tile |
| a border window of `pad` left out | `mismatch`: the tests hand `Y` over holding other data |
| `set_rows` with one index twice | `write_write` on `Y` when the two DMA jobs are in flight together, on one queue too |
| a `set_rows` index out of range | `out_of_bounds` |

## Unaligned vectors

`vmemu` moves a vector at any byte. A kernel needs it where a position follows from
the data's shape: the repetitions of a 7-element row start at elements 7, 14, 21.
`buf.vloadu` and `buf.vstoreu` are that instruction (where the compiler can prove the
element a multiple of the lanes it emits the aligned `vmem`). A `vmemu` store has no
masked form: all 128 bytes are written, so the bytes behind the ones that matter
must be free to overwrite. Two rules do that:

- store in rising order, so each store covers what the one before spilled;
- give the row room for the last store: a `pitch=` of whole vectors, longer than the
  data.

`hi.repeat_row(row, n, reps)` follows both. It doubles what is in place: with `f`
elements there, the next `min(f, n * reps - f)` are a copy of the row's start, `f`
elements further on, one aligned load and one unaligned store per vector.

```python
pitch = hi.repeat_pitch(cols, reps, dtype)       # the data, plus room for the last store
y_slots = hxl.vtcm((block, cols * reps), dtype, stages=2, pitch=pitch)

def compute(t, ins, outs):
    with hxl.serial(blocks.nrows(t)) as r:
        hi.row_map(lambda v: v, outs[0][r], [ins[0][r]], cols)   # X's row, at the start
        hi.repeat_row(outs[0][r], cols, reps)                    # then along the row
```

The cost follows the row's length and not the unit, about `n * reps / lanes +
log2(reps)` stores: one element broadcast to a thousand is ten passes and 36 stores,
with no special case (llama.cpp's `repeat_fill_vtcm_same` copies the unit `reps`
times and has a splat for a unit of one). The harness interprets a `vmemu` at its
exact bytes:

| Mistake | Finding |
| --- | --- |
| runs stored in falling order: a store spills into what is in place | `mismatch` |
| no room in the row for a vector | rejected when traced if the element is static, else `out_of_bounds` |

## Element-wise ops are rows of a table

The unary ops, the binary ops and the gated units (GLU) of ggml-hexagon are one
kernel: a stream over row blocks and one `row_map` per row. Only the function on
vectors differs. So an op is a row of a table (`UNARY` and `BINARY` in
`kernels.elementwise`, `GLU` in `kernels.glu`): that function, next to the numpy
reference the harness compares it with. No op adds a primitive.

```python
UNARY = {
    "relu": Op(hi.relu_f32, lambda x: np.maximum(x, 0), f16=hi.relu_f16),
    "gelu": Op(hi.gelu_f32, _gelu),
    "exp": Op(_exp, np.exp, saturate=True),
    "clamp": Op(hi.clamp_f32, np.clip, f16=hi.clamp_f16, params=("min", "max")),
    ...
}
```

A new op is a new row. ggml's hardswish, which ggml-hexagon does not have, is nine
instructions for a vector:

```python
UNARY["hardswish"] = Op(
    lambda x: hi.mul_f32(x, hi.clamp_f32(hi.scale_offset_f32(x, 1 / 6, 0.5), 0.0, 1.0)),
    lambda x: x * np.clip(x / 6 + 0.5, 0, 1),
)
```

The rest follows from the row:

- Row types. The `f32` function runs whatever the rows hold (`compute="float32"`:
  f16 and bf16 rows are widened and narrowed around it), also when `X` and `Y`
  differ in type. If the op has an `f16` function and every row is f16, that one runs instead,
  on 64 elements per instruction and with no conversion: `abs neg relu step clamp sqr
  cpy`, and `add sub mul`.
- A fused scale and bias, `make_unary(op, ..., pre=(s, b), post=(s, b))`: `post_s *
  op(pre_s * x + pre_b) + post_b`, llama.cpp's `HTP_UNARY_FLAG_SCALE_BIAS`. The same
  kernel with a `scale_offset_f32` on each side of the function, for any op
  (llama.cpp has a second pair of row functions for each of eight ops).
- Saturation. An f16 result that can leave the f16 range (`saturate=True`: `exp`,
  `softplus`, `gelu_erf`, `leaky_relu`; and anything fused) is clamped to +-65504
  before it is narrowed, as llama.cpp does, so the row holds the largest f16 and not
  an infinity.
- Scalar parameters (`params=`: ggml's `op_params`) are checked against the row's
  names when the kernel is made.
- GLU, `Y = act(x) * g`: the row of the activation and one more multiply
  (`swiglu geglu geglu_quick geglu_erf reglu sigmoid`), or its own function
  (`swiglu_oai`, `swiglu_clamp`: `x` capped from above and the gate clamped first).
  `x` and `g` are two tensors, or with `halves=True` the two halves of each row of
  one, loaded as two column windows, `blocks.of(XG, cols=(0, cols))` and
  `cols=(cols, cols)`: each DMA row moves `cols` elements, with the full row as its
  source stride. The row is passed once whatever the op (llama.cpp's `swiglu_oai` is
  six loops over the row).

HVX instructions per vector of 32 elements, as traced (the constants are splatted
once, outside the loop; a load and a store come on top):

| Op | Instructions | Built from |
| --- | --- | --- |
| `abs` `neg` `relu` | 1 | a `vand`, `vxor` or `vmax` |
| `step` `sqr` | 2 | compare and `vmux`; one qf32 multiply |
| `scale` | 3 | qf32 multiply, add, conversion |
| `clamp` `leaky_relu` | 4 | compares and `vmux` |
| `sgn` | 5 | |
| `div` | 22 | `inverse_f32` (17), its guard, a multiply |
| `ceil` | 25 | `floor_f32` (20) |
| `sqrt` | 28 | `rsqrt_f32` (26) and a multiply |
| `log` | 41 | exponent and mantissa split, a degree-8 Horner |
| `sigmoid` | 56 | `fast_sigmoid_f32` (52) and its guard |
| `silu` `gelu_quick` `tanh` | 58, 60, 61 | `sigmoid` |
| `gelu` | 66 | `sigmoid` of a cubic |
| `exp` | 73 | `exp_f32` (71) and the overflow guard |
| `softplus` | 116 | `exp_f32` and `log_f32` |
| `gelu_erf` | 135 | `erf_f32`: `inverse_f32`, a degree-5 Horner, `exp_f32` |

Two choices keep the common activations short. `sigmoid_f32` is llama.cpp's fast
sigmoid, not `1 / (1 + exp(-x))`: `e**x = 4**(n + f)`, a rational form for `4**f`
and `2n` added to the exponent bits, so one `truncate_f32` and one `inverse_f32` and
no `exp` (52 instructions instead of 91). Past +-87 it has no meaning, so
`sigmoid_f32` puts 1 and 0 there. `gelu_f32` is `x sigmoid(x (c0 x^2 + c1))`,
the form llama.cpp uses inside GEGLU. Its unary GELU is `0.5 x (1 + tanh(u))`, the
same value through a tanh that is itself made from the sigmoid: 77 instructions
instead of 66.

The tests hold every kernel to numpy in float64, within `rtol=1e-5, atol=2e-6` on
f32 rows and `rtol=2e-3, atol=2e-3` on f16 rows. Measured on inputs of a few units,
`sigmoid` is within 6e-6 relative and `tanh` and the three GELUs within 2e-6
absolute; over twelve decades, `sqrt` is within 5e-7 and `log` within 1e-6 relative.

| Mistake | Finding |
| --- | --- |
| the fast sigmoid without its guard, and an input past +-87 | `mismatch` at that element |
| `log` of a negative number (the idiom reads the exponent and mantissa only) | `mismatch` |
| an f16 result narrowed without the clamp | `mismatch`: an infinity where llama.cpp stores 65504 |
| a GLU with `x` and `g` exchanged | `mismatch` |
| a column window that leaves the row | rejected when traced if the column is static; else `out_of_bounds` on the last row, and the run goes on |
| the wrong number of parameters for an op | rejected when the kernel is made |

## Whole rows: norms, triangles, the Hadamard transform

The rest of `unary-ops.c` is not a function of one element: each of these needs the
row as a whole. Each is still the unary stream with another row function, and the
row function is built from the row loops.

**Norms: a reduction, then a map.** Every normalisation is two numbers per row and
`y = (x - offset) * scale`. So a kind is a row of `NORMS` in `kernels.norm`: the
function that reduces a VTCM row to the two numbers, and the numpy reference.

```python
def _rms_stat(x_row, n, eps):
    squares = hi.row_reduce(
        lambda acc, v: hi.mac_qf32(acc, v, v), hi.zero(), [x_row], compute="float32"
    )
    mean = hi.mul_f32(hi.reduce_sum_f32(hi.from_qf32(squares)), hi.splat_f32(1.0 / n))
    return hi.rsqrt_f32(hi.add_f32(mean, hi.splat_f32(eps))), None  # scale, no offset

NORMS = {"rms_norm": Norm(_rms_stat, _rms_ref), "norm": ..., "l2_norm": ...}
```

What llama.cpp fuses behind the RMS norm is a tail of the map, chosen when the
kernel is made: `weight=` (`* W`: one weight row kept in shared VTCM, a few rows
that repeat, or a row per row streamed with `X`), `add=True` (`+ B`, a residual),
`glu=` (`Y = act(Z) * (norm(X) * W)`, with any parameterless row of `GLU`) and
`scale=` (a `ggml_scale` behind the norm: one multiply per row, none per vector).
`norm.make_kernel(rows, cols)` is `rms_norm_mul`; `add=True` and `glu="swiglu"` make
`rms_norm_mul_add` and `rms_norm_mul_glu`, and the same tails work behind `norm` and
`l2_norm`. `X`, `W`, `B`, `Z` and `Y` are each f32, f16 or bf16. llama.cpp has a row
function per combination of types (4, 8 and 16 for the three RMS ops, and as many
again for its wide-row mode) and runs the GLU as a second pass over the output; here
the types are arguments of one loop, the tail is one pass, and the kernel's tensors
are an `operands=` dict.

HVX instructions per f32 vector, besides the loads and stores; the scale itself (the
lane reduction and `rsqrt_f32`) is about 40 more per row:

| Kernel | Reduction | Map |
| --- | --- | --- |
| `rms_norm`, `l2_norm` | 2: multiply, add | 2: multiply, convert |
| `rms_norm_mul` | 2 | 4 |
| `rms_norm_mul_add` | 2 | 6 |
| `norm` | 1 for the sum, then 4 for the centred squares | 4 |
| `norm_one_pass` | 3: the sum and the sum of squares in one fold | 4 |

The layer norm is in the table twice. `norm` takes the variance about the mean, in a
second pass over the row, as ggml's CPU op does. `norm_one_pass` is llama.cpp's
Hexagon row function: `var = mean(x^2) - mean(x)^2` from one pass with two
accumulators. That difference cancels when the mean is large against the spread.
The largest error of `y` on 96 random rows of 256 and 2048 elements with a spread
of 1, in the harness (which computes qf32 as IEEE f32):

| Mean of the row | `norm` | `norm_one_pass` |
| --- | --- | --- |
| 0 | 7e-7 | 7e-7 |
| 10 | 1.4e-6 | 4.5e-5 |
| 100 | 1.3e-5 | 6.3e-3 |
| 1000 | 1.2e-4 | 0.38 |

**tri: a function of the position.** `Y` is `X` with zeros outside one triangle: row
`r` keeps the columns on one side of an edge that moves with the row. With
`index=True` the vector function knows where its vector lies, and
`hi.leading_lanes` is the predicate of the lanes left of the edge:

```python
def keep(column, v):                               # "lower": the left side stays
    left = hi.leading_lanes(edge - column, dtype)  # a splat and a compare
    return H.V_vmux_QVV(left, v, H.V_vzero())

hi.row_map(keep, y[r], [x[r]], index=True)
```

Three instructions for a vector on either side of the edge or across it. llama.cpp's
row function branches three ways per vector (copy, zero, or `Q_vsetq_R` and a mux):
`Q_vsetq_R` counts bytes modulo the vector, so it has no way to say "all 32 lanes".
The mux moves bits, so f16 rows run on 64 lanes with no conversion (llama.cpp's
`tri` takes f32 only). A stack of matrices takes `height=`.

**hadamard: the levels of a transform.** A `MUL_MAT` by a matrix that is hinted to
be a Hadamard matrix is the fast Walsh-Hadamard transform of each row, `H x /
sqrt(n)`. `hi.fwht_row(dst, src)` is the row function. The five levels inside a
vector are `hi.fwht32_pair`: one `W_vshuff_VVR` brings the two partners of every
butterfly of two vectors to the same lane of the two halves, a qf32 add and a
subtract do the 32 butterflies of the level, and the same shuffle puts the 64
results back. The sum and difference of the two vectors is the sixth level, and the
levels beyond are additions between whole vectors of the output row in VTCM, two
levels a pass. 26 instructions take 64 elements through six levels; every two levels
more are 3 per vector. Rows are a power of two of at least 32 elements, f32 or f16,
and the result is f32.

| Mistake | Finding |
| --- | --- |
| a norm with no `eps` in its scale | `mismatch` on a row whose mean square is far below `eps`; the other rows pass |
| the mean over the padded row (128 for 100 elements) | `mismatch` |
| a layer norm that never subtracts the mean | `mismatch` |
| the one-pass variance on rows far from zero | `mismatch` |
| `tri` with the diagonal on the wrong side, or the edge of a stack running on into the next matrix | `mismatch` at the first such element |
| `tri` with `Q_vsetq_R` for the lanes left of the edge | `mismatch` in the first row with a whole vector left of it (32 lanes read as none) |
| a Hadamard level with the operands of `W_vshuff_VVR` exchanged (the low half is its second) | `mismatch` |
| a Hadamard row that is not a power of two, weight rows that do not repeat evenly, an add and a GLU together | rejected when the kernel is made |

## Reductions and scans

`sum_rows`, `sum`, `mean` and `argmax` turn many elements into one number, and `cumsum`
hands a number from each vector to the next. None of them needed a primitive: the
row loops do the work, and a few idioms say what the instruction set has no word for.

**A reduction is four functions of a state.** A reduction walks a *run* of
consecutive elements and keeps a state of a few vectors. A kind is a row of
`REDUCTIONS` in `kernels.reduce`:

```python
def _argmax_init(base):                # the empty run that starts at element `base`
    position = H.Vw_vadd_VwVw(H.V_vsplat_R(base), hi.const_vec(range(32), "int32"))
    return hi.splat_f32(-math.inf), hi.zero(), position   # largest, where, what comes next

def _argmax_fold(state, v):            # 32 more elements
    best, where, position = state
    greater = H.Q_vcmp_gt_VsfVsf(v, best)
    return (H.V_vmux_QVV(greater, v, best), H.V_vmux_QVV(greater, position, where),
            H.Vw_vadd_VwVw(position, H.V_vsplat_R(32)))

REDUCTIONS = {
    "sum": Reduction(_sum_init, _sum_fold, _sum_merge, _sum_finish, ref=...),
    "mean": Reduction(_sum_init, _sum_fold, _sum_merge, _sum_finish, ref=..., mean=True),
    "argmax": Reduction(_argmax_init, _argmax_fold, _argmax_merge, _argmax_finish, ref=...,
                        accs=3, out="int32", ordered=True),
}
```

`fold` is the function of `hi.row_reduce`, so the state is lane-wise: lane `j` has
seen every 32nd element. `merge(state, later)` joins the states of two runs that
follow each other, and `finish` combines the 32 lanes into the result, in every lane:
`hi.reduce_sum_f32`, or `hi.reduce_argmax_f32(value, index)`, which keeps the largest
value and, among equal ones, the smallest index. So `argmax` is the first of the
largest elements, as `numpy.argmax` has it; a NaN is never greater than anything and
is passed over. (llama.cpp's lane reduction calls two values equal when their bits
are, so `0.0` and `-0.0` are two maxima there.) `mean=True` multiplies the result
by the f32 `1/n` of the elements reduced: ggml's `mean` is the sum's row, and one
multiply per result.

| Kind | Per f32 vector | Per 64 f16 elements | Per result |
| --- | --- | --- | --- |
| `sum` | 1: `Vqf32_vadd_Vqf32Vsf` | 5: widen (3), two folds | 11: convert, 5 x (rotate, add) |
| `argmax` | 4: compare, two muxes, positions `+ 32` | 12: widen in order (4), two folds | 45: 5 x 9 |

**One number per row** (`reduce.make_kernel`: `sum_rows`, `argmax` of several rows)
is the unary stream with a narrow output. The results of a block of rows are one
VTCM row of `block` numbers. `hi.store_lane(view, r, value)` writes row `r`'s number
to its element with one masked `vmem` (`buf.vstore(..., mask=hi.one_lane(lane))`:
the vector that holds the element, and the predicate of its lane), and the block
goes back to DDR as one DMA row, which `blocks.per_row(Y)` names:

```python
def compute(t, ins, outs):
    with hxl.serial(blocks.nrows(t)) as r:
        state = hi.row_reduce(spec.fold, spec.init(0), [ins[0][r]],
                              compute="float32", ordered=spec.ordered)
        hi.store_lane(outs[0], r, spec.finish(state))

hxl.stream(blocks.count, loads=[(x_slots, blocks.of(X))],
           stores=[(y_slots, blocks.per_row(Y))], compute=compute)
```

**One number for a tensor** (`reduce.make_flat`: `sum`, `argmax` of one row such as
the logits) reads the tensor as one run of `n` elements. Each worker streams its
share of whole chunks, input only, and keeps its state in its own row of a
team-shared VTCM buffer: a per-thread partial result in shared memory, in CUDA
terms. The shares are dealt from the last worker down, so worker 0 has the end of
the tensor: the share that may be short, and behind it the elements that fill no
chunk, which it folds as well. After `hxl.barrier()` it merges the rows in the order
of the elements, finishes, and writes the one number:

```python
states = hxl.vtcm((workers, 32 * spec.accs), "float32")   # before the entry: shared
hxl.device_entry(workers=workers)
first, count = hi.split(n // chunk, worker=workers - 1 - hxl.worker_id())
mine = states[hxl.worker_id()]
store(mine, spec.init(first * chunk))
hxl.stream(count, compute=lambda t, ins, outs: store(mine, fold_chunk(load(mine), ins[0])),
           loads=[(x_slots, lambda t: hxl.rows(X, 0, 1, cols=((first + t) * chunk, chunk)))])
with hxl.leader():                                        # the n % chunk elements left
    ...
hxl.barrier()                                             # every state is written
with hxl.leader():
    state = load(states[workers - 1])
    for worker in reversed(range(workers - 1)):
        state = spec.merge(state, load(states[worker]))
    ...                                                   # finish, one DMA row
```

`merge` takes the later run only where it is greater, so of equal maxima in two
workers' shares the first stays. llama.cpp keeps a scalar per thread, which costs
it the lane reduction after every chunk; here the lanes are combined once. The
layout is llama.cpp's: one thread below 1024 elements, a share of `n / workers`
elements for each worker, read in chunks of at most 4096. A share is equal chunks
here (llama.cpp's are 4096 elements and what is left), so one row loop folds them
all, and no worker folds more than llama.cpp's share and a vector per chunk.

**cumsum is a scan.** Across vectors a running sum is serial: a vector needs the
total of everything before it, the carry. Inside a vector it is five shifted
additions, `hi.prefix_sum_f32` (`v` plus itself moved up by 1, 2, 4, 8 and 16 lanes,
`V_vlalign_VVR`). `hi.splat_lane_f32(v, -1)` puts the vector's last lane in every
lane (a rotation and one `V_vdelta_VV`). The row loop is `row_reduce` again, with the
carry as its accumulator and the sums as its output:

```python
def scan(carry, v):
    total = H.Vsf_vadd_VsfVsf(hi.prefix_sum_f32(v), carry)
    return hi.splat_lane_f32(total, -1), total        # the carry out, the vector to store

hi.row_reduce(scan, hi.zero(), [x[r]], [y[r]], compute="float32", ordered=True)
```

13 instructions per f32 vector, as llama.cpp's `hvx_prefix_scan_f32` on v79. (That is
the kernel IR. LLVM 23 lowers the IEEE adds to qf32 adds and converts back between
them: 18 in the compiled loop.)
`ordered=True` is what such a function asks of the loop: the vectors in the row's
order, each with its lanes in element order. That only changes f16 rows computed in
f32, which a lane-wise loop widens as even and odd elements (no shuffle); an ordered
one widens them as elements 0-31 and 32-63, with a shuffle on the way in and out.
`argmax` is ordered for the same reason, a sum is not. The carry stays f32 for f16
rows too; only what is stored is clamped to the f16 range and narrowed.

| Mistake | Finding |
| --- | --- |
| worker 0 merges the states without the barrier | `read_write` on `states`: its vector load against another worker's store |
| a merge that keeps the later run when the two are equal, or states merged in another order than the elements' | `mismatch`: the later of two equal maxima |
| every worker counting positions from 0, or positions that never move on | `mismatch` |
| every row's result stored to lane 0 | `mismatch`, and `uninitialized_dependency` for the rest of the block |
| `cumsum` without the carry, or with the first lane as the carry | `mismatch` at element 32 of the row |
| a scan of f16 rows without `ordered=True` | `mismatch` at element 1 |
| a chunk that is not whole vectors, an `out_dtype` for an index | rejected when the kernel is made |

## Kernels

`tvm_tirx.backend.hexagon.kernels` has the operators rewritten so far, each with
`make_kernel`, `reference` and `inputs`, for rows of any width: `norm`
(`rms_norm`, `norm` and `l2_norm` with an optional weight, residual, GLU and scale
behind them; every operand f32, f16 or bf16; `x_view=` reads `X` as a strided view,
runs of rows a stride apart, as ggml's `q`, `k`, `v` parts of a fused projection), `tri` (the four triangles of a matrix or a
stack of them, f32 or f16), `hadamard` (the fast transform of each row),
`elementwise` (the 21 unary ops of the table above, from `cpy` and `neg` to the three
GELUs, with their parameters and an optional fused scale and bias, for f32 or f16
rows and a change of type; binary add/sub/mul/div with broadcast), `glu` (the eight
gated units, from two tensors or the halves of one), `softmax`
(scale, optional f32 or f16 mask; a row too long for VTCM goes in column chunks that
the team shares, a pass for the max and the sum and a pass for the result), `matmul` (f32 on HVX; `make_hmx_kernel`: f32 activations x tiled weights on HMX,
pipelined, with fp16 weights or `q4_0` / `q8_0` weights in llama.cpp's tiled format
that HVX dequantizes chunk by chunk under the previous HMX job; worker 0 drives HMX
and the DMA, the six HVX threads share every conversion; both cut the activations
into blocks of rows that fit VTCM and stream all of the weights under each block,
so 512 tokens of `k = 14336` take the same 8 MiB as one; `make_batched`: ggml's
batched `mul_mat` with broadcast, f16 weights read through ggml's strides (a K cache
stored token by token, a V cache in rows of `2 * n_kv`), a decode's few activation
rows resident in shared VTCM and one pass over each weight row for all the query
heads that share it), `flash_attn` (every
head on HMX, GQA included: the G query heads of a KV head are stacked into one query
block, so each K / V block is moved and tiled once for all of them and a decode step
fills G rows of a tile; f32 Q and O, f16 K, V and mask, a three-stage shared stream over the KV
blocks; worker 0 drives the two HMX jobs of a block, the six HVX threads share the K
and V tile conversions, the online softmax (a query row pair per loop iteration) and
the f32 accumulation; the query rows go in blocks of row tiles that fit VTCM, with
all of K and V streamed under each block, so 4096 queries fit as 512 do). `tvm_tirx.backend.hexagon.quant` is the host side of the
quantized formats: ggml's reference quantizers and llama.cpp's tile repack,
byte-identical to `htp-repack.cpp`, and ggml's row layout of the blocks (a KV cache,
a quantized `cpy` or `concat`). `get_rows` (`Y = W[Idx]`: same type as
DDR -> DDR copies, f16, bf16 or f8 e4m3 -> f32 through HVX) and `rope` (normal, neox, M-RoPE, interleaved M-RoPE and vision, partial
rotation, freq factors, backward, f32 / f16 / bf16 rows, a strided source: a
per-token `[cos | sin]` cache from `sincos_f32`, then every head rotated with it;
the frequencies and, for the multi modes, which position each pair takes are
vector literals worked out from the mode and sections when the kernel is made;
with `norm_eps=` the same kernel is test-backend-ops' `RMS_NORM_MUL_ROPE` graph in
one pass: `rms_norm` and the weight into the f32 row the rotation reads, and with
`dst_rows=` each token's heads to the destination row its index names, narrowed to
f16, as a K cache's `set_rows`) take their row or position from data.
`reduce` has the reductions of the table above, `make_kernel` for one number per
row (`sum_rows`, `mean`, `argmax`) and `make_flat` for one number of a whole tensor
(`sum`, `argmax` of one row), from f32 or f16; `cumsum` is the running sum along each row,
f32 or f16 on either side.

The operators that only move data need little or no compute. `cpy` of one type,
`concat`, `roll` and a circular `pad` are window copies, and `fill` and a zero `pad`
write windows from a tile (both above). `repeat` (`np.tile`, also f32 <-> f16)
streams the rows of `X` through VTCM and builds each result row there with
`hi.repeat_row`. `set_rows` (`Y[Idx[i]] = X[i]`) mirrors `get_rows`: the destination
row of each descriptor is read from VTCM, rows of one type are DDR -> DDR copies and
f32 <-> f16 rows stream through HVX. `cpy` to another float type is the identity of
the unary kernel; `cpy` between f32 and ggml's `q4_0` (and from `q8_0`) streams rows
of blocks: `hi.q4_0_block_from_f32` is ggml's reference quantizer on one f32 vector
(the first value of largest magnitude by `reduce_argmax_f32` on keys `2 * lane +
sign`), `hi.f32_from_quant_row` its dequantizer, bit for bit. A `concat` of
quantized tensors moves whole blocks, so it is one of halfword rows
(`concat.ggml_view(..., fmt=)`). `cpy.make_transposed` (`ggml_cont` of a permuted view) streams
tiles of llama.cpp's layout (about 64 KiB: up to 256 source rows, f16 at most 256
columns) and turns each with gathers, as above; `batch=` turns a stack of matrices,
their tiles one list the team splits. `cpy.make_permuted` (`perm = [0, 2, 1, 3]`)
keeps the rows whole: one window per matrix, every `ne2`-th row of `Y`.
`concat.make_ggml_kernel` takes test-backend-ops' views of the sides as their
parents (a run of consecutive rows is one window) and a transposed side (the GDN
conv input) through the same tile transposes, into its window of `Y`. Where llama.cpp streams rows through
VTCM for `pad` and a same-type `set_rows`, these kernels move the same bytes with
DMA alone; which is faster on the device is not measured.

## Not covered yet

`argsort` and `top_k` (llama.cpp sorts rows of 32 to 1024 elements, a power of two,
with a bitonic network and every other row with scalar code), the windowed
reductions (`pool_1d`, `pool_2d`), and reductions and scans of rows too long for
VTCM (llama.cpp streams such a row in column chunks, for `cumsum` with the carry as
a scalar).

The other quantized formats (K-quants, IQ, MXFP4), the other gather users (`im2col`,
`upscale`, top-k, llama.cpp's `gather_rows` packing of narrow strided rows and the
`packed` transposition of short rows; note `hxl.vscatter` / `hxl.scatter_release`
are now first-class primitives), what the operators that
move data leave out (`set_rows` into Q8_0 rows, `repeat` of rows too long for VTCM,
`fill` of a tensor whose rows are not contiguous, the VTCM path that llama.cpp's
`roll` takes on several devices, `concat` and transposing `cpy` with a type change),
rope's YaRN scaling, matmul outputs that are
not whole tiles (`n` must be a multiple of 32; `k` and attention's head size and key
count may be anything: they are padded with zeros, or end in a short last block),
the f16 sum-of-squares fast path
(`Wsf_vmpyacc_WsfVhfVhf`; the row loops widen first), and constant tables larger
than a few vectors (llama.cpp's lookup tables: `const_vec` is one vector).

Of the element-wise family: llama.cpp's sigmoid on f16 lanes
(`hvx_vec_fast_sigmoid_f16`, 64 elements per instruction; here f16 rows of `sigmoid`,
`silu`, `tanh`, the GELUs and the GLUs go through f32), llama.cpp's second mode for
rows too long for VTCM (the unary ops, the norms and `tri` then pass a row in column
tiles, the norms twice), binary ops on rows of two types, and op parameters
that are run-time values (the idioms take a scalar of the kernel; the kernel makers
bake Python floats in). `sqrt_f32(0)` is NaN in the harness, whose qf32 is IEEE
float (an intermediate of the Newton steps overflows): the idioms are stated for the
inputs their docstrings name, and what the device returns outside them is not
measured.
