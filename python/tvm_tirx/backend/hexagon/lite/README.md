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
| Instructions, 1 call = 1 instruction | `hxl.hvx.*` (541 HVX rows), `hxl.hexagon.*` (DMA, HMX, cache) | `txl.ptx.*`, `txl.cuda.*` |
| Primitive: entry | `@hxl.kernel`, `device_entry(workers=)`, `worker_id()`, `num_workers()`, `barrier()` | `@txl.kernel`, `device_entry(launch=)`, `cta_id()`, `specialize` |
| Primitive: memory | `vtcm(shape, dtype, stages=, align=)`, `hmx_tiles(count, stages=)`, `buf[stage]`, `vload/vstore/load/store/ptr`, `rows(...)`, `dma(dst, src)` | `smem_pool().alloc`, `tile[stage]`, `ptr_to`, `mma_desc` |
| Primitive: pipeline | `stream(n, loads=, stores=, compute= \| stages=[...], depth=)`, `copies(n, dst=, src=)` | `RingState`, `Pipeline`/`PipelineState` |
| Library | `hxl.idioms` | `txl.idioms` |

Primitives exist only for what the ISA has no word for. Everything else is either
an instruction or an idiom: a plain Python function over instructions whose
docstring lists the exact sequence it expands to.

## Authoring contract

Checked when the kernel is traced (`hxl.contract`); a violation raises
`hxl.ContractError` with the source line.

- DDR (`global` scope: the kernel's tensor parameters) is reached only by DMA.
  Compute reads and writes VTCM (`hxl.vtcm`) or registers (`hxl.local`).
- No tile ops, no `call_extern` / `call_packed`: everything a kernel does is visible
  to the harness.
- VTCM sizes are static and must fit the chip (shared + workers x private).
- Vector accesses are aligned `vmem`: the element index is a multiple of the lanes
  (32 for f32, 64 for f16) and rows are a multiple of 128 bytes.

## Primitives

**entry.** `hxl.device_entry(workers=N)` opens the team: everything after it runs on
every worker (SPMD, like a CUDA block whose threads are the HVX hardware threads).
`hxl.worker_id()` is `threadIdx.x`; `hxl.barrier()` is `__syncthreads()`. VTCM
allocated *before* the entry is shared by the team; *after* it, private per worker.

**memory.** `hxl.vtcm((block, cols), "float32", stages=2)` gives a buffer with a
leading stage axis; `buf[s]` is one stage, `buf[s][r]` one row. `buf.vload(r, c)`
and `buf.vstore(r, c, v)` are one aligned `vmem` each (the value is reinterpreted to
the buffer's element type, so qf32 or integer results store without a cast).
`hxl.rows(t, r0, n, cols=(c0, w))` names `n` rows of a tensor or view;
`hxl.dma(dst, src)` emits one `dma_push` whose strides, row size and row count come
from the two views, so they cannot disagree. `hxl.hmx_tiles(count, stages=)` is a
`(count, 1024)` fp16 buffer of HMX tiles, 2048-byte aligned in the VTCM arena;
`buf.ptr(i, 0)` is tile `i` as `hmx_push` takes it.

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
need no compute (same-type `get_rows`, `cpy`, `concat`): one push per task, then
`dma_wait(in_flight)` so at most `in_flight` jobs are outstanding (the queue holds
255), then a flush. It is llama.cpp's push-until-full loop.

With `stages=[f0, f1, ...]` instead of `compute=` the stream is a software
pipeline: stage `k` of task `t` runs in iteration `t + k`, and an iteration runs
its stages in order, stage 0 of the newest task first. A stage typically starts an
asynchronous HMX job that a later stage of the same task pops, so HMX works on
task `t` while HVX finishes older tasks (llama.cpp's `hmx_f16_mm_2d_pipelined`).
A task keeps its slots from its first stage to its last, so `depth >= len(stages)`;
its store and refill are pushed after its last stage. HMX jobs retire in push
order like DMA jobs, so the pops of a kernel's own jobs line up by construction.
The HMX matmul is two stages, with the job's output tiles double-buffered:

```python
out = hxl.hmx_tiles(mt * nc, stages=2)                    # job t writes out[t % 2]

def start(t, ins, outs):                                  # stage 0: start HMX job t
    hxl.hexagon.hmx_push(out[t % 2].ptr(0, 0), act.ptr(0, 0), ins[0].ptr(0, 0),
                         scales.ptr(0), mt, nc, kt)

def finish(t, ins, outs):                                 # stage 1: job t is done
    hxl.hexagon.hmx_pop()
    hi.rows_from_tiles(outs[0], out[t % 2], mt, nc)

hxl.stream(n_chunks, loads=[(w_slots, weights)], stores=[(y_slots, results)],
           stages=[start, finish])
```

One output buffer instead of two still produces the right numbers in the
interpreter (HMX output lands at its pop), but the harness reports the HMX write
racing the HVX read of the previous result. Flash attention is three stages with two
HMX jobs per task (QK in stage 0, PV in stage 1, the f32 accumulation in stage 2).

## Idioms (`hxl.idioms`)

- f32 through qf32: `add_f32 sub_f32 mul_f32 max_f32 neg_f32 mac_qf32 to_qf32 from_qf32`
- constants and lanes: `splat_f32 zero lane0`, `f16_to_f32 f32_to_f16`
- reductions over the 32 lanes: `reduce_sum_f32 reduce_max_f32`
- math (ports of llama.cpp `htp/hvx-*.h`): `exp_f32 inverse_f32 rsqrt_f32 sigmoid_f32
  silu_f32 sincos_f32 floor_f32 truncate_f32`
- lanes: `deinterleave_f32` / `interleave_f32` (even and odd elements of 64, one
  `vdeal` / `vshuff` of words) and `rotate_f32(x0, x1, c, s)` (rope's rotation)
- rows: `row_map(fn, out, ins)` and `row_reduce(fn, init, ins, outs=())` loop over the
  vectors of one VTCM row
- work and copies: `split(n)`, `row_blocks(rows, block)`, `copy(dst, src)`,
  `copy_shared(dst, src)` (worker 0 copies, the team waits at a barrier)
- HMX: `tiles_from_rows(tiles, src, row_tiles, col_tiles, transpose=, index=)` and
  `rows_from_tiles(dst, tiles, row_tiles, col_tiles, index=, combine=)` convert VTCM
  rows to and from fp16 tiles (llama.cpp's `hmx_f16_transfer_act` / `_output`).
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
  a staged stream and pops in a later one.

## Kernels

`tvm_tirx.backend.hexagon.kernels` has the operators rewritten so far, each with
`make_kernel`, `reference` and `inputs`: `norm` (rms_norm_mul), `elementwise`
(unary neg/exp/sigmoid/silu, binary add/sub/mul with broadcast), `softmax` (scale,
optional mask), `matmul` (f32 on HVX; `make_hmx_kernel`: f32 activations x tiled weights on HMX,
pipelined, with fp16 weights or `q4_0` / `q8_0` weights in llama.cpp's tiled format
that HVX dequantizes chunk by chunk under the previous HMX job), `flash_attn` (one
head on HMX: f32 Q and O, f16 K, V and mask, online softmax on HVX, a three-stage
stream over the KV blocks). `tvm_tirx.backend.hexagon.quant` is the host side of the
quantized formats: ggml's reference quantizers and llama.cpp's tile repack,
byte-identical to `htp-repack.cpp`. `get_rows` (`Y = W[Idx]`: same type as
DDR -> DDR copies, f16 -> f32 through HVX) and `rope` (normal and neox, f32: a
per-token `[cos | sin]` cache from `sincos_f32`, then every head rotated with it)
take their row or position from data.

## Not covered yet

HMX driven from a thread team (the harness models HMX on one thread only, so the
dequantization runs on the HMX thread too), the other quantized formats (K-quants,
IQ, MXFP4), `vgather` / `vscatter` kernels (`cpy` of permuted tensors, `im2col`,
`upscale`), rope's YaRN scaling, partial rotation and M-RoPE, f16 rows on HVX, rows
that are not a multiple of the vector width (masked tail stores), and constant
tables: llama.cpp keeps lookup tables and lane-index vectors as static data, while
here the host passes them in (rope's `Freq`).
