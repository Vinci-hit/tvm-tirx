# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""End-to-end check: llama.cpp's RMS norm rewritten in TIRx, with planted DMA bugs.

The kernel follows ``unary_thread_rms_norm_mul`` / ``hvx_fast_rms_norm_mul_f32``
in llama.cpp's ggml-hexagon backend (``ggml/src/ggml-hexagon/htp/``):

* the weight row goes DDR -> VTCM once;
* row blocks stream DDR -> VTCM through two input slots (double buffer) and
  results stream back VTCM -> DDR through two output slots;
* per row: sum of squares in qf32, a rotate-and-add reduction across lanes
  (``hvx_vec_reduce_sum_f32``), ``rsqrt(mean + eps)``, then
  ``y = (x * scale) * w`` in qf32.

The scalar ``rsqrt`` replaces llama.cpp's HVX polynomial; it is not what this
test is about.

``make_rms_norm(bug=...)`` plants one mistake an agent typically makes in
this pipeline.  The harness must report each one, with the right kind.
"""

import numpy as np
import pytest

import tvm_tirx.testing
from tvm_tirx.backend.hexagon import harness
from tvm_tirx.script import tirx as T

ROWS, NE0, BLOCK = 8, 256, 2  # 8 rows of 256 floats, 2 rows per DMA block
NB = ROWS // BLOCK
EPS = 1e-6
ROW_BYTES = NE0 * 4

BUGS = {
    None: "correct",
    "no_weight_wait": "never pops the weight load, so every later pop retires the wrong job",
    "one_pop": "pops once per block in steady state, forgetting the store of block b - 2",
    "same_slot": "prefetches block b + 1 into the input slot that block b is computed from",
    "single_out": "writes every block into output slot 0 while its previous store is in flight",
    "no_flush": "returns without waiting for the last stores",
    "prefetch_past_end": "prefetches one block past the end of the input",
    "overlapping_rows": "gives the DMA a destination stride smaller than the row size",
}


def make_rms_norm(bug=None):
    """RMS norm times weight, as llama.cpp's rms_norm_mul, with an optional planted bug."""
    assert bug in BUGS
    weight_wait = bug != "no_weight_wait"
    pops = 1 if bug == "one_pop" else 2
    next_slot = 0 if bug == "same_slot" else 1
    out_slots = 1 if bug == "single_out" else 2
    flush = bug != "no_flush"
    last_prefetch = NB if bug == "prefetch_past_end" else NB - 1
    dst_stride = ROW_BYTES // 2 if bug == "overlapping_rows" else ROW_BYTES

    # fmt: off
    @T.function
    def rms_norm_mul(X: T.Tensor((ROWS, NE0), "float32"), W: T.Tensor((NE0,), "float32"),
                     Y: T.Tensor((ROWS, NE0), "float32")):
        VW = T.alloc_tensor(ty_args=[T.Tensor((NE0,), "float32", scope="global.vtcm")])
        IN = T.alloc_tensor(ty_args=[T.Tensor((2, BLOCK, NE0), "float32", scope="global.vtcm")])
        OUT = T.alloc_tensor(ty_args=[T.Tensor((2, BLOCK, NE0), "float32", scope="global.vtcm")])
        ACC = T.alloc_tensor(ty_args=[T.Tensor((32,), "float32", scope="global.vtcm")])

        # Prologue: weight, then the first block.  Queue: [W, X0].
        T.hexagon.dma_push(T.address_of(VW[0]), T.address_of(W[0]), 0, 0, ROW_BYTES, 1)
        T.hexagon.dma_push(T.address_of(IN[0, 0, 0]), T.address_of(X[0, 0]),
                           dst_stride, ROW_BYTES, ROW_BYTES, BLOCK)
        if weight_wait:
            T.hexagon.dma_pop()  # W
        for b in range(NB):
            s = b % 2
            o = b % out_slots
            if b + 1 <= last_prefetch:
                T.hexagon.dma_push(T.address_of(IN[(b + next_slot) % 2, 0, 0]),
                                   T.address_of(X[(b + 1) * BLOCK, 0]),
                                   dst_stride, ROW_BYTES, ROW_BYTES, BLOCK)
            # FIFO: from b = 2 on, the store of block b - 2 is ahead of the load of block b.
            if b >= 2 and pops == 2:
                T.hexagon.dma_pop()  # store of block b - 2
            T.hexagon.dma_pop()  # load of block b
            for r in range(BLOCK):
                # Sum of squares in qf32.
                ACC[T.Ramp(0, 1, 32)] = T.reinterpret(T.hvx.V_vsplat_R(0), ty="float32x32")
                for i in range(NE0 // 32):
                    x = IN[s, r, T.Ramp(i * 32, 1, 32)]
                    ACC[T.Ramp(0, 1, 32)] = T.reinterpret(T.hvx.Vqf32_vadd_Vqf32Vqf32(
                        ACC[T.Ramp(0, 1, 32)], T.hvx.Vqf32_vmpy_VsfVsf(x, x)), ty="float32x32")
                ACC[T.Ramp(0, 1, 32)] = T.reinterpret(
                    T.hvx.Vsf_equals_Vqf32(ACC[T.Ramp(0, 1, 32)]), ty="float32x32")
                # Reduce across lanes: rotate by 4, 8, ..., 64 bytes and add.
                for k in range(5):
                    acc = ACC[T.Ramp(0, 1, 32)]
                    ACC[T.Ramp(0, 1, 32)] = T.reinterpret(
                        T.hvx.Vsf_vadd_VsfVsf(acc, T.hvx.V_vror_VR(acc, 4 << k)), ty="float32x32")
                scale = T.rsqrt(ACC[0] / T.float32(NE0) + T.float32(EPS))
                scale_v = T.hvx.V_vsplat_R(T.reinterpret(scale, ty="int32"))
                for i in range(NE0 // 32):
                    x = IN[s, r, T.Ramp(i * 32, 1, 32)]
                    xs = T.hvx.Vsf_equals_Vqf32(T.hvx.Vqf32_vmpy_VsfVsf(x, scale_v))
                    w = VW[T.Ramp(i * 32, 1, 32)]
                    y = T.hvx.Vsf_equals_Vqf32(T.hvx.Vqf32_vmpy_VsfVsf(xs, w))
                    OUT[o, r, T.Ramp(i * 32, 1, 32)] = T.reinterpret(y, ty="float32x32")
            T.hexagon.dma_push(T.address_of(Y[b * BLOCK, 0]), T.address_of(OUT[o, 0, 0]),
                               ROW_BYTES, ROW_BYTES, ROW_BYTES, BLOCK)
        if flush:
            T.hexagon.dma_flush()
    # fmt: on

    return rms_norm_mul


def reference(X, W, **_):
    x = X.astype(np.float64)
    scale = 1 / np.sqrt((x * x).mean(axis=1, keepdims=True) + EPS)
    return {"Y": (x * scale * W).astype(np.float32)}


def inputs():
    rng = np.random.default_rng(0)
    return {
        "X": rng.standard_normal((ROWS, NE0)).astype(np.float32),
        "W": rng.standard_normal(NE0).astype(np.float32),
        "Y": np.zeros((ROWS, NE0), np.float32),
    }


def check(bug):
    return harness.check(make_rms_norm(bug), inputs(), reference, rtol=1e-4, atol=1e-5)


def kinds(report):
    return {f.kind for f in report.findings}


def test_correct_rms_norm_is_clean():
    report = check(None)
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize(
    "bug, expected",
    [
        # An early read shows up both as a race and as wrong numbers.
        ("no_weight_wait", {"write_read", "write_write", "mismatch"}),
        ("one_pop", {"write_read", "read_write", "mismatch"}),
        ("same_slot", {"write_read", "write_write", "mismatch"}),
        # The output is right on this run (the store's source is read at push),
        # so only the race check catches it.
        ("single_out", {"read_write"}),
        ("no_flush", {"dma_outstanding_at_exit", "mismatch"}),
        # The out-of-bounds address stops the run, so outputs are not compared.
        ("prefetch_past_end", {"out_of_bounds"}),
        (
            "overlapping_rows",
            {"dma_descriptor", "uninitialized_read", "uninitialized_dependency", "mismatch"},
        ),
    ],
)
def test_planted_bug_is_caught(bug, expected):
    report = check(bug)
    assert report.verdict == "error", report.format()
    assert kinds(report) == expected, report.format()


def test_race_report_points_at_the_source():
    report = check("same_slot")
    race = report.by_kind("write_write")[0]
    assert race.details["tensor"] == "IN" and race.details["scope"] == "global.vtcm"
    assert "test_e2e_rms_norm.py" in race.details["first"]


# -- the same kernel on 6 hardware threads -------------------------------------

NT = 6  # SM8750
ROWS_MT = NT * 2 * BLOCK  # each thread normalizes 2 blocks of 2 rows
NB_T = ROWS_MT // NT // BLOCK
VTCM = "global.vtcm"

MT_BUGS = {
    None: "correct",
    "every_thread_loads_weight": "all threads DMA the weight into the one shared VTCM buffer",
    "overlapping_rows": "thread t starts at row 3t instead of 4t, so neighbours overlap",
    "no_barrier": "threads read the shared weight without waiting for thread 0's load",
}


def make_rms_norm_mt(bug=None):
    """rms_norm_mul split across hardware threads like llama.cpp's work_queue_run.

    Thread 0 loads the weight into shared VTCM, pops it and meets the others at a
    barrier.  Each thread then streams its own rows through private VTCM slots.
    """
    assert bug in MT_BUGS
    loaders = NT if bug == "every_thread_loads_weight" else 1
    stride_rows = NB_T * BLOCK - (1 if bug == "overlapping_rows" else 0)
    barrier = bug != "no_barrier"

    # fmt: off
    @T.function
    def rms_norm_mul_mt(X: T.Tensor((ROWS_MT, NE0), "float32"), W: T.Tensor((NE0,), "float32"),
                        Y: T.Tensor((ROWS_MT, NE0), "float32")):
        VW = T.alloc_tensor(ty_args=[T.Tensor((NE0,), "float32", scope="global.vtcm")])
        with T.parallel_launch():
            me = T.alloc_tensor(ty_args=[T.Tensor((1,), "int32")])
            IN = T.alloc_tensor(ty_args=[T.Tensor((2, BLOCK, NE0), "float32", scope=VTCM)])
            OUT = T.alloc_tensor(ty_args=[T.Tensor((2, BLOCK, NE0), "float32", scope=VTCM)])
            ACC = T.alloc_tensor(ty_args=[T.Tensor((32,), "float32", scope="global.vtcm")])
            for t in T.parallel(NT):
                me[0] = t
            if me[0] < loaders:
                T.hexagon.dma_push(T.address_of(VW[0]), T.address_of(W[0]), 0, 0, ROW_BYTES, 1)
                T.hexagon.dma_pop()
            if barrier:
                T.cpu_parallel_barrier()
            row0 = me[0] * stride_rows
            T.hexagon.dma_push(T.address_of(IN[0, 0, 0]), T.address_of(X[row0, 0]),
                               ROW_BYTES, ROW_BYTES, ROW_BYTES, BLOCK)
            for b in range(NB_T):
                s = b % 2
                if b + 1 < NB_T:
                    T.hexagon.dma_push(T.address_of(IN[(b + 1) % 2, 0, 0]),
                                       T.address_of(X[row0 + (b + 1) * BLOCK, 0]),
                                       ROW_BYTES, ROW_BYTES, ROW_BYTES, BLOCK)
                if b >= 2:
                    T.hexagon.dma_pop()  # store of block b - 2
                T.hexagon.dma_pop()  # load of block b
                for r in range(BLOCK):
                    ACC[T.Ramp(0, 1, 32)] = T.reinterpret(T.hvx.V_vsplat_R(0), ty="float32x32")
                    for i in range(NE0 // 32):
                        x = IN[s, r, T.Ramp(i * 32, 1, 32)]
                        ACC[T.Ramp(0, 1, 32)] = T.reinterpret(T.hvx.Vqf32_vadd_Vqf32Vqf32(
                            ACC[T.Ramp(0, 1, 32)], T.hvx.Vqf32_vmpy_VsfVsf(x, x)), ty="float32x32")
                    ACC[T.Ramp(0, 1, 32)] = T.reinterpret(
                        T.hvx.Vsf_equals_Vqf32(ACC[T.Ramp(0, 1, 32)]), ty="float32x32")
                    for k in range(5):
                        acc = ACC[T.Ramp(0, 1, 32)]
                        ACC[T.Ramp(0, 1, 32)] = T.reinterpret(
                            T.hvx.Vsf_vadd_VsfVsf(acc, T.hvx.V_vror_VR(acc, 4 << k)),
                            ty="float32x32")
                    scale = T.rsqrt(ACC[0] / T.float32(NE0) + T.float32(EPS))
                    scale_v = T.hvx.V_vsplat_R(T.reinterpret(scale, ty="int32"))
                    for i in range(NE0 // 32):
                        x = IN[s, r, T.Ramp(i * 32, 1, 32)]
                        xs = T.hvx.Vsf_equals_Vqf32(T.hvx.Vqf32_vmpy_VsfVsf(x, scale_v))
                        w = VW[T.Ramp(i * 32, 1, 32)]
                        y = T.hvx.Vsf_equals_Vqf32(T.hvx.Vqf32_vmpy_VsfVsf(xs, w))
                        OUT[s, r, T.Ramp(i * 32, 1, 32)] = T.reinterpret(y, ty="float32x32")
                T.hexagon.dma_push(T.address_of(Y[row0 + b * BLOCK, 0]),
                                   T.address_of(OUT[s, 0, 0]),
                                   ROW_BYTES, ROW_BYTES, ROW_BYTES, BLOCK)
            T.hexagon.dma_flush()
    # fmt: on

    return rms_norm_mul_mt


def check_mt(bug):
    rng = np.random.default_rng(1)
    data = {
        "X": rng.standard_normal((ROWS_MT, NE0)).astype(np.float32),
        "W": rng.standard_normal(NE0).astype(np.float32),
        "Y": np.zeros((ROWS_MT, NE0), np.float32),
    }
    return harness.check(make_rms_norm_mt(bug), data, reference, rtol=1e-4, atol=1e-5)


def test_multithreaded_rms_norm_is_clean():
    report = check_mt(None)
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize(
    "bug, expected",
    [
        ("every_thread_loads_weight", {"write_write"}),
        ("overlapping_rows", {"write_write", "mismatch"}),
        ("no_barrier", {"write_read"}),
    ],
)
def test_planted_thread_bug_is_caught(bug, expected):
    report = check_mt(bug)
    assert report.verdict == "error", report.format()
    assert expected <= kinds(report), report.format()


if __name__ == "__main__":
    tvm_tirx.testing.main()
