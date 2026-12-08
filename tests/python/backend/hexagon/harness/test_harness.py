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
"""Tests for the Hexagon correctness harness: numerics, races and DMA protocol."""

import numpy as np
import pytest

import tvm_tirx.testing
from tvm_tirx.backend.hexagon import harness
from tvm_tirx.script import tirx as T


# fmt: off
@T.function
def add_one(A: T.Tensor((64, 128), "float16")):
    """DDR -> VTCM -> add 1 -> DDR, one 8-row tile at a time."""
    V = T.alloc_tensor(ty_args=[T.Tensor((8, 128), "float16", scope="global.vtcm")])
    for i in range(8):
        T.hexagon.dma_push(T.address_of(V[0, 0]), T.address_of(A[i * 8, 0]), 256, 256, 256, 8)
        T.hexagon.dma_pop()
        for j in range(8):
            for k in range(128):
                V[j, k] = V[j, k] + T.float16(1)
        T.hexagon.dma_push(T.address_of(A[i * 8, 0]), T.address_of(V[0, 0]), 256, 256, 256, 8)
        T.hexagon.dma_flush()


@T.function
def add_one_no_pop(A: T.Tensor((64, 128), "float16")):
    """Bug: computes on the VTCM tile before the load has been popped."""
    V = T.alloc_tensor(ty_args=[T.Tensor((8, 128), "float16", scope="global.vtcm")])
    for i in range(8):
        T.hexagon.dma_push(T.address_of(V[0, 0]), T.address_of(A[i * 8, 0]), 256, 256, 256, 8)
        for j in range(8):
            for k in range(128):
                V[j, k] = V[j, k] + T.float16(1)
        T.hexagon.dma_pop()
        T.hexagon.dma_push(T.address_of(A[i * 8, 0]), T.address_of(V[0, 0]), 256, 256, 256, 8)
        T.hexagon.dma_flush()


# fmt: on


def make_scale(slots):
    """B = 2 * A, prefetching row i + 1 while computing row i.

    With ``slots == 2`` this is the usual double buffer.  With ``slots == 1``
    the prefetch overwrites the tile that is being computed on: a race.
    The queue is FIFO, so in iteration i the two pops retire the load of row
    i and the store of row i - 1, in that order.
    """

    # fmt: off
    @T.function
    def scale(A: T.Tensor((16, 64), "float32"), B: T.Tensor((16, 64), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((2, 64), "float32", scope="global.vtcm")])
        W = T.alloc_tensor(ty_args=[T.Tensor((2, 64), "float32", scope="global.vtcm")])
        T.hexagon.dma_push(T.address_of(V[0, 0]), T.address_of(A[0, 0]), 256, 256, 256, 1)
        for i in range(16):
            s = i % slots
            if i + 1 < 16:
                T.hexagon.dma_push(
                    T.address_of(V[(i + 1) % slots, 0]), T.address_of(A[i + 1, 0]), 256, 256, 256, 1
                )
            T.hexagon.dma_pop()
            if i >= 1:
                T.hexagon.dma_pop()
            for k in range(64):
                W[i % 2, k] = V[s, k] * T.float32(2)
            T.hexagon.dma_push(T.address_of(B[i, 0]), T.address_of(W[i % 2, 0]), 256, 256, 256, 1)
        T.hexagon.dma_flush()
    # fmt: on

    return scale


def _a():
    return np.random.default_rng(0).standard_normal((64, 128)).astype("float16")


def _kinds(report):
    return sorted({f.kind for f in report.findings})


# -- numerics ---------------------------------------------------------------


def test_correct_kernel_is_clean_and_matches_reference():
    a = _a()
    report = harness.check(add_one, {"A": a}, expected={"A": a + np.float16(1)})
    assert report.verdict == "clean", report.format()
    report.require_clean()


def test_run_does_not_change_the_inputs():
    a = _a()
    before = a.copy()
    result = harness.run(add_one, {"A": a})
    np.testing.assert_array_equal(a, before)
    np.testing.assert_array_equal(result.outputs["A"], before + np.float16(1))


def test_wrong_reference_is_a_mismatch():
    a = _a()
    report = harness.check(add_one, {"A": a}, expected=lambda A: {"A": A + np.float16(2)})
    assert _kinds(report) == ["mismatch"]
    (finding,) = report.findings
    assert finding.details["count"] == a.size
    with pytest.raises(harness.CheckFailed, match="mismatch"):
        report.require_clean()


def test_double_buffer_is_clean():
    a = np.arange(16 * 64, dtype="float32").reshape(16, 64)
    report = harness.check(make_scale(2), {"A": a, "B": np.zeros_like(a)}, expected={"B": 2 * a})
    assert report.verdict == "clean", report.format()


# -- races ------------------------------------------------------------------


def test_compute_before_pop_races_with_the_dma_write():
    a = _a()
    report = harness.check(add_one_no_pop, {"A": a}, expected={"A": a + np.float16(1)})
    kinds = _kinds(report)
    # The load reads V while DMA job writes it, and the store writes V while
    # the job writes it.  The stale data also shows up in the outputs.
    assert "write_read" in kinds and "write_write" in kinds and "mismatch" in kinds
    race = report.by_kind("write_read")[0]
    assert race.details["tensor"] == "V" and race.details["scope"] == "global.vtcm"
    assert "DMA job" in race.details["first"] and "dma write" in race.details["first"]
    assert "main thread load" in race.details["second"]
    assert "dma_pop" in race.details["hint"]


def test_single_buffer_prefetch_races():
    a = np.ones((16, 64), dtype="float32")
    report = harness.racecheck(make_scale(1), {"A": a, "B": np.zeros_like(a)})
    race = report.by_kind("write_read")
    assert race, report.format()
    assert race[0].details["tensor"] == "V"


def test_writing_a_dma_source_before_pop_races():
    # fmt: off
    @T.function
    def f(A: T.Tensor((128,), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((128,), "float32", scope="global.vtcm")])
        T.hexagon.dma_push(T.address_of(V[0]), T.address_of(A[0]), 0, 0, 512, 1)
        A[5] = T.float32(0)
        T.hexagon.dma_flush()
    # fmt: on

    report = harness.racecheck(f, {"A": np.zeros(128, "float32")})
    assert _kinds(report) == ["read_write"]
    assert "dma read" in report.findings[0].details["first"]


def test_two_jobs_writing_the_same_bytes_race():
    # fmt: off
    @T.function
    def f(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((128,), "float32", scope="global.vtcm")])
        T.hexagon.dma_push(T.address_of(V[0]), T.address_of(A[0]), 0, 0, 512, 1)
        T.hexagon.dma_push(T.address_of(V[64]), T.address_of(B[0]), 0, 0, 256, 1)
        T.hexagon.dma_flush()
    # fmt: on

    z = np.zeros(128, "float32")
    report = harness.racecheck(f, {"A": z, "B": z})
    assert _kinds(report) == ["write_write"]
    assert "bytes [256, 512)" in report.findings[0].message


def test_disjoint_jobs_and_reads_after_pop_are_clean():
    # fmt: off
    @T.function
    def f(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((128,), "float32", scope="global.vtcm")])
        T.hexagon.dma_push(T.address_of(V[0]), T.address_of(A[0]), 0, 0, 256, 1)
        T.hexagon.dma_push(T.address_of(V[64]), T.address_of(A[64]), 0, 0, 256, 1)
        T.hexagon.dma_pop()
        B[0] = V[0]  # first job retired; second still writes V[64:]
        T.hexagon.dma_pop()
        B[1] = V[64]
    # fmt: on

    a = np.arange(128, dtype="float32")
    result = harness.run(f, {"A": a, "B": np.zeros(128, "float32")})
    assert result.report.verdict == "clean", result.report.format()
    assert result.outputs["B"][:2].tolist() == [0.0, 64.0]


def test_reading_a_job_still_in_flight_after_an_earlier_pop_races():
    # fmt: off
    @T.function
    def f(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((128,), "float32", scope="global.vtcm")])
        T.hexagon.dma_push(T.address_of(V[0]), T.address_of(A[0]), 0, 0, 256, 1)
        T.hexagon.dma_push(T.address_of(V[64]), T.address_of(A[64]), 0, 0, 256, 1)
        T.hexagon.dma_pop()  # FIFO: retires the first job only
        B[1] = V[64]
        T.hexagon.dma_pop()
    # fmt: on

    z = np.zeros(128, "float32")
    report = harness.racecheck(f, {"A": z, "B": z})
    assert _kinds(report) == ["write_read"]
    assert "DMA job #2" in report.findings[0].details["first"]


# -- DMA protocol, bounds and VTCM -----------------------------------------


def test_protocol_errors():
    # fmt: off
    @T.function
    def f(A: T.Tensor((128,), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((128,), "float32", scope="global.vtcm")])
        T.hexagon.dma_pop()
        T.hexagon.dma_push(T.address_of(V[0]), T.address_of(A[0]), 0, 0, 512, 1)
    # fmt: on

    report = harness.racecheck(f, {"A": np.zeros(128, "float32")})
    assert _kinds(report) == ["dma_outstanding_at_exit", "dma_pop_empty"]


def test_queue_overflow():
    # fmt: off
    @T.function
    def f(A: T.Tensor((128,), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((128,), "float32", scope="global.vtcm")])
        for i in range(8):
            T.hexagon.dma_push(T.address_of(V[i]), T.address_of(A[i]), 0, 0, 4, 1)
        T.hexagon.dma_flush()
    # fmt: on

    a = np.zeros(128, "float32")
    assert harness.racecheck(f, {"A": a}).verdict == "clean"
    assert _kinds(harness.racecheck(f, {"A": a}, queue_capacity=4)) == ["dma_queue_overflow"]


def test_dma_out_of_bounds_and_bad_descriptor():
    # fmt: off
    @T.function
    def f(A: T.Tensor((64, 128), "float16"), n: T.int32):
        V = T.alloc_tensor(ty_args=[T.Tensor((8, 128), "float16", scope="global.vtcm")])
        T.hexagon.dma_push(T.address_of(V[0, 0]), T.address_of(A[0, 0]), 256, 256, 256, n)
        T.hexagon.dma_flush()
    # fmt: on

    a = _a()
    assert harness.racecheck(f, {"A": a, "n": 8}).verdict == "clean"
    report = harness.racecheck(f, {"A": a, "n": 9})  # one row past the end of V
    assert _kinds(report) == ["out_of_bounds"]
    assert "V" in report.findings[0].message
    report = harness.racecheck(f, {"A": a, "n": 70000})
    assert "dma_descriptor" in _kinds(report)


def test_dma_row_that_leaves_a_tensor_midway_is_reported_and_the_run_goes_on():
    # fmt: off
    @T.function
    def f(A: T.Tensor((4, 64), "float32"), B: T.Tensor((4, 32), "float32"),
          c0: T.int32, d0: T.int32):
        V = T.alloc_tensor(ty_args=[T.Tensor((4, 32), "float32", scope="global.vtcm")])
        T.hexagon.dma_push(T.address_of(V[0, d0]), T.address_of(A[0, c0]), 128, 256, 128, 4)
        T.hexagon.dma_flush()
        T.hexagon.dma_push(T.address_of(B[0, 0]), T.address_of(V[0, 0]), 128, 128, 128, 4)
        T.hexagon.dma_flush()
    # fmt: on

    a = np.arange(256, dtype="float32").reshape(4, 64)
    b = np.zeros((4, 32), "float32")
    result = harness.run(f, {"A": a, "B": b, "c0": 32, "d0": 0})
    assert result.report.verdict == "clean"
    np.testing.assert_array_equal(result.outputs["B"], a[:, 32:])
    # Columns 40..71 of 64: the window of the last row ends 32 bytes past A.  The job
    # moves the 24 elements that exist, and what reads the others is reported too.
    result = harness.run(f, {"A": a, "B": b, "c0": 40, "d0": 0})
    found = result.report.by_kind("out_of_bounds")
    assert len(found) == 1 and "dma read touches bytes [928, 1056) of A" in found[0].message
    assert {"uninitialized_read", "uninitialized_dependency"} <= set(_kinds(result.report))
    np.testing.assert_array_equal(result.outputs["B"][3, :24], a[3, 40:])
    whole = np.stack([a.ravel()[r * 64 + 40 : r * 64 + 72] for r in range(3)])
    np.testing.assert_array_equal(result.outputs["B"][:3], whole)  # these run into the next row
    # The same on the destination side: the last row is 8 elements short of room in V.
    result = harness.run(f, {"A": a, "B": b, "c0": 0, "d0": 8})
    found = result.report.by_kind("out_of_bounds")
    assert len(found) == 1 and "dma write touches bytes [416, 544) of V" in found[0].message
    np.testing.assert_array_equal(result.outputs["B"][3, 8:], a[3, :24])


def test_element_out_of_bounds_stops_the_run():
    # fmt: off
    @T.function
    def f(A: T.Tensor((16,), "float32"), n: T.int32):
        for i in range(n):
            A[i] = T.float32(1)
    # fmt: on

    report = harness.racecheck(f, {"A": np.zeros(16, "float32"), "n": 17})
    assert _kinds(report) == ["out_of_bounds"]


def test_vtcm_capacity_comes_from_the_target():
    a = _a()
    assert harness.racecheck(add_one, {"A": a}, target="qcom/sm8750").verdict == "clean"
    report = harness.racecheck(add_one, {"A": a}, vtcm_capacity=1024)
    assert _kinds(report) == ["vtcm_capacity"]


def test_uninitialized_read_is_review():
    # fmt: off
    @T.function
    def f(B: T.Tensor((4,), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32", scope="global.vtcm")])
        W = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32", scope="global.vtcm")])
        W[0] = V[0]  # read, but it never reaches B: worth a look, not an error
        B[0] = T.float32(1.0)
    # fmt: on

    report = harness.racecheck(f, {"B": np.zeros(4, "float32")})
    assert report.verdict == "review"
    assert _kinds(report) == ["uninitialized_read"]


def test_output_that_depends_on_uninitialized_memory_is_an_error():
    # fmt: off
    @T.function
    def f(B: T.Tensor((4,), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((4,), "float32", scope="global.vtcm")])
        B[0] = V[0]
    # fmt: on

    report = harness.racecheck(f, {"B": np.zeros(4, "float32")})
    assert report.verdict == "error"
    assert _kinds(report) == ["uninitialized_dependency", "uninitialized_read"]
    (finding,) = report.by_kind("uninitialized_dependency")
    assert finding.details["tensor"] == "B" and finding.details["first_index"] == [0]
    assert "0xFF" in finding.message and "load of V" in finding.message


def test_tail_lanes_that_never_reach_an_output_are_clean():
    # The last vector of a 20-element row: lanes 20..31 are never written, then
    # computed on and dropped by a masked store, as llama.cpp does.
    # fmt: off
    @T.function
    def f(A: T.Tensor((32,), "float32"), B: T.Tensor((32,), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((32,), "float32", scope="global.vtcm")])
        W = T.alloc_tensor(ty_args=[T.Tensor((32,), "float32", scope="global.vtcm")])
        T.hexagon.dma_push(T.address_of(V[0]), T.address_of(A[0]), 80, 80, 80, 1)
        T.hexagon.dma_push(T.address_of(W[0]), T.address_of(B[0]), 128, 128, 128, 1)
        T.hexagon.dma_wait(0)
        s = T.hvx.Vsf_vadd_VsfVsf(V[T.Ramp(0, 1, 32)], V[T.Ramp(0, 1, 32)])
        T.hvx.vmem_QRIV(T.hvx.Q_vsetq_R(80), T.address_of(W[0]), s)
        T.hexagon.dma_push(T.address_of(B[0]), T.address_of(W[0]), 128, 128, 128, 1)
        T.hexagon.dma_wait(0)
    # fmt: on

    a = np.arange(32, dtype="float32")
    b = np.full(32, -1.0, "float32")
    result = harness.run(f, {"A": a, "B": b})
    assert result.report.verdict == "clean", result.report.format()
    np.testing.assert_array_equal(result.outputs["B"], np.concatenate([2 * a[:20], b[20:]]))


# -- coverage ---------------------------------------------------------------


def test_unmodeled_op_is_incomplete_never_clean():
    # fmt: off
    @T.function
    def f(A: T.Tensor((32,), "int32"), B: T.Tensor((32,), "int32")):
        a = A[T.Ramp(0, 1, 32)]
        B[T.Ramp(0, 1, 32)] = T.hvx.V_vgetqfext_VR(a, 3)
    # fmt: on

    z = np.zeros(32, "int32")
    report = harness.check(f, {"A": z, "B": z}, expected={"B": z})
    assert report.verdict == "incomplete"
    assert "tirx.hvx.V_vgetqfext_VR" in report.findings[0].message


def test_vector_loads_and_stores():
    # fmt: off
    @T.function
    def f(A: T.Tensor((64,), "int32"), B: T.Tensor((64,), "int32")):
        for i in range(2):
            B[T.Ramp(i * 32, 1, 32)] = A[T.Ramp(i * 32, 1, 32)] + T.Broadcast(T.int32(3), 32)
    # fmt: on

    a = np.arange(64, dtype="int32")
    report = harness.check(f, {"A": a, "B": np.zeros_like(a)}, expected={"B": a + 3})
    assert report.verdict == "clean", report.format()


def test_report_to_dict():
    a = _a()
    d = harness.racecheck(add_one_no_pop, {"A": a}).to_dict()
    assert d["verdict"] == "error"
    assert all(f["id"].startswith("hexagon:") for f in d["findings"])


def test_missing_input_is_an_error():
    with pytest.raises(ValueError, match="missing input"):
        harness.run(add_one, {})


if __name__ == "__main__":
    tvm_tirx.testing.main()
