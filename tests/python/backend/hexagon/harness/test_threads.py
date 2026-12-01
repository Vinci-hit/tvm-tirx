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
"""Tests for hardware threads and barriers in the Hexagon harness."""

import numpy as np
import pytest

import tvm_tirx.testing
from tvm_tirx.backend.hexagon import harness
from tvm_tirx.script import tirx as T


def kinds(report):
    return sorted({f.kind for f in report.findings})


def make_reverse(barrier):
    # fmt: off
    @T.function
    def reverse(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32")):
        with T.parallel_launch():
            for i in T.parallel(64):
                A[i] = T.float32(i)
            if barrier:
                T.cpu_parallel_barrier()
            for i in T.parallel(64):
                B[i] = A[63 - i]
    # fmt: on
    return reverse


def test_barrier_orders_threads():
    z = np.zeros(64, "float32")
    want = np.arange(64, dtype="float32")[::-1]
    report = harness.check(make_reverse(True), {"A": z, "B": z}, expected={"B": want})
    assert report.verdict == "clean", report.format()


def test_missing_barrier_is_a_race_between_threads():
    z = np.zeros(64, "float32")
    report = harness.racecheck(make_reverse(False), {"A": z, "B": z})
    assert kinds(report) == ["read_write", "write_read"]
    race = report.by_kind("write_read")[0]
    assert race.details["first"].startswith("thread ") and "store" in race.details["first"]
    assert race.details["second"].startswith("thread ") and "load" in race.details["second"]
    assert "barrier" in race.details["hint"]


def test_one_thread_runs_with_num_threads_1():
    z = np.zeros(64, "float32")
    assert harness.racecheck(make_reverse(False), {"A": z, "B": z}, num_threads=1).verdict == (
        "clean"
    )


def test_work_is_split_into_contiguous_chunks():
    # fmt: off
    @T.function
    def who(A: T.Tensor((12,), "int32")):
        with T.parallel_launch():
            W = T.alloc_tensor(ty_args=[T.Tensor((1,), "int32")])  # private to each thread
            for t in T.parallel(4):
                W[0] = t
            for i in T.parallel(12):
                A[i] = W[0]
    # fmt: on

    result = harness.run(who, {"A": np.zeros(12, "int32")}, num_threads=4)
    assert result.report.verdict == "clean", result.report.format()
    assert result.outputs["A"].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]


def test_num_threads_comes_from_the_target():
    # fmt: off
    @T.function
    def count(A: T.Tensor((8,), "int32")):
        with T.parallel_launch():
            for t in T.parallel(8):
                A[t] = 1
    # fmt: on

    z = np.zeros(8, "int32")
    assert harness.run(count, {"A": z}, target="qcom/sm8750").outputs["A"].sum() == 8


def test_bare_parallel_loop_joins_before_the_next_statement():
    # fmt: off
    @T.function
    def f(A: T.Tensor((32,), "float32"), B: T.Tensor((32,), "float32")):
        for i in T.parallel(32):
            A[i] = T.float32(2)
        for i in range(32):
            B[i] = A[31 - i] + T.float32(1)
    # fmt: on

    z = np.zeros(32, "float32")
    report = harness.check(f, {"A": z, "B": z}, expected={"B": np.full(32, 3, "float32")})
    assert report.verdict == "clean", report.format()


# -- barriers that do not line up ----------------------------------------------


def test_barrier_skipped_by_some_threads_hangs():
    # fmt: off
    @T.function
    def f(A: T.Tensor((6,), "int32")):
        with T.parallel_launch():
            me = T.alloc_tensor(ty_args=[T.Tensor((1,), "int32")])
            for t in T.parallel(6):
                me[0] = t
            if me[0] < 3:
                T.cpu_parallel_barrier()
    # fmt: on

    report = harness.racecheck(f, {"A": np.zeros(6, "int32")})
    assert kinds(report) == ["barrier_mismatch"]
    assert "never reach" in report.findings[0].message


def test_barrier_inside_parallel_loop():
    # fmt: off
    @T.function
    def f(A: T.Tensor((4,), "int32")):
        with T.parallel_launch():
            for i in T.parallel(4):  # 6 threads, 4 iterations: threads 4 and 5 get none
                A[i] = 1
                T.cpu_parallel_barrier()
    # fmt: on

    report = harness.racecheck(f, {"A": np.zeros(4, "int32")})
    messages = " ".join(f.message for f in report.findings)
    assert kinds(report) == ["barrier_mismatch"]
    assert "inside a parallel loop" in messages and "never reach" in messages


def test_barrier_outside_a_launch():
    # fmt: off
    @T.function
    def f(A: T.Tensor((4,), "int32")):
        T.cpu_parallel_barrier()
    # fmt: on

    assert kinds(harness.racecheck(f, {"A": np.zeros(4, "int32")})) == ["barrier_mismatch"]


# -- DMA with threads ------------------------------------------------------------


def make_broadcast(pop_before_barrier):
    """Thread 0 loads a table into shared VTCM; every thread then reads it."""

    # fmt: off
    @T.function
    def f(A: T.Tensor((64,), "float32"), B: T.Tensor((6, 64), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((64,), "float32", scope="global.vtcm")])
        with T.parallel_launch():
            me = T.alloc_tensor(ty_args=[T.Tensor((1,), "int32")])
            for t in T.parallel(6):
                me[0] = t
            if me[0] == 0:
                T.hexagon.dma_push(T.address_of(V[0]), T.address_of(A[0]), 0, 0, 256, 1)
                if pop_before_barrier:
                    T.hexagon.dma_pop()
            T.cpu_parallel_barrier()
            for t in T.parallel(6):
                for k in range(64):
                    B[t, k] = V[k]
            if me[0] == 0:
                if not pop_before_barrier:
                    T.hexagon.dma_pop()
    # fmt: on

    return f


def test_dma_retired_before_a_barrier_is_visible_to_all_threads():
    a = np.arange(64, dtype="float32")
    report = harness.check(
        make_broadcast(True),
        {"A": a, "B": np.zeros((6, 64), "float32")},
        expected={"B": np.tile(a, (6, 1))},
    )
    assert report.verdict == "clean", report.format()


def test_barrier_does_not_wait_for_another_threads_dma():
    # The barrier orders the threads, not thread 0's DMA job: it is still in flight.
    a = np.arange(64, dtype="float32")
    report = harness.racecheck(make_broadcast(False), {"A": a, "B": np.zeros((6, 64), "float32")})
    assert "write_read" in kinds(report)
    assert all("DMA job" in f.details["first"] for f in report.by_kind("write_read"))


def test_each_thread_has_its_own_dma_queue():
    # fmt: off
    @T.function
    def f(A: T.Tensor((64,), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((64,), "float32", scope="global.vtcm")])
        with T.parallel_launch():
            me = T.alloc_tensor(ty_args=[T.Tensor((1,), "int32")])
            for t in T.parallel(6):
                me[0] = t
            if me[0] == 0:
                T.hexagon.dma_push(T.address_of(V[0]), T.address_of(A[0]), 0, 0, 256, 1)
            T.cpu_parallel_barrier()
            if me[0] == 1:
                T.hexagon.dma_pop()  # thread 1's queue is empty
    # fmt: on

    report = harness.racecheck(f, {"A": np.zeros(64, "float32")})
    assert kinds(report) == ["dma_outstanding_at_exit", "dma_pop_empty"]
    assert "thread 0" in report.by_kind("dma_outstanding_at_exit")[0].message


def test_private_vtcm_counts_once_per_thread():
    # fmt: off
    @T.function
    def f(A: T.Tensor((4,), "int32")):
        with T.parallel_launch():
            V = T.alloc_tensor(ty_args=[T.Tensor((2**20,), "int8", scope="global.vtcm")])  # noqa: F841
            for t in T.parallel(4):
                A[t] = 1
    # fmt: on

    z = np.zeros(4, "int32")
    assert harness.racecheck(f, {"A": z}, num_threads=6).verdict == "clean"  # 6 MiB
    assert kinds(harness.racecheck(f, {"A": z}, num_threads=9)) == ["vtcm_capacity"]


@pytest.mark.parametrize("n", [1, 2, 3, 7])
def test_uneven_splits(n):
    z = np.zeros(64, "float32")
    want = np.arange(64, dtype="float32")[::-1]
    report = harness.check(
        make_reverse(True), {"A": z, "B": z}, expected={"B": want}, num_threads=n
    )
    assert report.verdict == "clean", report.format()


if __name__ == "__main__":
    tvm_tirx.testing.main()
