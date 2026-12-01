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
"""Symbolic checks for every shape: proofs, counterexamples, and replays."""

import importlib.util
import pathlib

import numpy as np
import pytest

import tvm_tirx.testing
from tvm_tirx.backend.hexagon import harness
from tvm_tirx.script import tirx as T

z3 = pytest.importorskip("z3")

_spec = importlib.util.spec_from_file_location(
    "_hexagon_e2e_rms_norm", pathlib.Path(__file__).with_name("test_e2e_rms_norm.py")
)
_e2e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_e2e)
BUGS, make_rms_norm = _e2e.BUGS, _e2e.make_rms_norm

NE0, BLOCK = 256, 2
ROW_BYTES = NE0 * 4
VTCM = "global.vtcm"

SCALE_BUGS = {
    None: "correct",
    "same_slot": "prefetches block b + 1 into the slot block b is computed from",
    "prefetch_past_end": "the prefetch guard is b + 1 <= nb instead of b + 1 < nb",
    "single_out": "every block's result goes to output slot 0",
    "whole_input": "stages the whole input in VTCM instead of two blocks",
}


def make_scale(bug=None):
    """``Y = 2 * X`` for X of shape (n, 256), double-buffered like llama.cpp."""
    assert bug in SCALE_BUGS
    next_slot = 0 if bug == "same_slot" else 1
    past = 1 if bug == "prefetch_past_end" else 0
    out_slots = 1 if bug == "single_out" else 2
    whole = bug == "whole_input"
    n = T.dynamic("n", "int32")

    # fmt: off
    @T.function
    def scale(X: T.Tensor((n, NE0), "float32"), Y: T.Tensor((n, NE0), "float32")):
        IN = T.alloc_tensor(ty_args=[T.Tensor((2, BLOCK, NE0), "float32", scope=VTCM)])
        OUT = T.alloc_tensor(ty_args=[T.Tensor((2, BLOCK, NE0), "float32", scope=VTCM)])
        if whole:
            ALL = T.alloc_tensor(ty_args=[T.Tensor((n, NE0), "float32", scope=VTCM)])  # noqa: F841
        nb = n // BLOCK
        T.hexagon.dma_push(T.address_of(IN[0, 0, 0]), T.address_of(X[0, 0]),
                           ROW_BYTES, ROW_BYTES, ROW_BYTES, BLOCK)
        for b in range(nb):
            if b + 1 < nb + past:
                T.hexagon.dma_push(T.address_of(IN[(b + next_slot) % 2, 0, 0]),
                                   T.address_of(X[(b + 1) * BLOCK, 0]),
                                   ROW_BYTES, ROW_BYTES, ROW_BYTES, BLOCK)
            if b >= 2:
                T.hexagon.dma_pop()  # store of block b - 2
            T.hexagon.dma_pop()  # load of block b
            for r in range(BLOCK):
                for i in range(NE0):
                    OUT[b % out_slots, r, i] = IN[b % 2, r, i] * T.float32(2)
            T.hexagon.dma_push(T.address_of(Y[b * BLOCK, 0]),
                               T.address_of(OUT[b % out_slots, 0, 0]),
                               ROW_BYTES, ROW_BYTES, ROW_BYTES, BLOCK)
        T.hexagon.dma_flush()
    # fmt: on

    return scale


def even(symbols):
    return [symbols["n"] % BLOCK == 0]


def kinds(report):
    return {f.kind for f in report.findings}


def test_correct_pipeline_is_proven_for_every_n():
    result = harness.symcheck(make_scale(), assume=even)
    assert result.proven == ["bounds", "vtcm", "dma"], result.report.format()
    assert result.report.verdict == "clean"
    assert set(result.symbols) == {"n"}


def test_missing_assumption_gives_a_counterexample_shape():
    # Without n % 2 == 0, the prologue already reads past X for n = 1.
    result = harness.symcheck(make_scale())
    assert "bounds" not in result.proven
    oob = result.report.by_kind("out_of_bounds")[0]
    assert oob.details["counterexample"]["n"] % 2 == 1, oob.message


@pytest.mark.parametrize(
    "bug, kind",
    [
        ("same_slot", "write_read"),
        ("prefetch_past_end", "out_of_bounds"),
        ("single_out", "read_write"),
        ("whole_input", "vtcm_capacity"),
    ],
)
def test_bug_gives_a_counterexample(bug, kind):
    result = harness.symcheck(make_scale(bug), assume=even)
    assert result.report.verdict == "error", result.report.format()
    assert kind in kinds(result.report), result.report.format()
    assert all("counterexample" in f.details for f in result.report.findings)


def test_vtcm_counterexample_overflows_and_a_bound_proves_it():
    result = harness.symcheck(make_scale("whole_input"), assume=even)
    cex = result.report.by_kind("vtcm_capacity")[0].details["counterexample"]
    staging = 2 * 2 * BLOCK * ROW_BYTES
    assert cex["n"] * ROW_BYTES + staging > harness.DEFAULT_VTCM_CAPACITY
    # Bounding n below the overflow proves it.
    limit = (harness.DEFAULT_VTCM_CAPACITY - staging) // ROW_BYTES
    ok = harness.symcheck(make_scale("whole_input"), bounds={"n": (2, limit)}, assume=even)
    assert "vtcm" in ok.proven, ok.report.format()


@pytest.mark.parametrize("bug", ["same_slot", "single_out"])
def test_counterexample_replays_in_the_interpreter(bug):
    result = harness.symcheck(make_scale(bug), assume=even, bounds={"n": (2, 16)})
    finding = next(f for f in result.report.findings if f.kind in ("write_read", "read_write"))
    n = finding.details["counterexample"]["n"]
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, NE0)).astype(np.float32)
    report = harness.racecheck(make_scale(bug), {"X": x, "Y": np.zeros_like(x)})
    assert finding.kind in kinds(report), report.format()


def test_correct_pipeline_runs_clean_at_a_symbolic_shape():
    x = np.arange(6 * NE0, dtype=np.float32).reshape(6, NE0)
    report = harness.check(make_scale(), {"X": x, "Y": np.zeros_like(x)}, {"Y": 2 * x})
    assert report.verdict == "clean", report.format()


# -- the fixed-shape rms_norm of test_e2e_rms_norm ---------------------------------

RMS_EXPECTED = {
    None: set(),
    "no_weight_wait": {"write_read", "write_write"},
    "one_pop": {"write_read", "read_write"},
    "same_slot": {"write_read", "write_write"},
    "single_out": {"read_write"},
    "no_flush": {"dma_outstanding_at_exit"},
    "prefetch_past_end": {"out_of_bounds"},
    "overlapping_rows": {"dma_descriptor"},
}


@pytest.mark.parametrize("bug", list(BUGS))
def test_rms_norm_bugs_without_running(bug):
    result = harness.symcheck(make_rms_norm(bug))
    assert kinds(result.report) == RMS_EXPECTED[bug], result.report.format()
    if bug is None:
        assert result.proven == ["bounds", "vtcm", "dma"]


# -- what symcheck does not prove -----------------------------------------------------


# -- DMA in two nested loops -------------------------------------------------------------

TILE = 64  # floats per DMA tile
TILE_BYTES = TILE * 4

NESTED_BUGS = {
    None: "correct",
    "no_next_row": "forgets to prefetch the first tile of the next row",
    "into_current": "prefetches the next tile into the slot being summed",
}


def make_row_sum(bug=None):
    """``Y[r] = sum(X[r, :])`` streaming each row tile by tile through two slots.

    The prefetch of the tile after (r, kt) is (r, kt + 1), or (r + 1, 0) at the
    end of a row: the queue runs across both loops, as in a matmul K loop.
    """
    assert bug in NESTED_BUGS
    next_row = bug != "no_next_row"
    ahead = 0 if bug == "into_current" else 1
    m, kd = T.dynamic("m", "int32"), T.dynamic("kd", "int32")

    # fmt: off
    @T.function
    def row_sum(X: T.Tensor((m, kd), "float32"), Y: T.Tensor((m,), "float32")):
        IN = T.alloc_tensor(ty_args=[T.Tensor((2, TILE), "float32", scope=VTCM)])
        nk = kd // TILE
        T.hexagon.dma_push(T.address_of(IN[0, 0]), T.address_of(X[0, 0]), 0, 0, TILE_BYTES, 1)
        for r in range(m):
            for kt in range(nk):
                if kt + 1 < nk:
                    T.hexagon.dma_push(T.address_of(IN[(kt + ahead) % 2, 0]),
                                       T.address_of(X[r, (kt + 1) * TILE]), 0, 0, TILE_BYTES, 1)
                if next_row:
                    if kt + 1 == nk and r + 1 < m:
                        T.hexagon.dma_push(T.address_of(IN[(kt + ahead) % 2, 0]),
                                           T.address_of(X[r + 1, 0]), 0, 0, TILE_BYTES, 1)
                T.hexagon.dma_pop()
                if kt == 0:
                    Y[r] = T.float32(0)
                for i in range(TILE):
                    Y[r] = Y[r] + IN[kt % 2, i]
    # fmt: on

    return row_sum


def tiles_even(symbols):
    return [symbols["kd"] % (2 * TILE) == 0]


def test_nested_pipeline_is_proven():
    result = harness.symcheck(make_row_sum(), assume=tiles_even)
    assert result.proven == ["bounds", "vtcm", "dma"], result.report.format()


def test_nested_pipeline_needs_an_even_tile_count():
    # With an odd number of tiles per row, the next row's first tile lands in
    # slot 1, and the prefetch of its second tile overwrites it in flight.
    result = harness.symcheck(
        make_row_sum(), assume=lambda s: [s["kd"] % TILE == 0], bounds={"kd": (TILE, 4096)}
    )
    finding = result.report.by_kind("write_write")[0]
    cex = finding.details["counterexample"]
    assert (cex["kd"] // TILE) % 2 == 1, finding.message


@pytest.mark.parametrize(
    "bug, kind", [("no_next_row", "dma_pop_empty"), ("into_current", "write_read")]
)
def test_nested_bug_gives_a_counterexample(bug, kind):
    result = harness.symcheck(make_row_sum(bug), assume=tiles_even)
    assert kind in kinds(result.report), result.report.format()
    assert "dma" not in result.proven


def test_nested_pipeline_runs_clean():
    x = np.arange(3 * 4 * TILE, dtype=np.float32).reshape(3, 4 * TILE) / 100
    report = harness.check(
        make_row_sum(), {"X": x, "Y": np.zeros(3, np.float32)}, {"Y": x.sum(axis=1)}
    )
    assert report.verdict == "clean", report.format()


def test_three_deep_dma_is_incomplete():
    # fmt: off
    @T.function
    def deep(X: T.Tensor((4, 4, 4, 256), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((256,), "float32", scope=VTCM)])
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    T.hexagon.dma_push(T.address_of(V[0]), T.address_of(X[a, b, c, 0]),
                                       0, 0, 1024, 1)
                    T.hexagon.dma_pop()
    # fmt: on
    result = harness.symcheck(deep)
    assert "dma" not in result.proven
    assert result.report.verdict == "incomplete", result.report.format()


# -- DMA on hardware threads ---------------------------------------------------------------

NT = 6

MT_BUGS = {
    None: "correct",
    "every_thread_loads_weight": "every thread DMAs the weight into the one shared buffer",
    "no_barrier": "threads read the weight without waiting for thread 0's load",
    "shared_in": "the input slots are allocated outside the region, so threads share them",
    "skip_last_pop": "a thread never pops its last block, reads it in flight, and ends with it",
}


def make_scale_mt(bug=None):
    """``Y[t] = X[t] * W`` with thread t streaming its own n rows; thread 0 loads W."""
    assert bug in MT_BUGS
    loaders = NT if bug == "every_thread_loads_weight" else 1
    barrier = bug != "no_barrier"
    shared = bug == "shared_in"
    pops = 0 if bug == "skip_last_pop" else 1
    n = T.dynamic("n", "int32")

    # fmt: off
    @T.function
    def scale_mt(X: T.Tensor((NT, n, NE0), "float32"), W: T.Tensor((NE0,), "float32"),
                 Y: T.Tensor((NT, n, NE0), "float32")):
        VW = T.alloc_tensor(ty_args=[T.Tensor((NE0,), "float32", scope=VTCM)])
        SHARED = T.alloc_tensor(ty_args=[T.Tensor((2, BLOCK, NE0), "float32", scope=VTCM)])
        nb = n // BLOCK
        with T.parallel_launch():
            PRIVATE = T.alloc_tensor(ty_args=[T.Tensor((2, BLOCK, NE0), "float32", scope=VTCM)])
            IN = SHARED if shared else PRIVATE
            for t in T.parallel(NT):
                if t < loaders:
                    T.hexagon.dma_push(T.address_of(VW[0]), T.address_of(W[0]), 0, 0,
                                       ROW_BYTES, 1)
                    T.hexagon.dma_pop()
            if barrier:
                T.cpu_parallel_barrier()
            for t in T.parallel(NT):
                T.hexagon.dma_push(T.address_of(IN[0, 0, 0]), T.address_of(X[t, 0, 0]),
                                   ROW_BYTES, ROW_BYTES, ROW_BYTES, BLOCK)
                for b in range(nb):
                    if b + 1 < nb:
                        T.hexagon.dma_push(T.address_of(IN[(b + 1) % 2, 0, 0]),
                                           T.address_of(X[t, (b + 1) * BLOCK, 0]),
                                           ROW_BYTES, ROW_BYTES, ROW_BYTES, BLOCK)
                    if b + 1 < nb + pops:
                        T.hexagon.dma_pop()
                    for r in range(BLOCK):
                        for i in range(NE0):
                            Y[t, b * BLOCK + r, i] = IN[b % 2, r, i] * VW[i]
    # fmt: on

    return scale_mt


def test_threaded_pipeline_is_proven():
    result = harness.symcheck(make_scale_mt(), assume=even)
    assert result.proven == ["bounds", "vtcm", "dma"], result.report.format()


@pytest.mark.parametrize(
    "bug, kind",
    [
        ("every_thread_loads_weight", "write_write"),
        ("no_barrier", "write_read"),
        ("shared_in", "write_write"),
        ("skip_last_pop", "dma_outstanding_at_exit"),
    ],
)
def test_threaded_bug_gives_a_counterexample(bug, kind):
    result = harness.symcheck(make_scale_mt(bug), assume=even)
    assert kind in kinds(result.report), result.report.format()
    finding = result.report.by_kind(kind)[0]
    assert "thread" in " ".join(finding.details["counterexample"]), finding.message


@pytest.mark.parametrize("bug", [None, "every_thread_loads_weight", "no_barrier", "shared_in"])
def test_threaded_findings_agree_with_the_interpreter(bug):
    rng = np.random.default_rng(2)
    data = {
        "X": rng.standard_normal((NT, 4, NE0)).astype(np.float32),
        "W": rng.standard_normal(NE0).astype(np.float32),
        "Y": np.zeros((NT, 4, NE0), np.float32),
    }
    races = {"write_read", "read_write", "write_write"}
    ran = kinds(harness.racecheck(make_scale_mt(bug), data)) & races
    proved = kinds(harness.symcheck(make_scale_mt(bug), assume=even).report) & races
    assert bool(ran) == bool(proved) == (bug is not None), (ran, proved)


def make_row_sum_mt(bug=None):
    """``row_sum`` with the rows split over the hardware threads, each row its own pipeline."""
    ahead = 0 if bug == "into_current" else 1
    m, kd = T.dynamic("m", "int32"), T.dynamic("kd", "int32")

    # fmt: off
    @T.function
    def row_sum_mt(X: T.Tensor((m, kd), "float32"), Y: T.Tensor((m,), "float32")):
        for r in T.parallel(m):
            IN = T.alloc_tensor(ty_args=[T.Tensor((2, TILE), "float32", scope=VTCM)])
            nk = kd // TILE
            T.hexagon.dma_push(T.address_of(IN[0, 0]), T.address_of(X[r, 0]), 0, 0,
                               TILE_BYTES, 1)
            Y[r] = T.float32(0)
            for kt in range(nk):
                if kt + 1 < nk:
                    T.hexagon.dma_push(T.address_of(IN[(kt + ahead) % 2, 0]),
                                       T.address_of(X[r, (kt + 1) * TILE]), 0, 0, TILE_BYTES, 1)
                T.hexagon.dma_pop()
                for i in range(TILE):
                    Y[r] = Y[r] + IN[kt % 2, i]
    # fmt: on

    return row_sum_mt


def test_nested_pipeline_on_threads():
    # Each thread gets a chunk of rows whose size depends on m: the counts are
    # proven for every m and every thread.
    def tiles(s):
        return [s["kd"] % TILE == 0]

    result = harness.symcheck(make_row_sum_mt(), assume=tiles)
    assert result.proven == ["bounds", "vtcm", "dma"], result.report.format()
    bad = harness.symcheck(make_row_sum_mt("into_current"), assume=tiles)
    assert "write_read" in kinds(bad.report), bad.report.format()
    x = np.arange(7 * 2 * TILE, dtype=np.float32).reshape(7, 2 * TILE) / 100
    report = harness.check(
        make_row_sum_mt(), {"X": x, "Y": np.zeros(7, np.float32)}, {"Y": x.sum(axis=1)}
    )
    assert report.verdict == "clean", report.format()


def test_data_dependent_thread_id_is_incomplete():
    # The rms_norm test reads its thread id back from memory, which symcheck cannot follow.
    result = harness.symcheck(_e2e.make_rms_norm_mt())
    assert "dma" not in result.proven
    assert result.report.verdict == "incomplete", result.report.format()


def test_data_dependent_index_is_review():
    # fmt: off
    @T.function
    def gather(X: T.Tensor((16,), "float32"), idx: T.Tensor((4,), "int32"),
               Y: T.Tensor((4,), "float32")):
        for k in range(4):
            Y[k] = X[idx[k]]
    # fmt: on
    result = harness.symcheck(gather)
    finding = result.report.by_kind("out_of_bounds")[0]
    assert finding.status == "review", result.report.format()


if __name__ == "__main__":
    tvm_tirx.testing.main()
