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


def test_nested_dma_is_incomplete():
    # fmt: off
    @T.function
    def nested(X: T.Tensor((4, 4, 256), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((256,), "float32", scope=VTCM)])
        for a in range(4):
            for b in range(4):
                T.hexagon.dma_push(T.address_of(V[0]), T.address_of(X[a, b, 0]), 0, 0, 1024, 1)
                T.hexagon.dma_pop()
    # fmt: on
    result = harness.symcheck(nested)
    assert "dma" not in result.proven
    assert result.report.verdict == "incomplete", result.report.format()


def test_dma_on_hardware_threads_is_incomplete():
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
