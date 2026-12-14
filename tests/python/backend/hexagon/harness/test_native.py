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
"""The Rust engine of the harness (stage 1: scalar kernels on one thread) against the Python one.

Each kernel runs with both engines through ``harness.diff.run_both``, which requires the same
verdict, finding kinds, step count and outputs.  The Rust library is built with cargo when it is
not found, as ``tests/python/ir/test_op_rust.py`` builds its example.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tvm_tirx.backend.hexagon import harness
from tvm_tirx.backend.hexagon.harness import diff, native
from tvm_tirx.script import tirx as T

RUST_DIR = Path(__file__).resolve().parents[5] / "rust"
VTCM = "global.vtcm"


@pytest.fixture(scope="module", autouse=True)
def rust_engine():
    if native.available():
        return
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
    if not os.access(cargo, os.X_OK) or not shutil.which("tvm-tirx-config"):
        pytest.skip(f"{native.load_error()}; building it needs cargo and tvm-tirx-config on PATH")
    subprocess.run(
        [
            cargo,
            "build",
            "-p",
            "tirx-hexagon-harness",
            "--manifest-path",
            str(RUST_DIR / "Cargo.toml"),
        ],
        check=True,
    )
    native._LOAD_ERROR = None  # pylint: disable=protected-access
    assert native.available(), native.load_error()


def both(func, inputs, **kwargs):
    record = diff.run_both(func, inputs, **kwargs)
    assert record["status"] == "agree", record
    return record


n = T.dynamic("n", "int32")


# fmt: off
@T.function
def affine(X: T.Tensor((n,), "float32"), Y: T.Tensor((n,), "float32")):
    for i in range(n):
        Y[i] = X[i] * T.float32(2) + T.float32(1)


@T.function
def integers(A: T.Tensor((16,), "int32"), B: T.Tensor((16,), "int32"), C: T.Tensor((4,), "int16")):
    for i in range(16):
        B[i] = (A[i] // 3) * 7 + A[i] % 5 - T.truncdiv(A[i], 4) + T.truncmod(A[i], 3)
    acc = T.alloc_tensor(ty_args=[T.Tensor((1,), "int32")])
    acc[0] = 0
    for i in range(16):
        if A[i] > 0:
            acc[0] = acc[0] + A[i]
        else:
            acc[0] = acc[0] - A[i] * A[i]
    C[0] = T.Cast("int16", acc[0] * 100000)
    C[1] = T.Cast("int16", T.max(A[0], A[1]) << 3)
    C[2] = T.Cast("int16", (A[2] >> 1) ^ (A[3] & 255) | 1)
    C[3] = T.Cast("int16", T.Select(A[4] < A[5], A[4], A[5]))


@T.function
def math(X: T.Tensor((32,), "float32"), Y: T.Tensor((32,), "float32"),
         H: T.Tensor((32,), "float16")):
    for i in range(32):
        Y[i] = T.exp(X[i]) + T.sigmoid(X[i]) + T.sqrt(T.fabs(X[i])) + T.floor(X[i] * T.float32(3))
        H[i] = T.Cast("float16", X[i]) * T.float16(1.5) + T.float16(0.1)


@T.function
def past_end(X: T.Tensor((8,), "float32"), Y: T.Tensor((8,), "float32")):
    for i in range(9):
        Y[i] = X[i]


@T.function
def asserting(X: T.Tensor((8,), "int32")):
    for i in range(8):
        assert X[i] >= 0, "negative"
        X[i] = X[i] + 1


@T.function
def unwritten(X: T.Tensor((8,), "float32"), Y: T.Tensor((8,), "float32")):
    tmp = T.alloc_tensor(ty_args=[T.Tensor((8,), "float32", scope=VTCM)])
    for i in range(7):
        tmp[i] = X[i]
    for i in range(8):
        Y[i] = tmp[i] + T.float32(1)


@T.function
def big_vtcm(X: T.Tensor((8,), "float32")):
    a = T.alloc_tensor(ty_args=[T.Tensor((4096,), "float32", scope=VTCM)])
    b = T.alloc_tensor(ty_args=[T.Tensor((4096,), "float32", scope=VTCM)])
    a[0] = X[0]
    b[0] = a[0]
    X[1] = b[0]


@T.function
def with_dma(X: T.Tensor((64,), "uint8"), Y: T.Tensor((64,), "uint8")):
    V = T.alloc_tensor(ty_args=[T.Tensor((64,), "uint8", scope=VTCM)])
    T.hexagon.dma_push(T.address_of(V[0]), T.address_of(X[0]), 64, 64, 64, 1)
    T.hexagon.dma_pop()
    for i in range(64):
        Y[i] = V[i]
# fmt: on


def test_affine_is_clean_and_exact():
    x = np.linspace(-3, 3, 20, dtype="float32")
    record = both(affine, {"X": x, "Y": np.zeros_like(x)})
    assert record["rs_verdict"] == "clean" and record["outputs"] == "exact"
    result = native.run(affine, {"X": x, "Y": np.zeros_like(x)})
    np.testing.assert_array_equal(result.outputs["Y"], x * 2 + 1)


def test_integer_arithmetic_wraps_and_divides_like_numpy():
    rng = np.random.default_rng(0)
    a = rng.integers(-1000, 1000, size=16, dtype="int32")
    record = both(integers, {"A": a, "B": np.zeros_like(a), "C": np.zeros(4, "int16")})
    assert record["outputs"] == "exact"


def test_math_matches_within_rounding():
    x = np.linspace(-4, 4, 32, dtype="float32")
    inputs = {"X": x, "Y": np.zeros_like(x), "H": np.zeros(32, "float16")}
    record = both(math, inputs)
    assert record["outputs"] in ("exact", "close")


def test_out_of_bounds_stops_the_run():
    x = np.ones(8, "float32")
    record = both(past_end, {"X": x, "Y": np.zeros_like(x)})
    assert record["rs_kinds"] == ["out_of_bounds"] and record["rs_stopped"]


def test_failed_assert():
    record = both(asserting, {"X": np.array([0, 1, -2, 3, 4, 5, 6, 7], "int32")})
    assert record["rs_kinds"] == ["assert_failed"]


def test_unwritten_vtcm_reaches_the_output():
    x = np.ones(8, "float32")
    record = both(unwritten, {"X": x, "Y": np.zeros_like(x)})
    assert record["rs_kinds"] == ["uninitialized_dependency", "uninitialized_read"]


def test_vtcm_capacity():
    record = both(big_vtcm, {"X": np.ones(8, "float32")}, vtcm_capacity=20000)
    assert record["rs_kinds"] == ["vtcm_capacity"]


def test_step_limit():
    x = np.ones(64, "float32")
    record = both(affine, {"X": x, "Y": np.zeros_like(x)}, max_steps=40)
    assert record["rs_kinds"] == ["step_limit"]


def test_missing_input_raises():
    with pytest.raises(ValueError, match="missing input"):
        native.run(affine, {"X": np.ones(4, "float32")})


def test_unmodeled_kernels_are_incomplete_never_clean():
    x = np.arange(64, dtype="uint8")
    assert harness.run(with_dma, {"X": x, "Y": np.zeros_like(x)}).report.verdict == "clean"
    result = native.run(with_dma, {"X": x, "Y": np.zeros_like(x)})
    assert result.report.verdict == "incomplete" and result.stopped
    record = diff.run_both(with_dma, {"X": x, "Y": np.zeros_like(x)})
    assert record["status"] == "not_covered" and "dma_push" in record["reason"]


def test_shadow_runs_and_summary(tmp_path, monkeypatch):
    path = tmp_path / "diff.jsonl"
    monkeypatch.setenv(diff.DIFF_ENV, str(path))
    x = np.ones(8, "float32")
    harness.check(affine, {"X": x, "Y": np.zeros_like(x)}, expected={"Y": x * 2 + 1})
    harness.run(with_dma, {"X": np.zeros(64, "uint8"), "Y": np.zeros(64, "uint8")})
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["status"] for r in records] == ["agree", "not_covered"]
    assert "test_shadow_runs_and_summary" in records[0]["test"]
    text = diff.summarize(records)
    assert "2 runs" in text and "dma_push" in text
    assert diff.main([str(path)]) == 0
