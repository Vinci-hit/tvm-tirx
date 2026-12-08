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
"""dma_wait(n) and if/else pipelines (one push per branch, dummy jobs) in the harness."""

import numpy as np
import pytest

from tvm_tirx.backend.hexagon import harness
from tvm_tirx.script import tirx as T

z3 = pytest.importorskip("z3")

NE0, BLOCK = 256, 2
ROW_BYTES = NE0 * 4
VTCM = "global.vtcm"

BUGS = {
    None: "correct",
    "wait_too_loose": "dma_wait(2) leaves the block about to be computed in flight",
    "no_dummy": "no dummy push in the last iteration, so dma_wait(1) waits for nothing",
    "dummy_is_real": "the else branch copies a real block past the end of X",
}


def make_prefetch(bug=None):
    """``Y = 2 * X``: prefetch block b + 1 while computing block b, retired with dma_wait(1).

    Like llama.cpp 2.0's dma_pipe: exactly one push per iteration, a dummy
    (nrows = 0) one in the last iteration, so ``dma_wait(1)`` always retires
    the block about to be computed and keeps the prefetch in flight.
    """
    assert bug in BUGS
    keep = 2 if bug == "wait_too_loose" else 1
    dummy_rows = BLOCK if bug == "dummy_is_real" else 0
    with_dummy = bug != "no_dummy"
    dummy_past = 1 if bug == "dummy_is_real" else 0
    n = T.dynamic("n", "int32")

    # fmt: off
    @T.function
    def prefetch(X: T.Tensor((n, NE0), "float32"), Y: T.Tensor((n, NE0), "float32")):
        IN = T.alloc_tensor(ty_args=[T.Tensor((2, BLOCK, NE0), "float32", scope=VTCM)])
        nb = n // BLOCK
        T.hexagon.dma_push(T.address_of(IN[0, 0, 0]), T.address_of(X[0, 0]),
                           ROW_BYTES, ROW_BYTES, ROW_BYTES, BLOCK)
        for b in range(nb):
            if b + 1 < nb:
                T.hexagon.dma_push(T.address_of(IN[(b + 1) % 2, 0, 0]),
                                   T.address_of(X[(b + 1) * BLOCK, 0]),
                                   ROW_BYTES, ROW_BYTES, ROW_BYTES, BLOCK)
            elif with_dummy:
                # A dummy job copies nothing; its pointers must still be valid.
                T.hexagon.dma_push(T.address_of(IN[(b + 1) % 2, 0, 0]),
                                   T.address_of(X[(b + 1) * BLOCK * dummy_past, 0]),
                                   ROW_BYTES, ROW_BYTES, ROW_BYTES, dummy_rows)
            T.hexagon.dma_wait(keep)
            for r in range(BLOCK):
                for i in range(NE0):
                    Y[b * BLOCK + r, i] = IN[b % 2, r, i] * T.float32(2)
        T.hexagon.dma_flush()
    # fmt: on

    return prefetch


def even(symbols):
    return [symbols["n"] % BLOCK == 0]


def kinds(report):
    return {f.kind for f in report.findings}


def run(func, rows=6):
    x = np.arange(rows * NE0, dtype=np.float32).reshape(rows, NE0)
    return harness.check(func, {"X": x, "Y": np.zeros_like(x)}, {"Y": 2 * x})


def test_wait_is_registered_and_lowers_to_the_shim():
    from tvm_tirx import ir
    from tvm_tirx.backend.hexagon import dma
    from tvm_tirx.backend.hexagon import op as hexagon_op

    assert dma.DMA_WAIT.name == "tirx.hexagon.dma_wait"
    assert dma.DMA_WAIT.get_attr("TCallEffectKind") == ir.CallEffectKind.Opaque
    call = hexagon_op.dma_wait(1)
    assert dma.describe(call).kind == "wait"
    with pytest.raises(ValueError, match="negative"):
        dma.validate(hexagon_op.dma_wait(-1))


def test_prefetch_pipeline_runs_clean():
    report = run(make_prefetch())
    assert report.verdict == "clean", report.format()


def test_prefetch_pipeline_is_proven_for_every_n():
    result = harness.symcheck(make_prefetch(), assume=even)
    assert result.proven == ["bounds", "vtcm", "dma"], result.report.format()


@pytest.mark.parametrize(
    "bug, run_kinds, sym_kinds",
    [
        ("wait_too_loose", {"write_read"}, {"write_read"}),
        ("no_dummy", {"write_read"}, {"write_read"}),
        ("dummy_is_real", set(), {"out_of_bounds"}),
    ],
)
def test_bugs(bug, run_kinds, sym_kinds):
    if run_kinds:
        report = run(make_prefetch(bug))
        assert run_kinds <= kinds(report), report.format()
    result = harness.symcheck(make_prefetch(bug), assume=even)
    assert result.report.verdict == "error", result.report.format()
    assert sym_kinds <= kinds(result.report), result.report.format()


def test_conditional_wait_is_incomplete_not_proven():
    n = T.dynamic("n", "int32")

    @T.function
    def f(X: T.Tensor((n, NE0), "float32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((NE0,), "float32", scope=VTCM)])
        T.hexagon.dma_push(T.address_of(V[0]), T.address_of(X[0, 0]), 4, 4, 4, 1)
        if n > 3:
            T.hexagon.dma_wait(0)
        T.hexagon.dma_flush()

    result = harness.symcheck(f)
    assert "dma" not in result.proven
    assert "conditional dma_wait" in result.report.format()
