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
"""The HMX queue (hmx_push / hmx_pop) in the harness: tile layout, numerics, races."""

import numpy as np
import pytest
import tvm_ffi

import tvm_tirx
from tvm_tirx import ir
from tvm_tirx.backend.hexagon import harness, hmx
from tvm_tirx.script import tirx as T

NR, NC, ND = 2, 2, 3  # output 64 x 64, reduction 96
TILE_ELEMS = 1024
VTCM = "global.vtcm"
RNG = np.random.default_rng(5)
A = RNG.standard_normal((NR * 32, ND * 32)).astype(np.float16)
W = RNG.standard_normal((ND * 32, NC * 32)).astype(np.float16)


def test_tile_layout_interleaves_row_pairs():
    m = np.arange(1024, dtype=np.int32).reshape(32, 32)
    t = hmx.to_tile(m)
    # Row 0 and row 1 alternate in the first vector: (0,0), (1,0), (0,1), (1,1), ...
    np.testing.assert_array_equal(t[:6], [m[0, 0], m[1, 0], m[0, 1], m[1, 1], m[0, 2], m[1, 2]])
    assert t[64] == m[2, 0]
    np.testing.assert_array_equal(hmx.from_tile(t), m)
    big = np.arange(64 * 96).reshape(64, 96)
    np.testing.assert_array_equal(hmx.matrix_from_tiles(hmx.tiles_from_matrix(big), 2, 3), big)


def test_compute_is_a_scaled_matmul():
    a_t, w_t = hmx.tiles_from_matrix(A), hmx.tiles_from_matrix(W, transpose=True)
    out = hmx.compute(a_t.tobytes(), w_t.tobytes(), hmx.column_scales(0.5, 1.0), NR, NC, ND)
    got = hmx.matrix_from_tiles(out, NR, NC).astype(np.float32)
    want = A.astype(np.float32) @ W.astype(np.float32) * 0.5 + 1.0
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-2)


BUGS = {
    None: "correct",
    "early_store": "DMAs the output out before hmx_pop",
    "no_pop": "never pops the HMX job",
    "overwrite_act": "loads the next activations into the tiles the job is still reading",
    "ddr_operand": "passes the DDR activations to HMX instead of the VTCM copy",
    "pop_twice": "pops the job twice",
}


def make_matmul(bug=None):
    a_bytes, w_bytes, o_bytes = NR * ND * 2048, NC * ND * 2048, NR * NC * 2048
    early = bug == "early_store"
    pop = bug != "no_pop"
    overwrite = bug == "overwrite_act"
    ddr = bug == "ddr_operand"
    twice = bug == "pop_twice"

    # fmt: off
    @T.function
    def matmul(AT: T.Tensor((NR * ND * TILE_ELEMS,), "float16"),
               WT: T.Tensor((NC * ND * TILE_ELEMS,), "float16"),
               S: T.Tensor((128,), "float16"),
               OT: T.Tensor((NR * NC * TILE_ELEMS,), "float16")):
        VA = T.alloc_tensor(ty_args=[T.Tensor((NR * ND * TILE_ELEMS,), "float16", scope=VTCM)])
        VW = T.alloc_tensor(ty_args=[T.Tensor((NC * ND * TILE_ELEMS,), "float16", scope=VTCM)])
        VS = T.alloc_tensor(ty_args=[T.Tensor((128,), "float16", scope=VTCM)])
        VO = T.alloc_tensor(ty_args=[T.Tensor((NR * NC * TILE_ELEMS,), "float16", scope=VTCM)])
        T.hexagon.dma_push(T.address_of(VA[0]), T.address_of(AT[0]), 0, 0, a_bytes, 1)
        T.hexagon.dma_push(T.address_of(VW[0]), T.address_of(WT[0]), 0, 0, w_bytes, 1)
        T.hexagon.dma_push(T.address_of(VS[0]), T.address_of(S[0]), 0, 0, 256, 1)
        T.hexagon.dma_flush()
        if ddr:
            T.hexagon.hmx_push(T.address_of(VO[0]), T.address_of(AT[0]), T.address_of(VW[0]),
                               T.address_of(VS[0]), NR, NC, ND)
        else:
            T.hexagon.hmx_push(T.address_of(VO[0]), T.address_of(VA[0]), T.address_of(VW[0]),
                               T.address_of(VS[0]), NR, NC, ND)
        if overwrite:
            T.hexagon.dma_push(T.address_of(VA[0]), T.address_of(AT[0]), 0, 0, a_bytes, 1)
            T.hexagon.dma_pop()
        if early:
            T.hexagon.dma_push(T.address_of(OT[0]), T.address_of(VO[0]), 0, 0, o_bytes, 1)
            T.hexagon.dma_pop()
        if pop:
            T.hexagon.hmx_pop()
        if twice:
            T.hexagon.hmx_pop()
        if not early:
            T.hexagon.dma_push(T.address_of(OT[0]), T.address_of(VO[0]), 0, 0, o_bytes, 1)
            T.hexagon.dma_pop()
    # fmt: on

    return matmul


def inputs():
    return {
        "AT": hmx.tiles_from_matrix(A).reshape(-1),
        "WT": hmx.tiles_from_matrix(W, transpose=True).reshape(-1),
        "S": hmx.column_scales().view(np.float16),
        "OT": np.zeros(NR * NC * TILE_ELEMS, np.float16),
    }


def reference(**_):
    y = (A.astype(np.float32) @ W.astype(np.float32)).astype(np.float16)
    return {"OT": hmx.tiles_from_matrix(y).reshape(-1)}


def check(bug):
    return harness.check(make_matmul(bug), inputs(), reference, rtol=2e-3, atol=2e-2)


def kinds(report):
    return {f.kind for f in report.findings}


def test_hmx_matmul_is_clean():
    report = check(None)
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize(
    "bug, expected",
    [
        ("early_store", {"write_read", "mismatch"}),
        ("no_pop", {"hmx_outstanding_at_exit", "write_read", "mismatch"}),
        # The job read its tiles at the push, so the numbers are right: only the race shows.
        ("overwrite_act", {"read_write"}),
        ("ddr_operand", {"hmx_operand"}),
        ("pop_twice", {"hmx_pop_empty"}),
    ],
)
def test_planted_bug_is_caught(bug, expected):
    report = check(bug)
    assert report.verdict == "error", report.format()
    assert kinds(report) == expected, report.format()


# -- HMX from a team of hardware threads ---------------------------------------------
#
# One HMX unit and one job queue for the chip: any worker may push or pop, but two
# workers that do need a barrier between them, and so does a worker that reads what
# a job wrote after another worker popped it.


def make_team_matmul(bug=None):
    """Worker 0 loads the operands and pushes the job; one worker pops it; then the
    first ``NR * NC`` workers DMA one output tile each."""
    a_bytes, w_bytes = NR * ND * 2048, NC * ND * 2048
    popper = 1 if bug in ("handoff", "pop_on_another_worker") else 0
    handoff = bug == "handoff"
    barrier_after_pop = bug != "no_barrier_after_pop"

    # fmt: off
    @T.function
    def team_matmul(AT: T.Tensor((NR * ND * TILE_ELEMS,), "float16"),
                    WT: T.Tensor((NC * ND * TILE_ELEMS,), "float16"),
                    S: T.Tensor((128,), "float16"),
                    OT: T.Tensor((NR * NC * TILE_ELEMS,), "float16")):
        VA = T.alloc_tensor(ty_args=[T.Tensor((NR * ND * TILE_ELEMS,), "float16", scope=VTCM)])
        VW = T.alloc_tensor(ty_args=[T.Tensor((NC * ND * TILE_ELEMS,), "float16", scope=VTCM)])
        VS = T.alloc_tensor(ty_args=[T.Tensor((128,), "float16", scope=VTCM)])
        VO = T.alloc_tensor(ty_args=[T.Tensor((NR * NC * TILE_ELEMS,), "float16", scope=VTCM)])
        with T.parallel_launch():
            me = T.alloc_tensor(ty_args=[T.Tensor((1,), "int32")])
            for t in T.parallel(6):
                me[0] = t
            if me[0] == 0:
                T.hexagon.dma_push(T.address_of(VA[0]), T.address_of(AT[0]), 0, 0, a_bytes, 1)
                T.hexagon.dma_push(T.address_of(VW[0]), T.address_of(WT[0]), 0, 0, w_bytes, 1)
                T.hexagon.dma_push(T.address_of(VS[0]), T.address_of(S[0]), 0, 0, 256, 1)
                T.hexagon.dma_flush()
                T.hexagon.hmx_push(T.address_of(VO[0]), T.address_of(VA[0]), T.address_of(VW[0]),
                                   T.address_of(VS[0]), NR, NC, ND)
            if handoff:
                T.cpu_parallel_barrier()
            if me[0] == popper:
                T.hexagon.hmx_pop()
            if barrier_after_pop:
                T.cpu_parallel_barrier()
            for t in T.parallel(NR * NC):
                T.hexagon.dma_push(T.address_of(OT[t * TILE_ELEMS]),
                                   T.address_of(VO[t * TILE_ELEMS]), 0, 0, 2048, 1)
                T.hexagon.dma_pop()
    # fmt: on

    return team_matmul


def team_check(bug):
    return harness.check(make_team_matmul(bug), inputs(), reference, rtol=2e-3, atol=2e-2)


@pytest.mark.parametrize("bug", [None, "handoff"])
def test_hmx_driven_by_one_worker_of_a_team_is_clean(bug):
    # "handoff": worker 0 pushes and worker 1 pops, with a barrier in between.
    report = team_check(bug)
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize(
    "bug, expected",
    [
        # Two workers use the one job queue at once; the runtime does not lock it.
        ("pop_on_another_worker", {"hmx_queue_race"}),
        # Workers 1-3 copy out tiles that only worker 0 has waited for.
        ("no_barrier_after_pop", {"write_read"}),
    ],
)
def test_planted_team_hmx_bug_is_caught(bug, expected):
    report = team_check(bug)
    assert kinds(report) == expected, report.format()
    if bug == "pop_on_another_worker":
        assert "hxl.leader()" in report.findings[0].details["hint"], report.format()


def test_too_many_outstanding_hmx_jobs():
    n_jobs = hmx.MAX_JOBS + 1

    # fmt: off
    @T.function
    def flood(AT: T.Tensor((NR * ND * TILE_ELEMS,), "float16"),
              WT: T.Tensor((NC * ND * TILE_ELEMS,), "float16"),
              S: T.Tensor((128,), "float16"),
              OT: T.Tensor((NR * NC * TILE_ELEMS,), "float16")):
        VA = T.alloc_tensor(ty_args=[T.Tensor((NR * ND * TILE_ELEMS,), "float16", scope=VTCM)])
        VW = T.alloc_tensor(ty_args=[T.Tensor((NC * ND * TILE_ELEMS,), "float16", scope=VTCM)])
        VS = T.alloc_tensor(ty_args=[T.Tensor((128,), "float16", scope=VTCM)])
        VO = T.alloc_tensor(ty_args=[T.Tensor((NR * NC * TILE_ELEMS,), "float16", scope=VTCM)])
        T.hexagon.dma_push(T.address_of(VA[0]), T.address_of(AT[0]), 0, 0, NR * ND * 2048, 1)
        T.hexagon.dma_push(T.address_of(VW[0]), T.address_of(WT[0]), 0, 0, NC * ND * 2048, 1)
        T.hexagon.dma_push(T.address_of(VS[0]), T.address_of(S[0]), 0, 0, 256, 1)
        T.hexagon.dma_flush()
        for _ in range(n_jobs):
            T.hexagon.hmx_push(T.address_of(VO[0]), T.address_of(VA[0]), T.address_of(VW[0]),
                               T.address_of(VS[0]), NR, NC, ND)
        for _ in range(n_jobs):
            T.hexagon.hmx_pop()
        T.hexagon.dma_push(T.address_of(OT[0]), T.address_of(VO[0]), 0, 0, NR * NC * 2048, 1)
        T.hexagon.dma_pop()
    # fmt: on

    report = harness.check(flood, inputs(), reference, rtol=2e-3, atol=2e-2)
    assert "hmx_queue_overflow" in kinds(report), report.format()


def test_symcheck_leaves_hmx_to_the_interpreter():
    assert "dma" not in harness.symcheck(make_matmul()).proven


def test_hmx_lowers_to_the_runtime_shim(monkeypatch):
    if tvm_ffi.get_global_func("target.build.hexagon", allow_missing=True) is None:
        pytest.skip("need TIRx built with LLVM")
    from pathlib import Path  # pylint: disable=import-outside-toplevel

    name = "tvm.contrib.hexagon.link_shared"
    original = tvm_ffi.get_global_func(name)
    tvm_ffi.register_global_func(
        name, lambda so, _o, _e=None: (Path(so).write_bytes(b""), 0)[1], override=True
    )
    try:
        sm = tvm_tirx.target.Target("qcom/sm8750")
        built = tvm_tirx.compile(
            ir.IRModule({"main": make_matmul()}), target=tvm_tirx.target.Target(sm, sm)
        )
    finally:
        tvm_ffi.register_global_func(name, original, override=True)
    ll = built.mod.imports[0].inspect_source("ll")
    assert "call void @tirx_hexagon_hmx_push(ptr" in ll
    assert "i32 2, i32 2, i32 3)" in ll
    assert "call void @tirx_hexagon_hmx_pop()" in ll
