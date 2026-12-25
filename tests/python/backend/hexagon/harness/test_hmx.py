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


# -- Masked jobs (hmx_push_masked) ----------------------------------------------------
#
# llama.cpp's tile_cmask: per row tile, one uint64 bitmask picks the output column tiles
# (SKIP_COLUMNS: the others are not written) or the dot tiles (SKIP_DOTS: the others are
# not read) of the job.

MR, MC, MD = 2, 3, 4
MA = RNG.standard_normal((MR * 32, MD * 32)).astype(np.float16)
MW = RNG.standard_normal((MD * 32, MC * 32)).astype(np.float16)
SENTINEL = np.float16(7.0)
FLAGS = {
    hmx.SKIP_COLUMNS: [[1, 0, 1], [0, 0, 0]],  # row 1 computes nothing
    hmx.SKIP_DOTS: [[1, 1, 0, 1], [0, 0, 0, 0]],  # row 1 sums nothing: zero tiles
}


def pack_mask(bits):
    return sum(1 << k for k, b in enumerate(bits) if b)


def make_masked_matmul(mode, *, nan_in_skipped=False, write_tile=None):
    """``write_tile``: a tile of ``VA`` that the kernel overwrites while the job is out."""
    a_elems, w_elems, o_elems = MR * MD * TILE_ELEMS, MC * MD * TILE_ELEMS, MR * MC * TILE_ELEMS
    rewrite, at = write_tile is not None, (write_tile or 0) * TILE_ELEMS

    # fmt: off
    @T.function
    def masked(AT: T.Tensor((a_elems,), "float16"),
               WT: T.Tensor((w_elems,), "float16"),
               S: T.Tensor((128,), "float16"),
               F: T.Tensor((MR,), "uint64"),
               OT: T.Tensor((o_elems,), "float16")):
        VA = T.alloc_tensor(ty_args=[T.Tensor((a_elems,), "float16", scope=VTCM)])
        VW = T.alloc_tensor(ty_args=[T.Tensor((w_elems,), "float16", scope=VTCM)])
        VS = T.alloc_tensor(ty_args=[T.Tensor((128,), "float16", scope=VTCM)])
        VF = T.alloc_tensor(ty_args=[T.Tensor((MR,), "uint64", scope=VTCM)])
        VO = T.alloc_tensor(ty_args=[T.Tensor((o_elems,), "float16", scope=VTCM)])
        T.hexagon.dma_push(T.address_of(VA[0]), T.address_of(AT[0]), 0, 0, a_elems * 2, 1)
        T.hexagon.dma_push(T.address_of(VW[0]), T.address_of(WT[0]), 0, 0, w_elems * 2, 1)
        T.hexagon.dma_push(T.address_of(VS[0]), T.address_of(S[0]), 0, 0, 256, 1)
        T.hexagon.dma_push(T.address_of(VF[0]), T.address_of(F[0]), 0, 0, MR * hmx.FLAGS_BYTES, 1)
        T.hexagon.dma_push(T.address_of(VO[0]), T.address_of(OT[0]), 0, 0, o_elems * 2, 1)
        T.hexagon.dma_flush()
        T.hexagon.hmx_push_masked(T.address_of(VO[0]), T.address_of(VA[0]), T.address_of(VW[0]),
                                  T.address_of(VS[0]), MR, MC, MD, T.address_of(VF[0]), mode)
        if rewrite:
            T.hexagon.dma_push(T.address_of(VA[at]), T.address_of(AT[at]), 0, 0, 2048, 1)
            T.hexagon.dma_pop()
        T.hexagon.hmx_pop()
        T.hexagon.dma_push(T.address_of(OT[0]), T.address_of(VO[0]), 0, 0, o_elems * 2, 1)
        T.hexagon.dma_pop()
    # fmt: on

    flags = np.array([pack_mask(row) for row in FLAGS[mode]], dtype=np.uint64)
    a_tiles = hmx.tiles_from_matrix(MA).reshape(MR, MD, TILE_ELEMS).copy()
    if nan_in_skipped:  # what HMX never reads may hold anything
        a_tiles[~hmx.flag_bits(flags, MR, MD)] = np.float16(np.nan)
    data = {
        "AT": a_tiles.reshape(-1),
        "WT": hmx.tiles_from_matrix(MW, transpose=True).reshape(-1),
        "S": hmx.column_scales().view(np.float16),
        "F": flags,
        "OT": np.full(MR * MC * TILE_ELEMS, SENTINEL, np.float16),
    }
    return masked, data


def masked_reference(mode):
    a, w = MA.astype(np.float32), MW.astype(np.float32)
    out = np.full((MR * 32, MC * 32), SENTINEL, np.float32)
    for r in range(MR):
        rows = slice(32 * r, 32 * r + 32)
        if mode == hmx.SKIP_COLUMNS:
            for c, flag in enumerate(FLAGS[mode][r]):
                if flag:
                    cols = slice(32 * c, 32 * c + 32)
                    out[rows, cols] = a[rows] @ w[:, cols]
        else:
            keep = [k for k, flag in enumerate(FLAGS[mode][r]) if flag]
            dots = np.concatenate([np.arange(32 * k, 32 * k + 32) for k in keep] or [[]])
            dots = dots.astype(int)
            out[rows] = a[rows][:, dots] @ w[dots] if keep else 0.0
    return {"OT": hmx.tiles_from_matrix(out.astype(np.float16)).reshape(-1)}


@pytest.mark.parametrize("mode", [hmx.SKIP_COLUMNS, hmx.SKIP_DOTS])
def test_masked_job_computes_only_the_flagged_tiles(mode):
    kernel, data = make_masked_matmul(mode, nan_in_skipped=mode == hmx.SKIP_DOTS)
    report = harness.check(kernel, data, lambda **_: masked_reference(mode), rtol=2e-3, atol=2e-2)
    assert report.verdict == "clean", report.format()


def test_masked_job_reads_only_the_flagged_tiles():
    # Act tile (row 0, dot 2) is not read in SKIP_DOTS mode: rewriting it while the job
    # is out is no race.  Tile (row 0, dot 1) is read: rewriting it is one.
    kernel, data = make_masked_matmul(hmx.SKIP_DOTS, write_tile=2)
    report = harness.check(
        kernel, data, lambda **_: masked_reference(hmx.SKIP_DOTS), rtol=2e-3, atol=2e-2
    )
    assert report.verdict == "clean", report.format()
    kernel, data = make_masked_matmul(hmx.SKIP_DOTS, write_tile=1)
    report = harness.check(
        kernel, data, lambda **_: masked_reference(hmx.SKIP_DOTS), rtol=2e-3, atol=2e-2
    )
    assert kinds(report) == {"read_write"}, report.format()


def test_masked_compute_skips_dot_tiles_whatever_they_hold():
    a_t = hmx.tiles_from_matrix(MA).reshape(MR, MD, TILE_ELEMS).copy()
    a_t[:, 2] = np.float16(np.inf)
    flags = np.full(MR, pack_mask([1, 1, 0, 1]), dtype=np.uint64)
    w_t = hmx.tiles_from_matrix(MW, transpose=True)
    out = hmx.compute(
        a_t.tobytes(), w_t.tobytes(), hmx.column_scales(), MR, MC, MD, flags, hmx.SKIP_DOTS
    )
    keep = np.r_[0:64, 96:128]
    want = MA.astype(np.float32)[:, keep] @ MW.astype(np.float32)[keep]
    got = hmx.matrix_from_tiles(out, MR, MC).astype(np.float32)
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-2)


@pytest.mark.parametrize("masked", [False, True])
def test_hmx_push_acc_fuses_diag_rescale_and_dot(masked):
    a_elems, w_elems, o_elems = MR * MD * TILE_ELEMS, MC * MD * TILE_ELEMS, MR * MC * TILE_ELEMS
    d_elems = MR * TILE_ELEMS
    alphas = RNG.uniform(0.1, 1.5, (MR * 32,)).astype(np.float16)
    o_init = RNG.standard_normal((MR * 32, MC * 32)).astype(np.float16)

    # fmt: off
    @T.function
    def fused_acc(AT: T.Tensor((a_elems,), "float16"),
                  WT: T.Tensor((w_elems,), "float16"),
                  DT: T.Tensor((d_elems,), "float16"),
                  S: T.Tensor((128,), "float16"),
                  F: T.Tensor((MR,), "uint64"),
                  OT: T.Tensor((o_elems,), "float16")):
        VA = T.alloc_tensor(ty_args=[T.Tensor((a_elems,), "float16", scope=VTCM)])
        VW = T.alloc_tensor(ty_args=[T.Tensor((w_elems,), "float16", scope=VTCM)])
        VD = T.alloc_tensor(ty_args=[T.Tensor((d_elems,), "float16", scope=VTCM)])
        VS = T.alloc_tensor(ty_args=[T.Tensor((128,), "float16", scope=VTCM)])
        VF = T.alloc_tensor(ty_args=[T.Tensor((MR,), "uint64", scope=VTCM)])
        VO = T.alloc_tensor(ty_args=[T.Tensor((o_elems,), "float16", scope=VTCM)])
        T.hexagon.dma_push(T.address_of(VA[0]), T.address_of(AT[0]), 0, 0, a_elems * 2, 1)
        T.hexagon.dma_push(T.address_of(VW[0]), T.address_of(WT[0]), 0, 0, w_elems * 2, 1)
        T.hexagon.dma_push(T.address_of(VD[0]), T.address_of(DT[0]), 0, 0, d_elems * 2, 1)
        T.hexagon.dma_push(T.address_of(VS[0]), T.address_of(S[0]), 0, 0, 256, 1)
        T.hexagon.dma_push(T.address_of(VF[0]), T.address_of(F[0]), 0, 0, MR * hmx.FLAGS_BYTES, 1)
        T.hexagon.dma_push(T.address_of(VO[0]), T.address_of(OT[0]), 0, 0, o_elems * 2, 1)
        T.hexagon.dma_flush()
        if masked:
            T.hexagon.hmx_push_acc_masked(
                T.address_of(VO[0]), T.address_of(VD[0]), T.address_of(VA[0]),
                T.address_of(VW[0]), T.address_of(VS[0]), MR, MC, MD, T.address_of(VF[0]),
            )
        else:
            T.hexagon.hmx_push_acc(
                T.address_of(VO[0]), T.address_of(VD[0]), T.address_of(VA[0]),
                T.address_of(VW[0]), T.address_of(VS[0]), MR, MC, MD,
            )
        T.hexagon.hmx_pop()
        T.hexagon.dma_push(T.address_of(OT[0]), T.address_of(VO[0]), 0, 0, o_elems * 2, 1)
        T.hexagon.dma_pop()
    # fmt: on

    flags = np.array([pack_mask(row) for row in FLAGS[hmx.SKIP_DOTS]], dtype=np.uint64)
    a_tiles = hmx.tiles_from_matrix(MA).reshape(MR, MD, TILE_ELEMS).copy()
    if masked:
        a_tiles[~hmx.flag_bits(flags, MR, MD)] = np.float16(np.nan)
    d_tiles = np.stack([hmx.to_tile(np.diag(alphas[32 * r : 32 * (r + 1)])) for r in range(MR)])
    data = {
        "AT": a_tiles.reshape(-1),
        "WT": hmx.tiles_from_matrix(MW, transpose=True).reshape(-1),
        "DT": d_tiles.reshape(-1),
        "S": hmx.column_scales().view(np.float16),
        "F": flags,
        "OT": hmx.tiles_from_matrix(o_init).reshape(-1),
    }
    a32, w32, o32 = MA.astype(np.float32), MW.astype(np.float32), o_init.astype(np.float32)
    ref = alphas[:, None].astype(np.float32) * o32
    for r in range(MR):
        rows = slice(32 * r, 32 * r + 32)
        if masked:
            keep = [k for k, flag in enumerate(FLAGS[hmx.SKIP_DOTS][r]) if flag]
            if keep:
                dots = np.concatenate([np.arange(32 * k, 32 * k + 32) for k in keep]).astype(int)
                ref[rows] += a32[rows][:, dots] @ w32[dots]
        else:
            ref[rows] += a32[rows] @ w32
    want = {"OT": hmx.tiles_from_matrix(ref.astype(np.float16)).reshape(-1)}
    report = harness.check(fused_acc, data, lambda **_: want, rtol=2e-3, atol=2e-2)
    assert report.verdict == "clean", report.format()


def _pack_w8a8_weights(w_s8):
    """Pack ``[nc * 32, nk * 32]`` int8 weights into W8A8 paired/unpaired 1024 B tiles."""
    n, k = w_s8.shape
    nc, nk = n // 32, k // 32
    buf = np.zeros((nc * nk, 1024), dtype=np.int8)
    n_paired = nc & ~1
    for j in range(nc):
        for kt in range(nk):
            block = w_s8[32 * j : 32 * (j + 1), 32 * kt : 32 * (kt + 1)]  # [32, 32]
            planes = block.reshape(32, 8, 4).transpose(1, 0, 2).reshape(-1)
            if j < n_paired:
                idx = ((j >> 1) * nk + kt) * 2 + (j & 1)
            else:
                idx = j * nk + kt
            buf[idx] = planes
    return buf.view(np.uint8).reshape(-1)


def _w8a8_bias_banks(w_s8):
    """Build ``[nc, n_groups, 2, 2, 32]`` int32 bias banks for ``compute_w8a8``."""
    n, k = w_s8.shape
    nc, nk = n // 32, k // 32
    ng = (nk + hmx.W8A8_KGROUP_TILES - 1) // hmx.W8A8_KGROUP_TILES
    bias = np.zeros((nc, ng, 2, 2, 32), dtype=np.int32)
    p_shifts = np.zeros((nc, ng, 32), dtype=np.int32)
    for j in range(nc):
        for g in range(ng):
            k0, k1 = g * 2048, min(k, (g + 1) * 2048)
            wg = w_s8[32 * j : 32 * (j + 1), k0:k1].astype(np.int64)
            sum_w = wg.sum(axis=1)
            l1_w = np.abs(wg).sum(axis=1)
            max_mag = (l1_w << 7).astype(np.uint32)
            clz = np.array([32 if x == 0 else 32 - int(x).bit_length() for x in max_mag])
            p = np.maximum(0, 17 - clz)
            rnd = (1 << p) >> 1
            ib = (32768 << p) + rnd - (sum_w << 7)
            bias[j, g, 0, 0] = (16 - p) << 10
            bias[j, g, 0, 1] = ib.astype(np.int32)
            bias[j, g, 1, 0] = (24 - p) << 10
            bias[j, g, 1, 1] = ib.astype(np.int32)
            p_shifts[j, g] = p.astype(np.int32)
    return bias, p_shifts


@pytest.mark.parametrize("nc", [1, 2, 3])
@pytest.mark.parametrize("nk", [2, 66])
def test_compute_w8a8_even_odd_and_multi_group(nc, nk):
    rng = np.random.default_rng(17 + nc * 100 + nk)
    nr64 = 2 if nk == 2 else 1
    ng = (nk + hmx.W8A8_KGROUP_TILES - 1) // hmx.W8A8_KGROUP_TILES
    a_u8 = rng.integers(1, 256, size=(nr64 * 64, nk * 32), dtype=np.uint8)
    w_s8 = rng.integers(-127, 128, size=(nc * 32, nk * 32), dtype=np.int8)
    act_tiles = a_u8.reshape(nr64, 64, nk, 32).transpose(0, 2, 1, 3).reshape(-1)
    wt_bytes = _pack_w8a8_weights(w_s8)
    bias, p_shifts = _w8a8_bias_banks(w_s8)
    out = hmx.compute_w8a8(act_tiles.tobytes(), wt_bytes.tobytes(), bias.tobytes(), nr64, nc, nk)
    assert out.shape == (ng, nr64, nc, 2, 64, 32)
    a_s = a_u8.astype(np.int64) - 128
    for g in range(ng):
        k0, k1 = g * 2048, min(nk * 32, (g + 1) * 2048)
        for i in range(nr64):
            for j in range(nc):
                hi = (out[g, i, j, 0] ^ np.uint8(0x80)).astype(np.int8).astype(np.int16)
                lo = out[g, i, j, 1].astype(np.int16)
                q16 = (hi << 8) | lo
                got = q16.astype(np.int64) << p_shifts[j, g].astype(np.int64)
                want = a_s[64 * i : 64 * (i + 1), k0:k1] @ w_s8[32 * j : 32 * (j + 1), k0:k1].T
                max_rnd = (1 << p_shifts[j, g].astype(np.int64)) // 2
                assert np.all(np.abs(got - want) <= max_rnd)


@pytest.mark.parametrize("overwrite_act", [False, True])
def test_hmx_push_w8a8_in_harness(overwrite_act):
    nr64, nc, nk = 1, 2, 2
    a_bytes = nr64 * nk * hmx.W8A8_ACT_TILE_BYTES
    w_bytes = nc * nk * hmx.W8A8_WT_TILE_BYTES
    b_bytes = nc * 1 * 2 * hmx.W8A8_BIAS_BANK_BYTES
    o_bytes = 1 * nr64 * nc * 2 * hmx.W8A8_ACT_TILE_BYTES

    # fmt: off
    @T.function
    def w8a8_job(AT: T.Tensor((a_bytes,), "uint8"),
                 WT: T.Tensor((w_bytes,), "uint8"),
                 BT: T.Tensor((b_bytes,), "uint8"),
                 OT: T.Tensor((o_bytes,), "uint8")):
        VA = T.alloc_tensor(ty_args=[T.Tensor((a_bytes,), "uint8", scope=VTCM, align=2048)])
        VW = T.alloc_tensor(ty_args=[T.Tensor((w_bytes,), "uint8", scope=VTCM, align=2048)])
        VB = T.alloc_tensor(ty_args=[T.Tensor((b_bytes,), "uint8", scope=VTCM, align=256)])
        VO = T.alloc_tensor(ty_args=[T.Tensor((o_bytes,), "uint8", scope=VTCM, align=2048)])
        T.hexagon.dma_push(T.address_of(VA[0]), T.address_of(AT[0]), 0, 0, a_bytes, 1)
        T.hexagon.dma_push(T.address_of(VW[0]), T.address_of(WT[0]), 0, 0, w_bytes, 1)
        T.hexagon.dma_push(T.address_of(VB[0]), T.address_of(BT[0]), 0, 0, b_bytes, 1)
        T.hexagon.dma_flush()
        T.hexagon.hmx_push_w8a8(T.address_of(VO[0]), T.address_of(VA[0]), T.address_of(VW[0]),
                                T.address_of(VB[0]), nr64, nc, nk)
        if overwrite_act:
            T.hexagon.dma_push(T.address_of(VA[0]), T.address_of(AT[0]), 0, 0, a_bytes, 1)
            T.hexagon.dma_pop()
        T.hexagon.hmx_pop()
        T.hexagon.dma_push(T.address_of(OT[0]), T.address_of(VO[0]), 0, 0, o_bytes, 1)
        T.hexagon.dma_pop()
    # fmt: on

    rng = np.random.default_rng(99)
    a_u8 = rng.integers(1, 256, size=(64, 64), dtype=np.uint8)
    w_s8 = rng.integers(-64, 65, size=(64, 64), dtype=np.int8)
    at = a_u8.reshape(1, 64, 2, 32).transpose(0, 2, 1, 3).reshape(-1)
    wt = _pack_w8a8_weights(w_s8)
    bt = _w8a8_bias_banks(w_s8)[0].view(np.uint8).reshape(-1)
    want = hmx.compute_w8a8(at.tobytes(), wt.tobytes(), bt.tobytes(), nr64, nc, nk).reshape(-1)
    data = {"AT": at, "WT": wt, "BT": bt, "OT": np.zeros(o_bytes, np.uint8)}
    report = harness.check(w8a8_job, data, lambda **_: {"OT": want})
    if overwrite_act:
        assert kinds(report) == {"read_write"}, report.format()
    else:
        assert report.verdict == "clean", report.format()
