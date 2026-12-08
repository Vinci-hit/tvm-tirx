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
"""HVX vgather / vscatter as asynchronous VTCM operations in the harness.

Scatters and gathers run in the background: scalar code, DMA and vector
loads see a scatter's bytes only after ``T.hexagon.scatter_release`` (llama.cpp's
``hvx_gather_sync``); only a vector load of a gather's destination waits for the
gather by itself.  The kernels permute a vector both
ways and build a histogram, with planted mistakes.
"""

import numpy as np
import pytest
import tvm_ffi

import tvm_tirx
from tvm_tirx import ir
from tvm_tirx.backend.hexagon import harness
from tvm_tirx.script import tirx as T

N = 64  # int16 lanes in one HVX vector
VTCM = "global.vtcm"
RNG = np.random.default_rng(3)
PERM = RNG.permutation(N).astype(np.int16)

BUGS = {
    None: "correct",
    "no_release": "loads the scattered table without scatter_release",
    "dup_offsets": "two lanes scatter to the same element",
    "ddr_table": "scatters into a DDR tensor",
    "small_region": "gives a region length that cuts off the last elements",
    "scalar_after_gather": "reads the gather's destination with scalar loads before the release",
}


def make_permute(bug=None):
    """Y[perm[i]] = X[i] by vscatter, Z[i] = X[perm[i]] by vgather."""
    release = bug != "no_release"
    region = 63 if bug == "small_region" else 2 * N - 1
    ddr = bug == "ddr_table"
    scalar_read = bug == "scalar_after_gather"

    # fmt: off
    @T.function
    def permute(X: T.Tensor((N,), "int16"), OFF: T.Tensor((N,), "int16"),
                Y: T.Tensor((N,), "int16"), Z: T.Tensor((N,), "int16"),
                SCRATCH: T.Tensor((N,), "int16")):
        TAB = T.alloc_tensor(ty_args=[T.Tensor((N,), "int16", scope=VTCM)])
        SC = T.alloc_tensor(ty_args=[T.Tensor((N,), "int16", scope=VTCM)])
        G = T.alloc_tensor(ty_args=[T.Tensor((N,), "int16", scope=VTCM)])
        x = X[T.Ramp(0, 1, N)]
        off = OFF[T.Ramp(0, 1, N)]
        TAB[T.Ramp(0, 1, N)] = x
        if ddr:
            T.hvx.vscatter_RMVhV(T.reinterpret(T.address_of(SCRATCH[0]), ty="int32"),
                                 region, off, x)
            T.hexagon.scatter_release(T.address_of(SCRATCH[0]))
            Y[T.Ramp(0, 1, N)] = SCRATCH[T.Ramp(0, 1, N)]
        else:
            T.hvx.vscatter_RMVhV(T.reinterpret(T.address_of(SC[0]), ty="int32"), region, off, x)
            if release:
                T.hexagon.scatter_release(T.address_of(SC[0]))
            Y[T.Ramp(0, 1, N)] = SC[T.Ramp(0, 1, N)]
        T.hvx.vgather_ARMVh(T.address_of(G[0]), T.reinterpret(T.address_of(TAB[0]), ty="int32"),
                            region, off)
        if scalar_read:
            for i in range(N):
                Z[i] = G[i]
        else:
            Z[T.Ramp(0, 1, N)] = G[T.Ramp(0, 1, N)]  # a vector load waits for the gather
        T.hexagon.scatter_release(T.address_of(G[0]))
    # fmt: on

    return permute


def inputs(bug=None):
    off = 2 * PERM.copy()
    if bug == "dup_offsets":
        off[1] = off[0]
    return {
        "X": RNG.integers(-1000, 1000, N).astype(np.int16),
        "OFF": off.astype(np.int16),
        "Y": np.zeros(N, np.int16),
        "Z": np.zeros(N, np.int16),
        "SCRATCH": np.zeros(N, np.int16),
    }


def reference(X, OFF, **_):
    perm = OFF // 2
    y = np.zeros(N, np.int16)
    y[perm] = X
    return {"Y": y, "Z": X[perm]}


def check(bug):
    return harness.check(make_permute(bug), inputs(bug), reference, rtol=0, atol=0)


def kinds(report):
    return {f.kind for f in report.findings}


def test_permute_is_clean():
    report = check(None)
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize(
    "bug, expected",
    [
        # The load runs before the scatter's data lands: a race and stale numbers,
        # which come from memory nothing wrote and so change with its contents.
        (
            "no_release",
            {"write_read", "uninitialized_read", "uninitialized_dependency", "mismatch"},
        ),
        # The reference also keeps one of the two values, so only the conflict check
        # and the never-written element (it changes with the fill byte) show it.
        ("dup_offsets", {"scatter_conflict", "uninitialized_dependency"}),
        ("ddr_table", {"gather_scatter_not_vtcm"}),
        # Offsets past the region are dropped: Y misses elements, Z keeps stale lanes.
        ("small_region", {"uninitialized_dependency", "mismatch"}),
        # The values happen to be right; only the ordering check catches it.
        ("scalar_after_gather", {"write_read"}),
    ],
)
def test_planted_bug_is_caught(bug, expected):
    report = check(bug)
    assert report.verdict == "error", report.format()
    assert kinds(report) == expected, report.format()


def test_scatter_race_names_the_scatter():
    race = check("no_release").by_kind("write_read")[0]
    assert "vscatter" in race.message and race.details["tensor"] == "SC"
    assert "scatter_release" in race.details["hint"]


# -- histogram with the accumulating scatter -------------------------------------


def make_histogram(release=True, bins=8):
    # fmt: off
    @T.function
    def histogram(X: T.Tensor((N,), "int16"), H: T.Tensor((N,), "int16")):
        HV = T.alloc_tensor(ty_args=[T.Tensor((N,), "int16", scope=VTCM)])
        HV[T.Ramp(0, 1, N)] = T.reinterpret(T.hvx.V_vsplat_R(0), ty="int16x64")
        offsets = T.reinterpret(
            T.hvx.Vh_vasl_VhR(T.hvx.V_vand_VV(X[T.Ramp(0, 1, N)], T.hvx.Vh_vsplat_R(bins - 1)),
                              1), ty="int16x64")
        T.hvx.vscatteracc_RMVhV(T.reinterpret(T.address_of(HV[0]), ty="int32"), 2 * N - 1,
                                offsets, T.hvx.Vh_vsplat_R(1))
        if release:
            T.hexagon.scatter_release(T.address_of(HV[0]))
            H[T.Ramp(0, 1, N)] = HV[T.Ramp(0, 1, N)]
    # fmt: on

    return histogram


def test_histogram_with_duplicate_offsets_accumulates():
    x = RNG.integers(0, 1000, N).astype(np.int16)
    result = harness.run(make_histogram(), {"X": x, "H": np.zeros(N, np.int16)})
    assert result.report.verdict == "clean", result.report.format()
    want = np.zeros(N, np.int16)
    want[:8] = np.bincount(x & 7, minlength=8)
    np.testing.assert_array_equal(result.outputs["H"], want)


def test_scatter_never_released():
    x = RNG.integers(0, 1000, N).astype(np.int16)
    report = harness.racecheck(make_histogram(release=False), {"X": x, "H": np.zeros(N, np.int16)})
    assert kinds(report) == {"scatter_unreleased"}, report.format()


# -- offsets that are not loaded, and operations that follow each other -----------------


def vector_literal(values, dtype="int16"):
    """A vector whose lanes are immediates: a ``Shuffle`` of scalars."""
    lanes = [ir.IntImm(dtype, int(v)) for v in values]
    return ir.prim.Shuffle(lanes, [ir.IntImm("int32", i) for i in range(len(lanes))])


def test_gather_offsets_from_a_ramp_and_from_a_vector_literal():
    """A Ramp and a Shuffle of immediates are vector values of their element type."""
    words = N // 2  # int32 lanes
    literal = vector_literal(2 * PERM)

    # fmt: off
    @T.function
    def gather(X: T.Tensor((N,), "int16"), W: T.Tensor((words,), "int32"),
               Y: T.Tensor((N,), "int16"), Z: T.Tensor((words,), "int32")):
        TAB = T.alloc_tensor(ty_args=[T.Tensor((N,), "int16", scope=VTCM)])
        WTAB = T.alloc_tensor(ty_args=[T.Tensor((words,), "int32", scope=VTCM)])
        G = T.alloc_tensor(ty_args=[T.Tensor((N,), "int16", scope=VTCM)])
        WG = T.alloc_tensor(ty_args=[T.Tensor((words,), "int32", scope=VTCM)])
        TAB[T.Ramp(0, 1, N)] = X[T.Ramp(0, 1, N)]
        WTAB[T.Ramp(0, 1, words)] = W[T.Ramp(0, 1, words)]
        T.hvx.vgather_ARMVh(T.address_of(G[0]), T.reinterpret(T.address_of(TAB[0]), ty="int32"),
                            2 * N - 1, literal)
        T.hvx.vgather_ARMVw(T.address_of(WG[0]), T.reinterpret(T.address_of(WTAB[0]), ty="int32"),
                            4 * words - 1, T.Ramp(4 * (words - 1), -4, words))
        Y[T.Ramp(0, 1, N)] = G[T.Ramp(0, 1, N)]
        Z[T.Ramp(0, 1, words)] = WG[T.Ramp(0, 1, words)]
        T.hexagon.scatter_release(T.address_of(G[0]))
    # fmt: on

    x = RNG.integers(-1000, 1000, N).astype(np.int16)
    w = RNG.integers(-(2**31), 2**31, words).astype(np.int32)
    data = {"X": x, "W": w, "Y": np.zeros(N, np.int16), "Z": np.zeros(words, np.int32)}
    report = harness.check(gather, data, {"Y": x[PERM], "Z": w[::-1]}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()


def make_chain(release=True, count=40):
    """``count`` scatters and gathers on one table and one vector, one after the other.

    The unit runs them in order, so none of them races with another: each scatter
    writes the vector into the table one place up, the gather after it reads the
    table back.
    """
    up = vector_literal([2 * ((i + 1) % N) for i in range(N)])
    same = vector_literal([2 * i for i in range(N)])

    # fmt: off
    @T.function
    def chain(X: T.Tensor((N,), "int16"), Y: T.Tensor((N,), "int16")):
        TAB = T.alloc_tensor(ty_args=[T.Tensor((N,), "int16", scope=VTCM)])
        G = T.alloc_tensor(ty_args=[T.Tensor((N,), "int16", scope=VTCM)])
        TAB[T.Ramp(0, 1, N)] = X[T.Ramp(0, 1, N)]
        G[T.Ramp(0, 1, N)] = X[T.Ramp(0, 1, N)]
        for _ in range(count):
            # TAB[(i + 1) % N] = G[i], then G[i] = TAB[i]
            T.hvx.vscatter_RMVhV(T.reinterpret(T.address_of(TAB[0]), ty="int32"), 2 * N - 1,
                                 up, G[T.Ramp(0, 1, N)])
            T.hvx.vgather_ARMVh(T.address_of(G[0]), T.reinterpret(T.address_of(TAB[0]), ty="int32"),
                                2 * N - 1, same)
        if release:
            T.hexagon.scatter_release(T.address_of(G[0]))
        Y[T.Ramp(0, 1, N)] = G[T.Ramp(0, 1, N)]
    # fmt: on

    return chain


def test_a_long_chain_of_scatters_and_gathers_is_ordered():
    x = RNG.integers(-1000, 1000, N).astype(np.int16)
    data = {"X": x, "Y": np.zeros(N, np.int16)}
    want = {"Y": np.roll(x, 40)}
    report = harness.check(make_chain(), data, want, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()
    # The last vector load waits for the gathers into G by itself, and each of them
    # waited for what the unit ran before it: only the missing release is reported.
    report = harness.check(make_chain(release=False), data, want, rtol=0, atol=0)
    assert kinds(report) == {"scatter_unreleased"}, report.format()


def test_symcheck_does_not_claim_gather_scatter_bounds():
    result = harness.symcheck(make_permute())
    assert "bounds" not in result.proven


def test_scatter_release_lowers_to_the_runtime_shim():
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
            ir.IRModule({"main": make_permute()}), target=tvm_tirx.target.Target(sm, sm)
        )
    finally:
        tvm_ffi.register_global_func(name, original, override=True)
    ll = built.mod.imports[0].inspect_source("ll")
    assert "call void @tirx_hexagon_scatter_release(ptr" in ll
    assert "llvm.hexagon.V6.vscattermh.128B" in ll
    assert "llvm.hexagon.V6.vgathermh.128B" in ll
