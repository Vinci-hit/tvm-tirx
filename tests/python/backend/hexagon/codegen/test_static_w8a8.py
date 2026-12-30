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
"""Tests for static pre-quantized W8A8 HMX matmul and pure-VTCM HMX peak kernels."""

from pathlib import Path

import numpy as np
import pytest

from tvm_tirx.backend.hexagon import codegen_c, hmx, inspect_asm, linker
from tvm_tirx.backend.hexagon import lite as hxl
from tvm_tirx.backend.hexagon.kernels import static_w8a8


def _make_static_inputs(m: int, n: int, k: int, seed: int):
    rng = np.random.default_rng(seed)
    a_u8 = rng.integers(0, 256, size=(m, k), dtype=np.uint8)
    w_s8 = rng.integers(-64, 64, size=(k, n), dtype=np.int8)
    shifts = rng.integers(8, 16, size=(n,), dtype=np.int32)
    biases = rng.integers(-(1 << 14), 1 << 15, size=(n,), dtype=np.int32)
    expected_mat = static_w8a8.reference_static_w8a8(a_u8, w_s8, shifts, biases)
    expected_y = static_w8a8.pack_out_w8a8(expected_mat)
    np.testing.assert_array_equal(static_w8a8.unpack_out_w8a8(expected_y, m, n), expected_mat)
    act = static_w8a8.pack_act_w8a8(a_u8)
    wt = static_w8a8.pack_wt_w8a8(w_s8)
    bias = static_w8a8.pack_bias_w8a8(shifts, biases)
    return {"A": act, "W": wt, "B": bias, "Y": np.zeros_like(expected_y)}, expected_y


def test_static_w8a8_layout_fits_sm8750_budget():
    budget = hxl.vtcm_budget()
    for m, n, k in static_w8a8.SM8750_STATIC_W8A8_SHAPES:
        plan = static_w8a8.static_w8a8_layout(m, n, k, budget=budget)
        assert plan.vtcm <= budget
        assert plan.blocks == 1
        assert plan.nc % 2 == 0
        assert (n // 32) % plan.nc == 0
        assert (m // 64) % plan.nr64_block == 0
        assert plan.n_chunks >= 4
    p_k14k = static_w8a8.static_w8a8_layout(512, 4096, 14336, budget=budget)
    assert (p_k14k.nr64_block, p_k14k.blocks, p_k14k.nc) == (8, 1, 2)
    assert (p_k14k.depth, p_k14k.k_splits) == (2, 4)
    p_k4k = static_w8a8.static_w8a8_layout(512, 4096, 4096, budget=budget)
    assert (p_k4k.nr64_block, p_k4k.blocks, p_k4k.nc) == (8, 1, 8)
    assert (p_k4k.depth, p_k4k.k_splits) == (3, 1)
    p_n14k = static_w8a8.static_w8a8_layout(512, 14336, 4096, budget=budget)
    assert (p_n14k.nr64_block, p_n14k.blocks, p_n14k.nc) == (8, 1, 16)
    assert (p_n14k.depth, p_n14k.k_splits) == (2, 1)
    p_small = static_w8a8.static_w8a8_layout(256, 1024, 1024, budget=budget)
    assert (p_small.nr64_block, p_small.blocks, p_small.nc) == (4, 1, 8)
    assert (p_small.depth, p_small.k_splits) == (3, 1)


@pytest.mark.parametrize(
    "m,n,k,m_block,nc,depth,k_splits,seed",
    [
        (64, 128, 64, None, 2, 2, 1, 3),
        (64, 256, 64, None, 2, 3, 1, 4),
        (128, 128, 128, 64, 2, 2, 1, 5),
        (64, 64, 64, None, 2, 2, 1, 6),
        (64, 128, 1152, None, 2, 3, 1, 7),
        (64, 128, 2048, None, 2, 2, 1, 11),
        (64, 128, 128, None, None, None, 2, 19),
        (64, 128, 256, None, None, None, 4, 23),
        (128, 128, 256, None, None, None, 4, 29),
        (64, 64, 128, None, None, None, 2, 31),
    ],
)
def test_static_w8a8_harness_exact_and_race_free(m, n, k, m_block, nc, depth, k_splits, seed):
    inputs, expected_y = _make_static_inputs(m, n, k, seed)
    kernel = static_w8a8.make_static_w8a8_kernel(
        m,
        n,
        k,
        m_block=m_block,
        nc=nc,
        depth=depth,
        k_splits=k_splits,
    )
    report = kernel.check(inputs, {"Y": expected_y})
    report.require_clean()


def test_hmx_peak_kernels_harness_exact_and_race_free():
    # Pure-VTCM W8A8 peak kernel with reps=2 (checks numerics, races, and 0x00/0xFF poison).
    inputs, expected_y = _make_static_inputs(64, 64, 64, seed=13)
    w8a8_peak = static_w8a8.make_hmx_peak_w8a8_kernel(1, 2, 2, reps=2)
    w8a8_peak.check(inputs, {"Y": expected_y}).require_clean()

    # Pure-VTCM FP16 peak kernel with reps=2.
    rng = np.random.default_rng(17)
    nr, nc, nd = 1, 2, 2
    a_mat = rng.uniform(-1.0, 1.0, (nr * 32, nd * 32)).astype(np.float16)
    w_mat = rng.uniform(-1.0, 1.0, (nd * 32, nc * 32)).astype(np.float16)
    scales = hmx.column_scales(scale=0.5, bias=0.125).reshape(1, 256)
    a_tiles = hmx.tiles_from_matrix(a_mat).reshape(nr * nd, 1024)
    w_tiles = hmx.tiles_from_matrix(w_mat, transpose=True).reshape(nc * nd, 1024)
    expected_fp16 = hmx.compute(a_tiles, w_tiles, scales.reshape(-1), nr, nc, nd)
    expected_fp16 = expected_fp16.reshape(nr * nc, 1024)
    fp16_peak = static_w8a8.make_hmx_peak_fp16_kernel(nr, nc, nd, reps=2)
    report = fp16_peak.check(
        {"A": a_tiles, "W": w_tiles, "S": scales, "Y": np.zeros_like(expected_fp16)},
        {"Y": expected_fp16},
        atol=1e-2,
        rtol=1e-2,
    )
    report.require_clean()


def test_sm8750_static_w8a8_and_peak_c_codegen_and_sdk_v79(tmp_path):
    kernels = static_w8a8.make_sm8750_benchmark_kernels()
    assert len(kernels) == 10
    c_src = codegen_c.emit_c(kernels)
    assert "tirx_hexagon_hmx_push_fn(" in c_src
    assert "tirx_hmx_dot_w8a8_64c(" in c_src
    assert "tirx_hmx_cvt_store_u8(" in c_src
    assert "tirx_hmx_dot_hf(" in c_src
    assert "Q6_Wh_vunpackoor_WhVb(" in c_src
    assert "Q6_Ww_vunpackoor_WwVh(" in c_src
    assert "_Static_assert(sizeof(" in c_src

    try:
        cc = codegen_c.find_hexagon_clang()
    except FileNotFoundError:
        pytest.skip("hexagon-clang not available")

    objs = linker.export_objects(
        kernels,
        tmp_path,
        target="qcom/sm8750",
        backend="c",
        clang=cc,
        extra_cflags=["-Wall", "-Wextra", "-Wno-unused-parameter"],
    )
    assert len(objs) == 1 and objs[0].is_file()

    dump = None
    for cand in (
        Path(cc).with_name("hexagon-llvm-objdump"),
        Path(cc).with_name("llvm-objdump"),
    ):
        if cand.is_file():
            dump = cand
            break
    reports = inspect_asm.inspect_object(objs[0], mcpu="hexagonv79", objdump=dump)
    by_name = {r.name: r for r in reports}
    for name in kernels:
        assert f"__tvm_ffi_{name}" in by_name
    total_hmx = sum(r.hmx_insns for r in reports)
    assert total_hmx > 0
    for r in reports:
        assert r.stack_vmem_stores == 0, f"{r.name} spilled vectors: {r}"
        assert r.stack_vmem_loads == 0, f"{r.name} reloaded vectors: {r}"
