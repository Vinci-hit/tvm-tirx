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
"""Tests for drone perception HVX operators (DepthwiseConv2d, GridSample, Stereo CostVolume)."""

from pathlib import Path

import numpy as np
import pytest

from tvm_tirx.backend.hexagon import codegen_c, inspect_asm, linker
from tvm_tirx.backend.hexagon.kernels import drone_ops


@pytest.mark.parametrize(
    "h,w,c,h_block,pad_val,workers,seed",
    [
        (4, 4, 128, 2, 0, 2, 3),
        (6, 5, 128, 2, 77, 2, 5),
        (4, 4, 256, 2, 0, 2, 7),
    ],
)
def test_depthwise_3x3_harness_exact_and_race_free(h, w, c, h_block, pad_val, workers, seed):
    rng = np.random.default_rng(seed)
    x_nhwc = rng.integers(0, 256, size=(h, w, c), dtype=np.uint8)
    w_9c = rng.integers(-64, 64, size=(9, c), dtype=np.int8)
    shifts = rng.integers(6, 12, size=(c,), dtype=np.int32)
    biases = rng.integers(-(1 << 12), 1 << 13, size=(c,), dtype=np.int32)
    expected = drone_ops.reference_depthwise_3x3_w8a8(
        x_nhwc, w_9c, shifts, biases, pad_val=pad_val
    ).reshape(h, w * c)
    sh_p, bi_p = drone_ops.pack_dw_bias_shift(shifts, biases)
    kernel = drone_ops.make_depthwise_3x3_kernel(
        h, w, c, pad_val=pad_val, h_block=h_block, workers=workers
    )
    report = kernel.check(
        {
            "X": x_nhwc.reshape(h, w * c),
            "W": w_9c,
            "Sh": sh_p,
            "B": bi_p,
            "Y": np.zeros_like(expected),
        },
        {"Y": expected},
    )
    report.require_clean()


def test_grid_sample_2d_harness_exact_and_race_free():
    rng = np.random.default_rng(13)
    c, h_in, w_in, n_out = 4, 8, 32, 64
    x_chw = rng.uniform(-2.0, 2.0, size=(c, h_in, w_in)).astype(np.float32)
    # Include interior, exact border, and out-of-range coordinates to verify border clamping.
    gx = rng.uniform(-1.5, float(w_in) + 0.5, size=(n_out,)).astype(np.float32)
    gy = rng.uniform(-1.5, float(h_in) + 0.5, size=(n_out,)).astype(np.float32)
    expected = drone_ops.reference_grid_sample_2d(x_chw, gx, gy).reshape(c * (n_out // 32), 32)
    kernel = drone_ops.make_grid_sample_2d_kernel(c, h_in, w_in, n_out, workers=2)
    report = kernel.check(
        {
            "X": x_chw.reshape(c * h_in, w_in),
            "Gx": gx.reshape(n_out // 32, 32),
            "Gy": gy.reshape(n_out // 32, 32),
            "Y": np.zeros_like(expected),
        },
        {"Y": expected},
        atol=1e-5,
        rtol=1e-5,
    )
    report.require_clean()


def test_stereo_cost_volume_harness_exact_and_race_free():
    rng = np.random.default_rng(19)
    h, w, c, d_max = 4, 64, 16, 32
    left = rng.integers(-64, 64, size=(h, w, c), dtype=np.int8)
    right = rng.integers(-64, 64, size=(h, w, c), dtype=np.int8)
    expected = drone_ops.reference_stereo_cost_volume(left, right, d_max).reshape(h * d_max, w)
    kernel = drone_ops.make_stereo_cost_volume_kernel(h, w, c, d_max, workers=2)
    report = kernel.check(
        {
            "L": drone_ops.pack_stereo_feat(left),
            "R": drone_ops.pack_stereo_feat(right),
            "Cost": np.zeros_like(expected),
        },
        {"Cost": expected},
    )
    report.require_clean()


def test_sm8750_drone_ops_c_codegen_and_sdk_v79(tmp_path):
    kernels = drone_ops.make_sm8750_drone_benchmark_kernels()
    assert len(kernels) == 7
    c_src = codegen_c.emit_c(kernels)
    assert "Q6_Wh_vmpy_VubVb(" in c_src
    assert "Q6_Ww_vaddacc_WwVhVh(" in c_src
    assert "Q6_Vh_vsat_VwVw(" in c_src
    assert "Q6_vgather_ARMVw(" in c_src
    assert "tirx_hexagon_scatter_release(" in c_src
    assert "Q6_V_valign_VVR(" in c_src
    assert "Q6_Vw_vrmpyacc_VwVbVb(" in c_src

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
    for r in reports:
        assert r.stack_vmem_stores == 0, f"{r.name} spilled vectors: {r}"
        assert r.stack_vmem_loads == 0, f"{r.name} reloaded vectors: {r}"
