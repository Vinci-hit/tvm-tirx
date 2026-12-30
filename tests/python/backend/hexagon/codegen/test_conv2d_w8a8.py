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
"""Tests for static pre-quantized W8A8 Conv2d 3x3 (HVX shift + Inline HMX IR)."""

from pathlib import Path

import numpy as np
import pytest

from tvm_tirx.backend.hexagon import codegen_c, inspect_asm, linker
from tvm_tirx.backend.hexagon import lite as hxl
from tvm_tirx.backend.hexagon.kernels import conv2d_w8a8, static_w8a8


def _make_conv_inputs(h: int, w: int, c_in: int, c_out: int, pad_val: int, seed: int):
    rng = np.random.default_rng(seed)
    x_nhwc = rng.integers(0, 256, size=(h, w, c_in), dtype=np.uint8)
    w_4d = rng.integers(-64, 64, size=(3, 3, c_in, c_out), dtype=np.int8)
    shifts = rng.integers(8, 15, size=(c_out,), dtype=np.int32)
    biases = rng.integers(-(1 << 14), 1 << 15, size=(c_out,), dtype=np.int32)
    expected_nhwc = conv2d_w8a8.reference_conv2d_3x3_w8a8(
        x_nhwc, w_4d, shifts, biases, pad_val=pad_val
    )
    expected_y = conv2d_w8a8.pack_act_nhwc_to_hmx(expected_nhwc)
    np.testing.assert_array_equal(
        conv2d_w8a8.unpack_act_hmx_to_nhwc(expected_y, h, w, c_out), expected_nhwc
    )
    x_tiled = conv2d_w8a8.pack_act_nhwc_to_hmx(x_nhwc)
    wt = conv2d_w8a8.pack_wt_conv3x3(w_4d)
    bias = static_w8a8.pack_bias_w8a8(shifts, biases)
    return {"X": x_tiled, "W": wt, "B": bias, "Y": np.zeros_like(expected_y)}, expected_y


def test_conv2d_3x3_layout_fits_sm8750_budget():
    budget = hxl.vtcm_budget()
    for h, w, c_in, c_out in conv2d_w8a8.SM8750_CONV2D_3X3_SHAPES:
        plan = conv2d_w8a8.conv2d_3x3_layout(h, w, c_in, c_out, budget=budget)
        assert plan.vtcm <= budget
        assert h % plan.h_strip == 0
        assert plan.n_strips >= 8
        assert plan.depth == 2
    p_small = conv2d_w8a8.conv2d_3x3_layout(64, 64, 128, 128, budget=budget)
    assert (p_small.h_strip, p_small.full_shift) == (8, True)
    p_mid = conv2d_w8a8.conv2d_3x3_layout(128, 128, 128, 128, budget=budget)
    assert (p_mid.h_strip, p_mid.full_shift) == (16, True)
    p_large = conv2d_w8a8.conv2d_3x3_layout(128, 128, 256, 256, budget=budget)
    assert (p_large.h_strip, p_large.full_shift, p_large.h_ring) == (8, False, 32)


@pytest.mark.parametrize(
    "h,w,c_in,c_out,h_strip,pad_val,workers,full_shift,seed",
    [
        (4, 64, 32, 64, 2, 0, 1, True, 3),
        (6, 64, 32, 64, 2, 128, 1, True, 5),
        (6, 128, 64, 64, 2, 17, 2, True, 7),
        (4, 64, 64, 128, 4, 0, 1, True, 11),
        (6, 64, 64, 128, 2, 33, 1, True, 13),
        (8, 128, 64, 128, 2, 19, 1, False, 17),
        (8, 64, 32, 128, 2, 0, 2, False, 23),
    ],
)
def test_conv2d_3x3_harness_exact_and_race_free(
    h, w, c_in, c_out, h_strip, pad_val, workers, full_shift, seed
):
    inputs, expected_y = _make_conv_inputs(h, w, c_in, c_out, pad_val, seed)
    kernel = conv2d_w8a8.make_conv2d_3x3_kernel(
        h,
        w,
        c_in,
        c_out,
        pad_val=pad_val,
        h_strip=h_strip,
        workers=workers,
        full_shift=full_shift,
    )
    report = kernel.check(inputs, {"Y": expected_y})
    report.require_clean()


def test_sm8750_conv2d_3x3_c_codegen_and_sdk_v79(tmp_path):
    kernels = conv2d_w8a8.make_sm8750_conv2d_benchmark_kernels()
    assert len(kernels) == 5
    c_src = codegen_c.emit_c(kernels)
    assert "tirx_hexagon_hmx_push_fn(" in c_src
    assert "tirx_hmx_dot_w8a8_64c(" in c_src
    assert "tirx_hmx_cvt_store_u8(" in c_src
    assert "Q6_V_valign_VVR(" in c_src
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
