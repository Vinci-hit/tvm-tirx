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
"""ggml-hexagon operators written in hexagon-lite: harness-clean and compilable."""

import functools
import itertools
import re
from pathlib import Path

import numpy as np
import pytest
import tvm_ffi

import tvm_tirx
import tvm_tirx.backend.hexagon.lite as hxl
import tvm_tirx.testing
from tvm_tirx.backend.hexagon import harness
from tvm_tirx.backend.hexagon.kernels import (
    concat,
    cpy,
    elementwise,
    fill,
    flash_attn,
    get_rows,
    glu,
    hadamard,
    matmul,
    norm,
    pad,
    repeat,
    roll,
    rope,
    set_rows,
    softmax,
    tri,
)
from tvm_tirx.backend.hexagon.lite import idioms as hi

F32 = "float32"
F16 = "float16"
# Shapes include fewer blocks than workers, ragged last blocks and several vectors per row.
ROW_SHAPES = [(1, 32), (5, 64), (13, 64), (16, 128)]
# Row widths with a partial last vector: less than one f32 vector, one f16 vector + a bit,
# three f32 vectors + 4 elements.
TAIL_COLS = [7, 37, 100]
# An f32 VTCM allocation of the shape given, as the script prints it.
VTCM_F32 = 'T.alloc_tensor(ty_args=[T.Tensor(({}), T.float32, scope="global.vtcm")])'


def assert_clean(report):
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize("rows, cols", ROW_SHAPES)
def test_rms_norm_mul(rows, cols):
    kernel = norm.make_kernel(rows, cols)
    assert_clean(kernel.check(norm.inputs(rows, cols), norm.reference(), rtol=1e-4, atol=1e-5))


# What the ops with scalar parameters (ggml's op_params) are run with.
UNARY_PARAMS = {"clamp": (-1.5, 2.0), "leaky_relu": (0.1,), "scale": (0.5, -1.25)}


def unary_case(op, rows, cols, dtype=F32, out_dtype=None, **fused):
    """A unary kernel with its inputs and reference; ``fused`` is ``pre=`` / ``post=``."""
    params = UNARY_PARAMS.get(op, ())
    kernel = elementwise.make_unary(
        op, rows, cols, params=params, dtype=dtype, out_dtype=out_dtype, **fused
    )
    data = elementwise.unary_inputs(rows, cols, op=op, dtype=dtype, out_dtype=out_dtype)
    return kernel, data, elementwise.unary_reference(op, params, **fused)


def tolerance(out_dtype):
    """rtol and atol of a result: the approximations' for f32, a few f16 ulps for f16."""
    return {"rtol": 1e-5, "atol": 2e-6} if out_dtype == F32 else {"rtol": 2e-3, "atol": 2e-3}


@pytest.mark.parametrize("op", sorted(elementwise.UNARY))
@pytest.mark.parametrize("rows, cols", ROW_SHAPES[1:3])
def test_unary(op, rows, cols):
    kernel, data, ref = unary_case(op, rows, cols)
    assert_clean(kernel.check(data, ref, **tolerance(F32)))


@pytest.mark.parametrize("op", sorted(elementwise.BINARY))
@pytest.mark.parametrize("broadcast", [False, True])
def test_binary(op, broadcast):
    rows, cols = 11, 64
    kernel = elementwise.make_binary(op, rows, cols, broadcast=broadcast)
    data = elementwise.binary_inputs(rows, cols, broadcast=broadcast)
    assert_clean(kernel.check(data, elementwise.binary_reference(op), rtol=1e-6, atol=1e-6))


@pytest.mark.parametrize("dtype", [F32, F16])
@pytest.mark.parametrize("broadcast", [False, True])
def test_division_by_zero_gives_zero(dtype, broadcast):
    # llama.cpp divides by multiplying with a guarded inverse: 1/0 is 0, so is x/0.
    rows, cols = 5, 100
    kernel = elementwise.make_binary("div", rows, cols, dtype=dtype, broadcast=broadcast)
    data = elementwise.binary_inputs(rows, cols, dtype=dtype, broadcast=broadcast)
    data["B"][..., [3, 40, 99]] = [0.0, -0.0, 0.0]
    result = kernel.run(data)
    assert_clean(result.report)
    assert not result.outputs["C"][:, [3, 40, 99]].any()
    assert_clean(kernel.check(data, elementwise.binary_reference("div"), **tolerance(dtype)))


@pytest.mark.parametrize("mask", [False, True])
@pytest.mark.parametrize("rows, cols", ROW_SHAPES)
def test_softmax(rows, cols, mask):
    kernel = softmax.make_kernel(rows, cols, scale=0.125, mask=mask)
    ref = functools.partial(softmax.reference, scale=0.125)
    assert_clean(kernel.check(softmax.inputs(rows, cols, mask=mask), ref, rtol=1e-4, atol=1e-6))


# -- rows of any width, f16 rows -------------------------------------------------


@pytest.mark.parametrize("cols", TAIL_COLS)
@pytest.mark.parametrize("dtype, w_dtype", [(F32, F32), (F16, F32), (F16, F16)])
def test_rms_norm_mul_any_width_and_f16(cols, dtype, w_dtype):
    rows = 5
    kernel = norm.make_kernel(rows, cols, dtype=dtype, w_dtype=w_dtype)
    data = norm.inputs(rows, cols, dtype=dtype, w_dtype=w_dtype)
    tol = 1e-4 if dtype == F32 else 2e-3
    assert_clean(kernel.check(data, norm.reference(), rtol=tol, atol=tol))


@pytest.mark.parametrize("cols", TAIL_COLS)
@pytest.mark.parametrize(
    "op, dtype, out_dtype",
    [
        ("silu", F32, F32),
        ("silu", F16, F16),
        ("exp", F16, F16),
        ("cpy", F32, F16),
        ("cpy", F16, F32),
    ],
)
def test_unary_any_width_and_f16(cols, op, dtype, out_dtype):
    rows = 5
    kernel = elementwise.make_unary(op, rows, cols, dtype=dtype, out_dtype=out_dtype)
    data = elementwise.unary_inputs(rows, cols, dtype=dtype, out_dtype=out_dtype, scale=2.0)
    tol = 1e-5 if dtype == out_dtype == F32 else 2e-3
    assert_clean(kernel.check(data, elementwise.unary_reference(op), rtol=tol, atol=tol))


@pytest.mark.parametrize("cols", TAIL_COLS)
@pytest.mark.parametrize("op", sorted(elementwise.BINARY))
@pytest.mark.parametrize("broadcast", [False, True])
def test_binary_f16_any_width(cols, op, broadcast):
    rows = 5
    kernel = elementwise.make_binary(op, rows, cols, dtype=F16, broadcast=broadcast)
    data = elementwise.binary_inputs(rows, cols, dtype=F16, broadcast=broadcast)
    assert_clean(kernel.check(data, elementwise.binary_reference(op), rtol=1e-3, atol=1e-3))


@pytest.mark.parametrize("cols", TAIL_COLS)
@pytest.mark.parametrize("mask_dtype", [None, F32, F16])
def test_softmax_any_width(cols, mask_dtype):
    rows = 5
    mask = mask_dtype is not None
    kernel = softmax.make_kernel(rows, cols, scale=0.5, mask=mask, mask_dtype=mask_dtype or F32)
    data = softmax.inputs(rows, cols, mask=mask, mask_dtype=mask_dtype or F32)
    ref = functools.partial(softmax.reference, scale=0.5)
    assert_clean(kernel.check(data, ref, rtol=1e-4, atol=1e-6))


@pytest.mark.parametrize("m, n, k", [(1, 48, 64), (2, 16, 32), (4, 40, 96)])
def test_matmul(m, n, k):
    kernel = matmul.make_kernel(m, n, k)
    assert_clean(kernel.check(matmul.inputs(m, n, k), matmul.reference, rtol=1e-4, atol=1e-4))


# m: one partial row tile, exact tiles, a partial second tile; one chunk (fewer tasks
# than stages) and one-tile chunks; depth 3 (a chunk's DMA runs under the chunk before
# it) and 4; the team of six and one HVX thread alone.
@pytest.mark.parametrize(
    "m, n, k, nc, depth, workers",
    [
        (1, 64, 64, 2, 3, 6),
        (5, 128, 96, 2, 3, 6),
        (32, 64, 32, 1, 4, 6),
        (33, 192, 64, 1, 3, 6),
        (70, 128, 64, 2, 4, 6),
        (5, 128, 96, 2, 3, 1),
        (33, 192, 64, 1, 4, 1),
    ],
)
def test_matmul_hmx(m, n, k, nc, depth, workers):
    kernel = matmul.make_hmx_kernel(m, n, k, nc=nc, depth=depth, workers=workers)
    data = matmul.hmx_inputs(m, n, k)
    assert_clean(kernel.check(data, matmul.hmx_reference, rtol=2e-3, atol=1e-3))


def test_matmul_hmx_options_are_checked():
    with pytest.raises(ValueError, match="multiple of 32"):
        matmul.make_hmx_kernel(4, 64, 48)
    with pytest.raises(ValueError, match="unknown weights"):
        matmul.make_hmx_kernel(4, 64, 64, weights="q4_k")
    # Two stages on a team: a chunk's stores wait for the barrier after its last stage.
    with pytest.raises(ValueError, match="shared 2-stage stream needs depth >= 3"):
        matmul.make_hmx_kernel(4, 64, 64, depth=2)


# Quantized weights dequantized into fp16 tiles on HVX, chunk by chunk, by the team.
@pytest.mark.parametrize("weights", ["q4_0", "q8_0"])
@pytest.mark.parametrize(
    "m, n, k, nc, workers", [(5, 128, 96, 2, 6), (33, 64, 64, 1, 6), (5, 128, 96, 2, 1)]
)
def test_matmul_hmx_quantized(weights, m, n, k, nc, workers):
    kernel = matmul.make_hmx_kernel(m, n, k, weights=weights, nc=nc, workers=workers)
    data = matmul.hmx_inputs(m, n, k, weights=weights)
    ref = functools.partial(matmul.hmx_reference, weights=weights)
    assert_clean(kernel.check(data, ref, rtol=2e-3, atol=1e-3))


@pytest.mark.parametrize("workers", [1, 6])
def test_matmul_hmx_with_one_dequant_buffer_is_a_race(workers):
    kernel = matmul.make_hmx_kernel(5, 128, 64, weights="q4_0", w16_stages=1, workers=workers)
    data = matmul.hmx_inputs(5, 128, 64, weights="q4_0")
    ref = functools.partial(matmul.hmx_reference, weights="q4_0")
    report = kernel.check(data, ref, rtol=2e-3, atol=1e-3)
    found = {f.kind for f in report.findings}
    # Dequantizing chunk t overwrites the tiles HMX job t - 1 is still reading; the
    # interpreter's job read them at its push, so the values stay right.
    assert "read_write" in found and "mismatch" not in found, report.format()
    assert all("w16" in f.message for f in report.findings), report.format()


# One KV block (decode); two query row tiles with the window mask, where some rows
# lose whole blocks at the start and others at the end; d = 128.
FA_CASES = [(1, 64, 64, False), (8, 256, 128, False), (40, 192, 64, True), (32, 256, 64, True)]


# The team of six (worker 0 drives HMX and the DMA) and one HVX thread alone.
@pytest.mark.parametrize("workers", [6, 1])
@pytest.mark.parametrize("nq, nkv, d, mask", FA_CASES)
def test_flash_attn(nq, nkv, d, mask, workers):
    scale = 1 / np.sqrt(d)
    kernel = flash_attn.make_kernel(nq, nkv, d, scale=scale, mask=mask, workers=workers)
    ref = functools.partial(flash_attn.reference, scale=scale)
    # The kernel rounds S, P and P V to fp16; the reference is exact.
    assert_clean(kernel.check(flash_attn.inputs(nq, nkv, d, mask=mask), ref, rtol=1e-2, atol=2e-3))


def test_flash_attn_with_fewer_blocks_than_stages():
    # Two KV blocks of 128 rows (four tiles wide) through the three-stage stream.
    kernel = flash_attn.make_kernel(33, 256, 64, scale=0.125, bc=128, mask=True)
    data = flash_attn.inputs(33, 256, 64, mask=True, bc=128)
    ref = functools.partial(flash_attn.reference, scale=0.125)
    assert_clean(kernel.check(data, ref, rtol=1e-2, atol=2e-3))


def test_flash_attn_needs_whole_blocks():
    with pytest.raises(ValueError, match="multiples of 64"):
        flash_attn.make_kernel(8, 100, 64, scale=0.125)


class OneBuffer:
    """A per-block buffer whose two stages are the same memory."""

    def __init__(self, buf):
        self.buf = buf

    def __getitem__(self, _stage):
        return self.buf[0]

    def __getattr__(self, name):
        return getattr(self.buf, name)


def flash_attn_with_one(monkeypatch, victim):
    """Check flash attention with ``victim`` single-buffered: two KV blocks are in
    flight, so each of its per-block buffers has two stages."""
    import tvm_tirx.backend.hexagon.lite as hxl  # pylint: disable=import-outside-toplevel

    def single(real):
        def alloc(*args, stages=None, name=None, **kwargs):
            if name == victim:
                return OneBuffer(real(*args, stages=1, name=name, **kwargs))
            return real(*args, stages=stages, name=name, **kwargs)

        return alloc

    monkeypatch.setattr(hxl, "hmx_tiles", single(hxl.hmx_tiles))
    monkeypatch.setattr(hxl, "vtcm", single(hxl.vtcm))
    kernel = flash_attn.make_kernel(8, 192, 64, scale=0.125)
    ref = functools.partial(flash_attn.reference, scale=0.125)
    return kernel.check(flash_attn.inputs(8, 192, 64), ref, rtol=1e-2, atol=2e-3)


@pytest.mark.parametrize("victim", ["k_tiles", "s_tiles", "p_tiles", "v_tiles", "pv_tiles"])
def test_flash_attn_with_one_tile_buffer_is_a_race(monkeypatch, victim):
    report = flash_attn_with_one(monkeypatch, victim)
    found = {f.kind for f in report.findings}
    # HMX output lands at its pop, so the values are still right: only the race shows.
    assert found & {"write_read", "read_write"} and "mismatch" not in found, report.format()
    assert all(victim in f.message for f in report.findings), report.format()


def test_flash_attn_with_one_rescale_buffer_is_wrong():
    # No race this time: the softmax of block t + 1 runs a barrier ahead of the
    # accumulation of block t and overwrites the rescale it needs.  The numbers show it.
    with pytest.MonkeyPatch.context() as monkeypatch:
        report = flash_attn_with_one(monkeypatch, "alpha")
    assert {f.kind for f in report.findings} == {"mismatch"}, report.format()


# Data-dependent rows: same type is DDR -> DDR copies, f16 -> f32 streams through HVX;
# 600 rows push more copies per worker than the 255-job DMA queue holds.
@pytest.mark.parametrize("dtype, out_dtype", get_rows.CONVERSIONS)
@pytest.mark.parametrize("n_src, n_idx, cols", [(50, 13, 64), (40, 600, 128), (30, 9, 100)])
def test_get_rows(dtype, out_dtype, n_src, n_idx, cols):
    kernel = get_rows.make_kernel(n_src, n_idx, cols, dtype=dtype, out_dtype=out_dtype)
    data = get_rows.inputs(n_src, n_idx, cols, dtype=dtype, out_dtype=out_dtype)
    assert_clean(kernel.check(data, get_rows.reference, rtol=0, atol=0))


def test_get_rows_index_out_of_range_is_caught():
    data = get_rows.inputs(10, 4, 32)
    data["Idx"][2] = 10
    report = get_rows.make_kernel(10, 4, 32).run(data).report
    assert [f.kind for f in report.findings] == ["out_of_bounds"], report.format()


# -- the unary table and GLU: f16 rows, native f16 forms, fused scale and bias ----------


@pytest.mark.parametrize("op", sorted(elementwise.UNARY))
@pytest.mark.parametrize("dtype, out_dtype", [(F16, F16), (F32, F16), (F16, F32)])
def test_unary_ops_on_f16_rows(op, dtype, out_dtype):
    kernel, data, ref = unary_case(op, 5, 100, dtype, out_dtype)
    assert_clean(kernel.check(data, ref, **tolerance(out_dtype)))


def test_f16_rows_run_native_where_the_op_has_an_f16_form():
    widen = "T.hvx.Wsf_vmpy_VhfVhf"  # f16 -> f32
    native = {op for op, spec in elementwise.UNARY.items() if spec.f16 is not None}
    assert native == {"abs", "clamp", "cpy", "neg", "relu", "sqr", "step"}
    for op in sorted(elementwise.UNARY):
        script = unary_case(op, 4, 128, F16)[0].func.script()
        assert (widen not in script) == (op in native), op
    # 64 lanes per instruction: one vand for the 128 elements of a row, four through f32.
    script = unary_case("abs", 4, 128, F16)[0].func.script()
    assert script.count("T.hvx.V_vand_VV") == 1 and "for i in range(2)" in script
    assert unary_case("abs", 4, 128, F32)[0].func.script().count("T.hvx.V_vand_VV") == 1
    # A change of type, or a fused scale, goes through f32 whatever the op.
    assert widen in unary_case("abs", 4, 128, F16, F32)[0].func.script()
    assert widen in unary_case("abs", 4, 128, F16, post=(2.0, 0.0))[0].func.script()


# The ops llama.cpp has scale-bias row functions for, and two it has none for.
@pytest.mark.parametrize(
    "op", ["exp", "sigmoid", "silu", "gelu", "gelu_quick", "gelu_erf", "softplus", "tanh", "abs"]
)
@pytest.mark.parametrize("dtype", [F32, F16])
def test_unary_fused_with_scale_and_bias(op, dtype):
    tol = tolerance(dtype) if dtype == F16 else {"rtol": 1e-5, "atol": 6e-6}  # 3 x the op's
    kernel, data, ref = unary_case(op, 5, 100, dtype, pre=(0.5, 0.25), post=(3.0, -1.0))
    assert_clean(kernel.check(data, ref, **tol))
    # One side alone, and the fused kernel is the plain one with a longer vector function.
    for fused in ({"pre": (0.5, 0.25)}, {"post": (3.0, -1.0)}):
        kernel, data, ref = unary_case(op, 3, 37, dtype, **fused)
        assert_clean(kernel.check(data, ref, **tol))
    plain = unary_case(op, 5, 100, dtype)[0].func.script()
    both = unary_case(op, 5, 100, dtype, pre=(0.5, 0.25), post=(3.0, -1.0))[0].func.script()
    assert both.count("dma_push") == plain.count("dma_push")
    assert both.count("T.hvx.Vqf32_vadd_Vqf32Vsf") > plain.count("T.hvx.Vqf32_vadd_Vqf32Vsf")


def test_f16_results_that_can_leave_the_range_are_saturated():
    # exp(12) is 162755, past the largest f16 (65504): llama.cpp clamps before narrowing.
    kernel, data, ref = unary_case("exp", 2, 64, F16)
    data["X"][0, :5] = [11, 12, 20, 100, -100]
    out = kernel.run(data).outputs["Y"]
    np.testing.assert_array_equal(out[0, :5], np.array([59870, 65504, 65504, 65504, 0], F16))
    assert_clean(kernel.check(data, ref, **tolerance(F16)))
    clamp = "T.hvx.Vsf_vmin_VsfVsf"
    assert clamp in kernel.func.script()
    # A fused scale saturates whatever the op ...
    kernel, data, ref = unary_case("abs", 2, 64, F16, post=(1e4, 0.0))
    data["X"][0, :3] = [6.5, -7.0, 0.25]
    out = kernel.run(data).outputs["Y"]
    np.testing.assert_array_equal(out[0, :3], np.array([65000, 65504, 2500], F16))
    assert_clean(kernel.check(data, ref, **tolerance(F16)))
    # ... and an op that stays in range is narrowed as it is.
    for op in ("log", "sqrt", "sgn", "ceil", "sigmoid", "tanh"):
        assert clamp not in unary_case(op, 2, 64, F16)[0].func.script(), op
    assert clamp not in unary_case("exp", 2, 64, F16, F32)[0].func.script()  # nothing to narrow


def test_an_f16_result_narrowed_without_the_clamp_is_caught():
    kernel, data, ref = unary_case("exp", 2, 64, F16)
    data["X"][1, 9] = 12.0
    assert_clean(kernel.check(data, ref, **tolerance(F16)))
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(hi, "clamp_f16_f32", lambda x: x)
        kernel = elementwise.make_unary("exp", 2, 64, dtype=F16)
    report = kernel.check(data, ref, **tolerance(F16))
    assert [f.kind for f in report.findings] == ["mismatch"], report.format()
    assert report.findings[0].details["first_index"] == [1, 9], report.format()
    assert np.isposinf(kernel.run(data).outputs["Y"][1, 9])  # where llama.cpp stores 65504


def test_exp_overflows_to_infinity():
    # llama.cpp's exp op: +inf past 88.7228, where the polynomial's exponent leaves f32.
    kernel, data, _ = unary_case("exp", 2, 64)
    data["X"][0, :6] = [88.7, 88.73, 100, 1e30, -100, -1e30]
    out = kernel.run(data).outputs["Y"]
    np.testing.assert_allclose(out[0, 0], np.exp(88.7), rtol=1e-5)
    assert np.all(np.isposinf(out[0, 1:4])) and np.all(np.abs(out[0, 4:6]) < 1e-37)


def test_a_new_op_is_one_row_of_the_table(monkeypatch):
    # ggml's hardswish, x * clamp(x / 6 + 0.5, 0, 1), which ggml-hexagon does not have:
    # the vector function and its reference, and every row type, fusion and tail follows.
    hardswish = elementwise.Op(
        lambda x: hi.mul_f32(x, hi.clamp_f32(hi.scale_offset_f32(x, 1 / 6, 0.5), 0.0, 1.0)),
        lambda x: x * np.clip(x / 6 + 0.5, 0, 1),
    )
    monkeypatch.setitem(elementwise.UNARY, "hardswish", hardswish)
    for dtype, out_dtype in [(F32, F32), (F16, F16), (F32, F16), (F16, F32)]:
        kernel, data, ref = unary_case("hardswish", 5, 100, dtype, out_dtype)
        assert_clean(kernel.check(data, ref, **tolerance(out_dtype)))
    kernel, data, ref = unary_case("hardswish", 5, 100, pre=(0.5, 0.25), post=(3.0, -1.0))
    assert_clean(kernel.check(data, ref, rtol=1e-5, atol=6e-6))
    # Nine instructions for a vector of 32, besides the constants.
    calls = re.findall(r"T\.hvx\.(\w+)\(", unary_case("hardswish", 4, 128)[0].func.script())
    assert len([c for c in calls if c not in ("V_vsplat_R", "V_vzero")]) == 9


def test_unary_parameters_are_checked():
    with pytest.raises(ValueError, match=r"clamp takes \(min, max\), got 1 value"):
        elementwise.make_unary("clamp", 4, 32, params=(1.0,))
    with pytest.raises(ValueError, match=r"relu takes \(no parameters\), got 2 value"):
        elementwise.make_unary("relu", 4, 32, params=(1.0, 2.0))
    with pytest.raises(ValueError, match=r"scale takes \(scale, bias\), got 0 value"):
        elementwise.make_unary("scale", 4, 32)
    with pytest.raises(ValueError, match="float32 or float16"):
        elementwise.make_unary("relu", 4, 32, dtype="int32")


def test_the_fast_sigmoid_without_its_guard_is_caught():
    # Past +-87 the unguarded sigmoid has no meaning; the numbers show it.
    kernel, data, ref = unary_case("silu", 2, 64)
    data["X"][1, 5:8] = [95, -95, 200]
    assert_clean(kernel.check(data, ref, **tolerance(F32)))
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(hi, "sigmoid_f32", hi.fast_sigmoid_f32)
        kernel = elementwise.make_unary("silu", 2, 64)
    report = kernel.check(data, ref, **tolerance(F32))
    assert [f.kind for f in report.findings] == ["mismatch"], report.format()
    assert report.findings[0].details["first_index"] == [1, 5], report.format()


def test_log_of_a_non_positive_number_is_caught():
    # log_f32 reads the exponent and mantissa fields: it is ln|x| off by the sign bit.
    kernel, data, ref = unary_case("log", 2, 64)
    assert_clean(kernel.check(data, ref, **tolerance(F32)))
    data["X"][1, 7] = -2.0
    with np.errstate(invalid="ignore"):
        report = kernel.check(data, ref, **tolerance(F32))
    assert [f.kind for f in report.findings] == ["mismatch"], report.format()


# alpha and limit of the clamped SwiGLUs (gpt-oss runs swiglu_oai with 1.702 and 7).
GLU_PARAMS = {"swiglu_oai": (1.702, 7.0), "swiglu_clamp": (7.0,)}


def glu_case(op, rows, cols, dtype=F32, *, halves=False, swapped=False):
    params = GLU_PARAMS.get(op, ())
    kernel = glu.make_kernel(
        op, rows, cols, params=params, dtype=dtype, halves=halves, swapped=swapped
    )
    data = glu.inputs(rows, cols, dtype=dtype, halves=halves)
    return kernel, data, glu.reference(op, params, swapped=swapped)


@pytest.mark.parametrize("op", sorted(glu.GLU))
@pytest.mark.parametrize("dtype", [F32, F16])
@pytest.mark.parametrize("halves, swapped", [(False, False), (True, False), (True, True)])
def test_glu(op, dtype, halves, swapped):
    kernel, data, ref = glu_case(op, 5, 100, dtype, halves=halves, swapped=swapped)
    assert_clean(kernel.check(data, ref, **tolerance(dtype)))


@pytest.mark.parametrize("rows, cols", [(1, 32), (13, 64), (7, 37)])
def test_swiglu_shapes(rows, cols):
    kernel, data, ref = glu_case("swiglu", rows, cols, halves=True)
    assert_clean(kernel.check(data, ref, **tolerance(F32)))


def test_clamped_swiglus_cap_x_and_the_gate():
    alpha, limit = GLU_PARAMS["swiglu_oai"]
    x = np.array([8.0, 6.0, 6.0, -9.0, 2.0], F32)
    g = np.array([1.0, 9.0, -9.0, 0.5, -0.5], F32)
    xc, gc = np.minimum(x, limit), np.clip(g, -limit, limit)  # x is capped from above only
    for op, want in (
        ("swiglu_oai", xc / (1 + np.exp(-alpha * xc)) * (gc + 1)),
        ("swiglu_clamp", xc / (1 + np.exp(-xc)) * gc),
    ):
        kernel, data, ref = glu_case(op, 1, 32)
        data["X"][0, :5], data["G"][0, :5] = x, g
        result = kernel.run(data)
        assert_clean(result.report)
        np.testing.assert_allclose(result.outputs["Y"][0, :5], want, rtol=1e-5)
        assert_clean(kernel.check(data, ref, **tolerance(F32)))


def test_glu_halves_are_two_column_windows_of_one_tensor():
    def loads(script, slots):
        """(first column, dst stride, src stride, row bytes) of every load into ``slots``."""
        return re.findall(
            rf"address_of\({slots}\[[^\]]*\]\), T\.address_of\(XG\[[^\]]*, (\d+)\]\), "
            r"(\d+), (\d+), (\d+),",
            script,
        )

    kernel = glu_case("swiglu", 13, 100, halves=True)[0]
    script = kernel.func.script()
    # 100 f32 per row out of a pitch of 200: 400 bytes moved, a source stride of 800.
    x, g = loads(script, "x"), loads(script, "g")
    assert set(x) == {("0", "512", "800", "400")} and set(g) == {("100", "512", "800", "400")}
    assert len(x) == len(g) == 3  # two tasks ahead, then one per iteration
    swapped = glu_case("swiglu", 13, 100, halves=True, swapped=True)[0].func.script()
    assert {c for c, *_ in loads(swapped, "x")} == {"100"}
    assert {c for c, *_ in loads(swapped, "g")} == {"0"}
    # Two tensors: the same kernel, other sources.
    two = glu_case("swiglu", 13, 100)[0]
    assert two.func.script().count("dma_push") == script.count("dma_push")
    assert two.session.vtcm_bytes() == kernel.session.vtcm_bytes()


def test_glu_with_the_halves_exchanged_is_caught():
    kernel, data, _ = glu_case("swiglu", 5, 100, halves=True, swapped=True)
    report = kernel.check(data, glu.reference("swiglu"), **tolerance(F32))
    assert [f.kind for f in report.findings] == ["mismatch"], report.format()
    # reglu and sigmoid are not symmetric either, and x * g alone would be.
    kernel, data, ref = glu_case("reglu", 5, 100, halves=True, swapped=True)
    assert_clean(kernel.check(data, ref, rtol=0, atol=0))


def test_glu_options_are_checked():
    with pytest.raises(ValueError, match="swapped exchanges the halves of a row"):
        glu.make_kernel("swiglu", 4, 32, swapped=True)
    with pytest.raises(ValueError, match=r"swiglu_oai takes \(alpha, limit\), got 1 value"):
        glu.make_kernel("swiglu_oai", 4, 32, params=(7.0,))
    with pytest.raises(ValueError, match="float32 or float16"):
        glu.make_kernel("swiglu", 4, 32, dtype="int8")
    with pytest.raises(KeyError):
        glu.make_kernel("selu", 4, 32)


def test_a_glu_is_one_pass_over_the_row():
    # act(x) * g in one row_map: one loop over the row's vectors, however long the
    # activation (llama.cpp's swiglu_oai row function loops over the row six times).
    for op in ("swiglu", "swiglu_oai", "geglu_erf"):
        script = glu_case(op, 4, 256)[0].func.script()
        assert re.findall(r"for i(?:_\d+)? in range\((\d+)\)", script) == ["8"], op


# -- the norm table and its tails, tri, hadamard --------------------------------------


def norm_case(rows, cols, seed=0, **options):
    """A norm kernel with its inputs and reference: the three take the same options."""
    return (
        norm.make_kernel(rows, cols, **options),
        norm.inputs(rows, cols, seed, **options),
        norm.reference(**options),
    )


def norm_tolerance(out_dtype):
    return {"rtol": 1e-4, "atol": 1e-5} if out_dtype == F32 else {"rtol": 2e-3, "atol": 2e-3}


def row_loops(kernel):
    """The instructions of every loop over a row's vectors, in order, constants aside."""
    lines = kernel.func.script().splitlines()
    loops = []
    for at, line in enumerate(lines):
        head = re.match(r"( *)for i(?:_\d+)? in range\(", line)
        if head is None:
            continue
        body = itertools.takewhile(lambda inner: inner.startswith(head[1] + " "), lines[at + 1 :])
        calls = re.findall(r"T\.hvx\.(\w+)\(", "\n".join(body))
        loops.append([c for c in calls if c not in ("V_vsplat_R", "Vh_vsplat_R", "V_vzero")])
    return loops


@pytest.mark.parametrize("kind", sorted(norm.NORMS))
@pytest.mark.parametrize("dtype", [F32, F16])
@pytest.mark.parametrize("cols", [64, *TAIL_COLS])
def test_norm_kinds(kind, dtype, cols):
    kernel, data, ref = norm_case(5, cols, kind=kind, weight=None, dtype=dtype)
    assert kernel.name == kind
    assert_clean(kernel.check(data, ref, **norm_tolerance(dtype)))


# What llama.cpp fuses behind the RMS norm, and the same tails behind the other kinds.
NORM_TAILS = [
    {"weight": "rows"},
    {"weight": 3},
    {"weight": 12},
    {"add": True},
    {"add": True, "weight": "rows"},
    {"scale": 0.5},
    {"scale": 2.0, "add": True},
    *[{"glu": op} for op in ("swiglu", "sigmoid", "geglu", "geglu_quick", "geglu_erf", "reglu")],
    {"glu": "swiglu", "weight": "rows"},
    {"kind": "norm", "add": True},
    {"kind": "l2_norm", "glu": "reglu"},
    {"workers": 1, "block": 3, "add": True},
]


@pytest.mark.parametrize(
    "options", NORM_TAILS, ids=lambda o: "-".join(f"{k}={v}" for k, v in o.items())
)
def test_norm_tails(options):
    kernel, data, ref = norm_case(12, 70, **options)
    assert_clean(kernel.check(data, ref, **norm_tolerance(F32)))


# llama.cpp has a row function for each of these sixteen.
@pytest.mark.parametrize(
    "dtype, w_dtype, b_dtype, out_dtype", list(itertools.product([F32, F16], repeat=4))
)
def test_rms_norm_mul_add_of_any_types(dtype, w_dtype, b_dtype, out_dtype):
    kernel, data, ref = norm_case(
        5, 100, add=True, dtype=dtype, w_dtype=w_dtype, b_dtype=b_dtype, out_dtype=out_dtype
    )
    assert_clean(kernel.check(data, ref, **norm_tolerance(out_dtype)))


@pytest.mark.parametrize(
    "dtype, w_dtype, z_dtype, out_dtype",
    [(F16, F16, F16, F16), (F16, F32, F16, F16), (F32, F32, F16, F32), (F16, F16, F32, F16)],
)
def test_rms_norm_mul_glu_of_mixed_types(dtype, w_dtype, z_dtype, out_dtype):
    kernel, data, ref = norm_case(
        5, 100, glu="swiglu", dtype=dtype, w_dtype=w_dtype, z_dtype=z_dtype, out_dtype=out_dtype
    )
    assert_clean(kernel.check(data, ref, **norm_tolerance(out_dtype)))


def test_norm_kernels_are_named_and_laid_out_by_their_options():
    def made(**options):
        kernel = norm.make_kernel(12, 100, **options)
        return kernel.name, [p.name for p in kernel.func.params]

    assert made() == ("rms_norm_mul", ["X", "W", "Y"])
    assert made(weight=None) == ("rms_norm", ["X", "Y"])
    assert made(add=True) == ("rms_norm_mul_add", ["X", "W", "B", "Y"])
    assert made(glu="swiglu") == ("rms_norm_mul_glu", ["X", "W", "Z", "Y"])
    assert made(kind="norm", weight=None) == ("norm", ["X", "Y"])
    assert made(kind="l2_norm", weight=None, add=True) == ("l2_norm_add", ["X", "B", "Y"])
    # Weight rows that repeat are the team's, in shared VTCM (100 f32 pad to 512 bytes);
    # a weight row per row of X is streamed with it, two stages of two rows more a worker.
    one, three, per_row = (
        norm.make_kernel(12, 100, weight=weight).session for weight in ("row", 3, "rows")
    )
    assert (one.vtcm_shared, three.vtcm_shared, per_row.vtcm_shared) == (512, 3 * 512, 0)
    assert one.vtcm_private == three.vtcm_private == per_row.vtcm_private - 2 * 2 * 512


def test_norm_options_are_checked():
    with pytest.raises(ValueError, match="an add or a GLU behind it, not both"):
        norm.make_kernel(4, 32, add=True, glu="swiglu")
    with pytest.raises(ValueError, match=r"glu is one of .*'swiglu'.*, got 'swiglu_oai'"):
        norm.make_kernel(4, 32, glu="swiglu_oai")
    with pytest.raises(ValueError, match="not a whole number of repeats of 5 weight rows"):
        norm.make_kernel(12, 32, weight=5)
    with pytest.raises(ValueError, match="weight is None, 'row', 'rows' or a number of weight"):
        norm.make_kernel(12, 32, weight="cols")
    with pytest.raises(ValueError, match="B is float32 or float16, got 'int8'"):
        norm.make_kernel(4, 32, add=True, b_dtype="int8")
    with pytest.raises(ValueError, match="squared is not a normal float32"):
        norm.make_kernel(4, 32, kind="l2_norm", weight=None, eps=1e-25)
    with pytest.raises(KeyError):
        norm.make_kernel(4, 32, kind="batch_norm")


def test_norms_are_a_reduction_and_a_map_of_the_row():
    def per_vector(**options):
        return [len(loop) for loop in row_loops(norm.make_kernel(4, 64, **options))]

    # The sum of squares (multiply, add), then scale and store (multiply, convert);
    # the weight and the residual are two instructions each in the same loop.
    assert per_vector(weight=None) == [2, 2]
    assert per_vector() == [2, 4]
    assert per_vector(add=True) == [2, 6]
    assert per_vector(kind="l2_norm", weight=None) == [2, 2]
    # A fused scale is a multiply per row, none per vector.
    plain, scaled = (norm.make_kernel(4, 64, scale=s).func.script() for s in (None, 0.5))
    assert per_vector(scale=0.5) == [2, 4]
    assert scaled.count("T.hvx.Vqf32_vmpy_VsfVsf") == plain.count("T.hvx.Vqf32_vmpy_VsfVsf") + 1
    # The GLU is part of the map, not a second pass over the output as in llama.cpp.
    glu_loops = per_vector(glu="swiglu")
    assert len(glu_loops) == 2 and glu_loops[0] == 2
    # The layer norm: the sum, the centred squares, the map; or both sums in one fold.
    assert per_vector(kind="norm", weight=None) == [1, 4, 4]
    assert per_vector(kind="norm_one_pass", weight=None) == [3, 4]


def test_the_layer_norm_takes_its_variance_about_the_mean():
    # mean(x^2) - mean(x)^2, llama.cpp's one pass, cancels when the mean is large against
    # the spread.  Around zero the two rows of the table agree ...
    rows, cols = 4, 256
    for kind in ("norm", "norm_one_pass"):
        kernel, data, ref = norm_case(rows, cols, kind=kind, weight=None, eps=1e-5)
        assert_clean(kernel.check(data, ref, **norm_tolerance(F32)))
    # ... and for rows with a spread of 1 around 1000 only the two passes hold: what is
    # left of their error is the rounding of the mean itself.
    data["X"] += 1000
    errors = {}
    for kind in ("norm", "norm_one_pass"):
        kernel, _, ref = norm_case(rows, cols, kind=kind, weight=None, eps=1e-5)
        report = kernel.check(data, ref, rtol=1e-3, atol=1e-3)
        errors[kind] = np.abs(kernel.run(data).outputs["Y"] - ref(**data)["Y"]).max()
        assert [f.kind for f in report.findings] == ["mismatch"] * (kind != "norm"), report.format()
    assert errors["norm"] < 2e-4 and errors["norm_one_pass"] > 1e-2, errors


def test_a_new_norm_is_one_row_of_the_table(monkeypatch):
    # x / max|x|, which ggml does not have: how a row reduces to its scale, and the
    # numpy reference.  The weight, the residual, the GLU and every row type follow.
    def stat(x_row, n, eps):
        largest = hi.row_reduce(
            lambda acc, v: hi.max_f32(acc, hi.abs_f32(v)), hi.zero(), [x_row], compute=F32
        )
        return hi.inverse_f32(hi.max_f32(hi.reduce_max_f32(largest), hi.splat_f32(eps))), None

    def ref(x, eps):
        return 1 / np.maximum(np.abs(x).max(axis=1, keepdims=True), eps), 0.0

    monkeypatch.setitem(norm.NORMS, "max_norm", norm.Norm(stat, ref))
    for options in (
        {"weight": None},
        {"add": True},
        {"glu": "geglu", "weight": "rows"},
        {"weight": None, "dtype": F16},
        {"add": True, "dtype": F16, "w_dtype": F32, "b_dtype": F16, "out_dtype": F32},
    ):
        kernel, data, reference = norm_case(5, 100, kind="max_norm", **options)
        tol = norm_tolerance(options.get("out_dtype", options.get("dtype", F32)))
        assert_clean(kernel.check(data, reference, **tol))
    assert norm.make_kernel(5, 100, kind="max_norm", add=True).name == "max_norm_mul_add"


# kind, what is planted in the function that reduces a row (given the right one), where
# it first shows.
PLANTED_NORM_BUGS = {
    # No eps: right for most rows, and off for one whose mean square is far below eps.
    "no_eps": ("rms_norm", lambda stat: lambda x_row, n, eps: stat(x_row, n, 0.0), [3, 0]),
    # The mean over the padded row: 100 elements pad to 128.
    "padded_mean": ("rms_norm", lambda stat: lambda x_row, n, eps: stat(x_row, 128, eps), [0, 0]),
    # A layer norm that scales and never subtracts the mean.
    "no_offset": ("norm", lambda stat: lambda *args: (stat(*args)[0], None), [0, 0]),
}


@pytest.mark.parametrize("bug", sorted(PLANTED_NORM_BUGS))
def test_planted_norm_bug_is_caught(bug):
    kind, plant, first = PLANTED_NORM_BUGS[bug]
    kernel, data, ref = norm_case(5, 100, kind=kind)
    data["X"][3] *= 1e-4
    assert_clean(kernel.check(data, ref, **norm_tolerance(F32)))
    right = norm.NORMS[kind]
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setitem(norm.NORMS, kind, norm.Norm(plant(right.stat), right.ref))
        kernel = norm.make_kernel(5, 100, kind=kind)
    report = kernel.check(data, ref, **norm_tolerance(F32))
    assert [f.kind for f in report.findings] == ["mismatch"], report.format()
    assert report.findings[0].details["first_index"] == first, report.format()


# One matrix; a stack of matrices; more columns than a vector and a stack; f16 on 64 lanes.
@pytest.mark.parametrize("kind", sorted(tri.KINDS))
@pytest.mark.parametrize("dtype", [F32, F16])
@pytest.mark.parametrize(
    "rows, cols, height", [(40, 40, None), (70, 70, None), (12, 6, 6), (9, 130, 3)]
)
def test_tri(kind, dtype, rows, cols, height):
    kernel = tri.make_kernel(kind, rows, cols, height=height, dtype=dtype)
    data = tri.inputs(rows, cols, dtype=dtype)
    assert_clean(kernel.check(data, tri.reference(kind, height=height), rtol=0, atol=0))


def test_tri_is_numpys_triangles():
    data = tri.inputs(70, 70)
    x = data["X"]
    for kind, want in (
        ("upper_diag", np.triu(x)),
        ("upper", np.triu(x, 1)),
        ("lower_diag", np.tril(x)),
        ("lower", np.tril(x, -1)),
    ):
        np.testing.assert_array_equal(tri.reference(kind)(**data)["Y"], want)
        np.testing.assert_array_equal(tri.make_kernel(kind, 70, 70).run(data).outputs["Y"], want)


def test_tri_is_a_compare_and_a_mux_a_vector():
    # The lanes left of the edge (a splat of their count and a compare with the lane
    # numbers), then a mux with zero: the same three for a vector on either side of the
    # edge or across it, where llama.cpp's row function branches three ways.
    script = tri.make_kernel("lower", 4, 64).func.script()
    calls = re.findall(r"T\.hvx\.(\w+)\(", script)
    assert calls == ["Q_vcmp_gt_VwVw", "V_vsplat_R", "V_vmux_QVV", "V_vzero"]
    assert "T.if_" not in script.split("for i in range")[1].split("dma_push")[0]
    # f16 rows: bits are moved, so 64 lanes a vector and no conversion.
    script = tri.make_kernel("upper_diag", 4, 128, dtype=F16).func.script()
    calls = re.findall(r"T\.hvx\.(\w+)\(", script)
    assert calls == ["Q_vcmp_gt_VhVh", "Vh_vsplat_R", "V_vmux_QVV", "V_vzero"]
    assert "for i in range(2)" in script


def test_tri_edge_mistakes_are_caught(monkeypatch):
    def findings(kernel, data, ref):
        report = kernel.check(data, ref, rtol=0, atol=0)
        assert [f.kind for f in report.findings] == ["mismatch"], report.format()
        return report.findings[0].details["first_index"]

    # The diagonal on the wrong side of the edge.
    data = tri.inputs(70, 70)
    assert findings(tri.make_kernel("upper", 70, 70), data, tri.reference("upper_diag")) == [0, 0]
    # A stack of two matrices whose edge runs on into the second.
    data = tri.inputs(12, 6)
    stack = tri.reference("lower", height=6)
    assert findings(tri.make_kernel("lower", 12, 6), data, stack) == [6, 0]

    # Q_vsetq_R for the lanes left of the edge: it counts bytes modulo the vector, so
    # the 32 lanes of a vector wholly left of it read as none.
    def first_lanes(count, dtype=F32):
        return hxl.hvx.Q_vsetq_R(hxl.max(hxl.min(count, 32), 0) * 4)

    monkeypatch.setattr(hi, "leading_lanes", first_lanes)
    data = tri.inputs(70, 70)
    assert findings(tri.make_kernel("lower", 70, 70), data, tri.reference("lower")) == [32, 0]


def test_tri_options_are_checked():
    with pytest.raises(ValueError, match="tri rows are float32 or float16, got 'int8'"):
        tri.make_kernel("upper", 8, 8, dtype="int8")
    with pytest.raises(ValueError, match="12 rows are not a stack of matrices of 5 rows"):
        tri.make_kernel("upper", 12, 6, height=5)
    with pytest.raises(KeyError):
        tri.make_kernel("diagonal", 8, 8)


@pytest.mark.parametrize("n", [32, 64, 256, 1024])
@pytest.mark.parametrize("dtype", [F32, F16])
def test_hadamard(n, dtype):
    kernel = hadamard.make_kernel(5, n, dtype=dtype)
    data = hadamard.inputs(5, n, dtype=dtype)
    assert_clean(kernel.check(data, hadamard.reference, **tolerance(F32)))


def test_hadamard_is_its_own_inverse():
    kernel = hadamard.make_kernel(3, 256)
    data = hadamard.inputs(3, 256)
    once = kernel.run(data)
    assert_clean(once.report)
    twice = kernel.run({"X": once.outputs["Y"], "Y": data["Y"]}).outputs["Y"]
    np.testing.assert_allclose(twice, data["X"], rtol=0, atol=1e-5)
    # The matrix the reference multiplies by: orthogonal up to n, +-1 in natural order.
    h = hadamard.matrix(8)
    np.testing.assert_array_equal(h @ h.T, 8 * np.eye(8))
    np.testing.assert_array_equal(h[1], [1, -1, 1, -1, 1, -1, 1, -1])


def test_hadamard_rows_are_powers_of_two_of_at_least_a_vector():
    for n in (48, 16):
        with pytest.raises(ValueError, match=f"power of two of at least 32 elements, got {n}"):
            hadamard.make_kernel(4, n)
    with pytest.raises(TypeError, match="float32 or float16 rows into float32 rows"):
        hadamard.make_kernel(4, 64, dtype="int32")


def test_a_hadamard_level_with_its_halves_exchanged_is_caught(monkeypatch):
    # W_vshuff_VVR(Vu, Vv, Rt): the low half of the pair is Vv.  With the operands in
    # the other order a level's differences change sign.
    kernel = hadamard.make_kernel(3, 128)
    data = hadamard.inputs(3, 128)
    assert_clean(kernel.check(data, hadamard.reference, **tolerance(F32)))
    H = hxl.hvx

    def level(a, b, size):
        mixed = hi.let(H.W_vshuff_VVR(a, b, size))
        lo, high = H.V_lo_W(mixed), H.V_hi_W(mixed)
        back = hi.let(
            H.W_vshuff_VVR(
                H.Vqf32_vsub_Vqf32Vqf32(lo, high), H.Vqf32_vadd_Vqf32Vqf32(lo, high), size
            )
        )
        return hi.let(H.V_lo_W(back)), hi.let(H.V_hi_W(back))

    monkeypatch.setattr(hi, "_fwht_level", level)
    report = hadamard.make_kernel(3, 128).check(data, hadamard.reference, **tolerance(F32))
    assert [f.kind for f in report.findings] == ["mismatch"], report.format()


# -- cpy and concat: DMA alone, a converting stream, gather tiles -----------------------


# One descriptor, several of `block` rows, one per row.  DMA moves bytes: any type.
@pytest.mark.parametrize("dtype", [F32, F16, "int8"])
@pytest.mark.parametrize("rows, cols, block", [(10, 7, None), (10, 7, 4), (3, 300, 1)])
def test_cpy(dtype, rows, cols, block):
    kernel = cpy.make_kernel(rows, cols, dtype=dtype, block=block)
    script = kernel.func.script()
    # DDR to DDR: no team, no VTCM, no HVX, and nothing to pop.
    assert kernel.workers == 1 and kernel.session.vtcm_bytes() == 0
    assert "T.hvx." not in script and "dma_pop" not in script and "dma_push" in script
    assert_clean(kernel.check(cpy.inputs(rows, cols, dtype=dtype), cpy.reference, rtol=0, atol=0))


@pytest.mark.parametrize("dtype, out_dtype", [(F16, F32), (F32, F16)])
@pytest.mark.parametrize("rows, cols", [(9, 70), (200, 33)])
def test_cpy_converts_through_vtcm(dtype, out_dtype, rows, cols):
    kernel = cpy.make_kernel(rows, cols, dtype=dtype, out_dtype=out_dtype)
    data = cpy.inputs(rows, cols, dtype=dtype, out_dtype=out_dtype)
    assert_clean(kernel.check(data, cpy.reference, rtol=0, atol=0))


def test_cpy_converting_blocks_fill_a_32k_slot():
    # 33 elements pad to 64: 256-byte f32 rows, 128 of them per 32 KiB slot.
    script = cpy.make_kernel(200, 33, dtype=F16, out_dtype=F32).func.script()
    assert 'T.Tensor((2, 128, 64), T.float16, scope="global.vtcm")' in script
    assert 'T.Tensor((2, 128, 64), T.float32, scope="global.vtcm")' in script
    # Few rows: one block holds them all.
    script = cpy.make_kernel(9, 70, dtype=F16, out_dtype=F32).func.script()
    assert 'T.Tensor((2, 9, 128), T.float16, scope="global.vtcm")' in script


# llama.cpp's tile layout, and small tiles so that a tensor has several of them, short
# last tiles in both directions, fewer tiles than workers, and several vectors of rows.
TRANSPOSED = [
    (70, 100, F32, None, 6),
    (70, 100, F32, (32, 16), 6),
    (130, 90, F16, (64, 32), 6),
    (64, 64, F16, None, 1),
    (5, 3, "int32", None, 6),
    (300, 2, F16, None, 2),
    (40, 33, "int16", (64, 8), 3),
    (100, 40, F32, (96, 24), 2),
]


@pytest.mark.parametrize("rows, cols, dtype, tile, workers", TRANSPOSED)
def test_cpy_transposed(rows, cols, dtype, tile, workers):
    kernel = cpy.make_transposed(rows, cols, dtype=dtype, tile=tile, workers=workers)
    data = cpy.inputs(rows, cols, dtype=dtype, transposed=True)
    assert_clean(kernel.check(data, cpy.transposed_reference, rtol=0, atol=0))


def test_cpy_transposed_tiles_follow_llama_cpp():
    # htp_copy_transpose_layout_build: 64 KiB, at most 256 rows, whole vectors.
    assert cpy.tile_shape(4096, 4096) == (256, 64)
    assert cpy.tile_shape(4096, 4096, F16) == (256, 128)
    assert cpy.tile_shape(40, 5000) == (64, 256)
    assert cpy.tile_shape(50, 2000, F16) == (64, 256)  # 16-bit offsets: 256 columns at most
    assert cpy.tile_shape(10000, 8) == (2048, 8)  # few columns: all of them, many rows
    assert cpy.tile_shape(5, 3) == (32, 3)
    # The staged tile's rows are one element more than its width apart; the offsets of
    # a gather are that pitch in bytes, and its limit the last row a short tile has.
    script = cpy.make_transposed(70, 100).func.script()
    assert "staged = " + VTCM_F32.format("2, 96, 129") in script
    assert "turned = " + VTCM_F32.format("2, 128, 96") in script
    assert "T.Shuffle([T.int32(0), T.int32(516), T.int32(1032)," in script
    assert "- 1) * 129 + 1) * 4 - 1, down)" in script
    with pytest.raises(ValueError, match="whole vectors of source rows"):
        cpy.make_transposed(64, 64, tile=(48, 16))
    with pytest.raises(ValueError, match="at most 256 columns"):
        cpy.make_transposed(64, 600, dtype=F16, tile=(64, 300))
    with pytest.raises(ValueError, match="a transposing copy moves"):
        cpy.make_transposed(8, 8, dtype="int8")


def test_cpy_transposed_without_the_release_is_a_race(monkeypatch):
    # Gathers run in the background.  Without hvx_gather_sync (scatter_release) the DMA
    # job that takes the tile out may read it half written, and the one that refills
    # the staged tile may overwrite what the gathers have yet to read.
    monkeypatch.setattr(hxl.hexagon, "scatter_release", lambda ptr: None)
    kernel = cpy.make_transposed(70, 100, tile=(32, 16))
    monkeypatch.undo()
    data = cpy.inputs(70, 100, transposed=True)
    report = kernel.check(data, cpy.transposed_reference, rtol=0, atol=0)
    races = {(f.kind, f.message.split()[0]) for f in report.findings}
    assert races == {
        ("scatter_unreleased", "64"),
        ("write_read", "turned"),
        ("read_write", "staged"),
    }, report.format()


CONCAT = [
    ((4, 6), (3, 6), 0, F32, None),
    ((4, 6), (4, 9), 1, F16, None),
    ((7, 5), (7, 1), 1, "int32", 3),
    ((1, 5), (9, 5), 0, F32, 2),
]


@pytest.mark.parametrize("a_shape, b_shape, axis, dtype, block", CONCAT)
def test_concat(a_shape, b_shape, axis, dtype, block):
    options = {} if block is None else {"block": block}
    kernel = concat.make_kernel(a_shape, b_shape, axis, dtype=dtype, **options)
    assert kernel.workers == 1 and kernel.session.vtcm_bytes() == 0
    data = concat.inputs(a_shape, b_shape, axis, dtype=dtype)
    assert_clean(kernel.check(data, concat.reference, rtol=0, atol=0))


def test_concat_is_one_descriptor_per_side():
    script = concat.make_kernel((4, 6), (4, 9), 1).func.script()
    pushes = re.findall(r"T\.hexagon\.dma_push\((.*)\)\n", script)
    assert len(pushes) == 2, script
    # B goes to columns 6.. of every row of Y: rows of 9 elements, 15 elements apart.
    assert re.fullmatch(
        r"T\.address_of\(Y\[.*, 6\]\), T\.address_of\(B\[.*, 0\]\), 60, 36, 36, .*", pushes[1]
    ), pushes[1]
    assert "T.hvx." not in script and "dma_pop" not in script
    with pytest.raises(ValueError, match="agree in the other one"):
        concat.make_kernel((4, 6), (3, 7), 0)
    with pytest.raises(ValueError, match="the axis is 0 or 1"):
        concat.make_kernel((4, 6), (4, 6), 2)


# -- fill, roll, pad, repeat, set_rows -------------------------------------------------


# A tile of one vector, rows wider than a 16 KiB tile (f32: pieces of a row), one worker.
@pytest.mark.parametrize("dtype", [F32, F16])
@pytest.mark.parametrize(
    "rows, cols, workers", [(10, 7, 6), (3, 300, 6), (40, 33, 1), (2, 5000, 6)]
)
def test_fill(dtype, rows, cols, workers):
    kernel = fill.make_kernel(rows, cols, -2.5, dtype=dtype, workers=workers)
    script = kernel.func.script()
    # One splat per worker; after that the DMA engine does the work.
    assert script.count("T.hvx.") == 1 and "dma_pop" not in script
    ref = functools.partial(fill.reference, value=-2.5)
    assert_clean(kernel.check(fill.inputs(rows, cols, dtype=dtype), ref, rtol=0, atol=0))


def test_fill_tiles_follow_llama_cpp():
    # htp_kparams_solve_fill: a worker's share of the tensor in whole vectors, at most 16 KiB.
    assert fill.tile_elems(10, 7) == 32  # 2 rows of 28 bytes: one vector
    assert fill.tile_elems(6, 100, workers=1) == 608  # 2400 bytes round up to 2432
    assert fill.tile_elems(600, 64) == 4096 and fill.tile_elems(600, 128, F16) == 8192
    kernel = fill.make_kernel(3, 40, 1.0)
    assert kernel.workers == 3  # no more workers than rows
    assert "tile = " + VTCM_F32.format("64,") in kernel.func.script()
    assert "T.hvx.Vh_vsplat_R(" in fill.make_kernel(3, 40, 1.0, dtype=F16).func.script()
    with pytest.raises(ValueError, match="fill writes"):
        fill.make_kernel(3, 40, 1.0, dtype="int32")


# Both axes, one axis, no shift (one copy), shifts past the size and negative ones.
ROLLS = [
    ((10, 7), (3, -2), 4),
    ((10, 7), (0, 0), 1),
    ((10, 7), (-13, 9), 4),
    ((1, 300), (0, 5), 2),
    ((6, 1), (2, 0), 2),
    ((10, 7), (20, 3), 2),
]


@pytest.mark.parametrize("dtype", [F32, F16, "int8"])
@pytest.mark.parametrize("shape, shift, windows", ROLLS)
def test_roll(dtype, shape, shift, windows):
    kernel = roll.make_kernel(*shape, shift, dtype=dtype)
    script = kernel.func.script()
    # llama.cpp's roll_dma_contiguous: a descriptor per window, DDR to DDR, one thread.
    assert kernel.workers == 1 and kernel.session.vtcm_bytes() == 0
    assert script.count("T.hexagon.dma_push(") == windows and "T.hvx." not in script
    ref = functools.partial(roll.reference, shift=shift)
    assert_clean(kernel.check(roll.inputs(*shape, dtype=dtype), ref, rtol=0, atol=0))


def test_roll_of_many_rows_goes_in_blocks():
    kernel = roll.make_kernel(10, 7, (3, 2), block=2)
    # Four windows of 3, 3, 7 and 7 rows, two rows to a descriptor.
    loops = re.findall(r"for t(?:_\d+)? in range\((\d+)\)", kernel.func.script())
    assert loops == ["2", "2", "4", "4"]
    ref = functools.partial(roll.reference, shift=(3, 2))
    assert_clean(kernel.check(roll.inputs(10, 7), ref, rtol=0, atol=0))


# A border on every side, on one side, none, around rows wider than the zeros tile.
PADS = [
    ((10, 7), ((2, 1), (3, 4)), 4),
    ((10, 7), ((0, 0), (0, 5)), 1),
    ((10, 7), ((3, 0), (0, 0)), 1),
    ((5, 6), ((0, 0), (0, 0)), 0),
    ((4, 5000), ((1, 1), (2, 2)), 4),
]


@pytest.mark.parametrize("dtype", [F32, F16])
@pytest.mark.parametrize("shape, pads, borders", PADS)
def test_pad_with_zeros(dtype, shape, pads, borders):
    kernel = pad.make_kernel(*shape, pads, dtype=dtype)
    script = kernel.func.script()
    assert kernel.workers == 1 and len(pad.border(*shape, pads)) == borders
    # X is one copy into the interior window; the border is DMA from a tile of zeros.
    assert script.count("T.hexagon.dma_push(") == 1 + borders and "dma_pop" not in script
    assert script.count("T.hvx.") == (1 if borders else 0)  # V_vzero for the tile
    assert kernel.session.vtcm_bytes() <= 16 * 1024 + 128
    ref = functools.partial(pad.reference, pads=pads)
    assert_clean(kernel.check(pad.inputs(*shape, pads, dtype=dtype), ref, rtol=0, atol=0))


def test_pad_zeros_tile_holds_the_largest_border_window():
    def zeros(shape, pads, dtype=F32):
        script = pad.make_kernel(*shape, pads, dtype=dtype).func.script()
        return int(re.search(r"zeros = .*T\.Tensor\(\((\d+),\)", script).group(1))

    assert zeros((10, 7), ((2, 1), (3, 4))) == 64  # 10 rows x 4 columns = 160 B -> 256 B
    assert zeros((10, 7), ((0, 0), (0, 1))) == 32
    assert zeros((4, 5000), ((1, 1), (2, 2))) == 4096  # 16 KiB at most
    assert zeros((4, 5000), ((1, 1), (2, 2)), F16) == 5056  # a row of 5004 fits


def test_pad_border_window_left_out_is_caught(monkeypatch):
    # Y arrives holding other data: a border that is not written shows it.
    shape, pads = (10, 7), ((2, 1), (3, 4))
    border = pad.border
    monkeypatch.setattr(pad, "border", lambda *args: border(*args)[:-1])
    kernel = pad.make_kernel(*shape, pads)
    monkeypatch.undo()
    ref = functools.partial(pad.reference, pads=pads)
    report = kernel.check(pad.inputs(*shape, pads), ref, rtol=0, atol=0)
    assert [f.kind for f in report.findings] == ["mismatch"], report.format()


# The same borders, and one wider than the tensor (the source wraps more than once).
CIRCULAR = [*[(shape, pads) for shape, pads, _ in PADS[:4]], ((3, 4), ((7, 2), (5, 9)))]


@pytest.mark.parametrize("dtype", [F32, "int8"])
@pytest.mark.parametrize("shape, pads", CIRCULAR)
def test_pad_circular(dtype, shape, pads):
    kernel = pad.make_kernel(*shape, pads, mode="circular", dtype=dtype)
    script = kernel.func.script()
    assert kernel.workers == 1 and kernel.session.vtcm_bytes() == 0 and "T.hvx." not in script
    ref = functools.partial(pad.reference, pads=pads, mode="circular")
    assert_clean(kernel.check(pad.inputs(*shape, pads, dtype=dtype), ref, rtol=0, atol=0))


def test_pad_options_are_checked():
    with pytest.raises(ValueError, match="mode must be one of"):
        pad.make_kernel(4, 4, ((1, 1), (1, 1)), mode="reflect")
    with pytest.raises(ValueError, match="pads are not negative"):
        pad.make_kernel(4, 4, ((1, -1), (1, 1)))


# A short row tiled both ways, a column and a row broadcast, both conversions, whole
# vectors (no store past the data), several rows per slot with a short last block, and
# nothing to repeat.
REPEATS = [
    (5, 7, (2, 3), F32, None, {}),
    (4, 1, (1, 200), F32, None, {}),
    (1, 37, (9, 1), F16, None, {}),
    (13, 33, (2, 4), F32, F16, {}),
    (13, 100, (3, 2), F16, F32, {"block": 2}),
    (3, 64, (2, 2), F32, None, {"workers": 1}),
    (7, 5, (1, 1), F32, None, {}),
    (11, 3, (2, 50), F16, None, {"block": 4, "workers": 2}),
]


@pytest.mark.parametrize("rows, cols, reps, dtype, out_dtype, options", REPEATS)
def test_repeat(rows, cols, reps, dtype, out_dtype, options):
    kernel = repeat.make_kernel(rows, cols, reps, dtype=dtype, out_dtype=out_dtype, **options)
    data = repeat.inputs(rows, cols, reps, dtype=dtype, out_dtype=out_dtype)
    assert_clean(kernel.check(data, repeat.reference, rtol=0, atol=0))


def test_repeat_builds_each_row_in_vtcm():
    # 7 elements, 3 times: 21 pad to 32, but the store at 14 is a whole vector.
    script = repeat.make_kernel(5, 7, (2, 3)).func.script()
    assert "y = " + VTCM_F32.format("2, 5, 64") in script
    assert len(re.findall(r"y\[t % 2, \w+, (7:39|14:46)\] = ", script)) == 2, script
    # A column of 4 broadcast to 200: 8 doubling passes, not 199 copies.
    script = repeat.make_kernel(4, 1, (1, 200)).func.script()
    assert len(re.findall(r"y\[t % 2, .*:.*\] = ", script)) == 8, script
    # By default a slot holds 32 KiB of result rows.
    script = repeat.make_kernel(600, 64, (1, 2)).func.script()
    assert "y = " + VTCM_F32.format("2, 64, 128") in script
    with pytest.raises(ValueError, match="repeat moves"):
        repeat.make_kernel(4, 4, (2, 2), dtype="int32")
    with pytest.raises(ValueError, match="reps are at least 1"):
        repeat.make_kernel(4, 4, (0, 2))


SET_ROWS_TYPES = [(F32, F32), (F16, F16), (F32, F16), (F16, F32)]


@pytest.mark.parametrize("dtype, out_dtype", SET_ROWS_TYPES)
@pytest.mark.parametrize("n_dst, n_idx, cols", [(20, 9, 70), (5, 5, 33)])
def test_set_rows(dtype, out_dtype, n_dst, n_idx, cols):
    kernel = set_rows.make_kernel(n_dst, n_idx, cols, dtype=dtype, out_dtype=out_dtype)
    script = kernel.func.script()
    assert ("T.hvx." in script) == (dtype != out_dtype)  # one type: DDR -> DDR copies only
    data = set_rows.inputs(n_dst, n_idx, cols, dtype=dtype, out_dtype=out_dtype)
    assert_clean(kernel.check(data, set_rows.reference, rtol=0, atol=0))


# Two rows of X go to row 3 of Y: rows 0 and 8 belong to different workers, rows 0
# and 1 to one worker, whose two DMA jobs are in flight together.
@pytest.mark.parametrize("idx", [[3, 0, 1, 2, 4, 5, 6, 7, 3], [3, 3, 1, 2, 4, 5, 6, 7, 8]])
@pytest.mark.parametrize("dtype, out_dtype", [(F32, F32), (F32, F16)])
def test_set_rows_twice_to_one_row_is_a_race(dtype, out_dtype, idx):
    kernel = set_rows.make_kernel(20, 9, 70, dtype=dtype, out_dtype=out_dtype)
    data = set_rows.inputs(20, 9, 70, dtype=dtype, out_dtype=out_dtype)
    data["Idx"] = np.array(idx, np.int32)
    report = kernel.check(data, set_rows.reference, rtol=0, atol=0)
    assert {f.kind for f in report.findings} == {"write_write"}, report.format()
    assert all("Y" in f.message for f in report.findings)


def test_set_rows_twice_in_turn_is_the_later_row():
    # One worker converting rows: the store of row 0 has landed long before row 8 is
    # pushed, so the two are ordered and row 8 stays, as in the reference.
    kernel = set_rows.make_kernel(20, 9, 70, out_dtype=F16, workers=1)
    data = set_rows.inputs(20, 9, 70, out_dtype=F16)
    data["Idx"] = np.array([3, 0, 1, 2, 4, 5, 6, 7, 3], np.int32)
    assert_clean(kernel.check(data, set_rows.reference, rtol=0, atol=0))


def test_set_rows_index_out_of_range_is_caught():
    kernel = set_rows.make_kernel(20, 9, 70)
    data = set_rows.inputs(20, 9, 70)
    data["Idx"][4] = 20
    report = kernel.check(data, {"Y": data["Y"]}, rtol=0, atol=0)
    assert "out_of_bounds" in {f.kind for f in report.findings}, report.format()


def test_dma_only_copies_are_proven_for_tensors_too_large_to_run():
    # 100000 rows are two descriptors, of at most 65535 rows each.  The symbolic check
    # proves every descriptor in range and in bounds without running the kernel ...
    big = ((70000, 5), (3, 4))  # a border of 70000 rows above
    for kernel in (
        cpy.make_kernel(100000, 4),
        concat.make_kernel((70000, 5), (70000, 3), 1),
        roll.make_kernel(100000, 40, (70000, -3)),
        pad.make_kernel(100000, 40, big),
        pad.make_kernel(100000, 40, big, mode="circular"),
        fill.make_kernel(100000, 40, 1.5, workers=1),
        repeat.make_kernel(50, 7, (2, 3), workers=1),
    ):
        result = harness.symcheck(kernel.func)
        assert result.report.verdict == "clean", (kernel, result.report.format())
        assert set(result.proven) == {"bounds", "vtcm", "dma"}
    # ... and finds the one of a block that is too large.
    report = harness.symcheck(cpy.make_kernel(100000, 4, block=70000).func).report
    assert [f.kind for f in report.findings] == ["dma_descriptor"], report.format()


@pytest.mark.parametrize("mode", rope.MODES)
@pytest.mark.parametrize("n_tokens, n_heads, d", [(5, 2, 64), (13, 3, 128)])
def test_rope(mode, n_tokens, n_heads, d):
    kernel = rope.make_kernel(n_tokens, n_heads, d, mode=mode)
    ref = functools.partial(rope.reference, mode=mode)
    # Positions up to 512: sincos loses ~|theta| * 2^-24 in its range reduction.
    assert_clean(kernel.check(rope.inputs(n_tokens, n_heads, d), ref, rtol=1e-4, atol=1e-4))


def test_rope_frequencies_are_constants_of_the_kernel():
    # A model's own frequencies: vector literals in the kernel, not a tensor from the host.
    freq = rope.frequencies(128, base=500.0) * np.linspace(0.5, 1.5, 64, dtype=np.float32)
    kernel = rope.make_kernel(5, 2, 128, freq=freq)
    script = kernel.func.script()
    assert [p.name for p in kernel.func.params] == ["X", "Pos", "Y"]
    assert script.count("T.let[T.float32x32] = T.Shuffle(") == 2  # 64 frequencies
    ref = functools.partial(rope.reference, mode="normal", freq=freq)
    assert_clean(kernel.check(rope.inputs(5, 2, 128), ref, rtol=1e-4, atol=1e-4))
    with pytest.raises(ValueError, match="takes 64 frequencies"):
        rope.make_kernel(5, 2, 128, freq=freq[:32])


def test_rope_with_a_shared_cache_is_a_race():
    kernel = rope.make_kernel(13, 2, 64, shared_cache=True)
    ref = functools.partial(rope.reference, mode="normal")
    report = kernel.check(rope.inputs(13, 2, 64), ref, rtol=1e-4, atol=1e-4)
    found = {f.kind for f in report.findings}
    assert found & {"write_write", "read_write", "write_read"}, report.format()
    assert all("cache" in f.message for f in report.findings if f.kind != "mismatch")


# -- they compile to Hexagon code ---------------------------------------------------

needs_llvm = pytest.mark.skipif(
    tvm_ffi.get_global_func("target.build.hexagon", allow_missing=True) is None,
    reason="need TIRx built with LLVM",
)


@pytest.fixture
def fake_hexagon_linker():
    name = "tvm.contrib.hexagon.link_shared"
    original = tvm_ffi.get_global_func(name)

    def link_shared(so_name, _objs, _extra_args=None):
        Path(so_name).write_bytes(b"")
        return 0

    tvm_ffi.register_global_func(name, link_shared, override=True)
    yield
    tvm_ffi.register_global_func(name, original, override=True)


KERNELS = {
    "rms_norm_mul": lambda: norm.make_kernel(13, 64),
    "silu": lambda: elementwise.make_unary("silu", 13, 64),
    "add_broadcast": lambda: elementwise.make_binary("add", 13, 64, broadcast=True),
    "softmax_mask": lambda: softmax.make_kernel(13, 64, mask=True),
    "matmul": lambda: matmul.make_kernel(2, 16, 64),
    "rope_normal": lambda: rope.make_kernel(13, 2, 128),
    "rope_neox": lambda: rope.make_kernel(13, 2, 128, mode="neox"),
    "get_rows_f16_f32": lambda: get_rows.make_kernel(40, 13, 64, dtype="float16", out_dtype=F32),
    "silu_f16_tail": lambda: elementwise.make_unary("silu", 13, 100, dtype=F16),
    "add_f16_tail": lambda: elementwise.make_binary("add", 13, 100, dtype=F16),
    "rms_norm_f16_f32_tail": lambda: norm.make_kernel(13, 100, dtype=F16, w_dtype=F32),
    "softmax_mask_f16_tail": lambda: softmax.make_kernel(13, 100, mask=True, mask_dtype=F16),
    "cpy_f32_f16": lambda: cpy.make_kernel(13, 100, out_dtype=F16),
    "cpy_transposed": lambda: cpy.make_transposed(70, 100),
    "repeat": lambda: repeat.make_kernel(13, 33, (2, 4)),
    "set_rows_f32_f16": lambda: set_rows.make_kernel(40, 13, 100, out_dtype=F16),
    "gelu_erf_f16_tail": lambda: elementwise.make_unary("gelu_erf", 13, 100, dtype=F16),
    "softplus": lambda: elementwise.make_unary("softplus", 13, 64),
    "tanh_scale_bias_f16": lambda: elementwise.make_unary(
        "tanh", 13, 100, dtype=F16, pre=(0.5, 0.25), post=(3.0, -1.0)
    ),
    "div_f16_broadcast": lambda: elementwise.make_binary("div", 13, 100, dtype=F16, broadcast=True),
    "swiglu_halves": lambda: glu.make_kernel("swiglu", 13, 64, halves=True),
    "swiglu_oai_f16": lambda: glu.make_kernel(
        "swiglu_oai", 13, 100, params=(1.702, 7.0), dtype=F16
    ),
    "rms_norm_mul_add_f16": lambda: norm.make_kernel(13, 100, add=True, dtype=F16),
    "rms_norm_mul_glu": lambda: norm.make_kernel(13, 100, glu="swiglu", z_dtype=F16),
    "norm": lambda: norm.make_kernel(13, 100, kind="norm", weight=None),
    "l2_norm_f16": lambda: norm.make_kernel(13, 100, kind="l2_norm", weight=None, dtype=F16),
    "tri_lower_f16": lambda: tri.make_kernel("lower", 13, 100, dtype=F16),
    "hadamard_f16": lambda: hadamard.make_kernel(13, 256, dtype=F16),
}


@needs_llvm
@pytest.mark.usefixtures("fake_hexagon_linker")
@pytest.mark.parametrize("name", sorted(KERNELS))
def test_kernel_compiles_for_sm8750(name):
    ll = KERNELS[name]().llvm_ir()
    assert "tirx_hexagon_dma_push" in ll and "tirx_hexagon_dma_pop" in ll
    assert "TVMBackendParallelLaunch" in ll
    assert "llvm.hexagon.V6." in ll


@needs_llvm
@pytest.mark.usefixtures("fake_hexagon_linker")
def test_tails_and_f16_rows_compile_to_masked_stores_and_half_arithmetic():
    ll = elementwise.make_binary("mul", 13, 100, dtype=F16).llvm_ir()
    assert "llvm.hexagon.V6.vmpy.hf.hf.128B" in ll  # 64 IEEE half lanes per instruction
    assert "llvm.hexagon.V6.vS32b.qpred.ai.128B" in ll  # the row's last vector, masked
    assert "llvm.hexagon.V6.pred.scalar2.128B" in ll  # vsetq(36 elements * 2 bytes)
    ll = norm.make_kernel(13, 100, dtype=F16, w_dtype=F32).llvm_ir()
    # f16 next to f32 rows: widen (vshuff + vmpy by 1.0) and narrow (qf32 -> hf + vdeal).
    for insn in ("vshuffh", "vmpy.sf.hf", "vconv.hf.qf32", "vdealh", "vmux"):
        assert f"llvm.hexagon.V6.{insn}.128B" in ll, insn


def insns(kernel):
    """The HVX instructions of the compiled kernel, as LLVM names them."""
    return set(re.findall(r"@llvm\.hexagon\.V6\.([\w.]+?)\.128B", kernel.llvm_ir()))


@needs_llvm
@pytest.mark.usefixtures("fake_hexagon_linker")
def test_activations_compile_to_the_instructions_their_idioms_name():
    widen, narrow = "vmpy.sf.hf", "vconv.hf.qf32"
    # Native f16: a compare and a mux, a max, an and; no conversion at all.
    assert {"vgthf", "vmux"} <= insns(unary_case("clamp", 13, 100, F16)[0])
    assert "vmax.hf" in insns(unary_case("relu", 13, 100, F16)[0])
    for op in ("clamp", "relu", "abs", "step", "neg", "sqr"):
        assert not {widen, narrow, "vgtsf"} & insns(unary_case(op, 13, 100, F16)[0]), op
    # Through f32: widened, computed, clamped to the f16 range, narrowed.
    assert {widen, narrow, "vmin.sf", "vmax.sf", "vgtsf"} <= insns(
        unary_case("exp", 13, 100, F16)[0]
    )
    assert {widen, narrow} <= insns(unary_case("sgn", 13, 100, F16)[0])
    assert "vmin.sf" not in insns(unary_case("sgn", 13, 100, F16)[0])
    # The fast sigmoid: an int -> float conversion and the exponent add, no floor.
    silu = insns(unary_case("silu", 13, 64)[0])
    assert {"vconv.sf.w", "vaslw.acc", "vgtsf", "vmux"} <= silu and "vnot" not in silu
    # A division is a multiplication with the guarded inverse.
    assert {"veqw", "vmux", "vsubw"} <= insns(elementwise.make_binary("div", 13, 64))


@needs_llvm
@pytest.mark.usefixtures("fake_hexagon_linker")
def test_tri_and_hadamard_compile_to_the_instructions_their_idioms_name():
    # tri: the count of lanes left of the edge splat and compared, then the mux.  f16
    # rows take the halfword forms and no conversion.
    assert {"lvsplatw", "vgtw", "vmux"} <= insns(tri.make_kernel("upper", 13, 100))
    half = insns(tri.make_kernel("lower", 13, 100, dtype=F16))
    assert {"lvsplath", "vgth", "vmux"} <= half
    assert not {"vgtw", "vmpy.sf.hf", "vconv.hf.qf32"} & half
    # hadamard: the levels inside a vector are W_vshuff_VVR around a qf32 add and subtract.
    fwht = insns(hadamard.make_kernel(13, 256))
    assert {"vmpy.qf32.sf", "vshuffvdd", "vadd.qf32", "vsub.qf32", "vconv.sf.qf32"} <= fwht
    assert "vmpy.sf.hf" not in fwht
    assert "vmpy.sf.hf" in insns(hadamard.make_kernel(13, 256, dtype=F16))  # f16 rows widened


@needs_llvm
@pytest.mark.usefixtures("fake_hexagon_linker")
def test_get_rows_copies_compile():
    ll = get_rows.make_kernel(40, 600, 64).llvm_ir()
    assert "tirx_hexagon_dma_push" in ll and "tirx_hexagon_dma_wait" in ll
    assert "tirx_hexagon_dma_flush" in ll and "TVMBackendParallelLaunch" in ll


@needs_llvm
@pytest.mark.usefixtures("fake_hexagon_linker")
def test_dma_only_copies_compile_without_hvx_or_a_team():
    pads = ((2, 1), (3, 4))
    for kernel in (
        cpy.make_kernel(100, 64),
        roll.make_kernel(10, 64, (3, -2)),
        pad.make_kernel(10, 64, pads, mode="circular"),
        concat.make_kernel((5, 64), (5, 32), 1),
    ):
        ll = kernel.llvm_ir()
        assert "tirx_hexagon_dma_push" in ll and "tirx_hexagon_dma_wait" in ll
        assert "llvm.hexagon.V6." not in ll and "TVMBackendParallelLaunch" not in ll
    assert len(re.findall(r"call [^@]*@tirx_hexagon_dma_push\(", ll)) == 2  # one per side
    # A fill is one splat per worker, zeros for a pad need no instruction but the stores.
    ll = fill.make_kernel(13, 100, 2.5).llvm_ir()
    assert "TVMBackendParallelLaunch" in ll and "tirx_hexagon_dma_pop" not in ll
    ll = pad.make_kernel(10, 64, pads).llvm_ir()
    assert "TVMBackendParallelLaunch" not in ll and "zeroinitializer" in ll
    assert len(re.findall(r"call [^@]*@tirx_hexagon_dma_push\(", ll)) == 5


@needs_llvm
@pytest.mark.usefixtures("fake_hexagon_linker")
def test_repeat_compiles_to_unaligned_stores():
    # Repetition k of a 33-element unit starts at element 33 * k: vmemu, the load vmem.
    asm = repeat.make_kernel(13, 33, (2, 4)).compile().mod.imports[0].inspect_source("s")
    stores = [line for line in asm.splitlines() if "vmem" in line and "= vmem" not in line]
    loads = [line for line in asm.splitlines() if "= vmem" in line]
    assert any("vmemu(" in line for line in stores), asm
    assert loads and not any("vmemu(" in line for line in loads), asm
    # Whole vectors repeated: every repetition starts on a vector, so no vmemu at all.
    asm = repeat.make_kernel(13, 64, (2, 4)).compile().mod.imports[0].inspect_source("s")
    assert "vmemu(" not in asm


@needs_llvm
@pytest.mark.usefixtures("fake_hexagon_linker")
@pytest.mark.parametrize(
    "dtype, insn, offsets",
    [
        # A staged row is 129 elements: the lanes are 516 bytes of f32 apart ...
        (F32, "vgathermw", "<i32 0, i32 516, i32 1032, "),
        # ... and 258 of f16, whose 64 halfword lanes print as 32 words, two lanes each.
        (F16, "vgathermh", f"<i32 {258 << 16}, i32 {516 + (774 << 16)}, "),
    ],
)
def test_cpy_transposed_compiles_to_gathers(dtype, insn, offsets):
    ll = cpy.make_transposed(70, 100, dtype=dtype).llvm_ir()
    assert f"@llvm.hexagon.V6.{insn}.128B(" in ll
    assert "@tirx_hexagon_scatter_release(" in ll
    assert f"<32 x i32> {offsets}" in ll  # constant data in the call, not instructions


@needs_llvm
@pytest.mark.usefixtures("fake_hexagon_linker")
def test_hmx_matmul_compiles_with_aligned_tiles():
    ll = matmul.make_hmx_kernel(5, 128, 96).llvm_ir()
    assert "tirx_hexagon_hmx_push" in ll and "tirx_hexagon_hmx_pop" in ll
    assert "llvm.hexagon.V6." in ll
    # The team: one launch, barriers between the leader's HMX calls and the team's tiles.
    assert "TVMBackendParallelLaunch" in ll and "TVMBackendParallelBarrier" in ll
    # VTCM arena offsets of the HMX operands: tiles 2048-byte, scales 256-byte aligned.
    offsets = dict(
        re.findall(r"%(act|w|out|scales) = getelementptr inbounds[^,]*, ptr %\w+, i32 (\d+)", ll)
    )
    assert set(offsets) == {"act", "w", "out", "scales"}, offsets
    assert all(int(offsets[name]) % 2048 == 0 for name in ("act", "w", "out")), offsets
    assert int(offsets["scales"]) % 256 == 0, offsets


@needs_llvm
@pytest.mark.usefixtures("fake_hexagon_linker")
@pytest.mark.parametrize("weights", ["q4_0", "q8_0"])
def test_quantized_hmx_matmul_compiles(weights):
    ll = matmul.make_hmx_kernel(5, 128, 64, weights=weights).llvm_ir()
    assert "tirx_hexagon_hmx_push" in ll and "tirx_hexagon_hmx_pop" in ll
    # The dequantizer: widen, deal words, convert, scale.
    for insn in ("vunpackb", "vdealvdd", "vconv.hf.h", "vmpy.qf16.hf", "vconv.hf.qf16"):
        assert f"llvm.hexagon.V6.{insn}.128B" in ll, insn


@needs_llvm
@pytest.mark.usefixtures("fake_hexagon_linker")
def test_flash_attn_compiles():
    ll = flash_attn.make_kernel(40, 192, 64, scale=0.125, mask=True).llvm_ir()
    assert ll.count("tirx_hexagon_hmx_push") >= 2 and "tirx_hexagon_hmx_pop" in ll
    assert "llvm.hexagon.V6.vshuffvdd.128B" in ll  # the K transpose
    # The team: one launch, a barrier in front of each stage of a KV block.
    assert "TVMBackendParallelLaunch" in ll and "TVMBackendParallelBarrier" in ll
    names = "q_tiles|k_tiles|v_tiles|s_tiles|p_tiles|pv_tiles|qk_scales|pv_scales"
    gep = rf"%({names}) = getelementptr inbounds[^,]*, ptr %\w+, i32 (\d+)"
    offsets = dict(re.findall(gep, ll))
    tiles = [name for name in offsets if name.endswith("_tiles")]
    assert len(tiles) >= 4, offsets
    assert all(int(offsets[name]) % 2048 == 0 for name in tiles), offsets
    assert all(int(offsets[name]) % 256 == 0 for name in offsets), offsets


if __name__ == "__main__":
    tvm_tirx.testing.main()
