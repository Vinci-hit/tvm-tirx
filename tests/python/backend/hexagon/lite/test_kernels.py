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
from tvm_tirx.backend.hexagon import harness, quant
from tvm_tirx.backend.hexagon.kernels import (
    concat,
    cpy,
    cumsum,
    elementwise,
    fill,
    flash_attn,
    get_rows,
    glu,
    hadamard,
    matmul,
    norm,
    pad,
    reduce,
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


# Rows in column chunks shared by the team: shares of 2, 1 and 0 chunks plus the
# columns past the chunks (1000 = 7 x 128 + 104); whole chunks only; one thread
# with an f16 mask; the causal mask leaves whole chunks masked; a row narrower
# than the chunk.
@pytest.mark.parametrize(
    "rows, cols, chunk, mask_dtype, workers",
    [
        (3, 1000, 128, F32, 6),
        (2, 512, 64, None, 6),
        (5, 300, 64, F16, 1),
        (4, 4096, 256, F16, 6),
        (2, 100, 128, None, 6),
    ],
)
def test_softmax_in_column_chunks(rows, cols, chunk, mask_dtype, workers):
    mask = mask_dtype is not None
    options = dict(mask=mask, mask_dtype=mask_dtype or F32, chunk=chunk, workers=workers)
    kernel = softmax.make_kernel(rows, cols, scale=0.5, **options)
    assert kernel.session.vtcm_bytes() == softmax.layout(rows, cols, **options).vtcm
    data = softmax.inputs(rows, cols, mask=mask, mask_dtype=mask_dtype or F32)
    ref = functools.partial(softmax.reference, scale=0.5)
    assert_clean(kernel.check(data, ref, rtol=1e-4, atol=1e-6))


def test_softmax_layout_fits_the_budget():
    # Whole rows while two (then one) per slot fit, chunks past that: llama.cpp's
    # widest perf rows take 0.75 MiB.
    assert softmax.layout(16, 32768).block == 2
    assert softmax.layout(16, 65536).block == 1
    for cols in (131072, 524288):
        plan = softmax.layout(16, cols, mask=True, mask_dtype=F16)
        assert plan.chunk == softmax.CHUNK and plan.vtcm < 2**20, plan
    # A small budget sends 2 x 600 columns to chunks; the kernel is still exact.
    plan = softmax.layout(2, 600, budget=40 * 1024)
    assert plan.chunk is not None, plan
    kernel = softmax.make_kernel(2, 600, budget=40 * 1024, chunk=128)
    ref = functools.partial(softmax.reference, scale=1.0)
    assert_clean(kernel.check(softmax.inputs(2, 600), ref, rtol=1e-4, atol=1e-6))
    with pytest.raises(ValueError, match="not both"):
        softmax.layout(2, 600, block=1, chunk=128)


@pytest.mark.parametrize("m, n, k", [(1, 48, 64), (2, 16, 32), (4, 40, 96)])
def test_matmul(m, n, k):
    kernel = matmul.make_kernel(m, n, k)
    assert_clean(kernel.check(matmul.inputs(m, n, k), matmul.reference, rtol=1e-4, atol=1e-4))


# The activations in blocks of rows, all of the weights under each block: whole blocks
# and a short last one, whole blocks only, one row per block; a weight block that is
# not the default; the team of six and one thread.
@pytest.mark.parametrize(
    "m, n, k, m_block, nb, workers",
    [
        (5, 16, 64, 2, None, 6),
        (4, 40, 96, 2, None, 6),
        (3, 16, 32, 1, 4, 6),
        (7, 24, 64, 3, 2, 1),
    ],
)
def test_matmul_in_activation_blocks(m, n, k, m_block, nb, workers):
    kernel = matmul.make_kernel(m, n, k, m_block=m_block, nb=nb, workers=workers)
    plan = matmul.layout(m, n, k, m_block=m_block, nb=nb, workers=workers)
    assert plan.blocks == -(-m // m_block) and plan.vtcm == kernel.session.vtcm_bytes()
    assert_clean(kernel.check(matmul.inputs(m, n, k), matmul.reference, rtol=1e-4, atol=1e-4))


def test_matmul_layout_fits_the_budget():
    # One block while everything fits: the widest weight block that divides n.
    assert matmul.layout(4, 40, 96) == matmul.Layout(4, 8, 1, matmul.layout(4, 40, 96).vtcm)
    assert matmul.layout(4, 36, 96).nb == 4 and matmul.layout(4, 35, 96).nb == 1
    # 512 tokens of k = 14336 are 28 MiB of activations: blocks of rows, and one weight
    # row per task so that the blocks are few.
    plan = matmul.layout(512, 4096, 14336)
    assert (plan.m_block, plan.nb, plan.blocks) == (128, 1, 4)
    assert plan.vtcm <= hxl.vtcm_budget()
    # The resident bytes do not grow with the tokens.
    assert matmul.layout(4096, 4096, 14336).vtcm <= hxl.vtcm_budget()
    # A smaller budget is more blocks, and the layout is what the kernel allocates.
    small = matmul.layout(9, 16, 64, budget=12 * 1024)
    assert small.blocks > 1 and small.vtcm <= 12 * 1024
    kernel = matmul.make_kernel(9, 16, 64, budget=12 * 1024)
    assert kernel.session.vtcm_bytes() == small.vtcm
    assert_clean(kernel.check(matmul.inputs(9, 16, 64), matmul.reference, rtol=1e-4, atol=1e-4))
    with pytest.raises(ValueError, match="multiple of the weight block"):
        matmul.make_kernel(4, 40, 96, nb=16)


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


# The activations in blocks of row tiles, all of the weights under each block.  Whole
# blocks and a short last one whose tile is padded (70 = 32 + 32 + 6); whole blocks
# only, with activation slices of two dot tiles and one left over; a last block of
# two tiles, the second padded (100 = 64 + 36); quantized weights; one thread.
@pytest.mark.parametrize(
    "m, n, k, weights, options",
    [
        (70, 128, 64, "f16", dict(m_block=32)),
        (64, 64, 96, "f16", dict(m_block=32, act_cols=64)),
        (100, 64, 64, "f16", dict(m_block=64, nc=1)),
        (70, 128, 64, "q4_0", dict(m_block=32)),
        (40, 64, 64, "q8_0", dict(m_block=32, workers=1)),
    ],
)
def test_matmul_hmx_in_activation_blocks(m, n, k, weights, options):
    kernel = matmul.make_hmx_kernel(m, n, k, weights=weights, **options)
    layout_options = {name: value for name, value in options.items() if name != "workers"}
    plan = matmul.hmx_layout(m, n, k, weights=weights, **layout_options)
    assert plan.blocks == -(-m // options["m_block"])
    assert plan.vtcm == kernel.session.vtcm_bytes()
    data = matmul.hmx_inputs(m, n, k, weights=weights)
    ref = functools.partial(matmul.hmx_reference, weights=weights)
    assert_clean(kernel.check(data, ref, rtol=2e-3, atol=1e-3))


def test_matmul_hmx_layout_fits_the_budget():
    budget = hxl.vtcm_budget()
    # Decode: one block, two column tiles per job, for every weight format.
    for weights in matmul.WEIGHTS:
        plan = matmul.hmx_layout(1, 4096, 14336, weights=weights)
        assert (plan.m_tiles, plan.nc, plan.blocks) == (1, 2, 1), weights
        assert plan.vtcm <= budget, weights
    # Prefill, 512 tokens: four blocks of four row tiles; one column tile per job
    # leaves the room for them (two would make it eight blocks or more).
    for weights in matmul.WEIGHTS:
        plan = matmul.hmx_layout(512, 4096, 14336, weights=weights)
        assert (plan.m_tiles, plan.nc, plan.blocks) == (4, 1, 4), weights
        assert plan.vtcm <= budget, weights
        assert matmul.hmx_layout(512, 4096, 14336, weights=weights, nc=2).blocks >= 8
    # The resident bytes do not grow with the tokens.
    assert matmul.hmx_layout(4096, 4096, 14336, weights="q8_0").vtcm <= budget
    # A smaller budget is more blocks; the solver's choice runs.
    m, n, k = 100, 128, 128
    small = matmul.hmx_layout(m, n, k, budget=96 * 1024)
    assert small.blocks > 1 and small.vtcm <= 96 * 1024
    kernel = matmul.make_hmx_kernel(m, n, k, budget=96 * 1024)
    assert kernel.session.vtcm_bytes() == small.vtcm
    assert_clean(
        kernel.check(matmul.hmx_inputs(m, n, k), matmul.hmx_reference, rtol=2e-3, atol=1e-3)
    )


# k that ends inside a tile: the weights padded with zero columns on the host, the
# last activation tile with zeros past k (alone, after whole slices, in a block loop).
@pytest.mark.parametrize(
    "m, n, k, options",
    [
        (70, 64, 16, {}),
        (40, 128, 48, {}),
        (100, 64, 80, {"m_block": 64, "act_cols": 32}),
        (33, 64, 48, {"workers": 1}),
    ],
)
def test_matmul_hmx_k_padded_to_whole_tiles(m, n, k, options):
    kernel = matmul.make_hmx_kernel(m, n, k, **options)
    data = matmul.hmx_inputs(m, n, k)
    assert_clean(kernel.check(data, matmul.hmx_reference, rtol=2e-3, atol=1e-3))


def test_matmul_hmx_options_are_checked():
    with pytest.raises(ValueError, match="q4_0 weights come in blocks of 32"):
        matmul.make_hmx_kernel(4, 64, 48, weights="q4_0")
    with pytest.raises(ValueError, match="n=96 must be a multiple of 64"):
        matmul.make_hmx_kernel(4, 96, 64, nc=2)
    with pytest.raises(ValueError, match="whole 32-row tiles"):
        matmul.make_hmx_kernel(70, 64, 64, m_block=48)
    with pytest.raises(ValueError, match="whole 32-column tiles"):
        matmul.make_hmx_kernel(4, 64, 64, act_cols=96)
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


# llama.cpp's repacked tensor holds the tiles back to back (576 / 1088 bytes, exactly the
# ggml tensor's bytes); only VTCM pads them to whole vectors.  The kernel once read DDR
# as rows of 640 / 1152 bytes: every tile after the first was shifted, its scales read
# from another tile's values, and the device returned NaN (2026-12-14).
@pytest.mark.parametrize(("weights", "size", "pitch"), [("q4_0", 576, 640), ("q8_0", 1088, 1152)])
def test_matmul_hmx_reads_the_tiles_as_llama_cpp_packs_them(weights, size, pitch):
    script = matmul.make_hmx_kernel(64, 64, 64, weights=weights).func.script()
    assert f"Wt: T.Tensor((4, {size}), T.uint8)" in script
    # one descriptor per chunk: rows of `size` bytes in, `pitch` apart in VTCM
    loads = re.findall(r"dma_push\(T\.address_of\(wq\[.*?\]\), T\.address_of\(Wt\[.*", script)
    assert loads and all(f", {pitch}, {size}, {size}, 4)" in load for load in loads), loads
    data = matmul.hmx_inputs(64, 64, 64, weights=weights)
    assert data["Wt"].nbytes == 64 * 64 // 32 * {"q4_0": 18, "q8_0": 34}[weights]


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


@pytest.mark.parametrize("weights", ["f16", "q4_0", "q8_0"])
def test_matmul_hmx_dynamic_m(weights):
    kernel = matmul.make_hmx_kernel(None, 128, 64, weights=weights, m_block=32, workers=6)
    ref = functools.partial(matmul.hmx_reference, weights=weights)
    for m in (1, 7, 32, 70):
        data = matmul.hmx_inputs(m, 128, 64, seed=m, weights=weights)
        assert_clean(kernel.check(data, ref, rtol=2e-3, atol=1e-3))


@pytest.mark.parametrize("weights", ["f16", "q4_0", "q8_0"])
@pytest.mark.parametrize("k_chunk", [None, 1])
def test_matmul_decode_dynamic_m(weights, k_chunk):
    kernel = matmul.make_decode_kernel(
        None, 192, 64, weights=weights, max_m=4, k_chunk=k_chunk, workers=6
    )
    ref = functools.partial(matmul.decode_reference, weights=weights)
    for m in (1, 3, 4):
        data = matmul.hmx_inputs(m, 192, 64, seed=m, weights=weights)
        # Ternary {-1, 0, +1} activations quantize without rounding error (verifies every lane).
        rng = np.random.default_rng(100 + m)
        data["X"] = rng.integers(-1, 2, size=(m, 64)).astype(np.float32)
        assert_clean(kernel.check(data, ref, rtol=1e-4, atol=1e-4))
        # Random float32 activations: matches within Q8_0 dynamic quantization tolerance.
        rand_data = matmul.hmx_inputs(m, 192, 64, seed=200 + m, weights=weights)
        if weights == "f16":
            assert_clean(kernel.check(rand_data, ref, rtol=1e-3, atol=1e-3))
        else:
            assert_clean(kernel.check(rand_data, ref, rtol=5e-2, atol=0.04 * np.sqrt(64)))


def test_matmul_decode_layout_fits_sm8750_budget():
    budget = hxl.vtcm_budget()
    for weights in matmul.WEIGHTS:
        for n, k in ((4096, 4096), (4096, 14336), (14336, 4096)):
            plan = matmul.decode_layout(None, n, k, weights=weights, max_m=4)
            assert plan.vtcm <= budget and plan.n_prefetch >= 2, (weights, n, k, plan)
    # q4_0 and q8_0 stream an entire column tile of k=14336 in one packed DMA chunk.
    assert matmul.decode_layout(None, 4096, 14336, weights="q4_0").k_blocks == 1
    assert matmul.decode_layout(None, 4096, 14336, weights="q8_0").k_blocks == 1
    # k=4096 uses deep prefetch rings (16 for q4_0, 8 for q8_0, 4 for f16).
    assert matmul.decode_layout(None, 4096, 4096, weights="q4_0").n_prefetch >= 8
    assert matmul.decode_layout(None, 4096, 4096, weights="q8_0").n_prefetch >= 4
    assert matmul.decode_layout(None, 4096, 4096, weights="f16").n_prefetch >= 4


@pytest.mark.parametrize("weights", ["q4_0", "q8_0"])
@pytest.mark.parametrize(
    "m, n, k, nc, m_block, act_rows, workers",
    [
        (64, 128, 64, 2, None, None, 6),
        (7, 96, 64, 3, None, 16, 6),
        (70, 64, 64, 1, 64, 16, 6),
        (16, 128, 64, 2, None, 8, 1),
    ],
)
def test_matmul_w8a8_static_shapes(weights, m, n, k, nc, m_block, act_rows, workers):
    kernel = matmul.make_w8a8_kernel(
        m, n, k, weights=weights, nc=nc, m_block=m_block, act_rows=act_rows, workers=workers
    )
    plan = matmul.w8a8_layout(m, n, k, weights=weights, nc=nc, m_block=m_block, act_rows=act_rows)
    assert kernel.session.vtcm_bytes() == plan.vtcm
    data = matmul.hmx_inputs(m, n, k, seed=m + n, weights=weights)
    ref = functools.partial(matmul.hmx_reference, weights=weights)
    assert_clean(kernel.check(data, ref, rtol=5e-2, atol=0.08 * np.sqrt(k)))


@pytest.mark.parametrize("weights", ["q4_0", "q8_0"])
def test_matmul_w8a8_dynamic_m(weights):
    kernel = matmul.make_w8a8_kernel(
        None, 128, 64, weights=weights, nc=2, m_block=64, act_rows=16, workers=6
    )
    ref = functools.partial(matmul.hmx_reference, weights=weights)
    for m in (1, 7, 64, 70):
        data = matmul.hmx_inputs(m, 128, 64, seed=300 + m, weights=weights)
        assert_clean(kernel.check(data, ref, rtol=5e-2, atol=0.08 * np.sqrt(64)))


@pytest.mark.parametrize("weights", ["q4_0", "q8_0"])
def test_matmul_w8a8_multi_k_group(weights):
    # k=2112 = 66 K-tiles -> 2 groups (specialized 2-group epilogue: 64 + 2 tiles).
    kernel = matmul.make_w8a8_kernel(8, 64, 2112, weights=weights, nc=2, act_rows=8, workers=6)
    data = matmul.hmx_inputs(8, 64, 2112, seed=41, weights=weights)
    ref = functools.partial(matmul.hmx_reference, weights=weights)
    assert_clean(kernel.check(data, ref, rtol=5e-2, atol=0.08 * np.sqrt(2112)))


def test_matmul_w8a8_three_k_groups():
    # k=4128 = 129 K-tiles -> 3 groups (general multi-group loop: 64 + 64 + 1 tiles).
    kernel = matmul.make_w8a8_kernel(4, 64, 4128, weights="q4_0", nc=2, act_rows=8, workers=6)
    data = matmul.hmx_inputs(4, 64, 4128, seed=43, weights="q4_0")
    ref = functools.partial(matmul.hmx_reference, weights="q4_0")
    assert_clean(kernel.check(data, ref, rtol=5e-2, atol=0.08 * np.sqrt(4128)))


@pytest.mark.parametrize("weights", ["q4_0", "q8_0"])
def test_matmul_w8a8_non_divisor_nc_tail(weights):
    # n=256 (8 col tiles) with nc=6 -> 6-tile full chunk + 2-tile even tail chunk.
    kernel = matmul.make_w8a8_kernel(
        None, 256, 64, weights=weights, nc=6, m_block=64, act_rows=24, workers=6
    )
    ref = functools.partial(matmul.hmx_reference, weights=weights)
    for m in (1, 7, 64):
        data = matmul.hmx_inputs(m, 256, 64, seed=400 + m, weights=weights)
        assert_clean(kernel.check(data, ref, rtol=5e-2, atol=0.08 * np.sqrt(64)))


@pytest.mark.parametrize("weights", ["q4_0", "q8_0"])
def test_matmul_w8a8_split_rescale_and_reused_act_staging(weights):
    # n=192 (nc=3, 2 chunks, 1 group) -> w_i8_tiles=192 enables reused w_i8 staging AND
    # rem_units=3 splits each 64-tile superblock across 2 workers (32 + 32 tiles) across
    # multiple stream chunks; m=66 also exercises 2 activation blocks reusing w_i8.
    # Also cover paired even nc=2 (n=128, 2 chunks, rem_units=2 -> 3-way split 21+21+22).
    k3 = matmul.make_w8a8_kernel(None, 192, 2048, weights=weights, nc=3, m_block=64, workers=6)
    p3 = matmul.w8a8_layout(None, 192, 2048, weights=weights, nc=3, m_block=64, workers=6)
    assert k3.session.vtcm_bytes() == p3.vtcm
    ref = functools.partial(matmul.hmx_reference, weights=weights)
    for m in (3, 66) if weights == "q4_0" else (3,):
        data = matmul.hmx_inputs(m, 192, 2048, seed=500 + m, weights=weights)
        assert_clean(k3.check(data, ref, rtol=5e-2, atol=0.08 * np.sqrt(2048)))

    k2 = matmul.make_w8a8_kernel(4, 128, 2048, weights=weights, nc=2, m_block=64, workers=6)
    p2 = matmul.w8a8_layout(4, 128, 2048, weights=weights, nc=2, m_block=64, workers=6)
    assert k2.session.vtcm_bytes() == p2.vtcm
    data2 = matmul.hmx_inputs(4, 128, 2048, seed=520, weights=weights)
    assert_clean(k2.check(data2, ref, rtol=5e-2, atol=0.08 * np.sqrt(2048)))


def test_matmul_w8a8_reused_staging_multi_k_chunks():
    # k=6144 (n_groups=3), nc=2 -> w_i8_tiles=384 fits x_k_groups=2 -> 2 K-chunks (2 + 1 groups)
    # and rem_units=6%6=0 (whole superblocks); exercises unequal K-chunk staging with partial quad.
    kernel = matmul.make_w8a8_kernel(None, 64, 6144, weights="q4_0", nc=2, m_block=64, workers=6)
    plan = matmul.w8a8_layout(None, 64, 6144, weights="q4_0", nc=2, m_block=64, workers=6)
    assert kernel.session.vtcm_bytes() == plan.vtcm
    ref = functools.partial(matmul.hmx_reference, weights="q4_0")
    data = matmul.hmx_inputs(5, 64, 6144, seed=530, weights="q4_0")
    assert_clean(kernel.check(data, ref, rtol=5e-2, atol=0.08 * np.sqrt(6144)))


def test_matmul_w8a8_with_one_rescale_buffer_is_a_race():
    kernel = matmul.make_w8a8_kernel(8, 128, 64, weights="q4_0", nc=2, w_i8_stages=1, workers=6)
    data = matmul.hmx_inputs(8, 128, 64, weights="q4_0")
    ref = functools.partial(matmul.hmx_reference, weights="q4_0")
    report = kernel.check(data, ref, rtol=5e-2, atol=0.08 * np.sqrt(64))
    found = {f.kind for f in report.findings}
    assert "read_write" in found and "mismatch" not in found, report.format()
    assert all("w_i8" in f.message for f in report.findings), report.format()


def test_matmul_w8a8_layout_fits_sm8750_budget():
    budget = hxl.vtcm_budget()
    for weights in ("q4_0", "q8_0"):
        for n, k in ((4096, 14336), (14336, 4096), (4096, 4096), (4096, 2048)):
            plan = matmul.w8a8_layout(None, n, k, weights=weights, max_m=512)
            assert plan.vtcm <= budget, (weights, n, k, plan)
            assert plan.nc >= 2 and plan.nc % 2 == 0, (weights, n, k, plan)
    # 512x4096x14336: 2 passes (256 rows/block) with double-buffered w_i8 activation staging.
    p_q4 = matmul.w8a8_layout(None, 4096, 14336, weights="q4_0", max_m=512)
    p_q8 = matmul.w8a8_layout(None, 4096, 14336, weights="q8_0", max_m=512)
    assert (p_q4.m_tiles_64, p_q4.blocks, p_q4.nc, p_q4.x_stages) == (4, 2, 2, 2), p_q4
    assert (p_q8.m_tiles_64, p_q8.blocks, p_q8.nc, p_q8.x_stages) == (4, 2, 2, 2), p_q8
    # k=4096 fits all 512 tokens in a single pass with nc=6 (12 superblocks = 2/worker).
    p_4k = matmul.w8a8_layout(None, 4096, 4096, weights="q4_0", max_m=512)
    assert (p_4k.m_tiles_64, p_4k.blocks, p_4k.nc) == (8, 1, 6), p_4k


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


def test_flash_attn_kv_blocks_are_multiples_of_64():
    with pytest.raises(ValueError, match="multiple of 64"):
        flash_attn.make_kernel(8, 128, 64, scale=0.125, bc=96)


# Keys that fill no whole KV block (tails of 8, 40 and 44 keys, only a short block)
# and head sizes padded to 64 (72, 40, 80), with query blocks and one thread.
@pytest.mark.parametrize(
    "nq, nkv, d, mask, options",
    [
        (40, 200, 64, True, {}),
        (40, 232, 64, True, {}),
        (8, 50, 64, False, {}),
        (33, 230, 72, True, {}),
        (20, 192, 40, False, {}),
        (70, 300, 80, True, {"m_block": 32}),
        (16, 130, 80, True, {"workers": 1}),
    ],
)
def test_flash_attn_any_head_size_and_keys(nq, nkv, d, mask, options):
    scale = 1 / np.sqrt(d)
    kernel = flash_attn.make_kernel(nq, nkv, d, scale=scale, mask=mask, **options)
    plan = flash_attn.layout(nq, nkv, d, mask=mask, m_block=options.get("m_block"))
    assert kernel.session.vtcm_bytes() == plan.vtcm
    ref = functools.partial(flash_attn.reference, scale=scale)
    data = flash_attn.inputs(nq, nkv, d, mask=mask)
    assert_clean(kernel.check(data, ref, rtol=1e-2, atol=2e-3))


# Query blocks: whole blocks in a run-time loop and a short last block with padding
# rows (70 = 2 x 32 + 6, 100 = 64 + 36), whole blocks only (64, 96), d = 128, one thread.
@pytest.mark.parametrize(
    "nq, nkv, d, mask, m_block, workers",
    [
        (70, 192, 64, True, 32, 6),
        (96, 192, 64, True, 32, 6),
        (64, 128, 128, False, 32, 6),
        (100, 256, 64, True, 64, 1),
    ],
)
def test_flash_attn_in_query_blocks(nq, nkv, d, mask, m_block, workers):
    scale = 1 / np.sqrt(d)
    kernel = flash_attn.make_kernel(
        nq, nkv, d, scale=scale, mask=mask, m_block=m_block, workers=workers
    )
    plan = flash_attn.layout(nq, nkv, d, mask=mask, m_block=m_block)
    assert plan.blocks == -(-nq // m_block) and kernel.session.vtcm_bytes() == plan.vtcm
    ref = functools.partial(flash_attn.reference, scale=scale)
    assert_clean(kernel.check(flash_attn.inputs(nq, nkv, d, mask=mask), ref, rtol=1e-2, atol=2e-3))


# K and V stored as a KV cache (q8_0 / q4_0 blocks, bf16, f8_e4m3) behind a fourth
# stage that converts them; K and V of different head sizes (MLA-like); with a short
# last block, a padded head size, query blocks and one thread.
@pytest.mark.parametrize(
    "nq, nkv, d, dv, kv_type, options",
    [
        (40, 192, 64, None, "q8_0", {}),
        (40, 200, 64, None, "q4_0", {}),
        (33, 192, 96, None, "q8_0", {}),
        (20, 256, 128, None, "bf16", {}),
        (20, 230, 64, None, "f8_e4m3", {}),
        (16, 192, 96, 64, "f16", {}),
        (70, 192, 64, 128, "q8_0", {"m_block": 32}),
        (16, 130, 64, None, "q4_0", {"workers": 1}),
    ],
)
def test_flash_attn_kv_cache_types_and_head_sizes(nq, nkv, d, dv, kv_type, options):
    scale = 1 / np.sqrt(d)
    kernel = flash_attn.make_kernel(
        nq, nkv, d, dv=dv, scale=scale, mask=True, kv_type=kv_type, **options
    )
    plan = flash_attn.layout(
        nq, nkv, d, dv=dv, mask=True, kv_type=kv_type, m_block=options.get("m_block")
    )
    assert kernel.session.vtcm_bytes() == plan.vtcm
    data = flash_attn.inputs(nq, nkv, d, dv=dv, mask=True, kv_type=kv_type)
    ref = functools.partial(flash_attn.reference, scale=scale, kv_type=kv_type)
    assert_clean(kernel.check(data, ref, rtol=1e-2, atol=2e-3))


def test_flash_attn_kv_types_are_checked():
    with pytest.raises(ValueError, match="unknown K/V type"):
        flash_attn.make_kernel(8, 128, 64, scale=0.125, kv_type="q5_0")
    with pytest.raises(ValueError, match="blocks of 32"):
        flash_attn.make_kernel(8, 128, 72, scale=0.125, kv_type="q8_0")


def test_flash_attn_layout_fits_the_budget():
    budget = hxl.vtcm_budget()
    # llama.cpp's prefill head (4096 queries, hs = 512) in four blocks of 32 row
    # tiles; decode and 512 queries in one.
    assert flash_attn.layout(4096, 4096, 512, mask=True).m_tiles == 32
    assert flash_attn.layout(4096, 4096, 512, mask=True).blocks == 4
    assert flash_attn.layout(512, 4096, 512, mask=True).blocks == 1
    assert flash_attn.layout(1, 65536, 512, mask=True).blocks == 1
    for hs in (64, 128, 256, 512):
        plan = flash_attn.layout(4096, 65536, hs, mask=True)
        assert plan.vtcm <= budget and plan.m_tiles * plan.blocks >= 128, plan
    # A budget too small for 100 queries at once: the solver splits them, evenly.
    plan = flash_attn.layout(100, 256, 64, mask=True, budget=256 * 1024)
    assert (plan.m_tiles, plan.blocks) == (2, 2) and plan.vtcm <= 256 * 1024, plan
    kernel = flash_attn.make_kernel(100, 256, 64, scale=0.125, mask=True, budget=256 * 1024)
    ref = functools.partial(flash_attn.reference, scale=0.125)
    assert_clean(
        kernel.check(flash_attn.inputs(100, 256, 64, mask=True), ref, rtol=1e-2, atol=2e-3)
    )


def test_flash_attn_options_are_checked():
    with pytest.raises(ValueError, match="whole 32-row tiles"):
        flash_attn.make_kernel(64, 128, 64, scale=0.125, m_block=48)
    with pytest.raises(ValueError, match="share 3 KV heads"):
        flash_attn.make_kernel(8, 128, 64, scale=0.125, heads=4, kv_heads=3)
    with pytest.raises(ValueError, match="mask_heads=2"):
        flash_attn.make_kernel(8, 128, 64, scale=0.125, heads=4, mask_heads=2)
    with pytest.raises(ValueError, match="unknown qkv layout"):
        flash_attn.make_kernel(8, 128, 64, scale=0.125, qkv="tokens")
    with pytest.raises(ValueError, match="fewer than the 128 keys"):
        flash_attn.make_kernel(8, 128, 64, scale=0.125, kv_head_rows=64)
    with pytest.raises(ValueError, match="head_major layout only"):
        flash_attn.make_kernel(8, 128, 64, scale=0.125, qkv="token_major", kv_head_rows=256)


# Several heads: plain multi-head (each its own KV head), GQA (the G query heads of
# a KV head stacked in one block: a decode step, positions that leave a ragged
# last tile, query blocks), a mask per head (heads one at a time), both DDR
# layouts, a quantized KV cache and one thread.
@pytest.mark.parametrize(
    "nq, nkv, d, heads, kv_heads, options",
    [
        (8, 192, 64, 3, 3, {}),
        (1, 200, 64, 8, 2, {}),
        (5, 192, 64, 4, 1, {"qkv": "token_major"}),
        (20, 130, 64, 4, 2, {"m_block": 32}),
        (12, 192, 64, 4, 2, {"mask_heads": 4}),
        (6, 192, 64, 6, 2, {"qkv": "token_major", "kv_type": "q8_0"}),
        (3, 128, 80, 2, 1, {"workers": 1, "dv": 64}),
        (20, 130, 64, 8, 2, {"kv_head_rows": 260}),
        # Whole KV blocks only (the device's prefill shapes), several query blocks.
        (100, 256, 64, 8, 2, {"kv_head_rows": 512, "m_block": 32}),
        (64, 256, 256, 12, 2, {"kv_head_rows": 512, "m_block": 32}),
    ],
)
def test_flash_attn_heads(nq, nkv, d, heads, kv_heads, options):
    scale = 1 / np.sqrt(d)
    heads_kw = dict(heads=heads, kv_heads=kv_heads)
    data_kw = {
        k: options[k]
        for k in ("mask_heads", "qkv", "kv_type", "dv", "kv_head_rows")
        if k in options
    }
    kernel = flash_attn.make_kernel(nq, nkv, d, scale=scale, mask=True, **heads_kw, **options)
    plan = flash_attn.layout(
        nq,
        nkv,
        d,
        mask=True,
        m_block=options.get("m_block"),
        **heads_kw,
        **{k: v for k, v in data_kw.items() if k not in ("qkv", "kv_head_rows")},
    )
    assert kernel.session.vtcm_bytes() == plan.vtcm
    want_group = 1 if options.get("mask_heads", 1) > 1 else heads // kv_heads
    assert plan.group == want_group
    data = flash_attn.inputs(nq, nkv, d, mask=True, **heads_kw, **data_kw)
    ref = functools.partial(
        flash_attn.reference,
        scale=scale,
        **heads_kw,
        **{k: v for k, v in data_kw.items() if k in ("qkv", "kv_type", "kv_head_rows")},
    )
    assert_clean(kernel.check(data, ref, rtol=1e-2, atol=2e-3))


@pytest.mark.parametrize("name", sorted(flash_attn.PREFILL_CASES))
def test_flash_attn_ggml_prefill_cases_read_each_kv_head_at_its_view_stride(name):
    """test-backend-ops' K / V are views (each KV head owns ``2 * kv`` rows): every K
    and V DMA of the device's prefill kernels starts at ``kv head * 2 * kv``."""
    hs, nh, g, kv, nb = flash_attn.PREFILL_CASES[name]
    kernel = flash_attn.make_ggml_kernel(hs, nh, g, kv, nb)
    script = kernel.func.script()
    assert f"K: T.Tensor(({nh * 2 * kv}, {hs}), T.float16)" in script
    assert f"Q: T.Tensor(({nh * g * nb}, {hs}), T.float32)" in script
    assert f"Out: T.Tensor(({nb}, {nh * g * hs}), T.float32)" in script
    strides = {t: set(re.findall(rf"address_of\({t}\[\w+ \* (\d+)", script)) for t in ("K", "V")}
    assert strides == {"K": {str(2 * kv)}, "V": {str(2 * kv)}}, strides
    assert kernel.session.vtcm_bytes() <= 8 * 1024 * 1024 - 128


@pytest.mark.parametrize(
    "name",
    [n for n, (hs, _, _, kv, nb, _) in flash_attn.DEVICE_LADDER.items() if hs * kv * nb <= 2**20],
)
def test_flash_attn_device_ladder_is_clean(name):
    """The small steps of the device bisection are clean here, so a step that fails
    on the phone points at what the step changes."""
    hs, nh, g, kv, nb, options = flash_attn.DEVICE_LADDER[name]
    kernel = flash_attn.make_ggml_kernel(hs, nh, g, kv, nb, **options)
    rows = 2 * kv if options.get("kv_view", True) else kv
    heads_kw = dict(heads=nh * g, kv_heads=nh, kv_head_rows=rows)
    data = flash_attn.inputs(nb, kv, hs, mask=True, **heads_kw)
    ref = functools.partial(flash_attn.reference, scale=hs**-0.5, **heads_kw)
    assert_clean(kernel.check(data, ref, rtol=1e-2, atol=2e-3))


@pytest.mark.parametrize("name", sorted(flash_attn.HARNESS_PREFILL_CASES))
def test_flash_attn_prefill_schedules_are_clean(name):
    """The device's prefill kernels cut down (``HARNESS_PREFILL_CASES``): the same
    stages, softmax regime, KV ring and query blocks, so that a change that races
    on the phone races here.  Some rows have their first two KV blocks all -inf
    (junk that the third wipes out), others their last ones."""
    hs, nh, g, kv, nb, options = flash_attn.HARNESS_PREFILL_CASES[name]
    bc, m_block = options["bc"], options["m_block"]
    heads_kw = dict(heads=nh * g, kv_heads=nh)
    plan = flash_attn.layout(nb, kv, hs, bc=bc, mask=True, m_block=m_block, **heads_kw)
    heads_kw["kv_head_rows"] = 2 * kv
    assert bc // flash_attn.TILE > flash_attn.ROW_TILES_IN_REGISTERS  # streamed rows
    assert kv // bc >= flash_attn.DEPTH and plan.blocks == 2 and nb % m_block * g % 32
    kernel = flash_attn.make_ggml_kernel(hs, nh, g, kv, nb, **options)
    data = flash_attn.inputs(nb, kv, hs, mask=True, **heads_kw)
    mask = flash_attn.ggml_mask(nb, kv, blocks=4, seed=1)
    mask[3:9, : 2 * bc] = -np.inf
    mask[36:42, kv - bc :] = -np.inf
    assert np.isfinite(mask).any(axis=1).all()
    data["Mask"] = mask
    ref = functools.partial(flash_attn.reference, scale=hs**-0.5, **heads_kw)
    assert_clean(kernel.check(data, ref, rtol=1e-2, atol=2e-3))


@pytest.mark.parametrize("workers", [1, 6])
def test_flash_attn_with_test_backend_ops_masks(workers):
    """test-backend-ops' mask (U[-1, 1] with blocks of -inf), plus rows whose first two
    or last KV blocks are all -inf.  Masked keys score about -65504 in the kernel (the
    mask's -inf is fixed before widening), the reference's -inf exactly."""
    hs, nh, g, kv, nb = 64, 1, 4, 256, 64
    kernel = flash_attn.make_ggml_kernel(hs, nh, g, kv, nb, workers=workers)
    heads_kw = dict(heads=nh * g, kv_heads=nh, kv_head_rows=2 * kv)
    data = flash_attn.inputs(nb, kv, hs, mask=True, **heads_kw)
    mask = flash_attn.ggml_mask(nb, kv, blocks=4, seed=0)
    mask[8:24, :128] = -np.inf  # the first two KV blocks: junk that the third wipes out
    mask[40:56, 192:] = -np.inf  # the last KV block
    assert np.isfinite(mask).any(axis=1).all()  # a row of all -inf has no reference
    data["Mask"] = mask
    ref = functools.partial(flash_attn.reference, scale=hs**-0.5, **heads_kw)
    assert_clean(kernel.check(data, ref, rtol=1e-2, atol=2e-3))


def test_flash_attn_fixes_the_masks_minus_infinity_before_widening():
    """The harness widens f16 as IEEE, so -inf would pass here; on the device the
    widening multiply is qf32, which has no infinity.  Every mask vector the kernel
    loads goes through neg_inf_to_lowest_f16 first, as in llama.cpp."""
    script = flash_attn.make_ggml_kernel(64, 1, 4, 256, 8).func.script()
    loads = re.findall(r"(v_\d+): T\.let\[T\.float16x64\] = mask\[", script)
    assert loads
    for v in loads:
        fixed = re.search(
            rf"(v_\d+): T\.let\[T\.float16x64\] = T\.reinterpret\(T\.hvx\.V_vmux_QVV\("
            rf"T\.hvx\.Q_vcmp_eq_VhVh\({v}, T\.hvx\.Vh_vsplat_R\(64512\)\), "
            rf"T\.hvx\.Vh_vsplat_R\(64511\), {v}\)",
            script,
        )
        assert fixed, v
        assert f"Wsf_vmpy_VhfVhf(T.hvx.Vh_vshuff_Vh({fixed.group(1)})" in script
        assert f"Vh_vshuff_Vh({v})" not in script


#: f16 bits of the streamed softmax's constants.
MASKED_BITS = 52224  # -16, llama.cpp's threshold
LOWEST_BITS = 64511  # -65504
PREPARED_MASKED_BITS = 63488  # -32768
LOG2E_BITS = 15813


def _splat(script, var, bits):
    return f"{var}: T.let[T.float16x64] = T.reinterpret(T.hvx.Vh_vsplat_R({bits})" in script


@pytest.mark.parametrize("path", ["two rows", "shared row", "prepared"])
def test_flash_attn_streamed_softmax_masks_keys_by_the_mask_bits(monkeypatch, path):
    """The fp16 softmax (bc >= 128) decides which keys are masked from the mask's bits
    (above -16, llama.cpp's threshold) and muxes a finite value in for them, so whatever
    the device's qf16 multiply makes of a -inf (qf16 has no infinity) never reaches S.
    The harness computes qf16 as IEEE halves, where -inf would pass anyway.

    ``two rows`` (heads stacked head after head): Pass 1 interleaves the mask rows of a
    tile row pair like the tile (``vshuff``) and muxes -65504 in.  ``shared row``
    (token-major heads, even G, ``PREPARE_MASK = False``): one row, its halves
    interleaved, then ``vshuffe`` / ``vshuffo`` give both lanes of each key.
    ``prepared``: ``scan_mask`` muxes -32768 in once a position and writes the row back
    scaled and interleaved; Pass 1 only adds it."""
    if path == "two rows":
        monkeypatch.setattr(flash_attn, "INTERLEAVE_HEADS", False)
    elif path == "shared row":
        monkeypatch.setattr(flash_attn, "PREPARE_MASK", False)
    script = flash_attn.make_ggml_kernel(64, 1, 4, 256, 8, bc=128).func.script()
    loads = re.findall(r"(v_\d+): T\.let\[T\.float16x64\] = mask\[", script)
    if path == "two rows":
        assert len(loads) == 2, loads
        pair = re.search(
            rf"(v_\d+): \S+ = T\.hvx\.W_vshuff_VVR\({loads[0]}, {loads[1]}, -2\)", script
        )
        assert pair, "the two mask rows are not interleaved like the tile"
        halves = [rf"T\.hvx\.{half}\({pair.group(1)}\)" for half in ("V_lo_W", "V_hi_W")]
    else:
        for v in loads:
            assert not re.search(rf"W_vshuff_VVR\([^)]*\b{v}\b", script), v
        if path == "shared row":
            row = re.search(
                r"(v_\d+): T\.let\[T\.int16x64\] = T\.hvx\.Vh_vshuff_Vh\((v_\d+)\)", script
            )
            assert row and row.group(2) in loads, "the row's halves are not interleaved"
            row = row.group(1)
        else:
            row = next(v for v in loads if f"Vh_vshuffe_VhVh({v}, {v})" in script)
        halves = []
        for op in ("Vh_vshuffe_VhVh", "Vh_vshuffo_VhVh"):
            half = re.search(rf"(v_\d+): \S+ = T\.hvx\.{op}\({row}, {row}\)", script)
            assert half, op
            halves.append(half.group(1))
    if path == "prepared":
        for half in halves:  # Pass 1 adds the prepared row: no compare, no multiply
            assert f"T.hvx.Vhf_equals_Vqf16(T.hvx.Vqf16_vadd_VhfVhf({half}, v_" in script
            assert f"Q_vcmp_gt_VhfVhf({half}," not in script
        written = re.findall(
            r"mask\[[^\]]+\] = T\.reinterpret\(T\.hvx\.Vh_vshuff_Vh\(T\.hvx\.V_vmux_QVV\("
            r"T\.hvx\.Q_vcmp_gt_VhfVhf\((v_\d+), (v_\d+)\), T\.hvx\.Vhf_equals_Vqf16\("
            r"T\.hvx\.Vqf16_vmpy_VhfVhf\(\1, (v_\d+)\)\), (v_\d+)\)\)",
            script,
        )
        assert len(written) == 1, written  # scan_mask 1-chunk loop over bc = 128
        for load, threshold, log2e, masked in written:
            assert load in loads
            assert _splat(script, threshold, MASKED_BITS)
            assert _splat(script, log2e, LOG2E_BITS)
            assert _splat(script, masked, PREPARED_MASKED_BITS)
        return
    for m in halves:
        picked = re.search(
            rf"T\.hvx\.V_vmux_QVV\(T\.hvx\.Q_vcmp_gt_VhfVhf\({m}, (v_\d+)\), "
            rf"T\.hvx\.Vhf_equals_Vqf16\(T\.hvx\.Vqf16_vadd_Vqf16Vhf\("
            rf"T\.hvx\.Vqf16_vmpy_VhfVhf\({m}, v_\d+\), v_\d+\)\), (v_\d+)\)",
            script,
        )
        assert picked, m
        threshold, lowest = picked.groups()
        assert _splat(script, threshold, MASKED_BITS)
        assert _splat(script, lowest, LOWEST_BITS)


def test_flash_attn_streamed_packs_state_and_reclaims_vtcm():
    """Streamed FA (bc >= 128) keeps flat 4 B/row m_run / l_run, fuses O = D*O + P*V into
    fp16 o_tiles in a 2-stage pipeline (dropping pv_tiles and alpha, shrinking sp_tiles to
    2 stages), stages each row pair through private s_row, and releases K / V / mask early."""
    expected_blocks = {
        ("P1", 512): 10,
        ("P1", 1024): 19,
        ("P2", 512): 3,
        ("P2", 1024): 8,
        ("P3", 512): 3,
        ("P3", 1024): 8,
        ("P4", 512): 14,
        ("P4", 1024): 26,
    }
    for (name, bc), want_blocks in expected_blocks.items():
        hs, nh, g, kv, nb = flash_attn.PREFILL_CASES[name]
        plan = flash_attn.layout(nb, kv, hs, bc=bc, mask=True, heads=nh * g, kv_heads=nh)
        assert plan.blocks == want_blocks and plan.vtcm <= hxl.vtcm_budget(), (name, bc, plan)
        kernel = flash_attn.make_ggml_kernel(hs, nh, g, kv, nb, bc=bc)
        assert kernel.session.vtcm_bytes() == plan.vtcm, (name, bc)
    p1_plan = flash_attn.layout(4096, 4096, 128, bc=1024, mask=True, heads=32, kv_heads=8)
    assert (p1_plan.q_rows, p1_plan.m_tiles, p1_plan.blocks) == (216, 27, 19)
    # Per-worker s_row/scratch accounting also matches for workers=1.
    plan1 = flash_attn.layout(64, 256, 64, bc=128, mask=True, heads=4, kv_heads=1, workers=1)
    kern1 = flash_attn.make_ggml_kernel(64, 1, 4, 256, 64, bc=128, workers=1)
    assert kern1.session.vtcm_bytes() == plan1.vtcm
    script = flash_attn.make_ggml_kernel(64, 1, 4, 256, 32, bc=128).func.script()
    assert re.search(r"\bsp_tiles\b", script)
    assert re.search(r"\bo_tiles\b", script)
    assert re.search(r"\bd_tiles\b", script)
    assert not re.search(r"\bpv_tiles\b", script)
    assert not re.search(r"\bs_tiles\b", script)
    assert not re.search(r"\bp_tiles\b", script)
    assert re.search(r"\bs_row\b", script)
    assert "hmx_push_acc_masked" in script
    # Q load (4 heads) and Out store (coalesced 4 * 64 f32) each end in one dma_wait(0).
    assert script.count("T.hexagon.dma_wait(0)") == 2
    # Out DMA coalesces all G interleaved heads into one contiguous-source 2D transfer.
    out_pushes = re.findall(
        r"dma_push\(T\.address_of\(Out\[.*?\]\), T\.address_of\(o_acc\[", script
    )
    assert len(out_pushes) == 1, out_pushes
    # Token-major Q coalesces into one 2D transfer as well.
    tm_script = flash_attn.make_kernel(
        32, 256, 64, scale=0.125, bc=128, mask=True, heads=4, kv_heads=1, qkv="token_major"
    ).func.script()
    q_pushes = re.findall(r"dma_push\(T\.address_of\(o_acc\[.*?\]\), T\.address_of\(Q\[", tm_script)
    assert len(q_pushes) == 1, q_pushes


@pytest.mark.parametrize("workers", [1, 6])
def test_flash_attn_streamed_split_batches_are_clean(workers):
    """mt = 7 (112 row pairs across 6 workers: chunk = 19) exercises both full 16-pair
    vloadu/vstoreu batches at unaligned row0 (38, 76, ...) and partial tail batches."""
    hs, nh, g, kv, nb, bc = 64, 1, 4, 256, 56, 128
    kernel = flash_attn.make_ggml_kernel(hs, nh, g, kv, nb, bc=bc, workers=workers)
    heads_kw = dict(heads=nh * g, kv_heads=nh, kv_head_rows=2 * kv)
    data = flash_attn.inputs(nb, kv, hs, mask=True, **heads_kw)
    # Seed 2 masked rows 10 and 11 whole (its blocks cover their keys past bc), so
    # the check below failed before the kernel ran.
    mask = flash_attn.ggml_mask(nb, kv, blocks=4, seed=5)
    mask[4:12, :bc] = -np.inf
    assert np.isfinite(mask).any(axis=1).all()
    data["Mask"] = mask
    ref = functools.partial(flash_attn.reference, scale=hs**-0.5, **heads_kw)
    assert_clean(kernel.check(data, ref, rtol=1e-2, atol=2e-3))


def test_flash_attn_skips_blocks_the_mask_covers_whole(monkeypatch):
    """Keys 160.. are masked for every query, so their 32 x 32 blocks are masked whole:
    HMX never computes their S nor reads their V, and NaN there changes nothing (a KV
    cache's unused cells).  Without the skipping the NaN of V reaches every row."""
    hs, nh, g, kv, nb, bc = 64, 1, 4, 256, 56, 128
    heads_kw = dict(heads=nh * g, kv_heads=nh, kv_head_rows=2 * kv)
    data = flash_attn.inputs(nb, kv, hs, mask=True, **heads_kw)
    data["Mask"] = np.triu(np.full((nb, kv), -np.inf, np.float16), 101)  # key j <= i + 100
    clean = {name: value.copy() for name, value in data.items()}
    for t in ("K", "V"):
        data[t][160:kv] = np.nan  # the head's keys 160..255
        clean[t][160:kv] = 0
    want = flash_attn.reference(**clean, scale=hs**-0.5, **heads_kw)
    kernel = flash_attn.make_ggml_kernel(hs, nh, g, kv, nb, bc=bc)
    assert kernel.func.script().count("hmx_push_masked") == 2
    assert kernel.func.script().count("hmx_push_acc_masked") == 1
    assert_clean(kernel.check(data, lambda **_: want, rtol=1e-2, atol=2e-3))
    monkeypatch.setattr(flash_attn, "SKIP_MASKED_TILES", False)
    kernel = flash_attn.make_ggml_kernel(hs, nh, g, kv, nb, bc=bc)
    assert "hmx_push_masked" not in kernel.func.script()
    assert "hmx_push_acc_masked" not in kernel.func.script()
    report = kernel.check(data, lambda **_: want, rtol=1e-2, atol=2e-3)
    assert "mismatch" in {f.kind for f in report.findings}, report.format()


@pytest.mark.parametrize("interleave", [True, False])
def test_flash_attn_causal_prefill_is_clean(monkeypatch, interleave):
    """A causal prompt (key j for query i <= j): half the blocks are masked whole and are
    skipped, and the scan prepares the mask (G = 4).  Head-major stacking
    (``INTERLEAVE_HEADS = False``) turns the skipping off for GQA."""
    monkeypatch.setattr(flash_attn, "INTERLEAVE_HEADS", interleave)
    hs, nh, g, kv, nb = 64, 2, 4, 256, 256
    options = {"bc": 128, "m_block": 96}
    assert flash_attn.skips_masked_tiles(128, True, g) == interleave
    heads_kw = dict(heads=nh * g, kv_heads=nh, kv_head_rows=2 * kv)
    kernel = flash_attn.make_ggml_kernel(hs, nh, g, kv, nb, **options)
    data = flash_attn.inputs(nb, kv, hs, mask=True, **heads_kw)
    data["Mask"] = np.triu(np.full((nb, kv), -np.inf, np.float16), 1)
    ref = functools.partial(flash_attn.reference, scale=hs**-0.5, **heads_kw)
    assert_clean(kernel.check(data, ref, rtol=1e-2, atol=2e-3))


@pytest.mark.parametrize("group", [1, 3])
def test_flash_attn_mask_paths_are_clean(group):
    """G = 1: the scan prepares the mask, and Pass 1 interleaves two prepared rows a
    pair.  G = 3: token-major heads whose positions straddle row tiles and row pairs:
    two raw rows a pair, nothing prepared.  kv = 320: a short last block (64 keys)."""
    hs, nh, kv, nb, bc = 64, 1, 320, 40, 128
    assert flash_attn.skips_masked_tiles(bc, True, group)
    assert flash_attn.prepares_mask(bc, True, group) == (group == 1)
    heads_kw = dict(heads=nh * group, kv_heads=nh, kv_head_rows=2 * kv)
    kernel = flash_attn.make_ggml_kernel(hs, nh, group, kv, nb, bc=bc)
    data = flash_attn.inputs(nb, kv, hs, mask=True, **heads_kw)
    data["Mask"] = flash_attn.ggml_mask(nb, kv, blocks=3, seed=2)  # 55% of the short block
    assert np.isfinite(data["Mask"]).any(axis=1).all()
    ref = functools.partial(flash_attn.reference, scale=hs**-0.5, **heads_kw)
    assert_clean(kernel.check(data, ref, rtol=1e-2, atol=2e-3))


def test_flash_attn_skipping_switches_and_vtcm():
    # Streamed rows with a mask skip; f32 rows (bc = 64) and unmasked kernels do not.
    assert flash_attn.skips_masked_tiles(128, True, 4)
    assert not flash_attn.skips_masked_tiles(64, True, 4)
    assert not flash_attn.skips_masked_tiles(128, False, 4)
    assert flash_attn.interleaves_heads(128, 6) and not flash_attn.interleaves_heads(128, 1)
    # G divides 32: the scan prepares the mask.  G = 6: its rows straddle row tiles.
    assert flash_attn.prepares_mask(128, True, 4) and flash_attn.prepares_mask(128, True, 1)
    assert not flash_attn.prepares_mask(128, True, 6)
    # The flags are in the plan: 8 B (uint64 bitmask) per row tile, 4 blocks deep when fused.
    plan = flash_attn.layout(512, 4096, 128, bc=512, mask=True, heads=4, kv_heads=1)
    sizes = flash_attn._sizes(plan.m_tiles, 128, 128, 512, True, "f16", plan.q_rows, skip=True)
    assert sizes["tile_flags"] == hxl.vtcm_bytes((2 * plan.m_tiles,), "uint32", stages=4)
    assert sizes["block_state"] == hxl.vtcm_bytes((32,), "int32")
    assert plan.vtcm == sum(sizes.values())
    kernel = flash_attn.make_ggml_kernel(128, 1, 4, 4096, 512, bc=512)
    assert kernel.session.vtcm_bytes() == plan.vtcm


def test_flash_attn_dynamic_shapes_and_whole_block_skip():
    """One dynamic-shape kernel (nq=None, nkv=None) serves decode, prefill, short/tail
    KV blocks, kv_view=True/False, and skips 100%-masked KV blocks (leading, middle, and
    trailing) without touching their V or pushing HMX jobs for them."""
    hs, nh, g, bc = 64, 2, 4, 128
    plan = flash_attn.layout(
        None, None, hs, bc=bc, mask=True, m_block=32, heads=nh * g, kv_heads=nh
    )
    assert plan.blocks == 0 and plan.q_rows == 32
    kernel = flash_attn.make_ggml_kernel(hs, nh, g, bc=bc, m_block=32, workers=6)
    assert kernel.session.vtcm_bytes() == plan.vtcm
    scale = hs**-0.5

    def run_case(nb, kv, *, kv_view, mask, nan_kv_ranges=()):
        kvh_rows = 2 * kv if kv_view else kv
        heads_kw = dict(heads=nh * g, kv_heads=nh, kv_head_rows=kvh_rows)
        data = flash_attn.inputs(nb, kv, hs, mask=True, seed=nb + kv, **heads_kw)
        data["Mask"] = mask
        clean = {k: v.copy() for k, v in data.items()}
        for lo, hi_ in nan_kv_ranges:
            for h in range(nh):
                for t in ("K", "V"):
                    data[t][h * kvh_rows + lo : h * kvh_rows + hi_] = np.nan
                    clean[t][h * kvh_rows + lo : h * kvh_rows + hi_] = 0
        want = flash_attn.reference(**clean, scale=scale, **heads_kw)
        assert_clean(kernel.check(data, lambda **_: want, rtol=1e-2, atol=2e-3))

    # 1. Decode (nq=1) + tail KV block (192 = 128 + 64), kv_view=True.
    run_case(1, 192, kv_view=True, mask=flash_attn.ggml_mask(1, 192, blocks=0, seed=1))
    # 2. Short KV (nkv < bc: n_blocks == 0) + full+tail Q blocks (45 = 32 + 13), kv_view=False.
    short_mask = flash_attn.ggml_mask(45, 96, blocks=1, seed=2)
    short_mask[:, :4] = 0.0
    run_case(45, 96, kv_view=False, mask=short_mask)
    # 3. Causal prefill: trailing KV blocks 1..2 are 100%-masked for Q-block 0.
    causal = np.triu(np.full((64, 384), -np.inf, np.float16), 1)
    run_case(64, 384, kv_view=True, mask=causal)
    # 4. Leading + trailing KV blocks 100%-masked (only block 1 active; block 0 skipped ->
    #    block 1 must overwrite o_tiles via push_first, and skipped V holds NaN).
    mid_only = np.full((40, 384), -np.inf, np.float16)
    mid_only[:, 128:256] = 0.0
    run_case(40, 384, kv_view=True, mask=mid_only, nan_kv_ranges=[(0, 128), (256, 384)])
    # 5. Alternating active / skipped / active (block 1 skipped with NaN V; exercises FIFO
    #    retirement of PV(0) ahead of QK(2)).
    alt = np.zeros((40, 384), np.float16)
    alt[:, 128:256] = -np.inf
    run_case(40, 384, kv_view=True, mask=alt, nan_kv_ranges=[(128, 256)])

    # 6. Partial-row-tile masking inside an active KV block (row tile 0 all masked in block 0
    #    and active in block 1; row tile 1 active in block 0 and all masked in block 1).
    split_rows = np.full((16, 256), -np.inf, np.float16)
    split_rows[0:8, 192:256] = 0.0  # row tile 0: masked in block 0, trailing chunk in block 1
    split_rows[8:16, 64:128] = 0.0  # row tile 1: trailing chunk in block 0, masked in block 1
    run_case(16, 256, kv_view=True, mask=split_rows)

    # 7. High-word bitmask path (ct > 32: bc = 1088 -> 34 column tiles, 17 chunks):
    #    test both full-span (lo & hi active) and hi-only (blo == 0, bhi != 0 -> bt0=32, bc0=16).
    hi_kernel = flash_attn.make_ggml_kernel(64, 1, 4, 1088, 24, bc=1088, workers=6)
    hi_heads_kw = dict(heads=4, kv_heads=1, kv_head_rows=2 * 1088)
    hi_data = flash_attn.inputs(24, 1088, 64, mask=True, seed=17, **hi_heads_kw)
    hi_mask = np.full((24, 1088), -np.inf, np.float16)
    hi_mask[0:8, 1024:1088] = 0.0
    hi_mask[8:16, 64:96] = 0.0
    hi_mask[8:16, 1056:1088] = 0.0
    hi_mask[16:24, 0:64] = 0.0
    hi_data["Mask"] = hi_mask
    hi_ref = functools.partial(flash_attn.reference, scale=64**-0.5, **hi_heads_kw)
    assert_clean(hi_kernel.check(hi_data, hi_ref, rtol=1e-2, atol=2e-3))
    hi_only_data = flash_attn.inputs(24, 1088, 64, mask=True, seed=19, **hi_heads_kw)
    hi_only_mask = np.full((24, 1088), -np.inf, np.float16)
    hi_only_mask[:, 1024:1088] = 0.0
    hi_only_data["Mask"] = hi_only_mask
    assert_clean(hi_kernel.check(hi_only_data, hi_ref, rtol=1e-2, atol=2e-3))
    # Dynamic runtime kv_tail on ct > 32 (exercises both flag_lo and flag_hi in scan_mask).
    hi_dyn = flash_attn.make_ggml_kernel(64, 1, 4, bc=1088, m_block=32, workers=6)
    hi_tail_kw = dict(heads=4, kv_heads=1, kv_head_rows=2 * 1070)
    hi_tail_data = flash_attn.inputs(24, 1070, 64, mask=True, seed=23, **hi_tail_kw)
    hi_tail_mask = np.full((24, 1070), -np.inf, np.float16)
    hi_tail_mask[0:12, 1024:1070] = 0.0
    hi_tail_mask[12:24, 32:96] = 0.0
    hi_tail_mask[12:24, 1040:1070] = 0.0
    hi_tail_data["Mask"] = hi_tail_mask
    hi_tail_ref = functools.partial(flash_attn.reference, scale=64**-0.5, **hi_tail_kw)
    assert_clean(hi_dyn.check(hi_tail_data, hi_tail_ref, rtol=1e-2, atol=2e-3))

    # 8. token_major dynamic kernel across two runtime shapes.
    tm_kernel = flash_attn.make_kernel(
        None,
        None,
        hs,
        scale=scale,
        bc=bc,
        mask=True,
        m_block=32,
        heads=nh * g,
        kv_heads=nh,
        qkv="token_major",
        workers=6,
    )
    for nb, kv in ((1, 160), (40, 256)):
        heads_kw = dict(heads=nh * g, kv_heads=nh, qkv="token_major")
        data = flash_attn.inputs(nb, kv, hs, mask=True, seed=nb, **heads_kw)
        data["Mask"] = np.triu(np.full((nb, kv), -np.inf, np.float16), 1)
        ref = functools.partial(flash_attn.reference, scale=scale, **heads_kw)
        assert_clean(tm_kernel.check(data, ref, rtol=1e-2, atol=2e-3))

    # 9. 4-chunk scan_mask (ct=8, bc=256) + G=6 raw mask + cross-head kb_span with
    #    causal mask, kv_tail (320 = 256 + 64), and NaN K/V in masked trailing keys.
    g6_kernel = flash_attn.make_ggml_kernel(64, 2, 6, bc=256, m_block=32, workers=6)
    g6_kw = dict(heads=12, kv_heads=2, kv_head_rows=2 * 320)
    g6_data = flash_attn.inputs(40, 320, 64, mask=True, seed=29, **g6_kw)
    g6_mask = np.triu(np.full((40, 320), -np.inf, np.float16), 1)
    g6_mask[32:40, 256:288] = 0.0  # qb=1 activates kv_tail tile 0 only; qb=0 skips kv_tail
    g6_data["Mask"] = g6_mask
    g6_clean = {k: v.copy() for k, v in g6_data.items()}
    for h in range(2):
        for t in ("K", "V"):
            g6_data[t][h * 640 + 288 : h * 640 + 320] = np.nan
            g6_clean[t][h * 640 + 288 : h * 640 + 320] = 0
    g6_want = flash_attn.reference(**g6_clean, scale=64**-0.5, **g6_kw)
    assert_clean(g6_kernel.check(g6_data, lambda **_: g6_want, rtol=1e-2, atol=2e-3))


def test_flash_attn_reference_checks_the_kv_head_rows():
    data = flash_attn.inputs(8, 64, 64, mask=True, heads=2, kv_heads=2, kv_head_rows=128)
    with pytest.raises(ValueError, match="not 2 heads x 64"):
        flash_attn.reference(**data, scale=0.125, heads=2, kv_heads=2, kv_head_rows=64)


def test_flash_attn_gqa_decode_fills_one_tile():
    # Decode with 8 query heads on one KV head: 8 stacked rows, one row tile, one
    # pass over K and V (llama.cpp's G * Br rows) instead of 8.
    plan = flash_attn.layout(1, 65536, 128, mask=True, heads=8, kv_heads=1)
    assert (plan.m_tiles, plan.blocks, plan.group, plan.q_rows) == (1, 1, 8, 1)
    # Prefill: the stacked rows of 512 positions of 8 heads go in blocks that fit.
    plan = flash_attn.layout(512, 4096, 128, mask=True, heads=8, kv_heads=1)
    assert plan.vtcm <= hxl.vtcm_budget() and plan.blocks * plan.q_rows >= 512, plan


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
    with pytest.raises(ValueError, match="float32, float16 or bfloat16"):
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
    with pytest.raises(ValueError, match="float32, float16 or bfloat16"):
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
    with pytest.raises(ValueError, match="B is float32, float16 or bfloat16, got 'int8'"):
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
    script = cpy.make_kernel(2000, 33, dtype=F16, out_dtype=F32).func.script()
    assert 'T.Tensor((2, 128, 64), T.float16, scope="global.vtcm")' in script
    assert 'T.Tensor((2, 128, 64), T.float32, scope="global.vtcm")' in script
    # Fewer rows than fill the workers' slots: a block is a worker's share (llama.cpp
    # splits the rows among the threads first), so that every worker has one.
    script = cpy.make_kernel(200, 33, dtype=F16, out_dtype=F32).func.script()
    assert 'T.Tensor((2, 34, 64), T.float16, scope="global.vtcm")' in script
    script = cpy.make_kernel(9, 70, dtype=F16, out_dtype=F32).func.script()
    assert 'T.Tensor((2, 2, 128), T.float16, scope="global.vtcm")' in script
    one = cpy.make_kernel(9, 70, dtype=F16, out_dtype=F32, workers=1).func.script()
    assert 'T.Tensor((2, 9, 128), T.float16, scope="global.vtcm")' in one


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
    data = rope.inputs(n_tokens, n_heads, d, mode=mode)
    assert_clean(kernel.check(data, ref, rtol=1e-4, atol=1e-4))


# The rope variants of llama.cpp's perf list against a port of ggml-cpu's loops (not of
# the kernel's pair plan): partial rotation (20 of 80, neox; 40 of 96, normal), M-RoPE and
# interleaved M-RoPE (all of a head, and 64 of 256), vision (pairs half a head apart, each
# section counting from 0), freq factors, backward, f16 / bf16 rows, a strided source.
@pytest.mark.parametrize(
    "n_tokens, n_heads, d, options",
    [
        (5, 3, 80, {"mode": "neox", "n_dims": 20}),
        (4, 2, 96, {"mode": "normal", "n_dims": 40}),
        (4, 2, 128, {"mode": "mrope"}),
        (4, 2, 128, {"mode": "imrope"}),
        (4, 2, 256, {"mode": "imrope", "n_dims": 64}),
        (3, 2, 80, {"mode": "vision"}),
        (4, 2, 128, {"mode": "neox", "freq_factors": True, "backward": True}),
        (4, 2, 80, {"mode": "vision", "freq_factors": True}),
        (4, 2, 128, {"mode": "normal", "dtype": "float16"}),
        (4, 2, 80, {"mode": "neox", "n_dims": 20, "dtype": "bfloat16", "backward": True}),
        (4, 2, 64, {"mode": "normal", "src_rows": (8, 128)}),
        (3, 2, 128, {"mode": "imrope", "dtype": "float16", "src_rows": (8, 256)}),
    ],
)
def test_rope_variants(n_tokens, n_heads, d, options):
    kernel = rope.make_kernel(n_tokens, n_heads, d, **options)
    names = ("mode", "n_dims", "freq_factors", "dtype", "src_rows")
    data = rope.inputs(n_tokens, n_heads, d, **{k: v for k, v in options.items() if k in names})
    names = ("mode", "n_dims", "backward")
    ref = functools.partial(rope.reference, **{k: v for k, v in options.items() if k in names})
    tol = {"float32": 1e-4, "float16": 2e-3, "bfloat16": 2e-2}[options.get("dtype", "float32")]
    assert_clean(kernel.check(data, ref, rtol=tol, atol=tol))


def test_rope_pair_plan_follows_ggml():
    # M-RoPE: runs of 42 pairs per position kind; imrope: t h w t h w ...; vision: two
    # sections of 20 pairs, the second counting its exponent from 0 again.
    comps, exps = rope.pair_plan("mrope", 128, (42, 42, 42, 0))
    assert comps == [0] * 42 + [1] * 22 and exps == list(range(64))
    comps, _ = rope.pair_plan("imrope", 128, (42, 42, 42, 0))
    assert comps[:7] == [0, 1, 2, 0, 1, 2, 0]
    comps, exps = rope.pair_plan("vision", 40, (20, 20, 0, 0))
    assert comps == [0] * 20 + [1] * 20 and exps == list(range(20)) * 2
    assert rope.pair_plan("neox", 20) == ([0] * 10, list(range(10)))


def test_rope_options_are_checked():
    with pytest.raises(ValueError, match="unknown rope mode 'yarn'"):
        rope.make_kernel(2, 2, 64, mode="yarn")
    with pytest.raises(ValueError, match="vision rope turns the whole head: n_dims must be d/2=40"):
        rope.make_kernel(2, 2, 80, mode="vision", n_dims=20)
    with pytest.raises(ValueError, match="n_dims=21 must be even"):
        rope.make_kernel(2, 2, 64, mode="neox", n_dims=21)
    with pytest.raises(ValueError, match="sections are for the multi modes"):
        rope.make_kernel(2, 2, 64, mode="neox", sections=(1, 1, 1, 0))
    with pytest.raises(ValueError, match="rope rows are one of"):
        rope.make_kernel(2, 2, 64, dtype="int8")
    with pytest.raises(ValueError, match="does not fit a view of 1x64"):
        rope.make_kernel(2, 2, 64, src_rows=(1, 64))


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


# -- reductions: sum_rows, sum, argmax, cumsum ----------------------------------------


def reduce_case(rows, cols, seed=0, **options):
    """A reduction with its inputs and reference; ``rows=None``: all of ``X`` as one run."""
    if rows is None:
        kernel = reduce.make_flat(cols, **options)
    else:
        kernel = reduce.make_kernel(rows, cols, **options)
    return kernel, reduce.inputs(rows, cols, seed, **options), reduce.reference(**options)


def reduce_tolerance(data):
    """An index is exact; a sum is as good as the f32 additions, or a few f16 ulps."""
    kind = str(data["Y"].dtype)
    return {"rtol": 0, "atol": 0} if kind == "int32" else norm_tolerance(kind)


# Fewer rows than workers; blocks of a worker's share of the rows (the default); a block of
# more rows than a vector has lanes (the results of a block are one DMA row); two blocks,
# the second short; rows with a partial last vector.
REDUCED_ROWS = [
    (1, 32, None),
    (5, 64, None),
    (13, 100, 4),
    (70, 37, None),
    (70, 37, 70),
    (70, 37, 40),
]


@pytest.mark.parametrize("kind", sorted(reduce.REDUCTIONS))
@pytest.mark.parametrize("dtype", [F32, F16])
@pytest.mark.parametrize("rows, cols, block", REDUCED_ROWS)
def test_reduction_of_rows(kind, dtype, rows, cols, block):
    kernel, data, ref = reduce_case(rows, cols, kind=kind, dtype=dtype, block=block)
    assert kernel.name == f"{kind}_rows" and data["Y"].shape == (rows,)
    assert_clean(kernel.check(data, ref, **reduce_tolerance(data)))


@pytest.mark.parametrize("dtype, out_dtype", [(F32, F16), (F16, F32)])
@pytest.mark.parametrize("workers", [1, 6])
def test_sum_rows_of_one_type_into_the_other(dtype, out_dtype, workers):
    kernel, data, ref = reduce_case(70, 100, dtype=dtype, out_dtype=out_dtype, workers=workers)
    assert_clean(kernel.check(data, ref, **reduce_tolerance(data)))


# n, chunk, workers (None: llama.cpp's choice) and the layout that follows: whole chunks,
# elements left for worker 0.  One thread and no whole chunk; the team with a chunk each
# but worker 0, which has the rest; two chunks a share; more chunks than workers; no rest;
# fewer chunks than workers.
FLAT = [
    (20, None, None, (0, 20)),
    (700, None, None, (0, 700)),
    (1500, None, None, (5, 220)),
    (30000, None, None, (11, 2192)),
    (1500, 64, None, (23, 28)),
    (1536, 256, None, (6, 0)),
    (300, 128, 3, (2, 44)),
]


@pytest.mark.parametrize("kind", sorted(reduce.REDUCTIONS))
@pytest.mark.parametrize("dtype", [F32, F16])
@pytest.mark.parametrize("n, chunk, workers, layout", FLAT)
def test_reduction_of_a_whole_tensor(kind, dtype, n, chunk, workers, layout):
    chunk_elems, _ = reduce.flat_layout(n, dtype, chunk, workers)
    if dtype == F32:
        assert divmod(n, chunk_elems) == layout
    options = {"kind": kind, "dtype": dtype, "chunk": chunk, "workers": workers}
    kernel, data, ref = reduce_case(None, n, **options)
    assert kernel.name == kind and data["Y"].shape == (1,)
    assert_clean(kernel.check(data, ref, **reduce_tolerance(data)))


def test_flat_layout_follows_llama_cpp():
    # One thread below 1024 elements.  A worker's share is n / workers in whole vectors,
    # read as one chunk up to 4096 elements and as equal chunks beyond.
    assert reduce.flat_layout(700) == (704, 1)
    assert reduce.flat_layout(1023) == (1024, 1) and reduce.flat_layout(1024) == (192, 6)
    assert reduce.flat_layout(1500) == (256, 6)
    assert reduce.flat_layout(1500, F16) == (256, 6)
    assert reduce.flat_layout(24576) == (4096, 6)  # a share of 4096: one chunk
    assert reduce.flat_layout(24577) == (2080, 6)  # of 4128: two chunks of 2080
    assert reduce.flat_layout(150_000) == (3584, 6)  # of 25024: seven chunks
    assert reduce.flat_layout(150_000, workers=2) == (3968, 2)
    for chunk, dtype in ((100, F32), (32, F16), (0, F32)):
        with pytest.raises(ValueError, match=f"chunk={chunk}: a chunk is whole vectors"):
            reduce.flat_layout(1500, dtype, chunk)


def flat_shares(n, dtype=F32):
    """The elements each worker folds in the layout ``make_flat`` chooses, worker 0 first."""
    chunk, workers = reduce.flat_layout(n, dtype)
    whole, rest = divmod(n, chunk)
    each = -(-whole // workers)  # hi.split: a share is ceil(whole / workers) chunks
    behind = [workers - 1 - w for w in range(workers)]  # dealt from the last worker down
    shares = [max(min(whole - b * each, each), 0) * chunk for b in behind]
    shares[0] += rest
    return shares


def test_every_worker_folds_its_share_of_a_whole_tensor():
    # The kernel deals the shares as flat_shares has them ...
    script = reduce.make_flat(30000).func.script()
    assert "begin: T.let[T.int32] = (5 - worker) * 2" in script
    assert "count: T.let[T.int32] = T.max(T.min(11 - begin, 2), 0)" in script
    assert flat_shares(30000) == [2528 + 2192, 5056, 5056, 5056, 5056, 5056]
    assert flat_shares(1500) == [220, 256, 256, 256, 256, 256]
    assert flat_shares(700) == [700]
    # ... and no worker has more than llama.cpp's share and a vector for each of its chunks.
    # (Chunks of 4096 dealt in the order of the workers, and the rest folded behind the
    # barrier, gave worker 0 about twice its share of 1500 elements, and of 32000.)
    sizes = (1, 31, 1000, 1024, 1500, 4096, 5000, 24576, 24577, 32000, 50257, 150_000)
    for dtype, lanes in ((F32, 32), (F16, 64)):
        for n in (*sizes, 151_936, 262_144, 1_000_000):
            chunk, workers = reduce.flat_layout(n, dtype)
            shares = flat_shares(n, dtype)
            share = -(-(-(-n // workers)) // lanes) * lanes
            assert sum(shares) == n and chunk <= 4096
            assert max(shares) <= share + -(-share // 4096) * lanes, (n, dtype, shares)


@pytest.mark.parametrize("out_dtype", [F32, F16])
def test_sum_of_a_whole_tensor_into_either_type(out_dtype):
    for dtype in (F32, F16):
        kernel, data, ref = reduce_case(None, 1500, dtype=dtype, out_dtype=out_dtype, chunk=128)
        assert_clean(kernel.check(data, ref, **reduce_tolerance(data)))


def test_an_f16_sum_saturates():
    # 100 * 1000 leaves the f16 range: the largest f16, not an infinity (llama.cpp's
    # hvx_vec_clamp_f16_f32 in front of the narrowing).
    rows, cols = 3, 100
    x = np.full((rows, cols), 1000.0, F16)
    x[1] = -1000.0
    x[2, 50:] = -1000.0
    want = np.array([65504.0, -65504.0, 0.0], F16)
    kernel = reduce.make_kernel(rows, cols, dtype=F16)
    data = {"X": x, "Y": np.zeros(rows, F16)}
    assert_clean(kernel.check(data, {"Y": want}, rtol=0, atol=0))
    assert_clean(kernel.check(data, reduce.reference(), rtol=0, atol=0))
    flat = reduce.make_flat(2 * cols, dtype=F16, workers=1)
    data = {"X": x[:2].reshape(-1)[::-1].copy(), "Y": np.zeros(1, F16)}
    assert_clean(flat.check(data, {"Y": np.zeros(1, F16)}, rtol=0, atol=0))
    data["X"][:] = 1000.0
    assert_clean(flat.check(data, {"Y": np.full(1, 65504.0, F16)}, rtol=0, atol=0))


def run_argmax(kernel, x):
    result = kernel.run({"X": x, "Y": np.zeros(x.shape[0] if x.ndim == 2 else 1, np.int32)})
    assert_clean(result.report)
    return result.outputs["Y"]


@pytest.mark.parametrize("dtype", [F32, F16])
def test_argmax_is_the_first_of_the_largest(dtype):
    # 366 elements in chunks of 64 on three workers: workers 2 and 1 fold two chunks
    # each, and worker 0 the fifth and the 46 elements that are left.
    n, chunk = 366, 64
    kernel = reduce.make_flat(n, kind="argmax", dtype=dtype, chunk=chunk, workers=3)
    rng = np.random.default_rng(1)
    base = rng.standard_normal(n).astype(dtype)
    # The largest on either side of every border (of a vector, a chunk, a worker's share,
    # the rest), and an equal one later: in the next lane, the next vector, the same lane
    # of the next chunk, of the next worker's, of the worker after it, in the last element.
    for at in (0, 31, 32, 63, 64, 127, 128, 255, 256, 319, 320, 351, 352, 365):
        for step in (1, 32, 64, 128, 256, n):
            x = base.copy()
            x[at] = x[min(at + step, n - 1)] = 50.0
            assert run_argmax(kernel, x)[0] == at, (at, step)
    # Many equal maxima.
    for _ in range(4):
        x = rng.integers(0, 4, n).astype(dtype)
        assert run_argmax(kernel, x)[0] == np.argmax(x)
    # 0.0 and -0.0 are equal (llama.cpp compares their bits and takes them for two).
    x = np.zeros(n, dtype)
    x[::2] = -0.0
    assert run_argmax(kernel, x)[0] == 0
    x = np.full(n, -1.0, dtype)
    x[200], x[300] = -0.0, 0.0
    assert run_argmax(kernel, x)[0] == 200


@pytest.mark.parametrize("dtype", [F32, F16])
def test_argmax_of_rows_is_the_first_of_the_largest(dtype):
    rows, cols = 9, 100
    kernel = reduce.make_kernel(rows, cols, kind="argmax", dtype=dtype, block=4, workers=2)
    rng = np.random.default_rng(2)
    x = rng.integers(0, 3, (rows, cols)).astype(dtype)
    assert np.array_equal(run_argmax(kernel, x), x.argmax(axis=1))
    # The largest in the row's last, partial vector, in its last element.
    x = rng.standard_normal((rows, cols)).astype(dtype)
    x[np.arange(rows), 96 + np.arange(rows) % 4] = 9.0
    x[5, 99] = 9.0
    assert np.array_equal(run_argmax(kernel, x), 96 + np.arange(rows) % 4)


@pytest.mark.parametrize("dtype", [F32, F16])
def test_argmax_passes_over_nan(dtype):
    # A NaN is not greater than anything, so the fold never takes one: the first of the
    # largest numbers (numpy.argmax gives the first NaN).  Nothing but NaN or -inf: 0.
    n = 1500
    kernel = reduce.make_flat(n, kind="argmax", dtype=dtype, chunk=128)
    x = np.random.default_rng(3).standard_normal(n).astype(dtype)
    x[::7] = np.nan
    assert run_argmax(kernel, x)[0] == np.nanargmax(x)
    for value in (np.nan, -np.inf):
        assert run_argmax(kernel, np.full(n, value, dtype))[0] == 0
    rows = reduce.make_kernel(3, 100, kind="argmax", dtype=dtype, workers=1)
    x = np.full((3, 100), np.nan, dtype)
    x[1, 98], x[2, 3] = -np.inf, 2.5
    assert np.array_equal(run_argmax(rows, x), [0, 0, 3])


def test_a_reduction_folds_once_per_vector_and_combines_the_lanes_once():
    def per_vector(kernel):
        return [len(loop) for loop in row_loops(kernel)]

    # sum: one qf32 add a vector.  argmax: the compare, two muxes, the positions + 32.
    assert per_vector(reduce.make_kernel(4, 64)) == [1]
    assert row_loops(reduce.make_kernel(4, 64, kind="argmax")) == [
        ["Q_vcmp_gt_VsfVsf", "V_vmux_QVV", "V_vmux_QVV", "Vw_vadd_VwVw"]
    ]
    # f16 rows: the widening (and for argmax the shuffle that puts the elements in order)
    # and the fold of each half.
    assert per_vector(reduce.make_kernel(4, 64, dtype=F16)) == [3 + 2 * 1]
    assert per_vector(reduce.make_kernel(4, 64, kind="argmax", dtype=F16)) == [4 + 2 * 4]
    # A whole tensor: the chunks of the stream and what is left of it, and the 32 lanes
    # combined once, by worker 0 (llama.cpp combines them after every chunk).
    for kind, loops, rotations in (("sum", [1, 1], 5), ("argmax", [4, 4], 10)):
        kernel = reduce.make_flat(1500, kind=kind)
        assert per_vector(kernel) == loops
        assert kernel.func.script().count("T.hvx.V_vror_VR") == rotations


def test_the_results_of_a_block_of_rows_are_one_dma_row():
    # 70 rows in blocks of 40: each row's number is stored to its element of the block's
    # results (one masked vmem), and the block goes to DDR as one row of 40 or 30 numbers.
    script = reduce.make_kernel(70, 37, block=40, workers=1).func.script()
    assert VTCM_F32.format("2, 64") in script  # 40 results pad to two vectors, twice
    assert script.count("T.hvx.vmem_QRIV(") == 1  # per row: its sum, to its lane
    assert re.search(r"T\.hvx\.Q_vcmp_eq_VwVw\(T\.hvx\.V_vsplat_R\(v - v_\d+\), ", script)
    block_rows = "T.min(40, 70 - (begin + t) * 40)"
    block_results = "T.address_of(Y[(begin + t) * 40]), T.address_of(y[t % 2, 0])"
    assert f"T.hexagon.dma_push({block_results}, 280, 256, {block_rows} * 4, 1)" in script
    # Up to a vector of rows needs no division: the row is the lane.
    small = reduce.make_kernel(20, 37, workers=1).func.script()
    assert "T.hvx.Q_vcmp_eq_VwVw(T.hvx.V_vsplat_R(v), " in small
    assert "// 32" not in small and "= v // 32 * 32" in script


@pytest.mark.parametrize("make", [reduce.make_kernel, cumsum.make_kernel])
def test_a_block_of_rows_is_a_workers_share_and_at_most_a_32k_slot(make):
    # 37 elements pad to 64: 256-byte f32 rows, 128 of them per 32 KiB slot.
    assert VTCM_F32.format("2, 128, 64") in make(2000, 37).func.script()
    # Fewer rows than fill the workers' slots: a block is a worker's share, so that every
    # worker has one (llama.cpp splits the rows among the threads first).
    assert VTCM_F32.format("2, 12, 64") in make(70, 37).func.script()
    assert VTCM_F32.format("2, 1, 64") in make(5, 37).func.script()
    assert VTCM_F32.format("2, 70, 64") in make(70, 37, workers=1).func.script()


def test_a_new_reduction_is_one_row_of_the_table(monkeypatch):
    # The largest element, which ggml reduces on the CPU: four functions of a state of
    # one vector, and numpy.  Rows, whole tensors, f16 and the team follow.
    largest = reduce.Reduction(
        init=lambda base: (hi.splat_f32(-np.inf),),
        fold=lambda state, v: (hi.max_f32(state[0], v),),
        merge=lambda state, later: (hi.max_f32(state[0], later[0]),),
        finish=lambda state: hi.reduce_max_f32(state[0]),
        ref=lambda x: x.max(axis=1),
    )
    monkeypatch.setitem(reduce.REDUCTIONS, "max", largest)
    for rows, cols, options in (
        (13, 100, {}),
        (70, 37, {"dtype": F16}),
        (9, 64, {"dtype": F16, "out_dtype": F32}),
        (None, 1500, {}),
        (None, 1500, {"dtype": F16, "chunk": 128}),
        (None, 300, {"out_dtype": F16, "workers": 1}),
    ):
        kernel, data, ref = reduce_case(rows, cols, kind="max", **options)
        assert_clean(kernel.check(data, ref, **reduce_tolerance(data)))
    assert reduce.make_kernel(5, 64, kind="max").name == "max_rows"
    assert reduce.make_flat(64, kind="max").name == "max"


def test_reduction_options_are_checked():
    with pytest.raises(ValueError, match="X is float32 or float16, got 'int32'"):
        reduce.make_kernel(5, 64, dtype="int32")
    with pytest.raises(ValueError, match="the result of sum is float32 or float16"):
        reduce.make_kernel(5, 64, out_dtype="int32")
    with pytest.raises(ValueError, match="the result of argmax is int32, not float32"):
        reduce.make_flat(640, kind="argmax", out_dtype=F32)
    with pytest.raises(KeyError, match="median"):
        reduce.make_kernel(5, 64, kind="median")
    with pytest.raises(ValueError, match="a tensor of 0 elements has nothing to reduce"):
        reduce.make_flat(0)
    assert reduce.out_type("argmax", F16) == "int32" and reduce.out_type("sum", F16) == F16


ARGMAX = reduce.REDUCTIONS["argmax"]


def planted_flat_argmax(**changes):
    """``argmax`` of 1500 elements with something changed in its row of the table."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setitem(reduce.REDUCTIONS, "argmax", ARGMAX._replace(**changes))
        return reduce.make_flat(1500, kind="argmax")


def _merge_taking_the_later(state, later):
    best, where, _ = state
    their_best, their_where, position = later
    greater = hi.let(hxl.hvx.Q_vcmp_gt_VsfVsf(best, their_best))  # ours only if greater
    return (
        hi.let(hxl.hvx.V_vmux_QVV(greater, best, their_best)),
        hi.let(hxl.hvx.V_vmux_QVV(greater, where, their_where)),
        position,
    )


def _fold_without_positions(state, v):
    best, where, _ = ARGMAX.fold(state, v)
    return best, where, state[2]


# What is planted in the row of the table, and the index the kernel then gives for the
# largest at 179 and 1203 (the same lane of the first chunk and of the fifth, which are
# two workers' shares).
PLANTED_ARGMAX_BUGS = {
    # Of two equal maxima the later worker's: a merge that keeps its own only if greater.
    "later_on_ties": ({"merge": _merge_taking_the_later}, 1203),
    # Every worker counts from 0: the position inside its own share.
    "base_ignored": ({"init": lambda base: ARGMAX.init(0)}, 179),
    # The positions never move on: the lane, not the element.
    "positions_stuck": ({"fold": _fold_without_positions}, 19),
}


@pytest.mark.parametrize("bug", sorted(PLANTED_ARGMAX_BUGS))
def test_planted_argmax_bug_is_caught(bug):
    changes, got = PLANTED_ARGMAX_BUGS[bug]
    n = 1500
    assert reduce.flat_layout(n) == (256, 6)
    data = reduce.inputs(None, n, kind="argmax")
    ref = reduce.reference("argmax")
    data["X"][[179, 1203]] = 60.0
    assert_clean(reduce.make_flat(n, kind="argmax").check(data, ref, rtol=0, atol=0))
    if bug == "base_ignored":  # the first of the two is at its own position in worker 0
        data["X"][179] = 0.0
    report = planted_flat_argmax(**changes).check(data, ref, rtol=0, atol=0)
    assert [f.kind for f in report.findings] == ["mismatch"], report.format()
    assert f"got {got}, expected {int(np.argmax(data['X']))}" in report.findings[0].message


def test_merging_the_states_in_another_order_than_the_elements_is_caught(monkeypatch):
    # The shares dealt in the order of the workers, the states merged from the last worker
    # down: of two equal maxima the one in the later share stays.
    n = 1500
    data = reduce.inputs(None, n, kind="argmax")
    data["X"][[179, 1203]] = 60.0
    split = hi.split
    monkeypatch.setattr(hi, "split", lambda n, worker=None, workers=None: split(n))
    kernel = reduce.make_flat(n, kind="argmax")
    report = kernel.check(data, reduce.reference("argmax"), rtol=0, atol=0)
    assert [f.kind for f in report.findings] == ["mismatch"], report.format()
    assert "got 1203, expected 179" in report.findings[0].message


def test_merging_the_states_without_the_barrier_is_a_race(monkeypatch):
    # Worker 0 reads every worker's state: without the barrier in front of it, while
    # they may still be folding their chunks.
    monkeypatch.setattr(hxl, "barrier", lambda: None)
    kernel, data, ref = reduce_case(None, 1500)
    report = kernel.check(data, ref, **reduce_tolerance(data))
    kinds = {f.kind for f in report.findings}
    assert "read_write" in kinds, report.format()
    race = next(f for f in report.findings if f.kind == "read_write")
    assert "states" in race.message and "thread 0" in race.message


def test_every_row_to_one_lane_is_caught(monkeypatch):
    # The results of a block share a vector: all of them written to lane 0 leave one.
    kernel, data, ref = reduce_case(13, 100)
    assert_clean(kernel.check(data, ref, **reduce_tolerance(data)))
    monkeypatch.setattr(hi, "store_lane", lambda view, i, value: view.vstore(0, value, count=1))
    report = reduce.make_kernel(13, 100).check(data, ref, **reduce_tolerance(data))
    # ... and the block's other results are never written.
    kinds = {f.kind for f in report.findings}
    assert {"mismatch", "uninitialized_dependency"} <= kinds, report.format()


# Rows of one vector, of several, with a partial last one; blocks of several rows.
@pytest.mark.parametrize("dtype, out_dtype", [(F32, F32), (F16, F16), (F16, F32), (F32, F16)])
@pytest.mark.parametrize("rows, cols, block", [(1, 32, None), (5, 64, None), (13, 100, 4)])
def test_cumsum(dtype, out_dtype, rows, cols, block):
    kernel = cumsum.make_kernel(rows, cols, dtype=dtype, out_dtype=out_dtype, block=block)
    data = cumsum.inputs(rows, cols, dtype=dtype, out_dtype=out_dtype)
    assert_clean(kernel.check(data, cumsum.reference, **norm_tolerance(out_dtype)))


@pytest.mark.parametrize("dtype, out_dtype", [(F32, F32), (F16, F16), (F16, F32), (F32, F16)])
@pytest.mark.parametrize("cols", [1, 31, 33, 65, 200])
def test_cumsum_of_any_width_is_exact_on_small_integers(dtype, out_dtype, cols):
    rows = 7
    x = np.random.default_rng(cols).integers(-3, 4, (rows, cols)).astype(dtype)
    kernel = cumsum.make_kernel(rows, cols, dtype=dtype, out_dtype=out_dtype, workers=2)
    data = {"X": x, "Y": np.zeros((rows, cols), out_dtype)}
    want = np.cumsum(x.astype(np.float64), axis=1).astype(out_dtype)
    assert_clean(kernel.check(data, {"Y": want}, rtol=0, atol=0))
    assert_clean(kernel.check(data, cumsum.reference, rtol=0, atol=0))


def test_cumsum_carries_in_f32_and_saturates_what_it_stores():
    # 200 * 1000 leaves the f16 range on the way up and comes back: the stored sums stop
    # at the largest f16, and the carry goes on in f32, so the way down is right again.
    cols = 400
    x = np.full((1, cols), 1000.0, F16)
    x[0, 200:] = -1000.0
    kernel = cumsum.make_kernel(1, cols, dtype=F16)
    data = {"X": x, "Y": np.zeros((1, cols), F16)}
    want = np.minimum(np.cumsum(x.astype(np.float64), axis=1), 65504.0).astype(F16)
    assert want.max() == np.float16(65504.0) and want[0, -1] == 0
    assert_clean(kernel.check(data, {"Y": want}, rtol=0, atol=0))
    assert_clean(kernel.check(data, cumsum.reference, rtol=0, atol=0))


def test_cumsum_is_thirteen_instructions_a_vector():
    # hvx_prefix_scan_f32 on v79: five shifted IEEE additions, the carry added, and its
    # last lane in every lane for the next vector (a rotation and a permute network).
    (loop,) = row_loops(cumsum.make_kernel(4, 64))
    assert loop == [*["Vsf_vadd_VsfVsf", "V_vlalign_VVR"] * 5, "Vsf_vadd_VsfVsf", *SPLAT_LAST]
    # f16 rows: widened in element order and narrowed, the two halves scanned in turn.
    (loop,) = row_loops(cumsum.make_kernel(4, 64, dtype=F16))
    assert loop.count("V_vlalign_VVR") == 10 and loop.count("V_vdelta_VV") == 2
    assert "Vh_vshuff_Vh" in loop and "Vh_vdeal_Vh" in loop


#: ``hi.splat_lane_f32(v, -1)`` as the script prints it, the outer call first.
SPLAT_LAST = ["V_vdelta_VV", "V_vror_VR"]


PLANTED_CUMSUM_BUGS = {
    # No carry: every vector starts from zero again.
    "no_carry": (lambda scan: lambda carry, v: scan(hi.zero(), v), F32, [0, 32]),
    # The carry is the vector's first lane, not its last.
    "first_lane": (
        lambda scan: lambda carry, v: (hi.splat_lane_f32(scan(carry, v)[1], 0), scan(carry, v)[1]),
        F32,
        [0, 32],
    ),
}


@pytest.mark.parametrize("bug", sorted(PLANTED_CUMSUM_BUGS))
def test_planted_cumsum_bug_is_caught(bug, monkeypatch):
    plant, dtype, first = PLANTED_CUMSUM_BUGS[bug]
    rows, cols = 3, 100
    data = cumsum.inputs(rows, cols, dtype=dtype)
    assert_clean(cumsum.make_kernel(rows, cols, dtype=dtype).check(data, cumsum.reference))
    reduce_rows = hi.row_reduce

    def planted(fn, *args, **options):
        return reduce_rows(plant(fn), *args, **options)

    monkeypatch.setattr(hi, "row_reduce", planted)
    report = cumsum.make_kernel(rows, cols, dtype=dtype).check(data, cumsum.reference)
    assert [f.kind for f in report.findings] == ["mismatch"], report.format()
    assert report.findings[0].details["first_index"] == first, report.format()


def test_cumsum_of_f16_rows_out_of_order_is_caught(monkeypatch):
    # The f16 halves of a lane-wise loop are the even and the odd elements: a scan needs
    # ordered=True (element 1 is then lane 1, not lane 0 of the second half).
    rows, cols = 3, 100
    data = cumsum.inputs(rows, cols, dtype=F16)
    reduce_rows = hi.row_reduce

    def unordered(*args, ordered, **options):
        assert ordered
        return reduce_rows(*args, ordered=False, **options)

    monkeypatch.setattr(hi, "row_reduce", unordered)
    kernel = cumsum.make_kernel(rows, cols, dtype=F16)
    report = kernel.check(data, cumsum.reference, **norm_tolerance(F16))
    # ... and the carry of a short last vector is a lane of the row's padding.
    found = {f.kind: f for f in report.findings}
    assert set(found) == {"mismatch", "uninitialized_dependency"}, report.format()
    assert found["mismatch"].details["first_index"] == [0, 1], report.format()


def test_cumsum_options_are_checked():
    with pytest.raises(ValueError, match="X is float32 or float16, got 'int32'"):
        cumsum.make_kernel(5, 64, dtype="int32")
    with pytest.raises(ValueError, match="Y is float32 or float16, got 'int8'"):
        cumsum.make_kernel(5, 64, out_dtype="int8")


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
    "sum_rows_f16": lambda: reduce.make_kernel(70, 100, dtype=F16),
    "argmax_rows": lambda: reduce.make_kernel(70, 100, kind="argmax"),
    "sum": lambda: reduce.make_flat(5000),
    "argmax_f16": lambda: reduce.make_flat(5000, kind="argmax", dtype=F16),
    "cumsum_f16_f32": lambda: cumsum.make_kernel(13, 100, dtype=F16, out_dtype=F32),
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
def test_reductions_compile_to_the_instructions_their_idioms_name():
    # One result per row: the qf32 sum, then a lane compare and a masked store.
    rows = insns(reduce.make_kernel(70, 100))
    assert {"vadd.qf32.mix", "vconv.sf.qf32", "vror", "veqw", "vS32b.qpred.ai"} <= rows
    half = insns(reduce.make_kernel(70, 100, dtype=F16))
    assert {"vmpy.sf.hf", "vmin.sf", "vmax.sf", "vconv.hf.qf32", "veqh"} <= half
    assert "vshuffh" not in half  # a sum takes the even and the odd elements as they come
    # argmax: compares, muxes and positions as words, and no float arithmetic at all.
    argmax = insns(reduce.make_kernel(70, 100, kind="argmax"))
    assert {"vgtsf", "vmux", "vaddw", "vgtw", "pred.and.n", "pred.or", "veqw"} <= argmax
    assert not {"vadd.sf.sf", "vadd.qf32.mix", "vconv.sf.qf32"} & argmax
    # Its f16 rows are widened in element order.
    assert {"vshuffh", "vmpy.sf.hf"} <= insns(reduce.make_flat(5000, kind="argmax", dtype=F16))
    # A whole tensor: the workers' partial sums are added as qf32.
    assert {"vadd.qf32", "vadd.qf32.mix"} <= insns(reduce.make_flat(5000))
    # cumsum: shifted IEEE additions, and the permute network that spreads the carry.
    assert {"vlalignb", "vadd.sf.sf", "vror", "vdelta"} <= insns(cumsum.make_kernel(13, 100))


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


# bf16 rows (llama.cpp's perf list has bf16 SWIGLU and RMS_NORM): the row loops widen
# them to f32 and round back to nearest even.
@pytest.mark.parametrize("halves", [False, True])
def test_glu_bf16_rows(halves):
    rows, cols = 5, 300
    kernel = glu.make_kernel("swiglu", rows, cols, dtype="bfloat16", halves=halves)
    data = glu.inputs(rows, cols, dtype="bfloat16", halves=halves)
    report = kernel.check(data, glu.reference("swiglu"), rtol=1e-2, atol=1e-2)
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize("weight", [None, "row"])
def test_rms_norm_bf16_rows(weight):
    rows, cols = 7, 300
    kernel = norm.make_kernel(rows, cols, kind="rms_norm", weight=weight, dtype="bfloat16")
    data = norm.inputs(rows, cols, weight=weight, dtype="bfloat16")
    report = kernel.check(data, norm.reference("rms_norm"), rtol=1e-2, atol=1e-2)
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize(("dtype", "out_dtype"), [("float32", "bfloat16"), ("bfloat16", "float32")])
def test_cpy_bf16(dtype, out_dtype):
    rows, cols = 6, 200
    kernel = cpy.make_kernel(rows, cols, dtype=dtype, out_dtype=out_dtype)
    data = elementwise.unary_inputs(rows, cols, op="cpy", dtype=dtype, out_dtype=out_dtype)
    report = kernel.check(data, elementwise.unary_reference("cpy"), rtol=0, atol=0)
    assert report.verdict == "clean", report.format()


# GET_ROWS of an f8 (e4m3) table (an n-gram table of 160 columns) and of a bf16 one,
# widened to f32 exactly.
@pytest.mark.parametrize(
    ("dtype", "cols"), [(get_rows.F8, 160), (get_rows.F8, 300), ("bfloat16", 100)]
)
def test_get_rows_f8_and_bf16(dtype, cols):
    kernel = get_rows.make_kernel(50, 7, cols, dtype=dtype, out_dtype="float32")
    data = get_rows.inputs(50, 7, cols, dtype=dtype, out_dtype="float32")
    report = kernel.check(data, get_rows.reference, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()


# CONCAT of q8_0 tensors: blocks move whole, so it is a concatenation of halfword rows.
@pytest.mark.parametrize(
    ("ne_a", "nb", "dim"), [((512, 1, 2, 16), 5, 2), ((64, 3, 2, 2), 2, 1), ((64, 3, 1, 1), 96, 0)]
)
def test_concat_q8_0(ne_a, nb, dim):
    ne_b = list(ne_a)
    ne_b[dim] = nb
    a, b, axis = concat.ggml_view(list(ne_a), ne_b, dim, fmt="q8_0")
    kernel = concat.make_kernel(a, b, axis, dtype="uint16")
    rng = np.random.default_rng(dim)
    data = {
        "A": quant.block_rows(rng.standard_normal((a[0], a[1] // 17 * 32)), "q8_0"),
        "B": quant.block_rows(rng.standard_normal((b[0], b[1] // 17 * 32)), "q8_0"),
        "Y": np.zeros(concat.out_shape(a, b, axis), np.uint16),
    }
    report = kernel.check(data, concat.reference, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()
    # the same values as concatenating the dequantized tensors
    y = quant.dequantize_rows(kernel.run(data).outputs["Y"], "q8_0")
    deq = [quant.dequantize_rows(data[s], "q8_0") for s in "AB"]
    np.testing.assert_array_equal(y, np.concatenate(deq, axis=1))
    with pytest.raises(ValueError, match="q8_0 rows are blocks of 32 values"):
        concat.ggml_view([48, 2], [48, 3], 1, fmt="q8_0")


# CPY between f32 and q4_0 (llama.cpp's perf list: [8192, 512, 2] both ways) and from q8_0.
@pytest.mark.parametrize(
    ("dtype", "out_dtype", "rows", "cols"),
    [
        ("float32", "q4_0", 3, 96),
        ("float32", "q4_0", 5, 1024),
        ("q4_0", "float32", 4, 256),
        ("q8_0", "float32", 3, 160),
    ],
)
def test_cpy_quantized(dtype, out_dtype, rows, cols):
    kernel = cpy.make_kernel(rows, cols, dtype=dtype, out_dtype=out_dtype)
    data = cpy.quantized_inputs(rows, cols, dtype=dtype, out_dtype=out_dtype)
    if out_dtype == "float32":
        reference = cpy.dequantized_reference(dtype)
    else:
        reference = lambda X, **_: {"Y": quant.block_rows(X, out_dtype)}  # noqa: E731
    report = kernel.check(data, reference, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()


def test_cpy_quantized_options_are_checked():
    with pytest.raises(ValueError, match=r"cpy float32 -> q8_0: supported are"):
        cpy.make_kernel(2, 64, out_dtype="q8_0")
    with pytest.raises(ValueError, match="q4_0 rows are blocks of 32 values, got 48 columns"):
        cpy.make_kernel(2, 48, out_dtype="q4_0")


# -- layouts: batched transposes, row permutes, views, batched matmul --------------------


# ggml's cont of a 3-D tensor with its first two axes swapped: every matrix turned.
@pytest.mark.parametrize(
    ("rows", "cols", "dtype", "batch", "workers"),
    [(40, 24, F32, 3, 6), (64, 32, F16, 2, 4), (32, 48, "bfloat16", 2, 6), (5, 3, F32, 4, 2)],
)
def test_cpy_transposed_batch(rows, cols, dtype, batch, workers):
    kernel = cpy.make_transposed(rows, cols, dtype=dtype, batch=batch, workers=workers)
    data = cpy.inputs(rows, cols, dtype=dtype, transposed=True, batch=batch)
    assert_clean(kernel.check(data, cpy.transposed_reference, rtol=0, atol=0))


@pytest.mark.parametrize(("ne", "dtype"), [((64, 5, 3, 1), F32), ((40, 6, 2, 2), F16)])
def test_cpy_permuted(ne, dtype):
    kernel = cpy.make_permuted(ne, [0, 2, 1, 3], dtype=dtype)
    assert kernel.workers == 1 and kernel.session.vtcm_bytes() == 0
    rng = np.random.default_rng(1)
    rows = ne[1] * ne[2] * ne[3]
    data = {
        "X": (rng.standard_normal((rows, ne[0])) * 100).astype(dtype),
        "Y": np.zeros((ne[3] * ne[1], ne[2] * ne[0]), dtype),
    }
    report = kernel.check(data, cpy.permuted_reference(ne, [0, 2, 1, 3]), rtol=0, atol=0)
    assert_clean(report)


def test_cpy_permuted_is_one_window_per_matrix():
    script = cpy.make_permuted((64, 5, 3, 2), [0, 2, 1, 3]).func.script()
    pushes = re.findall(r"T\.hexagon\.dma_push\((.*)\)\n", script)
    assert len(pushes) == 1 and "T.hvx." not in script, script  # one push in a loop of 6
    # 5 rows of 64 elements go to every third row of Y: 3 * 64 elements apart.
    assert re.fullmatch(
        r"T\.address_of\(Y\[.*\]\), T\.address_of\(X\[.*\]\), 768, 256, .*", pushes[0]
    )
    with pytest.raises(ValueError, match=r"perm \[0, 2, 1, 3\], got \[1, 0, 2, 3\]"):
        cpy.make_permuted((64, 5, 3, 1), [1, 0, 2, 3])


# test-backend-ops' concat views: a and b as corners of larger parents (bits 1, 2, 4, 8),
# b transposed (bit 16, the GDN conv input), alone or with a view a.
GGML_CONCAT = [
    ((3, 40, 1, 1), 24, 0, 16),
    ((3, 40, 2, 1), 5, 0, 17),
    ((4, 3, 2, 2), 2, 1, 3),
    ((4, 3, 2, 2), 3, 2, 12),
    ((5, 2, 3, 1), 4, 0, 2),
    ((6, 4, 1, 2), 1, 3, 1),
]


@pytest.mark.parametrize(("ne_a", "nb", "dim", "v"), GGML_CONCAT)
def test_concat_ggml_views(ne_a, nb, dim, v):
    ne_b = list(ne_a)
    ne_b[dim] = nb
    kernel = concat.make_ggml_kernel(ne_a, ne_b, dim, v=v)
    assert kernel.workers == (6 if v & 16 else 1)
    data = concat.ggml_inputs(ne_a, ne_b, dim, v=v)
    reference = concat.ggml_kernel_reference(ne_a, ne_b, dim, v=v)
    assert_clean(kernel.check(data, reference, rtol=0, atol=0))


def test_concat_ggml_views_are_laid_out_like_test_backend_ops():
    # test_concat: a view grows its parent along axes 1, 2 (bit 1: [ne0*2, ne1*4, ne2*3, ne3])
    assert concat.side_layout([3, 8, 2, 1], 1, "a") == ("rows", [6, 32, 6, 1])
    assert concat.side_layout([3, 8, 2, 1], 16, "b") == ("turned", [8, 3, 2, 1])
    assert concat.side_layout([3, 8, 2, 1], 16, "a") == ("rows", [3, 8, 2, 1])
    with pytest.raises(ValueError, match="other axes differ"):
        concat.make_ggml_kernel([3, 8, 1, 1], [4, 9, 1, 1], 0)


# L2_NORM of the q, k or v part of a fused projection: runs of 16 rows, 16 * parts apart.
@pytest.mark.parametrize(
    ("rows", "cols", "x_view", "block"),
    [(32, 64, (64, 16, 32, 16), 2), (24, 100, (72, 4, 12, 8), 4), (6, 32, (6, 6, 6, 0), 3)],
)
def test_norm_of_a_strided_view(rows, cols, x_view, block):
    options = {"kind": "l2_norm", "weight": None, "eps": 1e-12, "x_view": x_view}
    kernel = norm.make_kernel(rows, cols, block=block, **options)
    data = norm.inputs(rows, cols, **options)
    assert data["X"].shape == (x_view[0], cols)
    assert_clean(kernel.check(data, norm.reference(**options), rtol=1e-5, atol=1e-6))


def test_norm_view_options_are_checked():
    with pytest.raises(ValueError, match=r"x_view \(40, 16, 32, 16\) reads past 40 parent rows"):
        norm.make_kernel(32, 64, kind="l2_norm", weight=None, x_view=(40, 16, 32, 16))
    with pytest.raises(ValueError, match="blocks of 3 rows straddle runs of 4 rows"):
        norm.make_kernel(8, 64, kind="l2_norm", weight=None, block=3, x_view=(16, 4, 8, 0))


# Batched mul_mat with broadcast (grouped-query attention, n=1 decode): KQ of a K cache
# stored token by token (rows a_cols apart, heads a_stride apart), KQV of rows of 2 * k.
BATCHED = [
    (40, 1, 32, 4, 2, {}),
    (20, 1, 32, 4, 2, {"a_cols": 64, "a_stride": 32}),
    (8, 1, 96, 4, 4, {"a_cols": 192}),
    (20, 2, 64, 3, 1, {"m_block": 6, "workers": 4}),
    (33, 1, 48, 2, 1, {"m_block": 8, "workers": 1}),
]


@pytest.mark.parametrize(("m", "n", "k", "batches", "ratio", "options"), BATCHED)
def test_matmul_batched(m, n, k, batches, ratio, options):
    kernel = matmul.make_batched(m, n, k, batches=batches, ratio=ratio, **options)
    layout = {key: options[key] for key in ("a_cols", "a_stride") if key in options}
    data = matmul.batched_inputs(m, n, k, batches=batches, ratio=ratio, **layout)
    reference = matmul.batched_reference(m, n, k, batches=batches, ratio=ratio, **layout)
    assert_clean(kernel.check(data, reference, rtol=1e-4, atol=1e-4))


def test_matmul_batched_options_are_checked():
    assert matmul.a_rows(20, 32, 2, 64, 32) == 20  # two heads side by side in each row
    assert matmul.a_rows(8, 96, 1, 192, 8 * 192) == 8
    with pytest.raises(ValueError, match="6 activation matrices do not share 1 weights"):
        matmul.make_batched(8, 1, 32, batches=6, ratio=4)
    with pytest.raises(ValueError, match="a row of k=32 from column 16 % 40 leaves the operand"):
        matmul.make_batched(8, 1, 32, batches=2, a_cols=40, a_stride=16)


# test-backend-ops' RMS_NORM_MUL_ROPE graph in one kernel: rms_norm of every head, times a
# weight of d, rope, and (a K cache) set_rows into f16 rows of a destination.
NORM_ROPE = [
    (3, 4, 128, {"mode": "neox", "norm_eps": 1e-6, "norm_weight": True}),
    (
        5,
        2,
        128,
        {
            "mode": "neox",
            "norm_eps": 1e-6,
            "norm_weight": True,
            "dst_rows": 12,
            "out_dtype": "float16",
        },
    ),
    (4, 2, 64, {"mode": "normal", "norm_eps": 1e-5, "dtype": "float16", "out_dtype": "float32"}),
    (
        4,
        3,
        64,
        {
            "mode": "normal",
            "n_dims": 32,
            "norm_eps": 1e-6,
            "norm_weight": True,
            "dst_rows": 6,
            "out_dtype": "bfloat16",
        },
    ),
    (3, 2, 128, {"mode": "imrope", "norm_eps": 1e-6, "norm_weight": True, "src_rows": (4, 128)}),
    (2, 2, 64, {"mode": "neox", "dtype": "float16", "out_dtype": "float32", "dst_rows": 3}),
]


@pytest.mark.parametrize("n_tokens, n_heads, d, options", NORM_ROPE)
def test_rope_fused_with_rms_norm_and_set_rows(n_tokens, n_heads, d, options):
    kernel = rope.make_kernel(n_tokens, n_heads, d, **options)
    data = rope.inputs(n_tokens, n_heads, d, **options)
    names = ("mode", "n_dims", "norm_eps")
    ref = functools.partial(
        rope.reference, n_heads=n_heads, **{k: v for k, v in options.items() if k in names}
    )
    tol = {"float32": 1e-4, "float16": 2e-3, "bfloat16": 2e-2}
    worst = max(tol[options.get("dtype", F32)], tol[options.get("out_dtype", F32)])
    assert_clean(kernel.check(data, ref, rtol=worst, atol=worst))


def test_rope_fused_operands_and_options():
    kernel = rope.make_kernel(3, 2, 64, norm_eps=1e-6, norm_weight=True, dst_rows=5)
    assert [p.name for p in kernel.func.params] == ["X", "Pos", "W", "Idx", "Y"]
    script = kernel.func.script()
    assert "Y: T.Tensor((10, 64), T.float32)" in script  # 5 destination rows of 2 heads
    # a token's heads go to the row its index names, read from VTCM: one descriptor
    assert re.search(r"dma_push\(T\.address_of\(Y\[v_\d+ \* 2, 0\]\)", script), script
    with pytest.raises(ValueError, match="norm_weight multiplies the rms_norm: give norm_eps"):
        rope.make_kernel(3, 2, 64, norm_weight=True)
    with pytest.raises(ValueError, match=r"rope rows are one of .*, got Y 'int8'"):
        rope.make_kernel(3, 2, 64, out_dtype="int8")
