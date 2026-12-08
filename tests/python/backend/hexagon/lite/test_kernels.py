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
import re
from pathlib import Path

import numpy as np
import pytest
import tvm_ffi

import tvm_tirx
import tvm_tirx.testing
from tvm_tirx.backend.hexagon.kernels import (
    elementwise,
    flash_attn,
    get_rows,
    matmul,
    norm,
    rope,
    softmax,
)

F32 = "float32"
F16 = "float16"
# Shapes include fewer blocks than workers, ragged last blocks and several vectors per row.
ROW_SHAPES = [(1, 32), (5, 64), (13, 64), (16, 128)]
# Row widths with a partial last vector: less than one f32 vector, one f16 vector + a bit,
# three f32 vectors + 4 elements.
TAIL_COLS = [7, 37, 100]


def assert_clean(report):
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize("rows, cols", ROW_SHAPES)
def test_rms_norm_mul(rows, cols):
    kernel = norm.make_kernel(rows, cols)
    assert_clean(kernel.check(norm.inputs(rows, cols), norm.reference, rtol=1e-4, atol=1e-5))


@pytest.mark.parametrize("op", sorted(elementwise.UNARY))
@pytest.mark.parametrize("rows, cols", ROW_SHAPES[1:3])
def test_unary(op, rows, cols):
    kernel = elementwise.make_unary(op, rows, cols)
    data = elementwise.unary_inputs(rows, cols)
    assert_clean(kernel.check(data, elementwise.unary_reference(op), rtol=1e-5, atol=1e-6))


@pytest.mark.parametrize("op", sorted(elementwise.BINARY))
@pytest.mark.parametrize("broadcast", [False, True])
def test_binary(op, broadcast):
    rows, cols = 11, 64
    kernel = elementwise.make_binary(op, rows, cols, broadcast=broadcast)
    data = elementwise.binary_inputs(rows, cols, broadcast=broadcast)
    assert_clean(kernel.check(data, elementwise.binary_reference(op), rtol=1e-6, atol=1e-6))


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
    assert_clean(kernel.check(data, norm.reference, rtol=tol, atol=tol))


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


@pytest.mark.parametrize("mode", rope.MODES)
@pytest.mark.parametrize("n_tokens, n_heads, d", [(5, 2, 64), (13, 3, 128)])
def test_rope(mode, n_tokens, n_heads, d):
    kernel = rope.make_kernel(n_tokens, n_heads, d, mode=mode)
    ref = functools.partial(rope.reference, mode=mode)
    # Positions up to 512: sincos loses ~|theta| * 2^-24 in its range reduction.
    assert_clean(kernel.check(rope.inputs(n_tokens, n_heads, d), ref, rtol=1e-4, atol=1e-4))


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


@needs_llvm
@pytest.mark.usefixtures("fake_hexagon_linker")
def test_get_rows_copies_compile():
    ll = get_rows.make_kernel(40, 600, 64).llvm_ir()
    assert "tirx_hexagon_dma_push" in ll and "tirx_hexagon_dma_wait" in ll
    assert "tirx_hexagon_dma_flush" in ll and "TVMBackendParallelLaunch" in ll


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
