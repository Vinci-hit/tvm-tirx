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
"""Tests for inline HMX IR (``hxl.hmx_task`` + ``hxl.hmx.*``) across harness and C codegen."""

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tvm_tirx.backend.hexagon import codegen_c, hmx, linker
from tvm_tirx.backend.hexagon import lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

F16 = "float16"
U8 = "uint8"
I8 = "int8"


def _make_inline_fp16_kernel(nr: int, nc: int, nd: int, *, workers: int = 2):
    @hxl.kernel()
    def inline_fp16_mm(
        A: hxl.Tensor((nr * nd, 1024), F16),
        W: hxl.Tensor((nc * nd, 1024), F16),
        S: hxl.Tensor((1, 256), U8),
        Y: hxl.Tensor((nr * nc, 1024), F16),
    ):
        act = hxl.hmx_tiles(nr * nd, name="act")
        wt = hxl.hmx_tiles(nc * nd, name="wt")
        out = hxl.hmx_tiles(nr * nc, name="out")
        scales = hxl.vtcm((1, 256), U8, align=256, name="scales")
        hxl.device_entry(workers=workers)
        with hxl.leader():
            hi.copy(hxl.rows(act, 0, nr * nd), hxl.rows(A, 0, nr * nd))
            hi.copy(hxl.rows(wt, 0, nc * nd), hxl.rows(W, 0, nc * nd))
            hi.copy(hxl.rows(scales, 0, 1), hxl.rows(S, 0, 1))
        hxl.barrier()
        with hxl.leader():
            with hxl.hmx_task():
                hxl.hmx.bias_hf(scales.ptr(0, 0))
                with hxl.serial(nr) as r:
                    with hxl.serial(nc) as c:
                        hxl.hmx.clear_hf()
                        hxl.hmx.dot_hf(act.ptr(r * nd, 0), wt.ptr(c * nd, 0), nd)
                        hxl.hmx.store_hf(out.ptr(r * nc + c, 0))
            hxl.hmx_pop()
            hi.copy(hxl.rows(Y, 0, nr * nc), hxl.rows(out, 0, nr * nc))
        hxl.barrier()

    return inline_fp16_mm


def _make_inline_fused_acc_kernel(nr: int, nc: int, nd: int):
    """Fused in-place ``O = D @ O + A @ W`` written directly in inline HMX IR (no C shim)."""

    @hxl.kernel()
    def inline_fused_acc(
        D: hxl.Tensor((nr, 1024), F16),
        A: hxl.Tensor((nr * nd, 1024), F16),
        W: hxl.Tensor((nc * nd, 1024), F16),
        S: hxl.Tensor((1, 256), U8),
        Out: hxl.Tensor((nr * nc, 1024), F16),
    ):
        diag = hxl.hmx_tiles(nr, name="diag")
        act = hxl.hmx_tiles(nr * nd, name="act")
        wt = hxl.hmx_tiles(nc * nd, name="wt")
        out = hxl.hmx_tiles(nr * nc, name="out")
        scales = hxl.vtcm((1, 256), U8, align=256, name="scales")
        hxl.device_entry(workers=1)
        hi.copy(hxl.rows(diag, 0, nr), hxl.rows(D, 0, nr))
        hi.copy(hxl.rows(act, 0, nr * nd), hxl.rows(A, 0, nr * nd))
        hi.copy(hxl.rows(wt, 0, nc * nd), hxl.rows(W, 0, nc * nd))
        hi.copy(hxl.rows(out, 0, nr * nc), hxl.rows(Out, 0, nr * nc))
        hi.copy(hxl.rows(scales, 0, 1), hxl.rows(S, 0, 1))
        with hxl.hmx_task():
            hxl.hmx.bias_hf(scales.ptr(0, 0))
            with hxl.serial(nr) as r:
                with hxl.serial(nc) as c:
                    hxl.hmx.clear_hf()
                    hxl.hmx.dot_hf(diag.ptr(r, 0), out.ptr(r * nc + c, 0), 1)
                    hxl.hmx.dot_hf(act.ptr(r * nd, 0), wt.ptr(c * nd, 0), nd)
                    hxl.hmx.store_hf(out.ptr(r * nc + c, 0))
        hxl.hmx_pop()
        hi.copy(hxl.rows(Out, 0, nr * nc), hxl.rows(out, 0, nr * nc))

    return inline_fused_acc


def _make_inline_w8a8_kernel(nr64: int, nc: int, nk: int):
    """Paired 64-col + optional trailing 32-col W8A8 int8 HMX in pure inline HMX IR."""
    assert nk <= 32
    n_pairs = nc // 2
    has_odd = nc & 1

    @hxl.kernel()
    def inline_w8a8(
        A: hxl.Tensor((nr64 * nk, 2048), U8),
        W: hxl.Tensor((nc * nk, 1024), I8),
        B: hxl.Tensor((nc * 2, 256), U8),
        Y: hxl.Tensor((nr64 * nc * 2, 2048), U8),
    ):
        act = hxl.vtcm((nr64 * nk, 2048), U8, align=2048, name="act")
        wt = hxl.vtcm((nc * nk, 1024), I8, align=2048, name="wt")
        bias = hxl.vtcm((nc * 2, 256), U8, align=256, name="bias")
        out = hxl.vtcm((nr64 * nc * 2, 2048), U8, align=2048, name="out")
        hxl.device_entry(workers=1)
        hi.copy(hxl.rows(act, 0, nr64 * nk), hxl.rows(A, 0, nr64 * nk))
        hi.copy(hxl.rows(wt, 0, nc * nk), hxl.rows(W, 0, nc * nk))
        hi.copy(hxl.rows(bias, 0, nc * 2), hxl.rows(B, 0, nc * 2))
        c_p_hi = hxl.hmx.cvt_ctrl(0, frac_only=0, sat_mode=0, retain_acc=1)
        c_p_lo = hxl.hmx.cvt_ctrl(1, frac_only=0, sat_mode=1, retain_acc=0)
        c_s_hi = hxl.hmx.cvt_ctrl(2, frac_only=0, sat_mode=0, retain_acc=1)
        c_s_lo = hxl.hmx.cvt_ctrl(3, frac_only=0, sat_mode=1, retain_acc=0)
        with hxl.hmx_task():
            with hxl.serial(n_pairs) as p:
                j = p * 2
                hxl.hmx.bias_i8(bias.ptr(j * 2 + 0, 0), 0)
                hxl.hmx.bias_i8(bias.ptr(j * 2 + 1, 0), 1)
                hxl.hmx.bias_i8(bias.ptr((j + 1) * 2 + 0, 0), 2)
                hxl.hmx.bias_i8(bias.ptr((j + 1) * 2 + 1, 0), 3)
                with hxl.serial(nr64) as i:
                    hxl.hmx.clear_i8()
                    hxl.hmx.dot_w8a8_64c(act.ptr(i * nk, 0), wt.ptr(p * nk * 2, 0), nk)
                    o0 = (i * nc + j) * 2
                    hxl.hmx.cvt_store_u8(out.ptr(o0 + 0, 0), c_p_hi)
                    hxl.hmx.cvt_store_u8(out.ptr(o0 + 1, 0), c_p_lo)
                    hxl.hmx.cvt_store_u8(out.ptr(o0 + 2, 0), c_s_hi)
                    hxl.hmx.cvt_store_u8(out.ptr(o0 + 3, 0), c_s_lo)
            if has_odd:
                j_last = nc - 1
                hxl.hmx.bias_i8(bias.ptr(j_last * 2 + 0, 0), 0)
                hxl.hmx.bias_i8(bias.ptr(j_last * 2 + 1, 0), 1)
                with hxl.serial(nr64) as i:
                    hxl.hmx.clear_i8()
                    hxl.hmx.dot_w8a8_32c(act.ptr(i * nk, 0), wt.ptr(j_last * nk, 0), nk)
                    o0 = (i * nc + j_last) * 2
                    hxl.hmx.cvt_store_u8(out.ptr(o0 + 0, 0), c_p_hi)
                    hxl.hmx.cvt_store_u8(out.ptr(o0 + 1, 0), c_p_lo)
        hxl.hmx_pop()
        hi.copy(hxl.rows(Y, 0, nr64 * nc * 2), hxl.rows(out, 0, nr64 * nc * 2))

    return inline_w8a8


def test_inline_hmx_fp16_harness_and_codegen():
    rng = np.random.default_rng(7)
    nr, nc, nd = 2, 2, 3
    a_mat = rng.uniform(-1.0, 1.0, (nr * 32, nd * 32)).astype(np.float16)
    w_mat = rng.uniform(-1.0, 1.0, (nd * 32, nc * 32)).astype(np.float16)
    scales = hmx.column_scales(scale=0.5, bias=0.25).reshape(1, 256)
    a_tiles = hmx.tiles_from_matrix(a_mat).reshape(nr * nd, 1024)
    w_tiles = hmx.tiles_from_matrix(w_mat, transpose=True).reshape(nc * nd, 1024)
    expected = hmx.compute(a_tiles, w_tiles, scales.reshape(-1), nr, nc, nd).reshape(nr * nc, 1024)

    kernel = _make_inline_fp16_kernel(nr, nc, nd, workers=2)
    report = kernel.check(
        {"A": a_tiles, "W": w_tiles, "S": scales, "Y": np.zeros_like(expected)},
        {"Y": expected},
        atol=1e-2,
        rtol=1e-2,
    )
    report.require_clean()

    c_src = codegen_c.emit_c({"inline_fp16": kernel})
    assert "tirx_hexagon_hmx_push_fn(" in c_src
    assert "tirx_hmx_bias_hf(" in c_src
    assert "tirx_hmx_clear_hf(" in c_src
    assert "tirx_hmx_dot_hf(" in c_src
    assert "tirx_hmx_store_hf(" in c_src
    assert "_Static_assert(sizeof(" in c_src


def test_inline_hmx_fused_acc_harness():
    rng = np.random.default_rng(11)
    nr, nc, nd = 1, 2, 2
    d_mat = np.diag(rng.uniform(0.2, 0.9, 32).astype(np.float16))
    a_mat = rng.uniform(-1.0, 1.0, (32, nd * 32)).astype(np.float16)
    w_mat = rng.uniform(-1.0, 1.0, (nd * 32, nc * 32)).astype(np.float16)
    o_init = rng.uniform(-1.0, 1.0, (32, nc * 32)).astype(np.float16)
    scales = hmx.column_scales(scale=1.0, bias=0.0).reshape(1, 256)

    d_tiles = hmx.tiles_from_matrix(d_mat).reshape(nr, 1024)
    a_tiles = hmx.tiles_from_matrix(a_mat).reshape(nr * nd, 1024)
    w_tiles = hmx.tiles_from_matrix(w_mat, transpose=True).reshape(nc * nd, 1024)
    o_tiles = hmx.tiles_from_matrix(o_init).reshape(nr * nc, 1024)
    expected = hmx.compute(
        a_tiles,
        w_tiles,
        scales.reshape(-1),
        nr,
        nc,
        nd,
        diag=d_tiles,
        acc_in=o_tiles,
    ).reshape(nr * nc, 1024)

    kernel = _make_inline_fused_acc_kernel(nr, nc, nd)
    report = kernel.check(
        {"D": d_tiles, "A": a_tiles, "W": w_tiles, "S": scales, "Out": o_tiles.copy()},
        {"Out": expected},
        atol=1e-2,
        rtol=1e-2,
    )
    report.require_clean()


def test_inline_hmx_w8a8_paired_and_odd_harness():
    rng = np.random.default_rng(19)
    nr64, nc, nk = 2, 3, 4
    act = rng.integers(0, 256, size=(nr64 * nk, 2048), dtype=np.uint8)
    wt = rng.integers(-64, 64, size=(nc * nk, 1024), dtype=np.int8)
    bias_i32 = np.zeros((nc, 2, 2, 32), dtype=np.int32)
    bias_i32[:, 0, 0, :] = 10 << 10  # hi shift = 14
    bias_i32[:, 0, 1, :] = 1 << 13
    bias_i32[:, 1, 0, :] = 18 << 10  # lo shift = 6
    bias_i32[:, 1, 1, :] = 1 << 5
    bias = bias_i32.view(np.uint8).reshape(nc * 2, 256)

    expected = hmx.compute_w8a8(act, wt, bias, nr64, nc, nk).reshape(nr64 * nc * 2, 2048)
    kernel = _make_inline_w8a8_kernel(nr64, nc, nk)
    report = kernel.check(
        {"A": act, "W": wt, "B": bias, "Y": np.zeros_like(expected)},
        {"Y": expected},
    )
    report.require_clean()

    c_src = codegen_c.emit_c({"inline_w8a8": kernel})
    assert "tirx_hmx_bias_i8(" in c_src
    assert "tirx_hmx_dot_w8a8_64c(" in c_src
    assert "tirx_hmx_dot_w8a8_32c(" in c_src
    assert "tirx_hmx_cvt_store_u8(" in c_src


def test_inline_hmx_guardrails_and_race_detection():
    with pytest.raises(RuntimeError, match="must be called inside"):

        @hxl.kernel()
        def bad_outside(X: hxl.Tensor((1, 1024), F16)):
            hxl.device_entry(workers=1)
            hxl.hmx.clear_hf()

    with pytest.raises(RuntimeError, match="cannot be nested"):

        @hxl.kernel()
        def bad_nested(X: hxl.Tensor((1, 1024), F16)):
            hxl.device_entry(workers=1)
            with hxl.hmx_task():
                with hxl.hmx_task():
                    hxl.hmx.clear_hf()

    with pytest.raises(RuntimeError, match=r"inside hxl\.hmx_task"):

        @hxl.kernel()
        def bad_barrier(X: hxl.Tensor((1, 1024), F16)):
            hxl.device_entry(workers=2)
            with hxl.hmx_task():
                hxl.barrier()

    with pytest.raises(hxl.ContractError, match="hmx_not_vtcm"):

        @hxl.kernel()
        def bad_ddr(A: hxl.Tensor((1, 1024), F16), W: hxl.Tensor((1, 1024), F16)):
            hxl.device_entry(workers=1)
            with hxl.hmx_task():
                hxl.hmx.clear_hf()
                hxl.hmx.dot_hf(hxl.address_of(A[0, 0]), hxl.address_of(W[0, 0]), 1)

    @hxl.kernel()
    def missing_pop(
        A: hxl.Tensor((1, 1024), F16),
        W: hxl.Tensor((1, 1024), F16),
        S: hxl.Tensor((1, 256), U8),
        Y: hxl.Tensor((1, 1024), F16),
    ):
        act = hxl.hmx_tiles(1)
        wt = hxl.hmx_tiles(1)
        out = hxl.hmx_tiles(1)
        scales = hxl.vtcm((1, 256), U8, align=256)
        hxl.device_entry(workers=1)
        hi.copy(hxl.rows(act, 0, 1), hxl.rows(A, 0, 1))
        hi.copy(hxl.rows(wt, 0, 1), hxl.rows(W, 0, 1))
        hi.copy(hxl.rows(scales, 0, 1), hxl.rows(S, 0, 1))
        with hxl.hmx_task():
            hxl.hmx.bias_hf(scales.ptr(0, 0))
            hxl.hmx.clear_hf()
            hxl.hmx.dot_hf(act.ptr(0, 0), wt.ptr(0, 0), 1)
            hxl.hmx.store_hf(out.ptr(0, 0))
        # Missing hxl.hmx_pop(): DMA read of out races with the still-running HMX task.
        hi.copy(hxl.rows(Y, 0, 1), hxl.rows(out, 0, 1))

    z16 = np.zeros((1, 1024), dtype=np.float16)
    scales = hmx.column_scales().reshape(1, 256)
    report = missing_pop.run({"A": z16, "W": z16, "S": scales, "Y": z16.copy()}).report
    assert report.verdict == "error"
    kinds = {f.kind for f in report.findings}
    assert "write_read" in kinds
    assert "hmx_outstanding_at_exit" in kinds


def test_sdk_hexagon_clang_compiles_inline_hmx_v79(tmp_path):
    try:
        cc = codegen_c.find_hexagon_clang()
    except FileNotFoundError:
        pytest.skip("hexagon-clang not available")
    kernels = {
        "inline_fp16": _make_inline_fp16_kernel(2, 2, 3, workers=2),
        "inline_fused": _make_inline_fused_acc_kernel(1, 2, 2),
        "inline_w8a8": _make_inline_w8a8_kernel(2, 3, 4),
    }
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
            dump = str(cand)
            break
    if dump is not None:
        dis = subprocess.run(
            [dump, "-d", "--no-show-raw-insn", "--mcpu=hexagonv79", "--mattr=+hmx", str(objs[0])],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert "mxclracc.hf" in dis
        assert "activation.hf" in dis
        assert re.search(r"\bmxclracc\b(?!\.hf)", dis)
        assert "activation.ub" in dis
        assert "cvt.ub" in dis
