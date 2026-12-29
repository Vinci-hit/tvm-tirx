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
"""Tests for Batch 2 agent primitives: VTCM arena views, irregular DMA, loops, escape hatches."""

import re

import numpy as np
import pytest

from tvm_tirx.backend.hexagon import codegen_c, linker
from tvm_tirx.backend.hexagon import lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

F32 = "float32"
I32 = "int32"
U8 = "uint8"


def test_vtcm_arena_multi_view_harness_and_alias_safe_codegen():
    """Aliased typed views share one VTCM pool at zero extra VTCM cost and drop __restrict__."""

    @hxl.kernel()
    def arena_kernel(
        X: hxl.Tensor((4, 32), F32),
        Y: hxl.Tensor((4, 32), F32),
    ):
        pool = hxl.vtcm_arena(4096, align=2048, name="pool")
        vf = pool.view_as((4, 32), F32, byte_offset=0, name="vf")
        vu = pool.view_as((4, 128), U8, byte_offset=1024, name="vu")
        vout = pool.view_as((4, 32), F32, byte_offset=1024, name="vout")
        hxl.device_entry(workers=2)
        with hxl.leader():
            hi.copy(hxl.rows(vf, 0, 4), hxl.rows(X, 0, 4))
        hxl.barrier()
        with hxl.parallel(4) as r:
            v = vf.vload(r, 0)
            vout.vstore(r, 0, hxl.hvx.Vsf_vadd_VsfVsf(v, v))
        hxl.barrier()
        with hxl.leader():
            # Copy through byte-aliased view `vu` at the same offset as `vout`.
            hxl.dma_2d(
                hxl.address_of(Y[0, 0]),
                vu.ptr(0, 0),
                128,
                128,
                128,
                4,
            )
            hxl.hexagon.dma_wait(0)
        hxl.barrier()

    # Zero extra VTCM charged for the three aliased views (only the 4096 B pool + align pad).
    assert arena_kernel.session.vtcm_bytes() == hxl.vtcm_bytes((4096,), U8, align=2048)

    rng = np.random.default_rng(3)
    x = rng.uniform(-2.0, 2.0, (4, 32)).astype(np.float32)
    report = arena_kernel.check({"X": x, "Y": np.zeros_like(x)}, {"Y": x * 2.0})
    report.require_clean()

    c_src = codegen_c.emit_c({"arena": arena_kernel})
    # Sibling views of the same VTCM pool captured into the worker must not both be __restrict__.
    worker_body = re.search(r"static int __tirx_arena_p0_body\(([^)]*)\)", c_src)
    assert worker_body is not None, c_src
    sig = worker_body.group(1)
    assert "float* vf" in sig and "__restrict__ vf" not in sig
    assert "float* vout" in sig and "__restrict__ vout" not in sig


def test_vtcm_view_as_detects_bounds_and_cross_view_races():
    with pytest.raises(ValueError, match="exceeding"):

        @hxl.kernel()
        def oob_view(X: hxl.Tensor((1, 32), F32)):
            pool = hxl.vtcm_arena(256, align=128)
            pool.view_as((4, 32), F32, byte_offset=128)  # 128 + 512 > 256
            hxl.device_entry(workers=1)

    with pytest.raises(ValueError, match="multiple of alignment"):

        @hxl.kernel()
        def bad_align(X: hxl.Tensor((1, 32), F32)):
            pool = hxl.vtcm_arena(512, align=128)
            pool.view_as((1, 32), F32, byte_offset=64)
            hxl.device_entry(workers=1)

    @hxl.kernel()
    def racy_alias(X: hxl.Tensor((2, 32), F32), Y: hxl.Tensor((2, 32), F32)):
        pool = hxl.vtcm_arena(1024, align=128)
        a = pool.view_as((2, 32), F32, byte_offset=0)
        b = pool.view_as((2, 32), F32, byte_offset=0)
        hxl.device_entry(workers=2)
        with hxl.leader():
            hi.copy(hxl.rows(a, 0, 2), hxl.rows(X, 0, 2))
        # Missing barrier: worker 1 reads aliased view `b` without ordering after worker 0's DMA!
        with hxl.parallel(2) as r:
            v = b.vload(r, 0)
            b.vstore(r, 0, v)
        hxl.barrier()
        with hxl.leader():
            hi.copy(hxl.rows(Y, 0, 2), hxl.rows(a, 0, 2))
        hxl.barrier()

    x = np.ones((2, 32), dtype=np.float32)
    report = racy_alias.run({"X": x, "Y": np.zeros_like(x)}).report
    assert report.verdict == "error"
    assert any(f.kind in ("write_read", "read_write", "write_write") for f in report.findings)


def test_irregular_dma_1d_and_vscatter_harness():
    """1-D byte-addressed DMA and ``hxl.vscatter`` + ``hxl.scatter_release`` work end-to-end."""

    @hxl.kernel()
    def scatter_and_dma1d(
        X: hxl.Tensor((32,), I32),
        Y: hxl.Tensor((32,), I32),
    ):
        src = hxl.vtcm((32,), I32, name="src")
        dst = hxl.vtcm((32,), I32, name="dst")
        hxl.device_entry(workers=1)
        hxl.l2fetch(hxl.address_of(X[0]), 128)
        hxl.dma_1d(src.ptr(0), hxl.address_of(X[0]), 128)
        hxl.hexagon.dma_wait(0)
        v = src.vload(0)
        # Reverse the 32 lanes via vscatter.
        offsets = hi.const_vec([4 * (31 - i) for i in range(32)])
        hxl.vscatter(hxl.rows(dst, 0, 1), offsets, v)
        hxl.scatter_release(dst.ptr(0))
        hxl.dma_1d(hxl.address_of(Y[0]), dst.ptr(0), 128)
        hxl.hexagon.dma_wait(0)

    x = np.arange(32, dtype=np.int32)
    report = scatter_and_dma1d.check({"X": x, "Y": np.zeros_like(x)}, {"Y": x[::-1]})
    report.require_clean()

    c_src = codegen_c.emit_c({"sc1d": scatter_and_dma1d})
    assert "Q6_l2fetch_AR(" in c_src
    assert "Q6_vscatter_RMVwV(" in c_src
    assert "tirx_hexagon_scatter_release(" in c_src
    assert "tirx_hexagon_dma_push(" in c_src


def test_first_class_loop_controls_and_escape_hatches():
    # Escape hatches are rejected unless allow_extern=True is opted in.
    with pytest.raises(hxl.ContractError, match="extern_call"):

        @hxl.kernel()
        def disallowed(X: hxl.Tensor((1, 32), I32)):
            hxl.device_entry(workers=1)
            hxl.inline_asm("nop")

    # Even with allow_extern=True, DDR load/store rules remain enforced.
    with pytest.raises(hxl.ContractError, match="ddr_load"):

        @hxl.kernel(allow_extern=True)
        def bad_ddr(X: hxl.Tensor((1, 32), I32)):
            buf = hxl.vtcm((32,), I32)
            hxl.device_entry(workers=1)
            buf.store(0, X[0, 0])

    @hxl.kernel(allow_extern=True)
    def controlled_kernel(X: hxl.Tensor((4, 32), I32), Y: hxl.Tensor((4, 32), I32)):
        buf = hxl.vtcm((4, 32), I32, name="buf")
        hxl.device_entry(workers=1)
        hi.copy(hxl.rows(buf, 0, 4), hxl.rows(X, 0, 4))
        with hxl.outlined():
            with hxl.serial(4, unroll=2, pipeline=False) as r:
                v = buf.vload(r, 0)
                first = hxl.hvx.R_vextract_VR(v, 0)
                doubled = hxl.inline_asm_expr("%0 = add(%1, %1)", "=r", ("r", first), dtype="int32")
                hxl.inline_asm("nop", clobbers="")
                s = hxl.extern("Q6_R_add_RR", doubled, hxl.int32(1), dtype="int32", pure=True)
                buf.vstore(r, 0, hxl.hvx.Vw_vadd_VwVw(v, hxl.hvx.V_vsplat_R(s)))
        hi.copy(hxl.rows(Y, 0, 4), hxl.rows(buf, 0, 4))

    c_src = codegen_c.emit_c({"ctrl": controlled_kernel})
    assert "static __attribute__((noinline)) void __tirx_ctrl_o0(" in c_src
    assert "#pragma clang loop pipeline(disable)\n" in c_src
    assert "#pragma clang loop unroll_count(2)\n" in c_src
    assert '__asm__ __volatile__("%0 = add(%1, %1)" : "=r"(' in c_src
    assert '__asm__ __volatile__("nop");' in c_src
    assert "Q6_R_add_RR(" in c_src


def test_sdk_hexagon_clang_compiles_batch2_primitives(tmp_path):
    try:
        cc = codegen_c.find_hexagon_clang()
    except FileNotFoundError:
        pytest.skip("hexagon-clang not available")

    @hxl.kernel(allow_extern=True)
    def all_primitives(X: hxl.Tensor((4, 32), I32), Y: hxl.Tensor((4, 32), I32)):
        pool = hxl.vtcm_arena(4096, align=2048)
        src = pool.view_as((4, 32), I32, byte_offset=0, name="src")
        dst = pool.view_as((4, 32), I32, byte_offset=1024, name="dst")
        hxl.device_entry(workers=2)
        with hxl.leader():
            hxl.l2fetch(hxl.address_of(X[0, 0]), 128, height=4, stride_bytes=128)
            hxl.dma_2d(src.ptr(0, 0), hxl.address_of(X[0, 0]), 128, 128, 128, 4)
            hxl.hexagon.dma_wait(0)
        hxl.barrier()
        with hxl.parallel(4, outline=True) as r:
            v = src.vload(r, 0)
            off = hi.const_vec([4 * i for i in range(32)])
            hxl.vscatter(hxl.rows(dst, r, 1), off, v)
            hxl.scatter_release(dst.ptr(r, 0))
            val = hxl.inline_asm_expr("%0 = add(%1, #1)", "=r", r, dtype="int32")
            dst.vstore(r, 0, hxl.hvx.Vw_vadd_VwVw(dst.vload(r, 0), hxl.hvx.V_vsplat_R(val)))
        hxl.barrier()
        with hxl.leader():
            hxl.dma_1d(hxl.address_of(Y[0, 0]), dst.ptr(0, 0), 512)
            hxl.hexagon.dma_wait(0)
        hxl.barrier()

    objs = linker.export_objects(
        {"batch2_all": all_primitives},
        tmp_path,
        target="qcom/sm8750",
        backend="c",
        clang=cc,
        extra_cflags=["-Wall", "-Wextra", "-Wno-unused-parameter"],
    )
    assert len(objs) == 1 and objs[0].is_file() and objs[0].stat().st_size > 0
