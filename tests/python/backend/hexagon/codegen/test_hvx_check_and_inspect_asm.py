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
"""Tests for Batch 3: static HVX format checker (``hvx_check``) and ``inspect_asm``."""

import json
import subprocess
import sys

import pytest

from tvm_tirx.backend.hexagon import codegen_c, hvx_check, inspect_asm, linker
from tvm_tirx.backend.hexagon import lite as hxl
from tvm_tirx.backend.hexagon.kernels import flash_attn, hadamard, matmul, norm, softmax
from tvm_tirx.backend.hexagon.lite import idioms as hi

F32 = "float32"
F16 = "float16"


# -- Static HVX format checker ------------------------------------------------


def test_hvx_check_catches_direct_qf32_and_qf16_mismatches():
    # Feeding raw qf32 into an IEEE Vsf_* instruction.
    with pytest.raises(hxl.HVXFormatError, match=r"Vsf_vadd_VsfVsf.*expects sf, got qf32"):

        @hxl.kernel()
        def bad_qf32_as_sf(X: hxl.Tensor((1, 32), F32), Y: hxl.Tensor((1, 32), F32)):
            x = hxl.vtcm((1, 32), F32)
            y = hxl.vtcm((1, 32), F32)
            hxl.device_entry(workers=1)
            hi.copy(hxl.rows(x, 0, 1), hxl.rows(X, 0, 1))
            q = hxl.hvx.Vqf32_vadd_VsfVsf(x.vload(0, 0), x.vload(0, 0))
            y.vstore(0, 0, hxl.hvx.Vsf_vadd_VsfVsf(q, x.vload(0, 0)))
            hi.copy(hxl.rows(Y, 0, 1), hxl.rows(y, 0, 1))

    # Feeding IEEE sf into Vsf_equals_Vqf32 (which expects qf32).
    with pytest.raises(hxl.HVXFormatError, match=r"Vsf_equals_Vqf32.*expects qf32, got sf"):

        @hxl.kernel()
        def bad_sf_as_qf32(X: hxl.Tensor((1, 32), F32), Y: hxl.Tensor((1, 32), F32)):
            x = hxl.vtcm((1, 32), F32)
            y = hxl.vtcm((1, 32), F32)
            hxl.device_entry(workers=1)
            hi.copy(hxl.rows(x, 0, 1), hxl.rows(X, 0, 1))
            y.vstore(0, 0, hxl.hvx.Vsf_equals_Vqf32(x.vload(0, 0)))
            hi.copy(hxl.rows(Y, 0, 1), hxl.rows(y, 0, 1))

    # Feeding raw qf16 into an IEEE Vhf_* instruction.
    with pytest.raises(hxl.HVXFormatError, match=r"Vhf_vadd_VhfVhf.*expects hf, got qf16"):

        @hxl.kernel()
        def bad_qf16_as_hf(X: hxl.Tensor((1, 64), F16), Y: hxl.Tensor((1, 64), F16)):
            x = hxl.vtcm((1, 64), F16)
            y = hxl.vtcm((1, 64), F16)
            hxl.device_entry(workers=1)
            hi.copy(hxl.rows(x, 0, 1), hxl.rows(X, 0, 1))
            q = hxl.hvx.Vqf16_vadd_VhfVhf(x.vload(0, 0), x.vload(0, 0))
            y.vstore(0, 0, hxl.hvx.Vhf_vadd_VhfVhf(q, x.vload(0, 0)))
            hi.copy(hxl.rows(Y, 0, 1), hxl.rows(y, 0, 1))


def test_hvx_check_catches_loop_carried_qf32_as_sf_and_qf_to_ddr():
    # Exact Stage 1C failure pattern: acc initialized to zero, written as qf32 in loop,
    # then read on the next iteration as IEEE sf.
    with pytest.raises(hxl.HVXFormatError, match=r"Vsf_vadd_VsfVsf.*expects sf, got qf32"):

        @hxl.kernel()
        def bad_loop_acc(X: hxl.Tensor((4, 32), F32), Y: hxl.Tensor((1, 32), F32)):
            x = hxl.vtcm((4, 32), F32)
            y = hxl.vtcm((1, 32), F32)
            hxl.device_entry(workers=1)
            hi.copy(hxl.rows(x, 0, 4), hxl.rows(X, 0, 4))
            acc = hxl.local((32,), F32)
            acc.vstore(0, hxl.hvx.V_vzero())
            with hxl.serial(4) as r:
                cur = acc.vload(0)
                nxt = hxl.hvx.Vsf_vadd_VsfVsf(cur, x.vload(r, 0))
                # Bug: stores qf32 back into acc without converting!
                acc.vstore(0, hxl.hvx.Vqf32_vadd_VsfVsf(nxt, x.vload(r, 0)))
            y.vstore(0, 0, acc.vload(0))
            hi.copy(hxl.rows(Y, 0, 1), hxl.rows(y, 0, 1))

    # DMA-ing a VTCM buffer holding exclusively raw qf32 directly to a float32 DDR tensor.
    with pytest.raises(hxl.HVXFormatError, match=r"qf_to_ddr"):

        @hxl.kernel()
        def bad_qf_dma(X: hxl.Tensor((1, 32), F32), Y: hxl.Tensor((1, 32), F32)):
            x = hxl.vtcm((1, 32), F32)
            y = hxl.vtcm((1, 32), F32)
            hxl.device_entry(workers=1)
            hi.copy(hxl.rows(x, 0, 1), hxl.rows(X, 0, 1))
            y.vstore(0, 0, hxl.hvx.Vqf32_vadd_VsfVsf(x.vload(0, 0), x.vload(0, 0)))
            hi.copy(hxl.rows(Y, 0, 1), hxl.rows(y, 0, 1))


def test_hvx_check_allows_valid_reuse_and_production_kernels():
    # Reusing a local buffer across qf32 and sf phases with strong updates has zero false positives.
    @hxl.kernel()
    def valid_reuse(X: hxl.Tensor((4, 32), F32), Y: hxl.Tensor((4, 32), F32)):
        x = hxl.vtcm((4, 32), F32)
        y = hxl.vtcm((4, 32), F32)
        hxl.device_entry(workers=1)
        hi.copy(hxl.rows(x, 0, 4), hxl.rows(X, 0, 4))
        tmp = hxl.local((32,), F32)
        with hxl.serial(4) as r:
            v = x.vload(r, 0)
            tmp.vstore(0, hxl.hvx.Vqf32_vadd_VsfVsf(v, v))
            sf = hxl.hvx.Vsf_equals_Vqf32(tmp.vload(0))
            tmp.vstore(0, sf)
            y.vstore(r, 0, hxl.hvx.Vsf_vadd_VsfVsf(tmp.vload(0), v))
        hi.copy(hxl.rows(Y, 0, 4), hxl.rows(y, 0, 4))

    assert hvx_check.inspect_hvx_formats(valid_reuse.func) == []

    # Production kernels must all pass with zero findings.
    kernels = [
        matmul.make_w8a8_kernel(None, 128, 64, weights="q4_0", nc=2, m_block=64, workers=6),
        matmul.make_decode_kernel(None, 192, 64, weights="q4_0", max_m=4, workers=6),
        matmul.make_decode_kernel(None, 192, 64, weights="f16", max_m=4, k_chunk=1, workers=6),
        flash_attn.make_ggml_kernel(64, 2, 4, bc=128, m_block=32, workers=6),
        hadamard.make_kernel(4, 128, workers=2),
        norm.make_kernel(4, 128, workers=2),
        softmax.make_kernel(4, 128, workers=2),
    ]
    for k in kernels:
        assert hvx_check.inspect_hvx_formats(k.func) == [], k.name

    # Opt-out flag works when intentionally bypassing static checks.
    @hxl.kernel(check_hvx_formats=False)
    def opt_out(X: hxl.Tensor((1, 32), F32), Y: hxl.Tensor((1, 32), F32)):
        x = hxl.vtcm((1, 32), F32)
        y = hxl.vtcm((1, 32), F32)
        hxl.device_entry(workers=1)
        hi.copy(hxl.rows(x, 0, 1), hxl.rows(X, 0, 1))
        q = hxl.hvx.Vqf32_vadd_VsfVsf(x.vload(0, 0), x.vload(0, 0))
        y.vstore(0, 0, hxl.hvx.Vsf_vadd_VsfVsf(q, x.vload(0, 0)))
        hi.copy(hxl.rows(Y, 0, 1), hxl.rows(y, 0, 1))

    assert len(hvx_check.inspect_hvx_formats(opt_out.func)) == 1


# -- Agent ASM inspector ------------------------------------------------------

_SAMPLE_DISASM = """\
00001000 <__tirx_demo_p0_body>:
    1000: { allocframe(#256)
            r0 = memw(r1+#0) }
    1008: { loop1(0x1010,#4)
            v0 = #0 }
    1010: { loop0(0x1018,#64)
            r2 = memw(r29+#8) }
    1018: { v1 = vmem(r4++#1)
            r3 = memw(r5+#4)
            vmem(r29+#0) = v2 }
    1024: { v2 = vmem(r29+#0)
            v0.qf32 = vadd(v0.qf32,v1.sf) } :endloop0
    1030: { vmem(r6++#1) = v0 } :endloop1
    1034: { dealloc_return }

00002000 <__tirx_demo_hmx0_body>:
    2000: { allocframe(#0)
            bias = mxmem2(r0) }
    2008: { mxclracc }
    200c: { activation.ub = mxmem(r1,r2):deep:cm
            weight.b = mxmem(r3,r4):deep }
    2014: { cvt.ub = acc(r5) }
    2018: { mxmem(r6,r7):cm = cvt }
    201c: { dealloc_return }
"""


def test_inspect_asm_parses_loops_spills_and_hmx(tmp_path):
    reports = inspect_asm.analyze_disassembly(_SAMPLE_DISASM)
    assert len(reports) == 2

    p0 = reports[0]
    assert p0.name == "__tirx_demo_p0_body"
    assert p0.stack_frame_bytes == 256
    assert p0.total_packets == 7
    assert p0.stack_vmem_stores == 1
    assert p0.stack_vmem_loads == 1
    assert len(p0.loops) == 2
    lp1, lp0 = p0.loops
    assert lp1.kind == "loop1" and lp1.trip_count == 4 and lp1.packets == 4 and lp1.nested_loop0
    assert lp0.kind == "loop0" and lp0.trip_count == 64 and lp0.packets == 2
    assert lp0.stack_vmem_stores == 1 and lp0.stack_vmem_loads == 1
    assert lp0.non_stack_scalar_loads == 1 and lp0.stack_scalar_loads == 0

    hmx_fn = reports[1]
    assert hmx_fn.name == "__tirx_demo_hmx0_body"
    assert hmx_fn.stack_frame_bytes == 0
    assert hmx_fn.hmx_insns == 6

    md = inspect_asm.format_report(reports)
    assert "__tirx_demo_p0_body" in md and "loop0" in md and "0x1018..0x1024" in md

    # CLI --text --json smoke test.
    txt_file = tmp_path / "sample.s"
    txt_file.write_text(_SAMPLE_DISASM)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tvm_tirx.backend.hexagon.inspect_asm",
            str(txt_file),
            "--text",
            "--regex",
            "hmx0",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert len(data) == 1 and data[0]["name"] == "__tirx_demo_hmx0_body"
    assert data[0]["hmx_insns"] == 6


def test_sdk_inspect_asm_on_compiled_object(tmp_path):
    try:
        cc = codegen_c.find_hexagon_clang()
        objdump = inspect_asm.find_objdump()
    except FileNotFoundError:
        pytest.skip("hexagon-clang / hexagon-llvm-objdump not available")

    k = matmul.make_w8a8_kernel(None, 128, 64, weights="q4_0", nc=2, m_block=64, workers=6)
    objs = linker.export_objects(
        {"w8a8_inspect": k}, tmp_path, target="qcom/sm8750", backend="c", clang=cc
    )
    reports = inspect_asm.inspect_object(
        objs[0], symbol_regex=r"w8a8_inspect", mcpu="hexagonv79", objdump=objdump
    )
    assert reports
    assert any(fn.loops for fn in reports)
    assert any(fn.hvx_insns > 0 for fn in reports)
