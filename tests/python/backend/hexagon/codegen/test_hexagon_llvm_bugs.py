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
"""Regression tests for Hexagon LLVM backend and lowering bugs on ``qcom/sm8750``."""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import re
from pathlib import Path

import pytest
import tvm_ffi
from tvm_ffi import register_global_func

import tvm_tirx
import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.script import ir as I
from tvm_tirx.script import tirx as T


def has_hexagon_llvm():
    try:
        return tvm_tirx.runtime.enabled("llvm") and "hexagon" in tvm_tirx.codegen.llvm.get_targets()
    except Exception:  # pylint: disable=broad-except
        return False


needs_hexagon_llvm = pytest.mark.skipif(
    not has_hexagon_llvm(), reason="need LLVM with the Hexagon target"
)


@pytest.fixture(autouse=True)
def register_linker():
    name = "tvm.contrib.hexagon.link_shared"
    original_linker = tvm_ffi.get_global_func(name)

    def link_shared(so_name, _objs, _extra_args=None):
        Path(so_name).write_bytes(b"")
        return 0

    register_global_func(name, link_shared, override=True)
    try:
        yield
    finally:
        register_global_func(name, original_linker, override=True)


def _compile_sm8750(kernel_or_mod):
    tgt = tvm_tirx.target.Target("qcom/sm8750")
    if isinstance(kernel_or_mod, hxl.Kernel):
        mod = tvm_tirx.IRModule(
            {kernel_or_mod.name: kernel_or_mod.func.with_attr("tirx.noalias", True)}
        )
    else:
        mod = kernel_or_mod
    exe = tvm_tirx.compile(mod, target=tvm_tirx.target.Target(tgt, tgt))
    hex_mod = exe.mod.imports[0] if exe.mod.imports else exe.mod
    return hex_mod.inspect_source("ll"), hex_mod.inspect_source("s")


@needs_hexagon_llvm
def test_compute_scope_does_not_promote_hvx_vector_args():
    """LLVM ArgumentPromotionPass must not hoist HVX loads out of ``*_compute_``."""
    H = hxl.hvx

    @hxl.kernel(check_ir=False)
    def b1(
        KK: hxl.Tensor((128,), "float16", scope="global.vtcm"),
        OUT: hxl.Tensor((128,), "float16", scope="global.vtcm"),
    ):
        hxl.device_entry(workers=1)
        kk, out = hxl.VBuf(KK), hxl.VBuf(OUT)
        kk0 = kk.vload(0)
        kk1 = kk.vload(64)
        out.vstore(0, H.V_lo_W(H.W_vdeal_VVR(kk0, kk1, -2)))

    ll, asm = _compile_sm8750(b1)
    match = re.search(r"define internal [^\n]*@b1_compute_\(([^)]*)\)", ll)
    assert match is not None, ll
    assert "<" not in match.group(1), match.group(0)
    packets = re.findall(r"\{[^}]*\}", asm)
    call_packets = [pkt for pkt in packets if re.search(r"\b(call|jump)\s+b1_compute_\b", pkt)]
    assert call_packets, asm
    for pkt in call_packets:
        assert "vmem" not in pkt, pkt


@needs_hexagon_llvm
def test_compute_scope_with_captured_hvx_vector_stays_inline():
    """An explicit compute_scope capturing HVX vectors must not outline by value."""

    @I.ir_module
    class Module:
        @T.function
        def main(A: T.Tensor((64,), "int32"), OUT: T.Tensor((32,), "int32")):
            T.func_attr({"tirx.noalias": True})
            v0 = A[T.Ramp(0, 1, 32)]
            v1 = A[T.Ramp(32, 1, 32)]
            with T.compute_scope("inner_compute_"):
                OUT[T.Ramp(0, 1, 32)] = T.hvx.V_lo_W(T.hvx.W_vdeal_VVR(v0, v1, -2))

    ll, asm = _compile_sm8750(Module)
    assert "@inner_compute_" not in ll, ll
    assert "vdeal" in asm, asm


@needs_hexagon_llvm
def test_dynamic_triangular_loop_with_local_compiles():
    """A dynamic-bound triangular loop carrying state in ``hxl.local`` verifies in LLVM."""
    H = hxl.hvx

    @hxl.kernel(check_ir=False)
    def tri_local(
        A: hxl.Tensor((1024,), "float16", scope="global.vtcm"),
        L: hxl.Tensor((64,), "uint32", scope="global.vtcm"),
        O: hxl.Tensor((1024,), "float16", scope="global.vtcm"),
    ):
        hxl.device_entry(workers=1)
        a, l, o = hxl.VBuf(A), hxl.VBuf(L), hxl.VBuf(O)
        acc = hxl.local((32,), "int32", name="acc")
        with hxl.serial(15) as rr:
            r = rr + 1
            acc.vstore(0, H.V_vzero())
            with hxl.serial(r) as j:
                aj = a.vload(j * 64)
                x = H.V_vxor_VV(aj, H.V_vsplat_R(l.load(0)))
                cur = acc.vload(0)
                term = H.V_lo_W(H.Wqf32_vmpy_VhfVhf(H.V_vsplat_R(l.load(32 * r + j)), x))
                acc.vstore(0, H.Vqf32_vadd_Vqf32Vqf32(cur, term))
            val = acc.vload(0)
            doubled = H.Vqf32_vadd_Vqf32Vqf32(val, val)
            o.vstore(r * 64, H.Vhf_equals_Wqf32(H.W_vcombine_VV(H.V_vzero(), doubled)))

    ll, asm = _compile_sm8750(tri_local)
    assert "@tri_local_compute_" in ll
    assert "vadd" in asm


@needs_hexagon_llvm
def test_custom_pitch_rows_lowers_with_runtime_stride():
    """Custom-pitch ``hxl.Rows`` flattens to ``r0 * pitch + c0`` with no residual div/mod."""

    @hxl.kernel()
    def stream_pitch(
        X: hxl.Tensor((128, 515), "float16"),
        O: hxl.Tensor((128, 128), "float16"),
        c0: "int32",
        n_t: "int32",
    ):
        hxl.device_entry(workers=1)
        xr = hxl.vtcm((64, 64), "float16", stages=2, name="xr")
        yt = hxl.vtcm((64, 64), "float16", stages=2, name="yt")
        x_nt = n_t + 3
        nblk = n_t // 64

        def load_src(b):
            return hxl.Rows(X, (), c0, 64, b * 64, 64, x_nt, 1)

        def store_dst(b):
            return hxl.rows(O, b * 64, 64, cols=(c0, 64))

        def compute(_b, ins, outs):
            with hxl.serial(64) as i:
                outs[0].vstore(i, 0, ins[0].vload(i, 0))

        hxl.stream(nblk, loads=[(xr, load_src)], stores=[(yt, store_dst)], compute=compute)

    tgt = tvm_tirx.target.Target("qcom/sm8750")
    pipeline, _, _ = tvm_tirx.tirx.compilation_pipeline.tirx_pipeline(prepare_only=True, target=tgt)
    lowered = pipeline(tvm_tirx.IRModule({"stream_pitch": stream_pitch.func}))
    script = lowered["stream_pitch"].script()
    assert "515" not in script.split("dma_push", 1)[1], script
    ll, _ = _compile_sm8750(stream_pitch)
    assert "@stream_pitch_compute_" in ll
