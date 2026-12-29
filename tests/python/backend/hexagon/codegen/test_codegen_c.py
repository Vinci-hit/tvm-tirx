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
"""Tests for the Hexagon C codegen backend (TIRx -> C11 Q6_* -> SDK hexagon-clang)."""

import re
import subprocess
from pathlib import Path

import pytest

from tvm_tirx.backend.hexagon import codegen_c, linker
from tvm_tirx.backend.hexagon.kernels import elementwise, flash_attn, matmul


def test_emit_c_elementwise_single_and_team():
    k1 = elementwise.make_binary("add", 60, 128, workers=1)
    c1 = codegen_c.emit_c({"add_w1": k1})
    assert "int __tvm_ffi_add_w1(" in c1
    assert "tirx_hexagon_dma_push(" in c1
    assert "Q6_Vqf32_vadd_VsfVsf(" in c1
    assert "TVMBackendParallelLaunch(" not in c1

    k6 = elementwise.make_binary("add", 60, 128, workers=6)
    c6 = codegen_c.emit_c({"add_w6": k6})
    assert "int __tvm_ffi_add_w6(" in c6
    assert "TVMBackendParallelLaunch(" in c6
    assert "tirx_hexagon_vtcm_worker(" in c6
    assert "__restrict__" in c6


def test_emit_c_flash_attn_prefill_matches_vtcm_and_abi():
    kernel = flash_attn.make_ggml_kernel(128, 8, 4, 4096, 4096, bc=1024, workers=6)
    c_src = codegen_c.emit_c({"fa_p1": kernel})
    assert "int __tvm_ffi_fa_p1(" in c_src
    assert "TVMBackendParallelLaunch(" in c_src
    assert "TVMBackendParallelBarrier(" in c_src
    assert "tirx_hexagon_hmx_push_masked(" in c_src
    assert "tirx_hexagon_hmx_push_acc_masked(" in c_src
    assert "Q6_Vhf_vmax_VhfVhf(" in c_src
    assert "Q6_V_vmux_QVV(" in c_src
    assert "Q6_R_vextract_VR(" in c_src
    assert "__tirx_cvec_" in c_src
    # Vector memory accesses use __may_alias__ aligned/unaligned typedefs.
    assert "tirx_hvx_vec_t" in c_src
    assert "tirx_hvx_uvec_t" in c_src
    # Loop hints propagate to clang pragmas.
    assert "#pragma clang loop unroll(disable)" in c_src
    # Shared + per-worker VTCM sizes match the traced session accounting.
    m_shared = re.search(r"tirx_hexagon_vtcm_acquire\((\d+)u\)", c_src)
    m_worker = re.search(r"tirx_hexagon_vtcm_worker\((\d+)u, (\d+)u,", c_src)
    assert m_shared and m_worker
    shared_bytes = int(m_shared.group(1))
    worker_bytes = int(m_worker.group(2))
    assert shared_bytes == int(m_worker.group(1))
    assert shared_bytes + 6 * worker_bytes <= kernel.session.vtcm_bytes()


def test_emit_c_flash_attn_dynamic_shapes():
    p1_plan = flash_attn.layout(None, None, 128, bc=1024, mask=True, heads=32, kv_heads=8)
    assert (p1_plan.q_rows, p1_plan.m_tiles) == (216, 27)
    p23_plan = flash_attn.layout(None, None, 256, bc=512, mask=True, heads=24, kv_heads=4)
    assert (p23_plan.q_rows, p23_plan.m_tiles) == (192, 36)
    p4_2048 = flash_attn.layout(None, None, 64, bc=2048, mask=True, heads=64, kv_heads=8)
    assert (p4_2048.q_rows, p4_2048.m_tiles) == (71, 18)
    p4_1024 = flash_attn.layout(None, None, 64, bc=1024, mask=True, heads=64, kv_heads=8)
    assert (p4_1024.q_rows, p4_1024.m_tiles) == (144, 36)
    k_p1 = flash_attn.make_ggml_kernel(128, 8, 4, bc=1024, workers=6)
    k_p23 = flash_attn.make_ggml_kernel(256, 4, 6, bc=512, workers=6)
    c_src = codegen_c.emit_c({"fa_p1_dyn": k_p1, "fa_p23_dyn": k_p23})
    assert "int __tvm_ffi_fa_p1_dyn(" in c_src
    assert "int __tvm_ffi_fa_p23_dyn(" in c_src
    # Dynamic nq, nkv, and linear kv_head_rows unpacked from DLTensor->shape.
    assert "int32_t nq = (int32_t)__t3->shape[0];" in c_src
    assert "int32_t nkv = (int32_t)__t3->shape[1];" in c_src
    assert "int64_t __dim_kv_head_rows = __t1->shape[0];" in c_src
    assert "(__dim_kv_head_rows % 8LL) != 0" in c_src
    assert "(__dim_kv_head_rows % 4LL) != 0" in c_src
    # Cross-tensor dynamic shape checks (Q = heads * nq, V = kv_heads * kv_head_rows, Out = nq).
    assert (
        "if (__t0->shape[0] != (int64_t)(((32) * (nq)))) return -1;" in c_src
        or "if (__t0->shape[0] != (int64_t)(((nq) * (32)))) return -1;" in c_src
    )
    assert "if (__t4->shape[0] != (int64_t)(nq)) return -1;" in c_src
    # Whole-KV-block skip state, cross-head span cache, fused HMX, block-wide vcl0, and helpers.
    assert "tirx_hexagon_hmx_push_acc_masked(" in c_src
    assert "Q6_Vuw_vcl0_Vuw(" in c_src
    assert "kb_span" in c_src
    assert "static __attribute__((noinline)) void __tirx_fa_p1_dyn_o0(" in c_src
    # Outlined helpers must never take HVX_Vector params (const_vecs inline at use site), and
    # serial helpers (run_pairs / update_batch) do not take parallel group handles.
    helper_sigs = re.findall(
        r"static __attribute__\(\(noinline\)\) void (__tirx_\w+)\(([^)]*)\)", c_src
    )
    assert helper_sigs
    assert all("HVX_Vector" not in sig for _, sig in helper_sigs), helper_sigs
    assert any("TVMParallelGroupEnv" not in sig for _, sig in helper_sigs), helper_sigs
    assert "any_kept" not in c_src


@pytest.mark.parametrize("weights", ["f16", "q4_0", "q8_0"])
def test_emit_c_hmx_matmul(weights):
    kernel = matmul.make_hmx_kernel(64, 128, 64, weights=weights, workers=6)
    c_src = codegen_c.emit_c({f"mm_{weights}": kernel})
    assert f"int __tvm_ffi_mm_{weights}(" in c_src
    assert "tirx_hexagon_hmx_push(" in c_src
    assert "tirx_hexagon_hmx_pop(" in c_src


@pytest.mark.parametrize("weights", ["f16", "q4_0", "q8_0"])
def test_emit_c_dynamic_matmul_and_decode(weights):
    prefill = matmul.make_hmx_kernel(None, 128, 64, weights=weights, m_block=32, workers=6)
    decode = matmul.make_decode_kernel(None, 192, 64, weights=weights, max_m=4, workers=6)
    c_src = codegen_c.emit_c({f"mm_dyn_{weights}": prefill, f"mm_dec_{weights}": decode})
    assert f"int __tvm_ffi_mm_dyn_{weights}(" in c_src
    assert f"int __tvm_ffi_mm_dec_{weights}(" in c_src
    # Decode pre-splats activations with vdelta, keeps all accumulators in scalarized IEEE f32
    # HVX locals (no stack array, no qf32 inner-loop accumulation), and uses packed 1D pairs
    # for quantized weights and Wsf_vmpyacc for f16.
    dec_c = codegen_c.emit_c({f"mm_dec_{weights}": decode})
    assert "Q6_V_vdelta_VV(" in dec_c
    assert "HVX_Vector acc[" not in dec_c
    assert "#pragma clang loop unroll(disable)" in dec_c
    assert "Q6_Vsf_vadd_VsfVsf(" in dec_c
    assert "Q6_Vqf32_vadd_Vqf32Vqf32(" not in dec_c
    if weights != "f16":
        assert "HVX_Vector acc0;" in dec_c
        assert "Q6_V_valign_VVR(" in dec_c
        assert "Q6_Vw_vrmpyacc_VwVbVb(" in dec_c
        assert "Q6_Vsf_vmpy_VsfVsf(" in dec_c
    else:
        assert "HVX_Vector acclo0;" in dec_c
        assert "Q6_Wsf_vmpyacc_WsfVhfVhf(" in dec_c


@pytest.mark.parametrize("weights", ["q4_0", "q8_0"])
def test_emit_c_w8a8_matmul(weights):
    kernel = matmul.make_w8a8_kernel(None, 128, 64, weights=weights, nc=2, m_block=64, workers=6)
    c_src = codegen_c.emit_c({f"mm_w8a8_{weights}": kernel})
    assert f"int __tvm_ffi_mm_w8a8_{weights}(" in c_src
    assert "tirx_hexagon_hmx_push_w8a8(" in c_src
    assert "tirx_hexagon_hmx_pop(" in c_src
    assert "Q6_Vb_vasr_VhVhR_rnd_sat(" in c_src
    assert "Q6_Vw_vrmpyacc_VwVubVb(" in c_src
    assert "Q6_Ww_vunpack_Vh(" in c_src
    assert "Q6_Vqf32_vmpy_VsfRsf(" in c_src
    assert "Q6_R_vextract_VR(" in c_src
    assert "Q6_Wsf_vmpy_VhfVhf(" in c_src
    assert "#pragma clang loop pipeline(disable) unroll(disable)\n" in c_src
    # pipeline(disable) must immediately precede `for (` without interleave/vectorize pragmas.
    assert re.search(r"#pragma clang loop pipeline\(disable\) unroll\(disable\)\n\s*for \(", c_src)
    # Multi-group W8A8 (n_groups=3) disables unrolling on the group loop and accumulates in f32.
    multi = matmul.make_w8a8_kernel(None, 128, 4160, weights=weights, nc=2, m_block=64, workers=6)
    multi_c = codegen_c.emit_c({f"mm_w8a8_mg_{weights}": multi})
    assert "#pragma clang loop unroll(disable)" in multi_c
    assert "Q6_Vqf32_vadd_Vqf32Vsf(" in multi_c
    assert "Q6_Vqf32_vadd_Vqf32Vqf32(" not in multi_c
    # Split-superblock rescale + reused w_i8 activation staging (no separate x VTCM buffer).
    split_k = matmul.make_w8a8_kernel(None, 96, 2048, weights=weights, nc=3, m_block=64, workers=6)
    split_c = codegen_c.emit_c({f"mm_w8a8_split_{weights}": split_k})
    assert "w_part" in split_c
    assert "#pragma clang loop pipeline(disable) unroll(disable)\n" in split_c


def test_clang_flags_for_sm8750():
    flags = codegen_c.clang_flags_for_target("qcom/sm8750")
    assert "-mcpu=hexagonv79" in flags
    assert "-mhvx" in flags
    assert "-mhvx-length=128B" in flags
    assert "-mhmx" in flags
    assert "-fPIC" in flags
    assert "-G0" in flags


def test_sdk_hexagon_clang_compiles_flash_attn_and_matmul(tmp_path):
    try:
        cc = codegen_c.find_hexagon_clang()
    except FileNotFoundError:
        pytest.skip("hexagon-clang not available")
    kernels = {
        "fa_small": flash_attn.make_ggml_kernel(64, 1, 4, 256, 56, bc=128, workers=6),
        "fa_dyn": flash_attn.make_ggml_kernel(64, 2, 4, bc=128, m_block=32, workers=6),
        "mm_q4": matmul.make_hmx_kernel(64, 128, 64, weights="q4_0", workers=6),
        "mm_q4_dyn": matmul.make_hmx_kernel(None, 128, 64, weights="q4_0", m_block=32, workers=6),
        "mm_q4_dec": matmul.make_decode_kernel(None, 192, 64, weights="q4_0", max_m=4, workers=6),
        "mm_f16_dec": matmul.make_decode_kernel(
            None, 192, 64, weights="f16", max_m=4, k_chunk=1, workers=6
        ),
        "mm_q4_w8a8": matmul.make_w8a8_kernel(
            None, 128, 64, weights="q4_0", nc=2, m_block=64, workers=6
        ),
        "mm_q8_w8a8": matmul.make_w8a8_kernel(
            None, 128, 64, weights="q8_0", nc=2, m_block=64, workers=6
        ),
        "mm_q4_w8a8_tail": matmul.make_w8a8_kernel(
            None, 256, 64, weights="q4_0", nc=6, m_block=64, workers=6
        ),
        "mm_q4_w8a8_split": matmul.make_w8a8_kernel(
            None, 96, 2048, weights="q4_0", nc=3, m_block=64, workers=6
        ),
    }
    objs = linker.export_objects(
        kernels,
        tmp_path,
        target="qcom/sm8750",
        backend="c",
        clang=cc,
        extra_cflags=["-Wall", "-Wextra", "-Wno-unused-parameter"],
    )
    assert len(objs) == 1 and objs[0].is_file() and objs[0].stat().st_size > 0
    nm = subprocess.run(["nm", str(objs[0])], capture_output=True, text=True, check=False)
    if nm.returncode == 0:
        assert "__tvm_ffi_fa_small" in nm.stdout
        assert "__tvm_ffi_fa_dyn" in nm.stdout
        assert "__tvm_ffi_mm_q4" in nm.stdout
        assert "__tvm_ffi_mm_q4_dyn" in nm.stdout
        assert "__tvm_ffi_mm_q4_dec" in nm.stdout
        assert "__tvm_ffi_mm_f16_dec" in nm.stdout
        assert "__tvm_ffi_mm_q4_w8a8" in nm.stdout
        assert "__tvm_ffi_mm_q8_w8a8" in nm.stdout
        assert "__tvm_ffi_mm_q4_w8a8_tail" in nm.stdout
        assert "__tvm_ffi_mm_q4_w8a8_split" in nm.stdout
    # Confirm SDK clang preserves llvm.loop.pipeline.disable in LLVM IR for W8A8 rescale loops.
    target_flag = [] if Path(cc).name.startswith("hexagon-") else ["--target=hexagon"]
    ir_cmd = [
        cc,
        *target_flag,
        "-std=c11",
        "-O3",
        *codegen_c.clang_flags_for_target("qcom/sm8750"),
        *(f"-I{d}" for d in codegen_c._include_dirs()),  # pylint: disable=protected-access
        "-S",
        "-emit-llvm",
        str(objs[0].with_suffix(".c")),
        "-o",
        "-",
    ]
    ir_proc = subprocess.run(ir_cmd, capture_output=True, text=True, check=False)
    assert ir_proc.returncode == 0, ir_proc.stderr
    assert "llvm.loop.pipeline.disable" in ir_proc.stdout
