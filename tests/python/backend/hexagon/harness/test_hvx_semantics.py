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
"""Tests for the HVX semantics of the Hexagon harness."""

import numpy as np

import tvm_tirx.testing
from tvm_tirx.backend.hexagon import harness
from tvm_tirx.backend.hexagon.harness import hvx_sem
from tvm_tirx.script import tirx as T

RNG = np.random.default_rng(0)
SUPPORTED, MISSING = hvx_sem.table()


def op(name):
    return SUPPORTED[name]


def ints(dtype, n=None):
    info = np.iinfo(dtype)
    n = n or 128 // np.dtype(dtype).itemsize
    return RNG.integers(info.min, info.max, size=n, endpoint=True).astype(dtype)


def v(arr, dtype):
    return hvx_sem.raw(arr).view(dtype)


# -- coverage -----------------------------------------------------------------


def test_coverage_of_the_table():
    # Everything llama.cpp's elementwise and quantized kernels use is covered.
    for name in [
        "Vw_vadd_VwVw",
        "Vh_vsub_VhVh_sat",
        "Vsf_vadd_VsfVsf",
        "Vhf_vmpy_VhfVhf",
        "Vqf32_vadd_VsfVsf",
        "Vqf32_vmpy_VsfVsf",
        "Vsf_equals_Vqf32",
        "Vhf_equals_Wqf32",
        "Wqf32_vmpy_VhfVhf",
        "Vw_vrmpy_VubVb",
        "Ww_vmpy_VhVh",
        "Vh_vasr_VwVwR_rnd_sat",
        "Q_vcmp_gt_VhfVhf",
        "V_vmux_QVV",
        "V_valign_VVR",
        "V_vlalign_VVR",
        "V_vror_VR",
        "Vb_vshuffe_VbVb",
        "Vh_vdeal_Vh",
        "V_vsplat_R",
        "Q_vsetq_R",
        "Vw_vasl_VwR",
        "Vsf_vfmax_VsfVsf",
        "Vw_condacc_QVwVw",
        "V_lo_W",
        "W_vcombine_VV",
    ]:
        assert name in SUPPORTED, (name, MISSING.get(name))
    assert len(SUPPORTED) > 340
    # Every missing row has a reason, and stores/cache hints are not counted as missing.
    assert all(MISSING.values())
    assert "vmem_QRIV" not in MISSING and "l2fetch_AR" not in MISSING


# -- integer arithmetic --------------------------------------------------------


def test_wrapping_and_saturating_add():
    a, b = ints(np.int16), ints(np.int16)
    wide = a.astype(np.int64) + b
    np.testing.assert_array_equal(v(op("Vh_vadd_VhVh")(a, b), np.int16), wide.astype(np.int16))
    np.testing.assert_array_equal(
        v(op("Vh_vadd_VhVh_sat")(a, b), np.int16), np.clip(wide, -32768, 32767)
    )
    ua, ub = ints(np.uint8), ints(np.uint8)
    np.testing.assert_array_equal(
        v(op("Vub_vsub_VubVub_sat")(ua, ub), np.uint8),
        np.clip(ua.astype(int) - ub, 0, 255),
    )


def test_widening_puts_even_lanes_low_and_odd_lanes_high():
    a, b = ints(np.uint8), ints(np.uint8)
    out = v(op("Wh_vadd_VubVub")(a, b), np.int16)
    s = a.astype(np.int16) + b
    np.testing.assert_array_equal(out[:64], s[0::2])
    np.testing.assert_array_equal(out[64:], s[1::2])
    # Widening multiply with a splatted scalar: lane i uses byte i % 4 of Rt.
    rt = np.array([1, -2, 3, -4], dtype=np.int8).view(np.int32)[0]
    out = v(op("Wh_vmpy_VubRb")(a, rt), np.int16)
    prod = a.astype(np.int16) * np.tile([1, -2, 3, -4], 32)
    np.testing.assert_array_equal(
        np.concatenate([out[:64], out[64:]]), np.concatenate([prod[0::2], prod[1::2]])
    )


def test_widening_accumulate():
    acc = ints(np.int32, 64)
    a, b = ints(np.int16), ints(np.int16)
    out = v(op("Ww_vmpyacc_WwVhVh")(acc, a, b), np.int32)
    prod = a.astype(np.int64) * b
    want = acc.astype(np.int64) + np.concatenate([prod[0::2], prod[1::2]])
    np.testing.assert_array_equal(out, want.astype(np.int32))


def test_vrmpy_dot_products():
    a, b = ints(np.uint8), ints(np.int8)
    out = v(op("Vw_vrmpy_VubVb")(a, b), np.int32)
    want = (a.astype(np.int64) * b).reshape(32, 4).sum(axis=1)
    np.testing.assert_array_equal(out, want)


def test_shifts():
    a = ints(np.int32)
    np.testing.assert_array_equal(v(op("Vw_vasr_VwR")(a, 35), np.int32), a >> 3)  # Rt & 31
    np.testing.assert_array_equal(v(op("Vw_vasl_VwR")(a, 4), np.int32), a << 4)
    np.testing.assert_array_equal(v(op("Vuw_vlsr_VuwR")(a, 4), np.uint32), a.view(np.uint32) >> 4)
    # Narrowing shift with rounding and saturation: odd lanes from Vu, even from Vv.
    u, w = ints(np.int32), ints(np.int32)
    out = v(op("Vh_vasr_VwVwR_rnd_sat")(u, w, 8), np.int16)
    f = lambda x: np.clip((x.astype(np.int64) + 128) >> 8, -32768, 32767)  # noqa: E731
    np.testing.assert_array_equal(out[1::2], f(u))
    np.testing.assert_array_equal(out[0::2], f(w))


def test_fractional_multiply():
    a, b = ints(np.int16), ints(np.int16)
    out = v(op("Vh_vmpy_VhVh_s1_rnd_sat")(a, b), np.int16)
    want = np.clip(((a.astype(np.int64) * b * 2) + 0x8000) >> 16, -32768, 32767)
    np.testing.assert_array_equal(out, want)


# -- floating point ---------------------------------------------------------------


def test_float_and_qfloat():
    x = RNG.standard_normal(32).astype(np.float32)
    y = RNG.standard_normal(32).astype(np.float32)
    q = op("Vqf32_vmpy_VsfVsf")(x, y)
    np.testing.assert_array_equal(v(op("Vsf_equals_Vqf32")(q), np.float32), x * y)
    h = RNG.standard_normal(64).astype(np.float16)
    g = RNG.standard_normal(64).astype(np.float16)
    np.testing.assert_array_equal(
        v(op("Vhf_vadd_VhfVhf")(h, g), np.float16),
        (h.astype(np.float64) + g).astype(np.float16),
    )
    # hf * hf -> qf32 pair -> hf restores the lane order.
    pair = op("Wqf32_vmpy_VhfVhf")(h, g)
    back = v(op("Vhf_equals_Wqf32")(pair), np.float16)
    np.testing.assert_array_equal(back, (h.astype(np.float32) * g).astype(np.float16))


def test_float_int_conversions():
    f = np.array(RNG.uniform(-40000, 40000, 64), dtype=np.float16)
    trunc = v(op("Vh_equals_Vhf")(f), np.int16)
    np.testing.assert_array_equal(trunc, np.clip(np.trunc(f.astype(np.float64)), -32768, 32767))
    w = ints(np.int32)
    np.testing.assert_array_equal(v(op("Vsf_equals_Vw")(w), np.float32), w.astype(np.float32))


# -- predicates and data movement -----------------------------------------------


def test_compare_and_mux():
    a = RNG.standard_normal(64).astype(np.float16)
    b = RNG.standard_normal(64).astype(np.float16)
    q = op("Q_vcmp_gt_VhfVhf")(a, b)
    assert q.dtype == np.bool_ and q.size == 128
    assert (q[0::2] == q[1::2]).all()  # both bytes of a lane
    np.testing.assert_array_equal(v(op("V_vmux_QVV")(q, a, b), np.float16), np.maximum(a, b))
    q2 = op("Q_vcmp_gtand_QVhfVhf")(q, b, a)
    assert not q2.any()


def test_vsetq_and_masks():
    assert op("Q_vsetq_R")(5).sum() == 5
    assert op("Q_vsetq_R")(128).sum() == 0
    assert op("Q_vsetq2_R")(128).sum() == 128
    x = ints(np.int32)
    q = op("Q_vsetq_R")(8)
    np.testing.assert_array_equal(
        v(op("Vw_condacc_QVwVw")(q, x, x), np.int32)[:3], np.r_[(x[:2] * 2), x[2]]
    )


def test_align_rotate_shuffle():
    u, w = np.arange(128, dtype=np.uint8), np.arange(128, 256).astype(np.uint8)
    # valign(Vu, Vv, r) takes bytes r.. of the 256-byte Vu:Vv, Vv low.
    np.testing.assert_array_equal(op("V_valign_VVR")(u, w, 4), np.r_[w[4:], u[:4]])
    np.testing.assert_array_equal(op("V_vlalign_VVR")(u, w, 4), np.r_[w[-4:], u[:-4]])
    np.testing.assert_array_equal(op("V_vror_VR")(u, 3), np.roll(u, -3))
    h, g = ints(np.int16), ints(np.int16)
    out = v(op("Vh_vshuffe_VhVh")(h, g), np.int16)
    np.testing.assert_array_equal(out[0::2], g[0::2])
    np.testing.assert_array_equal(out[1::2], h[0::2])
    dealt = v(op("Vh_vdeal_Vh")(h), np.int16)
    np.testing.assert_array_equal(v(op("Vh_vshuff_Vh")(dealt), np.int16), h)
    pair = op("W_vcombine_VV")(u, w)
    np.testing.assert_array_equal(op("V_lo_W")(pair), w)
    np.testing.assert_array_equal(op("V_hi_W")(pair), u)


# -- whole kernels --------------------------------------------------------------


# fmt: off
@T.function
def vadd_f32(A: T.Tensor((1024,), "float32"), B: T.Tensor((1024,), "float32"),
             C: T.Tensor((1024,), "float32")):
    """C = A + B in VTCM tiles of 256 floats, through qf32 like llama.cpp's binary ops."""
    VA = T.alloc_tensor(ty_args=[T.Tensor((256,), "float32", scope="global.vtcm")])
    VB = T.alloc_tensor(ty_args=[T.Tensor((256,), "float32", scope="global.vtcm")])
    VC = T.alloc_tensor(ty_args=[T.Tensor((256,), "float32", scope="global.vtcm")])
    for t in range(4):
        T.hexagon.dma_push(T.address_of(VA[0]), T.address_of(A[t * 256]), 0, 0, 1024, 1)
        T.hexagon.dma_push(T.address_of(VB[0]), T.address_of(B[t * 256]), 0, 0, 1024, 1)
        T.hexagon.dma_pop()
        T.hexagon.dma_pop()
        for i in range(8):
            a = VA[T.Ramp(i * 32, 1, 32)]
            b = VB[T.Ramp(i * 32, 1, 32)]
            VC[T.Ramp(i * 32, 1, 32)] = T.hvx.Vsf_equals_Vqf32(T.hvx.Vqf32_vadd_VsfVsf(a, b))
        T.hexagon.dma_push(T.address_of(C[t * 256]), T.address_of(VC[0]), 0, 0, 1024, 1)
        T.hexagon.dma_flush()


@T.function
def masked_tail(A: T.Tensor((256,), "int32"), C: T.Tensor((256,), "int32"), n: T.int32,
                start: T.int32):
    """C[start : start + n] = 2 * A[...] with one predicated vmem store."""
    a = A[T.Ramp(start, 1, 32)]
    s = T.hvx.Vw_vadd_VwVw(a, a)
    T.hvx.vmem_QRIV(T.hvx.Q_vsetq_R(n * 4), T.address_of(C[start]), s)
    T.hexagon.dccleaninva_A(T.address_of(C[0]))
# fmt: on


def test_vadd_f32_kernel_matches_numpy():
    a = RNG.standard_normal(1024).astype(np.float32)
    b = RNG.standard_normal(1024).astype(np.float32)
    report = harness.check(
        vadd_f32, {"A": a, "B": b, "C": np.zeros_like(a)}, expected={"C": a + b}, rtol=1e-6
    )
    assert report.verdict == "clean", report.format()


def test_predicated_store_writes_only_selected_bytes():
    a = np.arange(256, dtype=np.int32)
    c = np.full(256, -1, dtype=np.int32)
    want = c.copy()
    want[32:37] = 2 * a[32:37]
    report = harness.check(masked_tail, {"A": a, "C": c, "n": 5, "start": 32}, expected={"C": want})
    assert report.verdict == "clean", report.format()


def test_unaligned_vmem_store_is_an_error():
    a = np.arange(256, dtype=np.int32)
    c = np.zeros(256, dtype=np.int32)
    report = harness.racecheck(masked_tail, {"A": a, "C": c, "n": 5, "start": 8})
    assert [f.kind for f in report.findings] == ["hvx_unaligned"]
    # The data lands at the aligned address below, as on hardware.
    out = harness.run(masked_tail, {"A": a, "C": c, "n": 5, "start": 8}).outputs["C"]
    np.testing.assert_array_equal(out[:5], 2 * a[8:13])


def test_hvx_store_races_with_dma():
    # fmt: off
    @T.function
    def f(A: T.Tensor((32,), "int32"), C: T.Tensor((32,), "int32")):
        V = T.alloc_tensor(ty_args=[T.Tensor((32,), "int32", scope="global.vtcm")])
        T.hexagon.dma_push(T.address_of(V[0]), T.address_of(A[0]), 0, 0, 128, 1)
        T.hvx.vmem_QRIV(T.hvx.Q_vsetq2_R(128), T.address_of(V[0]), A[T.Ramp(0, 1, 32)])
        T.hexagon.dma_pop()
        C[T.Ramp(0, 1, 32)] = V[T.Ramp(0, 1, 32)]
    # fmt: on

    z = np.zeros(32, "int32")
    report = harness.racecheck(f, {"A": z, "C": z})
    assert [f.kind for f in report.findings] == ["write_write"]
    assert "vmem store" in report.findings[0].details["second"]


def test_existing_hvx_test_kernel_runs():
    from tests.python.backend.hexagon.op.test_hvx import half_max

    a = RNG.standard_normal(128).astype(np.float16)
    b = RNG.standard_normal(128).astype(np.float16)
    report = harness.check(
        half_max, {"A": a, "B": b, "C": np.zeros_like(a)}, expected={"C": np.maximum(a, b)}
    )
    assert report.verdict == "clean", report.format()


if __name__ == "__main__":
    tvm_tirx.testing.main()
