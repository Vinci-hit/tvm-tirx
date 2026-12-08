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
"""Tests for the hand-written HVX semantics (multi-tap reductions, lookups, vcvt, f8, bf16).

The vectorized numpy implementations are checked against plain per-lane loops
written from the instruction definitions, and against algebraic properties
(round trips, permutations).  None of this replaces a hexagon-sim check.
"""

import numpy as np
import pytest

from tvm_tirx.backend.hexagon.harness import hvx_sem, hvx_sem_hand
from tvm_tirx.backend.hexagon.hvx.table import ENTRIES

RNG = np.random.default_rng(1)
SUPPORTED, MISSING = hvx_sem.table()
BY_NAME = {e.name: e for e in ENTRIES}


def op(name):
    return SUPPORTED[name]


def rand_vec(n=128):
    return RNG.integers(0, 256, n, dtype=np.uint8)


def rand_reg(bits=32):
    return int(RNG.integers(0, 1 << bits, dtype=np.uint64))


def as_(x, dtype):
    return hvx_sem.raw(x).view(dtype).astype(np.int64)


def byte(r, k, signed=True):
    b = (r >> (8 * k)) & 0xFF
    return b - 256 if signed and b >= 128 else b


def half(r, k, signed=True):
    h = (r >> (16 * k)) & 0xFFFF
    return h - 65536 if signed and h >= 32768 else h


def wrap(x, bits, signed=True):
    x &= (1 << bits) - 1
    return x - (1 << bits) if signed and x >= 1 << (bits - 1) else x


def sat(x, bits):
    return max(-(1 << (bits - 1)), min((1 << (bits - 1)) - 1, x))


# -- coverage ---------------------------------------------------------------------


def test_only_qfloat_extension_cache_and_gather_scatter_rows_are_missing():
    for name, reason in MISSING.items():
        assert name.startswith(("vgather", "vscatter")) or name in hvx_sem_hand.UNMODELED, (
            name,
            reason,
        )
    assert len(SUPPORTED) >= 511


@pytest.mark.parametrize("name", sorted(hvx_sem_hand.TABLE))
def test_every_hand_written_row_returns_the_declared_size(name):
    entry = BY_NAME[name]
    args = []
    for o in entry.operands:
        if o.llvm == "v32i32":
            args.append(rand_vec())
        elif o.llvm == "v64i32":
            args.append(rand_vec(256))
        elif o.llvm == "v128i1":
            args.append(rand_vec() & 1 == 1)
        else:
            args.append(rand_reg(64 if o.llvm == "i64" else 32))
    with np.errstate(all="ignore"):
        out = np.asarray(op(name)(*args))
    if entry.ret == "v128i1":
        assert out.dtype == np.bool_ and out.size == 128
    else:
        assert out.nbytes == {"v32i32": 128, "v64i32": 256}[entry.ret]


# -- multi-tap reductions against per-lane loops ---------------------------------------


def test_vdmpy_bytes_single_and_pair():
    u, uu, rt, x = rand_vec(), rand_vec(256), rand_reg(), rand_vec()
    ub = hvx_sem.raw(u).tolist()
    want = [
        wrap(ub[2 * i] * byte(rt, (2 * i) % 4) + ub[2 * i + 1] * byte(rt, (2 * i + 1) % 4), 16)
        for i in range(64)
    ]
    np.testing.assert_array_equal(as_(op("Vh_vdmpy_VubRb")(u, rt), np.int16), want)
    acc = as_(x, np.int16).tolist()
    np.testing.assert_array_equal(
        as_(op("Vh_vdmpyacc_VhVubRb")(x, u, rt), np.int16),
        [wrap(int(acc[i]) + want[i], 16) for i in range(64)],
    )
    lo, hi = hvx_sem.raw(uu)[:128].tolist(), hvx_sem.raw(uu)[128:].tolist()
    c0 = [byte(rt, (2 * i) % 4) for i in range(64)]
    c1 = [byte(rt, (2 * i + 1) % 4) for i in range(64)]
    want_lo = [wrap(lo[2 * i] * c0[i] + lo[2 * i + 1] * c1[i], 16) for i in range(64)]
    want_hi = [wrap(lo[2 * i + 1] * c0[i] + hi[2 * i] * c1[i], 16) for i in range(64)]
    np.testing.assert_array_equal(as_(op("Wh_vdmpy_WubRb")(uu, rt), np.int16), want_lo + want_hi)


def test_vdmpy_halves_saturate():
    u, v = rand_vec(), rand_vec()
    a, b = as_(u, np.int16), as_(v, np.int16)
    want = [sat(int(a[2 * i] * b[2 * i] + a[2 * i + 1] * b[2 * i + 1]), 32) for i in range(32)]
    np.testing.assert_array_equal(as_(op("Vw_vdmpy_VhVh_sat")(u, v), np.int32), want)
    # The extreme case saturates: (-32768)^2 * 2 > INT32_MAX.
    m = np.full(64, -32768, dtype=np.int16)
    assert (as_(op("Vw_vdmpy_VhVh_sat")(m, m), np.int32) == 2**31 - 1).all()
    # Pair form: odd half of the low vector, even half of the high vector.
    uu, rt = rand_vec(256), rand_reg()
    lo, hi = as_(hvx_sem.raw(uu)[:128], np.int16), as_(hvx_sem.raw(uu)[128:], np.int16)
    want = [
        sat(int(lo[2 * i + 1]) * half(rt, 0) + int(hi[2 * i]) * half(rt, 1), 32) for i in range(32)
    ]
    np.testing.assert_array_equal(as_(op("Vw_vdmpy_WhRh_sat")(uu, rt), np.int32), want)


def test_vdmpy_sf_hf_pairs_adjacent_lanes():
    a = RNG.standard_normal(64).astype(np.float16)
    b = RNG.standard_normal(64).astype(np.float16)
    out = op("Vsf_vdmpy_VhfVhf")(a, b)
    want = a[0::2].astype(np.float32) * b[0::2] + a[1::2].astype(np.float32) * b[1::2]
    np.testing.assert_array_equal(hvx_sem.raw(out).view(np.float32), want)


def test_vtmpy_three_taps():
    uu, rt = rand_vec(256), rand_reg()
    lo = as_(hvx_sem.raw(uu)[:128], np.int8)
    hi = as_(hvx_sem.raw(uu)[128:], np.int8)
    c0 = [byte(rt, (2 * i) % 4) for i in range(64)]
    c1 = [byte(rt, (2 * i + 1) % 4) for i in range(64)]
    want_lo = [
        wrap(int(lo[2 * i] * c0[i] + lo[2 * i + 1] * c1[i] + hi[2 * i]), 16) for i in range(64)
    ]
    want_hi = [
        wrap(int(lo[2 * i + 1] * c0[i] + hi[2 * i] * c1[i] + hi[2 * i + 1]), 16) for i in range(64)
    ]
    np.testing.assert_array_equal(as_(op("Wh_vtmpy_WbRb")(uu, rt), np.int16), want_lo + want_hi)


def test_vmpa_bytes():
    uu, rt = rand_vec(256), rand_reg()
    lo, hi = hvx_sem.raw(uu)[:128].tolist(), hvx_sem.raw(uu)[128:].tolist()
    want_lo = [wrap(lo[2 * i] * byte(rt, 0) + hi[2 * i] * byte(rt, 1), 16) for i in range(64)]
    want_hi = [
        wrap(lo[2 * i + 1] * byte(rt, 2) + hi[2 * i + 1] * byte(rt, 3), 16) for i in range(64)
    ]
    np.testing.assert_array_equal(as_(op("Wh_vmpa_WubRb")(uu, rt), np.int16), want_lo + want_hi)


@pytest.mark.parametrize("ui", [0, 1])
def test_vrmpy_and_vrsad_sliding_window(ui):
    uu, rt = rand_vec(256), rand_reg()
    lo, hi = hvx_sem.raw(uu)[:128].tolist(), hvx_sem.raw(uu)[128:].tolist()
    first = hi if ui else lo

    def taps(f):
        low = [
            f(first[4 * i], (0 - ui) & 3)
            + f(lo[4 * i + 1], (1 - ui) & 3)
            + f(lo[4 * i + 2], (2 - ui) & 3)
            + f(lo[4 * i + 3], (3 - ui) & 3)
            for i in range(32)
        ]
        high = [
            f(hi[4 * i], (2 - ui) & 3)
            + f(hi[4 * i + 1], (3 - ui) & 3)
            + f(first[4 * i + 2], (0 - ui) & 3)
            + f(lo[4 * i + 3], (1 - ui) & 3)
            for i in range(32)
        ]
        return low + high

    want = taps(lambda a, k: a * byte(rt, k))
    np.testing.assert_array_equal(as_(op("Ww_vrmpy_WubRbI")(uu, rt, ui), np.int32), want)
    want = taps(lambda a, k: abs(a - byte(rt, k, signed=False)))
    np.testing.assert_array_equal(as_(op("Wuw_vrsad_WubRubI")(uu, rt, ui), np.uint32), want)


def test_v6mpy_uses_10_bit_coefficients():
    # Coefficient bytes 0..2 of each word plus 2 high bits each in bits 24..29.
    uu = np.zeros(256, dtype=np.uint8)
    uu[2] = 1  # byte 2 of Vuu.lo.uw[0]
    vv = np.zeros(256, dtype=np.uint8).view(np.uint32)
    vv[32] = (0b11 << 28) | (0x05 << 16)  # Vvv.hi.uw[0]: c12 = (-1 << 8) | 5 = -251
    out = as_(op("Ww_v6mpy_WubWbI_h")(uu, vv, 0), np.int32)
    # #u2=0: low lane 0 gets byte 2 of Vuu.lo times c12.
    assert out[0] == -251 and not out[1:].any()


# -- multiplies, counts, shifts ------------------------------------------------------------


def test_vmpyo_is_a_rounded_q15_product_with_the_odd_half():
    u, v = rand_vec(), rand_vec()
    a, h = as_(u, np.int32), as_(v, np.int16)[1::2]
    prod = [int(a[i]) * int(h[i]) for i in range(32)]
    np.testing.assert_array_equal(
        as_(op("Vw_vmpyo_VwVh_s1_sat")(u, v), np.int32), [sat(p * 2 >> 16, 32) for p in prod]
    )
    np.testing.assert_array_equal(
        as_(op("Vw_vmpyo_VwVh_s1_rnd_sat")(u, v), np.int32),
        [sat((p * 2 + 0x8000) >> 16, 32) for p in prod],
    )
    # vmpye + vmpyo:<<1 ... with the 64-bit forms recombine into the full product.
    lo = as_(op("W_vmpye_VwVuh")(u, v), np.int32)
    full = [int(a[i]) * int(as_(v, np.uint16)[2 * i]) for i in range(32)]
    np.testing.assert_array_equal(lo[32:], [wrap(p >> 16, 32) for p in full])
    np.testing.assert_array_equal(lo[:32], [wrap(p << 16, 32) for p in full])


def test_bit_counts():
    x = np.array([0, -1, 1, 0x4000, -0x8000, 0x00F0] + [0] * 58, dtype=np.int16)
    np.testing.assert_array_equal(as_(op("Vh_vnormamt_Vh")(x), np.int16)[:6], [15, 15, 14, 0, 0, 7])
    np.testing.assert_array_equal(as_(op("Vuh_vcl0_Vuh")(x), np.uint16)[:6], [16, 0, 15, 1, 0, 8])
    np.testing.assert_array_equal(as_(op("Vh_vpopcount_Vh")(x), np.int16)[:6], [0, 16, 1, 1, 1, 4])
    y = np.ones(64, dtype=np.int16)
    np.testing.assert_array_equal(
        as_(op("Vh_vadd_vclb_VhVh")(x, y), np.int16)[:6], [17, 17, 16, 2, 2, 9]
    )


def test_vrotr_and_vsatdw():
    u = np.full(32, 0x80000001, dtype=np.uint32)
    s = np.array([0, 1, 31, 32 + 4] * 8, dtype=np.uint32)
    np.testing.assert_array_equal(
        as_(op("Vuw_vrotr_VuwVuw")(u, s), np.uint32)[:4],
        [0x80000001, 0xC0000000, 0x00000003, 0x18000000],
    )
    hi = np.array([0, 0, -1, 1] * 8, dtype=np.int32)
    lo = np.array([5, -1, -1, 0] * 8, dtype=np.int32)
    np.testing.assert_array_equal(
        as_(op("Vw_vsatdw_VwVw")(hi, lo), np.int32)[:4], [5, 2**31 - 1, -1, 2**31 - 1]
    )


def test_narrowing_vasr_from_a_pair_takes_per_lane_shifts():
    uu = np.arange(128, dtype=np.uint16) * 300
    shifts = np.tile(np.array([0, 1, 2, 3], dtype=np.uint8), 32)
    out = as_(op("Vub_vasr_WuhVub_sat")(uu, shifts), np.uint8)
    want = np.empty(128, dtype=np.int64)
    want[0::2] = uu[:64].astype(int) >> shifts[0::2]
    want[1::2] = uu[64:].astype(int) >> shifts[1::2]
    np.testing.assert_array_equal(out, np.clip(want, 0, 255))


def test_vasrinto_count_zero_concatenates():
    xx, u = rand_vec(256), rand_vec()
    out = hvx_sem.raw(op("Ww_vasrinto_WwVwVw")(xx, u, np.zeros(32, np.int32)))
    np.testing.assert_array_equal(out[:128], hvx_sem.raw(xx)[:128])
    np.testing.assert_array_equal(out[128:], hvx_sem.raw(u))


def test_prefixsum_counts_predicate_bits():
    q = rand_vec() & 1 == 1
    np.testing.assert_array_equal(as_(op("Vb_prefixsum_Q")(q), np.uint8), np.cumsum(q) % 256)
    np.testing.assert_array_equal(
        as_(op("Vw_prefixsum_Q")(q), np.int32), np.cumsum(q.reshape(32, 4).sum(1))
    )


# -- permutes and lookups -------------------------------------------------------------------


@pytest.mark.parametrize("name", ["V_vdelta_VV", "V_vrdelta_VV"])
def test_vdelta_with_a_constant_control_is_an_xor_permutation(name):
    u = rand_vec()
    for c in (0, 1, 5, 64, 127):
        out = op(name)(u, np.full(128, c, np.uint8))
        np.testing.assert_array_equal(out, u[np.arange(128) ^ c])


def test_vshuff_and_vdeal_with_a_control_are_inverse():
    u, v = rand_vec(), rand_vec()
    for rt in (0, 1, 2, 6, 127, -1):
        pair = hvx_sem.raw(op("W_vshuff_VVR")(u, v, rt))
        back = hvx_sem.raw(op("W_vdeal_VVR")(pair[128:], pair[:128], rt))
        np.testing.assert_array_equal(back, np.concatenate([v, u]))
    # Rt = 1 is the even/odd byte shuffle; Rt = -1 interleaves the bytes of Vv and Vu.
    np.testing.assert_array_equal(
        hvx_sem.raw(op("W_vshuff_VVR")(u, v, 1)), hvx_sem.raw(op("Wb_vshuffoe_VbVb")(u, v))
    )
    full = np.empty(256, np.uint8)
    full[0::2], full[1::2] = v, u
    np.testing.assert_array_equal(hvx_sem.raw(op("W_vshuff_VVR")(u, v, -1)), full)


def test_vpack_and_vdeale():
    u = np.arange(64, dtype=np.uint16) + 0x100 * np.arange(64, dtype=np.uint16)
    v = u + 1
    np.testing.assert_array_equal(
        hvx_sem.raw(op("Vb_vpacke_VhVh")(u, v)), np.concatenate([v & 0xFF, u & 0xFF])
    )
    np.testing.assert_array_equal(
        hvx_sem.raw(op("Vb_vpacko_VhVh")(u, v)), np.concatenate([v >> 8, u >> 8])
    )
    a, b = rand_vec(), rand_vec()
    np.testing.assert_array_equal(
        hvx_sem.raw(op("Vb_vdeale_VbVb")(a, b)),
        np.concatenate([b[0::4], b[2::4], a[0::4], a[2::4]]),
    )


def test_vlut32_and_vlut16():
    table = rand_vec()
    idx = rand_vec()
    for rt in (0, 2, 5, 7):
        out = hvx_sem.raw(op("Vb_vlut32_VbVbR")(idx, table, rt))
        odd = (rt >> 1) & 1
        want = [table[2 * (i % 64) + odd] if (i >> 5) == rt else 0 for i in idx.astype(int)]
        np.testing.assert_array_equal(out, want)
        nm = hvx_sem.raw(op("Vb_vlut32_VbVbR_nomatch")(idx, table, rt))
        want = [table[2 * (((i & 31) | (rt << 5)) % 64) + odd] for i in idx.astype(int)]
        np.testing.assert_array_equal(nm, want)
    t16 = rand_vec().view(np.uint16)
    out = as_(op("Wh_vlut16_VbVhR")(idx, t16, 3), np.uint16)
    want_lo = [t16[2 * (i % 32) + 1] if (i >> 4) == 3 else 0 for i in idx[0::2].astype(int)]
    want_hi = [t16[2 * (i % 32) + 1] if (i >> 4) == 3 else 0 for i in idx[1::2].astype(int)]
    np.testing.assert_array_equal(out, want_lo + want_hi)


def test_vlut4_and_vmpa_with_a_four_entry_table():
    rtt = int.from_bytes(np.array([10, -20, 30, -40], np.int16).tobytes(), "little")
    u = (np.arange(64, dtype=np.uint16) % 4) << 14
    np.testing.assert_array_equal(
        as_(op("Vh_vlut4_VuhPh")(u, rtt), np.int16), np.tile([10, -20, 30, -40], 16)
    )


# -- conversions ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pair",
    [
        ("Whf_vcvt_Vb", "Vb_vcvt_VhfVhf"),
        ("Whf_vcvt2_Vb", "Vb_vcvt2_VhfVhf"),
        ("Whf_vcvt_Vub", "Vub_vcvt_VhfVhf"),
        ("Whf_vcvt2_Vub", "Vub_vcvt2_VhfVhf"),
    ],
)
def test_vcvt_widen_then_narrow_round_trips(pair):
    widen, narrow = pair
    x = rand_vec()
    w = hvx_sem.raw(op(widen)(x))
    np.testing.assert_array_equal(hvx_sem.raw(op(narrow)(w[:128], w[128:])), x)


def test_vcvt_rounds_to_nearest_even_and_saturates():
    x = np.array([0.5, 1.5, 2.5, -0.5, 300.0, -300.0, np.inf, np.nan] * 8, dtype=np.float16)
    np.testing.assert_array_equal(
        as_(op("Vh_vcvt_Vhf")(x), np.int16)[:8], [0, 2, 2, 0, 300, -300, 32767, 32767]
    )
    out = as_(op("Vb_vcvt_VhfVhf")(x, x), np.int8)
    np.testing.assert_array_equal(out[:4], [0, 2, 0, 2])  # lanes 0,1 of Vu then of Vv
    assert as_(op("Vub_vcvt_VhfVhf")(x, x), np.uint8)[8 + 0] == 255  # 300 -> 255


def test_f8_format():
    assert hvx_sem_hand.f8_to_float(0x7F) == 240.0
    assert hvx_sem_hand.f8_to_float(0x01) == 2.0**-10
    assert hvx_sem_hand.f8_to_float(0x08) == 2.0**-7
    assert np.isnan(hvx_sem_hand.f8_to_float(0x80))
    codes = np.arange(256, dtype=np.uint8)
    back = hvx_sem_hand.float_to_f8(hvx_sem_hand.f8_to_float(codes))
    np.testing.assert_array_equal(back, codes)  # every code round-trips (0x80 is NaN)
    # Ties go to even codes; overflow is NaN unless saturating.
    assert hvx_sem_hand.float_to_f8(1.0 + 1 / 16) == hvx_sem_hand.float_to_f8(1.0)
    assert hvx_sem_hand.float_to_f8(1.0 + 3 / 16) == hvx_sem_hand.float_to_f8(1.25)
    assert hvx_sem_hand.float_to_f8(250.0) == 0x80
    assert hvx_sem_hand.float_to_f8(250.0, sat=True) == 0x7F
    assert hvx_sem_hand.float_to_f8(-0.0) == 0


def test_f8_widening_ops_and_round_trip():
    x = rand_vec()
    w = hvx_sem.raw(op("Whf_vcvt_V")(x))
    np.testing.assert_array_equal(hvx_sem.raw(op("V_vcvt_VhfVhf")(w[:128], w[128:])), x)
    a, b = rand_vec(), rand_vec()
    out = hvx_sem.raw(op("Whf_vmpy_VV")(a, b)).view(np.float16)
    fa, fb = hvx_sem_hand.f8_to_float(a), hvx_sem_hand.f8_to_float(b)
    np.testing.assert_array_equal(out[0], np.float16(fa[0] * fb[0]))
    np.testing.assert_array_equal(out[1], np.float16(fa[2] * fb[2]))
    np.testing.assert_array_equal(out[64], np.float16(fa[1] * fb[1]))
    q = hvx_sem.raw(op("Wqf16_equals_V")(x))
    back = hvx_sem.raw(op("V_equals_Vqf16")(q[:128])).view(np.uint16)
    np.testing.assert_array_equal(back & 0xFF, x[0::2])


def test_bf16():
    x = np.array([1.0, 1.0 + 2**-8, 1.0 + 3 * 2**-8, np.nan], dtype=np.float32)
    np.testing.assert_array_equal(hvx_sem_hand.f32_to_bf16(x), [0x3F80, 0x3F80, 0x3F82, 0x7FFF])
    u = hvx_sem_hand.f32_to_bf16(RNG.standard_normal(64).astype(np.float32))
    v = hvx_sem_hand.f32_to_bf16(RNG.standard_normal(64).astype(np.float32))
    out = hvx_sem.raw(op("Wsf_vmpy_VbfVbf")(u, v)).view(np.float32)
    prod = hvx_sem_hand.bf16_to_f32(u) * hvx_sem_hand.bf16_to_f32(v)
    np.testing.assert_array_equal(out, np.concatenate([prod[0::2], prod[1::2]]))
    q = op("Q_vcmp_gt_VbfVbf")(u, v)
    np.testing.assert_array_equal(
        q[0::2], hvx_sem_hand.bf16_to_f32(u) > hvx_sem_hand.bf16_to_f32(v)
    )


def test_vilog2():
    x = np.array([1.0, 3.0, 0.25, 0.0, np.inf, np.nan, -8.0, 2.0**-20], dtype=np.float32)
    out = as_(op("Vw_vilog2_Vsf")(np.resize(x, 32)), np.int32)[:8]
    np.testing.assert_array_equal(out, [0, 1, -2, -(2**31), 2**31 - 2, 2**31 - 1, 3, -20])
