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
"""Hand-written semantics for the HVX instructions the syntax parser cannot express.

:mod:`.hvx_sem` derives most semantics from the ``syntax`` column of the
instruction table.  The instructions here mix lanes in ways the syntax does not
say: multi-tap reductions over a register pair (``vdmpy``, ``vtmpy``,
``vmpa``, ``vrmpy ...,#u1``, ``v6mpy``, ``vrsad``, ``vdsad``), table lookups
(``vlut32``, ``vlut16``, ``vlut4``), permute networks (``vdelta``,
``vrdelta``, ``vdeal``/``vshuff`` with a control register), split-halfword
multiplies (``vmpye``, ``vmpyo``, ``vmpyie``...), the ``vcvt`` conversions with
their lane orders, and the 8-bit float (``f8``) and bfloat16 (``bf``) formats.

Written from the lane-by-lane instruction definitions of the Hexagon V79 HVX
reference.  **Not yet checked against hexagon-sim or a device**: the lane
orders, the rounding of the ``vcvt`` family and the f8 format are the
reference's, and a mismatch would show up only on hardware.  Conventions:

* ``f8`` is E4M3 without infinities or negative zero: bias 8, NaN is ``0x80``,
  largest value ``0x7f`` = 240.  Conversions from hf round to nearest even and,
  as with ``USR.FPSAT`` clear (the reset value), turn overflow into NaN.  The
  qf16 <-> f8 conversions (``Vdd.qf16=Vu.f8``, ``Vd.f8=Vu.qf16``) read the f8
  value with bias 7, that is twice the ``vcvt`` value.
* Float to integer conversions round to nearest even and saturate; NaN converts
  to the largest integer.
* The qf16/qf32 formats are modeled as IEEE fp16/fp32, as in :mod:`.hvx_sem`.
  The hardware's extra qfloat bits are not modeled, so the instructions that
  read or write them (``vgetqfext``, ``vsetqfext``, ``vmerge``) have no
  semantics.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .hvx_sem import ELEM, VBYTES, lanes, pred, raw, saturate, wide, wrap

I64 = np.int64

# -- operand helpers ----------------------------------------------------------


def _w(value, ty):
    """Lanes of a vector as wide values."""
    return wide(lanes(value, ty))


def _pair(value, ty):
    """The low and high vectors of a pair, as wide lanes of ``ty``."""
    x = lanes(value, ty)
    half = x.size // 2
    return wide(x[:half]), wide(x[half:])


def _sub(value, container: str, part: str, k: int):
    """Part ``k`` (0 = least significant) of every ``container`` lane, as wide values."""
    width = ELEM[container].itemsize // ELEM[part].itemsize
    return wide(raw(value).view(ELEM[part]).reshape(-1, width)[:, k])


def _sub_pair(value, container, part, k):
    data = raw(value)
    return _sub(data[:VBYTES], container, part, k), _sub(data[VBYTES:], container, part, k)


def _reg_parts(r, part: str, nbytes: int = 4):
    """The bytes or halves of scalar register ``r`` (``Rt`` or ``Rtt``), low first."""
    unsigned = int(r) & ((1 << (8 * nbytes)) - 1)
    data = np.frombuffer(unsigned.to_bytes(nbytes, "little"), dtype=np.uint8)
    return wide(data.view(ELEM[part]))


def _cat(*parts):
    return np.concatenate(parts)


def _wrap(x, ty):
    return wrap(x, ELEM[ty])


def _sat(x, ty):
    return saturate(x, ELEM[ty])


def _acc(fn, ty, pair=False, sat=False):
    """``Vx += fn(...)``: the accumulator is the first argument."""

    def acc_fn(x, *vals):
        r = fn(*vals, raw_result=True)
        total = _w(x, ty) + r
        return _sat(total, ty) if sat else _wrap(total, ty)

    acc_fn.__name__ = f"{getattr(fn, '__name__', 'fn')}_acc"
    return acc_fn


def _plain(fn, ty, sat=False):
    def plain_fn(*vals):
        r = fn(*vals, raw_result=True)
        return _sat(r, ty) if sat else _wrap(r, ty)

    return plain_fn


def _both(table, name_plain, name_acc, fn, ty, sat=False):
    table[name_plain] = _plain(fn, ty, sat)
    if name_acc:
        table[name_acc] = _acc(fn, ty, sat=sat)


def _coef_bytes(rt, n, j, signed=True):
    """Byte ``(2*i + j) % 4`` of Rt for every output lane i (the taps of vdmpy/vtmpy)."""
    rb = _reg_parts(rt, "b" if signed else "ub")
    return rb[(2 * np.arange(n) + j) % 4]


# -- multi-tap reductions -------------------------------------------------------


def _vdmpy_bus(u, rt, raw_result=False):
    """Vd.h = vdmpy(Vu.ub, Rt.b)."""
    c0, c1 = _coef_bytes(rt, 64, 0), _coef_bytes(rt, 64, 1)
    return _sub(u, "uh", "ub", 0) * c0 + _sub(u, "uh", "ub", 1) * c1


def _vdmpy_bus_dv(uu, rt, raw_result=False):
    """Vdd.h = vdmpy(Vuu.ub, Rt.b): the high vector slides by one byte."""
    c0, c1 = _coef_bytes(rt, 64, 0), _coef_bytes(rt, 64, 1)
    (a0, b0), (a1, _) = (_sub_pair(uu, "uh", "ub", k) for k in (0, 1))
    return _cat(a0 * c0 + a1 * c1, a1 * c0 + b0 * c1)


def _vdmpy_hb(u, rt, raw_result=False):
    """Vd.w = vdmpy(Vu.h, Rt.b)."""
    c0, c1 = _coef_bytes(rt, 32, 0), _coef_bytes(rt, 32, 1)
    return _sub(u, "w", "h", 0) * c0 + _sub(u, "w", "h", 1) * c1


def _vdmpy_hb_dv(uu, rt, raw_result=False):
    c0, c1 = _coef_bytes(rt, 32, 0), _coef_bytes(rt, 32, 1)
    (a0, b0), (a1, _) = (_sub_pair(uu, "w", "h", k) for k in (0, 1))
    return _cat(a0 * c0 + a1 * c1, a1 * c0 + b0 * c1)


def _vdmpy_hv(u, v, raw_result=False):
    """Vd.w = vdmpy(Vu.h, Vv.h):sat."""
    return sum(_sub(u, "w", "h", k) * _sub(v, "w", "h", k) for k in (0, 1))


def _vdmpy_hr(signed):
    def fn(u, rt, raw_result=False):
        r = _reg_parts(rt, "h" if signed else "uh")
        return _sub(u, "w", "h", 0) * r[0] + _sub(u, "w", "h", 1) * r[1]

    return fn


def _vdmpy_hr_dv(signed):
    """Vd.w = vdmpy(Vuu.h, Rt.h):sat -- the odd half of Vuu.lo and the even half of Vuu.hi."""

    def fn(uu, rt, raw_result=False):
        r = _reg_parts(rt, "h" if signed else "uh")
        lo, hi = raw(uu)[:VBYTES], raw(uu)[VBYTES:]
        return _sub(lo, "w", "h", 1) * r[0] + _sub(hi, "w", "h", 0) * r[1]

    return fn


def _vdmpy_sf_hf(u, v):
    a, b = lanes(u, "hf").astype(np.float32), lanes(v, "hf").astype(np.float32)
    return a[1::2] * b[1::2] + a[0::2] * b[0::2]


def _vdmpy_sf_hf_acc(x, u, v):
    return lanes(x, "sf") + _vdmpy_sf_hf(u, v)


def _vtmpy(byte_ty):
    """Vdd.h = vtmpy(Vuu.b, Rt.b): two taps from Rt and a third with weight 1."""

    def fn(uu, rt, raw_result=False):
        c0, c1 = _coef_bytes(rt, 64, 0), _coef_bytes(rt, 64, 1)
        (a0, b0), (a1, b1) = (_sub_pair(uu, "h", byte_ty, k) for k in (0, 1))
        return _cat(a0 * c0 + a1 * c1 + b0, a1 * c0 + b0 * c1 + b1)

    return fn


def _vtmpy_hb(uu, rt, raw_result=False):
    c0, c1 = _coef_bytes(rt, 32, 0), _coef_bytes(rt, 32, 1)
    (a0, b0), (a1, b1) = (_sub_pair(uu, "w", "h", k) for k in (0, 1))
    return _cat(a0 * c0 + a1 * c1 + b0, a1 * c0 + b0 * c1 + b1)


def _vmpa_r(part, cont, coef_ty):
    """Vdd = vmpa(Vuu, Rt): low vector uses Rt bytes 0,1; high vector bytes 2,3."""

    def fn(uu, rt, raw_result=False):
        r = _reg_parts(rt, coef_ty)
        (a0, b0), (a1, b1) = (_sub_pair(uu, cont, part, k) for k in (0, 1))
        return _cat(a0 * r[0] + b0 * r[1], a1 * r[2] + b1 * r[3])

    return fn


def _vmpa_v(coef_ty):
    """Vdd.h = vmpa(Vuu.ub, Vvv.b): per-lane coefficients from Vvv."""

    def fn(uu, vv, raw_result=False):
        (a0, b0), (a1, b1) = (_sub_pair(uu, "uh", "ub", k) for k in (0, 1))
        (p0, q0), (p1, q1) = (_sub_pair(vv, "uh", coef_ty, k) for k in (0, 1))
        return _cat(a0 * p0 + b0 * q0, a1 * p1 + b1 * q1)

    return fn


def _top2(u):
    """Bits 15:14 of every halfword, the index of the vlut4/vmpa table."""
    return (lanes(u, "uh").astype(I64) >> 14) & 3


def _vmpa_hh_sat(x, u, rtt):
    t = _reg_parts(rtt, "h", 8)[_top2(u)]
    r = ((_w(x, "h") * _w(u, "h")) << 1) + (t << 15)
    return _sat(r >> 16, "h")


def _vmpa_uhuh_sat(sign):
    def fn(x, u, rtt):
        t = _reg_parts(rtt, "uh", 8)[_top2(u)]
        r = _w(x, "h") * _w(u, "uh") + sign * (t << 15)
        return _sat(r >> 16, "h")

    return fn


def _vlut4(u, rtt):
    return _reg_parts(rtt, "h", 8)[_top2(u)].astype(np.int16)


def _sliding4(uu, rt, ui, op):
    """vrmpy/vrsad with #u1: four taps per word, the pair as a sliding window."""
    r = _reg_parts(rt, "ub" if op != "mpy_s" else "b")
    lo, hi = raw(uu)[:VBYTES], raw(uu)[VBYTES:]
    first = hi if ui else lo
    byte = lambda vec, k: _sub(vec, "uw", "ub", k)  # noqa: E731

    def tap(vec, k, j):
        a, c = byte(vec, k), r[(j - ui) & 3]
        return np.abs(a - c) if op == "sad" else a * c

    low = tap(first, 0, 0) + tap(lo, 1, 1) + tap(lo, 2, 2) + tap(lo, 3, 3)
    high = tap(hi, 0, 2) + tap(hi, 1, 3) + tap(first, 2, 0) + tap(lo, 3, 1)
    return _cat(low, high)


def _sliding(op, ty):
    def fn(uu, rt, ui, raw_result=False):
        return _sliding4(uu, rt, int(ui) & 1, op)

    fn.ty = ty
    return fn


def _vdsad(uu, rt, raw_result=False):
    r = _reg_parts(rt, "uh")
    (a0, b0), (a1, _) = (_sub_pair(uu, "uw", "uh", k) for k in (0, 1))
    return _cat(np.abs(a0 - r[0]) + np.abs(a1 - r[1]), np.abs(a1 - r[0]) + np.abs(b0 - r[1]))


# v6mpy: for each #u2, the taps of the low and the high output vector as
# (byte k of Vuu.v[s].uw[i], coefficient c<vec><pos>).
_V6_H = {
    0: (
        [(2, 1, 1, 0), (0, 1, 1, 1), (2, 0, 1, 2)],
        [(3, 1, 1, 0), (1, 1, 1, 1), (3, 0, 1, 2), (2, 1, 0, 0), (0, 1, 0, 1), (2, 0, 0, 2)],
    ),
    1: (
        [(3, 1, 1, 0), (1, 1, 1, 1), (3, 0, 1, 2), (2, 1, 0, 0), (0, 1, 0, 1), (2, 0, 0, 2)],
        [(3, 1, 0, 0), (1, 1, 0, 1), (3, 0, 0, 2)],
    ),
    2: (
        [(0, 1, 1, 0), (2, 0, 1, 1), (0, 0, 1, 2)],
        [(1, 1, 1, 0), (3, 0, 1, 1), (1, 0, 1, 2), (0, 1, 0, 0), (2, 0, 0, 1), (0, 0, 0, 2)],
    ),
    3: (
        [(1, 1, 1, 0), (3, 0, 1, 1), (1, 0, 1, 2), (0, 1, 0, 0), (2, 0, 0, 1), (0, 0, 0, 2)],
        [(1, 1, 0, 0), (3, 0, 0, 1), (1, 0, 0, 2)],
    ),
}
_V6_V = {
    0: (
        [(1, 0, 1, 0), (0, 1, 1, 1), (1, 1, 1, 2)],
        [(3, 0, 1, 0), (2, 1, 1, 1), (3, 1, 1, 2), (1, 0, 0, 0), (0, 1, 0, 1), (1, 1, 0, 2)],
    ),
    1: (
        [(3, 0, 1, 0), (2, 1, 1, 1), (3, 1, 1, 2), (1, 0, 0, 0), (0, 1, 0, 1), (1, 1, 0, 2)],
        [(3, 0, 0, 0), (2, 1, 0, 1), (3, 1, 0, 2)],
    ),
    2: (
        [(0, 0, 1, 0), (1, 0, 1, 1), (0, 1, 1, 2)],
        [(2, 0, 1, 0), (3, 0, 1, 1), (2, 1, 1, 2), (0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 0, 2)],
    ),
    3: (
        [(2, 0, 1, 0), (3, 0, 1, 1), (2, 1, 1, 2), (0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 0, 2)],
        [(2, 0, 0, 0), (3, 0, 0, 1), (2, 1, 0, 2)],
    ),
}


def _coef10(word, pos):
    """10-bit signed coefficient: byte ``pos`` plus the two bits 24+2*pos as the high bits."""
    word = word.astype(I64)
    high = (word >> (24 + 2 * pos)) & 3
    high = np.where(high >= 2, high - 4, high)
    return (high << 8) | ((word >> (8 * pos)) & 0xFF)


def _v6mpy(taps):
    def fn(uu, vv, ui, raw_result=False):
        u = [_pair_words(uu, s) for s in (0, 1)]
        v = [_pair_words(vv, s) for s in (0, 1)]
        out = []
        for spec in taps[int(ui) & 3]:
            total = np.zeros(32, dtype=I64)
            for k, s, cv, cp in spec:
                total = total + ((u[s] >> (8 * k)) & 0xFF) * _coef10(v[cv], cp)
            out.append(total)
        return _cat(*out)

    return fn


def _pair_words(value, s):
    return raw(value)[s * VBYTES : (s + 1) * VBYTES].view(np.uint32).astype(I64)


# -- split-halfword multiplies ---------------------------------------------------


def _vmpye_uhr(u, rt, raw_result=False):
    return _sub(u, "uw", "uh", 0) * _reg_parts(rt, "uh")[0]


def _vmpye_wuh(u, v):
    return _wrap((_w(u, "w") * _sub(v, "w", "uh", 0)) >> 16, "w")


def _vmpye_wuh_64(u, v):
    prod = _w(u, "w") * _sub(v, "w", "uh", 0)
    return _cat(_wrap(prod << 16, "w"), _wrap(prod >> 16, "w"))


def _vmpyie(half_ty):
    def fn(u, v, raw_result=False):
        return _w(u, "w") * _sub(v, "w", half_ty, 0)

    return fn


def _vmpyio(u, v):
    return _wrap(_w(u, "w") * _sub(v, "w", "h", 1), "w")


def _vmpyieo(u, v):
    return _wrap((_sub(u, "w", "h", 0) * _sub(v, "w", "h", 1)) << 16, "w")


def _vmpyo(rnd):
    def fn(u, v):
        prod = _w(u, "w") * _sub(v, "w", "h", 1)
        return _sat(((prod >> 14) + rnd) >> 1, "w")

    return fn


def _vmpyo_sacc(rnd):
    def fn(x, u, v):
        total = _w(x, "w") + _w(u, "w") * _sub(v, "w", "h", 1)
        return _sat(((total >> 14) + rnd) >> 1, "w")

    return fn


def _vmpyo_64_acc(xx, u, v):
    x0, x1 = _pair(xx, "w")
    prod = _w(u, "w") * _sub(v, "w", "h", 1) + x1
    low = ((x0 >> 16) & 0xFFFF) | ((prod & 0xFFFF) << 16)
    return _cat(_wrap(low, "w"), _wrap(prod >> 16, "w"))


# -- bit counts and other elementwise --------------------------------------------


def _leading(x, bits, ones):
    """Count leading ones (``ones``) or zeros of ``bits``-bit lanes."""
    x = np.asarray(x).astype(I64) & ((1 << bits) - 1)
    if ones:
        x = ~x & ((1 << bits) - 1)
    count = np.zeros(x.shape, dtype=I64)
    for b in range(bits - 1, -1, -1):
        still = count == (bits - 1 - b)
        count = count + (still & (((x >> b) & 1) == 0))
    return count


def _clb(x, bits):
    """Number of leading bits equal to the sign bit."""
    return np.maximum(_leading(x, bits, True), _leading(x, bits, False))


def _vnormamt(ty, bits):
    return lambda u: _wrap(_clb(_w(u, ty), bits) - 1, ty)


def _vadd_clb(ty, bits):
    return lambda u, v: _wrap(_clb(_w(u, ty), bits) + _w(v, ty), ty)


def _vcl0(ty, bits):
    return lambda u: _wrap(_leading(_w(u, ty), bits, False), ty)


def _vpopcount(u):
    x = lanes(u, "uh").astype(I64)
    return _wrap(sum((x >> b) & 1 for b in range(16)), "uh")


def _vrotr(u, v):
    a = lanes(u, "uw").astype(I64)
    s = lanes(v, "uw").astype(I64) & 31
    return _wrap(np.where(s == 0, a, (a >> s) | (a << (32 - s))), "uw")


def _vadd_carry_sat(u, v, q):
    carry = pred(q)[::4].astype(I64)
    return _sat(_w(u, "w") + _w(v, "w") + carry, "w")


def _vsatdw(u, v):
    return _sat((_w(u, "w") << 32) | (lanes(v, "uw").astype(I64)), "w")


def _valign4(u, v, rt):
    shift = 8 * (int(rt) & 3)
    a, b = lanes(u, "uw").astype(I64), lanes(v, "uw").astype(I64)
    if not shift:
        return lanes(u, "uw").copy()
    return _wrap((a << shift) | (b >> (32 - shift)), "uw")


def _vasr_pair_narrow(src_ty, dst_ty, mask, rnd):
    """Vd.ub = vasr(Vuu.uh, Vv.ub):sat -- per-lane shifts, even lanes from Vuu.lo."""

    def fn(uu, v):
        lo, hi = _pair(uu, src_ty)
        s = _w(v, dst_ty) & mask
        s_even, s_odd = s[0::2], s[1::2]

        def shift(x, sh):
            bias = np.where(sh > 0, np.left_shift(1, np.maximum(sh - 1, 0)), 0) if rnd else 0
            return (x + bias) >> sh

        out = np.empty(s.size, dtype=I64)
        out[0::2], out[1::2] = shift(lo, s_even), shift(hi, s_odd)
        return _sat(out, dst_ty)

    return fn


def _vasrinto(xx, u, v):
    x0 = lanes(xx, "uw")[:32]
    out_lo, out_hi = np.empty(32, np.uint32), np.empty(32, np.uint32)
    us, vs = lanes(u, "w"), lanes(v, "w")
    for i in range(32):
        shift = int(us[i]) << 32
        mask = (int(np.int32(x0[i].view(np.int32))) << 32) | int(x0[i])
        lomask = (1 << 32) - 1
        count = -(0x40 & int(vs[i])) + (int(vs[i]) & 0x3F)
        if count == -0x40:
            result = 0
        elif count < 0:
            result = (shift << -count) | (mask & (lomask << -count))
        else:
            result = (shift >> count) | (mask & (lomask >> count))
        result &= (1 << 64) - 1
        out_hi[i], out_lo[i] = result >> 32, result & 0xFFFFFFFF
    return _cat(out_lo, out_hi)


def _prefixsum(ty):
    size = ELEM[ty].itemsize

    def fn(q):
        bits = pred(q).astype(I64).reshape(-1, size).sum(axis=1)
        return _wrap(np.cumsum(bits), "u" + ty if ty != "b" else "ub")

    return fn


# -- permutes ----------------------------------------------------------------------


def _delta(reverse):
    def fn(u, v):
        tmp, ctrl = raw(u).copy(), raw(v)
        k = np.arange(VBYTES)
        offsets = [1 << s for s in range(7)]
        for off in offsets if reverse else offsets[::-1]:
            tmp = np.where(ctrl & off, tmp[k ^ off], tmp)
        return tmp

    return fn


def _vdeal_shuff_vvr(reverse):
    """W_vdeal_VVR / W_vshuff_VVR: swap networks over the pair, one stage per Rt bit."""

    def fn(u, v, rt):
        lo, hi = raw(v).copy(), raw(u).copy()
        offsets = [1 << s for s in range(7)]
        for off in offsets if reverse else offsets[::-1]:
            if int(rt) & off:
                k = np.flatnonzero((np.arange(VBYTES) & off) == 0)
                hi_k, lo_k = hi[k].copy(), lo[k + off].copy()
                hi[k], lo[k + off] = lo_k, hi_k
        return _cat(lo, hi)

    return fn


def _vdeale(u, v):
    return _cat(
        _sub(v, "uw", "ub", 0),
        _sub(v, "uw", "ub", 2),
        _sub(u, "uw", "ub", 0),
        _sub(u, "uw", "ub", 2),
    ).astype(np.uint8)


def _vpack(cont, part, k):
    return lambda u, v: _cat(_sub(v, cont, part, k), _sub(u, cont, part, k)).astype(ELEM[part])


def _vshuffoe(ty):
    def fn(u, v):
        a, b = lanes(u, ty), lanes(v, ty)
        out_lo = np.empty_like(a)
        out_hi = np.empty_like(a)
        out_lo[0::2], out_lo[1::2] = b[0::2], a[0::2]
        out_hi[0::2], out_hi[1::2] = b[1::2], a[1::2]
        return _cat(out_lo, out_hi)

    return fn


def _vunpacko_or(src, dst, shift):
    def fn(xx, u):
        x = lanes(xx, dst).astype(I64)
        return _wrap(x | (lanes(u, src).astype(I64) << shift), dst)

    return fn


def _q_shuffe(size):
    def fn(qs, qt):
        s, t = pred(qs), pred(qt)
        i = np.arange(VBYTES)
        take_s = (i & size) != 0
        return np.where(take_s, s[np.maximum(i - size, 0)], t)

    return fn


def _vlut32(mode):
    """mode: 'match', 'nomatch' or 'or' (Vx |= ...)."""

    def lookup(u, v, rt):
        match, odd = int(rt) & 7, (int(rt) >> 1) & 1
        idx = lanes(u, "ub").astype(I64)
        table = raw(v).reshape(-1, 2)[:, odd]
        if mode == "nomatch":
            return table[((idx & 0x1F) | (match << 5)) % 64]
        hit = (idx & 0xE0) == (match << 5)
        return np.where(hit, table[idx % 64], 0).astype(np.uint8)

    if mode == "or":
        return lambda x, u, v, rt: raw(x) | lookup(u, v, rt)
    return lookup


def _vlut16(mode):
    def lookup(u, v, rt, byte0=False):
        r = int(rt) & 0xFF if byte0 else int(rt)
        match, odd = r & 0xF, (int(rt) >> 1) & 1
        table = raw(v).view(np.uint16).reshape(-1, 2)[:, odd]
        out = []
        for k in (0, 1):
            idx = _sub(u, "uh", "ub", k)
            if mode == "nomatch":
                out.append(table[((idx & 0x0F) | (match << 4)) % 32])
            else:
                hit = (idx & 0xF0) == (match << 4)
                out.append(np.where(hit, table[idx % 32], 0).astype(np.uint16))
        return _cat(*out)

    if mode == "or":
        return lambda xx, u, v, rt: raw(xx).view(np.uint16) | lookup(u, v, rt, byte0=True)
    return lookup


# -- conversions -------------------------------------------------------------------


def _f_to_int(x, ty):
    """Round to nearest even and saturate; NaN converts to the largest value."""
    x = np.asarray(x, dtype=np.float64)
    info = np.iinfo(ELEM[ty])
    out = np.clip(
        np.nan_to_num(np.rint(x), nan=info.max, posinf=info.max, neginf=info.min),
        info.min,
        info.max,
    )
    return out.astype(ELEM[ty])


def _vcvt_b_hf(ty, order2):
    """Vd.b = vcvt(Vu.hf, Vv.hf): four bytes per word from two hf of each source."""

    def fn(u, v):
        a, b = lanes(u, "hf").astype(np.float64), lanes(v, "hf").astype(np.float64)
        out = np.empty(VBYTES, dtype=np.float64)
        if order2:  # vcvt2: Vu, Vv, Vu, Vv
            out[0::4], out[1::4], out[2::4], out[3::4] = a[0::2], b[0::2], a[1::2], b[1::2]
        else:
            out[0::4], out[1::4], out[2::4], out[3::4] = a[0::2], a[1::2], b[0::2], b[1::2]
        return _f_to_int(out, ty)

    return fn


def _vcvt_hf_b(ty, order2):
    """Vdd.hf = vcvt(Vu.b): byte 4i+k of Vu goes to (vector, lane) by the table below."""

    def fn(u):
        x = lanes(u, ty).astype(np.float64)
        lo, hi = np.empty(64), np.empty(64)
        if order2:
            lo[0::2], lo[1::2], hi[0::2], hi[1::2] = x[0::4], x[2::4], x[1::4], x[3::4]
        else:
            lo[0::2], lo[1::2], hi[0::2], hi[1::2] = x[0::4], x[1::4], x[2::4], x[3::4]
        return _cat(lo, hi).astype(np.float16)

    return fn


def _vcvt_hf_sf(u, v):
    out = np.empty(64, dtype=np.float32)
    out[0::2], out[1::2] = lanes(u, "sf"), lanes(v, "sf")
    return out.astype(np.float16)


def _vcvt_sf_hf(u):
    x = lanes(u, "hf").astype(np.float32)
    return _cat(x[0::2], x[1::2])


# -- f8 (E4M3, bias 8, no infinities, NaN = 0x80) ------------------------------------

F8_NAN = 0x80
F8_MAX = 0x7F


def _f8_values() -> np.ndarray:
    """The value of every f8 code, as float64 (NaN for 0x80)."""
    codes = np.arange(256)
    exp, frac = (codes >> 3) & 0xF, codes & 7
    mag = np.where(exp > 0, (8 + frac) * np.exp2(exp - 11.0), frac * np.exp2(-10.0))
    out = np.where(codes & 0x80, -mag, mag)
    out[F8_NAN] = np.nan
    return out


_F8 = _f8_values()
_F8_POS = _F8[: F8_MAX + 1]  # increasing


def f8_to_float(codes, scale=1.0):
    return _F8[np.asarray(codes, dtype=np.uint8)] * scale


def float_to_f8(x, sat=False):
    """Round fp16-precision values to f8 codes (nearest even)."""
    x = np.asarray(x, dtype=np.float64)
    mag = np.abs(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.floor(np.log2(np.where(mag > 0, mag, 1.0)))
    e = np.maximum(e, -7.0)
    quantum = np.exp2(e - 3)
    rounded = np.rint(mag / quantum) * quantum
    code = np.searchsorted(_F8_POS, rounded).astype(np.int64)
    code = np.minimum(code, F8_MAX + 1)
    over = (rounded > _F8_POS[-1]) | np.isinf(x)
    code = np.where(over, F8_MAX if sat else -1, code)
    code = np.where(np.isnan(x), -1, code)
    signed = np.where((x < 0) & (code > 0), code | 0x80, code)
    return np.where(code < 0, F8_NAN, signed).astype(np.uint8)


def _f8_spread(codes):
    """The lane order of the widening f8 instructions: 4i, 4i+2 low; 4i+1, 4i+3 high."""
    c = np.asarray(codes)
    lo, hi = np.empty(64, c.dtype), np.empty(64, c.dtype)
    lo[0::2], lo[1::2], hi[0::2], hi[1::2] = c[0::4], c[2::4], c[1::4], c[3::4]
    return lo, hi


def _f8_binary(op):
    def fn(u, v):
        (a_lo, a_hi), (b_lo, b_hi) = _f8_spread(raw(u)), _f8_spread(raw(v))
        return _cat(
            op(f8_to_float(a_lo), f8_to_float(b_lo)), op(f8_to_float(a_hi), f8_to_float(b_hi))
        ).astype(np.float16)

    return fn


def _f8_mpy_acc(xx, u, v):
    (a_lo, a_hi), (b_lo, b_hi) = _f8_spread(raw(u)), _f8_spread(raw(v))
    x = lanes(xx, "hf").astype(np.float64)
    prod = _cat(f8_to_float(a_lo) * f8_to_float(b_lo), f8_to_float(a_hi) * f8_to_float(b_hi))
    return (prod + x).astype(np.float16)  # fused: one rounding


def _f8_minmax(op):
    def fn(u, v):
        a, b = raw(u), raw(v)
        r = float_to_f8(op(f8_to_float(a), f8_to_float(b)), sat=True)
        return np.where((a == F8_NAN) | (b == F8_NAN), F8_NAN, r).astype(np.uint8)

    return fn


def _f8_neg(u):
    a = raw(u)
    return np.where((a == 0) | (a == F8_NAN), a, a ^ 0x80).astype(np.uint8)


def _f8_abs(u):
    a = raw(u)
    return np.where(a == F8_NAN, a, a & 0x7F).astype(np.uint8)


def _vcvt_f8_hf(u, v):
    a, b = lanes(u, "hf"), lanes(v, "hf")
    out = np.empty(VBYTES, dtype=np.float64)
    out[0::4], out[1::4], out[2::4], out[3::4] = a[0::2], b[0::2], a[1::2], b[1::2]
    return float_to_f8(out)


def _vcvt_hf_f8(u):
    lo, hi = _f8_spread(raw(u))
    return _cat(f8_to_float(lo), f8_to_float(hi)).astype(np.float16)


def _qf16_from_f8(u):
    """Vdd.qf16 = Vu.f8: even bytes to the low vector, f8 read with bias 7."""
    a = raw(u)
    return _cat(f8_to_float(a[0::2], 2.0), f8_to_float(a[1::2], 2.0)).astype(np.float16)


def _f8_from_qf16(u):
    """Vd.f8 = Vu.qf16: one f8 (bias 7) in the low byte of every halfword."""
    x = lanes(u, "qf16").astype(np.float64) * 0.5
    return float_to_f8(x).astype(np.uint16)


# -- bfloat16 ------------------------------------------------------------------------


def bf16_to_f32(codes):
    return (np.asarray(codes, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    """Round to nearest even; NaN becomes the default NaN."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    nan = np.isnan(np.asarray(x, dtype=np.float32))
    return np.where(nan, 0x7FFF, rounded).astype(np.uint16)


def _bf(u):
    return bf16_to_f32(lanes(u, "uh"))


def _bf_widen(op):
    def fn(u, v):
        a, b = _bf(u), _bf(v)
        r = op(a, b).astype(np.float32)
        return _cat(r[0::2], r[1::2])

    return fn


def _bf_mpy_acc(xx, u, v):
    a, b = _bf(u), _bf(v)
    prod = a * b  # exact in fp32
    x = lanes(xx, "sf")
    return x + _cat(prod[0::2], prod[1::2])


def _bf_minmax(op):
    def fn(u, v):
        a, b = _bf(u), _bf(v)
        r = f32_to_bf16(op(a, b))
        return np.where(np.isnan(a) | np.isnan(b), 0x7FFF, r).astype(np.uint16)

    return fn


def _vcvt_bf_sf(u, v):
    out = np.empty(64, dtype=np.float32)
    out[0::2], out[1::2] = lanes(u, "sf"), lanes(v, "sf")
    return f32_to_bf16(out)


def _bf_from_qf32(uu):
    lo, hi = _pair(uu, "qf32")
    out = np.empty(64, dtype=np.float32)
    out[0::2], out[1::2] = lo, hi
    return f32_to_bf16(out)


def _bf_compare(acc):
    def fn(*vals):
        vals = list(vals)
        old = pred(vals.pop(0)) if acc else None
        a, b = _bf(vals[0]), _bf(vals[1])
        bits = np.repeat(a > b, 2)
        if acc == "&":
            return old & bits
        if acc == "|":
            return old | bits
        if acc == "^":
            return old ^ bits
        return bits

    return fn


def _vilog2(ty, out_ty):
    bits = ELEM[out_ty].itemsize * 8
    zero, nan, inf = 1 << (bits - 1), (1 << (bits - 1)) - 1, (1 << (bits - 1)) - 2

    def fn(u):
        x = lanes(u, ty).astype(np.float64)
        _, e = np.frexp(x)
        r = np.where(x == 0, zero, e.astype(I64) - 1)
        r = np.where(np.isnan(x), nan, np.where(np.isinf(x), inf, r))
        return _wrap(r, out_ty)

    return fn


# -- the table ------------------------------------------------------------------------


def _build() -> dict[str, Callable]:
    t: dict[str, Callable] = {}
    # vdmpy
    _both(t, "Vh_vdmpy_VubRb", "Vh_vdmpyacc_VhVubRb", _vdmpy_bus, "h")
    _both(t, "Wh_vdmpy_WubRb", "Wh_vdmpyacc_WhWubRb", _vdmpy_bus_dv, "h")
    _both(t, "Vw_vdmpy_VhRb", "Vw_vdmpyacc_VwVhRb", _vdmpy_hb, "w")
    _both(t, "Ww_vdmpy_WhRb", "Ww_vdmpyacc_WwWhRb", _vdmpy_hb_dv, "w")
    _both(t, "Vw_vdmpy_VhVh_sat", "Vw_vdmpyacc_VwVhVh_sat", _vdmpy_hv, "w", sat=True)
    _both(t, "Vw_vdmpy_VhRh_sat", "Vw_vdmpyacc_VwVhRh_sat", _vdmpy_hr(True), "w", sat=True)
    _both(t, "Vw_vdmpy_VhRuh_sat", "Vw_vdmpyacc_VwVhRuh_sat", _vdmpy_hr(False), "w", sat=True)
    _both(t, "Vw_vdmpy_WhRh_sat", "Vw_vdmpyacc_VwWhRh_sat", _vdmpy_hr_dv(True), "w", sat=True)
    _both(t, "Vw_vdmpy_WhRuh_sat", "Vw_vdmpyacc_VwWhRuh_sat", _vdmpy_hr_dv(False), "w", sat=True)
    t["Vsf_vdmpy_VhfVhf"] = _vdmpy_sf_hf
    t["Vsf_vdmpyacc_VsfVhfVhf"] = _vdmpy_sf_hf_acc
    # vtmpy
    _both(t, "Wh_vtmpy_WbRb", "Wh_vtmpyacc_WhWbRb", _vtmpy("b"), "h")
    _both(t, "Wh_vtmpy_WubRb", "Wh_vtmpyacc_WhWubRb", _vtmpy("ub"), "h")
    _both(t, "Ww_vtmpy_WhRb", "Ww_vtmpyacc_WwWhRb", _vtmpy_hb, "w")
    # vmpa / vmps / vlut4
    _both(t, "Wh_vmpa_WubRb", "Wh_vmpaacc_WhWubRb", _vmpa_r("ub", "uh", "b"), "h")
    _both(t, "Wh_vmpa_WubRub", "Wh_vmpaacc_WhWubRub", _vmpa_r("ub", "uh", "ub"), "h")
    _both(t, "Ww_vmpa_WhRb", "Ww_vmpaacc_WwWhRb", _vmpa_r("h", "w", "b"), "w")
    _both(t, "Ww_vmpa_WuhRb", "Ww_vmpaacc_WwWuhRb", _vmpa_r("uh", "w", "b"), "w")
    _both(t, "Wh_vmpa_WubWb", None, _vmpa_v("b"), "h")
    _both(t, "Wh_vmpa_WubWub", None, _vmpa_v("ub"), "h")
    t["Vh_vmpa_VhVhVhPh_sat"] = _vmpa_hh_sat
    t["Vh_vmpa_VhVhVuhPuh_sat"] = _vmpa_uhuh_sat(1)
    t["Vh_vmps_VhVhVuhPuh_sat"] = _vmpa_uhuh_sat(-1)
    t["Vh_vlut4_VuhPh"] = _vlut4
    # sliding-window forms with #u1, sums of absolute differences, v6mpy
    _both(t, "Wuw_vrmpy_WubRubI", "Wuw_vrmpyacc_WuwWubRubI", _sliding("mpy_u", "uw"), "uw")
    _both(t, "Ww_vrmpy_WubRbI", "Ww_vrmpyacc_WwWubRbI", _sliding("mpy_s", "w"), "w")
    _both(t, "Wuw_vrsad_WubRubI", "Wuw_vrsadacc_WuwWubRubI", _sliding("sad", "uw"), "uw")
    _both(t, "Wuw_vdsad_WuhRuh", "Wuw_vdsadacc_WuwWuhRuh", _vdsad, "uw")
    _both(t, "Ww_v6mpy_WubWbI_h", "Ww_v6mpyacc_WwWubWbI_h", _v6mpy(_V6_H), "w")
    _both(t, "Ww_v6mpy_WubWbI_v", "Ww_v6mpyacc_WwWubWbI_v", _v6mpy(_V6_V), "w")
    # split-halfword multiplies
    _both(t, "Vuw_vmpye_VuhRuh", "Vuw_vmpyeacc_VuwVuhRuh", _vmpye_uhr, "uw")
    t["Vw_vmpye_VwVuh"] = _vmpye_wuh
    t["W_vmpye_VwVuh"] = _vmpye_wuh_64
    _both(t, "Vw_vmpyie_VwVuh", "Vw_vmpyieacc_VwVwVuh", _vmpyie("uh"), "w")
    t["Vw_vmpyieacc_VwVwVh"] = _acc(_vmpyie("h"), "w")
    t["Vw_vmpyio_VwVh"] = _vmpyio
    t["Vw_vmpyieo_VhVh"] = _vmpyieo
    t["Vw_vmpyo_VwVh_s1_sat"] = _vmpyo(0)
    t["Vw_vmpyo_VwVh_s1_rnd_sat"] = _vmpyo(1)
    t["Vw_vmpyoacc_VwVwVh_s1_sat_shift"] = _vmpyo_sacc(0)
    t["Vw_vmpyoacc_VwVwVh_s1_rnd_sat_shift"] = _vmpyo_sacc(1)
    t["W_vmpyoacc_WVwVh"] = _vmpyo_64_acc
    # bit counts and other elementwise
    t["Vh_vnormamt_Vh"] = _vnormamt("h", 16)
    t["Vw_vnormamt_Vw"] = _vnormamt("w", 32)
    t["Vh_vadd_vclb_VhVh"] = _vadd_clb("h", 16)
    t["Vw_vadd_vclb_VwVw"] = _vadd_clb("w", 32)
    t["Vuh_vcl0_Vuh"] = _vcl0("uh", 16)
    t["Vuw_vcl0_Vuw"] = _vcl0("uw", 32)
    t["Vh_vpopcount_Vh"] = _vpopcount
    t["Vuw_vrotr_VuwVuw"] = _vrotr
    t["Vw_vadd_VwVwQ_carry_sat"] = _vadd_carry_sat
    t["Vw_vfmv_Vw"] = lambda u: raw(u).copy()
    t["Vw_vsatdw_VwVw"] = _vsatdw
    t["V_valign4_VVR"] = _valign4
    t["Vub_vasr_WuhVub_sat"] = _vasr_pair_narrow("uh", "ub", 7, False)
    t["Vub_vasr_WuhVub_rnd_sat"] = _vasr_pair_narrow("uh", "ub", 7, True)
    t["Vuh_vasr_WwVuh_sat"] = _vasr_pair_narrow("w", "uh", 15, False)
    t["Vuh_vasr_WwVuh_rnd_sat"] = _vasr_pair_narrow("w", "uh", 15, True)
    t["Ww_vasrinto_WwVwVw"] = _vasrinto
    for ty in ("b", "h", "w"):
        t[f"V{ty}_prefixsum_Q"] = _prefixsum(ty)
    # permutes
    t["V_vdelta_VV"] = _delta(False)
    t["V_vrdelta_VV"] = _delta(True)
    t["W_vdeal_VVR"] = _vdeal_shuff_vvr(False)
    t["W_vshuff_VVR"] = _vdeal_shuff_vvr(True)
    t["Vb_vdeale_VbVb"] = _vdeale
    t["Vb_vpacke_VhVh"] = _vpack("uh", "ub", 0)
    t["Vb_vpacko_VhVh"] = _vpack("uh", "ub", 1)
    t["Vh_vpacke_VwVw"] = _vpack("uw", "uh", 0)
    t["Vh_vpacko_VwVw"] = _vpack("uw", "uh", 1)
    t["Wb_vshuffoe_VbVb"] = _vshuffoe("b")
    t["Wh_vshuffoe_VhVh"] = _vshuffoe("h")
    t["Wh_vunpackoor_WhVb"] = _vunpacko_or("ub", "uh", 8)
    t["Ww_vunpackoor_WwVh"] = _vunpacko_or("uh", "uw", 16)
    t["Qb_vshuffe_QhQh"] = _q_shuffe(1)
    t["Qh_vshuffe_QwQw"] = _q_shuffe(2)
    for suffix in ("R", "I"):
        t[f"Vb_vlut32_VbVb{suffix}"] = _vlut32("match")
        t[f"Vb_vlut32or_VbVbVb{suffix}"] = _vlut32("or")
        t[f"Wh_vlut16_VbVh{suffix}"] = _vlut16("match")
        t[f"Wh_vlut16or_WhVbVh{suffix}"] = _vlut16("or")
    t["Vb_vlut32_VbVbR_nomatch"] = _vlut32("nomatch")
    t["Wh_vlut16_VbVhR_nomatch"] = _vlut16("nomatch")
    # vcvt / vcvt2
    t["Vb_vcvt_VhfVhf"] = _vcvt_b_hf("b", False)
    t["Vub_vcvt_VhfVhf"] = _vcvt_b_hf("ub", False)
    t["Vb_vcvt2_VhfVhf"] = _vcvt_b_hf("b", True)
    t["Vub_vcvt2_VhfVhf"] = _vcvt_b_hf("ub", True)
    t["Whf_vcvt_Vb"] = _vcvt_hf_b("b", False)
    t["Whf_vcvt_Vub"] = _vcvt_hf_b("ub", False)
    t["Whf_vcvt2_Vb"] = _vcvt_hf_b("b", True)
    t["Whf_vcvt2_Vub"] = _vcvt_hf_b("ub", True)
    t["Vh_vcvt_Vhf"] = lambda u: _f_to_int(lanes(u, "hf"), "h")
    t["Vuh_vcvt_Vhf"] = lambda u: _f_to_int(lanes(u, "hf"), "uh")
    t["Vhf_vcvt_Vh"] = lambda u: lanes(u, "h").astype(np.float16)
    t["Vhf_vcvt_Vuh"] = lambda u: lanes(u, "uh").astype(np.float16)
    t["Vhf_vcvt_VsfVsf"] = _vcvt_hf_sf
    t["Wsf_vcvt_Vhf"] = _vcvt_sf_hf
    # f8
    t["V_vcvt_VhfVhf"] = _vcvt_f8_hf
    t["Whf_vcvt_V"] = _vcvt_hf_f8
    t["Whf_vadd_VV"] = _f8_binary(np.add)
    t["Whf_vsub_VV"] = _f8_binary(np.subtract)
    t["Whf_vmpy_VV"] = _f8_binary(np.multiply)
    t["Whf_vmpyacc_WhfVV"] = _f8_mpy_acc
    t["V_vfmax_VV"] = _f8_minmax(np.fmax)
    t["V_vfmin_VV"] = _f8_minmax(np.fmin)
    t["V_vfneg_V"] = _f8_neg
    t["V_vabs_V"] = _f8_abs
    t["Wqf16_equals_V"] = _qf16_from_f8
    t["V_equals_Vqf16"] = _f8_from_qf16
    # bf16
    t["Wsf_vadd_VbfVbf"] = _bf_widen(np.add)
    t["Wsf_vsub_VbfVbf"] = _bf_widen(np.subtract)
    t["Wsf_vmpy_VbfVbf"] = _bf_widen(np.multiply)
    t["Wsf_vmpyacc_WsfVbfVbf"] = _bf_mpy_acc
    t["Vbf_vmax_VbfVbf"] = _bf_minmax(np.fmax)
    t["Vbf_vmin_VbfVbf"] = _bf_minmax(np.fmin)
    t["Vbf_vcvt_VsfVsf"] = _vcvt_bf_sf
    t["Vbf_equals_Wqf32"] = _bf_from_qf32
    t["Q_vcmp_gt_VbfVbf"] = _bf_compare("")
    t["Q_vcmp_gtand_QVbfVbf"] = _bf_compare("&")
    t["Q_vcmp_gtor_QVbfVbf"] = _bf_compare("|")
    t["Q_vcmp_gtxacc_QVbfVbf"] = _bf_compare("^")
    # vilog2 (v81)
    t["Vw_vilog2_Vhf"] = _vilog2("hf", "h")
    t["Vw_vilog2_Vqf16"] = _vilog2("qf16", "h")
    t["Vw_vilog2_Vsf"] = _vilog2("sf", "w")
    t["Vw_vilog2_Vqf32"] = _vilog2("qf32", "w")
    return t


TABLE: dict[str, Callable] = _build()

#: Instructions deliberately left without semantics, and why.
UNMODELED = {
    "V_vgetqfext_VR": "reads the qfloat extension bits, which the model does not keep",
    "V_vgetqfextor_VVR": "reads the qfloat extension bits, which the model does not keep",
    "V_vsetqfext_VR": "writes the qfloat extension bits, which the model does not keep",
    "V_vmerge_VVw": "merges the qfloat extension bits, which the model does not keep",
    "dczeroa_A": "zeroes a cache line; the line size is not modeled",
    "dcinva_A": "drops dirty cache lines; the model has no cache",
}
