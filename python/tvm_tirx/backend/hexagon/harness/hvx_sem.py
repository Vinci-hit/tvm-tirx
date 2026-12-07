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
"""Numerical semantics of HVX instructions for the harness interpreter.

Most semantics are derived from the instruction table, not written per
instruction.  Every row of :mod:`tvm_tirx.backend.hexagon.hvx.table` carries
its assembly syntax, such as ``Vdd32.w=vadd(Vu32.h,Vv32.h)``, which names the
operation, the element type of every operand (``.b .ub .h .uh .w .uw .hf .sf
.qf16 .qf32``), whether an operand is one vector (``V``), a pair (``VV``), a
predicate (``Q``) or a scalar (``R``), and the modifiers (``:sat``, ``:rnd``,
``:<<1``).  :func:`semantics_for` parses that and builds a numpy function; a
small table of hand-written functions covers data movement (``valign``,
``vmux``, ``vshuffe``...) and stores, and :mod:`.hvx_sem_hand` covers the
instructions whose syntax does not say how lanes combine (``vdmpy``, ``vlut``,
``vcvt``, f8, bf16...).

Conventions (from the Hexagon V79 HVX Programmer's Reference):

* A vector is 128 bytes; a pair is 256 bytes, low vector first.
* A predicate has one bit per byte.  An element of k bytes is selected by the
  bit of its first byte; compares set all k bits.
* Widening operations (one vector in, a pair out, such as
  ``Vdd.w=vadd(Vu.h,Vv.h)``) put the results of the even input elements in the
  low vector and of the odd elements in the high vector.  Narrowing operations
  that take a pair (``Vd.hf=Vuu.qf32``) undo exactly that.
* A scalar ``Rt32.b`` feeds byte ``i % 4`` of Rt to element ``i`` (likewise
  ``.h`` and ``.ub``): the register is splatted.

Approximation: the qf16 and qf32 formats are modeled as IEEE fp16 and fp32
values.  Each qf operation rounds once to that precision, while the hardware
keeps an extra guard bit and normalizes lazily, so results may differ in the
last bit.  Use a tolerance when comparing qf outputs.

Instructions with no semantics here make the run ``incomplete``.  The
intentionally skipped groups are listed in :data:`SKIPPED_GROUPS`.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

VBYTES = 128

ELEM = {
    "b": np.dtype(np.int8),
    "ub": np.dtype(np.uint8),
    "h": np.dtype(np.int16),
    "uh": np.dtype(np.uint16),
    "w": np.dtype(np.int32),
    "uw": np.dtype(np.uint32),
    "hf": np.dtype(np.float16),
    "sf": np.dtype(np.float32),
    "qf16": np.dtype(np.float16),
    "qf32": np.dtype(np.float32),
}

#: Groups of instructions that have no value semantics here, and why.
SKIPPED_GROUPS = {
    "vgather, vscatter": "executed by the interpreter as asynchronous VTCM operations",
    "vgetqfext, vsetqfext, vmerge": "the qfloat extension bits are not modeled",
    "dczeroa, dcinva": "cache operations that change memory values",
}


class NoSemantics(Exception):
    """The instruction has no semantics in this module."""


# -- byte-level helpers -----------------------------------------------------


def raw(value) -> np.ndarray:
    """The bytes of a vector value (any dtype) as uint8."""
    arr = np.ascontiguousarray(np.asarray(value))
    if arr.dtype == np.bool_:
        raise NoSemantics("a predicate used as a vector")
    return arr.view(np.uint8).reshape(-1)


def lanes(value, elem: str) -> np.ndarray:
    return raw(value).view(ELEM[elem])


def pred(value) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype != np.bool_ or arr.size != VBYTES:
        raise NoSemantics("operand is not a 128-bit predicate")
    return arr


def splat_scalar(value, elem: str, nbytes: int = VBYTES) -> np.ndarray:
    """Rt32.<elem>: the 4 bytes of Rt repeated, viewed as <elem> lanes."""
    word = np.array([int(value) & 0xFFFFFFFF], dtype=np.uint32).view(np.uint8)
    return np.tile(word, nbytes // 4).view(ELEM[elem])


def _info(dtype):
    return np.iinfo(dtype) if dtype.kind in "iu" else np.finfo(dtype)


def saturate(x, dtype) -> np.ndarray:
    """Clamp wide values into ``dtype``; floats pass through."""
    if dtype.kind == "f":
        return np.asarray(x).astype(dtype)
    info = _info(dtype)
    x = np.asarray(x)
    if x.dtype.kind == "f":
        x = np.nan_to_num(np.trunc(x), nan=0.0)
    return np.clip(x, info.min, info.max).astype(dtype)


def wrap(x, dtype) -> np.ndarray:
    """Keep the low bits of wide integer values; round floats once."""
    x = np.asarray(x)
    if dtype.kind == "f":
        return x.astype(dtype)
    return x.astype(np.int64).astype(dtype)


def wide(x) -> np.ndarray:
    """Values in a type wide enough to compute without overflow or double rounding."""
    x = np.asarray(x)
    return x.astype(np.float64) if x.dtype.kind == "f" else x.astype(np.int64)


def even_odd(results: np.ndarray, dtype) -> np.ndarray:
    """Widening layout: even elements to the low vector, odd to the high vector."""
    out = np.asarray(results).astype(dtype)
    return np.concatenate([out[0::2], out[1::2]])


def interleave(even_src: np.ndarray, odd_src: np.ndarray) -> np.ndarray:
    out = np.empty(even_src.size + odd_src.size, dtype=even_src.dtype)
    out[0::2] = even_src
    out[1::2] = odd_src
    return out


# -- parsing the syntax column ----------------------------------------------

_OPND = re.compile(
    r"^(?P<neg>!)?(?P<reg>Vuu|Vvv|Vxx|Vu|Vv|Vw|Vx|Vs|Rtt|Rt|Rs|Qs|Qt|Qu|Qv|Qx|#[us]\d+)"
    r"(?P<bits>\d+)?(?:\.(?P<ty>\w+))?$"
)
_STMT = re.compile(r"^(?P<dst>V\w+|Q\w+)(?:\.(?P<dty>\w+))?(?P<acc>[+\-&|^]?)=(?P<rhs>.*)$")


def _parse_operand(text: str) -> dict:
    match = _OPND.match(text.strip())
    if not match:
        raise NoSemantics(f"operand {text!r}")
    reg = match["reg"]
    if reg.startswith("#"):
        kind = "imm"
    elif reg.startswith("Q"):
        kind = "Q"
    elif reg.startswith("R"):
        kind = "R"
    else:
        kind = "W" if len(reg) == 3 else "V"
    return {"kind": kind, "ty": match["ty"], "neg": bool(match["neg"]), "reg": reg}


def parse(syntax: str) -> dict:
    """Split ``Vdd32.w+=vmpy(Vu32.h,Rt32.h):sat`` into its parts."""
    body, *mods = syntax.replace(" ", "").split(":")
    match = _STMT.match(body)
    if not match:
        raise NoSemantics(f"syntax {syntax!r}")
    dst = match["dst"]
    rhs = match["rhs"]
    call = re.match(r"^(?P<op>[a-z_0-9]+)(?:\.(?P<cmp>\w+))?\((?P<args>.*)\)$", rhs)
    if call:
        op, cmp_kind = call["op"], call["cmp"]
        args = [_parse_operand(a) for a in call["args"].split(",")] if call["args"] else []
    else:  # "Vd32.hf=Vu32.qf16": a conversion or a move
        op, cmp_kind = "=", None
        args = [_parse_operand(rhs)] if not rhs.startswith("#") else []
        if rhs == "#0":
            op = "zero"
    return {
        "dst_kind": "Q" if dst.startswith("Q") else ("W" if dst[1:3] in ("dd", "xx") else "V"),
        "dst_ty": match["dty"],
        "acc": match["acc"],
        "op": op,
        "cmp": cmp_kind,
        "args": args,
        "mods": set(mods),
    }


# -- generic elementwise ----------------------------------------------------


def _operand_lanes(desc, value, ty, n_bytes):
    if desc["kind"] == "R":
        return splat_scalar(value, ty, n_bytes)
    return lanes(value, ty)


def _int_shift_amount(v, bits):
    """Per-lane signed shift amount of the vector-vector shifts (low log2(bits)+1 bits)."""
    width = bits.bit_length()  # bits=16 -> 5
    amt = np.asarray(v).astype(np.int64) & ((1 << width) - 1)
    return np.where(amt >= (1 << (width - 1)), amt - (1 << width), amt)


def _shift_left(x, s):
    return np.where(s >= 0, x << np.maximum(s, 0), x >> np.maximum(-s, 0))


def _binary(op, a, b, d_dtype, mods, src_dtype):
    """Elementwise ``op`` on wide values; returns wide values (before narrowing)."""
    if op == "vadd":
        return a + b
    if op == "vsub":
        return a - b
    if op in ("vmax", "vfmax"):
        return np.maximum(a, b)
    if op in ("vmin", "vfmin"):
        return np.minimum(a, b)
    if op == "vavg":
        return np.floor_divide(a + b + (1 if "rnd" in mods else 0), 2)
    if op == "vnavg":
        return np.floor_divide(a - b, 2)
    if op == "vabsdiff":
        return np.abs(a - b)
    if op in ("vmpy", "vmpyi"):
        prod = a * b
        if src_dtype.kind != "f":
            if "<<1" in mods:
                prod = (prod << 1) + (0x8000 if "rnd" in mods else 0)
                return prod >> 16
            if ">>16" in mods:
                return prod >> 16
        return prod
    if op in ("vasl", "vasr", "vlsr"):
        bits = src_dtype.itemsize * 8
        if np.ndim(b) == 0:
            s = np.int64(int(b) & (bits - 1))
        else:
            s = _int_shift_amount(b, bits)
        if op == "vasl":
            return _shift_left(a, s)
        if op == "vlsr":
            ua = a & ((1 << bits) - 1)
            return np.where(s >= 0, ua >> np.maximum(s, 0), ua << np.maximum(-s, 0))
        return _shift_left(a, -s)
    raise NoSemantics(op)


_ELEMENTWISE = {
    "vadd",
    "vsub",
    "vmax",
    "vmin",
    "vfmax",
    "vfmin",
    "vavg",
    "vnavg",
    "vabsdiff",
    "vmpy",
    "vmpyi",
    "vasl",
    "vasr",
    "vlsr",
}
_UNARY = {"vabs", "vneg", "vfneg"}


def _finish(result_wide, d_dtype, mods, d_is_float):
    if d_is_float:
        return np.asarray(result_wide).astype(d_dtype)
    if "sat" in mods:
        return saturate(result_wide, d_dtype)
    return wrap(result_wide, d_dtype)


def _make_elementwise(p, entry) -> Callable:
    op, mods = p["op"], p["mods"]
    d_ty = p["dst_ty"]
    if d_ty not in ELEM:
        raise NoSemantics(f"result type {d_ty}")
    d_dtype = ELEM[d_ty]
    args = list(p["args"])
    acc = p["acc"]
    for a in args:
        if a["kind"] in ("V", "W") and a["ty"] not in ELEM:
            raise NoSemantics(f"operand type {a['ty']}")
        if a["kind"] == "R" and a["ty"] is not None and a["ty"] not in ELEM:
            raise NoSemantics(f"scalar type {a['ty']}")
        if a["kind"] in ("Q", "imm"):
            raise NoSemantics("predicate or immediate operand")
    src = [a for a in args if a["kind"] in ("V", "W")]
    if not src:
        raise NoSemantics("no vector operand")
    s_ty = src[0]["ty"]
    s_dtype = ELEM[s_ty]
    widening = p["dst_kind"] == "W" and all(a["kind"] == "V" for a in src)
    if widening and d_dtype.itemsize != 2 * s_dtype.itemsize and d_dtype.kind != "f":
        raise NoSemantics("widening with an unexpected element size")
    if not widening and p["dst_kind"] == "W" and any(a["kind"] == "V" for a in src):
        raise NoSemantics("mixed pair and vector operands")
    if not widening and d_dtype.itemsize != s_dtype.itemsize:
        raise NoSemantics("narrowing elementwise form")
    d_is_float = d_dtype.kind == "f"
    if (d_is_float) != (s_dtype.kind == "f"):
        raise NoSemantics("int/float mix in an elementwise form")
    nbytes = VBYTES * (2 if src[0]["kind"] == "W" else 1)

    def fn(*vals):
        vals = list(vals)
        acc_val = vals.pop(0) if acc else None
        if op in _UNARY:
            (x,) = vals
            xa = wide(lanes(x, s_ty))
            r = np.abs(xa) if op == "vabs" else -xa
        else:
            ops = []
            for desc, v in zip(args, vals):
                if desc["kind"] == "R" and desc["ty"] is None:
                    ops.append(int(v))  # a shift amount
                else:
                    ops.append(wide(_operand_lanes(desc, v, desc["ty"], nbytes)))
            r = _binary(op, ops[0], ops[1], d_dtype, mods, s_dtype)
        if widening:
            r = np.concatenate([r[0::2], r[1::2]])
        if acc:
            if acc != "+":
                raise NoSemantics(f"accumulator {acc}=")
            r = wide(lanes(acc_val, d_ty)) + r
        return _finish(r, d_dtype, mods, d_is_float)

    return fn


def _make_compare(p) -> Callable:
    ty = p["args"][0]["ty"]
    if ty not in ELEM:
        raise NoSemantics(f"compare of {ty}")
    kind = p["cmp"]
    acc = p["acc"]
    size = ELEM[ty].itemsize
    cmp = {"eq": np.equal, "gt": np.greater}.get(kind)
    if cmp is None:
        raise NoSemantics(f"vcmp.{kind}")

    def fn(*vals):
        vals = list(vals)
        old = pred(vals.pop(0)) if acc else None
        a, b = (lanes(v, ty) for v in vals)
        bits = np.repeat(cmp(a, b), size)
        if acc == "&":
            return old & bits
        if acc == "|":
            return old | bits
        if acc == "^":
            return old ^ bits
        return bits

    return fn


def _make_convert(p) -> Callable:
    """``Vd.T=Vu.S`` conversions and moves."""
    (a,) = p["args"]
    d_ty, s_ty = p["dst_ty"], a["ty"]
    if d_ty is None and s_ty is None:
        return lambda x: raw(x).copy()
    if d_ty not in ELEM or s_ty not in ELEM:
        raise NoSemantics(f"conversion {s_ty} -> {d_ty}")
    d_dtype, s_dtype = ELEM[d_ty], ELEM[s_ty]
    pair_in = a["kind"] == "W"
    rnd = "rnd" in p["mods"]

    def convert(x):
        if d_dtype.kind == "f":
            return x.astype(d_dtype)
        if s_dtype.kind == "f":
            x = np.rint(x) if rnd else np.trunc(x)
        return saturate(x, d_dtype)

    def fn(x):
        src = lanes(x, s_ty)
        if pair_in:
            half = src.size // 2
            src = interleave(src[:half], src[half:])
        out = convert(wide(src))
        if out.itemsize * out.size not in (VBYTES, 2 * VBYTES):
            raise NoSemantics("conversion changes the vector size")
        return out

    return fn


def _make_narrow(p) -> Callable:
    """vsat / vround / vpack / narrowing vasr: two vectors of wide lanes into one."""
    op, mods = p["op"], p["mods"]
    d_dtype = ELEM.get(p["dst_ty"])
    args = p["args"]
    if d_dtype is None or any(a["ty"] not in ELEM for a in args if a["kind"] != "R"):
        raise NoSemantics("narrowing types")
    if any(a["kind"] == "W" for a in args):
        raise NoSemantics("narrowing from a pair")
    s_ty = args[0]["ty"]
    s_bits = ELEM[s_ty].itemsize * 8
    d_bits = d_dtype.itemsize * 8
    if s_bits != 2 * d_bits:
        raise NoSemantics("narrowing size")

    def fn(*vals):
        u, v = wide(lanes(vals[0], s_ty)), wide(lanes(vals[1], args[1]["ty"]))
        if op == "vasr":
            sh = int(vals[2]) & (s_bits - 1)
            rnd = (1 << (sh - 1)) if ("rnd" in mods and sh > 0) else 0
            u, v = (u + rnd) >> sh, (v + rnd) >> sh
        elif op == "vround":
            half = 1 << (d_bits - 1)
            u, v = (u + half) >> d_bits, (v + half) >> d_bits
        if op == "vpack":
            r = np.concatenate([v, u])
        else:
            r = interleave(v, u)
        return saturate(r, d_dtype) if (op != "vasr" or "sat" in mods) else wrap(r, d_dtype)

    return fn


def _make_vrmpy(p) -> Callable:
    """vrmpy: each word lane is the dot product of 4 byte lanes."""
    args = p["args"]
    if p["dst_kind"] != "V" or any(a["kind"] in ("W", "imm") for a in args):
        raise NoSemantics("pair forms of vrmpy")
    d_dtype = ELEM[p["dst_ty"]]

    def fn(*vals):
        vals = list(vals)
        acc = vals.pop(0) if p["acc"] else None
        a = wide(lanes(vals[0], args[0]["ty"]))
        b = wide(_operand_lanes(args[1], vals[1], args[1]["ty"], VBYTES))
        r = (a * b).reshape(-1, 4).sum(axis=1)
        if acc is not None:
            r = r + wide(lanes(acc, p["dst_ty"]))
        return wrap(r, d_dtype)

    return fn


def _make_widen_move(p) -> Callable:
    """vunpack (sequential) and vsxt / vzxt (even/odd)."""
    (a,) = p["args"]
    d_dtype = ELEM[p["dst_ty"]]

    def fn(x):
        src = wide(lanes(x, a["ty"]))
        if p["op"] == "vunpack":
            return src.astype(d_dtype)
        return even_odd(src, d_dtype)

    return fn


# -- hand-written data movement -----------------------------------------------


def _valign(u, v, r):
    cat = np.concatenate([raw(v), raw(u)])
    r = int(r) & (VBYTES - 1)
    return cat[r : r + VBYTES].copy()


def _vlalign(u, v, r):
    r = int(r) & (VBYTES - 1)
    return _valign(u, v, VBYTES - r) if r else raw(u).copy()


def _vror(u, r):
    return np.roll(raw(u), -(int(r) & (VBYTES - 1)))


def _vmux(q, u, v):
    return np.where(pred(q), raw(u), raw(v))


def _vswap(q, u, v):
    q = pred(q)
    return np.concatenate([np.where(q, raw(v), raw(u)), np.where(q, raw(u), raw(v))])


def _vsetq(r):
    n = int(r) & (VBYTES - 1)
    return np.arange(VBYTES) < n


def _vsetq2(r):
    n = int(r) & (VBYTES - 1)
    return np.arange(VBYTES) < (n if n else VBYTES)


def _splat(elem):
    dtype = ELEM[elem]
    unsigned = np.dtype(f"u{dtype.itemsize}")

    def fn(r):
        value = int(r) & ((1 << (8 * dtype.itemsize)) - 1)
        return np.full(VBYTES // dtype.itemsize, value, dtype=unsigned).view(dtype)

    return fn


def _shuffe(elem, odd):
    def fn(u, v):
        a, b = lanes(u, elem), lanes(v, elem)
        k = 1 if odd else 0
        return interleave(b[k::2], a[k::2])

    return fn


def _deal(elem):
    def fn(u):
        a = lanes(u, elem)
        return np.concatenate([a[0::2], a[1::2]])

    return fn


def _shuff(elem):
    def fn(u):
        a = lanes(u, elem)
        half = a.size // 2
        return interleave(a[:half], a[half:])

    return fn


def _condacc(elem, negate, sub):
    size = ELEM[elem].itemsize

    def fn(q, x, u):
        sel = pred(q)[::size]
        if negate:
            sel = ~sel
        a, b = wide(lanes(x, elem)), wide(lanes(u, elem))
        r = np.where(sel, a - b if sub else a + b, a)
        return wrap(r, ELEM[elem])

    return fn


def _q_to_v(negate, accumulate):
    def fn(*vals):
        vals = list(vals)
        old = raw(vals.pop(0)) if accumulate else None
        q, r = pred(vals[0]), splat_scalar(vals[1], "ub")
        if negate:
            q = ~q
        out = np.where(q, r, 0).astype(np.uint8)
        return out | old if accumulate else out

    return fn


def _v_to_q(accumulate):
    def fn(*vals):
        vals = list(vals)
        old = pred(vals.pop(0)) if accumulate else None
        bits = (raw(vals[0]) & splat_scalar(vals[1], "ub")) != 0
        return old | bits if accumulate else bits

    return fn


def _vand_qv(negate):
    def fn(q, u):
        q = pred(q)
        return np.where(~q if negate else q, raw(u), 0).astype(np.uint8)

    return fn


def _vextract(u, r):
    return np.int32(raw(u).view(np.int32)[(int(r) & (VBYTES - 1)) >> 2])


def _vinsert(x, r):
    out = raw(x).view(np.int32).copy()
    out[0] = np.int32(np.uint32(int(r) & 0xFFFFFFFF).view(np.int32))
    return out


HANDWRITTEN: dict[str, Callable] = {
    "V_hi_W": lambda w: raw(w)[VBYTES:].copy(),
    "V_lo_W": lambda w: raw(w)[:VBYTES].copy(),
    "W_vcombine_VV": lambda u, v: np.concatenate([raw(v), raw(u)]),
    "V_vzero": lambda: np.zeros(VBYTES, np.uint8),
    "W_vzero": lambda: np.zeros(2 * VBYTES, np.uint8),
    "V_vsplat_R": _splat("w"),
    "Vb_vsplat_R": _splat("b"),
    "Vh_vsplat_R": _splat("h"),
    "V_valign_VVR": _valign,
    "V_valign_VVI": _valign,
    "V_vlalign_VVR": _vlalign,
    "V_vlalign_VVI": _vlalign,
    "V_vror_VR": _vror,
    "V_vmux_QVV": _vmux,
    "W_vswap_QVV": _vswap,
    "V_vand_VV": lambda u, v: raw(u) & raw(v),
    "V_vor_VV": lambda u, v: raw(u) | raw(v),
    "V_vxor_VV": lambda u, v: raw(u) ^ raw(v),
    "V_vnot_V": lambda u: ~raw(u),
    "V_vand_QR": _q_to_v(False, False),
    "V_vand_QnR": _q_to_v(True, False),
    "V_vandor_VQR": _q_to_v(False, True),
    "V_vandor_VQnR": _q_to_v(True, True),
    "Q_vand_VR": _v_to_q(False),
    "Q_vandor_QVR": _v_to_q(True),
    "V_vand_QV": _vand_qv(False),
    "V_vand_QnV": _vand_qv(True),
    "Q_and_QQ": lambda a, b: pred(a) & pred(b),
    "Q_and_QQn": lambda a, b: pred(a) & ~pred(b),
    "Q_or_QQ": lambda a, b: pred(a) | pred(b),
    "Q_or_QQn": lambda a, b: pred(a) | ~pred(b),
    "Q_xor_QQ": lambda a, b: pred(a) ^ pred(b),
    "Q_not_Q": lambda a: ~pred(a),
    "Q_vsetq_R": _vsetq,
    "Q_vsetq2_R": _vsetq2,
    "R_vextract_VR": _vextract,
    "Vw_vinsert_VwR": _vinsert,
    "Vb_vshuffe_VbVb": _shuffe("b", False),
    "Vh_vshuffe_VhVh": _shuffe("h", False),
    "Vb_vshuffo_VbVb": _shuffe("b", True),
    "Vh_vshuffo_VhVh": _shuffe("h", True),
    "Vb_vdeal_Vb": _deal("b"),
    "Vh_vdeal_Vh": _deal("h"),
    "Vb_vshuff_Vb": _shuff("b"),
    "Vh_vshuff_Vh": _shuff("h"),
}
for _e, _neg in (("b", False), ("h", False), ("w", False)):
    HANDWRITTEN[f"V{_e}_condacc_QV{_e}V{_e}"] = _condacc(_e, False, False)
    HANDWRITTEN[f"V{_e}_condacc_QnV{_e}V{_e}"] = _condacc(_e, True, False)
    HANDWRITTEN[f"V{_e}_condnac_QV{_e}V{_e}"] = _condacc(_e, False, True)
    HANDWRITTEN[f"V{_e}_condnac_QnV{_e}V{_e}"] = _condacc(_e, True, True)

#: Stores: name -> whether the predicate is negated.
STORES = {
    "vmem_QRIV": False,
    "vmem_QRIV_nt": False,
    "vmem_QnRIV": True,
    "vmem_QnRIV_nt": True,
}

#: Instructions with no effect on values or memory (cache hints).
#: The model has no caches, so clean (write-back) operations change nothing either.
NO_EFFECT = {"dcfetch_A", "l2fetch_AR", "l2fetch_AP", "dccleana_A", "dccleaninva_A"}

_SKIP_OPS = {
    "vcvt",
    "vcvt2",
    "vmpye",
    "vmpyo",
    "vmpyie",
    "vmpyieo",
    "vadd_vclb",
}  # see hvx_sem_hand


def semantics_for(entry) -> Callable:
    """A numpy function computing ``entry``'s result bytes/lanes, or raise NoSemantics."""
    if entry.name in HANDWRITTEN:
        return HANDWRITTEN[entry.name]
    from . import hvx_sem_hand  # pylint: disable=import-outside-toplevel

    if entry.name in hvx_sem_hand.TABLE:
        return hvx_sem_hand.TABLE[entry.name]
    if entry.name in hvx_sem_hand.UNMODELED:
        raise NoSemantics(hvx_sem_hand.UNMODELED[entry.name])
    if entry.name.startswith(("vgather", "vscatter")):
        raise NoSemantics("gather/scatter are executed by the interpreter, not as values")
    if ".f8" in entry.syntax or ".bf" in entry.syntax or "vclb" in entry.syntax:
        raise NoSemantics("f8/bf16 formats")
    if ":carry" in entry.syntax:
        raise NoSemantics("carry forms")
    p = parse(entry.syntax)
    op = p["op"]
    if op in _SKIP_OPS:
        raise NoSemantics(op)
    if op == "vcmp":
        return _make_compare(p)
    if op == "=":
        return _make_convert(p)
    if op in ("vsat", "vround", "vpack") or (
        op == "vasr" and len(p["args"]) == 3 and p["args"][2]["kind"] == "R"
    ):
        return _make_narrow(p)
    if op == "vrmpy":
        return _make_vrmpy(p)
    if op in ("vunpack", "vsxt", "vzxt"):
        return _make_widen_move(p)
    if op in _ELEMENTWISE or op in _UNARY:
        if op in _UNARY and len(p["args"]) != 1:
            raise NoSemantics(op)
        if op in _ELEMENTWISE and len(p["args"]) != 2:
            raise NoSemantics(f"{op} with {len(p['args'])} operands")
        if p["args"][-1]["kind"] == "W" and op in ("vasr",):
            raise NoSemantics("pair-shift forms")
        return _make_elementwise(p, entry)
    raise NoSemantics(op)


def _build():
    from ..hvx.table import ENTRIES  # pylint: disable=import-outside-toplevel

    table, missing = {}, {}
    for entry in ENTRIES:
        if entry.name in STORES or entry.name in NO_EFFECT:
            continue
        try:
            table[entry.name] = semantics_for(entry)
        except NoSemantics as err:
            missing[entry.name] = str(err)
    return table, missing


_TABLE: dict | None = None
_MISSING: dict | None = None


def table() -> tuple[dict, dict]:
    """``(supported, missing)``: name -> function, and name -> reason it is missing."""
    global _TABLE, _MISSING  # pylint: disable=global-statement
    if _TABLE is None:
        _TABLE, _MISSING = _build()
    return _TABLE, _MISSING
