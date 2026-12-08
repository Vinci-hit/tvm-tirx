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
"""hexagon-lite idioms: plain functions over bare ``T.hvx`` / ``T.hexagon`` calls.

A *library*, not a primitive family (same rule as ``txl.idioms``): every
function expands to the instruction sequence its docstring lists, nothing
else, and every intermediate is bound once (``let``), so the IR reads like the
C it replaces.  The vector idioms are ports of llama.cpp's ``htp/hvx-*.h``
helpers and keep their names without the ``hvx_vec_`` prefix.

Conventions: a "vector" is one 1024-bit HVX register; ``f32`` vectors are 32
IEEE floats (``Vsf``), ``qf32`` vectors are Qualcomm's intermediate float
format, the result of every float multiply/add before ``Vsf_equals_Vqf32``.

Groups (with the llama.cpp call share they cover, over all of ``htp/``):

* arithmetic, splat, convert: ``add_f32 mul_f32 sub_f32 mac_qf32 splat_f32
  f16_to_f32 f32_to_f16`` (about two thirds of all ``hvx_vec_*`` calls);
* reductions: ``reduce_sum_f32 reduce_max_f32 lane0``;
* math: ``exp_f32 inverse_f32 rsqrt_f32 sigmoid_f32 silu_f32 sincos_f32``
  (+ ``floor_f32 truncate_f32`` that ``exp`` and ``sincos`` need);
* lanes: ``deinterleave_f32`` / ``interleave_f32`` (even/odd elements) and
  ``rotate_f32`` (rope's rotation);
* rows: ``row_map`` / ``row_reduce`` loop over the vectors of one VTCM row;
* work split and copies: ``split`` / ``row_blocks`` / ``copy`` / ``copy_shared``;
* HMX: ``tiles_from_rows`` / ``rows_from_tiles`` (f32 or f16 rows <-> fp16
  tiles, on the vector forms ``tile_pair_from_f32`` / ``f32_from_tile_pair`` /
  ``transpose_words_32``), ``dequant_tile`` (Q4_0 / Q8_0 weight tiles -> fp16
  tiles, on ``tile_scales`` / ``tile_pairs_from_i8``), ``hmx_scales`` and the
  synchronous ``hmx_matmul``.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Sequence

from tvm_tirx.script import tirx as T
from tvm_tirx.script.ir_builder.base import IRBuilder
from tvm_tirx.tirx.script import ir_builder as I

from .. import quant
from . import entry
from .memory import VBuf, dma, is_shared, local, rows

H = T.hvx

F32_LANES = 32
F16_LANES = 64


def let(value, name: str | None = None):
    """Bind ``value`` once; later uses read the variable, not the expression."""
    return I.bind_(value, name=name)


def f32_bits(x: float) -> int:
    """The IEEE-754 bit pattern of a Python float, as an int32 literal."""
    return struct.unpack("<i", struct.pack("<f", float(x)))[0]


def _word(x):
    if isinstance(x, (int, float)):
        return f32_bits(x)
    dtype = str(x.ty.dtype)
    if dtype == "float32":
        return T.reinterpret(x, ty="int32")
    if dtype in ("int32", "uint32"):
        return x
    raise TypeError(f"splat_f32 needs a float32 scalar, got {dtype}")


# ---------------------------------------------------------------------------
# splat, f32 arithmetic through qf32, conversions
# ---------------------------------------------------------------------------


def splat_f32(x):
    """``V_vsplat_R(bits(x))``: ``x`` in all 32 lanes (Python float or float32 scalar)."""
    return let(T.reinterpret(H.V_vsplat_R(_word(x)), ty="float32x32"))


def zero():
    """``V_vzero``."""
    return let(H.V_vzero())


def to_qf32(a):
    """``Vqf32_vadd_VsfVsf(a, 0)``: IEEE f32 -> qf32 (v79 has no direct convert)."""
    return let(H.Vqf32_vadd_VsfVsf(a, H.V_vzero()))


def from_qf32(q):
    """``Vsf_equals_Vqf32``: qf32 -> IEEE f32."""
    return let(H.Vsf_equals_Vqf32(q))


def add_f32(a, b):
    """``Vsf_equals_Vqf32(Vqf32_vadd_VsfVsf(a, b))`` (llama.cpp ``hvx_vec_add_f32_f32``)."""
    return let(H.Vsf_equals_Vqf32(H.Vqf32_vadd_VsfVsf(a, b)))


def sub_f32(a, b):
    """``Vsf_equals_Vqf32(Vqf32_vsub_VsfVsf(a, b))``."""
    return let(H.Vsf_equals_Vqf32(H.Vqf32_vsub_VsfVsf(a, b)))


def mul_f32(a, b):
    """``Vsf_equals_Vqf32(Vqf32_vmpy_VsfVsf(a, b))`` (``hvx_vec_mul_f32_f32``)."""
    return let(H.Vsf_equals_Vqf32(H.Vqf32_vmpy_VsfVsf(a, b)))


def max_f32(a, b):
    """``Vsf_vmax_VsfVsf``."""
    return let(H.Vsf_vmax_VsfVsf(a, b))


def mac_qf32(acc, a, b):
    """``Vqf32_vadd_Vqf32Vqf32(acc, Vqf32_vmpy_VsfVsf(a, b))``: qf32 ``acc + a*b``."""
    return let(H.Vqf32_vadd_Vqf32Vqf32(acc, H.Vqf32_vmpy_VsfVsf(a, b)))


def f16_to_f32(v):
    """One f16 vector -> two f32 vectors ``(lo, hi)`` in element order.

    ``Vh_vshuff_Vh`` + ``Wsf_vmpy_VhfVhf(v, 1.0)`` + ``V_lo_W`` / ``V_hi_W``
    (llama.cpp ``hvx_vec_f16_to_f32``: the shuffle puts element ``i`` of each
    half in the even/odd lanes that the widening multiply splits apart).
    """
    one = H.Vh_vsplat_R(0x3C00)  # 1.0 in f16
    pair = let(H.Wsf_vmpy_VhfVhf(H.Vh_vshuff_Vh(v), one))
    return (
        let(T.reinterpret(H.V_lo_W(pair), ty="float32x32")),
        let(T.reinterpret(H.V_hi_W(pair), ty="float32x32")),
    )


def f32_to_f16(lo, hi):
    """Two f32 vectors (elements 0-31, 32-63) -> one f16 vector.

    ``Vqf32_vadd_VsfVsf(x, 0)`` twice, ``Vhf_equals_Wqf32(W_vcombine_VV(hi, lo))``,
    then ``Vh_vdeal_Vh`` to undo the interleave (``hvx_vec_f32_to_f16``).
    """
    q0 = H.Vqf32_vadd_VsfVsf(lo, H.V_vzero())
    q1 = H.Vqf32_vadd_VsfVsf(hi, H.V_vzero())
    shuffled = H.Vhf_equals_Wqf32(H.W_vcombine_VV(q1, q0))
    return let(T.reinterpret(H.Vh_vdeal_Vh(shuffled), ty="float16x64"))


def f16_bits(x: float) -> int:
    """The IEEE fp16 bit pattern of a Python float."""
    return struct.unpack("<H", struct.pack("<e", float(x)))[0]


# ---------------------------------------------------------------------------
# HMX tiles: a tile holds row pairs interleaved (element (i, j) is halfword
# (i // 2) * 64 + 2 * j + i % 2), so one vector is rows 2p and 2p + 1 of a
# 32 x 32 tile, alternating.  That is exactly the "shuffled" fp16 order HVX's
# qf32 -> hf conversion produces and its hf -> sf widening multiply consumes,
# so moving between f32 rows and tiles needs no shuffle instruction at all.
# ---------------------------------------------------------------------------

HMX_TILE = 32


def tile_pair_from_f32(a, b):
    """Two f32 rows of 32 (tile rows ``2p``, ``2p+1``) -> one tile row-pair vector.

    ``Vqf32_vadd_VsfVsf(x, 0)`` twice, ``Vhf_equals_Wqf32(W_vcombine_VV(qb, qa))``:
    ``f32_to_f16`` without its final ``vdeal`` (llama.cpp's
    ``hvx_vec_f32_to_f16_shuff``).
    """
    qa = H.Vqf32_vadd_VsfVsf(a, H.V_vzero())
    qb = H.Vqf32_vadd_VsfVsf(b, H.V_vzero())
    return let(T.reinterpret(H.Vhf_equals_Wqf32(H.W_vcombine_VV(qb, qa)), ty="float16x64"))


def f32_from_tile_pair(v):
    """One tile row-pair vector -> its two rows as f32 vectors ``(row 2p, row 2p+1)``.

    ``Wsf_vmpy_VhfVhf(v, 1.0)`` then ``V_lo_W`` / ``V_hi_W``: the widening
    multiply puts even halfwords (row ``2p``) in the low vector and odd ones in
    the high vector (``f16_to_f32`` without its ``vshuff``).
    """
    pair = let(H.Wsf_vmpy_VhfVhf(v, H.Vh_vsplat_R(f16_bits(1.0))))
    return (
        let(T.reinterpret(H.V_lo_W(pair), ty="float32x32")),
        let(T.reinterpret(H.V_hi_W(pair), ty="float32x32")),
    )


def _bitrev5(j: int) -> int:
    return int(f"{j:05b}"[::-1], 2)


def transpose_words_32(rows):
    """32 vectors holding a 32 x 32 matrix of 32-bit words (one row each) -> its columns.

    Five rounds of ``W_vshuff_VVR`` over row pairs 1, 2, 4, 8, 16 apart with
    element sizes 4, 8, 16, 32, 64 bytes, then ``V_lo_W`` / ``V_hi_W``: 80
    shuffles, no memory (llama.cpp ``hmx_transpose_k_pair_tiles_vshuff``).
    Each round moves one bit of the column index into the register index, so
    column ``j`` ends up in register ``bitreverse5(j)``; the list returned is in
    column order.
    """
    regs = list(rows)
    if len(regs) != 32:
        raise ValueError(f"transpose_words_32 needs 32 vectors, got {len(regs)}")
    for level in range(5):
        dist, size = 1 << level, 4 << level
        for i in range(32):
            if i & dist:
                continue
            pair = let(H.W_vshuff_VVR(regs[i + dist], regs[i], -size))
            regs[i], regs[i + dist] = let(H.V_lo_W(pair)), let(H.V_hi_W(pair))
    return [regs[_bitrev5(j)] for j in range(32)]


def tiles_from_rows(
    tiles: VBuf,
    src: VBuf,
    row_tiles: int,
    col_tiles: int,
    *,
    transpose: bool = False,
    index: Callable | None = None,
):
    """Rows -> fp16 HMX tiles: block ``(r, c)`` of ``src`` (rows ``32r..``, columns
    ``32c..``) becomes tile ``index(r, c)`` (default ``r * col_tiles + c``).

    The three forms an HMX operand takes (llama.cpp ``htp/hmx-utils.h``):

    * f32 rows, as they are (activations, ``hmx_f16_transfer_act``): per tile
      16 x (two ``vmem`` loads, ``tile_pair_from_f32``, one ``vmem`` store);
    * f16 rows, as they are (``V`` in attention: rows are the dot dimension,
      ``hmx_interleave_cols_to_tiles``): per row pair and 64 columns, two loads,
      ``W_vshuff_VVR(r1, r0, -2)`` and two stores, one into each of two tiles;
    * f16 rows, ``transpose=True`` (``K`` in attention or ``N x K`` weights:
      rows are the output dimension, ``hmx_interleave_rows_to_tiles``): per 32
      rows and 64 columns, 32 loads, :func:`transpose_words_32` and 32 stores.
      A transposed tile's row pair is one column pair of ``src``, i.e. one
      32-bit word column, so the tile transpose is a word transpose.

    f16 rows go 64 columns (two tiles) per vector, so ``col_tiles`` is even.
    """
    index = index or (lambda r, c: r * col_tiles + c)
    if src.dtype == "float32":
        if transpose:
            raise NotImplementedError("transposed tiles from f32 rows: convert to f16 first")
        with T.serial(row_tiles) as r, T.serial(col_tiles) as c, T.serial(HMX_TILE // 2) as p:
            IRBuilder.name_many(["r", "c", "p"], [r, c, p])
            a = src.vload(HMX_TILE * r + 2 * p, HMX_TILE * c)
            b = src.vload(HMX_TILE * r + 2 * p + 1, HMX_TILE * c)
            tiles.vstore(index(r, c), 64 * p, tile_pair_from_f32(a, b))
        return
    if src.dtype != "float16":
        raise TypeError(f"tiles_from_rows takes float32 or float16 rows, got {src.dtype}")
    if col_tiles % 2:
        raise ValueError(f"f16 rows go two tiles per vector; col_tiles={col_tiles} is odd")
    if transpose:
        with T.serial(row_tiles) as r, T.serial(col_tiles // 2) as h:
            IRBuilder.name_many(["r", "h"], [r, h])
            cols = transpose_words_32([src.vload(HMX_TILE * r + j, 64 * h) for j in range(32)])
            for q in range(16):
                tiles.vstore(index(r, 2 * h), 64 * q, cols[q])
                tiles.vstore(index(r, 2 * h + 1), 64 * q, cols[16 + q])
        return
    with T.serial(row_tiles) as r, T.serial(col_tiles // 2) as h, T.serial(HMX_TILE // 2) as p:
        IRBuilder.name_many(["r", "h", "p"], [r, h, p])
        v0 = src.vload(HMX_TILE * r + 2 * p, 64 * h)
        v1 = src.vload(HMX_TILE * r + 2 * p + 1, 64 * h)
        pair = let(H.W_vshuff_VVR(v1, v0, -2))
        tiles.vstore(index(r, 2 * h), 64 * p, H.V_lo_W(pair))
        tiles.vstore(index(r, 2 * h + 1), 64 * p, H.V_hi_W(pair))


def rows_from_tiles(
    dst: VBuf,
    tiles: VBuf,
    row_tiles: int,
    col_tiles: int,
    *,
    index: Callable | None = None,
    combine: Callable | None = None,
):
    """fp16 tiles -> f32 rows, the inverse of :func:`tiles_from_rows` for f32 rows.

    Per tile 16 x (one ``vmem`` load, ``f32_from_tile_pair``, two ``vmem``
    stores); llama.cpp's ``hmx_f16_transfer_output``.  With ``combine``, each
    row vector is ``combine(old, new, row)`` of the vector already in ``dst``
    and the tile's (one more load per store): an epilogue such as attention's
    ``o = o * alpha[row] + pv``.
    """
    index = index or (lambda r, c: r * col_tiles + c)
    with T.serial(row_tiles) as r, T.serial(col_tiles) as c, T.serial(HMX_TILE // 2) as p:
        IRBuilder.name_many(["r", "c", "p"], [r, c, p])
        pair = f32_from_tile_pair(tiles.vload(index(r, c), 64 * p))
        for half, value in enumerate(pair):
            row = HMX_TILE * r + 2 * p + half
            if combine is not None:
                value = combine(dst.vload(row, HMX_TILE * c), value, row)
            dst.vstore(row, HMX_TILE * c, value)


def tile_scales(v):
    """32 fp16 per-column scales (the low 64 bytes of ``v``) -> the scale vector of a
    tile row pair, where halfword ``2n + i % 2`` is column ``n``: each scale twice.

    ``V_lo_W(W_vshuff_VVR(v, v, -2))``.
    """
    return let(H.V_lo_W(H.W_vshuff_VVR(v, v, -2)))


def tile_pairs_from_i8(plane, scale):
    """128 int8 weights holding rows ``k0 .. k0+3`` of 32 columns (byte ``4n + j`` is
    row ``k0 + j`` of column ``n``) -> the fp16 tile row pairs ``(k0, k0+1)`` and
    ``(k0+2, k0+3)``, times the per-column ``scale`` (:func:`tile_scales`).

    ``Wh_vunpack_Vb`` widens the bytes to halfwords, ``W_vdeal_VVR(hi, lo, -4)``
    deals the 32-bit words (even words, rows ``k0, k0+1``, to the low vector, odd
    words to the high one), then per vector ``Vhf_equals_Vh`` and
    ``Vhf_equals_Vqf16(Vqf16_vmpy_VhfVhf(., scale))`` (llama.cpp
    ``dequantize_q8_0_fp16_tile_step``).  No table, no gather.
    """
    wide = let(H.Wh_vunpack_Vb(plane))
    dealt = let(H.W_vdeal_VVR(H.V_hi_W(wide), H.V_lo_W(wide), -4))
    return tuple(
        let(H.Vhf_equals_Vqf16(H.Vqf16_vmpy_VhfVhf(H.Vhf_equals_Vh(half), scale)))
        for half in (H.V_lo_W(dealt), H.V_hi_W(dealt))
    )


def dequant_tile(dst: VBuf, i, src: VBuf, r, fmt: str):
    """Quantized weight tile ``r`` of ``src`` -> fp16 HMX tile ``i`` of ``dst``.

    ``src`` rows are tiles in llama.cpp's tiled format (``hexagon.quant``):
    ``q8_0`` is eight int8 planes, ``q4_0`` four nibble planes that split into
    two int8 planes each (``V_vand_VV`` / ``Vub_vlsr_VubR`` by 4, then
    ``Vb_vsub_VbVb`` of 8).  Every int8 plane is two tile row pairs
    (:func:`tile_pairs_from_i8`); one scale load per tile.  llama.cpp's
    ``dequantize_tiled_weight_to_fp16_task_{q4_0,q8_0}``.
    """
    if fmt not in quant.FORMATS:
        raise ValueError(f"unknown weight format {fmt!r}; expected one of {quant.FORMATS}")
    scale = tile_scales(src.vload(r, quant.SCALES_AT[fmt]))
    if fmt == "q8_0":
        planes = [src.vload(r, 128 * p) for p in range(8)]
    else:
        low, eight = H.Vb_vsplat_R(0x0F), H.Vb_vsplat_R(8)
        planes = []
        for p in range(4):
            nibbles = let(src.vload(r, 128 * p))
            planes.append(let(H.Vb_vsub_VbVb(H.V_vand_VV(nibbles, low), eight)))
            planes.append(let(H.Vb_vsub_VbVb(H.Vub_vlsr_VubR(nibbles, 4), eight)))
    for p, plane in enumerate(planes):
        for h, value in enumerate(tile_pairs_from_i8(plane, scale)):
            dst.vstore(i, 64 * (2 * p + h), value)


def hmx_scales(buf, scale: float = 1.0, bias: float = 0.0):
    """Fill the 256-byte HMX column-scale area ``buf`` (128 fp16, 256-byte aligned).

    Word ``n`` (``n < 32``) is ``fp16(scale) | fp16(bias) << 16``; the second
    128 bytes are zero (llama.cpp ``hmx_init_column_scales``).  Two ``vmem``.
    """
    word = f16_bits(scale) | (f16_bits(bias) << 16)
    buf.vstore(0, H.V_vsplat_R(word))
    buf.vstore(64, H.V_vzero())


def hmx_matmul(out, act, wt, scales, n_row_tiles, n_col_tiles, n_dot_tiles):
    """One synchronous HMX job: ``hmx_push(...)`` then ``hmx_pop()``.

    ``out[r][c] = sum_d act[r][d] @ wt[c][d]`` (scaled per column), tiles as in
    ``hmx_tiles``; arguments are the first tile of each buffer (``buf.ptr(0, 0)``
    or a stage view's).  llama.cpp's ``hmx_f16_mm_2d_seq`` waits the same way;
    to overlap the job with HVX work, push it in one stage of a staged
    ``hxl.stream`` and pop it in a later one (see ``kernels/matmul.py``).
    """
    T.hexagon.hmx_push(out, act, wt, scales, n_row_tiles, n_col_tiles, n_dot_tiles)
    T.hexagon.hmx_pop()


# ---------------------------------------------------------------------------
# reductions
# ---------------------------------------------------------------------------


def reduce_sum_f32(v):
    """Sum of the 32 lanes, in every lane: 5 x (``V_vror_VR`` + ``Vsf_vadd_VsfVsf``)."""
    for width in (4, 8, 16, 32, 64):
        v = let(H.Vsf_vadd_VsfVsf(v, H.V_vror_VR(v, width)))
    return v


def reduce_max_f32(v):
    """Max of the 32 lanes, in every lane: 5 x (``V_vror_VR`` + ``Vsf_vmax_VsfVsf``)."""
    for width in (4, 8, 16, 32, 64):
        v = let(H.Vsf_vmax_VsfVsf(H.V_vror_VR(v, width), v))
    return v


def lane0(v, dtype: str = "float32"):
    """Lane 0 as a scalar: ``R_vextract_VR(v, 0)`` reinterpreted to ``dtype``."""
    return let(T.reinterpret(H.R_vextract_VR(v, 0), ty=dtype))


# ---------------------------------------------------------------------------
# math: ports of hvx-floor.h, hvx-exp.h, hvx-inverse.h, hvx-sqrt.h, hvx-sigmoid.h
# ---------------------------------------------------------------------------

_MANTLEN = 23
_EXPBIAS = 127


def _w(x):
    """A vector of the int32 bit pattern ``x`` (``V_vsplat_R``)."""
    return H.V_vsplat_R(x)


def truncate_f32(v):
    """Round toward zero, as int32 lanes (``hvx_vec_truncate_f32``, 12 instructions)."""
    zero_v = H.V_vzero()
    negative = let(H.Q_vcmp_gt_VwVw(zero_v, v))
    expo = let(H.Vw_vsub_VwVw(H.V_vand_VV(H.Vuw_vlsr_VuwR(v, _MANTLEN), _w(0xFF)), _w(_EXPBIAS)))
    negexp = let(H.Q_vcmp_gt_VwVw(zero_v, expo))
    shift = H.Vw_vsub_VwVw(_w(_MANTLEN), expo)
    mant = H.Vw_vadd_VwVw(H.V_vand_VV(v, _w(0x7FFFFF)), _w(0x800000))
    out = let(H.V_vmux_QVV(negexp, zero_v, H.Vw_vasr_VwVw(mant, shift)))
    return let(H.V_vmux_QVV(negative, H.Vw_vsub_VwVw(zero_v, out), out))


def floor_f32(v):
    """Floor, as f32 lanes (``hvx_vec_floor_f32``: bit tricks on the mantissa).

    Like the original, ``floor(-0.0)`` is ``-1.0`` (the sign bit makes it "negative").
    """
    zero_v = H.V_vzero()
    negative = let(H.Q_vcmp_gt_VwVw(zero_v, v))
    expo = let(H.Vw_vsub_VwVw(H.V_vand_VV(H.Vuw_vlsr_VuwR(v, _MANTLEN), _w(0xFF)), _w(_EXPBIAS)))
    negexp = let(H.Q_vcmp_gt_VwVw(zero_v, expo))
    exp_lt_mant = let(H.Q_vcmp_gt_VwVw(_w(_MANTLEN), expo))
    negexp_pos = let(H.Q_vcmp_gtand_QVwVw(negexp, v, zero_v))
    negexp_neg = let(H.Q_vcmp_gtand_QVwVw(negexp, zero_v, v))
    frac_mask = let(H.Vw_vasr_VwVw(_w(0x7FFFFF), expo))
    neg_addin = H.Vw_vasr_VwVw(_w(0x800000), expo)
    rounded = let(H.V_vmux_QVV(negative, H.Vw_vadd_VwVw(v, neg_addin), v))
    integral = let(H.Q_vcmp_eq_VwVw(zero_v, H.V_vand_VV(v, frac_mask)))
    floored = H.V_vand_VV(rounded, H.V_vnot_V(frac_mask))
    out = let(H.V_vmux_QVV(exp_lt_mant, floored, v))
    out = let(H.V_vmux_QVV(integral, v, out))
    out = let(H.V_vmux_QVV(negexp_pos, zero_v, out))
    return let(T.reinterpret(H.V_vmux_QVV(negexp_neg, _w(0xBF800000), out), ty="float32x32"))


_EXP_COEFFS = (0x39506967, 0x3AB743CE, 0x3C088908, 0x3D2AA9C1, 0x3E2AAAAA, 0x3F000000)


def exp_f32(x):
    """``e**x`` (``hvx_vec_exp_f32``): ``2**floor(x log2 e)`` times a degree-7 polynomial.

    Clamp to [-88, 88.72]; ``f = floor(x*log2e)``; ``r = x - f*ln2``;
    ``p(r) = 1 + r + r^2 (E0 + r (E1 + ... + r E5))`` in qf32; add ``f`` to the
    exponent bits with ``Vw_vaslacc_VwVwR``; flush to zero on exponent underflow.
    """
    zero_v = H.V_vzero()
    hi, lo = _w(0x42B17218), _w(0xC2B00000)
    x = let(H.V_vmux_QVV(H.Q_vcmp_gt_VsfVsf(x, hi), hi, x))
    x = let(H.V_vmux_QVV(H.Q_vcmp_gt_VsfVsf(lo, x), lo, x))
    t = let(H.Vsf_equals_Vqf32(H.Vqf32_vmpy_VsfVsf(_w(0x3FB8AA3B), x)))  # x * log2(e)
    f = floor_f32(t)
    k = truncate_f32(f)
    r = let(
        H.Vqf32_vsub_Vqf32Vqf32(
            H.Vqf32_vadd_VsfVsf(x, zero_v), H.Vqf32_vmpy_VsfVsf(f, _w(0x3F317218))
        )
    )  # x - f ln2
    r = let(H.Vqf32_vadd_Vqf32Vsf(r, zero_v))  # normalize before the multiplies
    r_sf = let(H.Vsf_equals_Vqf32(r))
    z = let(H.Vqf32_vadd_Vqf32Vsf(H.Vqf32_vmpy_Vqf32Vqf32(r, r), zero_v))
    y = let(
        H.Vqf32_vadd_Vqf32Vsf(H.Vqf32_vmpy_VsfVsf(_w(_EXP_COEFFS[0]), r_sf), _w(_EXP_COEFFS[1]))
    )
    y = let(H.Vqf32_vadd_Vqf32Vsf(y, zero_v))
    for c in _EXP_COEFFS[2:]:
        y = let(H.Vqf32_vadd_Vqf32Vsf(H.Vqf32_vmpy_Vqf32Vqf32(y, r), _w(c)))
        y = let(H.Vqf32_vadd_Vqf32Vsf(y, zero_v))
    y = let(H.Vqf32_vadd_Vqf32Vqf32(H.Vqf32_vmpy_Vqf32Vqf32(y, z), r))
    y = let(H.Vqf32_vadd_Vqf32Vsf(y, zero_v))
    y = let(H.Vsf_equals_Vqf32(H.Vqf32_vadd_Vqf32Vsf(y, _w(0x3F800000))))
    expo = H.Vw_vadd_VwVw(k, H.Vuw_vlsr_VuwR(H.Vw_vasl_VwR(y, 1), _MANTLEN + 1))
    underflow = let(H.Q_vcmp_gt_VwVw(zero_v, expo))
    y = let(H.Vw_vaslacc_VwVwR(y, k, _MANTLEN))
    return let(T.reinterpret(H.V_vmux_QVV(underflow, zero_v, y), ty="float32x32"))


_COS_COEFFS = (
    2.3557242013849433e-05,
    -0.0013871428263450528,
    0.041665895266688284,
    -0.4999999360426369,
    0.9999999999071725,
)
_SIN_COEFFS = (
    2.642186986152672e-06,
    -0.00019825318964070864,
    0.00833326283319605,
    -0.16666666082087775,
    0.999999999915155,
)


def _horner(z, coeffs):
    acc = splat_f32(coeffs[0])
    for c in coeffs[1:]:
        acc = add_f32(splat_f32(c), mul_f32(z, acc))
    return acc


def sincos_f32(x):
    """``(cos x, sin x)`` for f32 lanes (llama.cpp ``hvx_vec_sincos_f32``).

    Range reduction ``n = floor(x / pi + 1/2)``, ``y = x - n pi`` in
    ``[-pi/2, pi/2]`` (:func:`floor_f32`, :func:`truncate_f32`), then Horner
    polynomials in ``z = y^2`` (degree 8 for cos, ``y`` times degree 8 for sin),
    both times ``(-1)^n`` (``Q_vcmp_eq_VwVw`` on the low bit of ``n``,
    ``V_vmux_QVV``).  About 70 instructions for the pair.  The reduction
    loses about ``|x| * 2^-24`` radians, so large angles lose digits (as in the
    original).
    """
    x_over_pi = add_f32(mul_f32(x, splat_f32(0.3183098861837907)), splat_f32(0.5))
    n_float = floor_f32(x_over_pi)
    n_int = truncate_f32(n_float)
    y = sub_f32(x, mul_f32(n_float, splat_f32(3.141592653589793)))
    one_i = H.V_vsplat_R(1)
    odd = let(H.Q_vcmp_eq_VwVw(H.V_vand_VV(n_int, one_i), one_i))
    sign = let(T.reinterpret(H.V_vmux_QVV(odd, splat_f32(-1.0), splat_f32(1.0)), ty="float32x32"))
    z = mul_f32(y, y)
    cos_y = _horner(z, _COS_COEFFS)
    sin_y = mul_f32(y, _horner(z, _SIN_COEFFS))
    return mul_f32(cos_y, sign), mul_f32(sin_y, sign)


def rotate_f32(x0, x1, c, s):
    """``(x0 c - x1 s, x0 s + x1 c)``: the rotation of rope, lane by lane.

    Four ``Vqf32_vmpy_VsfVsf``, ``Vqf32_vsub_Vqf32Vqf32`` /
    ``Vqf32_vadd_Vqf32Vqf32`` and two ``Vsf_equals_Vqf32`` (llama.cpp
    ``hvx_rope_neox_mul``).
    """
    x0c, x0s = let(H.Vqf32_vmpy_VsfVsf(x0, c)), let(H.Vqf32_vmpy_VsfVsf(x0, s))
    x1c, x1s = let(H.Vqf32_vmpy_VsfVsf(x1, c)), let(H.Vqf32_vmpy_VsfVsf(x1, s))
    return (
        let(H.Vsf_equals_Vqf32(H.Vqf32_vsub_Vqf32Vqf32(x0c, x1s))),
        let(H.Vsf_equals_Vqf32(H.Vqf32_vadd_Vqf32Vqf32(x0s, x1c))),
    )


def deinterleave_f32(v0, v1):
    """64 f32 in ``v0``, ``v1`` -> ``(even elements, odd elements)``.

    ``W_vdeal_VVR(v1, v0, -4)``, then ``V_lo_W`` / ``V_hi_W``; the inverse is
    :func:`interleave_f32`.  Adjacent pairs ``(x[2i], x[2i+1])`` become lane ``i``
    of two vectors (rope's normal mode, complex numbers).
    """
    pair = let(H.W_vdeal_VVR(v1, v0, -4))
    return (
        let(T.reinterpret(H.V_lo_W(pair), ty="float32x32")),
        let(T.reinterpret(H.V_hi_W(pair), ty="float32x32")),
    )


def interleave_f32(even, odd):
    """Inverse of :func:`deinterleave_f32`: ``W_vshuff_VVR(odd, even, -4)``, lo then hi."""
    pair = let(H.W_vshuff_VVR(odd, even, -4))
    return (
        let(T.reinterpret(H.V_lo_W(pair), ty="float32x32")),
        let(T.reinterpret(H.V_hi_W(pair), ty="float32x32")),
    )


def inverse_f32(v):
    """``1/v`` (``hvx_vec_inverse_f32``): magic-constant guess + 3 Newton steps in qf32."""
    two = _w(f32_bits(2.0))
    i = let(H.Vw_vsub_VwVw(_w(0x7EEEEBB3), v))
    r = let(
        H.Vqf32_vmpy_VsfVsf(
            i,
            H.Vsf_equals_Vqf32(
                H.Vqf32_vsub_VsfVsf(two, H.Vsf_equals_Vqf32(H.Vqf32_vmpy_VsfVsf(i, v)))
            ),
        )
    )
    for _ in range(2):
        r = let(
            H.Vqf32_vmpy_Vqf32Vqf32(
                r,
                H.Vqf32_vsub_VsfVsf(
                    two, H.Vsf_equals_Vqf32(H.Vqf32_vmpy_VsfVsf(H.Vsf_equals_Vqf32(r), v))
                ),
            )
        )
    return let(T.reinterpret(H.Vsf_equals_Vqf32(r), ty="float32x32"))


def rsqrt_f32(v):
    """``1/sqrt(v)`` (``hvx_vec_rsqrt_f32``): ``0x5f3759df - (v >> 1)`` + 3 Newton steps."""
    zero_v = H.V_vzero()
    threehalfs = _w(f32_bits(1.5))
    x2 = let(H.Vqf32_vadd_Vqf32Vsf(H.Vqf32_vmpy_VsfVsf(v, _w(f32_bits(0.5))), zero_v))
    y = let(H.Vw_vsub_VwVw(_w(0x5F3759DF), H.Vw_vasr_VwR(v, 1)))
    y2 = let(H.Vqf32_vadd_Vqf32Vsf(H.Vqf32_vmpy_VsfVsf(y, y), zero_v))
    t = H.Vqf32_vsub_VsfVsf(threehalfs, H.Vsf_equals_Vqf32(H.Vqf32_vmpy_Vqf32Vqf32(x2, y2)))
    t = let(H.Vqf32_vmpy_VsfVsf(y, H.Vsf_equals_Vqf32(t)))
    for _ in range(2):
        y = let(H.Vqf32_vadd_Vqf32Vsf(t, zero_v))
        y2 = let(H.Vqf32_vadd_Vqf32Vsf(H.Vqf32_vmpy_Vqf32Vqf32(y, y), zero_v))
        t = H.Vqf32_vsub_VsfVsf(threehalfs, H.Vsf_equals_Vqf32(H.Vqf32_vmpy_Vqf32Vqf32(x2, y2)))
        t = let(H.Vqf32_vmpy_Vqf32Vqf32(y, t))
    return let(T.reinterpret(H.Vsf_equals_Vqf32(t), ty="float32x32"))


def neg_f32(x):
    """``-x``: flip the sign bits, ``V_vxor_VV(x, splat(0x80000000))``."""
    return let(T.reinterpret(H.V_vxor_VV(x, _w(0x80000000)), ty="float32x32"))


def sigmoid_f32(x):
    """``1 / (1 + e**-x)``: ``neg_f32``, ``exp_f32``, one ``add_f32``, ``inverse_f32``."""
    return inverse_f32(add_f32(exp_f32(neg_f32(x)), splat_f32(1.0)))


def silu_f32(x):
    """``x * sigmoid(x)`` (``hvx_vec_silu_f32``)."""
    return mul_f32(x, sigmoid_f32(x))


# ---------------------------------------------------------------------------
# rows of VTCM
# ---------------------------------------------------------------------------


def _row_len(views: Sequence[VBuf]) -> int:
    lens = {v.shape[-1] for v in views}
    if len(lens) != 1:
        raise ValueError(f"row_map rows differ in length: {sorted(lens)}")
    (n,) = lens
    return n


def row_map(fn: Callable, out, ins: Sequence[VBuf], n: int | None = None):
    """``out[i:i+L] = fn(*[x[i:i+L] for x in ins])`` over one VTCM row, ``L`` lanes at a time.

    ``out`` and ``ins`` are 1-D views (``buf[stage][row]``), all of one dtype.
    Expands to one serial loop of ``vload`` x len(ins), the body of ``fn``, one
    ``vstore``; ``n`` (default: the row length) must be a multiple of the lanes.
    ``out`` may be a tuple of views when ``fn`` returns a tuple.
    """
    outs = out if isinstance(out, (tuple, list)) else (out,)
    views = list(outs) + list(ins)
    n = _row_len(views) if n is None else n
    lanes = views[0].lanes
    if n % lanes:
        raise ValueError(f"row length {n} is not a multiple of {lanes} lanes")
    with T.serial(n // lanes) as i:
        IRBuilder.name("i", i)
        col = i * lanes
        result = fn(*[x.vload(col) for x in ins])
        results = result if isinstance(result, (tuple, list)) else (result,)
        if len(results) != len(outs):
            raise ValueError(f"fn returned {len(results)} vectors for {len(outs)} outputs")
        for view, value in zip(outs, results):
            view.vstore(col, value)


def row_reduce(
    fn: Callable, init, ins: Sequence[VBuf], outs: Sequence[VBuf] = (), n: int | None = None
):
    """Fold ``acc = fn(acc, *[x[i:i+L] for x in ins])`` over one VTCM row; returns ``acc``.

    With ``outs``, ``fn`` returns ``(acc, *vectors)`` and the vectors are stored
    to ``outs`` at the same position, so a map and a reduction share one pass
    (softmax's ``exp`` and its sum, as llama.cpp fuses them).

    The accumulator is one vector in a register tensor (``local``).  Expands to
    one ``vstore`` of ``init``, a serial loop of ``vload`` x (1 + len(ins)),
    ``fn``, ``vstore`` x (1 + len(outs)), and a final ``vload``.
    """
    n = _row_len(list(ins) + list(outs)) if n is None else n
    lanes = ins[0].lanes
    if n % lanes:
        raise ValueError(f"row length {n} is not a multiple of {lanes} lanes")
    acc = local((lanes,), ins[0].dtype, name="acc")
    acc.vstore(0, init)
    with T.serial(n // lanes) as i:
        IRBuilder.name("i", i)
        col = i * lanes
        result = fn(acc.vload(0), *[x.vload(col) for x in ins])
        if outs:
            if not isinstance(result, (tuple, list)) or len(result) != 1 + len(outs):
                raise ValueError(f"fn must return (acc, {len(outs)} vectors) when outs are given")
            result, *values = result
            for view, value in zip(outs, values):
                view.vstore(col, value)
        acc.vstore(0, result)
    return acc.vload(0)


# ---------------------------------------------------------------------------
# work split and synchronous copies
# ---------------------------------------------------------------------------


def split(n, worker=None, workers: int | None = None):
    """This worker's contiguous share of ``n`` items: ``(begin, count)``.

    ``chunk = ceil(n / W)``, ``begin = w * chunk``, ``count = clamp(n - begin, 0, chunk)``
    (llama.cpp's per-thread row range).  ``count`` may be 0 for the last workers.
    """
    w = entry.worker_id() if worker is None else worker
    nw = entry.num_workers() if workers is None else workers
    chunk = (n + nw - 1) // nw
    begin = let(w * chunk, name="begin")
    count = let(T.max(T.min(n - begin, chunk), 0), name="count")
    return begin, count


class RowBlocks:
    """This worker's blocks of ``block`` rows out of ``n_rows``; the last may be short.

    ``count`` is the number of blocks (the ``n`` of ``hxl.stream``);
    ``row0(t)`` / ``nrows(t)`` are block ``t``'s first row and row count, and
    ``of(X)`` is the ``src``/``dst`` callback ``t -> hxl.rows(X, row0(t), nrows(t))``.
    """

    def __init__(self, n_rows: int, block: int):
        self.n_rows = n_rows
        self.block = block
        self.begin, self.count = split((n_rows + block - 1) // block)

    def row0(self, t):
        return (self.begin + t) * self.block

    def nrows(self, t):
        if self.n_rows % self.block == 0:
            return self.block
        return T.min(self.block, self.n_rows - self.row0(t))

    def of(self, tensor):
        return lambda t: rows(tensor, self.row0(t), self.nrows(t))


def row_blocks(n_rows: int, block: int) -> RowBlocks:
    """Split ``n_rows`` into blocks of ``block`` rows and give this worker its share."""
    return RowBlocks(n_rows, block)


def copy(dst, src):
    """Synchronous DMA copy: ``hxl.dma(dst, src)`` then ``dma_wait(0)``.

    For data loaded once (weights, a shared vector) before a stream starts.
    """
    dma(dst, src)
    T.hexagon.dma_wait(0)


def copy_shared(dst, src):
    """Worker 0 copies ``src`` into the shared VTCM ``dst``; the team waits at a barrier.

    ``if worker_id() == 0: dma(dst, src); dma_wait(0)`` then ``barrier()``.
    For an operand every worker reads (a weight row, the activations of a
    matmul, a broadcast row); ``dst`` must be allocated before ``device_entry``.
    """
    if not is_shared(dst.tensor):
        raise ValueError(
            "copy_shared writes a VTCM buffer that only worker 0 would see: allocate the "
            "destination with hxl.vtcm(...) before hxl.device_entry so the team shares it"
        )
    with T.if_(entry.worker_id() == 0):
        with T.then_():
            copy(dst, src)
    entry.barrier()


__all__ = [
    "F16_LANES",
    "F32_LANES",
    "add_f32",
    "copy",
    "copy_shared",
    "deinterleave_f32",
    "dequant_tile",
    "exp_f32",
    "f16_bits",
    "f16_to_f32",
    "f32_bits",
    "f32_from_tile_pair",
    "f32_to_f16",
    "floor_f32",
    "from_qf32",
    "hmx_matmul",
    "hmx_scales",
    "interleave_f32",
    "inverse_f32",
    "lane0",
    "let",
    "mac_qf32",
    "max_f32",
    "mul_f32",
    "neg_f32",
    "reduce_max_f32",
    "reduce_sum_f32",
    "rotate_f32",
    "row_blocks",
    "row_map",
    "row_reduce",
    "rows",
    "rows_from_tiles",
    "rsqrt_f32",
    "sigmoid_f32",
    "silu_f32",
    "sincos_f32",
    "splat_f32",
    "split",
    "sub_f32",
    "tile_pair_from_f32",
    "tile_pairs_from_i8",
    "tile_scales",
    "tiles_from_rows",
    "to_qf32",
    "transpose_words_32",
    "truncate_f32",
    "zero",
]
