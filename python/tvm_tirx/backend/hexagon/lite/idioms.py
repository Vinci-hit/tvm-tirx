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
  f16_to_f32 f32_to_f16`` (about two thirds of all ``hvx_vec_*`` calls), the
  shuffle-free ``f16_to_f32_shuff`` / ``f32_to_f16_shuff`` and IEEE half
  ``add_f16 sub_f16 mul_f16 splat_f16``; ``const_vec`` for a vector literal
  (gather offsets, lane indices, tables), ``leading_lanes`` for the
  predicate of the first lanes, any number of them, and ``one_lane`` for
  that of a single one;
* the lanes of a vector: ``reduce_sum_f32 reduce_max_f32 reduce_argmax_f32``
  (all 32 combined, the result in every lane), ``lane0``, ``prefix_sum_f32``
  (the running sum along the vector) and ``splat_lane_f32`` (one lane in
  every lane: its carry);
* math: ``exp_f32 inverse_f32 rsqrt_f32 sqrt_f32 log_f32 erf_f32 sincos_f32``
  (+ ``floor_f32 truncate_f32 ceil_f32``) and ``div_f32``, a multiply by the
  guarded inverse;
* activations: ``sigmoid_f32`` (llama.cpp's fast sigmoid, a rational form
  with one inverse and no ``exp``, plus its range guard) and what is built on
  it, ``silu_f32 tanh_f32 gelu_f32 gelu_quick_f32``; ``gelu_erf_f32
  softplus_f32``; the bit and compare forms ``abs_f32 neg_f32 relu_f32
  step_f32 sgn_f32 clamp_f32 leaky_relu_f32 min_f32 max_f32``;
  ``scale_offset_f32`` and ``clamp_f16_f32`` (saturate before narrowing to
  f16); on f16 lanes, 64 per instruction, ``abs_f16 neg_f16 relu_f16 step_f16
  clamp_f16`` and ``neg_inf_to_lowest_f16`` (an attention mask made safe for
  qf32), and ``exp2_neg_f16`` (``2**x`` for ``x <= 0`` in fixed point: a
  softmax's exponential at 64 lanes);
* lanes: ``deinterleave_f32`` / ``interleave_f32`` (even/odd elements),
  ``rotate_f32`` (rope's rotation) and ``fwht32_pair`` (the Walsh-Hadamard
  transform of two vectors at once, on ``W_vshuff_VVR``);
* rows: ``row_map`` / ``row_reduce`` loop over the vectors of one VTCM row of
  any width (the last vector masked), f16 and bf16 rows computed in f32 if
  asked; the map's function may take its position in the row (``index=True``),
  and the reduction may fold several accumulators in one pass or run in element
  order (``ordered=True``: a scan, an argmax); ``store_all`` (one vector
  everywhere), ``store_lane`` (one element: a result that is one number per
  row), ``repeat_row`` (a row's start repeated along it, with unaligned
  stores) and ``fwht_row`` (the Walsh-Hadamard transform of a row);
* work split and copies: ``split`` / ``row_blocks`` / ``copy`` / ``copy_shared``,
  ``copy_wrapped`` (a tensor read cyclically: ``roll``, a circular ``pad``) and
  ``fill`` (a window written from a tile of one value); the last three are
  DMA only;
* HMX: ``tiles_from_rows`` / ``rows_from_tiles`` (f32 or f16 rows <-> fp16
  tiles, on the vector forms ``tile_pair_from_f32`` / ``f32_from_tile_pair`` /
  ``transpose_words_32``), ``tile_pair_max_f16`` (each row's max of a row
  pair), ``dequant_tile`` (Q4_0 / Q8_0 weight tiles -> fp16 tiles, on
  ``tile_scales`` / ``tile_pairs_from_i8``), ``hmx_scales`` and the
  synchronous ``hmx_matmul``.
"""

from __future__ import annotations

import contextlib
import math
import struct
from collections.abc import Callable, Sequence

import tvm_ffi

from tvm_tirx.ir import FloatImm, IntImm
from tvm_tirx.ir.prim import And, Shuffle
from tvm_tirx.script import tirx as T
from tvm_tirx.script.ir_builder.base import IRBuilder
from tvm_tirx.tirx.script import ir_builder as I

from .. import quant
from . import entry
from .memory import (
    MAX_DMA_ROWS,
    VECTOR_BYTES,
    Rows,
    VBuf,
    _const,
    _itemsize,
    _shape_of,
    dma,
    is_shared,
    lanes,
    local,
    padded,
    rows,
)
from .pipeline import copies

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


_LITERALS = ("int8", "uint8", "int16", "uint16", "float16", "int32", "uint32", "float32")


def _int_range(dtype: str, bits: int) -> tuple[int, int]:
    if dtype.startswith("uint"):
        return 0, (1 << bits) - 1
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def const_vec(values: Sequence, dtype: str = "int32", name: str | None = None):
    """A vector literal: one HVX vector whose lanes are the Python numbers ``values``.

    One value per lane: 32 of a 4-byte type, 64 of a 2-byte type, 128 bytes.
    For what is known when the kernel is traced: the offsets of a gather, a
    lane index (``range(32)``), a lookup table.  No instruction: the compiler
    places the 128 bytes in the object's constant data and loads them, like
    llama.cpp's ``static const ... __attribute__((aligned(128)))`` tables.
    """
    if dtype not in _LITERALS:
        raise ValueError(
            f"const_vec takes a scalar element type ({', '.join(_LITERALS)}), got {dtype}"
        )
    bits = tvm_ffi.dtype(dtype).bits
    count = VECTOR_BYTES * 8 // bits
    values = list(values)
    if len(values) != count:
        raise ValueError(f"a vector of {dtype} has {count} lanes, got {len(values)} values")
    if dtype.startswith("float"):
        lanes_ = [FloatImm(dtype, float(v)) for v in values]
    else:
        low, high = _int_range(dtype, bits)
        for v in values:
            if int(v) != v or not low <= v <= high:
                raise ValueError(f"{v!r} is not representable as {dtype}")
        lanes_ = [IntImm(dtype, int(v)) for v in values]
    return let(Shuffle(lanes_, [IntImm("int32", i) for i in range(count)]), name=name)


def leading_lanes(count, dtype: str = "float32"):
    """The predicate of the first ``count`` lanes of a ``dtype`` vector, ``count`` at run time.

    ``Q_vsetq_R`` cannot say "all the lanes" and ``Q_vsetq2_R`` cannot say
    "none", and a count that follows from the data (the columns of a row left
    of an edge) can be both.  So the lane indices are compared with it:
    ``Q_vcmp_gt_VwVw(V_vsplat_R(count), [0, 1, 2, ...])`` on 4-byte lanes,
    ``Q_vcmp_gt_VhVh(Vh_vsplat_R(count), ...)`` on 2-byte lanes, the indices
    being a vector literal.  ``count`` is clamped to ``0 .. lanes`` first (a
    scalar min and max), so any integer is taken: negative is none.
    """
    width = _lane_count("leading_lanes", dtype)
    if isinstance(count, int):
        count = max(0, min(count, width))
    else:
        count = T.cast(T.max(T.min(count, width), 0), "int32")
    if width == F32_LANES:
        return let(H.Q_vcmp_gt_VwVw(H.V_vsplat_R(count), const_vec(range(width), "int32")))
    return let(H.Q_vcmp_gt_VhVh(H.Vh_vsplat_R(count), const_vec(range(width), "int16")))


def _lane_count(what: str, dtype: str) -> int:
    size = _itemsize(dtype) if dtype in _LITERALS else 0
    if size not in (2, 4):
        raise ValueError(f"{what} takes a 2-byte or 4-byte element type, got {dtype}")
    return VECTOR_BYTES // size


def one_lane(i, dtype: str = "float32"):
    """The predicate of lane ``i`` alone of a ``dtype`` vector, ``i`` at run time.

    ``Q_vcmp_eq_VwVw(V_vsplat_R(i), [0, 1, 2, ...])`` on 4-byte lanes,
    ``Q_vcmp_eq_VhVh(Vh_vsplat_R(i), ...)`` on 2-byte lanes (which see the low
    16 bits of ``i``): an ``i`` that is not a lane of the vector selects
    nothing.  (llama.cpp builds it from ``Q_vsetq_R(4 i)`` and
    ``Q_vsetq2_R(4 i + 4)``, three instructions.)
    """
    width = _lane_count("one_lane", dtype)
    if not isinstance(i, int):
        i = T.cast(i, "int32")
    if width == F32_LANES:
        return let(H.Q_vcmp_eq_VwVw(H.V_vsplat_R(i), const_vec(range(width), "int32")))
    return let(H.Q_vcmp_eq_VhVh(H.Vh_vsplat_R(i), const_vec(range(width), "int16")))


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


def min_f32(a, b):
    """``Vsf_vmin_VsfVsf``."""
    return let(H.Vsf_vmin_VsfVsf(a, b))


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


def f16_to_f32_shuff(v):
    """One f16 vector -> f32 vectors ``(even elements, odd elements)``.

    ``Wsf_vmpy_VhfVhf(v, 1.0)`` then ``V_lo_W`` / ``V_hi_W`` (llama.cpp
    ``hvx_vec_f16_to_f32_shuff``): :func:`f16_to_f32` without its ``vshuff``.
    :func:`f32_to_f16_shuff` puts the halves back in order, so a lane-wise
    computation between the two needs no shuffle at all.
    """
    pair = let(H.Wsf_vmpy_VhfVhf(v, H.Vh_vsplat_R(f16_bits(1.0))))
    return (
        let(T.reinterpret(H.V_lo_W(pair), ty="float32x32")),
        let(T.reinterpret(H.V_hi_W(pair), ty="float32x32")),
    )


def f32_to_f16_shuff(even, odd):
    """Inverse of :func:`f16_to_f32_shuff`: halfword ``2i`` is ``even[i]``, ``2i+1`` is ``odd[i]``.

    ``Vqf32_vadd_VsfVsf(x, 0)`` twice, ``Vhf_equals_Wqf32(W_vcombine_VV(q_odd, q_even))``
    (``hvx_vec_f32_to_f16_shuff``): :func:`f32_to_f16` without its final ``vdeal``.
    """
    q0 = H.Vqf32_vadd_VsfVsf(even, H.V_vzero())
    q1 = H.Vqf32_vadd_VsfVsf(odd, H.V_vzero())
    return let(T.reinterpret(H.Vhf_equals_Wqf32(H.W_vcombine_VV(q1, q0)), ty="float16x64"))


#: ``0xFFFF0000`` as an int32 literal: the high halfword of every word.
_HIGH_HALVES = -0x10000


def bf16_to_f32_shuff(v):
    """64 bf16 values -> f32 vectors ``(even elements, odd elements)``.

    A bf16 is the high half of an f32.  Element ``2i`` is the low halfword of
    word ``i``, so shifting the word left by 16 (``Vw_vasl_VwR``) makes it an
    f32; element ``2i + 1`` is the high halfword, an f32 once the low half is
    cleared (``V_vand_VV``).  Two instructions, no shuffle, exact; the halves
    are those of :func:`f16_to_f32_shuff`.
    """
    even = H.Vw_vasl_VwR(v, 16)
    odd = H.V_vand_VV(v, H.V_vsplat_R(_HIGH_HALVES))
    return (
        let(T.reinterpret(even, ty="float32x32")),
        let(T.reinterpret(odd, ty="float32x32")),
    )


def _bf16_rounded(x):
    """f32 words whose high halves are ``x`` rounded to bf16 (ggml ``ggml_compute_fp32_to_bf16``).

    Round to nearest even: ``u + 0x7fff + ((u >> 16) & 1)``; a NaN keeps its
    high half with the quiet bit set (``(u >> 16) | 64``) instead.  Integer
    operations only, so the result is ggml's to the bit.
    """
    u = let(T.reinterpret(x, ty="int32x32"))
    lsb = H.V_vand_VV(H.Vuw_vlsr_VuwR(u, 16), H.V_vsplat_R(1))
    rounded = H.Vw_vadd_VwVw(H.Vw_vadd_VwVw(u, H.V_vsplat_R(0x7FFF)), lsb)
    nan = H.Q_vcmp_gt_VuwVuw(H.V_vand_VV(u, H.V_vsplat_R(0x7FFFFFFF)), H.V_vsplat_R(0x7F800000))
    return let(H.V_vmux_QVV(nan, H.V_vor_VV(u, H.V_vsplat_R(0x400000)), rounded))


def f32_to_bf16_shuff(even, odd):
    """Inverse of :func:`bf16_to_f32_shuff`: halfword ``2i`` is ``even[i]``, ``2i+1`` is ``odd[i]``.

    Each f32 rounded to nearest even (:func:`_bf16_rounded`), then the odd
    ones keep their high halves (``V_vand_VV``) and the even ones move down
    into the low halves (``Vuw_vlsr_VuwR``), ``V_vor_VV``.  (v73's
    ``Vbf_vcvt_VsfVsf`` does it in one instruction; its lane order and
    rounding are not checked on hardware yet, so it is not used.)
    """
    low = H.Vuw_vlsr_VuwR(_bf16_rounded(even), 16)
    high = H.V_vand_VV(_bf16_rounded(odd), H.V_vsplat_R(_HIGH_HALVES))
    return let(T.reinterpret(H.V_vor_VV(high, low), ty="bfloat16x64"))


def bf16_to_f32(v):
    """64 bf16 values -> two f32 vectors ``(lo, hi)`` in element order (0-31, 32-63).

    ``W_vshuff_VVR(v, 0, -2)`` puts every bf16 above a zero halfword.
    """
    words = let(H.W_vshuff_VVR(v, H.V_vzero(), -2))
    return (
        let(T.reinterpret(H.V_lo_W(words), ty="float32x32")),
        let(T.reinterpret(H.V_hi_W(words), ty="float32x32")),
    )


def f32_to_bf16(lo, hi):
    """Two f32 vectors (elements 0-31, 32-63) -> one bf16 vector, rounded to nearest even.

    ``W_vdeal_VVR(hi, lo, -4)`` parts the even elements from the odd ones,
    then :func:`f32_to_bf16_shuff`.
    """
    dealt = let(H.W_vdeal_VVR(hi, lo, -4))
    return f32_to_bf16_shuff(H.V_lo_W(dealt), H.V_hi_W(dealt))


#: Element types of 16 bits that ``compute="float32"`` row loops widen and narrow.
HALF_DTYPES = ("float16", "bfloat16")


def _widen_shuff(v, dtype: str):
    return f16_to_f32_shuff(v) if dtype == "float16" else bf16_to_f32_shuff(v)


def _widen(v, dtype: str):
    return f16_to_f32(v) if dtype == "float16" else bf16_to_f32(v)


def _narrow_shuff(even, odd, dtype: str):
    return f32_to_f16_shuff(even, odd) if dtype == "float16" else f32_to_bf16_shuff(even, odd)


def _narrow(lo, hi, dtype: str):
    return f32_to_f16(lo, hi) if dtype == "float16" else f32_to_bf16(lo, hi)


def splat_f16(x):
    """``Vh_vsplat_R(bits(x))``: ``x`` in all 64 halfword lanes."""
    return let(T.reinterpret(H.Vh_vsplat_R(f16_bits(x)), ty="float16x64"))


def add_f16(a, b):
    """``Vhf_vadd_VhfVhf``: IEEE half add, 64 lanes (v79 ``hvx_vec_add_f16_f16``)."""
    return let(H.Vhf_vadd_VhfVhf(a, b))


def sub_f16(a, b):
    """``Vhf_vsub_VhfVhf`` (v79 ``hvx_vec_sub_f16_f16``)."""
    return let(H.Vhf_vsub_VhfVhf(a, b))


def mul_f16(a, b):
    """``Vhf_vmpy_VhfVhf`` (v79 ``hvx_vec_mul_f16_f16``)."""
    return let(H.Vhf_vmpy_VhfVhf(a, b))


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
    return f32_to_f16_shuff(a, b)


def f32_from_tile_pair(v):
    """One tile row-pair vector -> its two rows as f32 vectors ``(row 2p, row 2p+1)``.

    ``Wsf_vmpy_VhfVhf(v, 1.0)`` then ``V_lo_W`` / ``V_hi_W``: the widening
    multiply puts even halfwords (row ``2p``) in the low vector and odd ones in
    the high vector (``f16_to_f32`` without its ``vshuff``).
    """
    return f16_to_f32_shuff(v)


def tile_pair_max_f16(v):
    """Each row's max of a tile row-pair vector (f16), in every lane of that row.

    5 x (``V_vror_VR`` + ``Vhf_vmax_VhfVhf``) by 4, 8 ... 64 bytes: every rotation
    moves an even number of halfwords, so even lanes (row ``2p``) only meet even
    lanes and odd ones (row ``2p+1``) odd ones.  The result is the pair's maxima
    interleaved as the tile holds the rows, the shape that a subtraction from the
    tile's vectors takes (:func:`reduce_max_f32` folds all the lanes into one).
    """
    for width in (4, 8, 16, 32, 64):
        v = let(H.Vhf_vmax_VhfVhf(H.V_vror_VR(v, width), v))
    return v


@contextlib.contextmanager
def _grid(extents: Sequence[int], names: Sequence[str], parallel: bool):
    """Loops over ``extents`` (outermost first); yields their index variables.

    ``parallel=False``: nested serial loops.  ``parallel=True``: one
    ``hxl.parallel`` loop over the product, so each worker takes a contiguous
    share of the iterations; the indices come back with ``//`` and ``%``.
    """
    if not parallel:
        with contextlib.ExitStack() as stack:
            index = [stack.enter_context(T.serial(e)) for e in extents]
            IRBuilder.name_many(list(names), index)
            yield index
        return
    total = math.prod(extents)
    with entry.parallel(total) as u:
        IRBuilder.name("u", u)
        index = []
        for k, (name, extent) in enumerate(zip(names, extents)):
            stride = math.prod(extents[k + 1 :])
            value = u if isinstance(stride, int) and stride == 1 else u // stride
            index.append(let(value % extent if k else value, name=name))
        yield index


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
    parallel: bool = False,
    row_offset=0,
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

    ``parallel=True`` splits the work over the team (one ``hxl.parallel`` loop
    over the tile row pairs, or over the tile pairs when transposing); every
    worker calls it, and a barrier must follow before HMX or another worker
    reads the tiles.  llama.cpp runs the same conversion with
    ``work_queue_run`` over the HVX threads.  ``row_offset`` starts at row tile
    ``row_offset`` of ``src`` (and passes ``r + row_offset`` to ``index``).
    """
    index = index or (lambda r, c: r * col_tiles + c)
    has_offset = not (isinstance(row_offset, int) and row_offset == 0)
    if src.dtype == "float32":
        if transpose:
            raise NotImplementedError("transposed tiles from f32 rows: convert to f16 first")
        grid = [row_tiles, col_tiles, HMX_TILE // 2]
        with _grid(grid, ["r", "c", "p"], parallel) as (r, c, p):
            rs = r + row_offset if has_offset else r
            a = src.vload(HMX_TILE * rs + 2 * p, HMX_TILE * c)
            b = src.vload(HMX_TILE * rs + 2 * p + 1, HMX_TILE * c)
            tiles.vstore(index(rs, c), 64 * p, tile_pair_from_f32(a, b))
        return
    if src.dtype != "float16":
        raise TypeError(f"tiles_from_rows takes float32 or float16 rows, got {src.dtype}")
    if col_tiles % 2:
        raise ValueError(f"f16 rows go two tiles per vector; col_tiles={col_tiles} is odd")
    if transpose:
        with _grid([row_tiles, col_tiles // 2], ["r", "h"], parallel) as (r, h):
            rs = r + row_offset if has_offset else r
            cols = transpose_words_32([src.vload(HMX_TILE * rs + j, 64 * h) for j in range(32)])
            for q in range(16):
                tiles.vstore(index(rs, 2 * h), 64 * q, cols[q])
                tiles.vstore(index(rs, 2 * h + 1), 64 * q, cols[16 + q])
        return
    grid = [row_tiles, col_tiles // 2, HMX_TILE // 2]
    with _grid(grid, ["r", "h", "p"], parallel) as (r, h, p):
        rs = r + row_offset if has_offset else r
        v0 = src.vload(HMX_TILE * rs + 2 * p, 64 * h)
        v1 = src.vload(HMX_TILE * rs + 2 * p + 1, 64 * h)
        pair = let(H.W_vshuff_VVR(v1, v0, -2))
        tiles.vstore(index(rs, 2 * h), 64 * p, H.V_lo_W(pair))
        tiles.vstore(index(rs, 2 * h + 1), 64 * p, H.V_hi_W(pair))


def rows_from_tiles(
    dst: VBuf,
    tiles: VBuf,
    row_tiles: int,
    col_tiles: int,
    *,
    index: Callable | None = None,
    combine: Callable | None = None,
    parallel: bool = False,
):
    """fp16 tiles -> f32 rows, the inverse of :func:`tiles_from_rows` for f32 rows.

    Per tile 16 x (one ``vmem`` load, ``f32_from_tile_pair``, two ``vmem``
    stores); llama.cpp's ``hmx_f16_transfer_output``.  With ``combine``, each
    row vector is ``combine(old, new, row)`` of the vector already in ``dst``
    and the tile's (one more load per store): an epilogue such as attention's
    ``o = o * alpha[row] + pv``.  ``parallel=True`` splits the tile row pairs
    over the team, as in :func:`tiles_from_rows`.
    """
    index = index or (lambda r, c: r * col_tiles + c)
    with _grid([row_tiles, col_tiles, HMX_TILE // 2], ["r", "c", "p"], parallel) as (r, c, p):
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


#: Halfwords per block of 32 values in a ggml row of these formats: the fp16
#: scale ``d``, then the values (``block_q8_0``: 32 int8; ``block_q4_0``: 16
#: bytes, value ``j`` in the low nibble of byte ``j``, value ``j + 16`` in its
#: high nibble, both biased by 8).
QUANT_BLOCK_HALFWORDS = {"q8_0": 17, "q4_0": 9}


def _quant_pair(row: VBuf, pair: int, n_blocks: int, fmt: str):
    """Blocks ``2 * pair`` and ``2 * pair + 1`` of a ggml row: ``(numbers, scales)``, f16 vectors.

    ``numbers`` holds the 64 integers (32 of each block) as exact f16 values,
    ``scales`` the first block's scale in halfwords 0-31 and the second's in
    32-63; ``None`` if the first block is past ``n_blocks``.  ``pair`` may be a
    loop variable over pairs that are both in the row.
    """
    hw = QUANT_BLOCK_HALFWORDS[fmt]
    a, b = 2 * pair, 2 * pair + 1
    static = isinstance(pair, int)  # a loop variable stands for pairs of two whole blocks
    if static and a >= n_blocks:
        return None
    second = not static or b < n_blocks
    span = 32 if fmt == "q8_0" else 16  # bytes of values per block
    first_values = row.vloadu(hw * a + 1)
    if second:
        values = H.V_vmux_QVV(H.Q_vsetq_R(span), first_values, row.vloadu(hw * b + 1 - span // 2))
    else:
        values = first_values
    if fmt == "q4_0":
        low = H.V_vand_VV(values, H.Vb_vsplat_R(0x0F))
        high = H.Vub_vlsr_VubR(values, 4)
        values = H.Vb_vsub_VbVb(H.V_lo_W(H.W_vshuff_VVR(high, low, -16)), H.Vb_vsplat_R(8))
    numbers = let(H.Vhf_equals_Vh(H.V_lo_W(H.Wh_vunpack_Vb(values))))
    scale_a = H.Vh_vsplat_R(T.cast(row.load(hw * a), "int32"))
    scale_b = H.Vh_vsplat_R(T.cast(row.load(hw * b), "int32")) if second else H.V_vzero()
    return numbers, let(H.V_vmux_QVV(H.Q_vsetq_R(64), scale_a, scale_b))


def f16_from_quant_row(row: VBuf, pair: int, n_blocks: int, fmt: str):
    """Values ``64 * pair ..`` of a row of ggml ``q8_0`` / ``q4_0`` blocks as one f16 vector.

    ``row`` is the row as ``uint16`` (blocks are 34 or 18 bytes, so every block
    starts on a halfword).  Blocks ``2 * pair`` and ``2 * pair + 1``: two
    unaligned loads put the values of the first in bytes 0-31 (0-15 for q4_0)
    and of the second behind them, a ``V_vmux_QVV`` joins them; q4_0 splits
    the nibbles (``V_vand_VV`` / ``Vub_vlsr_VubR``) and interleaves the halves
    16 bytes at a time (``W_vshuff_VVR``), less 8; ``Wh_vunpack_Vb`` widens,
    ``Vhf_equals_Vh`` converts, and one ``Vqf16_vmpy_VhfVhf`` applies the two
    scales (scalar loads, ``Vh_vsplat_R`` each, joined at byte 64).  A block
    past ``n_blocks`` reads as zeros (the padding of a head size).  The row
    needs room behind its last block for the loads (``hxl.vtcm(..., pitch=)``).
    """
    got = _quant_pair(row, pair, n_blocks, fmt)
    if got is None:
        return let(T.reinterpret(H.V_vzero(), ty="float16x64"))
    numbers, scales = got
    return let(H.Vhf_equals_Vqf16(H.Vqf16_vmpy_VhfVhf(numbers, scales)))


def f32_from_quant_row(row: VBuf, pair: int, n_blocks: int, fmt: str):
    """Values ``64 * pair ..`` of a row of ggml blocks as two f32 vectors, ggml's to the bit.

    :func:`f16_from_quant_row`'s loads and unpacking, then the integers and
    the scales widened (:func:`f16_to_f32`, exact) and multiplied in f32, as
    ggml's ``dequantize_row_q4_0`` / ``_q8_0`` do: the product of an fp16
    scale and a small integer is exact in f32, where an f16 product rounds.
    Blocks past ``n_blocks`` read as zeros.
    """
    got = _quant_pair(row, pair, n_blocks, fmt)
    if got is None:
        return splat_f32(0.0), splat_f32(0.0)
    numbers, scales = got
    n_lo, n_hi = f16_to_f32(numbers)
    s_lo, s_hi = f16_to_f32(scales)
    return mul_f32(n_lo, s_lo), mul_f32(n_hi, s_hi)


def q4_0_block_from_f32(x):
    """32 f32 values -> one ggml ``q4_0`` block (18 bytes) in bytes 0-17 of a vector.

    ggml's ``quantize_row_q4_0_ref``: the value of largest magnitude, the
    first of equals (:func:`reduce_argmax_f32` on ``|x|`` with keys
    ``2 * lane + sign``, so the smallest key is the first lane and carries its
    sign), ``d = max / -8``, ``q = min(15, trunc(x / d + 8.5))``.  ``1 / d``
    is :func:`inverse_f32_guard` (Newton steps, not IEEE division: a value that
    lands within an ulp of a rounding edge can take the neighbouring code).
    The nibbles pack with a rotation by 16 lanes and two ``vpacke``; ``d`` goes
    in front (``V_vlalign_VVR`` by two bytes).  Bytes 18 on are scrap: store
    blocks with ``vstoreu`` in rising order, each over the scrap of the last.
    """
    zero_v = zero()
    keys = H.V_vor_VV(
        const_vec([2 * lane for lane in range(F32_LANES)], "int32"), H.Vuw_vlsr_VuwR(x, 31)
    )
    amax, key = reduce_argmax_f32(abs_f32(x), keys)
    sign = H.Vw_vasl_VwR(H.V_vand_VV(key, H.V_vsplat_R(1)), 31)
    # an all-zero block keeps +0 as its max, as the C loop does (it starts from 0)
    big = _mux_f32(H.Q_vcmp_eq_VwVw(amax, zero_v), zero_v, H.V_vor_VV(amax, sign))
    d = mul_f32(big, splat_f32(-0.125))
    scaled = add_f32(mul_f32(x, inverse_f32_guard(d)), splat_f32(8.5))
    q = H.Vw_vmin_VwVw(truncate_f32(scaled), H.V_vsplat_R(15))
    packed = H.V_vor_VV(q, H.Vw_vasl_VwR(H.V_vror_VR(q, 64), 4))  # lanes 0-15
    halves = H.Vh_vpacke_VwVw(packed, packed)
    qs = H.Vb_vpacke_VhVh(halves, halves)  # bytes 0-15
    return let(H.V_vlalign_VVR(qs, f32_to_f16(d, d), 2))


def f16_from_bf16(v):
    """64 bf16 values (``uint16`` lanes) -> one f16 vector.

    A bf16 is the high half of an f32: ``W_vshuff_VVR(v, 0, -2)`` puts each
    under a zero halfword, giving the f32 values 0-31 and 32-63, and
    :func:`f32_to_f16` narrows them (values beyond the f16 range saturate).
    """
    return f32_to_f16(*bf16_to_f32(v))


def f16_from_f8_e4m3(v):
    """128 ``f8_e4m3`` values (bytes) -> two f16 vectors (values 0-63, 64-127).

    ``Wuh_vunpack_Vub`` widens the bytes; per halfword the sign moves to bit 15
    and exponent and mantissa to bits 7-14 (``(h & 0x80) << 8 | (h & 0x7f) << 7``):
    that fp16 is the value times ``2^-8`` for normal and subnormal inputs alike
    (e4m3's exponent bias is 7, fp16's 15), so one exact multiply by 256 ends
    it.  e4m3's NaN (``0x7f``) comes out as 480.
    """
    wide = H.Wuh_vunpack_Vub(v)
    out = []
    for half in (H.V_lo_W(wide), H.V_hi_W(wide)):
        sign = H.Vh_vasl_VhR(H.V_vand_VV(half, H.Vh_vsplat_R(0x80)), 8)
        rest = H.Vh_vasl_VhR(H.V_vand_VV(half, H.Vh_vsplat_R(0x7F)), 7)
        bits = T.reinterpret(H.V_vor_VV(sign, rest), ty="float16x64")
        out.append(mul_f16(bits, splat_f16(256.0)))
    return tuple(out)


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
    ``hxl.stream`` and pop it in a later one (see ``kernels/matmul.py``).  In
    a team, one worker calls it (``with hxl.leader():``), between barriers.
    """
    T.hexagon.hmx_push(out, act, wt, scales, n_row_tiles, n_col_tiles, n_dot_tiles)
    T.hexagon.hmx_pop()


def w8a8_quantize_act_quad(
    act: VBuf,
    act_scales: VBuf,
    x_buf: VBuf,
    *,
    tile_base,
    rg,
    g,
    scale_row0,
    x_row0,
    kt_cnt: int,
    valid_rows=4,
    x_row_tiles_1k: int = 0,
    x_col_tiles_1k=0,
):
    """Quantize 4 f32 rows ``x_buf[x_row0 .. x_row0+3, 0 .. kt_cnt*32)`` to W8A8 u8 (zp=128).

    Writes ``kt_cnt`` 128-byte row-quad vectors at ``act[tile_base + k, rg * 128]``
    (row ``q`` in bytes ``32*q .. 32*q+31``) and stores the 4 per-row float32 scales
    (``amax / 127.0``, as int32 bit patterns) at ``act_scales[g, scale_row0 + q]``.
    When ``valid_rows < 4``, padding rows are filled with zero-point ``0x80`` and
    scale ``0.0`` without reading past ``x_row0 + valid_rows - 1`` in ``x_buf``.
    When ``x_buf`` is a byte-packed ``uint8`` 1024-byte-row staging buffer (reusing
    ``w_i8``), each activation row spans ``x_row_tiles_1k`` rows starting at
    ``x_row0 + q * x_row_tiles_1k + x_col_tiles_1k``.
    Matches llama.cpp's v79 ``quantize_act_superblock_quad_f32_to_u8_sm``.
    """
    static_valid = isinstance(valid_rows, int)
    byte_staged = x_buf.dtype == "uint8"
    r_bases = None
    if byte_staged:
        if x_row_tiles_1k <= 0:
            raise ValueError("byte-staged x_buf requires x_row_tiles_1k > 0")
        has_col = not (isinstance(x_col_tiles_1k, int) and x_col_tiles_1k == 0)
        x_base = let(x_row0 + x_col_tiles_1k, name="x_b0") if has_col else x_row0
        r_bases = []
        for q in range(4):
            if static_valid and q >= valid_rows:
                r_bases.append(None)
            elif q == 0:
                r_bases.append(x_base)
            else:
                r_bases.append(let(x_base + q * x_row_tiles_1k, name=f"x_b{q}"))

    def load_x(q, k):
        if byte_staged:
            v_raw = x_buf.vload(r_bases[q] + k // 8, (k % 8) * VECTOR_BYTES)
            return T.reinterpret(v_raw, ty="float32x32")
        return x_buf.vload(x_row0 + q, k * F32_LANES)

    vmax = [local((32,), "int32", name=f"amax{q}") for q in range(4)]
    for q in range(4):
        vmax[q].vstore(0, H.V_vzero())
    with T.serial(kt_cnt) as k:
        for q in range(4):
            if static_valid:
                if q < valid_rows:
                    vx = load_x(q, k)
                    vmax[q].vstore(0, H.Vsf_vmax_VsfVsf(vmax[q].vload(0), abs_f32(vx)))
            elif q == 0:
                vx = load_x(0, k)
                vmax[0].vstore(0, H.Vsf_vmax_VsfVsf(vmax[0].vload(0), abs_f32(vx)))
            else:
                with T.if_(q < valid_rows):
                    with T.then_():
                        vx = load_x(q, k)
                        vmax[q].vstore(0, H.Vsf_vmax_VsfVsf(vmax[q].vload(0), abs_f32(vx)))
    v_inv127 = splat_f32(1.0 / 127.0)
    v_127 = splat_f32(127.0)
    v_eps = splat_f32(1e-30)
    v_128p5 = H.V_vsplat_R(f32_bits(128.5))
    v_min_u8 = H.Vh_vsplat_R(1)
    v_max_u8 = H.Vh_vsplat_R(255)
    v_inv = []
    for q in range(4):
        if static_valid and q >= valid_rows:
            act_scales.store(g, scale_row0 + q, IntImm("int32", 0))
            v_inv.append(None)
        else:
            am = reduce_max_f32(vmax[q].vload(0))
            da = let(H.Vsf_vmpy_VsfVsf(am, v_inv127))
            act_scales.store(g, scale_row0 + q, let(H.R_vextract_VR(da, 0)))
            inv_raw = H.Vsf_vmpy_VsfVsf(inverse_f32(am), v_127)
            v_inv.append(let(H.V_vmux_QVV(H.Q_vcmp_gt_VsfVsf(am, v_eps), inv_raw, H.V_vzero())))
    y_locs = None if static_valid else [local((32,), "int32", name=f"yq{q}") for q in range(4)]
    with T.serial(kt_cnt) as k:
        y = []
        for q in range(4):
            if static_valid and q >= valid_rows:
                y.append(H.V_vsplat_R(128))
            elif static_valid or q == 0:
                scaled = H.Vsf_vadd_VsfVsf(H.Vsf_vmpy_VsfVsf(load_x(q, k), v_inv[q]), v_128p5)
                y.append(let(H.Vw_equals_Vsf(scaled)))
            else:
                with T.if_(q < valid_rows):
                    with T.then_():
                        scaled = H.Vsf_vadd_VsfVsf(
                            H.Vsf_vmpy_VsfVsf(load_x(q, k), v_inv[q]), v_128p5
                        )
                        y_locs[q].vstore(0, H.Vw_equals_Vsf(scaled))
                    with T.else_():
                        y_locs[q].vstore(0, H.V_vsplat_R(128))
                y.append(y_locs[q].vload(0))
        vh01 = let(H.Vh_vmin_VhVh(H.Vh_vmax_VhVh(H.Vh_vpacke_VwVw(y[1], y[0]), v_min_u8), v_max_u8))
        vh23 = let(H.Vh_vmin_VhVh(H.Vh_vmax_VhVh(H.Vh_vpacke_VwVw(y[3], y[2]), v_min_u8), v_max_u8))
        act.vstore(tile_base + k, rg * 128, H.Vb_vpacke_VhVh(vh23, vh01))


def w8a8_emit_scales_and_bias(
    w_scales: VBuf,
    w_bias: VBuf,
    v_max_sf,
    v_sum_w,
    v_l1_w,
    fmt: str,
    *,
    scale_idx,
    bias_idx,
):
    """Write effective float32 weight scales and 4-vector HMX shift/bias banks.

    Matches llama.cpp's ``hmx_w8a8_emit_scales_and_bias``.
    """
    if fmt not in quant.FORMATS:
        raise ValueError(f"unknown weight format {fmt!r}; expected one of {quant.FORMATS}")
    v_max_mag = let(H.Vw_vasl_VwR(v_l1_w, 7))
    v_p = let(
        H.Vw_vmax_VwVw(H.V_vzero(), H.Vw_vsub_VwVw(H.V_vsplat_R(17), H.Vuw_vcl0_Vuw(v_max_mag)))
    )
    v_pow2 = let(H.Vw_vasl_VwVw(H.V_vsplat_R(1), v_p))
    v_rnd = H.Vw_vasr_VwR(v_pow2, 1)
    v_ib = let(
        H.Vw_vsub_VwVw(
            H.Vw_vadd_VwVw(H.Vw_vasl_VwVw(H.V_vsplat_R(32768), v_p), v_rnd),
            H.Vw_vasl_VwR(v_sum_w, 7),
        )
    )
    scale_const = 8.0 / 127.0 if fmt == "q4_0" else 128.0 / 127.0
    v_dw_base = let(H.Vsf_vmpy_VsfVsf(v_max_sf, splat_f32(scale_const)))
    w_scales.vstore(scale_idx, 0, H.Vsf_vmpy_VsfVsf(v_dw_base, H.Vsf_equals_Vw(v_pow2)))

    w_bias.vstore(bias_idx + 0, 0, H.Vw_vasl_VwR(H.Vw_vsub_VwVw(H.V_vsplat_R(16), v_p), 10))
    w_bias.vstore(bias_idx + 1, 0, v_ib)
    w_bias.vstore(bias_idx + 2, 0, H.Vw_vasl_VwR(H.Vw_vsub_VwVw(H.V_vsplat_R(24), v_p), 10))
    w_bias.vstore(bias_idx + 3, 0, v_ib)


def w8a8_rescale_weight_range(
    w_dst: VBuf,
    w_src: VBuf,
    fmt: str,
    *,
    src_base,
    dst_base,
    dst_stride: int,
    kt_cnt: int,
    kt_lo=0,
    kt_hi=None,
):
    """Rescale tiles ``[kt_lo, kt_hi)`` of a ``kt_cnt``-tile superblock into ``w_dst``.

    Scans all ``kt_cnt`` fp16 scales to compute the superblock-wide ``v_max_sf``
    and ``v_inv127_sf``, then rescales tiles ``kt_lo .. kt_hi - 1`` with
    manually software-pipelined ``v_m_b4`` prefetching (``pipeline(disable)``
    and ``unroll(disable)`` to match llama.cpp's ``rescale_*_weight_*``).
    Returns ``(v_max_sf, v_sum_w, v_l1_w)`` accumulated over ``[kt_lo, kt_hi)``.
    """
    if fmt not in quant.FORMATS:
        raise ValueError(f"unknown weight format {fmt!r}; expected one of {quant.FORMATS}")
    if kt_hi is None:
        kt_hi = kt_cnt
    scale_off = quant.SCALES_AT[fmt]
    v_abs_mask = H.Vh_vsplat_R(0x7FFF)
    if kt_cnt >= 2 and kt_cnt % 2 == 0:
        v_max0 = local((32,), "int32", name="max_sc0")
        v_max1 = local((32,), "int32", name="max_sc1")
        v_max0.vstore(0, H.V_vzero())
        v_max1.vstore(0, H.V_vzero())
        with T.serial(kt_cnt // 2) as k2:
            sc0 = H.V_vand_VV(w_src.vload(src_base + 2 * k2, scale_off), v_abs_mask)
            sc1 = H.V_vand_VV(w_src.vload(src_base + 2 * k2 + 1, scale_off), v_abs_mask)
            v_max0.vstore(0, H.Vhf_vmax_VhfVhf(v_max0.vload(0), sc0))
            v_max1.vstore(0, H.Vhf_vmax_VhfVhf(v_max1.vload(0), sc1))
        v_max_h = let(H.Vhf_vmax_VhfVhf(v_max0.vload(0), v_max1.vload(0)))
    else:
        v_max_loc = local((32,), "int32", name="max_sc")
        v_max_loc.vstore(0, H.V_vzero())
        with T.serial(kt_cnt) as k:
            sc = H.V_vand_VV(w_src.vload(src_base + k, scale_off), v_abs_mask)
            v_max_loc.vstore(0, H.Vhf_vmax_VhfVhf(v_max_loc.vload(0), sc))
        v_max_h = v_max_loc.vload(0)

    v_one_f16 = splat_f16(1.0)
    v_max_sf = let(H.V_lo_W(H.Wsf_vmpy_VhfVhf(H.Vh_vshuff_Vh(v_max_h), v_one_f16)))
    q_pos = H.Q_vcmp_gt_VsfVsf(v_max_sf, splat_f32(1e-30))
    v_inv_raw = H.Vsf_vmpy_VsfVsf(inverse_f32(v_max_sf), splat_f32(127.0))
    v_inv127_sf = let(H.V_vmux_QVV(q_pos, v_inv_raw, H.V_vzero()))

    v_128p5 = H.V_vsplat_R(f32_bits(128.5))
    v_zp_80 = H.Vb_vsplat_R(0x80)
    v_ones_s8 = H.Vb_vsplat_R(1)
    v_neg1_h = H.Vh_vsplat_R(-1)
    vp_tie_adj = let(H.W_vcombine_VV(v_neg1_h, v_neg1_h))
    mask_f0 = H.Vb_vsplat_R(0xF0) if fmt == "q4_0" else None
    sign_88 = H.Vb_vsplat_R(0x88) if fmt == "q4_0" else None

    v_sum_loc = local((32,), "int32", name="sum_w")
    v_l1_loc = local((32,), "int32", name="l1_w")
    v_sum_loc.vstore(0, H.V_vzero())
    v_l1_loc.vstore(0, H.V_vzero())

    def compute_m_b4(src_idx):
        v_sc_h = H.Vh_vshuff_Vh(w_src.vload(src_idx, scale_off))
        v_sc_sf = let(H.V_lo_W(H.Wsf_vmpy_VhfVhf(v_sc_h, v_one_f16)))
        v_m_u8 = let(
            H.Vw_equals_Vsf(H.Vsf_vadd_VsfVsf(H.Vsf_vmpy_VsfVsf(v_sc_sf, v_inv127_sf), v_128p5))
        )
        v_m_h = H.Vh_vpacke_VwVw(v_m_u8, v_m_u8)
        return let(
            H.V_vxor_VV(H.Vh_vshuff_Vh(H.Vb_vshuff_Vb(H.Vb_vpacke_VhVh(v_m_h, v_m_h))), v_zp_80)
        )

    def rescale_tile_step(k, v_m_b4):
        dst_tile = dst_base + k * dst_stride if dst_stride != 1 else dst_base + k
        v_sum = v_sum_loc.vload(0)
        v_l1 = v_l1_loc.vload(0)
        for i in range(4):
            if fmt == "q4_0":
                vq_s = let(H.V_vxor_VV(w_src.vload(src_base + k, 128 * i), sign_88))
                v_q0 = let(H.V_vand_VV(H.Vh_vasl_VhR(vq_s, 4), mask_f0))
                v_q1 = let(H.V_vand_VV(vq_s, mask_f0))
            else:
                v_q0 = w_src.vload(src_base + k, (2 * i + 0) * 128)
                v_q1 = w_src.vload(src_base + k, (2 * i + 1) * 128)
            vp_p01 = let(H.Wh_vmpy_VbVb(v_q0, v_m_b4))
            vp_p23 = let(H.Wh_vmpyacc_WhVbVb(vp_tie_adj, v_q1, v_m_b4))
            v_w0 = let(H.Vb_vasr_VhVhR_rnd_sat(H.V_hi_W(vp_p01), H.V_lo_W(vp_p01), 7))
            v_w1 = let(H.Vb_vasr_VhVhR_rnd_sat(H.V_hi_W(vp_p23), H.V_lo_W(vp_p23), 7))
            w_dst.vstore(dst_tile, (2 * i + 0) * 128, v_w0)
            w_dst.vstore(dst_tile, (2 * i + 1) * 128, v_w1)
            v_sum = let(
                H.Vw_vrmpyacc_VwVbVb(H.Vw_vrmpyacc_VwVbVb(v_sum, v_w0, v_ones_s8), v_w1, v_ones_s8)
            )
            v_l1 = let(
                H.Vw_vrmpyacc_VwVubVb(
                    H.Vw_vrmpyacc_VwVubVb(v_l1, H.Vb_vabs_Vb(v_w0), v_ones_s8),
                    H.Vb_vabs_Vb(v_w1),
                    v_ones_s8,
                )
            )
        v_sum_loc.vstore(0, v_sum)
        v_l1_loc.vstore(0, v_l1)

    if isinstance(kt_lo, int) and isinstance(kt_hi, int) and kt_hi - kt_lo == 1:
        rescale_tile_step(kt_lo, compute_m_b4(src_base + kt_lo))
    else:
        v_m_loc = local((32,), "int32", name="m_b4")
        v_m_loc.vstore(0, compute_m_b4(src_base + kt_lo))
        with T.serial(
            kt_lo,
            kt_hi - 1,
            unroll=False,
            annotations={"codegen.disable_software_pipelining": True},
        ) as k:
            v_m_cur = v_m_loc.vload(0)
            v_m_nxt = compute_m_b4(src_base + k + 1)
            rescale_tile_step(k, v_m_cur)
            v_m_loc.vstore(0, v_m_nxt)
        rescale_tile_step(kt_hi - 1, v_m_loc.vload(0))

    return v_max_sf, v_sum_loc.vload(0), v_l1_loc.vload(0)


def w8a8_rescale_weight_superblock(
    w_dst: VBuf,
    w_scales: VBuf,
    w_bias: VBuf,
    w_src: VBuf,
    fmt: str,
    *,
    src_base,
    dst_base,
    dst_stride: int,
    scale_idx,
    bias_idx,
    kt_cnt: int,
):
    """Rescale one ``(ct, g)`` superblock of ``kt_cnt`` tiled ``q4_0``/``q8_0`` weight tiles.

    Writes ``kt_cnt`` 1024-byte signed int8 HMX weight tiles to
    ``w_dst[dst_base + k * dst_stride]`` (``dst_stride=2`` for paired 64-col
    interleaving, ``1`` for an unpaired column), the 32 effective float32 weight
    scales to ``w_scales[scale_idx]``, and the 4-vector (512 B = 2 bias banks)
    HMX shift/bias descriptor to ``w_bias[bias_idx + 0..3]``.
    Matches llama.cpp's ``rescale_{q4_0,q8_0}_weight_superblock_impl``.
    """
    v_max_sf, v_sum_w, v_l1_w = w8a8_rescale_weight_range(
        w_dst,
        w_src,
        fmt,
        src_base=src_base,
        dst_base=dst_base,
        dst_stride=dst_stride,
        kt_cnt=kt_cnt,
    )
    w8a8_emit_scales_and_bias(
        w_scales,
        w_bias,
        v_max_sf,
        v_sum_w,
        v_l1_w,
        fmt,
        scale_idx=scale_idx,
        bias_idx=bias_idx,
    )


def w8a8_rows_from_tiles(
    dst: VBuf,
    out_tiles: VBuf,
    act_scales: VBuf,
    w_scales: VBuf,
    nrows,
    mt64,
    nc,
    n_groups: int,
    *,
    parallel: bool = True,
):
    """W8A8 HMX ``(hi, lo)`` output planes -> f32 rows in ``dst``.

    Reconstructs signed 16-bit group dots via ``W_vshuff_VVR(out_hi ^ 0x80, out_lo, -1)``
    + ``Ww_vunpack_Vh``, multiplies by ``d_a[g, row] * d_w[c, g]`` via v79 vector-scalar
    ``Vqf32_vmpy_VsfRsf`` (loading ``act_scales`` via aligned 128-byte ``vmem`` +
    ``R_vextract_VR`` to avoid uncached scalar VTCM loads), and sums over
    ``g = 0 .. n_groups - 1`` (llama.cpp's ``w8a8_sm_eval_tile_quad_*``).
    Writes ``ceil(nrows / 4) * 4`` rows into ``dst`` (which holds ``mt64 * 64`` rows).
    """
    n_quads = -(-nrows // 4) if isinstance(nrows, int) else let((nrows + 3) // 4, name="n_quads")
    sign_80 = H.Vb_vsplat_R(0x80)
    nw = entry.num_workers() if parallel else 1

    def load_da(g, r_blk, byte_off):
        v_sc = let(act_scales.vload(g, r_blk))
        return [let(H.R_vextract_VR(v_sc, byte_off + 4 * q)) for q in range(4)]

    def emit_g1_tile(rt, rg, row0, c, v_dw_qf, da0_of):
        tidx = let((rt * nc + c) * 2, name="tidx")
        v_hi_s8 = let(H.V_vxor_VV(out_tiles.vload(tidx, rg * 128), sign_80))
        v_lo_u8 = out_tiles.vload(tidx + 1, rg * 128)
        vp_i16 = let(H.W_vshuff_VVR(v_hi_s8, v_lo_u8, -1))
        for pair_idx, half_i16 in enumerate((H.V_lo_W(vp_i16), H.V_hi_W(vp_i16))):
            vp_i32 = let(H.Ww_vunpack_Vh(half_i16))
            for sub, v_i32 in enumerate((H.V_lo_W(vp_i32), H.V_hi_W(vp_i32))):
                q = 2 * pair_idx + sub
                prod = H.Vqf32_vmpy_Vqf32Vqf32(
                    H.Vqf32_vmpy_VsfRsf(H.Vsf_equals_Vw(v_i32), da0_of(q)), v_dw_qf
                )
                dst.vstore(row0 + q, c * F32_LANES, from_qf32(prod))

    def emit_g2_tile(rt, rg, row0, c, v_dw0, v_dw1, da0_of, da1_of):
        tidx0 = let((rt * nc + c) * 2, name="tidx0")
        tidx1 = let(((mt64 + rt) * nc + c) * 2, name="tidx1")
        v_hi0 = let(H.V_vxor_VV(out_tiles.vload(tidx0, rg * 128), sign_80))
        v_lo0 = out_tiles.vload(tidx0 + 1, rg * 128)
        vp0 = let(H.W_vshuff_VVR(v_hi0, v_lo0, -1))
        v_hi1 = let(H.V_vxor_VV(out_tiles.vload(tidx1, rg * 128), sign_80))
        v_lo1 = out_tiles.vload(tidx1 + 1, rg * 128)
        vp1 = let(H.W_vshuff_VVR(v_hi1, v_lo1, -1))
        halves = ((H.V_lo_W(vp0), H.V_lo_W(vp1)), (H.V_hi_W(vp0), H.V_hi_W(vp1)))
        for pair_idx, (h0, h1) in enumerate(halves):
            p0_i32 = let(H.Ww_vunpack_Vh(h0))
            p1_i32 = let(H.Ww_vunpack_Vh(h1))
            subs = ((H.V_lo_W(p0_i32), H.V_lo_W(p1_i32)), (H.V_hi_W(p0_i32), H.V_hi_W(p1_i32)))
            for sub, (v0_i32, v1_i32) in enumerate(subs):
                q = 2 * pair_idx + sub
                prod0 = H.Vqf32_vmpy_Vqf32Vqf32(
                    H.Vqf32_vmpy_VsfRsf(H.Vsf_equals_Vw(v0_i32), da0_of(q)), v_dw0
                )
                prod1 = H.Vqf32_vmpy_Vqf32Vqf32(
                    H.Vqf32_vmpy_VsfRsf(H.Vsf_equals_Vw(v1_i32), da1_of(q)), v_dw1
                )
                dst.vstore(
                    row0 + q,
                    c * F32_LANES,
                    from_qf32(H.Vqf32_vadd_Vqf32Vqf32(prod0, prod1)),
                )

    def emit_mg_tile(rq, c, acc):
        rt = let(rq // 16, name="rt")
        rg = let(rq % 16, name="rg")
        row0 = let(rq * 4, name="row0")
        r_blk = let((rq // 8) * F32_LANES, name="r_blk")
        byte_off = let((rq % 8) * 16, name="byte_off")
        z = zero()
        for q in range(4):
            acc[q].vstore(0, z)
        with T.serial(n_groups, unroll=False) as g:
            IRBuilder.name("g", g)
            da = load_da(g, r_blk, byte_off)
            tidx = let(((g * mt64 + rt) * nc + c) * 2, name="tidx")
            v_hi_s8 = let(H.V_vxor_VV(out_tiles.vload(tidx, rg * 128), sign_80))
            v_lo_u8 = out_tiles.vload(tidx + 1, rg * 128)
            v_dw_qf = to_qf32(w_scales.vload(c * n_groups + g, 0))
            vp_i16 = let(H.W_vshuff_VVR(v_hi_s8, v_lo_u8, -1))
            for pair_idx, half_i16 in enumerate((H.V_lo_W(vp_i16), H.V_hi_W(vp_i16))):
                vp_i32 = let(H.Ww_vunpack_Vh(half_i16))
                for sub, v_i32 in enumerate((H.V_lo_W(vp_i32), H.V_hi_W(vp_i32))):
                    q = 2 * pair_idx + sub
                    prod = H.Vqf32_vmpy_Vqf32Vqf32(
                        H.Vqf32_vmpy_VsfRsf(H.Vsf_equals_Vw(v_i32), da[q]), v_dw_qf
                    )
                    nxt = from_qf32(H.Vqf32_vadd_Vqf32Vsf(prod, acc[q].vload(0)))
                    acc[q].vstore(0, nxt)
        for q in range(4):
            dst.vstore(row0 + q, c * F32_LANES, acc[q].vload(0))

    if n_groups <= 2:

        def run_col_parallel():
            with entry.parallel(nc) as c:
                IRBuilder.name("c", c)
                if n_groups == 1:
                    v_dw_qf = to_qf32(w_scales.vload(c, 0))
                    with T.serial(n_quads, unroll=False) as rq:
                        IRBuilder.name("rq", rq)
                        rt = let(rq // 16, name="rt")
                        rg = let(rq % 16, name="rg")
                        row0 = let(rq * 4, name="row0")
                        r_blk = let((rq // 8) * F32_LANES, name="r_blk")
                        byte_off = let((rq % 8) * 16, name="byte_off")
                        v_sc0 = let(act_scales.vload(0, r_blk))
                        emit_g1_tile(
                            rt,
                            rg,
                            row0,
                            c,
                            v_dw_qf,
                            lambda q: let(H.R_vextract_VR(v_sc0, byte_off + 4 * q)),
                        )
                else:
                    v_dw0 = to_qf32(w_scales.vload(c * 2, 0))
                    v_dw1 = to_qf32(w_scales.vload(c * 2 + 1, 0))
                    with T.serial(n_quads, unroll=False) as rq:
                        IRBuilder.name("rq", rq)
                        rt = let(rq // 16, name="rt")
                        rg = let(rq % 16, name="rg")
                        row0 = let(rq * 4, name="row0")
                        r_blk = let((rq // 8) * F32_LANES, name="r_blk")
                        byte_off = let((rq % 8) * 16, name="byte_off")
                        v_sc0 = let(act_scales.vload(0, r_blk))
                        v_sc1 = let(act_scales.vload(1, r_blk))
                        emit_g2_tile(
                            rt,
                            rg,
                            row0,
                            c,
                            v_dw0,
                            v_dw1,
                            lambda q: let(H.R_vextract_VR(v_sc0, byte_off + 4 * q)),
                            lambda q: let(H.R_vextract_VR(v_sc1, byte_off + 4 * q)),
                        )

        def run_row_parallel():
            loop_ctx = entry.parallel(n_quads) if parallel else T.serial(n_quads)
            with loop_ctx as rq:
                IRBuilder.name("rq", rq)
                rt = let(rq // 16, name="rt")
                rg = let(rq % 16, name="rg")
                row0 = let(rq * 4, name="row0")
                r_blk = let((rq // 8) * F32_LANES, name="r_blk")
                byte_off = let((rq % 8) * 16, name="byte_off")
                if n_groups == 1:
                    da0 = load_da(0, r_blk, byte_off)
                    with T.serial(nc) as c:
                        IRBuilder.name("c", c)
                        v_dw_qf = to_qf32(w_scales.vload(c, 0))
                        emit_g1_tile(rt, rg, row0, c, v_dw_qf, lambda q: da0[q])
                else:
                    da0 = load_da(0, r_blk, byte_off)
                    da1 = load_da(1, r_blk, byte_off)
                    with T.serial(nc) as c:
                        IRBuilder.name("c", c)
                        v_dw0 = to_qf32(w_scales.vload(c * 2, 0))
                        v_dw1 = to_qf32(w_scales.vload(c * 2 + 1, 0))
                        emit_g2_tile(
                            rt, rg, row0, c, v_dw0, v_dw1, lambda q: da0[q], lambda q: da1[q]
                        )

        if parallel and nw > 1:
            if isinstance(nc, int):
                if nc >= nw and nc % nw == 0:
                    run_col_parallel()
                else:
                    run_row_parallel()
            else:
                with T.if_(And(nc >= nw, (nc % nw) == 0)):
                    with T.then_():
                        run_col_parallel()
                    with T.else_():
                        run_row_parallel()
        else:
            run_row_parallel()
    else:
        acc = [local((32,), "float32", name=f"yacc{q}") for q in range(4)]
        if parallel and nw > 1 and not (isinstance(nc, int) and nc == 1):
            with entry.parallel(n_quads * nc) as u:
                IRBuilder.name("u", u)
                rq = let(u // nc, name="rq")
                c = let(u % nc, name="c")
                emit_mg_tile(rq, c, acc)
        else:
            loop_ctx = entry.parallel(n_quads) if parallel else T.serial(n_quads)
            with loop_ctx as rq:
                IRBuilder.name("rq", rq)
                with T.serial(nc) as c:
                    IRBuilder.name("c", c)
                    emit_mg_tile(rq, c, acc)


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


def reduce_argmax_f32(value, index):
    """The largest of 32 f32 lanes and the index that came with it, each in every lane.

    ``value`` and ``index`` (int32 lanes) are pairs.  Five rounds: both
    rotated by 64, 32, ... 4 bytes (``V_vror_VR``), and a lane takes the rotated
    pair if its value is greater (``Q_vcmp_gt_VsfVsf``), or if neither value is
    greater and its index is smaller (``Q_vcmp_gt_VwVw``): of equal maxima the
    one with the smallest index wins, in every lane.  9 instructions a round.

    The tail of llama.cpp's ``hvx_argmax_chunk_f32``, which calls two values
    equal when their bits are (``Q_vcmp_eq_VwVw``), so that ``0.0`` and
    ``-0.0`` are two maxima there and one here.  The values must not be NaN
    (a NaN is equal to everything by this test); a fold that starts from
    ``-inf`` and takes what is greater never keeps one.
    """
    for shift in (64, 32, 16, 8, 4):
        other, where = let(H.V_vror_VR(value, shift)), let(H.V_vror_VR(index, shift))
        greater = H.Q_vcmp_gt_VsfVsf(other, value)
        earlier = H.Q_and_QQn(H.Q_vcmp_gt_VwVw(index, where), H.Q_vcmp_gt_VsfVsf(value, other))
        take = let(H.Q_or_QQ(greater, earlier))
        value = let(H.V_vmux_QVV(take, other, value))
        index = let(H.V_vmux_QVV(take, where, index))
    return value, index


def lane0(v, dtype: str = "float32"):
    """Lane 0 as a scalar: ``R_vextract_VR(v, 0)`` reinterpreted to ``dtype``."""
    return let(T.reinterpret(H.R_vextract_VR(v, 0), ty=dtype))


#: ``V_vdelta_VV`` controls that copy word 0 to every word (llama.cpp's ``hvx_vec_repl4``):
#: word ``w`` takes the word that lies its lowest set bit below it, level by level.
_REPLICATE_WORD = [(w & -w) * 4 for w in range(F32_LANES) for _ in range(4)]


def splat_lane_f32(v, lane: int = 0):
    """Lane ``lane`` of ``v`` in every lane: ``V_vror_VR`` and one ``V_vdelta_VV``.

    The rotation by ``4 * lane`` bytes brings the lane to lane 0 (none for
    lane 0); the permute network then copies word 0 to all 32, its controls a
    vector literal (llama.cpp's ``hvx_vec_repl4``).  ``lane=-1`` is the last
    lane: the carry of a prefix sum (``hvx_splat_last_f32``).
    """
    lane %= F32_LANES
    if lane:
        v = H.V_vror_VR(v, 4 * lane)
    return let(H.V_vdelta_VV(v, const_vec(_REPLICATE_WORD, "uint8")))


def prefix_sum_f32(v):
    """Lane ``k`` gets ``v[0] + ... + v[k]``: 5 x (``V_vlalign_VVR`` + ``Vsf_vadd_VsfVsf``).

    ``hvx_prefix_scan_f32``: ``v`` plus itself moved up by 1, 2, 4, 8 and 16
    lanes, zeros moving in, so after round ``j`` a lane holds the sum of the
    ``2 ** (j + 1)`` lanes that end at it.  The additions are IEEE ones, as
    llama.cpp's are on v79.
    """
    zero_v = zero()
    for size in (4, 8, 16, 32, 64):
        v = let(H.Vsf_vadd_VsfVsf(v, H.V_vlalign_VVR(v, zero_v, size)))
    return v


# ---------------------------------------------------------------------------
# math: ports of hvx-floor.h, hvx-exp.h, hvx-inverse.h, hvx-sqrt.h, hvx-sigmoid.h
# ---------------------------------------------------------------------------

_MANTLEN = 23
_EXPBIAS = 127


_SIGN = 0x80000000
_MAGNITUDE = 0x7FFFFFFF


def _w(x):
    """A vector of the int32 bit pattern ``x`` (``V_vsplat_R``)."""
    return H.V_vsplat_R(x)


def _f(x):
    """A vector of the float ``x``: a Python float or a float32 scalar (``V_vsplat_R``)."""
    return H.V_vsplat_R(_word(x))


def _mux_f32(pred, a, b):
    """``V_vmux_QVV`` of two f32 vectors, bound."""
    return let(T.reinterpret(H.V_vmux_QVV(pred, a, b), ty="float32x32"))


def select_f32(pred, a, b):
    """Lane ``j`` of ``a`` where lane ``j`` of ``pred`` is set, else of ``b``: ``V_vmux_QVV``.

    ``pred`` is a predicate of 4-byte lanes, such as :func:`leading_lanes`.
    """
    return _mux_f32(pred, a, b)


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


_LOG2E = 0x3FB8AA3B  # 1.442695022
_FAST_SIGMOID_C1 = 0x3D009076  # 0.03138777
_FAST_SIGMOID_C2 = 0x3E8D74BD  # 0.276281267
_SIGMOID_RANGE = 87.0


def fast_sigmoid_f32(x):
    """``1 / (1 + e**-x)`` for ``|x| < 87`` (``hvx_vec_fast_sigmoid_f32``), within 4e-6.

    ``e**x = 4**v`` with ``v = x log2(e) / 2 = n + f``, ``n = trunc(v)``.  ``4**f``
    is the rational ``(q + p) / (q - p)``, ``p = f + C1 f^3``,
    ``q = log2(e) + C2 f^2`` (a tuned (3, 3) Pade form, 3.6e-6 off at worst),
    and ``4**n`` is ``2n`` added to the exponent bits of ``q + p``
    (``Vw_vaslacc_VwVwR``).  With ``a = (q + p) 4**n`` the result is
    ``a / (a - (p - q))``: one :func:`truncate_f32`, one :func:`inverse_f32`
    and 23 instructions around them, 52 for a vector (``1 / (1 + exp_f32(-x))``
    is 91).
    """
    v = let(H.Vqf32_vmpy_VsfVsf(H.Vsf_equals_Vqf32(H.Vqf32_vmpy_VsfVsf(x, _w(_LOG2E))), _f(0.5)))
    n = truncate_f32(let(H.Vsf_equals_Vqf32(v)))
    f = let(H.Vqf32_vsub_Vqf32Vsf(v, H.Vsf_equals_Vw(n)))
    ff = let(H.Vqf32_vmpy_Vqf32Vqf32(f, f))
    q = let(
        H.Vqf32_vadd_Vqf32Vsf(
            H.Vqf32_vmpy_VsfVsf(H.Vsf_equals_Vqf32(ff), _w(_FAST_SIGMOID_C2)), _w(_LOG2E)
        )
    )
    p = H.Vqf32_vmpy_Vqf32Vqf32(
        H.Vqf32_vmpy_VsfVsf(H.Vsf_equals_Vqf32(f), _w(_FAST_SIGMOID_C1)), ff
    )
    p = let(H.Vqf32_vadd_Vqf32Vqf32(p, f))
    a = let(H.Vw_vaslacc_VwVwR(H.Vsf_equals_Vqf32(H.Vqf32_vadd_Vqf32Vqf32(p, q)), n, _MANTLEN + 1))
    b = H.Vsf_equals_Vqf32(H.Vqf32_vsub_Vqf32Vqf32(p, q))
    d = let(H.Vsf_equals_Vqf32(H.Vqf32_vsub_VsfVsf(a, b)))
    return mul_f32(a, inverse_f32(d))


def sigmoid_f32(x):
    """``1 / (1 + e**-x)`` (``hvx_vec_sigmoid_f32``): the fast sigmoid, guarded.

    :func:`fast_sigmoid_f32`, with ``1`` where ``x >= 87`` and ``0`` where
    ``x <= -87`` (two ``Q_vcmp_gt_VsfVsf`` + ``V_vmux_QVV``): past that range
    ``4**n`` leaves the exponent field.
    """
    in_range = let(H.Q_vcmp_gt_VsfVsf(_f(_SIGMOID_RANGE), x))
    positive = let(H.Q_vcmp_gt_VsfVsf(x, _f(-_SIGMOID_RANGE)))
    out = H.V_vmux_QVV(in_range, fast_sigmoid_f32(x), _f(1.0))
    return _mux_f32(positive, out, H.V_vzero())


def silu_f32(x):
    """``x * sigmoid(x)`` (``hvx_vec_silu_f32``)."""
    return mul_f32(x, sigmoid_f32(x))


# ---------------------------------------------------------------------------
# math: the other activations and what they need (hvx-base.h, hvx-log.h,
# hvx-erf.h, hvx-sigmoid.h, hvx-div.h, unary-ops.c).  A scalar argument (a
# bound, a slope, a scale) is a Python float or a float32 scalar of the kernel.
# ---------------------------------------------------------------------------


def abs_f32(x):
    """``|x|``: clear the sign bits, ``V_vand_VV(x, splat(0x7fffffff))`` (``hvx_vec_abs_f32``)."""
    return let(T.reinterpret(H.V_vand_VV(x, _w(_MAGNITUDE)), ty="float32x32"))


def relu_f32(x):
    """``max(x, 0)``: ``Vsf_vmax_VsfVsf(x, V_vzero)``."""
    return let(H.Vsf_vmax_VsfVsf(x, H.V_vzero()))


def step_f32(x):
    """``1`` where ``x > 0``, else ``0`` (``hvx_vec_step_f32``): a compare and a ``V_vmux_QVV``."""
    return _mux_f32(H.Q_vcmp_gt_VsfVsf(x, H.V_vzero()), _f(1.0), H.V_vzero())


def sgn_f32(x):
    """``-1``, ``0`` or ``1`` by sign (``hvx_vec_sgn_f32``); both zeros and NaN give ``0``.

    ``1.0`` with the sign bit of ``x`` (``V_vand_VV``, ``V_vor_VV``), kept where
    ``|x| > 0`` (``Q_vcmp_gt_VsfVsf`` + ``V_vmux_QVV``).
    """
    signed_one = H.V_vor_VV(_f(1.0), H.V_vand_VV(x, _w(_SIGN)))
    return _mux_f32(H.Q_vcmp_gt_VsfVsf(abs_f32(x), H.V_vzero()), signed_one, H.V_vzero())


def ceil_f32(x):
    """Ceiling (``hvx_vec_ceil_f32``): ``-floor(-x)``, with ``+-0`` returned as it is.

    Two :func:`neg_f32` around :func:`floor_f32`; the zeros are picked out with
    ``Q_vcmp_eq_VwVw`` on the magnitude bits because ``floor_f32(-0.0)`` is ``-1``.
    """
    up = neg_f32(floor_f32(neg_f32(x)))
    is_zero = H.Q_vcmp_eq_VwVw(H.V_vand_VV(x, _w(_MAGNITUDE)), H.V_vzero())
    return _mux_f32(is_zero, x, up)


def sqrt_f32(x):
    """``sqrt(x)`` for ``x > 0`` as ``x * rsqrt(x)`` (llama.cpp's ``hvx_sqrt_f32``)."""
    return mul_f32(rsqrt_f32(x), x)


_LOG_COEFFS = (
    -0.0064535442,
    0.0360884937,
    -0.0953293897,
    0.1676540711,
    -0.2407338084,
    0.3317990258,
    -0.4998741238,
    0.9999964239,
)


def log_f32(x):
    """``ln x`` for positive, normal ``x`` (``hvx_vec_log_f32``).

    ``x = m 2**e`` with ``m`` in [1, 2): ``e`` is the exponent field minus 127
    (``Vuw_vlsr_VuwR``, ``Vw_vsub_VwVw``, ``Vsf_equals_Vw``), ``m`` the mantissa
    bits under the exponent of ``1.0`` (``V_vand_VV``, ``V_vor_VV``).  Then
    ``e ln 2 + P(m - 1)``, ``P`` the degree-8 polynomial for ``ln(1 + y)`` of
    Abramowitz & Stegun 4.1.44 (3e-8 off at worst), by Horner: 9 ``mul_f32``
    and 9 ``add_f32`` / ``sub_f32``.
    """
    e = let(H.Vsf_equals_Vw(H.Vw_vsub_VwVw(H.Vuw_vlsr_VuwR(x, _MANTLEN), _w(_EXPBIAS))))
    m = H.V_vor_VV(H.V_vand_VV(x, _w(0x007FFFFF)), _f(1.0))
    y = sub_f32(m, _f(1.0))
    acc = mul_f32(y, _f(_LOG_COEFFS[0]))
    for c in _LOG_COEFFS[1:]:
        acc = mul_f32(y, add_f32(acc, _f(c)))
    return add_f32(mul_f32(e, _f(0.69314718056)), acc)


_ERF_COEFFS = (1.061405429, -1.453152027, 1.421413741, -0.284496736, 0.254829592)


def erf_f32(x):
    """``erf(x)`` (``hvx_vec_erf_f32``): Abramowitz & Stegun 7.1.26, 1.5e-7 off at worst.

    ``t = 1 / (1 + 0.3275911 |x|)`` (:func:`inverse_f32`), a degree-5 polynomial
    in ``t`` by Horner, ``1 - poly e**(-x^2)`` (:func:`exp_f32`), and the sign of
    ``x`` put back (``Q_vcmp_gt_VsfVsf`` + ``V_vmux_QVV``).
    """
    ax = abs_f32(x)
    t = inverse_f32(add_f32(_f(1.0), mul_f32(_f(0.3275911), ax)))
    poly = _f(_ERF_COEFFS[0])
    for c in _ERF_COEFFS[1:]:
        poly = add_f32(_f(c), mul_f32(poly, t))
    tail = mul_f32(mul_f32(poly, t), exp_f32(neg_f32(mul_f32(ax, ax))))
    result = sub_f32(_f(1.0), tail)
    return _mux_f32(H.Q_vcmp_gt_VsfVsf(H.V_vzero(), x), neg_f32(result), result)


def tanh_f32(x):
    """``2 sigmoid(2x) - 1`` (``hvx_vec_tanh_f32``): :func:`sigmoid_f32` and 5 instructions."""
    two = _f(2.0)
    s = sigmoid_f32(let(H.Vsf_equals_Vqf32(H.Vqf32_vmpy_VsfVsf(x, two))))
    return let(H.Vsf_equals_Vqf32(H.Vqf32_vsub_Vqf32Vsf(H.Vqf32_vmpy_VsfVsf(s, two), _f(1.0))))


_SQRT_2_OVER_PI = 0.7978845608028654
_GELU_COEF_A = 0.044715


def gelu_f32(x):
    """GELU, tanh approximation: ``x sigmoid(2u)``, ``u = sqrt(2/pi) x (1 + 0.044715 x^2)``.

    ``2u = x (c0 x^2 + c1)`` is three ``mul_f32`` and one ``add_f32``
    (llama.cpp's ``hvx_glu_geglu_arg_f32``), then :func:`sigmoid_f32` and one
    ``mul_f32``.  The same value as ``0.5 x (1 + tanh(u))``, which is how
    llama.cpp's unary GELU spells it (``hvx_vec_gelu_f32``): that form turns
    the sigmoid into a tanh and back, 11 instructions more.
    """
    poly = add_f32(
        mul_f32(mul_f32(x, x), _f(2.0 * _SQRT_2_OVER_PI * _GELU_COEF_A)), _f(2.0 * _SQRT_2_OVER_PI)
    )
    return mul_f32(x, sigmoid_f32(mul_f32(x, poly)))


def gelu_quick_f32(x):
    """``x sigmoid(1.702 x)`` (``hvx_vec_gelu_quick_f32``)."""
    return mul_f32(x, sigmoid_f32(mul_f32(x, _f(1.702))))


def gelu_erf_f32(x):
    """Exact GELU, ``0.5 x (1 + erf(x / sqrt 2))`` (``hvx_vec_gelu_erf_f32``).

    :func:`erf_f32` of ``x`` clamped to [-10, 10]; past that range the result
    is ``0`` (below) or ``x`` (above), with ``Q_vcmp_gt_VsfVsf`` + ``V_vmux_QVV``.
    """
    low, high = _f(-10.0), _f(10.0)
    below = let(H.Q_vcmp_gt_VsfVsf(low, x))
    above = let(H.Q_vcmp_gt_VsfVsf(x, high))
    xc = _mux_f32(above, high, H.V_vmux_QVV(below, low, x))
    erf = erf_f32(mul_f32(xc, _f(0.7071067811865475)))
    result = mul_f32(mul_f32(_f(0.5), xc), add_f32(_f(1.0), erf))
    return _mux_f32(above, x, H.V_vmux_QVV(below, H.V_vzero(), result))


def softplus_f32(x):
    """``ln(1 + e**x)``, and ``x`` itself where ``x > 20`` (``hvx_vec_softplus_f32``).

    :func:`exp_f32`, one ``add_f32``, :func:`log_f32`, a compare and a ``V_vmux_QVV``.
    """
    large = let(H.Q_vcmp_gt_VsfVsf(x, _f(20.0)))
    return _mux_f32(large, x, log_f32(add_f32(_f(1.0), exp_f32(x))))


def clamp_f32(x, low, high):
    """``min(max(x, low), high)`` (llama.cpp's ``HVX_OP_CLAMP_SCALAR``); NaN stays NaN.

    Two ``Q_vcmp_gt_VsfVsf`` and two ``V_vmux_QVV``, not ``vmin`` / ``vmax``: a
    compare is false for NaN, so NaN passes through as in ggml's CPU clamp.
    """
    low, high = _f(low), _f(high)
    capped = H.V_vmux_QVV(H.Q_vcmp_gt_VsfVsf(x, high), high, x)
    return _mux_f32(H.Q_vcmp_gt_VsfVsf(low, x), low, capped)


def clamp_f16_f32(x):
    """f32 lanes clamped to the finite f16 range, +-65504 (``hvx_vec_clamp_f16_f32``).

    ``Vsf_vmax_VsfVsf`` then ``Vsf_vmin_VsfVsf``: what llama.cpp does before it
    narrows a result that can leave the range (``exp``, a scaled value), so
    that it stores the largest f16 and not an infinity.
    """
    return let(H.Vsf_vmin_VsfVsf(H.Vsf_vmax_VsfVsf(x, _f(-65504.0)), _f(65504.0)))


def leaky_relu_f32(x, slope):
    """``x`` where ``x > 0``, else ``slope x`` (``hvx_vec_leaky_relu_f32``)."""
    return _mux_f32(H.Q_vcmp_gt_VsfVsf(x, H.V_vzero()), x, mul_f32(x, _f(slope)))


def scale_offset_f32(x, scale, offset=0.0):
    """``x scale + offset`` (``hvx_scale_offset_f32``): one qf32 multiply, add and conversion."""
    product = H.Vqf32_vmpy_VsfVsf(x, _f(scale))
    return let(H.Vsf_equals_Vqf32(H.Vqf32_vadd_Vqf32Vsf(product, _f(offset))))


def inverse_f32_guard(v):
    """:func:`inverse_f32`, with ``0`` where it is infinite or NaN (``hvx_vec_inverse_f32_guard``).

    ``V_vand_VV`` with the exponent mask, ``Q_vcmp_eq_VwVw``, ``V_vmux_QVV``:
    the inverse of ``0`` is ``0``, not an infinity.
    """
    out = inverse_f32(v)
    mask = _w(0x7F800000)
    return _mux_f32(H.Q_vcmp_eq_VwVw(mask, H.V_vand_VV(out, mask)), H.V_vzero(), out)


def div_f32(a, b):
    """``a / b`` as ``a * (1 / b)`` (``hvx_div_f32``); a division by ``0`` gives ``0``.

    :func:`inverse_f32_guard` and one ``mul_f32``.
    """
    return mul_f32(a, inverse_f32_guard(b))


# -- IEEE half, 64 lanes per instruction (llama.cpp's native f16 unary paths) --


def abs_f16(x):
    """``|x|`` on f16 lanes: ``V_vand_VV(x, splat(0x7fff))`` (``hvx_vec_abs_f16``)."""
    return let(T.reinterpret(H.V_vand_VV(x, H.Vh_vsplat_R(0x7FFF)), ty="float16x64"))


def neg_f16(x):
    """``-x`` on f16 lanes: ``V_vxor_VV(x, splat(0x8000))`` (``hvx_vec_neg_f16``)."""
    return let(T.reinterpret(H.V_vxor_VV(x, H.Vh_vsplat_R(0x8000)), ty="float16x64"))


def relu_f16(x):
    """``max(x, 0)`` on f16 lanes: ``Vhf_vmax_VhfVhf(x, V_vzero)``."""
    return let(H.Vhf_vmax_VhfVhf(x, H.V_vzero()))


def step_f16(x):
    """``1`` where ``x > 0``, else ``0``, on f16 lanes (``hvx_vec_step_f16``)."""
    one = H.Vh_vsplat_R(f16_bits(1.0))
    picked = H.V_vmux_QVV(H.Q_vcmp_gt_VhfVhf(x, H.V_vzero()), one, H.V_vzero())
    return let(T.reinterpret(picked, ty="float16x64"))


def clamp_f16(x, low: float, high: float):
    """``min(max(x, low), high)`` on f16 lanes (``HVX_OP_CLAMP_SCALAR_F16``); NaN stays NaN.

    The bounds are Python floats, rounded to f16.
    """
    low, high = H.Vh_vsplat_R(f16_bits(low)), H.Vh_vsplat_R(f16_bits(high))
    capped = H.V_vmux_QVV(H.Q_vcmp_gt_VhfVhf(x, high), high, x)
    picked = H.V_vmux_QVV(H.Q_vcmp_gt_VhfVhf(low, x), low, capped)
    return let(T.reinterpret(picked, ty="float16x64"))


def neg_inf_to_lowest_f16(x):
    """f16 ``-inf`` lanes become ``-65504``, the lowest finite half; the others stay.

    ``Q_vcmp_eq_VhVh(x, splat(0xFC00))`` and ``V_vmux_QVV(.., splat(0xFBFF), x)``, on
    the bits.  llama.cpp's flash attention does this to its f16 mask before any float
    arithmetic: the widening multiply of :func:`f16_to_f32` is a qf32 multiply, and
    qf32 has no infinity.
    """
    is_neg_inf = H.Q_vcmp_eq_VhVh(x, H.Vh_vsplat_R(0xFC00))
    picked = H.V_vmux_QVV(is_neg_inf, H.Vh_vsplat_R(0xFBFF), x)
    return let(T.reinterpret(picked, ty="float16x64"))


#: ``c(f) = G0 + G1 f + G2 f^2`` of :func:`exp2_neg_f16`, in Q15 (llama.cpp's
#: ``HVX_EXP2_FIXED_G0`` .. ``G2``).
_EXP2_G = (-12573, 15210, -2645)


def _halfwords(v: int) -> int:
    """The int32 literal whose two halfwords are ``v``: a scalar ``Rt32.h`` operand."""
    word = (v & 0xFFFF) * 0x10001
    return word - (1 << 32) if word >= 1 << 31 else word


def exp2_neg_f16(x):
    """``2**x`` on f16 lanes for ``x <= 0``, in fixed point (llama.cpp ``hvx_vec_exp2_neg_f16``,
    its v81 form).

    ``|x|`` is clamped to 25 (``V_vand_VV``, ``Vuh_vmin_VuhVuh`` on the bits), given 10
    fraction bits (``Vh_vadd_VhVh`` of ``10 << 10`` to its exponent, ``Vh_equals_Vhf``):
    ``t = n + f``.  Read as a half, the bits ``(25 - t) * 1024 + c(f)`` are
    ``2**(9 - n) (2 - f + c(f) / 1024)``: the exponent counts ``n`` down and the
    mantissa falls linearly from 2 to 1, which ``c``, a quadratic in Q15
    (``Vh_vmpy_VhRh_s1_rnd_sat``, ``Vh_vmpy_VhVh_s1_rnd_sat``), bends into
    ``2**(1 - f)``.  Times ``2**-10`` (``Vqf16_vmpy_VhfVhf``, ``Vhf_equals_Vqf16``)
    that is ``2**-t``.  15 instructions, 64 lanes; ``2**-25`` and below come out 0.

    v81 rounds ``t`` (``Vh_equals_Vhf_rnd``); v79 has only ``Vh_equals_Vhf``, which
    truncates, so ``t`` is low by less than ``2**-10`` and ``2**x`` high by less than
    0.07%, by about as much in every lane (a softmax divides it out).  Over every
    f16 ``x <= 0`` the result is within 0.1% of ``2**x`` (half rounding included),
    or 0.001 absolute below ``2**-14``.
    """
    g0, g1, g2 = _EXP2_G
    magnitude = H.Vuh_vmin_VuhVuh(H.V_vand_VV(x, H.Vh_vsplat_R(0x7FFF)), H.Vh_vsplat_R(0x4E40))
    t = let(H.Vh_equals_Vhf(H.Vh_vadd_VhVh(magnitude, H.Vh_vsplat_R(0x2800))))  # |x| * 1024
    frac = let(H.V_vand_VV(t, H.Vh_vsplat_R(0x03FF)))  # f * 1024
    f15 = let(H.Vh_vasl_VhR(frac, 5))  # f in Q15
    c = H.Vh_vadd_VhVh(H.Vh_vmpy_VhRh_s1_rnd_sat(f15, _halfwords(g2)), H.Vh_vsplat_R(g1))
    c = let(H.Vh_vadd_VhVh(H.Vh_vmpy_VhVh_s1_rnd_sat(c, f15), H.Vh_vsplat_R(g0)))
    bits = H.Vh_vadd_VhVh(
        H.Vh_vsub_VhVh(H.Vh_vsplat_R(0x6400), t), H.Vh_vmpy_VhVh_s1_rnd_sat(c, frac)
    )
    return let(H.Vhf_equals_Vqf16(H.Vqf16_vmpy_VhfVhf(bits, H.Vh_vsplat_R(0x1400))))


# ---------------------------------------------------------------------------
# rows of VTCM: full vectors, then the last one masked; f16 and bf16 rows computed in f32
# ---------------------------------------------------------------------------


def _row_len(views: Sequence[VBuf]) -> int:
    lens = {v.shape[-1] for v in views}
    if len(lens) != 1:
        raise ValueError(f"row_map rows differ in length: {sorted(lens)}")
    (n,) = lens
    return n


class _RowLoop:
    """How ``row_map`` / ``row_reduce`` step through rows of some dtypes.

    A *step* covers ``step`` elements of every view and calls ``fn`` once per
    *half*.  ``compute=None``: every view has the same lanes per vector and
    ``fn`` sees the vectors as loaded (32 f32 or 64 f16 lanes), one half.
    ``compute="float32"``: ``fn`` sees f32 vectors; f16 and bf16 views are
    widened on load and narrowed on store, so a step is 64 elements in two
    halves.  If every view is 16-bit the halves are the even and odd elements
    (:func:`f16_to_f32_shuff`, :func:`bf16_to_f32_shuff`: no shuffle
    instruction, like llama.cpp's ``_shuff`` loops); with f32 views among
    them, or when ``ordered``, elements 0-31 and 32-63 (:func:`f16_to_f32`,
    :func:`bf16_to_f32` and their inverses).
    """

    def __init__(self, views: Sequence[VBuf], n: int, compute: str | None, ordered: bool = False):
        dtypes = {v.dtype for v in views}
        if compute is None:
            if len({v.lanes for v in views}) != 1:
                raise ValueError(
                    f"rows of {sorted(dtypes)} have different lanes per vector: pass "
                    "compute='float32' to convert them around fn"
                )
            self.mode, self.step = "same", views[0].lanes
        elif compute == "float32":
            if not dtypes <= {"float32", *HALF_DTYPES}:
                raise TypeError(
                    f"compute='float32' takes float32, float16 or bfloat16 rows, got {dtypes}"
                )
            if not dtypes & set(HALF_DTYPES):
                self.mode, self.step = "same", F32_LANES
            else:
                even_odd = dtypes <= set(HALF_DTYPES) and not ordered
                self.mode = "shuffled" if even_odd else "natural"
                self.step = F16_LANES
        else:
            raise ValueError(f"compute must be None or 'float32', got {compute!r}")
        if not isinstance(n, int) or n < 1:
            raise ValueError(f"a row loop needs a static positive length, got {n!r}")
        self.full, self.tail = divmod(n, self.step)

    def live(self, count: int) -> list[int]:
        """Valid lanes of each half of a step with ``count`` valid elements."""
        if self.mode == "same":
            return [count]
        if self.mode == "shuffled":  # half 0 holds elements 0, 2, 4, ...; half 1 the odd ones
            return [(count + 1) // 2, count // 2]
        return [min(count, F32_LANES), max(count - F32_LANES, 0)]

    def first(self, col, half: int):
        """The row element in lane 0 of ``half`` of the step at ``col``: ``fn``'s ``index``.

        Only for loops in element order (``ordered``): not the even and odd halves.
        """
        return col + F32_LANES * half if self.mode == "natural" else col

    def load(self, view: VBuf, col, live: list[int]) -> list:
        """The vectors ``fn`` sees for ``view`` at element ``col``, one per half."""
        if self.mode == "same":
            return [view.vload(col)]
        if view.dtype in HALF_DTYPES:
            v = view.vload(col)
            widen = _widen_shuff if self.mode == "shuffled" else _widen
            return list(widen(v, view.dtype))
        return [view.vload(col + F32_LANES * h) if live[h] else None for h in range(2)]

    def store(self, view: VBuf, col, values: list, count: int):
        """Store one step's results (one per half; ``None`` for a half with no data)."""
        masked = None if count == self.step else count
        if self.mode == "same":
            view.vstore(col, values[0], count=masked)
            return
        if view.dtype in HALF_DTYPES:
            lo, hi = (v if v is not None else splat_f32(0.0) for v in values)
            narrow = _narrow_shuff if self.mode == "shuffled" else _narrow
            view.vstore(col, narrow(lo, hi, view.dtype), count=masked)
            return
        for h, value in enumerate(values):
            part = min(max(count - F32_LANES * h, 0), F32_LANES)
            if part:
                view.vstore(col + F32_LANES * h, value, count=part if part < F32_LANES else None)

    def run(self, step: Callable):
        """``step(col, count)`` for every full step in a loop, then for the tail."""
        if self.full:
            with T.serial(self.full) as i:
                IRBuilder.name("i", i)
                step(i * self.step, self.step)
        if self.tail:
            step(self.full * self.step, self.tail)


def _results(result, count: int, what: str):
    results = tuple(result) if isinstance(result, (tuple, list)) else (result,)
    if len(results) != count:
        raise ValueError(f"fn returned {len(results)} vectors for {count} {what}")
    return results


def row_map(
    fn: Callable,
    out,
    ins: Sequence[VBuf],
    n: int | None = None,
    *,
    compute=None,
    index: bool = False,
):
    """``out[i:i+L] = fn(*[x[i:i+L] for x in ins])`` over one VTCM row, ``L`` lanes at a time.

    ``out`` and ``ins`` are 1-D views (``buf[stage][row]``); ``out`` may be a
    tuple of views when ``fn`` returns a tuple.  ``n`` (default: the views'
    width) may be any length: full vectors run in one serial loop, then the
    last, partial vector is computed whole (its lanes past ``n`` hold the row's
    padding) and stored with a masked ``vmem`` (llama.cpp's ``nloe`` tail).

    ``compute=None``: ``fn`` gets the vectors as loaded, so every view needs the
    same lanes per vector (e.g. :func:`add_f16` on f16 rows).
    ``compute="float32"``: ``fn`` gets f32 vectors whatever the rows hold, f16
    and bf16 rows widened and narrowed around it (``fn`` must be lane-wise
    then: with only 16-bit rows its halves are the even and odd elements).  Per step:
    ``vload`` x len(ins) (+ conversions), ``fn`` per half, ``vstore`` x len(out).

    ``index=True``: ``fn(i, *vectors)`` also gets the row element that is in
    lane 0, for a function of the position (a triangle's edge, a ramp).  The
    lanes are in element order then: the halves of f16 rows computed in f32
    are elements 0-31 and 32-63 (two shuffles more per step).
    """
    outs = tuple(out) if isinstance(out, (tuple, list)) else (out,)
    n = _row_len(list(outs) + list(ins)) if n is None else n
    loop = _RowLoop(list(outs) + list(ins), n, compute, ordered=index)

    def step(col, count):
        live = loop.live(count)
        loaded = [loop.load(x, col, live) for x in ins]
        halves = []
        for h, valid in enumerate(live):
            if not valid:
                halves.append(None)
                continue
            where = (loop.first(col, h),) if index else ()
            halves.append(_results(fn(*where, *[x[h] for x in loaded]), len(outs), "outputs"))
        for k, view in enumerate(outs):
            loop.store(view, col, [r[k] if r is not None else None for r in halves], count)

    loop.run(step)


def row_reduce(
    fn: Callable,
    init,
    ins: Sequence[VBuf],
    outs: Sequence[VBuf] = (),
    n: int | None = None,
    *,
    compute=None,
    ordered: bool = False,
):
    """Fold ``acc = fn(acc, *[x[i:i+L] for x in ins])`` over one VTCM row; returns ``acc``.

    With ``outs``, ``fn`` returns ``(acc, *vectors)`` and the vectors are stored
    to ``outs`` at the same position, so a map and a reduction share one pass
    (softmax's ``exp`` and its sum, as llama.cpp fuses them).

    The accumulator is one vector in a register tensor (``local``), and ``fn``
    must be lane-wise in it: lane ``j`` of ``acc`` folds lane ``j`` of the
    inputs, and :func:`reduce_sum_f32` / :func:`reduce_max_f32` combine the
    lanes afterwards.  That is what makes tails exact: in the last, partial
    vector, ``V_vmux_QVV(Q_vsetq_R(valid bytes), fn(acc, ...), acc)`` keeps the
    old accumulator in the lanes past the row (llama.cpp zeroes those inputs
    with ``V_vand_QV`` instead, which is right only when 0 is neutral).
    ``compute`` is as in :func:`row_map`; with ``compute="float32"`` the
    accumulator is f32 and ``fn`` runs twice per 64 f16 elements.

    ``init`` may be a tuple: several accumulators folded in one pass (a sum
    and a sum of squares).  ``fn`` then gets the tuple and returns one.

    ``ordered=True``: ``fn`` gets the row 32 (or ``L``) consecutive elements
    at a time, in the row's order, also from f16 rows computed in f32 (halves
    of elements 0-31 and 32-63 then: two shuffles more per step).  That is
    the loop of a reduction that tells positions apart (an argmax keeps the
    position of each lane in an accumulator), and of a scan, whose
    accumulator is what one vector hands to the next and need not be
    lane-wise (the carry of a prefix sum).  In the row's last, partial vector
    the lanes past the row are padding, so what a scan stores for a lane may
    depend on the lanes before it and never on those after it, and its
    accumulator is of no use after that vector: only ``outs`` are.

    Expands to one ``vstore`` of ``init``, a serial loop of ``vload`` x
    (1 + len(ins)), ``fn``, ``vstore`` x (1 + len(outs)), the tail, and a final
    ``vload``; with ``k`` accumulators, ``k`` of each of their loads and stores.
    """
    n = _row_len(list(ins) + list(outs)) if n is None else n
    loop = _RowLoop(list(ins) + list(outs), n, compute, ordered)
    acc_dtype = ins[0].dtype if loop.mode == "same" else "float32"
    several = isinstance(init, (tuple, list))
    inits = tuple(init) if several else (init,)
    names = [f"acc{k}" for k in range(len(inits))] if several else ["acc"]
    accs = [local((lanes(acc_dtype),), acc_dtype, name=name) for name in names]
    lane_bytes = VECTOR_BYTES // lanes(acc_dtype)
    for acc, value in zip(accs, inits):
        acc.vstore(0, value)

    def step(col, count):
        live = loop.live(count)
        loaded = [loop.load(x, col, live) for x in ins]
        state = [acc.vload(0) for acc in accs]
        halves = []
        for h, valid in enumerate(live):
            if not valid:
                halves.append(None)
                continue
            result = fn(tuple(state) if several else state[0], *[x[h] for x in loaded])
            if outs:
                new, *values = _results(result, 1 + len(outs), "(acc, outputs)")
            else:
                new, values = result, []
            new = _results(new, len(accs), "accumulators") if several else (new,)
            if valid < lanes(acc_dtype):  # lanes past the row keep the old accumulator
                keep = H.Q_vsetq_R(valid * lane_bytes)
                keep = let(keep) if several else keep  # bound once when it is used twice
                new = [let(H.V_vmux_QVV(keep, a, old)) for a, old in zip(new, state)]
            state = list(new)
            halves.append(values)
        for k, view in enumerate(outs):
            loop.store(view, col, [r[k] if r is not None else None for r in halves], count)
        for acc, value in zip(accs, state):
            acc.vstore(0, value)

    loop.run(step)
    final = tuple(acc.vload(0) for acc in accs)
    return final if several else final[0]


def store_all(view: VBuf, value):
    """``value`` to every vector of a VTCM view: one ``vmem`` store per vector.

    llama.cpp's ``hvx_splat_a``: the tile of a fill, the zeros of a pad.  The
    view is one row or a matrix of rows; whole vectors are written, each
    row's padding included.
    """
    if len(view.shape) not in (1, 2):
        raise ValueError(f"store_all takes a row or a matrix of rows, got shape {view.shape}")
    vectors = view.pitch // view.lanes

    def row(target):
        if vectors == 1:
            target.vstore(0, value)
            return
        with T.serial(vectors) as v:
            IRBuilder.name("v", v)
            target.vstore(v * view.lanes, value)

    if len(view.shape) == 1:
        row(view)
        return
    with T.serial(view.shape[0]) as r:
        IRBuilder.name("r", r)
        row(view[r])


def store_lane(view: VBuf, i, value):
    """Element ``i`` of a VTCM row gets lane ``i mod L`` of ``value``: one masked ``vmem``.

    For a result that is one number per row (a sum, an index).  The lane
    reductions leave the number in every lane, and this writes the one element
    it belongs to: ``view.vstore(i - i mod L, value, mask=one_lane(i mod L))``.
    So the numbers of a block of rows lie next to each other in VTCM and go to
    DDR as one DMA row (the store of llama.cpp's ``sum_rows_block_*`` and its
    ``hvx_vtcm_store_lane_i32``).  ``i`` may be a run-time value.
    """
    if len(view.shape) != 1:
        raise ValueError(f"store_lane writes an element of a row, got a view of shape {view.shape}")
    if isinstance(i, int) and not 0 <= i < view.shape[0]:
        raise ValueError(f"store_lane: element {i} is not in a row of {view.shape[0]}")
    width = view.lanes
    if view.pitch <= width:  # one vector: the element is its lane
        base, lane = 0, i
    elif isinstance(i, int):
        base, lane = i - i % width, i % width
    else:
        base = let(T.floordiv(i, width) * width)
        lane = i - base
    view.vstore(base, value, mask=one_lane(lane, view.dtype))


def _repeat_passes(n: int, reps: int, width: int) -> list[tuple[int, int]]:
    """``(elements in place, vectors to copy)`` of each doubling pass of :func:`repeat_row`."""
    passes, filled, total = [], n, n * reps
    while filled < total:
        count = min(filled, total - filled)
        passes.append((filled, -(-count // width)))
        filled += count
    return passes


def repeat_pitch(n: int, reps: int, dtype: str) -> int:
    """Elements a VTCM row needs for ``repeat_row(row, n, reps)``: the ``pitch`` of its buffer.

    ``n * reps`` padded to whole vectors, plus one vector when the last
    ``vmemu`` store reaches past that.
    """
    width = lanes(dtype)
    reach = max([f + v * width for f, v in _repeat_passes(n, reps, width)], default=0)
    return padded(max(n * reps, reach), dtype)


def repeat_row(row: VBuf, n: int, reps: int):
    """``row[k * n + i] = row[i]`` for ``k < reps``: the row's first ``n`` elements, ``reps`` times.

    By doubling.  With ``f`` elements in place, the next ``min(f, n * reps - f)``
    are a copy of the row's start, ``f`` elements further on::

        for v in range(ceil(count / lanes)):
            vmemu(row + f + v * lanes) = vmem(row + v * lanes)

    One aligned load and one unaligned store per vector, about
    ``n * reps / lanes + log2(reps)`` of them in all, whatever ``n`` is.
    (llama.cpp's ``repeat_fill_vtcm_same`` copies the unit ``reps`` times and
    splats a unit of one element.)  The stores rise through the row and each
    moves a whole vector, so a pass reaches up to ``lanes - 1`` elements past
    its last one: the next pass overwrites them, and the last pass needs the
    room.  Allocate the buffer with ``pitch=hi.repeat_pitch(n, reps, dtype)``.
    """
    if not (isinstance(n, int) and isinstance(reps, int) and n > 0 and reps > 0):
        raise ValueError(f"repeat_row takes a static unit and count, got n={n!r}, reps={reps!r}")
    if len(row.shape) != 1:
        raise ValueError(f"repeat_row takes one row (buf[stage][r]), got shape {row.shape}")
    need = repeat_pitch(n, reps, row.dtype)
    if row.pitch < need:
        raise ValueError(
            f"repeat_row({n}, {reps}) reaches element {need - 1} of a row of {row.name}, which "
            f"has {row.pitch}: allocate the buffer with pitch=hi.repeat_pitch({n}, {reps}, "
            f"{row.dtype!r})"
        )
    for filled, vectors in _repeat_passes(n, reps, row.lanes):
        if vectors == 1:
            row.vstoreu(filled, row.vload(0))
            continue
        with T.serial(vectors) as v:
            IRBuilder.name("v", v)
            row.vstoreu(filled + v * row.lanes, row.vload(v * row.lanes))


def _fwht_level(a, b, size: int):
    """One butterfly level of two qf32 vectors at once, between lanes ``size / 4`` apart."""
    mixed = let(H.W_vshuff_VVR(b, a, size))
    lo, hi = H.V_lo_W(mixed), H.V_hi_W(mixed)
    sums = H.Vqf32_vadd_Vqf32Vqf32(lo, hi)
    diffs = H.Vqf32_vsub_Vqf32Vqf32(lo, hi)
    back = let(H.W_vshuff_VVR(diffs, sums, size))
    return let(H.V_lo_W(back)), let(H.V_hi_W(back))


def fwht32_pair(a, b, scale):
    """The Walsh-Hadamard transforms of two f32 vectors, times ``scale``, as qf32.

    ``hvx_fwht32_pair``: lane ``k`` of a result is ``scale * sum_j (-1)**popcount(j & k)
    x[j]`` over the 32 lanes of its own input (the Hadamard matrix in natural
    order).  Five butterfly levels, between lanes 1, 2, 4, 8 and 16 apart, and
    no lane ever meets one of the other vector: a level is
    ``W_vshuff_VVR(b, a, size)`` with ``size`` = 4, 8, ... 64 bytes, which
    brings the two partners of every butterfly of both vectors to the same
    lane of the two halves, one ``Vqf32_vadd`` and one ``Vqf32_vsub`` for all
    32 of them, and the same shuffle to put the 64 results back.  Two
    ``Vqf32_vmpy_VsfVsf`` first, then 5 x (2 shuffles, an add, a subtract).
    """
    a = let(H.Vqf32_vmpy_VsfVsf(a, scale))
    b = let(H.Vqf32_vmpy_VsfVsf(b, scale))
    for size in (4, 8, 16, 32, 64):
        a, b = _fwht_level(a, b, size)
    return a, b


def fwht_row(dst: VBuf, src: VBuf, n: int | None = None, *, scale: float | None = None):
    """``dst = scale * H src``: the Walsh-Hadamard transform of one VTCM row.

    ``hvx_fwht_row_f32`` / ``_f16``.  ``n`` (default: the row) is a power of
    two, at least 32; ``H`` is the ``n x n`` Hadamard matrix in natural order
    and ``scale`` defaults to ``1 / sqrt(n)``, which makes the transform its
    own inverse.  ``src`` is an f32 or f16 row and ``dst`` an f32 row.

    The first pass reads ``src`` two vectors at a time: :func:`fwht32_pair`,
    then their sum and difference (the level between lanes 32 apart) go to
    ``dst``.  The other ``log2(n) - 6`` levels are between whole vectors of
    ``dst``, in place, two levels per pass (four loads, eight qf32 additions,
    four stores) and one last pass of one level when their number is odd.  A
    row of one vector is transformed as a pair with itself.
    """
    n = _row_len([dst, src]) if n is None else n
    if not isinstance(n, int) or n < F32_LANES or n & (n - 1):
        raise ValueError(
            f"fwht_row takes a power of two of at least {F32_LANES} elements, got {n!r}"
        )
    if dst.dtype != "float32" or src.dtype not in ("float32", "float16"):
        raise TypeError(
            f"fwht_row transforms float32 or float16 rows into float32 rows, got {src.dtype} "
            f"-> {dst.dtype}"
        )
    factor = splat_f32(1.0 / math.sqrt(n) if scale is None else scale)
    vectors = n // F32_LANES
    if vectors == 1:
        v = src.vload(0) if src.dtype == "float32" else f16_to_f32(src.vload(0))[0]
        dst.vstore(0, H.Vsf_equals_Vqf32(fwht32_pair(v, v, factor)[0]))
        return
    with T.serial(vectors // 2) as p:
        IRBuilder.name("p", p)
        at = 2 * F32_LANES * p
        if src.dtype == "float32":
            a, b = src.vload(at), src.vload(at + F32_LANES)
        else:
            a, b = f16_to_f32(src.vload(at))
        a, b = fwht32_pair(a, b, factor)
        dst.vstore(at, H.Vsf_equals_Vqf32(H.Vqf32_vadd_Vqf32Vqf32(a, b)))
        dst.vstore(at + F32_LANES, H.Vsf_equals_Vqf32(H.Vqf32_vsub_Vqf32Vqf32(a, b)))
    span = 2  # vectors between the partners of the next level
    while 2 * span < vectors:
        with T.serial(vectors // (4 * span)) as g:
            IRBuilder.name("g", g)
            with T.serial(span) as j:
                IRBuilder.name("j", j)
                at = [F32_LANES * (4 * span * g + j + k * span) for k in range(4)]
                a0, a1, a2, a3 = (dst.vload(c) for c in at)
                t0 = let(H.Vqf32_vadd_VsfVsf(a0, a1))
                t1 = let(H.Vqf32_vsub_VsfVsf(a0, a1))
                t2 = let(H.Vqf32_vadd_VsfVsf(a2, a3))
                t3 = let(H.Vqf32_vsub_VsfVsf(a2, a3))
                dst.vstore(at[0], H.Vsf_equals_Vqf32(H.Vqf32_vadd_Vqf32Vqf32(t0, t2)))
                dst.vstore(at[1], H.Vsf_equals_Vqf32(H.Vqf32_vadd_Vqf32Vqf32(t1, t3)))
                dst.vstore(at[2], H.Vsf_equals_Vqf32(H.Vqf32_vsub_Vqf32Vqf32(t0, t2)))
                dst.vstore(at[3], H.Vsf_equals_Vqf32(H.Vqf32_vsub_Vqf32Vqf32(t1, t3)))
        span *= 4
    if span < vectors:
        with T.serial(vectors // (2 * span)) as g:
            IRBuilder.name("g", g)
            with T.serial(span) as j:
                IRBuilder.name("j", j)
                low = F32_LANES * (2 * span * g + j)
                high = low + F32_LANES * span
                u, v = dst.vload(low), dst.vload(high)
                dst.vstore(low, add_f32(u, v))
                dst.vstore(high, sub_f32(u, v))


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
    ``of(X)`` is the ``src``/``dst`` callback ``t -> hxl.rows(X, row0(t), nrows(t))``
    (``of(X, cols=(c0, w))`` for ``w`` columns from ``c0`` of each row).
    ``per_row(Y)`` is the callback of a 1-D ``Y`` with one element per row (a
    reduction's results): block ``t``'s elements as one DMA row.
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

    def of(self, tensor, cols=None):
        return lambda t: rows(tensor, self.row0(t), self.nrows(t), cols=cols)

    def of_view(self, tensor, group: int, stride: int, offset: int = 0, cols=None):
        """Like :meth:`of`, for rows that come in runs of ``group`` consecutive rows of ``tensor``.

        Row ``r`` is ``tensor`` row ``(r // group) * stride + offset + r % group``:
        ggml's view with its own row-group stride (``nb2``), such as one of
        the ``q``, ``k``, ``v`` parts of a fused projection.  A block stays in
        one run, so ``block`` must divide ``group``.
        """
        if group % self.block:
            raise ValueError(f"blocks of {self.block} rows straddle runs of {group} rows")

        def window(t):
            r0 = self.row0(t)
            first = T.floordiv(r0, group) * stride + offset + T.floormod(r0, group)
            return rows(tensor, first, self.nrows(t), cols=cols)

        return window

    def per_row(self, tensor):
        """``t ->`` the elements of a 1-D ``tensor`` that belong to block ``t``, one per row."""
        return lambda t: rows(tensor, 0, 1, cols=(self.row0(t), self.nrows(t)))


def row_blocks(n_rows: int, block: int) -> RowBlocks:
    """Split ``n_rows`` into blocks of ``block`` rows and give this worker its share."""
    return RowBlocks(n_rows, block)


def _window(t) -> Rows:
    """All of a 2-D tensor or VTCM view as a window; a window as it is."""
    if isinstance(t, Rows):
        return t
    shape = t.shape if isinstance(t, VBuf) else _shape_of(t)
    return rows(t, 0, shape[0] if len(shape) > 1 else 1)


def _descriptors(n, block: int) -> int:
    """DMA descriptors for a window of ``n`` rows: one, or one per ``block`` rows."""
    n = _const(n)
    return 1 if n is None or n <= block else -(-n // block)


def _push_windows(pairs, block: int, in_flight: int):
    """The descriptors of the window copies ``(dst, src)``, then ``dma_wait(0)``.

    A window of more than ``block`` rows is a loop over blocks of rows.  When
    all of it is more than ``in_flight`` descriptors, ``dma_wait(in_flight)``
    follows each push.
    """
    if block < 1:
        raise ValueError(f"block={block}: a descriptor moves at least one row")
    if not 0 < in_flight < 255:
        raise ValueError(f"in_flight={in_flight} must be in 1..254 (the queue holds 255 jobs)")
    bounded = sum(_descriptors(src.n, block) for _, src in pairs) > in_flight
    for dst, src in pairs:
        n = _const(src.n)
        if _descriptors(n, block) == 1:
            dma(dst, src)
            if bounded:
                T.hexagon.dma_wait(in_flight)
            continue
        if _const(dst.n) != n:
            raise ValueError(
                f"a copy of {n} rows in blocks needs {n} destination rows, got {dst.n}"
            )
        with T.serial(-(-n // block)) as t:
            IRBuilder.name("t", t)
            count = block if n % block == 0 else T.min(block, n - t * block)
            dma(dst.take(t * block, count), src.take(t * block, count))
            if bounded:
                T.hexagon.dma_wait(in_flight)
    T.hexagon.dma_wait(0)


def copy(dst: Rows, src: Rows, *, block: int = MAX_DMA_ROWS, in_flight: int = 8):
    """Synchronous DMA copy of one window: ``hxl.dma(dst, src)`` then ``dma_wait(0)``.

    For data loaded once before a stream starts (weights, a shared vector), and
    for the operators that are nothing but copies (``cpy``, ``concat``): a
    window of ``Y`` from a window of ``X``, DDR to DDR.  A descriptor moves at
    most 65535 rows; more go in blocks of ``block`` rows::

        for t in range(ceil(n / block)):
            dma_push(block t of dst <- block t of src)
            dma_wait(in_flight)             # with more than in_flight blocks
        dma_wait(0)
    """
    _push_windows([(dst, src)], block, in_flight)


def copy_all(pairs: Sequence[tuple[Rows, Rows]], *, block: int = MAX_DMA_ROWS, in_flight: int = 8):
    """Synchronous DMA copy of several ``(dst, src)`` windows, ending in one ``dma_wait(0)``.

    Pushes every window's descriptors back to back (at most ``in_flight``
    outstanding) and waits once at the end, avoiding a stall between adjacent
    windows such as the ``G`` stacked heads of grouped-query attention.
    """
    _push_windows(list(pairs), block, in_flight)


def wrap_runs(n_dst: int, n_src: int, first: int) -> list[tuple[int, int, int]]:
    """``[(dst0, src0, count), ...]``: ``n_dst`` elements read cyclically from ``n_src``.

    Element ``i`` of the destination is element ``(first + i) mod n_src`` of
    the source; a run ends where the source wraps.  Trace-time arithmetic.
    """
    if n_dst < 1 or n_src < 1:
        raise ValueError(f"wrap_runs takes positive sizes, got {n_dst} from {n_src}")
    runs, at, src = [], 0, first % n_src
    while at < n_dst:
        count = min(n_dst - at, n_src - src)
        runs.append((at, src, count))
        at, src = at + count, 0
    return runs


def copy_wrapped(dst, src, origin=(0, 0), *, block: int = MAX_DMA_ROWS, in_flight: int = 8):
    """``dst[i, j] = src[(r + i) mod R, (c + j) mod C]`` with ``origin=(r, c)``: DMA only.

    ``dst`` and ``src`` are 2-D tensors or ``hxl.rows`` windows of them.  The
    source is read as if it repeated in both directions, starting at
    ``origin``; the destination may be smaller, as large or larger.  One window
    copy per pair of a row run and a column run (:func:`wrap_runs`), then one
    ``dma_wait(0)``: four descriptors for ``roll`` (llama.cpp's
    ``roll_dma_contiguous``), up to nine for a circular ``pad`` no wider than
    the tensor.  A run is at least one source row or column, so this is for a
    source that repeats a few times: a few elements repeated often are cheaper
    to build in VTCM (:func:`repeat_row`).
    """
    dst, src = _window(dst), _window(src)
    sizes = [_const(size) for size in (dst.n, dst.width, src.n, src.width)]
    if None in sizes:
        raise ValueError("copy_wrapped takes windows of static size")
    n_rows, n_cols, src_rows, src_cols = sizes
    _push_windows(
        [
            (dst.take(r0, nr, cols=(c0, nc)), src.take(sr, nr, cols=(sc, nc)))
            for r0, sr, nr in wrap_runs(n_rows, src_rows, origin[0])
            for c0, sc, nc in wrap_runs(n_cols, src_cols, origin[1])
        ],
        block,
        in_flight,
    )


def fill(dst: Rows, tile: VBuf, *, in_flight: int = 8):
    """Write the window ``dst`` from ``tile``, a 1-D VTCM buffer of one value: DMA only.

    Every piece of such a tile is a block of that value, whatever shape it is
    read as.  So a descriptor writes as many of the window's rows as the tile
    has elements for, read ``width`` elements apart; a window wider than the
    tile goes row by row in tile-sized pieces::

        for t in range(this worker's share of the pieces):
            dma_push(piece t of dst <- the tile's first elements)
            dma_wait(in_flight)
        dma_flush()

    The pieces are split over the team (:func:`split`); all of them read the
    same bytes, which is no race.  A window that is one piece for one worker
    is one ``dma_push`` and a ``dma_wait(0)``.  llama.cpp's ``fill_thread_*``:
    one splat into VTCM per thread (:func:`store_all`), then DMA writes only.
    """
    n, width = _const(dst.n), _const(dst.width)
    if n is None or width is None:
        raise ValueError("fill takes a window of static size")
    if len(tile.tensor.ty.shape) != 1:
        raise ValueError(f"the tile of a fill is a 1-D VTCM buffer, got shape {tile.shape}")
    if tile.dtype != dst.dtype:
        raise TypeError(f"fill of {dst.dtype} rows from a tile of {tile.dtype}")
    size = tile.shape[0]

    def of_tile(nr, nc):  # nr rows of nc elements, read from the tile's start
        return Rows(tile.tensor, (), 0, nr, 0, nc, nc)

    if width <= size:
        per = min(size // width, MAX_DMA_ROWS)  # rows per descriptor
        pieces = -(-n // per)

        def piece(g):
            nr = per if n % per == 0 else T.min(per, n - g * per)
            return dst.take(g * per, nr), of_tile(nr, width)

    else:
        per_row = -(-width // size)  # pieces of one row
        pieces = n * per_row

        def piece(g):
            c0 = (g % per_row) * size
            nc = size if width % size == 0 else T.min(size, width - c0)
            return dst.take(g // per_row, 1, cols=(c0, nc)), of_tile(1, nc)

    if entry.num_workers() == 1:
        if pieces == 1:
            dma(dst, of_tile(n, width))
            T.hexagon.dma_wait(0)
            return
        begin, count = 0, pieces
    else:
        begin, count = split(pieces)
    copies(
        count,
        dst=lambda t: piece(begin + t)[0],
        src=lambda t: piece(begin + t)[1],
        in_flight=in_flight,
    )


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
    with entry.leader():
        copy(dst, src)
    entry.barrier()


__all__ = [
    "F16_LANES",
    "F32_LANES",
    "HALF_DTYPES",
    "QUANT_BLOCK_HALFWORDS",
    "abs_f16",
    "abs_f32",
    "add_f16",
    "add_f32",
    "bf16_to_f32",
    "bf16_to_f32_shuff",
    "ceil_f32",
    "clamp_f16",
    "clamp_f16_f32",
    "clamp_f32",
    "const_vec",
    "copy",
    "copy_all",
    "copy_shared",
    "copy_wrapped",
    "deinterleave_f32",
    "dequant_tile",
    "div_f32",
    "erf_f32",
    "exp2_neg_f16",
    "exp_f32",
    "f16_bits",
    "f16_from_bf16",
    "f16_from_f8_e4m3",
    "f16_from_quant_row",
    "f16_to_f32",
    "f16_to_f32_shuff",
    "f32_bits",
    "f32_from_quant_row",
    "f32_from_tile_pair",
    "f32_to_bf16",
    "f32_to_bf16_shuff",
    "f32_to_f16",
    "f32_to_f16_shuff",
    "fast_sigmoid_f32",
    "fill",
    "floor_f32",
    "from_qf32",
    "fwht32_pair",
    "fwht_row",
    "gelu_erf_f32",
    "gelu_f32",
    "gelu_quick_f32",
    "hmx_matmul",
    "hmx_scales",
    "interleave_f32",
    "inverse_f32",
    "inverse_f32_guard",
    "lane0",
    "leading_lanes",
    "leaky_relu_f32",
    "let",
    "log_f32",
    "mac_qf32",
    "max_f32",
    "min_f32",
    "mul_f16",
    "mul_f32",
    "neg_f16",
    "neg_f32",
    "neg_inf_to_lowest_f16",
    "one_lane",
    "prefix_sum_f32",
    "q4_0_block_from_f32",
    "reduce_argmax_f32",
    "reduce_max_f32",
    "reduce_sum_f32",
    "relu_f16",
    "relu_f32",
    "repeat_pitch",
    "repeat_row",
    "rotate_f32",
    "row_blocks",
    "row_map",
    "row_reduce",
    "rows",
    "rows_from_tiles",
    "rsqrt_f32",
    "scale_offset_f32",
    "select_f32",
    "sgn_f32",
    "sigmoid_f32",
    "silu_f32",
    "sincos_f32",
    "softplus_f32",
    "splat_f16",
    "splat_f32",
    "splat_lane_f32",
    "split",
    "sqrt_f32",
    "step_f16",
    "step_f32",
    "store_all",
    "store_lane",
    "sub_f16",
    "sub_f32",
    "tanh_f32",
    "tile_pair_from_f32",
    "tile_pair_max_f16",
    "tile_pairs_from_i8",
    "tile_scales",
    "tiles_from_rows",
    "to_qf32",
    "transpose_words_32",
    "truncate_f32",
    "w8a8_emit_scales_and_bias",
    "w8a8_quantize_act_quad",
    "w8a8_rescale_weight_range",
    "w8a8_rescale_weight_superblock",
    "w8a8_rows_from_tiles",
    "wrap_runs",
    "zero",
]
