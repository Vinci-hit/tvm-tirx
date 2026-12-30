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
"""Static pre-quantized W8A8 2-D convolution (3x3, stride=1, pad=1) via Inline HMX IR.

Roofline-oriented zero-halo pipeline pairing:

1. **Zero-duplicate-halo disjoint X streaming**: every input row is read from
   DDR and horizontally shifted by HVX (``3x V_valign_VVR``) **exactly once**
   (zero boundary halo re-reads or re-shifts across strips).
2. **Two VTCM shift-buffer modes**:
   * ``full_shift=True``: lays out ``x_shift`` as ``(w64, row + 1, kw, cin)`` so
     the 3 vertical rows ``(kh = 0, 1, 2)`` are contiguous in VTCM, enabling a
     single contiguous ``3 * nk_row`` HMX deep-load chain with zero ``kh`` loop.
   * ``full_shift=False``: uses a power-of-two rolling ring ``h_ring >= 2*hs + 2``
     plus one pre-filled constant pad row for large feature maps (e.g.
     ``128x128x256->256``) while keeping 0% halo duplication.
3. **1-worker zero-barrier default + split-weight prologue overlap**: runs on
   ``workers=1`` by default (eliminating cross-worker launch and barrier
   overhead while HVX shift stays hidden behind HMX/DMA), and splits the
   initial weight load in half on strip 0 when ``C_out >= 128`` so HMX starts
   before the second half of weights finishes loading.

Input ``X`` and output ``Y`` share the exact same depth-32 row-tiled DDR layout
``(H, (W // 64) * (C // 32) * 2048)`` ``uint8`` so consecutive Conv2d layers
chain with zero layout transpose or re-quantization.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import dataclasses

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx import tirx
from tvm_tirx.backend.hexagon.kernels import static_w8a8
from tvm_tirx.backend.hexagon.lite import idioms as hi
from tvm_tirx.ir import IntImm, prim

U8 = "uint8"
I8 = "int8"

W8A8_ROW_TILE = static_w8a8.W8A8_ROW_TILE  # 64 pixels per horizontal tile
W8A8_COL_TILE = static_w8a8.W8A8_COL_TILE  # 32 channels per tile
W8A8_ACT_TILE_BYTES = static_w8a8.W8A8_ACT_TILE_BYTES  # 2048
W8A8_WT_TILE_BYTES = static_w8a8.W8A8_WT_TILE_BYTES  # 1024
W8A8_BIAS_BANK_BYTES = static_w8a8.W8A8_BIAS_BANK_BYTES  # 256
HMX_DEEP_LOAD_CAP = static_w8a8.HMX_DEEP_LOAD_CAP  # 32
MAX_UDMA_BYTES = static_w8a8.MAX_UDMA_BYTES  # 65535

_CONV_FULL_STRIP_CHOICES = (8, 4, 16, 2, 1)
_CONV_RING_STRIP_CHOICES = (4, 8, 2, 16, 1)


def _i32(val: int) -> IntImm:
    return IntImm("int32", val)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


@dataclasses.dataclass(frozen=True)
class Conv2dW8A8Layout:
    """VTCM strip-streaming layout for :func:`make_conv2d_3x3_kernel`."""

    #: Output rows computed per strip.
    h_strip: int
    #: Number of strips covering height ``H``.
    n_strips: int
    #: Double-buffer depth for ``x_raw`` and ``y_out`` (2).
    depth: int
    #: Total shared VTCM bytes.
    vtcm: int
    #: Whether all ``H + 2`` shifted rows stay resident in VTCM (enables contiguous 3*nk_row dot).
    full_shift: bool = True
    #: Rolling ring height (power of 2 >= 2*h_strip + 2) when ``full_shift=False``, else ``H + 2``.
    h_ring: int = 0


def _conv2d_3x3_vtcm(
    h: int,
    w: int,
    c_in: int,
    c_out: int,
    h_strip: int,
    depth: int,
    *,
    full_shift: bool,
) -> tuple[int, int]:
    n_w64 = w // W8A8_ROW_TILE
    n_cin = c_in // W8A8_COL_TILE
    n_cout = c_out // W8A8_COL_TILE
    nk_row = 3 * n_cin
    x_row_bytes = n_w64 * n_cin * W8A8_ACT_TILE_BYTES
    y_row_bytes = n_w64 * n_cout * W8A8_ACT_TILE_BYTES
    act_b = W8A8_ACT_TILE_BYTES
    x_raw_rows = h if h_strip == h else h_strip + 1
    if full_shift:
        h_ring = h + 2
        shift_tiles = n_w64 * (h + 2) * nk_row
    else:
        h_ring = _next_pow2(2 * h_strip + 2)
        shift_tiles = (h_ring + 1) * n_w64 * nk_row
    vtcm = (
        hxl.vtcm_bytes((n_cout * 3 * nk_row, W8A8_WT_TILE_BYTES), I8, align=2048)
        + hxl.vtcm_bytes((x_raw_rows, x_row_bytes), U8, stages=depth, align=2048)
        + hxl.vtcm_bytes((shift_tiles, act_b), U8, align=2048)
        + hxl.vtcm_bytes((h_strip, y_row_bytes), U8, stages=depth, align=2048)
        + hxl.vtcm_bytes((n_cout, W8A8_BIAS_BANK_BYTES), U8, align=256)
    )
    return vtcm, h_ring


def conv2d_3x3_layout(
    h: int,
    w: int,
    c_in: int,
    c_out: int,
    *,
    h_strip: int | None = None,
    depth: int = 2,
    full_shift: bool | None = None,
    budget: int | None = None,
) -> Conv2dW8A8Layout:
    """Plan a zero-halo VTCM strip layout for static W8A8 Conv2d 3x3 (stride=1, pad=1)."""
    if h <= 0:
        raise ValueError(f"h={h} must be positive")
    if w <= 0 or w % W8A8_ROW_TILE:
        raise ValueError(f"w={w} must be a positive multiple of {W8A8_ROW_TILE}")
    if c_in <= 0 or c_in % W8A8_COL_TILE:
        raise ValueError(f"c_in={c_in} must be a positive multiple of {W8A8_COL_TILE}")
    if c_out <= 0 or c_out % (2 * W8A8_COL_TILE):
        raise ValueError(f"c_out={c_out} must be a positive multiple of {2 * W8A8_COL_TILE}")
    if depth < 2:
        raise ValueError(f"depth={depth} must be >= 2")

    n_w64 = w // W8A8_ROW_TILE
    n_cin = c_in // W8A8_COL_TILE
    n_cout = c_out // W8A8_COL_TILE
    x_row_bytes = n_w64 * n_cin * W8A8_ACT_TILE_BYTES
    y_row_bytes = n_w64 * n_cout * W8A8_ACT_TILE_BYTES
    if x_row_bytes > MAX_UDMA_BYTES:
        raise ValueError(f"X row bytes {x_row_bytes} exceed UDMA limit {MAX_UDMA_BYTES}")
    if y_row_bytes > MAX_UDMA_BYTES:
        raise ValueError(f"Y row bytes {y_row_bytes} exceed UDMA limit {MAX_UDMA_BYTES}")
    if n_cout * 9 * n_cin > MAX_UDMA_BYTES:
        raise ValueError(f"weight tile rows {n_cout * 9 * n_cin} exceed UDMA limit")

    budget = hxl.vtcm_budget() if budget is None else budget
    modes = [full_shift] if full_shift is not None else [True, False]

    if h_strip is not None:
        if h_strip <= 0 or h % h_strip:
            raise ValueError(f"h_strip={h_strip} must evenly divide h={h}")
        for fs in modes:
            vtcm, h_ring = _conv2d_3x3_vtcm(h, w, c_in, c_out, h_strip, depth, full_shift=fs)
            if vtcm <= budget:
                return Conv2dW8A8Layout(
                    h_strip=h_strip,
                    n_strips=h // h_strip,
                    depth=depth,
                    vtcm=vtcm,
                    full_shift=fs,
                    h_ring=h_ring,
                )
        raise ValueError(f"h_strip={h_strip} exceeds VTCM budget {budget} B")

    for fs in modes:
        choices = _CONV_FULL_STRIP_CHOICES if fs else _CONV_RING_STRIP_CHOICES
        feasible = []
        for hs in choices:
            if hs <= h and h % hs == 0:
                vtcm, h_ring = _conv2d_3x3_vtcm(h, w, c_in, c_out, hs, depth, full_shift=fs)
                if vtcm <= budget:
                    feasible.append((hs, vtcm, h_ring))
        if not feasible:
            continue
        for min_strips in (8, 4, 2, 1):
            for hs, vtcm, h_ring in feasible:
                if h // hs >= min_strips:
                    return Conv2dW8A8Layout(
                        h_strip=hs,
                        n_strips=h // hs,
                        depth=depth,
                        vtcm=vtcm,
                        full_shift=fs,
                        h_ring=h_ring,
                    )

    raise ValueError(f"conv2d_3x3 ({h}, {w}, {c_in}, {c_out}) cannot fit VTCM {budget} B")


def _emit_dot_w8a8_64c_offset(act, act_row_base, wt, wt_row_base, nk: int) -> None:
    """Emit 32-tile-capped ``dot_w8a8_64c`` packets starting at arbitrary row offsets."""
    full_32, rem_32 = divmod(nk, HMX_DEEP_LOAD_CAP)
    if full_32 == 1:
        hxl.hmx.dot_w8a8_64c(act.ptr(act_row_base, 0), wt.ptr(wt_row_base, 0), 32)
    elif full_32 > 1:
        with hxl.serial(full_32) as kd:
            hxl.hmx.dot_w8a8_64c(
                act.ptr(act_row_base + kd * 32, 0),
                wt.ptr(wt_row_base + kd * 64, 0),
                32,
            )
    if rem_32 > 0:
        k0 = full_32 * 32
        hxl.hmx.dot_w8a8_64c(
            act.ptr(act_row_base + k0, 0),
            wt.ptr(wt_row_base + k0 * 2, 0),
            rem_32,
        )


def make_conv2d_3x3_kernel(
    h: int,
    w: int,
    c_in: int,
    c_out: int,
    *,
    pad_val: int = 0,
    h_strip: int | None = None,
    workers: int = 1,
    depth: int = 2,
    full_shift: bool | None = None,
    budget: int | None = None,
):
    """Static pre-quantized W8A8 Conv2d 3x3 (stride=1, pad=1) using HVX shift + Inline HMX IR.

    Tensor ABI:

    * ``X``: ``(H, (W // 64) * (C_in // 32) * 2048)`` ``uint8`` (see :func:`pack_act_nhwc_to_hmx`)
    * ``W``: ``((C_out // 32) * 9 * (C_in // 32), 1024)`` ``int8`` (see :func:`pack_wt_conv3x3`)
    * ``B``: ``(C_out // 32, 256)`` ``uint8`` (see :func:`static_w8a8.pack_bias_w8a8`)
    * ``Y``: ``(H, (W // 64) * (C_out // 32) * 2048)`` ``uint8`` (same layout as ``X``)
    """
    if not 0 <= pad_val <= 255:
        raise ValueError(f"pad_val={pad_val} must be in [0, 255]")
    plan = conv2d_3x3_layout(
        h,
        w,
        c_in,
        c_out,
        h_strip=h_strip,
        depth=depth,
        full_shift=full_shift,
        budget=budget,
    )
    hs = plan.h_strip
    n_strips = plan.n_strips
    use_full = plan.full_shift
    h_ring = plan.h_ring
    n_w64 = w // W8A8_ROW_TILE
    n_cin = c_in // W8A8_COL_TILE
    n_cout = c_out // W8A8_COL_TILE
    n_cout_pairs = n_cout // 2
    nk_row = 3 * n_cin
    act_b = W8A8_ACT_TILE_BYTES
    wt_b = W8A8_WT_TILE_BYTES
    bias_b = W8A8_BIAS_BANK_BYTES
    x_row_b = n_w64 * n_cin * act_b
    y_row_b = n_w64 * n_cout * act_b
    wt_rows = n_cout * 3 * nk_row
    x_raw_rows = h if n_strips == 1 else hs + 1
    shift_tiles = n_w64 * (h + 2) * nk_row if use_full else (h_ring + 1) * n_w64 * nk_row
    tiles_per_row = n_w64 * n_cin
    split_wt = n_strips >= 2 and n_cout_pairs >= 2
    p_mid = n_cout_pairs // 2
    wt_mid = p_mid * 3 * nk_row * 2

    H = hxl.hvx
    c_p = hxl.hmx.cvt_ctrl(0, frac_only=0, sat_mode=0, retain_acc=0)
    c_s = hxl.hmx.cvt_ctrl(2, frac_only=0, sat_mode=0, retain_acc=0)

    def make_pad_vec():
        return H.V_vzero() if pad_val == 0 else H.Vb_vsplat_R(pad_val)

    @hxl.kernel()
    def conv2d_3x3_w8a8(
        X: hxl.Tensor((h, x_row_b), U8),
        W: hxl.Tensor((wt_rows, wt_b), I8),
        B: hxl.Tensor((n_cout, bias_b), U8),
        Y: hxl.Tensor((h, y_row_b), U8),
    ):
        wt = hxl.vtcm((wt_rows, wt_b), I8, align=2048, name="wt")
        x_slots = hxl.vtcm((x_raw_rows, x_row_b), U8, stages=depth, align=2048, name="x_raw")
        x_shift = hxl.vtcm((shift_tiles, act_b), U8, align=2048, name="x_shift")
        y_slots = hxl.vtcm((hs, y_row_b), U8, stages=depth, align=2048, name="y_out")
        bias = hxl.vtcm((n_cout, bias_b), U8, align=256, name="bias")
        hxl.device_entry(workers=workers)

        def fill_pad_rows():
            pad_tiles = (2 if use_full else 1) * n_w64 * nk_row
            with hxl.parallel(pad_tiles, outline=True) as task:
                pad_v = hi.let(make_pad_vec(), name="padv")
                if use_full:
                    half = n_w64 * nk_row
                    is_bot = task // half
                    rem = task % half
                    w64 = rem // nk_row if n_w64 > 1 else 0
                    k_idx = rem % nk_row if n_w64 > 1 else rem
                    row_idx = prim.if_then_else(is_bot == 0, _i32(0), _i32(h + 1))
                    dst = (w64 * (h + 2) + row_idx) * nk_row + k_idx
                else:
                    w64 = task // nk_row if n_w64 > 1 else 0
                    k_idx = task % nk_row if n_w64 > 1 else task
                    dst = (h_ring * n_w64 + w64) * nk_row + k_idx
                with hxl.serial(16, unroll=False, pipeline=False) as vi:
                    x_shift.vstore(dst, vi * 128, pad_v)

        def shift_valid_rows(x_raw, start_g, n_rows):
            with hxl.parallel(n_rows * tiles_per_row, outline=True) as task:
                lr = task // tiles_per_row
                rem = task % tiles_per_row
                w64 = rem // n_cin if n_w64 > 1 else 0
                ct = rem % n_cin if n_w64 > 1 else rem
                g = start_g + lr
                if use_full:
                    dst0 = (w64 * (h + 2) + g + 1) * nk_row + ct
                else:
                    dst0 = ((g % h_ring) * n_w64 + w64) * nk_row + ct
                dst1 = dst0 + n_cin
                dst2 = dst0 + 2 * n_cin
                src_off = (w64 * n_cin + ct) * act_b
                v_prev = hxl.local((128,), U8, name="vp")
                v_cur = hxl.local((128,), U8, name="vc")
                if n_w64 == 1:
                    v_left_v = hi.let(make_pad_vec(), name="vleft")
                    v_right_v = v_left_v
                else:
                    v_left_loc = hxl.local((128,), U8, name="vl")
                    v_right_loc = hxl.local((128,), U8, name="vr")
                    with hxl.if_(w64 > 0):
                        with hxl.then_():
                            left_off = ((w64 - 1) * n_cin + ct) * act_b + 15 * 128
                            v_left_loc.vstore(0, x_raw.vload(lr, left_off))
                        with hxl.else_():
                            v_left_loc.vstore(0, make_pad_vec())
                    with hxl.if_(w64 < n_w64 - 1):
                        with hxl.then_():
                            right_off = ((w64 + 1) * n_cin + ct) * act_b
                            v_right_loc.vstore(0, x_raw.vload(lr, right_off))
                        with hxl.else_():
                            v_right_loc.vstore(0, make_pad_vec())
                    v_left_v = v_left_loc.vload(0)
                    v_right_v = v_right_loc.vload(0)
                v0 = hi.let(x_raw.vload(lr, src_off), name="v0")
                v1 = hi.let(x_raw.vload(lr, src_off + 128), name="v1")
                x_shift.vstore(dst0, 0, H.V_valign_VVR(v0, v_left_v, 96))
                x_shift.vstore(dst1, 0, v0)
                x_shift.vstore(dst2, 0, H.V_valign_VVR(v1, v0, 32))
                v_prev.vstore(0, v0)
                v_cur.vstore(0, v1)
                with hxl.serial(14, unroll=False, pipeline=False) as vi:
                    vp = hi.let(v_prev.vload(0))
                    vc = hi.let(v_cur.vload(0))
                    vn = hi.let(x_raw.vload(lr, src_off + (vi + 2) * 128))
                    off = (vi + 1) * 128
                    x_shift.vstore(dst0, off, H.V_valign_VVR(vc, vp, 96))
                    x_shift.vstore(dst1, off, vc)
                    x_shift.vstore(dst2, off, H.V_valign_VVR(vn, vc, 32))
                    v_prev.vstore(0, vc)
                    v_cur.vstore(0, vn)
                vp_end = hi.let(v_prev.vload(0))
                vc_end = hi.let(v_cur.vload(0))
                x_shift.vstore(dst0, 15 * 128, H.V_valign_VVR(vc_end, vp_end, 96))
                x_shift.vstore(dst1, 15 * 128, vc_end)
                x_shift.vstore(dst2, 15 * 128, H.V_valign_VVR(v_right_v, vc_end, 32))

        def push_hmx(strip_idx, out, p_lo: int, p_hi: int):
            p_cnt = p_hi - p_lo
            with hxl.hmx_task():
                with hxl.serial(p_cnt) as dp:
                    p = p_lo + dp
                    j = p * 2
                    hxl.hmx.bias_i8(bias.ptr(j + 0, 0), 0)
                    hxl.hmx.bias_i8(bias.ptr(j + 1, 0), 2)
                    with hxl.serial(hs) as hr:
                        if n_w64 == 1:
                            hxl.hmx.clear_i8()
                            if use_full:
                                _emit_dot_w8a8_64c_offset(
                                    x_shift,
                                    (strip_idx * hs + hr) * nk_row,
                                    wt,
                                    p * 3 * nk_row * 2,
                                    3 * nk_row,
                                )
                            else:
                                with hxl.serial(3) as kh:
                                    g_in = strip_idx * hs + hr + kh - 1
                                    slot = prim.if_then_else(
                                        tirx.And(g_in >= 0, g_in < h),
                                        g_in % h_ring,
                                        _i32(h_ring),
                                    )
                                    _emit_dot_w8a8_64c_offset(
                                        x_shift,
                                        slot * nk_row,
                                        wt,
                                        (p * 3 + kh) * nk_row * 2,
                                        nk_row,
                                    )
                            out_off = j * act_b
                            hxl.hmx.cvt_store_u8(out.ptr(hr, out_off), c_p)
                            hxl.hmx.cvt_store_u8(out.ptr(hr, out_off + act_b), c_s)
                        else:
                            with hxl.serial(n_w64) as w64:
                                hxl.hmx.clear_i8()
                                if use_full:
                                    _emit_dot_w8a8_64c_offset(
                                        x_shift,
                                        (w64 * (h + 2) + strip_idx * hs + hr) * nk_row,
                                        wt,
                                        p * 3 * nk_row * 2,
                                        3 * nk_row,
                                    )
                                else:
                                    with hxl.serial(3) as kh:
                                        g_in = strip_idx * hs + hr + kh - 1
                                        slot = prim.if_then_else(
                                            tirx.And(g_in >= 0, g_in < h),
                                            g_in % h_ring,
                                            _i32(h_ring),
                                        )
                                        _emit_dot_w8a8_64c_offset(
                                            x_shift,
                                            (slot * n_w64 + w64) * nk_row,
                                            wt,
                                            (p * 3 + kh) * nk_row * 2,
                                            nk_row,
                                        )
                                out_off = (w64 * n_cout + j) * act_b
                                hxl.hmx.cvt_store_u8(out.ptr(hr, out_off), c_p)
                                hxl.hmx.cvt_store_u8(out.ptr(hr, out_off + act_b), c_s)

        if n_strips == 1:
            with hxl.leader():
                hxl.dma(hxl.rows(x_slots[0], 0, h), hxl.rows(X, 0, h))
                hxl.dma(hxl.rows(bias, 0, n_cout), hxl.rows(B, 0, n_cout))
                hxl.dma(hxl.rows(wt, 0, wt_rows), hxl.rows(W, 0, wt_rows))
                hxl.hexagon.dma_pop()  # x_slots[0]
            hxl.barrier()
            fill_pad_rows()
            shift_valid_rows(x_slots[0], 0, h)
            hxl.barrier()
            with hxl.leader():
                hxl.hexagon.dma_pop()  # bias
                hxl.hexagon.dma_pop()  # wt
                push_hmx(0, y_slots[0], 0, n_cout_pairs)
                hxl.hmx_pop()
                hxl.dma(hxl.rows(Y, 0, h), hxl.rows(y_slots[0], 0, h))
                hxl.hexagon.dma_flush()
            hxl.barrier()
        else:
            s1_rows = hs if n_strips > 2 else hs - 1
            s1_r0 = hs + 1 if s1_rows > 0 else 0
            with hxl.leader():
                hxl.dma(hxl.rows(x_slots[0], 0, hs + 1), hxl.rows(X, 0, hs + 1))
                hxl.dma(hxl.rows(bias, 0, n_cout), hxl.rows(B, 0, n_cout))
                if split_wt:
                    hxl.dma(hxl.rows(wt, 0, wt_mid), hxl.rows(W, 0, wt_mid))
                    hxl.dma(
                        hxl.rows(wt, wt_mid, wt_rows - wt_mid),
                        hxl.rows(W, wt_mid, wt_rows - wt_mid),
                    )
                else:
                    hxl.dma(hxl.rows(wt, 0, wt_rows), hxl.rows(W, 0, wt_rows))
                hxl.dma(hxl.rows(x_slots[1], 0, s1_rows), hxl.rows(X, s1_r0, s1_rows))
                hxl.hexagon.dma_pop()  # x_slots[0]
            hxl.barrier()
            fill_pad_rows()
            shift_valid_rows(x_slots[0], 0, hs + 1)
            hxl.barrier()
            with hxl.leader():
                hxl.hexagon.dma_pop()  # bias
                if split_wt:
                    hxl.hexagon.dma_pop()  # wt_lo
                    push_hmx(0, y_slots[0], 0, p_mid)
                    hxl.hexagon.dma_pop()  # wt_hi
                    push_hmx(0, y_slots[0], p_mid, n_cout_pairs)
                else:
                    hxl.hexagon.dma_pop()  # wt
                    push_hmx(0, y_slots[0], 0, n_cout_pairs)
                hxl.hexagon.dma_pop()  # x_slots[1]
            hxl.barrier()

            with hxl.serial(n_strips - 1) as it:
                t = it + 1
                cur_rows = (
                    _i32(hs - 1)
                    if n_strips == 2
                    else prim.if_then_else(t < n_strips - 1, _i32(hs), _i32(hs - 1))
                )
                shift_valid_rows(x_slots[t % 2], t * hs + 1, cur_rows)
                hxl.barrier()
                with hxl.leader():
                    hxl.hmx_pop()
                    if split_wt:
                        with hxl.if_(t == 1):
                            with hxl.then_():
                                hxl.hmx_pop()
                    if n_strips >= 3:
                        with hxl.if_(t >= 2):
                            with hxl.then_():
                                hxl.hexagon.dma_pop()  # store_y(t - 2)
                    push_hmx(t, y_slots[t % 2], 0, n_cout_pairs)
                    if n_strips >= 3:
                        with hxl.if_(t + 1 < n_strips):
                            with hxl.then_():
                                nxt_rows = prim.if_then_else(
                                    t + 1 < n_strips - 1,
                                    _i32(hs),
                                    _i32(hs - 1),
                                )
                                nxt_r0 = prim.if_then_else(nxt_rows > 0, (t + 1) * hs + 1, _i32(0))
                                hxl.dma(
                                    hxl.rows(x_slots[(t + 1) % 2], 0, nxt_rows),
                                    hxl.rows(X, nxt_r0, nxt_rows),
                                )
                    hxl.dma(
                        hxl.rows(Y, (t - 1) * hs, hs),
                        hxl.rows(y_slots[(t - 1) % 2], 0, hs),
                    )
                    if n_strips >= 3:
                        with hxl.if_(t + 1 < n_strips):
                            with hxl.then_():
                                hxl.hexagon.dma_pop()  # load_x(t + 1)
                hxl.barrier()

            last_s = n_strips - 1
            with hxl.leader():
                hxl.hmx_pop()
                hxl.dma(hxl.rows(Y, last_s * hs, hs), hxl.rows(y_slots[last_s % 2], 0, hs))
                hxl.hexagon.dma_flush()
            hxl.barrier()

    return conv2d_3x3_w8a8


def pack_act_nhwc_to_hmx(x_nhwc: np.ndarray) -> np.ndarray:
    """Pack ``NHWC`` ``(H, W, C)`` ``uint8`` into ``(H, (W // 64) * (C // 32) * 2048)``."""
    x = np.asarray(x_nhwc, dtype=np.uint8)
    h, w, c = x.shape
    if w % W8A8_ROW_TILE or c % W8A8_COL_TILE:
        raise ValueError(f"NHWC shape {x.shape} requires W % 64 == 0 and C % 32 == 0")
    n_w64, n_c = w // W8A8_ROW_TILE, c // W8A8_COL_TILE
    return np.ascontiguousarray(
        x.reshape(h, n_w64, W8A8_ROW_TILE, n_c, W8A8_COL_TILE)
        .transpose(0, 1, 3, 2, 4)
        .reshape(h, n_w64 * n_c * W8A8_ACT_TILE_BYTES)
    )


def unpack_act_hmx_to_nhwc(x_tiled: np.ndarray, h: int, w: int, c: int) -> np.ndarray:
    """Inverse of :func:`pack_act_nhwc_to_hmx`: restore row-tiled ``uint8`` to ``(H, W, C)``."""
    n_w64, n_c = w // W8A8_ROW_TILE, c // W8A8_COL_TILE
    x = np.asarray(x_tiled, dtype=np.uint8)
    x = x.reshape(h, n_w64, n_c, W8A8_ROW_TILE, W8A8_COL_TILE)
    return np.ascontiguousarray(x.transpose(0, 1, 3, 2, 4).reshape(h, w, c))


def pack_wt_conv3x3(w_khkw_ci_co: np.ndarray) -> np.ndarray:
    """Pack ``(3, 3, C_in, C_out)`` ``int8`` weights into paired 64-col HMX layout."""
    w = np.asarray(w_khkw_ci_co, dtype=np.int8)
    if w.ndim != 4 or w.shape[:2] != (3, 3):
        raise ValueError(f"expected weight shape (3, 3, C_in, C_out), got {w.shape}")
    _, _, c_in, c_out = w.shape
    return static_w8a8.pack_wt_w8a8(w.reshape(9 * c_in, c_out))


def reference_conv2d_3x3_w8a8(
    x_nhwc: np.ndarray,
    w_khkw_ci_co: np.ndarray,
    shifts: np.ndarray,
    biases: np.ndarray,
    *,
    pad_val: int = 0,
) -> np.ndarray:
    """Independent ``int64`` reference for static W8A8 Conv2d 3x3 (stride=1, pad=1)."""
    x = np.asarray(x_nhwc, dtype=np.uint8)
    w = np.asarray(w_khkw_ci_co, dtype=np.int8)
    h, width, _ = x.shape
    c_out = w.shape[3]
    x_pad = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=pad_val)
    acc = np.zeros((h, width, c_out), dtype=np.int64)
    for kh in range(3):
        for kw in range(3):
            patch = x_pad[kh : kh + h, kw : kw + width, :].astype(np.int64)
            acc += patch @ w[kh, kw].astype(np.int64)
    sh = np.asarray(shifts, dtype=np.int64)[None, None, :]
    bi = np.asarray(biases, dtype=np.int64)[None, None, :]
    return np.clip((acc + bi) >> sh, 0, 255).astype(np.uint8)


#: Representative drone perception / vision backbone Conv2d 3x3 shapes (H, W, C_in, C_out).
SM8750_CONV2D_3X3_SHAPES: tuple[tuple[int, int, int, int], ...] = (
    (64, 64, 128, 128),
    (64, 64, 256, 256),
    (128, 128, 64, 64),
    (128, 128, 128, 128),
    (128, 128, 256, 256),
)


def make_sm8750_conv2d_benchmark_kernels() -> dict[str, hxl.Kernel]:
    """Build the 5-kernel SM8750 static W8A8 Conv2d 3x3 benchmark suite."""
    kernels: dict[str, hxl.Kernel] = {}
    for h, w, c_in, c_out in SM8750_CONV2D_3X3_SHAPES:
        name = f"tirx_conv2d_3x3_{h}x{w}x{c_in}_{c_out}"
        kernels[name] = make_conv2d_3x3_kernel(h, w, c_in, c_out)
    return kernels


__all__ = [
    "SM8750_CONV2D_3X3_SHAPES",
    "Conv2dW8A8Layout",
    "conv2d_3x3_layout",
    "make_conv2d_3x3_kernel",
    "make_sm8750_conv2d_benchmark_kernels",
    "pack_act_nhwc_to_hmx",
    "pack_wt_conv3x3",
    "reference_conv2d_3x3_w8a8",
    "unpack_act_hmx_to_nhwc",
]
