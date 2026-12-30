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
"""Drone perception and obstacle-avoidance HVX operators for Hexagon SM8750.

Covers three key end-side vision/geometry operator families beyond standard
dense matrix multiplication:

1. **Static W8A8 DepthwiseConv2d 3x3** (:func:`make_depthwise_3x3_kernel`):
   6-worker zero-barrier private-ring HVX kernel using ``Wh_vmpy_VubVb`` +
   ``Ww_vunpack_Vh`` exact ``int32`` accumulation and zero-shuffle
   ``Vh_vpack_VwVw_sat`` + ``Vub_vsat_VhVh`` narrowing.
2. **2-D Bilinear GridSample** (:func:`make_grid_sample_2d_kernel`):
   irregular spatial sampling (BEV projection, stereo rectification, optical
   flow warp) using 6-worker VTCM ``vgather`` + ``scatter_release`` and pure
   IEEE ``f32`` bilinear interpolation.
3. **Stereo Matching CostVolume / Correlation** (:func:`make_stereo_cost_volume_kernel`):
   fused disparity correlation volume ``Cost[h, d, x] = sum_c L[h, x, c] * R[h, x-d, c]``
   using 6-worker 4-accumulator ``Vw_vrmpyacc_VwVbVb`` (128 INT8 MACs/instruction/worker)
   and padded VTCM aligned sliding ``V_valign_VVR`` disparity shifts,
   eliminating ``D``-times DDR amplification of unfused graphs.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx import tirx
from tvm_tirx.backend.hexagon.lite import idioms as hi
from tvm_tirx.ir import IntImm, prim

U8 = "uint8"
I8 = "int8"
I32 = "int32"
F32 = "float32"

HVX_BYTES = 128
F32_LANES = 32
MAX_UDMA_BYTES = 65535


def _i32(val: int) -> IntImm:
    return IntImm("int32", val)


# ---------------------------------------------------------------------------
# 1. Static W8A8 DepthwiseConv2d 3x3 (stride=1, pad=1, NHWC, C % 128 == 0)
# ---------------------------------------------------------------------------


def pack_dw_bias_shift(shifts: np.ndarray, biases: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack per-channel ``(C,)`` ``int32`` shifts/biases to ``Wh_vmpy`` + ``Ww_vunpack`` order.

    For each 128-channel block, returns 4 vectors of 32 ``int32`` matching
    ``(even_lo, even_hi, odd_lo, odd_hi)`` = ``([0,2..62], [64..126], [1,3..63], [65..127])``.
    """
    sh = np.asarray(shifts, dtype=np.int32).reshape(-1)
    bi = np.asarray(biases, dtype=np.int32).reshape(-1)
    if sh.shape != bi.shape or sh.size % HVX_BYTES:
        raise ValueError(f"shifts {sh.shape} and biases {bi.shape} must match and divide by 128")
    n_cvec = sh.size // HVX_BYTES
    sh_p = np.empty((n_cvec * 4, F32_LANES), dtype=np.int32)
    bi_p = np.empty((n_cvec * 4, F32_LANES), dtype=np.int32)
    for cv in range(n_cvec):
        s = sh[cv * HVX_BYTES : (cv + 1) * HVX_BYTES]
        b = bi[cv * HVX_BYTES : (cv + 1) * HVX_BYTES]
        even_s, odd_s = s[0::2], s[1::2]
        even_b, odd_b = b[0::2], b[1::2]
        sh_p[cv * 4 + 0] = even_s[:32]
        sh_p[cv * 4 + 1] = even_s[32:]
        sh_p[cv * 4 + 2] = odd_s[:32]
        sh_p[cv * 4 + 3] = odd_s[32:]
        bi_p[cv * 4 + 0] = even_b[:32]
        bi_p[cv * 4 + 1] = even_b[32:]
        bi_p[cv * 4 + 2] = odd_b[:32]
        bi_p[cv * 4 + 3] = odd_b[32:]
    return np.ascontiguousarray(sh_p), np.ascontiguousarray(bi_p)


def reference_depthwise_3x3_w8a8(
    x_nhwc: np.ndarray,
    w_9c: np.ndarray,
    shifts: np.ndarray,
    biases: np.ndarray,
    *,
    pad_val: int = 0,
) -> np.ndarray:
    """Independent ``int64`` reference for static W8A8 DepthwiseConv2d 3x3 (pad=1)."""
    x = np.asarray(x_nhwc, dtype=np.uint8)
    w = np.asarray(w_9c, dtype=np.int8).reshape(3, 3, -1)
    h, width, channels = x.shape
    x_pad = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=pad_val)
    acc = np.zeros((h, width, channels), dtype=np.int64)
    for kh in range(3):
        for kw in range(3):
            xv = x_pad[kh : kh + h, kw : kw + width, :].astype(np.int64)
            wv = w[kh, kw].astype(np.int64)[None, None, :]
            acc += xv * wv
    sh = np.asarray(shifts, dtype=np.int64)[None, None, :]
    bi = np.asarray(biases, dtype=np.int64)[None, None, :]
    return np.clip((acc + bi) >> sh, 0, 255).astype(np.uint8)


def make_depthwise_3x3_kernel(
    h: int,
    w: int,
    c: int,
    *,
    pad_val: int = 0,
    h_block: int = 4,
    workers: int = 6,
):
    """Static W8A8 DepthwiseConv2d 3x3 (stride=1, pad=1, NHWC) on 6 HVX workers.

    Tensor ABI:

    * ``X``: ``(H, W * C)`` ``uint8`` (standard row-major ``NHWC`` flattened across ``W, C``)
    * ``W``: ``(9, C)`` ``int8`` (tap order ``kh * 3 + kw``)
    * ``Sh``: ``(4 * (C // 128), 32)`` ``int32`` (see :func:`pack_dw_bias_shift`)
    * ``B``: ``(4 * (C // 128), 32)`` ``int32`` (see :func:`pack_dw_bias_shift`)
    * ``Y``: ``(H, W * C)`` ``uint8``
    """
    if h <= 0 or w < 2 or c <= 0 or c % HVX_BYTES:
        raise ValueError(f"invalid depthwise shape ({h}, {w}, {c}); need w >= 2 and c % 128 == 0")
    if h_block <= 0 or h % h_block:
        raise ValueError(f"h_block={h_block} must evenly divide h={h}")
    if not 0 <= pad_val <= 255:
        raise ValueError(f"pad_val={pad_val} must be in [0, 255]")
    row_bytes = w * c
    if row_bytes > MAX_UDMA_BYTES:
        raise ValueError(f"row bytes {row_bytes} exceed UDMA limit {MAX_UDMA_BYTES}")

    n_cvec = c // HVX_BYTES
    n_strips = h // h_block
    H = hxl.hvx

    def make_pad_vec():
        return H.V_vzero() if pad_val == 0 else H.Vb_vsplat_R(pad_val)

    @hxl.kernel()
    def dwconv_3x3_w8a8(
        X: hxl.Tensor((h, row_bytes), U8),
        W: hxl.Tensor((9, c), I8),
        Sh: hxl.Tensor((n_cvec * 4, F32_LANES), I32),
        B: hxl.Tensor((n_cvec * 4, F32_LANES), I32),
        Y: hxl.Tensor((h, row_bytes), U8),
    ):
        wt_v = hxl.vtcm((9, c), I8, align=128, name="wt")
        sh_v = hxl.vtcm((n_cvec * 4, F32_LANES), I32, align=128, name="sh")
        bi_v = hxl.vtcm((n_cvec * 4, F32_LANES), I32, align=128, name="bi")
        hxl.device_entry(workers=workers)

        with hxl.leader():
            hi.copy(hxl.rows(wt_v, 0, 9), hxl.rows(W, 0, 9))
            hi.copy(hxl.rows(sh_v, 0, n_cvec * 4), hxl.rows(Sh, 0, n_cvec * 4))
            hi.copy(hxl.rows(bi_v, 0, n_cvec * 4), hxl.rows(B, 0, n_cvec * 4))
        hxl.barrier()

        x_slots = hxl.vtcm((h_block + 2, row_bytes), U8, stages=2, align=128, name="x_in")
        y_slots = hxl.vtcm((h_block, row_bytes), U8, stages=2, align=128, name="y_out")
        s_begin, s_count = hi.split(n_strips)

        def load_x(t):
            s = s_begin + t
            if isinstance(s, int):
                r0 = max(0, s * h_block - 1)
                r1 = min(h, (s + 1) * h_block + 1)
                return hxl.rows(X, r0, r1 - r0)
            has_top = prim.if_then_else(s > 0, _i32(1), _i32(0))
            has_bot = prim.if_then_else(s < n_strips - 1, _i32(1), _i32(0))
            r0 = s * h_block - has_top
            return hxl.rows(X, r0, h_block + has_top + has_bot)

        def store_y(t):
            return hxl.rows(Y, (s_begin + t) * h_block, h_block)

        def emit_tap(ae0, ae1, ao0, ao1, x_vec, tap_idx: int, c_off) -> None:
            prod = hi.let(H.Wh_vmpy_VubVb(x_vec, wt_v.vload(tap_idx, c_off)))
            we = hi.let(H.Ww_vunpack_Vh(H.V_lo_W(prod)))
            wo = hi.let(H.Ww_vunpack_Vh(H.V_hi_W(prod)))
            ae0.vstore(0, H.Vw_vadd_VwVw(ae0.vload(0), H.V_lo_W(we)))
            ae1.vstore(0, H.Vw_vadd_VwVw(ae1.vload(0), H.V_hi_W(we)))
            ao0.vstore(0, H.Vw_vadd_VwVw(ao0.vload(0), H.V_lo_W(wo)))
            ao1.vstore(0, H.Vw_vadd_VwVw(ao1.vload(0), H.V_hi_W(wo)))

        def finish_pixel(y_buf, hr, px, cv, c_off, ae0, ae1, ao0, ao1) -> None:
            s0 = H.Vw_vasr_VwVw(ae0.vload(0), sh_v.vload(cv * 4 + 0, 0))
            s1 = H.Vw_vasr_VwVw(ae1.vload(0), sh_v.vload(cv * 4 + 1, 0))
            s2 = H.Vw_vasr_VwVw(ao0.vload(0), sh_v.vload(cv * 4 + 2, 0))
            s3 = H.Vw_vasr_VwVw(ao1.vload(0), sh_v.vload(cv * 4 + 3, 0))
            he = hi.let(H.Vh_vpack_VwVw_sat(s1, s0))
            ho = hi.let(H.Vh_vpack_VwVw_sat(s3, s2))
            y_buf.vstore(hr, px * c + c_off, H.Vub_vsat_VhVh(ho, he))

        def compute(t, ins, outs):
            x_raw = ins[0]
            y_out = outs[0]
            s = s_begin + t
            has_top = (
                (1 if s > 0 else 0)
                if isinstance(s, int)
                else prim.if_then_else(s > 0, _i32(1), _i32(0))
            )
            with hxl.serial(h_block) as hr:
                g = s * h_block + hr
                r_mid = hr + has_top
                with hxl.serial(n_cvec, unroll=False) as cv:
                    c_off = cv * HVX_BYTES
                    with hxl.if_(tirx.And(g > 0, g < h - 1)):
                        with hxl.then_():
                            # Interior image row: all 3 vertical taps live in x_raw.
                            r_top = r_mid - 1
                            r_bot = r_mid + 1
                            # Fast interior pixels px = 1 .. w - 2 (zero branches).
                            if w > 2:
                                with hxl.serial(
                                    w - 2, unroll=False, pipeline=False, outline=True
                                ) as px0:
                                    px = px0 + 1
                                    ae0 = hxl.local((F32_LANES,), I32, name="ae0")
                                    ae1 = hxl.local((F32_LANES,), I32, name="ae1")
                                    ao0 = hxl.local((F32_LANES,), I32, name="ao0")
                                    ao1 = hxl.local((F32_LANES,), I32, name="ao1")
                                    ae0.vstore(0, bi_v.vload(cv * 4 + 0, 0))
                                    ae1.vstore(0, bi_v.vload(cv * 4 + 1, 0))
                                    ao0.vstore(0, bi_v.vload(cv * 4 + 2, 0))
                                    ao1.vstore(0, bi_v.vload(cv * 4 + 3, 0))
                                    for kh, rr in ((0, r_top), (1, r_mid), (2, r_bot)):
                                        emit_tap(
                                            ae0,
                                            ae1,
                                            ao0,
                                            ao1,
                                            x_raw.vload(rr, (px - 1) * c + c_off),
                                            kh * 3 + 0,
                                            c_off,
                                        )
                                        emit_tap(
                                            ae0,
                                            ae1,
                                            ao0,
                                            ao1,
                                            x_raw.vload(rr, px * c + c_off),
                                            kh * 3 + 1,
                                            c_off,
                                        )
                                        emit_tap(
                                            ae0,
                                            ae1,
                                            ao0,
                                            ao1,
                                            x_raw.vload(rr, (px + 1) * c + c_off),
                                            kh * 3 + 2,
                                            c_off,
                                        )
                                    finish_pixel(y_out, hr, px, cv, c_off, ae0, ae1, ao0, ao1)
                            # Left (px=0) and right (px=w-1) border pixels of interior row.
                            with hxl.outlined():
                                for px_edge in (0, w - 1):
                                    ae0 = hxl.local((F32_LANES,), I32, name="be0")
                                    ae1 = hxl.local((F32_LANES,), I32, name="be1")
                                    ao0 = hxl.local((F32_LANES,), I32, name="bo0")
                                    ao1 = hxl.local((F32_LANES,), I32, name="bo1")
                                    ae0.vstore(0, bi_v.vload(cv * 4 + 0, 0))
                                    ae1.vstore(0, bi_v.vload(cv * 4 + 1, 0))
                                    ao0.vstore(0, bi_v.vload(cv * 4 + 2, 0))
                                    ao1.vstore(0, bi_v.vload(cv * 4 + 3, 0))
                                    for kh, rr in ((0, r_top), (1, r_mid), (2, r_bot)):
                                        for kw in range(3):
                                            gx = px_edge + kw - 1
                                            xv = (
                                                x_raw.vload(rr, gx * c + c_off)
                                                if 0 <= gx < w
                                                else make_pad_vec()
                                            )
                                            emit_tap(ae0, ae1, ao0, ao1, xv, kh * 3 + kw, c_off)
                                    finish_pixel(y_out, hr, px_edge, cv, c_off, ae0, ae1, ao0, ao1)
                        with hxl.else_():
                            # Top (g == 0) or bottom (g == h - 1) boundary row.
                            with hxl.serial(w, unroll=False, pipeline=False, outline=True) as px:
                                ae0 = hxl.local((F32_LANES,), I32, name="te0")
                                ae1 = hxl.local((F32_LANES,), I32, name="te1")
                                ao0 = hxl.local((F32_LANES,), I32, name="to0")
                                ao1 = hxl.local((F32_LANES,), I32, name="to1")
                                ae0.vstore(0, bi_v.vload(cv * 4 + 0, 0))
                                ae1.vstore(0, bi_v.vload(cv * 4 + 1, 0))
                                ao0.vstore(0, bi_v.vload(cv * 4 + 2, 0))
                                ao1.vstore(0, bi_v.vload(cv * 4 + 3, 0))
                                for kh in range(3):
                                    gy = g + kh - 1
                                    rr = r_mid + kh - 1
                                    with hxl.if_(tirx.And(gy >= 0, gy < h)):
                                        with hxl.then_():
                                            for kw in range(3):
                                                gx = px + kw - 1
                                                with hxl.if_(tirx.And(gx >= 0, gx < w)):
                                                    with hxl.then_():
                                                        emit_tap(
                                                            ae0,
                                                            ae1,
                                                            ao0,
                                                            ao1,
                                                            x_raw.vload(rr, gx * c + c_off),
                                                            kh * 3 + kw,
                                                            c_off,
                                                        )
                                                    with hxl.else_():
                                                        emit_tap(
                                                            ae0,
                                                            ae1,
                                                            ao0,
                                                            ao1,
                                                            make_pad_vec(),
                                                            kh * 3 + kw,
                                                            c_off,
                                                        )
                                        with hxl.else_():
                                            if pad_val != 0:
                                                for kw in range(3):
                                                    emit_tap(
                                                        ae0,
                                                        ae1,
                                                        ao0,
                                                        ao1,
                                                        make_pad_vec(),
                                                        kh * 3 + kw,
                                                        c_off,
                                                    )
                                finish_pixel(y_out, hr, px, cv, c_off, ae0, ae1, ao0, ao1)

        hxl.stream(
            s_count,
            loads=[(x_slots, load_x)],
            stores=[(y_slots, store_y)],
            compute=compute,
            depth=2,
        )

    return dwconv_3x3_w8a8


# ---------------------------------------------------------------------------
# 2. 2-D Bilinear GridSample (HVX vgather + scatter_release, float32)
# ---------------------------------------------------------------------------


def reference_grid_sample_2d(
    x_chw: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
) -> np.ndarray:
    """Independent FP64 reference for border-clamped 2-D bilinear GridSample."""
    x = np.asarray(x_chw, dtype=np.float64)
    _, h_in, w_in = x.shape
    gx_c = np.clip(np.asarray(gx, dtype=np.float64).reshape(-1), 0.0, float(w_in - 1))
    gy_c = np.clip(np.asarray(gy, dtype=np.float64).reshape(-1), 0.0, float(h_in - 1))
    ix0 = np.minimum(np.trunc(gx_c).astype(np.int64), w_in - 2)
    iy0 = np.minimum(np.trunc(gy_c).astype(np.int64), h_in - 2)
    wx = gx_c - ix0
    wy = gy_c - iy0
    v00 = x[:, iy0, ix0]
    v01 = x[:, iy0, ix0 + 1]
    v10 = x[:, iy0 + 1, ix0]
    v11 = x[:, iy0 + 1, ix0 + 1]
    top = v00 + wx[None, :] * (v01 - v00)
    bot = v10 + wx[None, :] * (v11 - v10)
    return (top + wy[None, :] * (bot - top)).astype(np.float32)


def make_grid_sample_2d_kernel(
    c: int,
    h_in: int,
    w_in: int,
    n_out: int,
    *,
    workers: int = 6,
):
    """2-D border-clamped bilinear GridSample using VTCM ``vgather`` + ``scatter_release``.

    Tensor ABI:

    * ``X``: ``(C * H_in, W_in)`` ``float32`` (planar ``[C, H_in, W_in]``)
    * ``Gx``: ``(N_out // 32, 32)`` ``float32`` (pixel x-coordinates in ``[0, W_in - 1]``)
    * ``Gy``: ``(N_out // 32, 32)`` ``float32`` (pixel y-coordinates in ``[0, H_in - 1]``)
    * ``Y``: ``(C * (N_out // 32), 32)`` ``float32`` (planar ``[C, N_out]``)
    """
    if c <= 0 or h_in < 2 or w_in < 2 or (w_in & (w_in - 1)) != 0 or w_in % F32_LANES:
        raise ValueError(f"w_in={w_in} must be a power of two >= 32 and h_in={h_in} >= 2")
    if n_out <= 0 or n_out % F32_LANES:
        raise ValueError(f"n_out={n_out} must be a positive multiple of {F32_LANES}")
    log2_w = w_in.bit_length() - 1
    n_qvecs = n_out // F32_LANES
    if w_in * 4 > MAX_UDMA_BYTES or n_qvecs > MAX_UDMA_BYTES:
        raise ValueError("GridSample tensor exceeds 16-bit UDMA descriptor limits")

    H = hxl.hvx

    @hxl.kernel()
    def grid_sample_2d_f32(
        X: hxl.Tensor((c * h_in, w_in), F32),
        Gx: hxl.Tensor((n_qvecs, F32_LANES), F32),
        Gy: hxl.Tensor((n_qvecs, F32_LANES), F32),
        Y: hxl.Tensor((c * n_qvecs, F32_LANES), F32),
    ):
        gx_s = hxl.vtcm((n_qvecs, F32_LANES), F32, align=128, name="gx")
        gy_s = hxl.vtcm((n_qvecs, F32_LANES), F32, align=128, name="gy")
        hxl.device_entry(workers=workers)

        with hxl.leader():
            hi.copy(hxl.rows(gx_s, 0, n_qvecs), hxl.rows(Gx, 0, n_qvecs))
            hi.copy(hxl.rows(gy_s, 0, n_qvecs), hxl.rows(Gy, 0, n_qvecs))
        hxl.barrier()

        x_slots = hxl.vtcm((h_in, w_in), F32, stages=2, align=128, name="x_plane")
        y_slots = hxl.vtcm((n_qvecs, F32_LANES), F32, stages=2, align=128, name="y_plane")
        g_buf = hxl.vtcm((4, F32_LANES), F32, align=128, name="g_buf")
        c_begin, c_count = hi.split(c)

        def load_x(t):
            return hxl.rows(X, (c_begin + t) * h_in, h_in)

        def store_y(t):
            return hxl.rows(Y, (c_begin + t) * n_qvecs, n_qvecs)

        def compute(_t, ins, outs):
            plane = ins[0]
            y_out = outs[0]
            with hxl.outlined():
                region = hxl.rows(plane, 0, h_in)
                v_zero = hi.splat_f32(0.0)
                v_max_x = hi.splat_f32(float(w_in - 1))
                v_max_y = hi.splat_f32(float(h_in - 1))
                v_lim_x = hi.let(H.V_vsplat_R(w_in - 2))
                v_lim_y = hi.let(H.V_vsplat_R(h_in - 2))
                v_four = hi.let(H.V_vsplat_R(4))
                v_stride = hi.let(H.V_vsplat_R(w_in * 4))

                with hxl.serial(n_qvecs, unroll=False, pipeline=False) as q:
                    gx = hi.let(
                        H.Vsf_vmin_VsfVsf(H.Vsf_vmax_VsfVsf(gx_s.vload(q, 0), v_zero), v_max_x)
                    )
                    gy = hi.let(
                        H.Vsf_vmin_VsfVsf(H.Vsf_vmax_VsfVsf(gy_s.vload(q, 0), v_zero), v_max_y)
                    )
                    ix0 = hi.let(H.Vw_vmin_VwVw(H.Vw_equals_Vsf(gx), v_lim_x))
                    iy0 = hi.let(H.Vw_vmin_VwVw(H.Vw_equals_Vsf(gy), v_lim_y))
                    wx = hi.let(H.Vsf_vsub_VsfVsf(gx, H.Vsf_equals_Vw(ix0)))
                    wy = hi.let(H.Vsf_vsub_VsfVsf(gy, H.Vsf_equals_Vw(iy0)))

                    lin = H.Vw_vadd_VwVw(H.Vw_vasl_VwR(iy0, log2_w), ix0)
                    off00 = hi.let(H.Vw_vasl_VwR(lin, 2))
                    off01 = hi.let(H.Vw_vadd_VwVw(off00, v_four))
                    off10 = hi.let(H.Vw_vadd_VwVw(off00, v_stride))
                    off11 = hi.let(H.Vw_vadd_VwVw(off10, v_four))

                    g_buf.vgather(0, 0, region, off00)
                    g_buf.vgather(1, 0, region, off01)
                    g_buf.vgather(2, 0, region, off10)
                    g_buf.vgather(3, 0, region, off11)

                    v00 = hi.let(g_buf.vload(0, 0))
                    v01 = hi.let(g_buf.vload(1, 0))
                    v10 = hi.let(g_buf.vload(2, 0))
                    v11 = hi.let(g_buf.vload(3, 0))

                    dx_top = H.Vsf_vmpy_VsfVsf(wx, H.Vsf_vsub_VsfVsf(v01, v00))
                    dx_bot = H.Vsf_vmpy_VsfVsf(wx, H.Vsf_vsub_VsfVsf(v11, v10))
                    top = hi.let(H.Vsf_vadd_VsfVsf(v00, dx_top))
                    bot = hi.let(H.Vsf_vadd_VsfVsf(v10, dx_bot))
                    val = H.Vsf_vadd_VsfVsf(top, H.Vsf_vmpy_VsfVsf(wy, H.Vsf_vsub_VsfVsf(bot, top)))
                    y_out.vstore(q, 0, val)

                hxl.scatter_release(g_buf.ptr(3, 0))

        hxl.stream(
            c_count,
            loads=[(x_slots, load_x)],
            stores=[(y_slots, store_y)],
            compute=compute,
            depth=2,
        )

    return grid_sample_2d_f32


# ---------------------------------------------------------------------------
# 3. Stereo Matching CostVolume / Correlation (int8 x int8 -> int32, vrmpyacc)
# ---------------------------------------------------------------------------


def pack_stereo_feat(feat_hwc: np.ndarray) -> np.ndarray:
    """Pack ``(H, W, C)`` ``int8`` stereo feature map into ``(H * (C // 4), W * 4)`` ``int8``."""
    x = np.asarray(feat_hwc, dtype=np.int8)
    h, w, c = x.shape
    if c % 4:
        raise ValueError(f"channel count c={c} must be divisible by 4")
    n_cg = c // 4
    return np.ascontiguousarray(
        x.reshape(h, w, n_cg, 4).transpose(0, 2, 1, 3).reshape(h * n_cg, w * 4)
    )


def reference_stereo_cost_volume(
    left_hwc: np.ndarray,
    right_hwc: np.ndarray,
    d_max: int,
) -> np.ndarray:
    """Independent ``int64`` reference for stereo correlation ``Cost[h, d, x]``."""
    lf = np.asarray(left_hwc, dtype=np.int64)
    rf = np.asarray(right_hwc, dtype=np.int64)
    h, w, _ = lf.shape
    out = np.zeros((h, d_max, w), dtype=np.int32)
    for d in range(d_max):
        if d == 0:
            out[:, d, :] = np.sum(lf * rf, axis=2).astype(np.int32)
        else:
            out[:, d, d:] = np.sum(lf[:, d:, :] * rf[:, : w - d, :], axis=2).astype(np.int32)
    return out


def make_stereo_cost_volume_kernel(
    h: int,
    w: int,
    c: int,
    d_max: int,
    *,
    workers: int = 6,
):
    """Fused Stereo Matching CostVolume via 6-worker HVX ``Vw_vrmpyacc_VwVbVb``.

    Computes ``Cost[h, d, x] = sum_c L[h, x, c] * R[h, x - d, c]`` (0 for
    ``x < d``) reading ``L`` and ``R`` from DDR only once across all ``d_max``
    disparities.

    Tensor ABI:

    * ``L``: ``(H * (C // 4), W * 4)`` ``int8`` (see :func:`pack_stereo_feat`)
    * ``R``: ``(H * (C // 4), W * 4)`` ``int8`` (see :func:`pack_stereo_feat`)
    * ``Cost``: ``(H * D_max, W)`` ``int32`` (reshaped ``(H, D_max, W)``)
    """
    if h <= 0 or w <= 0 or w % F32_LANES or c <= 0 or c % 4:
        raise ValueError(f"invalid stereo shape ({h}, {w}, {c}); need w % 32 == 0 and c % 4 == 0")
    if d_max <= 0 or d_max % F32_LANES or d_max > w:
        raise ValueError(f"d_max={d_max} must be a positive multiple of 32 and <= w={w}")

    n_cg = c // 4
    w_vecs = w // F32_LANES
    pad_vecs = d_max // F32_LANES
    tile_w = 4 if w_vecs % 4 == 0 else (2 if w_vecs % 2 == 0 else 1)
    row_bytes = w * 4
    pad_bytes = d_max * 4
    # Extra trailing zero vector keeps aligned V_valign_VVR pairs in bounds at d == 0.
    r_pad_bytes = (d_max + w + F32_LANES) * 4
    if row_bytes > MAX_UDMA_BYTES or d_max > MAX_UDMA_BYTES:
        raise ValueError("stereo CostVolume exceeds 16-bit UDMA descriptor limits")

    H = hxl.hvx

    @hxl.kernel()
    def stereo_cost_volume_i8(
        L: hxl.Tensor((h * n_cg, row_bytes), I8),
        R: hxl.Tensor((h * n_cg, row_bytes), I8),
        Cost: hxl.Tensor((h * d_max, w), I32),
    ):
        hxl.device_entry(workers=workers)
        l_slots = hxl.vtcm((n_cg, row_bytes), I8, stages=2, align=128, name="l_row")
        r_slots = hxl.vtcm((n_cg, row_bytes), I8, stages=2, align=128, name="r_row")
        r_pad = hxl.vtcm((n_cg, r_pad_bytes), I8, align=128, name="r_pad")
        c_slots = hxl.vtcm((d_max, w), I32, stages=2, align=128, name="c_row")
        h_begin, h_count = hi.split(h)

        def load_l(t):
            return hxl.rows(L, (h_begin + t) * n_cg, n_cg)

        def load_r(t):
            return hxl.rows(R, (h_begin + t) * n_cg, n_cg)

        def store_c(t):
            return hxl.rows(Cost, (h_begin + t) * d_max, d_max)

        def compute(_t, ins, outs):
            l_buf, r_buf = ins[0], ins[1]
            c_out = outs[0]
            # Stage R with leading d_max zero pixels and one trailing zero vector.
            with hxl.serial(n_cg) as cg:
                z = H.V_vzero()
                for pv in range(pad_vecs):
                    r_pad.vstore(cg, pv * HVX_BYTES, z)
                for wv in range(w_vecs):
                    r_pad.vstore(cg, pad_bytes + wv * HVX_BYTES, r_buf.vload(cg, wv * HVX_BYTES))
                r_pad.vstore(cg, pad_bytes + w_vecs * HVX_BYTES, z)

            with hxl.serial(d_max, outline=True) as d:
                byte_off = pad_bytes - d * 4
                vec_base = prim.RShift(byte_off, _i32(7))
                rem = prim.BitwiseAnd(byte_off, _i32(127))
                for wb in range(0, w_vecs, tile_w):
                    accs = [hxl.local((F32_LANES,), I32, name=f"acc{k}") for k in range(tile_w)]
                    for acc in accs:
                        acc.vstore(0, H.V_vzero())
                    with hxl.serial(n_cg, unroll=False, pipeline=False) as cg:
                        r_prev = hi.let(r_pad.vload(cg, (vec_base + wb) * HVX_BYTES))
                        for k in range(tile_w):
                            r_next = hi.let(r_pad.vload(cg, (vec_base + wb + k + 1) * HVX_BYTES))
                            v_r = H.V_valign_VVR(r_next, r_prev, rem)
                            v_l = l_buf.vload(cg, (wb + k) * HVX_BYTES)
                            accs[k].vstore(0, H.Vw_vrmpyacc_VwVbVb(accs[k].vload(0), v_l, v_r))
                            r_prev = r_next
                    for k in range(tile_w):
                        c_out.vstore(d, (wb + k) * F32_LANES, accs[k].vload(0))

        hxl.stream(
            h_count,
            loads=[(l_slots, load_l), (r_slots, load_r)],
            stores=[(c_slots, store_c)],
            compute=compute,
            depth=2,
        )

    return stereo_cost_volume_i8


# ---------------------------------------------------------------------------
# Representative SM8750 Drone Benchmark Suite
# ---------------------------------------------------------------------------

SM8750_DWCONV_SHAPES: tuple[tuple[int, int, int], ...] = (
    (64, 64, 128),
    (64, 64, 256),
    (128, 128, 128),
)

SM8750_GRIDSAMPLE_SHAPES: tuple[tuple[int, int, int, int], ...] = (
    (64, 64, 64, 4096),
    (64, 128, 128, 16384),
)

SM8750_STEREO_SHAPES: tuple[tuple[int, int, int, int], ...] = (
    (64, 128, 64, 64),
    (128, 256, 64, 64),
)


def make_sm8750_drone_benchmark_kernels() -> dict[str, hxl.Kernel]:
    """Build the 7-kernel SM8750 drone perception HVX benchmark suite."""
    kernels: dict[str, hxl.Kernel] = {}
    for h, w, c in SM8750_DWCONV_SHAPES:
        kernels[f"tirx_dwconv_3x3_{h}x{w}x{c}"] = make_depthwise_3x3_kernel(h, w, c)
    for c, h_in, w_in, n_out in SM8750_GRIDSAMPLE_SHAPES:
        kernels[f"tirx_gridsample_{c}x{h_in}x{w_in}"] = make_grid_sample_2d_kernel(
            c, h_in, w_in, n_out
        )
    for h, w, c, d_max in SM8750_STEREO_SHAPES:
        kernels[f"tirx_costvol_{h}x{w}x{c}_d{d_max}"] = make_stereo_cost_volume_kernel(
            h, w, c, d_max
        )
    return kernels


__all__ = [
    "SM8750_DWCONV_SHAPES",
    "SM8750_GRIDSAMPLE_SHAPES",
    "SM8750_STEREO_SHAPES",
    "make_depthwise_3x3_kernel",
    "make_grid_sample_2d_kernel",
    "make_sm8750_drone_benchmark_kernels",
    "make_stereo_cost_volume_kernel",
    "pack_dw_bias_shift",
    "pack_stereo_feat",
    "reference_depthwise_3x3_w8a8",
    "reference_grid_sample_2d",
    "reference_stereo_cost_volume",
]
