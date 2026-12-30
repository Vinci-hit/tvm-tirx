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
"""Static pre-quantized W8A8 HMX matmul and pure-VTCM HMX peak benchmarks.

Unlike llama.cpp's online block-quantized W8A8 path (which decodes Q4_0/Q8_0
weights, quantizes f32 activations, and converts multi-group output planes on
HVX every call), static per-channel W8A8 quantization feeds offline-packed
``uint8`` activations, paired 64-column ``int8`` weights, and 256-byte
``(shift, bias)`` banks directly into Hexagon v79 HMX via inline HMX IR
(:func:`hxl.hmx_task` + :data:`hxl.hmx`):

    Y_u8[m, n] = clip((sum_k A_u8[m, k] * W_s8[k, n] + bias_i32[n]) >> shift[n], 0, 255)

Also provides pure-VTCM HMX peak microbenchmarks (W8A8 int8 and FP16) that
repeat HMX compute inside VTCM with zero inner-loop DDR traffic, allowing
exact hardware TOPS/TFLOPS measurement by subtracting ``reps=1`` from ``reps=N``.
"""

import dataclasses

import numpy as np

from .. import hmx
from .. import lite as hxl
from ..lite import idioms as hi

U8 = "uint8"
I8 = "int8"
F16 = "float16"

W8A8_ROW_TILE = hmx.W8A8_ROW_TILE  # 64
W8A8_COL_TILE = hmx.W8A8_COL_TILE  # 32
W8A8_K_TILE = hmx.W8A8_K_TILE  # 32
W8A8_ACT_TILE_BYTES = hmx.W8A8_ACT_TILE_BYTES  # 2048
W8A8_WT_TILE_BYTES = hmx.W8A8_WT_TILE_BYTES  # 1024
W8A8_BIAS_BANK_BYTES = hmx.W8A8_BIAS_BANK_BYTES  # 256
FP16_TILE = 32
FP16_TILE_ELEMS = 1024
HMX_DEEP_LOAD_CAP = 32
MAX_UDMA_BYTES = 65535

_STATIC_W8A8_NC_CHOICES = (16, 12, 8, 6, 4, 2)


@dataclasses.dataclass(frozen=True)
class StaticW8A8Layout:
    """VTCM tiling for :func:`make_static_w8a8_kernel` (static pre-quantized W8A8)."""

    #: Number of 64-row tiles processed per activation block.
    nr64_block: int
    #: Number of 32-column output tiles streamed per double-buffered weight chunk (even).
    nc: int
    #: Number of activation blocks (weight passes over DDR).
    blocks: int
    #: Number of column chunks per activation block.
    n_chunks: int
    #: Total VTCM bytes across act + double-buffered wt/out/bias.
    vtcm: int


def _static_w8a8_vtcm(nr64_block: int, nc: int, nk: int, depth: int = 2) -> int:
    return (
        hxl.vtcm_bytes((nr64_block * nk, W8A8_ACT_TILE_BYTES), U8, align=2048)
        + hxl.vtcm_bytes((nc * nk, W8A8_WT_TILE_BYTES), I8, stages=depth, align=2048)
        + hxl.vtcm_bytes((nc, nr64_block * W8A8_ACT_TILE_BYTES), U8, stages=depth, align=2048)
        + hxl.vtcm_bytes((nc, W8A8_BIAS_BANK_BYTES), U8, stages=depth, align=256)
    )


def static_w8a8_layout(
    m: int,
    n: int,
    k: int,
    *,
    m_block: int | None = None,
    nc: int | None = None,
    depth: int = 2,
    budget: int | None = None,
) -> StaticW8A8Layout:
    """Plan a double-buffered VTCM layout for static W8A8 HMX matmul."""
    if m <= 0 or m % W8A8_ROW_TILE:
        raise ValueError(f"m={m} must be a positive multiple of {W8A8_ROW_TILE}")
    if n <= 0 or n % (2 * W8A8_COL_TILE):
        raise ValueError(f"n={n} must be a positive multiple of {2 * W8A8_COL_TILE}")
    if k <= 0 or k % W8A8_K_TILE:
        raise ValueError(f"k={k} must be a positive multiple of {W8A8_K_TILE}")
    total_nr64 = m // W8A8_ROW_TILE
    y_stride = total_nr64 * W8A8_ACT_TILE_BYTES
    if y_stride > MAX_UDMA_BYTES:
        raise ValueError(f"m={m} requires Y row stride {y_stride} B > {MAX_UDMA_BYTES} B")
    n_col_tiles = n // W8A8_COL_TILE
    nk = k // W8A8_K_TILE
    budget = hxl.vtcm_budget() if budget is None else budget

    if m_block is not None:
        if m_block <= 0 or m_block % W8A8_ROW_TILE or m % m_block:
            raise ValueError(f"m_block={m_block} must divide m={m} in steps of {W8A8_ROW_TILE}")
        nr64_candidates = [m_block // W8A8_ROW_TILE]
    else:
        nr64_candidates = [r for r in range(total_nr64, 0, -1) if total_nr64 % r == 0]

    if nc is not None:
        if nc <= 0 or nc % 2 or n_col_tiles % nc:
            raise ValueError(f"nc={nc} must be a positive even divisor of {n_col_tiles}")
        nc_candidates = [nc]
    else:
        nc_candidates = [
            c for c in _STATIC_W8A8_NC_CHOICES if c <= n_col_tiles and n_col_tiles % c == 0
        ]
        if not nc_candidates:
            nc_candidates = [2]

    for nr64_b in nr64_candidates:
        if nr64_b * nk > MAX_UDMA_BYTES:
            continue
        feasible = [
            c
            for c in nc_candidates
            if c * nk <= MAX_UDMA_BYTES and _static_w8a8_vtcm(nr64_b, c, nk, depth) <= budget
        ]
        if not feasible:
            continue
        chosen_nc = None
        for min_chunks in (8, 4, 2, 1):
            for c in feasible:
                if n_col_tiles // c >= min_chunks:
                    chosen_nc = c
                    break
            if chosen_nc is not None:
                break
        if chosen_nc is None:
            chosen_nc = feasible[0]
        return StaticW8A8Layout(
            nr64_block=nr64_b,
            nc=chosen_nc,
            blocks=total_nr64 // nr64_b,
            n_chunks=n_col_tiles // chosen_nc,
            vtcm=_static_w8a8_vtcm(nr64_b, chosen_nc, nk, depth),
        )

    raise ValueError(f"static W8A8 shape ({m}, {n}, {k}) cannot fit VTCM budget {budget} B")


def _emit_dot_w8a8_64c_chunked(act, wt, row_tile, pair_idx, nk: int) -> None:
    """Accumulate ``nk`` K-tiles into HMX via 32-tile-capped ``dot_w8a8_64c`` packets."""
    full_32, rem_32 = divmod(nk, HMX_DEEP_LOAD_CAP)
    if full_32 == 1:
        hxl.hmx.dot_w8a8_64c(act.ptr(row_tile * nk, 0), wt.ptr(pair_idx * nk * 2, 0), 32)
    elif full_32 > 1:
        with hxl.serial(full_32) as kd:
            hxl.hmx.dot_w8a8_64c(
                act.ptr(row_tile * nk + kd * 32, 0),
                wt.ptr(pair_idx * nk * 2 + kd * 64, 0),
                32,
            )
    if rem_32 > 0:
        k0 = full_32 * 32
        hxl.hmx.dot_w8a8_64c(
            act.ptr(row_tile * nk + k0, 0),
            wt.ptr(pair_idx * nk * 2 + k0 * 2, 0),
            rem_32,
        )


def _emit_dot_hf_chunked(act, wt, row_tile, col_tile, nd: int) -> None:
    """Accumulate ``nd`` fp16 K-tiles into HMX via 32-tile-capped ``dot_hf`` packets."""
    full_32, rem_32 = divmod(nd, HMX_DEEP_LOAD_CAP)
    if full_32 == 1:
        hxl.hmx.dot_hf(act.ptr(row_tile * nd, 0), wt.ptr(col_tile * nd, 0), 32)
    elif full_32 > 1:
        with hxl.serial(full_32) as kd:
            hxl.hmx.dot_hf(
                act.ptr(row_tile * nd + kd * 32, 0),
                wt.ptr(col_tile * nd + kd * 32, 0),
                32,
            )
    if rem_32 > 0:
        k0 = full_32 * 32
        hxl.hmx.dot_hf(act.ptr(row_tile * nd + k0, 0), wt.ptr(col_tile * nd + k0, 0), rem_32)


def make_static_w8a8_kernel(
    m: int,
    n: int,
    k: int,
    *,
    m_block: int | None = None,
    nc: int | None = None,
    depth: int = 2,
    budget: int | None = None,
):
    """Static pre-quantized W8A8 HMX matmul: ``u8 x s8 -> u8`` with zero HVX overhead.

    Tensor ABI (all tiles in native HMX layout; see :func:`pack_act_w8a8`,
    :func:`pack_wt_w8a8`, :func:`pack_bias_w8a8`, :func:`unpack_out_w8a8`):

    * ``A``: ``((m // 64) * (k // 32), 2048)`` ``uint8``
    * ``W``: ``((n // 32) * (k // 32), 1024)`` ``int8`` (paired 64-col HMX layout)
    * ``B``: ``(n // 32, 256)`` ``uint8`` (per-column ``(24 - shift) << 10`` + ``int32`` bias)
    * ``Y``: ``(n // 32, (m // 64) * 2048)`` ``uint8`` (column-tile major ``64x32`` tiles)
    """
    plan = static_w8a8_layout(m, n, k, m_block=m_block, nc=nc, depth=depth, budget=budget)
    total_nr64 = m // W8A8_ROW_TILE
    n_col_tiles = n // W8A8_COL_TILE
    nk = k // W8A8_K_TILE
    nr64_b = plan.nr64_block
    nc_b = plan.nc
    n_pairs = nc_b // 2
    blocks = plan.blocks
    n_chunks = plan.n_chunks
    act_b = W8A8_ACT_TILE_BYTES
    wt_b = W8A8_WT_TILE_BYTES
    bias_b = W8A8_BIAS_BANK_BYTES

    c_p = hxl.hmx.cvt_ctrl(0, frac_only=0, sat_mode=0, retain_acc=0)
    c_s = hxl.hmx.cvt_ctrl(2, frac_only=0, sat_mode=0, retain_acc=0)

    @hxl.kernel()
    def static_w8a8_mm(
        A: hxl.Tensor((total_nr64 * nk, act_b), U8),
        W: hxl.Tensor((n_col_tiles * nk, wt_b), I8),
        B: hxl.Tensor((n_col_tiles, bias_b), U8),
        Y: hxl.Tensor((n_col_tiles, total_nr64 * act_b), U8),
    ):
        act = hxl.vtcm((nr64_b * nk, act_b), U8, align=2048, name="act")
        wt_slots = hxl.vtcm((nc_b * nk, wt_b), I8, stages=depth, align=2048, name="wt")
        out_slots = hxl.vtcm((nc_b, nr64_b * act_b), U8, stages=depth, align=2048, name="out")
        bias_slots = hxl.vtcm((nc_b, bias_b), U8, stages=depth, align=256, name="bias")
        hxl.device_entry(workers=1)

        def run_block(rb):
            hi.copy(hxl.rows(act, 0, nr64_b * nk), hxl.rows(A, rb * nr64_b * nk, nr64_b * nk))

            def push_hmx(_t, ins, outs):
                wt, bias = ins[0], ins[1]
                out = outs[0]
                with hxl.hmx_task():
                    with hxl.serial(n_pairs) as p:
                        j = p * 2
                        hxl.hmx.bias_i8(bias.ptr(j + 0, 0), 0)
                        hxl.hmx.bias_i8(bias.ptr(j + 1, 0), 2)
                        with hxl.serial(nr64_b) as r:
                            hxl.hmx.clear_i8()
                            _emit_dot_w8a8_64c_chunked(act, wt, r, p, nk)
                            hxl.hmx.cvt_store_u8(out.ptr(j + 0, r * act_b), c_p)
                            hxl.hmx.cvt_store_u8(out.ptr(j + 1, r * act_b), c_s)

            def pop_hmx(_t, _ins, _outs):
                hxl.hmx_pop()

            def load_w(t):
                return hxl.rows(W, t * nc_b * nk, nc_b * nk)

            def load_b(t):
                return hxl.rows(B, t * nc_b, nc_b)

            def store_y(t):
                return hxl.rows(Y, t * nc_b, nc_b, cols=(rb * nr64_b * act_b, nr64_b * act_b))

            hxl.stream(
                n_chunks,
                loads=[(wt_slots, load_w), (bias_slots, load_b)],
                stores=[(out_slots, store_y)],
                stages=[push_hmx, pop_hmx],
                depth=depth,
            )

        if blocks == 1:
            run_block(0)
        else:
            with hxl.serial(blocks) as rb:
                run_block(rb)

    return static_w8a8_mm


def make_hmx_peak_w8a8_kernel(
    nr64: int = 8,
    nc: int = 16,
    nk: int = 64,
    *,
    reps: int = 1,
):
    """Pure-VTCM W8A8 int8 HMX peak microbenchmark (zero inner-loop DDR traffic).

    Computes ``(nr64*64) x (nc*32) x (nk*32)`` W8A8 matmul ``reps`` times
    inside a single :func:`hxl.hmx_task` after loading operands once to VTCM.
    Measure pure silicon HMX TOPS via ``(T(reps=N) - T(reps=1)) / (N - 1)``.
    """
    if nr64 <= 0 or nc <= 0 or nc % 2 or nk <= 0 or reps <= 0:
        raise ValueError(
            f"invalid peak W8A8 args: nr64={nr64}, nc={nc} (must be even), nk={nk}, reps={reps}"
        )
    n_pairs = nc // 2
    act_b = W8A8_ACT_TILE_BYTES
    wt_b = W8A8_WT_TILE_BYTES
    bias_b = W8A8_BIAS_BANK_BYTES
    c_p = hxl.hmx.cvt_ctrl(0, frac_only=0, sat_mode=0, retain_acc=0)
    c_s = hxl.hmx.cvt_ctrl(2, frac_only=0, sat_mode=0, retain_acc=0)

    @hxl.kernel()
    def hmx_peak_w8a8(
        A: hxl.Tensor((nr64 * nk, act_b), U8),
        W: hxl.Tensor((nc * nk, wt_b), I8),
        B: hxl.Tensor((nc, bias_b), U8),
        Y: hxl.Tensor((nc, nr64 * act_b), U8),
    ):
        act = hxl.vtcm((nr64 * nk, act_b), U8, align=2048, name="act")
        wt = hxl.vtcm((nc * nk, wt_b), I8, align=2048, name="wt")
        out = hxl.vtcm((nc, nr64 * act_b), U8, align=2048, name="out")
        bias = hxl.vtcm((nc, bias_b), U8, align=256, name="bias")
        hxl.device_entry(workers=1)
        hi.copy(hxl.rows(act, 0, nr64 * nk), hxl.rows(A, 0, nr64 * nk))
        hi.copy(hxl.rows(wt, 0, nc * nk), hxl.rows(W, 0, nc * nk))
        hi.copy(hxl.rows(bias, 0, nc), hxl.rows(B, 0, nc))

        def emit_once():
            with hxl.serial(n_pairs) as p:
                j = p * 2
                hxl.hmx.bias_i8(bias.ptr(j + 0, 0), 0)
                hxl.hmx.bias_i8(bias.ptr(j + 1, 0), 2)
                with hxl.serial(nr64) as r:
                    hxl.hmx.clear_i8()
                    _emit_dot_w8a8_64c_chunked(act, wt, r, p, nk)
                    hxl.hmx.cvt_store_u8(out.ptr(j + 0, r * act_b), c_p)
                    hxl.hmx.cvt_store_u8(out.ptr(j + 1, r * act_b), c_s)

        with hxl.hmx_task():
            if reps == 1:
                emit_once()
            else:
                with hxl.serial(reps, unroll=False):
                    emit_once()
        hxl.hmx_pop()
        hi.copy(hxl.rows(Y, 0, nc), hxl.rows(out, 0, nc))

    return hmx_peak_w8a8


def make_hmx_peak_fp16_kernel(
    nr: int = 16,
    nc: int = 16,
    nd: int = 32,
    *,
    reps: int = 1,
):
    """Pure-VTCM FP16 HMX peak microbenchmark (zero inner-loop DDR traffic).

    Computes ``(nr*32) x (nc*32) x (nd*32)`` FP16 matmul ``reps`` times inside
    a single :func:`hxl.hmx_task` after loading operands once to VTCM.
    """
    if nr <= 0 or nc <= 0 or nd <= 0 or reps <= 0:
        raise ValueError(f"invalid peak FP16 args: nr={nr}, nc={nc}, nd={nd}, reps={reps}")

    @hxl.kernel()
    def hmx_peak_fp16(
        A: hxl.Tensor((nr * nd, FP16_TILE_ELEMS), F16),
        W: hxl.Tensor((nc * nd, FP16_TILE_ELEMS), F16),
        S: hxl.Tensor((1, W8A8_BIAS_BANK_BYTES), U8),
        Y: hxl.Tensor((nr * nc, FP16_TILE_ELEMS), F16),
    ):
        act = hxl.hmx_tiles(nr * nd, name="act")
        wt = hxl.hmx_tiles(nc * nd, name="wt")
        out = hxl.hmx_tiles(nr * nc, name="out")
        scales = hxl.vtcm((1, W8A8_BIAS_BANK_BYTES), U8, align=256, name="scales")
        hxl.device_entry(workers=1)
        hi.copy(hxl.rows(act, 0, nr * nd), hxl.rows(A, 0, nr * nd))
        hi.copy(hxl.rows(wt, 0, nc * nd), hxl.rows(W, 0, nc * nd))
        hi.copy(hxl.rows(scales, 0, 1), hxl.rows(S, 0, 1))

        def emit_once():
            with hxl.serial(nr) as r:
                with hxl.serial(nc) as c:
                    hxl.hmx.clear_hf()
                    _emit_dot_hf_chunked(act, wt, r, c, nd)
                    hxl.hmx.store_hf(out.ptr(r * nc + c, 0))

        with hxl.hmx_task():
            hxl.hmx.bias_hf(scales.ptr(0, 0))
            if reps == 1:
                emit_once()
            else:
                with hxl.serial(reps, unroll=False):
                    emit_once()
        hxl.hmx_pop()
        hi.copy(hxl.rows(Y, 0, nr * nc), hxl.rows(out, 0, nr * nc))

    return hmx_peak_fp16


def pack_act_w8a8(a_u8: np.ndarray) -> np.ndarray:
    """Pack row-major ``(M, K)`` ``uint8`` activations into ``(nr64 * nk, 2048)`` HMX tiles."""
    a = np.asarray(a_u8, dtype=np.uint8)
    m, k = a.shape
    if m % W8A8_ROW_TILE or k % W8A8_K_TILE:
        raise ValueError(f"activation shape {a.shape} must be multiples of (64, 32)")
    nr64, nk = m // W8A8_ROW_TILE, k // W8A8_K_TILE
    return np.ascontiguousarray(
        a.reshape(nr64, W8A8_ROW_TILE, nk, W8A8_K_TILE)
        .transpose(0, 2, 1, 3)
        .reshape(nr64 * nk, W8A8_ACT_TILE_BYTES)
    )


def pack_wt_w8a8(w_s8: np.ndarray) -> np.ndarray:
    """Pack ``(K, N)`` ``int8`` weights into paired 64-col ``((N // 32) * (K // 32), 1024)``."""
    w = np.asarray(w_s8, dtype=np.int8)
    k, n = w.shape
    if k % W8A8_K_TILE or n % (2 * W8A8_COL_TILE):
        raise ValueError(f"weight shape {w.shape} must be multiples of (32, 64)")
    nk, n_col_tiles = k // W8A8_K_TILE, n // W8A8_COL_TILE
    n_pairs = n_col_tiles // 2
    return np.ascontiguousarray(
        w.reshape(nk, 8, 4, n_pairs, 2, W8A8_COL_TILE)
        .transpose(3, 0, 4, 1, 5, 2)
        .reshape(n_col_tiles * nk, W8A8_WT_TILE_BYTES)
    )


def pack_bias_w8a8(shifts: np.ndarray, biases: np.ndarray) -> np.ndarray:
    """Pack per-column ``(N,)`` right-shifts (0..24) and ``int32`` biases to ``(N // 32, 256)``."""
    sh = np.asarray(shifts, dtype=np.int32).reshape(-1)
    bi = np.asarray(biases, dtype=np.int32).reshape(-1)
    if sh.shape != bi.shape or sh.size % W8A8_COL_TILE:
        raise ValueError(f"shifts {sh.shape} and biases {bi.shape} must match and divide by 32")
    if np.any((sh < 0) | (sh > 24)):
        raise ValueError("shifts must be in [0, 24]")
    n_col_tiles = sh.size // W8A8_COL_TILE
    banks = np.empty((n_col_tiles, 2, W8A8_COL_TILE), dtype=np.int32)
    banks[:, 0, :] = (24 - sh.reshape(n_col_tiles, W8A8_COL_TILE)) << 10
    banks[:, 1, :] = bi.reshape(n_col_tiles, W8A8_COL_TILE)
    return np.ascontiguousarray(banks.view(np.uint8).reshape(n_col_tiles, W8A8_BIAS_BANK_BYTES))


def pack_out_w8a8(y_u8: np.ndarray) -> np.ndarray:
    """Pack row-major ``(M, N)`` ``uint8`` into ``(n_col_tiles, nr64 * 2048)`` kernel output."""
    y = np.asarray(y_u8, dtype=np.uint8)
    m, n = y.shape
    if m % W8A8_ROW_TILE or n % W8A8_COL_TILE:
        raise ValueError(f"output shape {y.shape} must be multiples of (64, 32)")
    nr64, n_col_tiles = m // W8A8_ROW_TILE, n // W8A8_COL_TILE
    return np.ascontiguousarray(
        y.reshape(nr64, W8A8_ROW_TILE, n_col_tiles, W8A8_COL_TILE)
        .transpose(2, 0, 1, 3)
        .reshape(n_col_tiles, nr64 * W8A8_ACT_TILE_BYTES)
    )


def unpack_out_w8a8(y_tiled: np.ndarray, m: int, n: int) -> np.ndarray:
    """Unpack ``(n_col_tiles, nr64 * 2048)`` ``uint8`` output back to row-major ``(M, N)``."""
    nr64, n_col_tiles = m // W8A8_ROW_TILE, n // W8A8_COL_TILE
    y = np.asarray(y_tiled, dtype=np.uint8)
    y = y.reshape(n_col_tiles, nr64, W8A8_ROW_TILE, W8A8_COL_TILE)
    return np.ascontiguousarray(y.transpose(1, 2, 0, 3).reshape(m, n))


def reference_static_w8a8(
    a_u8: np.ndarray,
    w_s8: np.ndarray,
    shifts: np.ndarray,
    biases: np.ndarray,
) -> np.ndarray:
    """Independent ``int64`` reference for static W8A8: ``clip((A @ W + B) >> shift, 0, 255)``."""
    acc = a_u8.astype(np.int64) @ w_s8.astype(np.int64)
    sh = np.asarray(shifts, dtype=np.int64)[None, :]
    bi = np.asarray(biases, dtype=np.int64)[None, :]
    return np.clip((acc + bi) >> sh, 0, 255).astype(np.uint8)


#: Representative SM8750 static W8A8 matmul shapes (LLM Prefill + drone/vision).
SM8750_STATIC_W8A8_SHAPES: tuple[tuple[int, int, int], ...] = (
    (512, 4096, 4096),
    (512, 14336, 4096),
    (512, 4096, 14336),
    (128, 4096, 4096),
    (512, 2048, 2048),
    (256, 1024, 1024),
)


def make_sm8750_benchmark_kernels() -> dict[str, hxl.Kernel]:
    """Build the 10-kernel SM8750 HMX peak + static W8A8 benchmark suite."""
    kernels: dict[str, hxl.Kernel] = {
        "tirx_hmx_peak_w8a8_r1": make_hmx_peak_w8a8_kernel(8, 16, 64, reps=1),
        "tirx_hmx_peak_w8a8_r64": make_hmx_peak_w8a8_kernel(8, 16, 64, reps=64),
        "tirx_hmx_peak_fp16_r1": make_hmx_peak_fp16_kernel(16, 16, 32, reps=1),
        "tirx_hmx_peak_fp16_r32": make_hmx_peak_fp16_kernel(16, 16, 32, reps=32),
    }
    for m, n, k in SM8750_STATIC_W8A8_SHAPES:
        kernels[f"tirx_static_w8a8_{m}x{n}x{k}"] = make_static_w8a8_kernel(m, n, k)
    return kernels


__all__ = [
    "SM8750_STATIC_W8A8_SHAPES",
    "StaticW8A8Layout",
    "make_hmx_peak_fp16_kernel",
    "make_hmx_peak_w8a8_kernel",
    "make_sm8750_benchmark_kernels",
    "make_static_w8a8_kernel",
    "pack_act_w8a8",
    "pack_bias_w8a8",
    "pack_out_w8a8",
    "pack_wt_w8a8",
    "reference_static_w8a8",
    "static_w8a8_layout",
    "unpack_out_w8a8",
]
