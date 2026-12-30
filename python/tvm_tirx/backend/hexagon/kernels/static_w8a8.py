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

Two Roofline-oriented tiling strategies share the exact same ``(A, W, B, Y)``
tensor ABI:

1. **Direct HMX streaming** (``k_splits == 1``): keeps ``A`` and all bias banks
   ``B`` in VTCM, pipelines ``B`` + ``A`` + initial ``W`` chunks back-to-back
   with zero dummy DMAs, and uses ``depth=3`` where VTCM allows to eliminate
   pipeline bubbles on medium/small GEMMs.
2. **A-resident Split-K** (``k_splits >= 2``): for wide-``K`` shapes such as
   ``512x4096x14336`` where ``A`` (7 MiB) fits in VTCM but ``A + 2*W`` does not,
   keeps ``A`` resident (``blocks=1``) and streams double-buffered ``W``
   K-chunks once from DDR (100% minimum DDR traffic), extracting exact 4-byte
   partial sums from HMX and folding them across 6 HVX workers in parallel
   with HMX and UDMA.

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
I32 = "int32"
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

# Split-K partial-sum positive shift: for K_chunk <= 3584, |acc| <= 3584 * 255 * 128 < 2^27,
# so acc + (1 << 27) is strictly in (0, 2^28) and extracts cleanly across 4 unsigned bytes.
SPLITK_OFFSET = 1 << 27
MAX_SPLITK_K_CHUNK = 3584

_STATIC_W8A8_NC_CHOICES = (16, 12, 8, 6, 4, 2)


@dataclasses.dataclass(frozen=True)
class StaticW8A8Layout:
    """VTCM tiling for :func:`make_static_w8a8_kernel` (static pre-quantized W8A8)."""

    #: Number of 64-row tiles processed per activation block.
    nr64_block: int
    #: Number of 32-column output tiles streamed per weight chunk (even).
    nc: int
    #: Number of activation blocks (weight passes over DDR).
    blocks: int
    #: Number of column chunks per activation block.
    n_chunks: int
    #: Total VTCM bytes across all buffers.
    vtcm: int
    #: Weight/output pipeline ring depth (2 or 3).
    depth: int = 2
    #: Number of K splits per column pair (1 = direct HMX; >=2 = A-resident Split-K).
    k_splits: int = 1


def _static_w8a8_direct_vtcm(
    nr64_block: int,
    nc: int,
    nk: int,
    n_col_tiles: int,
    depth: int,
) -> int:
    return (
        hxl.vtcm_bytes((nr64_block * nk, W8A8_ACT_TILE_BYTES), U8, align=2048)
        + hxl.vtcm_bytes((nc * nk, W8A8_WT_TILE_BYTES), I8, stages=depth, align=2048)
        + hxl.vtcm_bytes((nc, nr64_block * W8A8_ACT_TILE_BYTES), U8, stages=depth, align=2048)
        + hxl.vtcm_bytes((n_col_tiles, W8A8_BIAS_BANK_BYTES), U8, align=256)
    )


def _static_w8a8_splitk_vtcm(
    nr64: int,
    nk: int,
    n_col_tiles: int,
    nk_chunk: int,
    depth: int = 2,
) -> int:
    return (
        hxl.vtcm_bytes((nr64 * nk, W8A8_ACT_TILE_BYTES), U8, align=2048)
        + hxl.vtcm_bytes((2 * nk_chunk, W8A8_WT_TILE_BYTES), I8, stages=depth, align=2048)
        + hxl.vtcm_bytes((nr64 * 2 * 4, W8A8_ACT_TILE_BYTES), U8, stages=depth, align=2048)
        + hxl.vtcm_bytes((nr64 * 2 * W8A8_ROW_TILE, W8A8_COL_TILE), I32, align=2048)
        + hxl.vtcm_bytes((2, nr64 * W8A8_ACT_TILE_BYTES), U8, stages=depth, align=2048)
        + hxl.vtcm_bytes((n_col_tiles, W8A8_BIAS_BANK_BYTES), U8, align=256)
        + hxl.vtcm_bytes((4, 64), I32, align=256)
    )


def _plan_direct_block(
    nr64_b: int,
    total_nr64: int,
    n_col_tiles: int,
    nk: int,
    nc_candidates: list[int],
    depth: int | None,
    budget: int,
) -> StaticW8A8Layout | None:
    if nr64_b * nk > MAX_UDMA_BYTES:
        return None
    total_w_bytes = n_col_tiles * nk * W8A8_WT_TILE_BYTES
    min_target = 4 if total_w_bytes <= 2 * 1024 * 1024 else 8
    depths = [depth] if depth is not None else [3, 2]

    def feasible_for(d: int) -> list[int]:
        return [
            c
            for c in nc_candidates
            if c * nk <= MAX_UDMA_BYTES
            and _static_w8a8_direct_vtcm(nr64_b, c, nk, n_col_tiles, d) <= budget
        ]

    # Prefer depth=3 when chunk count is moderate (<=16) to eliminate bubbles on small/medium GEMMs;
    # for very wide N (n_chunks > 16), prefer wider nc with depth=2 to keep large 2 MiB DMA bursts.
    if depth is None:
        feas3 = feasible_for(3)
        for c in feas3:
            n_ch = n_col_tiles // c
            if min_target <= n_ch <= 16:
                return StaticW8A8Layout(
                    nr64_block=nr64_b,
                    nc=c,
                    blocks=total_nr64 // nr64_b,
                    n_chunks=n_ch,
                    vtcm=_static_w8a8_direct_vtcm(nr64_b, c, nk, n_col_tiles, 3),
                    depth=3,
                    k_splits=1,
                )

    for d in reversed(depths) if depth is None else depths:
        feas = feasible_for(d)
        if not feas:
            continue
        for min_ch in (min_target, 8, 4, 2, 1):
            for c in feas:
                if n_col_tiles // c >= min_ch:
                    return StaticW8A8Layout(
                        nr64_block=nr64_b,
                        nc=c,
                        blocks=total_nr64 // nr64_b,
                        n_chunks=n_col_tiles // c,
                        vtcm=_static_w8a8_direct_vtcm(nr64_b, c, nk, n_col_tiles, d),
                        depth=d,
                        k_splits=1,
                    )
    return None


def _plan_splitk(
    total_nr64: int,
    n_col_tiles: int,
    nk: int,
    k_splits: int | None,
    budget: int,
) -> StaticW8A8Layout | None:
    if total_nr64 * nk > MAX_UDMA_BYTES:
        return None
    if k_splits is not None:
        candidates = [k_splits]
    else:
        candidates = [s for s in range(2, nk + 1) if nk % s == 0]
    for s in candidates:
        if nk % s != 0:
            continue
        nkc = nk // s
        if nkc * W8A8_K_TILE > MAX_SPLITK_K_CHUNK or 2 * nkc > MAX_UDMA_BYTES:
            continue
        vtcm = _static_w8a8_splitk_vtcm(total_nr64, nk, n_col_tiles, nkc, depth=2)
        if vtcm <= budget:
            return StaticW8A8Layout(
                nr64_block=total_nr64,
                nc=2,
                blocks=1,
                n_chunks=n_col_tiles // 2,
                vtcm=vtcm,
                depth=2,
                k_splits=s,
            )
    return None


def static_w8a8_layout(
    m: int,
    n: int,
    k: int,
    *,
    m_block: int | None = None,
    nc: int | None = None,
    depth: int | None = None,
    k_splits: int | None = None,
    budget: int | None = None,
) -> StaticW8A8Layout:
    """Plan a Roofline-oriented VTCM layout for static W8A8 HMX matmul."""
    if m <= 0 or m % W8A8_ROW_TILE:
        raise ValueError(f"m={m} must be a positive multiple of {W8A8_ROW_TILE}")
    if n <= 0 or n % (2 * W8A8_COL_TILE):
        raise ValueError(f"n={n} must be a positive multiple of {2 * W8A8_COL_TILE}")
    if k <= 0 or k % W8A8_K_TILE:
        raise ValueError(f"k={k} must be a positive multiple of {W8A8_K_TILE}")
    if depth is not None and depth < 2:
        raise ValueError(f"depth={depth} must be >= 2")
    total_nr64 = m // W8A8_ROW_TILE
    y_stride = total_nr64 * W8A8_ACT_TILE_BYTES
    if y_stride > MAX_UDMA_BYTES:
        raise ValueError(f"m={m} requires Y row stride {y_stride} B > {MAX_UDMA_BYTES} B")
    n_col_tiles = n // W8A8_COL_TILE
    nk = k // W8A8_K_TILE
    budget = hxl.vtcm_budget() if budget is None else budget

    if k_splits is not None:
        if k_splits < 1:
            raise ValueError(f"k_splits={k_splits} must be >= 1")
        if k_splits > 1:
            if m_block is not None and m_block != m:
                raise ValueError("split-K requires A-resident blocks=1 (m_block must be None or m)")
            if nc is not None and nc != 2:
                raise ValueError("split-K streams one 64-col pair at a time (nc must be 2)")
            plan = _plan_splitk(total_nr64, n_col_tiles, nk, k_splits, budget)
            if plan is None:
                raise ValueError(
                    f"split-K ({m}, {n}, {k}, k_splits={k_splits}) invalid or exceeds {budget} B"
                )
            return plan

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

    # 1. Try single-pass A-resident direct HMX first (zero HVX overhead, 100% min DDR).
    if total_nr64 in nr64_candidates:
        plan = _plan_direct_block(
            total_nr64,
            total_nr64,
            n_col_tiles,
            nk,
            nc_candidates,
            depth,
            budget,
        )
        if plan is not None:
            return plan

    # 2. Before re-reading weights across multiple M blocks, try A-resident Split-K (1 pass of W).
    if m_block is None and nc is None and k_splits is None and depth is None:
        plan = _plan_splitk(total_nr64, n_col_tiles, nk, None, budget)
        if plan is not None:
            return plan

    # 3. Fallback: multi-block direct HMX.
    for nr64_b in nr64_candidates:
        if nr64_b == total_nr64:
            continue
        plan = _plan_direct_block(nr64_b, total_nr64, n_col_tiles, nk, nc_candidates, depth, budget)
        if plan is not None:
            return plan

    raise ValueError(f"static W8A8 shape ({m}, {n}, {k}) cannot fit VTCM budget {budget} B")


def _emit_dot_w8a8_64c_offset(act, act_row_base, wt, wt_row_base, nk: int) -> None:
    """Accumulate ``nk`` K-tiles via 32-tile-capped ``dot_w8a8_64c`` packets at given offsets."""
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


def _emit_dot_w8a8_64c_chunked(act, wt, row_tile, pair_idx, nk: int) -> None:
    """Accumulate ``nk`` K-tiles into HMX via 32-tile-capped ``dot_w8a8_64c`` packets."""
    _emit_dot_w8a8_64c_offset(act, row_tile * nk, wt, pair_idx * nk * 2, nk)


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


def _emit_unpack_4bytes_to_i32(raw, tile, vi):
    """Unpack 4 unsigned byte planes ``(b0, b1, b2, b3)`` at vector ``vi`` to 4 i32 vectors."""
    H = hxl.hvx
    off = vi * 128
    b0 = raw.vload(tile * 4 + 0, off)
    b1 = raw.vload(tile * 4 + 1, off)
    b2 = raw.vload(tile * 4 + 2, off)
    b3 = raw.vload(tile * 4 + 3, off)
    lo16 = H.Wh_vunpackoor_WhVb(H.Wuh_vunpack_Vub(b0), b1)
    hi16 = H.Wh_vunpackoor_WhVb(H.Wuh_vunpack_Vub(b2), b3)
    w01 = H.Ww_vunpackoor_WwVh(H.Wuw_vunpack_Vuh(H.V_lo_W(lo16)), H.V_lo_W(hi16))
    w23 = H.Ww_vunpackoor_WwVh(H.Wuw_vunpack_Vuh(H.V_hi_W(lo16)), H.V_hi_W(hi16))
    return H.V_lo_W(w01), H.V_hi_W(w01), H.V_lo_W(w23), H.V_hi_W(w23)


def _make_splitk_w8a8_kernel(
    m: int,
    n: int,
    k: int,
    plan: StaticW8A8Layout,
    *,
    workers: int = 6,
):
    """Build A-resident 6-worker Split-K static W8A8 kernel (100% min DDR, 6-way HVX fold)."""
    nr64 = m // W8A8_ROW_TILE
    n_col_tiles = n // W8A8_COL_TILE
    n_pairs = n_col_tiles // 2
    nk = k // W8A8_K_TILE
    k_splits = plan.k_splits
    nk_chunk = nk // k_splits
    n_tasks = n_pairs * k_splits
    n_fold_quarters = nr64 * 2 * 4
    act_b = W8A8_ACT_TILE_BYTES
    wt_b = W8A8_WT_TILE_BYTES
    bias_b = W8A8_BIAS_BANK_BYTES
    H = hxl.hvx

    # Hexagon v79 HMX cvt.ub selects bias bank (0..3) independently of the accumulator half:
    # retain_acc=1 keeps the current half at front; retain_acc=0 pops primary -> secondary.
    c_b3 = hxl.hmx.cvt_ctrl(0, frac_only=0, sat_mode=0, retain_acc=1)
    c_b2 = hxl.hmx.cvt_ctrl(1, frac_only=0, sat_mode=1, retain_acc=1)
    c_b1 = hxl.hmx.cvt_ctrl(2, frac_only=0, sat_mode=1, retain_acc=1)
    c_b0 = hxl.hmx.cvt_ctrl(3, frac_only=0, sat_mode=1, retain_acc=0)

    @hxl.kernel()
    def static_w8a8_mm(
        A: hxl.Tensor((nr64 * nk, act_b), U8),
        W: hxl.Tensor((n_col_tiles * nk, wt_b), I8),
        B: hxl.Tensor((n_col_tiles, bias_b), U8),
        Y: hxl.Tensor((n_col_tiles, nr64 * act_b), U8),
    ):
        act = hxl.vtcm((nr64 * nk, act_b), U8, align=2048, name="act")
        wt_slots = hxl.vtcm((2 * nk_chunk, wt_b), I8, stages=2, align=2048, name="wt")
        raw_slots = hxl.vtcm((nr64 * 2 * 4, act_b), U8, stages=2, align=2048, name="raw")
        y_i32 = hxl.vtcm((nr64 * 2 * W8A8_ROW_TILE, W8A8_COL_TILE), I32, align=2048, name="y_i32")
        out_slots = hxl.vtcm((2, nr64 * act_b), U8, stages=2, align=2048, name="out")
        bias_all = hxl.vtcm((n_col_tiles, bias_b), U8, align=256, name="bias")
        bias_i32 = bias_all.view_as((n_col_tiles, 64), I32, align=256, name="bias_i32")
        ext_bias = hxl.vtcm((4, 64), I32, align=256, name="ext_bias")
        hxl.device_entry(workers=workers)

        def load_w_chunk(task_idx):
            p_idx = task_idx // k_splits
            ks_idx = task_idx % k_splits
            return hxl.rows(W, (p_idx * nk + ks_idx * nk_chunk) * 2, 2 * nk_chunk)

        def push_hmx(task_idx):
            ks_idx = task_idx % k_splits
            wt = wt_slots[task_idx % 2]
            raw = raw_slots[task_idx % 2]
            with hxl.hmx_task():
                hxl.hmx.bias_i8(ext_bias.ptr(0, 0), 0)
                hxl.hmx.bias_i8(ext_bias.ptr(1, 0), 1)
                hxl.hmx.bias_i8(ext_bias.ptr(2, 0), 2)
                hxl.hmx.bias_i8(ext_bias.ptr(3, 0), 3)
                with hxl.serial(nr64) as r:
                    hxl.hmx.clear_i8()
                    _emit_dot_w8a8_64c_offset(act, r * nk + ks_idx * nk_chunk, wt, 0, nk_chunk)
                    # Primary half (cols 0..31): retain on b3/b2/b1, then pop to secondary on b0.
                    hxl.hmx.cvt_store_u8(raw.ptr((r * 2 + 0) * 4 + 3, 0), c_b3)
                    hxl.hmx.cvt_store_u8(raw.ptr((r * 2 + 0) * 4 + 2, 0), c_b2)
                    hxl.hmx.cvt_store_u8(raw.ptr((r * 2 + 0) * 4 + 1, 0), c_b1)
                    hxl.hmx.cvt_store_u8(raw.ptr((r * 2 + 0) * 4 + 0, 0), c_b0)
                    # Secondary half (cols 32..63): retain on b3/b2/b1, then drain on b0.
                    hxl.hmx.cvt_store_u8(raw.ptr((r * 2 + 1) * 4 + 3, 0), c_b3)
                    hxl.hmx.cvt_store_u8(raw.ptr((r * 2 + 1) * 4 + 2, 0), c_b2)
                    hxl.hmx.cvt_store_u8(raw.ptr((r * 2 + 1) * 4 + 1, 0), c_b1)
                    hxl.hmx.cvt_store_u8(raw.ptr((r * 2 + 1) * 4 + 0, 0), c_b0)

        def emit_fold_first(raw):
            with hxl.parallel(n_fold_quarters, outline=True) as task:
                tile = task // 4
                vi_base = (task % 4) * 4
                v_off = hi.let(H.V_vsplat_R(SPLITK_OFFSET))
                with hxl.serial(4, unroll=False, pipeline=False) as dv:
                    vi = vi_base + dv
                    w0, w1, w2, w3 = _emit_unpack_4bytes_to_i32(raw, tile, vi)
                    base = tile * 64 + vi * 4
                    y_i32.vstore(base + 0, 0, H.Vw_vsub_VwVw(w0, v_off))
                    y_i32.vstore(base + 1, 0, H.Vw_vsub_VwVw(w1, v_off))
                    y_i32.vstore(base + 2, 0, H.Vw_vsub_VwVw(w2, v_off))
                    y_i32.vstore(base + 3, 0, H.Vw_vsub_VwVw(w3, v_off))

        def emit_fold_add(raw):
            with hxl.parallel(n_fold_quarters, outline=True) as task:
                tile = task // 4
                vi_base = (task % 4) * 4
                v_off = hi.let(H.V_vsplat_R(SPLITK_OFFSET))
                with hxl.serial(4, unroll=False, pipeline=False) as dv:
                    vi = vi_base + dv
                    w0, w1, w2, w3 = _emit_unpack_4bytes_to_i32(raw, tile, vi)
                    base = tile * 64 + vi * 4
                    for q, wq in enumerate((w0, w1, w2, w3)):
                        y_i32.vstore(
                            base + q,
                            0,
                            H.Vw_vadd_VwVw(y_i32.vload(base + q, 0), H.Vw_vsub_VwVw(wq, v_off)),
                        )

        def emit_fold_final(raw, out, pair_idx):
            with hxl.parallel(n_fold_quarters, outline=True) as task:
                tile = task // 4
                vi_base = (task % 4) * 4
                r = tile // 2
                sub = tile % 2
                col_tile = pair_idx * 2 + sub
                v_sh = hi.let(
                    H.Vw_vsub_VwVw(H.V_vsplat_R(24), H.Vw_vasr_VwR(bias_i32.vload(col_tile, 0), 10))
                )
                v_bi = hi.let(bias_i32.vload(col_tile, 32))
                v_off = hi.let(H.V_vsplat_R(SPLITK_OFFSET))
                v_zero = hi.let(H.V_vzero())
                v_255 = hi.let(H.V_vsplat_R(255))
                with hxl.serial(4, unroll=False, pipeline=False) as dv:
                    vi = vi_base + dv
                    w0, w1, w2, w3 = _emit_unpack_4bytes_to_i32(raw, tile, vi)
                    base = tile * 64 + vi * 4
                    a0 = H.Vw_vadd_VwVw(y_i32.vload(base + 0, 0), H.Vw_vsub_VwVw(w0, v_off))
                    a1 = H.Vw_vadd_VwVw(y_i32.vload(base + 1, 0), H.Vw_vsub_VwVw(w1, v_off))
                    s0 = H.Vw_vasr_VwVw(H.Vw_vadd_VwVw(a0, v_bi), v_sh)
                    s1 = H.Vw_vasr_VwVw(H.Vw_vadd_VwVw(a1, v_bi), v_sh)
                    c0 = H.Vw_vmin_VwVw(H.Vw_vmax_VwVw(s0, v_zero), v_255)
                    c1 = H.Vw_vmin_VwVw(H.Vw_vmax_VwVw(s1, v_zero), v_255)
                    h01 = hi.let(H.Vh_vpacke_VwVw(c1, c0))
                    a2 = H.Vw_vadd_VwVw(y_i32.vload(base + 2, 0), H.Vw_vsub_VwVw(w2, v_off))
                    a3 = H.Vw_vadd_VwVw(y_i32.vload(base + 3, 0), H.Vw_vsub_VwVw(w3, v_off))
                    s2 = H.Vw_vasr_VwVw(H.Vw_vadd_VwVw(a2, v_bi), v_sh)
                    s3 = H.Vw_vasr_VwVw(H.Vw_vadd_VwVw(a3, v_bi), v_sh)
                    c2 = H.Vw_vmin_VwVw(H.Vw_vmax_VwVw(s2, v_zero), v_255)
                    c3 = H.Vw_vmin_VwVw(H.Vw_vmax_VwVw(s3, v_zero), v_255)
                    h23 = hi.let(H.Vh_vpacke_VwVw(c3, c2))
                    out.vstore(sub, r * act_b + vi * 128, H.Vb_vpacke_VhVh(h23, h01))

        # Back-to-back prologue: init ext_bias, load B, A, W[0], W[1].
        with hxl.leader():
            with hxl.outlined():
                v_off = hi.let(H.V_vsplat_R(SPLITK_OFFSET))
                ext_bias.vstore(0, 0, H.V_vzero())
                ext_bias.vstore(0, 32, v_off)
                ext_bias.vstore(1, 0, H.V_vsplat_R(8 << 10))
                ext_bias.vstore(1, 32, v_off)
                ext_bias.vstore(2, 0, H.V_vsplat_R(16 << 10))
                ext_bias.vstore(2, 32, v_off)
                ext_bias.vstore(3, 0, H.V_vsplat_R(24 << 10))
                ext_bias.vstore(3, 32, v_off)
            hxl.dma(hxl.rows(bias_all, 0, n_col_tiles), hxl.rows(B, 0, n_col_tiles))
            hxl.dma(hxl.rows(act, 0, nr64 * nk), hxl.rows(A, 0, nr64 * nk))
            hxl.dma(hxl.rows(wt_slots[0], 0, 2 * nk_chunk), load_w_chunk(0))
            hxl.dma(hxl.rows(wt_slots[1], 0, 2 * nk_chunk), load_w_chunk(1))
            hxl.hexagon.dma_pop()  # bias_all
            hxl.hexagon.dma_pop()  # act
        hxl.barrier()

        with hxl.serial(n_tasks) as t:
            with hxl.leader():
                hxl.hexagon.dma_pop()  # wt_slots[t % 2]
                with hxl.if_(t >= 2):
                    with hxl.then_():
                        with hxl.if_((t - 2) % k_splits == k_splits - 1):
                            with hxl.then_():
                                hxl.hexagon.dma_pop()  # store_y((t - 2) // k_splits)
                push_hmx(t)
                with hxl.if_(t >= 1):
                    with hxl.then_():
                        hxl.hmx_pop()
                        with hxl.if_(t + 1 < n_tasks):
                            with hxl.then_():
                                hxl.dma(
                                    hxl.rows(wt_slots[(t - 1) % 2], 0, 2 * nk_chunk),
                                    load_w_chunk(t + 1),
                                )
            hxl.barrier()
            with hxl.if_(t >= 1):
                with hxl.then_():
                    prev = t - 1
                    prev_pair = prev // k_splits
                    prev_ks = prev % k_splits
                    with hxl.if_(prev_ks == 0):
                        with hxl.then_():
                            emit_fold_first(raw_slots[prev % 2])
                        with hxl.else_():
                            if k_splits == 2:
                                emit_fold_final(
                                    raw_slots[prev % 2],
                                    out_slots[prev_pair % 2],
                                    prev_pair,
                                )
                            else:
                                with hxl.if_(prev_ks < k_splits - 1):
                                    with hxl.then_():
                                        emit_fold_add(raw_slots[prev % 2])
                                    with hxl.else_():
                                        emit_fold_final(
                                            raw_slots[prev % 2],
                                            out_slots[prev_pair % 2],
                                            prev_pair,
                                        )
            hxl.barrier()
            with hxl.leader():
                with hxl.if_(t >= 1):
                    with hxl.then_():
                        prev = t - 1
                        with hxl.if_(prev % k_splits == k_splits - 1):
                            with hxl.then_():
                                prev_pair = prev // k_splits
                                hxl.dma(
                                    hxl.rows(Y, prev_pair * 2, 2),
                                    hxl.rows(out_slots[prev_pair % 2], 0, 2),
                                )

        # Epilogue: retire final HMX task (always ks == k_splits - 1 of last pair).
        last_t = n_tasks - 1
        last_pair = n_pairs - 1
        with hxl.leader():
            hxl.hmx_pop()
        hxl.barrier()
        emit_fold_final(raw_slots[last_t % 2], out_slots[last_pair % 2], last_pair)
        hxl.barrier()
        with hxl.leader():
            hxl.dma(hxl.rows(Y, last_pair * 2, 2), hxl.rows(out_slots[last_pair % 2], 0, 2))
            hxl.hexagon.dma_flush()
        hxl.barrier()

    return static_w8a8_mm


def make_static_w8a8_kernel(
    m: int,
    n: int,
    k: int,
    *,
    m_block: int | None = None,
    nc: int | None = None,
    depth: int | None = None,
    k_splits: int | None = None,
    budget: int | None = None,
):
    """Static pre-quantized W8A8 HMX matmul: ``u8 x s8 -> u8``.

    Tensor ABI (all tiles in native HMX layout; see :func:`pack_act_w8a8`,
    :func:`pack_wt_w8a8`, :func:`pack_bias_w8a8`, :func:`unpack_out_w8a8`):

    * ``A``: ``((m // 64) * (k // 32), 2048)`` ``uint8``
    * ``W``: ``((n // 32) * (k // 32), 1024)`` ``int8`` (paired 64-col HMX layout)
    * ``B``: ``(n // 32, 256)`` ``uint8`` (per-column ``(24 - shift) << 10`` + ``int32`` bias)
    * ``Y``: ``(n // 32, (m // 64) * 2048)`` ``uint8`` (column-tile major ``64x32`` tiles)
    """
    plan = static_w8a8_layout(
        m,
        n,
        k,
        m_block=m_block,
        nc=nc,
        depth=depth,
        k_splits=k_splits,
        budget=budget,
    )
    if plan.k_splits > 1:
        return _make_splitk_w8a8_kernel(m, n, k, plan)

    total_nr64 = m // W8A8_ROW_TILE
    n_col_tiles = n // W8A8_COL_TILE
    nk = k // W8A8_K_TILE
    nr64_b = plan.nr64_block
    nc_b = plan.nc
    n_pairs = nc_b // 2
    blocks = plan.blocks
    n_chunks = plan.n_chunks
    ring_d = plan.depth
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
        wt_slots = hxl.vtcm((nc_b * nk, wt_b), I8, stages=ring_d, align=2048, name="wt")
        out_slots = hxl.vtcm((nc_b, nr64_b * act_b), U8, stages=ring_d, align=2048, name="out")
        bias = hxl.vtcm((n_col_tiles, bias_b), U8, align=256, name="bias")
        hxl.device_entry(workers=1)

        if blocks > 1:
            hi.copy(hxl.rows(bias, 0, n_col_tiles), hxl.rows(B, 0, n_col_tiles))

        def run_block(rb):
            def load_w(t):
                return hxl.rows(W, t * nc_b * nk, nc_b * nk)

            def store_y(t):
                if blocks == 1:
                    return hxl.rows(Y, t * nc_b, nc_b)
                return hxl.rows(Y, t * nc_b, nc_b, cols=(rb * nr64_b * act_b, nr64_b * act_b))

            def push_hmx(t):
                wt = wt_slots[t % ring_d]
                out = out_slots[t % ring_d]
                with hxl.hmx_task():
                    with hxl.serial(n_pairs) as p:
                        j = p * 2
                        b_idx = t * nc_b + j
                        hxl.hmx.bias_i8(bias.ptr(b_idx + 0, 0), 0)
                        hxl.hmx.bias_i8(bias.ptr(b_idx + 1, 0), 2)
                        with hxl.serial(nr64_b) as r:
                            hxl.hmx.clear_i8()
                            _emit_dot_w8a8_64c_chunked(act, wt, r, p, nk)
                            hxl.hmx.cvt_store_u8(out.ptr(j + 0, r * act_b), c_p)
                            hxl.hmx.cvt_store_u8(out.ptr(j + 1, r * act_b), c_s)

            # Back-to-back DMA prologue: overlap B (when blocks==1), A, and initial W chunks.
            if blocks == 1:
                hxl.dma(hxl.rows(bias, 0, n_col_tiles), hxl.rows(B, 0, n_col_tiles))
            hxl.dma(hxl.rows(act, 0, nr64_b * nk), hxl.rows(A, rb * nr64_b * nk, nr64_b * nk))
            for b in range(min(ring_d, n_chunks)):
                hxl.dma(hxl.rows(wt_slots[b], 0, nc_b * nk), load_w(b))
            if blocks == 1:
                hxl.hexagon.dma_pop()  # bias
            hxl.hexagon.dma_pop()  # act

            with hxl.serial(n_chunks) as t:
                if n_chunks > ring_d:
                    with hxl.if_(t >= ring_d):
                        with hxl.then_():
                            hxl.hexagon.dma_pop()  # store_y(t - ring_d)
                hxl.hexagon.dma_pop()  # load_w(t)
                push_hmx(t)
                if n_chunks > 1:
                    with hxl.if_(t >= 1):
                        with hxl.then_():
                            prev = t - 1
                            hxl.hmx_pop()
                            hxl.dma(store_y(prev), hxl.rows(out_slots[prev % ring_d], 0, nc_b))
                            if n_chunks > ring_d:
                                with hxl.if_(prev + ring_d < n_chunks):
                                    with hxl.then_():
                                        hxl.dma(
                                            hxl.rows(wt_slots[prev % ring_d], 0, nc_b * nk),
                                            load_w(prev + ring_d),
                                        )

            last_c = n_chunks - 1
            hxl.hmx_pop()
            hxl.dma(store_y(last_c), hxl.rows(out_slots[last_c % ring_d], 0, nc_b))
            hxl.hexagon.dma_flush()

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
