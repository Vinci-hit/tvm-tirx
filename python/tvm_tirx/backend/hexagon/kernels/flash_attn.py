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
"""Flash attention on HMX (``HTP_OP_FLASH_ATTN_EXT``, the HMX path of ``flash-attn-ops.c``).

One head: ``O = softmax(scale * Q K^T + mask) V`` with f32 ``Q`` / ``O`` and
f16 ``K`` / ``V`` / ``mask`` rows, as ggml stores them.  The query rows are one
block of ``32 * mt`` (zero-padded); the KV rows stream through VTCM ``bc`` at a
time, and each KV block is a three-stage task of one shared ``hxl.stream``.
Worker 0 drives HMX and the DMA, the team of HVX threads shares each stage:

0. K rows -> transposed fp16 tiles; then worker 0 starts HMX job QK,
   ``S = Q K^T`` (the softmax scale rides in the HMX column scales);
1. worker 0 pops QK; online softmax on HVX straight from the S tiles, a row
   pair per vector (new running max ``m``, ``P = exp(S - m)``, running sum
   ``l``, and each row's rescale ``alpha``); P tiles; V rows -> tiles; then
   worker 0 starts HMX job PV: ``P V``;
2. worker 0 pops PV; ``o = alpha * o + P V`` on HVX in f32.

Stage ``k`` of block ``t`` runs in iteration ``t + k``, so HMX computes QK of
block ``t + 1`` while HVX runs the softmax of block ``t``, and PV of block ``t``
while HVX accumulates block ``t - 1`` and transposes ``K`` of block ``t + 2``.
The team meets at one barrier per stage (three per KV block); llama.cpp
fork-joins the HVX threads around the same steps (``fa_phase_k_interleave``,
``fa_phase_softmax_and_build_d``, ``fa_phase_v_interleave``).

llama.cpp keeps ``O`` in fp16 tiles and folds the rescale into the PV job (a
diagonal tile times ``O``, ``hmx_fa_o_update_tile``); here ``O`` stays in f32
on HVX, so both jobs are plain ``hmx_push`` and any number of query row tiles
works.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import functools

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

TILE = 32
#: The running max starts here and masked scores are clamped here: "minus
#: infinity" that stays finite through qf32 arithmetic.  A row whose first
#: blocks are all masked collects junk that the first real block's
#: ``alpha = exp(NEG_BIG - m) = 0`` wipes out.
NEG_BIG = -1.0e30


#: Ring depth of the KV stream: a block keeps its slots for three stages, and one
#: more slot lets the next block's DMA run under the iteration before it.
DEPTH = 4


def make_kernel(
    nq: int,
    nkv: int,
    d: int,
    *,
    scale: float,
    bc: int = 64,
    mask: bool = False,
    workers: int = 6,
):
    """One attention head; ``d`` and ``bc`` multiples of 64, ``nkv`` of ``bc``."""
    if d % 64 or bc % 64 or nkv % bc:
        raise ValueError(f"d={d} and bc={bc} must be multiples of 64 and nkv={nkv} of bc")
    mt, dt, ct, n_blocks = -(-nq // TILE), d // TILE, bc // TILE, nkv // bc
    rows = mt * TILE

    @hxl.kernel()
    def flash_attn(
        Q: hxl.Tensor((nq, d), "float32"),
        K: hxl.Tensor((nkv, d), "float16"),
        V: hxl.Tensor((nkv, d), "float16"),
        Mask: hxl.Tensor((nq, nkv), "float16"),
        Out: hxl.Tensor((nq, d), "float32"),
    ):
        # Every buffer is shared by the team: allocated before the entry.
        q_rows = hxl.vtcm((rows, d), "float32", name="q_rows")
        q_tiles = hxl.hmx_tiles(mt * dt, name="q_tiles")
        qk_scales = hxl.vtcm((128,), "float16", name="qk_scales", align=256)
        pv_scales = hxl.vtcm((128,), "float16", name="pv_scales", align=256)
        # Per query row: running max, running sum (splat vectors) and f32 output.
        m_run = hxl.vtcm((rows, 32), "float32", name="m_run")
        l_run = hxl.vtcm((rows, 32), "float32", name="l_run")
        alpha = hxl.vtcm((rows, 32), "float32", stages=2, name="alpha")
        o_acc = hxl.vtcm((rows, d), "float32", name="o_acc")
        # DMA slots and per-block tiles (two blocks are in flight on HMX).
        k_slots = hxl.vtcm((bc, d), "float16", stages=DEPTH, name="k")
        v_slots = hxl.vtcm((bc, d), "float16", stages=DEPTH, name="v")
        loads = [
            (k_slots, lambda t: hxl.rows(K, t * bc, bc)),
            (v_slots, lambda t: hxl.rows(V, t * bc, bc)),
        ]
        if mask:
            mask_slots = hxl.vtcm((rows, bc), "float16", stages=DEPTH, name="mask")
            loads.append((mask_slots, lambda t: hxl.rows(Mask, 0, nq, cols=(t * bc, bc))))
        k_tiles = hxl.hmx_tiles(ct * dt, stages=2, name="k_tiles")  # [kv tile][d tile]
        v_tiles = hxl.hmx_tiles(dt * ct, stages=2, name="v_tiles")  # [d tile][kv tile]
        s_tiles = hxl.hmx_tiles(mt * ct, stages=2, name="s_tiles")
        p_tiles = hxl.hmx_tiles(mt * ct, stages=2, name="p_tiles")
        pv_tiles = hxl.hmx_tiles(mt * dt, stages=2, name="pv_tiles")
        hxl.device_entry(workers=workers)
        zero, neg = hi.splat_f32(0.0), hi.splat_f32(NEG_BIG)

        with hxl.leader():  # Q: DDR -> f32 rows (zero padding rows); the HMX scales
            if nq < rows:
                with hxl.serial(nq, rows) as i:
                    hi.row_map(lambda: zero, q_rows[i], [], n=d)
                if mask:  # padding query rows read a zero mask
                    with hxl.serial(DEPTH) as s, hxl.serial(nq, rows) as i:
                        hi.row_map(lambda: hxl.hvx.V_vzero(), mask_slots[s][i], [], n=bc)
            hi.copy(hxl.rows(q_rows, 0, nq), hxl.rows(Q, 0, nq))
            hi.hmx_scales(qk_scales, scale)
            hi.hmx_scales(pv_scales)
        with hxl.parallel(rows) as i:  # the per-row state
            m_run.vstore(i, 0, neg)
            l_run.vstore(i, 0, zero)
            hi.row_map(lambda: zero, o_acc[i], [], n=d)
        hxl.barrier()
        hi.tiles_from_rows(q_tiles, q_rows, mt, dt, parallel=True)  # fp16 tiles [r][d]
        hxl.barrier()

        def transpose_k(t, ins, outs):  # stage 0, the team
            hi.tiles_from_rows(k_tiles[t % 2], ins[0], ct, dt, transpose=True, parallel=True)

        def start_qk(t, ins, outs):  # worker 0: S = Q K^T
            hxl.hexagon.hmx_push(
                s_tiles[t % 2].ptr(0, 0),
                q_tiles.ptr(0, 0),
                k_tiles[t % 2].ptr(0, 0),
                qk_scales.ptr(0),
                mt,
                ct,
                dt,
            )

        def wait(t, ins, outs):  # worker 0: the block's oldest HMX job is done
            hxl.hexagon.hmx_pop()

        def online_softmax(t, mask_rows):
            s, p, a_out = s_tiles[t % 2], p_tiles[t % 2], alpha[t % 2]
            with hxl.parallel(mt * (TILE // 2)) as u:  # a tile row pair is two query rows
                r, pp = hi.let(u // (TILE // 2), name="r"), hi.let(u % (TILE // 2), name="pp")
                pairs = [hi.f32_from_tile_pair(s.vload(r * ct + c, 64 * pp)) for c in range(ct)]
                probs = []
                for half in (0, 1):
                    row = TILE * r + 2 * pp + half
                    x = [pair[half] for pair in pairs]  # this row of S: ct x 32 columns
                    if mask_rows is not None:
                        for h in range(ct // 2):
                            masks = hi.f16_to_f32(mask_rows.vload(row, 64 * h))
                            for c, m in zip((2 * h, 2 * h + 1), masks):
                                x[c] = hi.add_f32(x[c], hi.max_f32(m, neg))
                    m_old = m_run.vload(row, 0)
                    m_new = hi.max_f32(m_old, hi.reduce_max_f32(functools.reduce(hi.max_f32, x)))
                    e = [hi.exp_f32(hi.sub_f32(v, m_new)) for v in x]
                    a = hi.exp_f32(hi.sub_f32(m_old, m_new))
                    total = hi.reduce_sum_f32(functools.reduce(hi.add_f32, e))
                    m_run.vstore(row, 0, m_new)
                    l_run.vstore(row, 0, hi.add_f32(hi.mul_f32(l_run.vload(row, 0), a), total))
                    a_out.vstore(row, 0, a)
                    probs.append(e)
                for c in range(ct):
                    p.vstore(r * ct + c, 64 * pp, hi.tile_pair_from_f32(probs[0][c], probs[1][c]))

        def softmax(t, ins, outs):  # stage 1, the team: P tiles and V tiles
            online_softmax(t, ins[2] if mask else None)
            column_major = lambda r, c: c * ct + r  # noqa: E731
            hi.tiles_from_rows(v_tiles[t % 2], ins[1], ct, dt, index=column_major, parallel=True)

        def start_pv(t, ins, outs):  # worker 0: P V
            hxl.hexagon.hmx_push(
                pv_tiles[t % 2].ptr(0, 0),
                p_tiles[t % 2].ptr(0, 0),
                v_tiles[t % 2].ptr(0, 0),
                pv_scales.ptr(0),
                mt,
                dt,
                ct,
            )

        def accumulate(t, ins, outs):  # stage 2, the team
            a = alpha[t % 2]
            hi.rows_from_tiles(
                o_acc,
                pv_tiles[t % 2],
                mt,
                dt,
                combine=lambda old, new, row: hi.add_f32(hi.mul_f32(old, a.vload(row, 0)), new),
                parallel=True,
            )

        hxl.stream(
            n_blocks,
            loads=loads,
            stages=[
                hxl.stage(transpose_k, after=start_qk),
                hxl.stage(softmax, before=wait, after=start_pv),
                hxl.stage(accumulate, before=wait),
            ],
            depth=DEPTH,
            shared=True,
        )

        with hxl.parallel(nq) as i:  # O = o / l
            inv = hi.inverse_f32(l_run.vload(i, 0))
            hi.row_map(lambda v: hi.mul_f32(v, inv), o_acc[i], [o_acc[i]])
        hxl.barrier()
        with hxl.leader():
            hi.copy(hxl.rows(Out, 0, nq), hxl.rows(o_acc, 0, nq))

    return flash_attn


def window_mask(nq: int, nkv: int, bc: int = 64):
    """Causal for the last ``nq`` positions, plus a left trim of 0, 1/2, 1 or 3/2
    blocks: some rows lose whole KV blocks at the end, others at the start."""
    m = np.full((nq, nkv), -np.inf, np.float16)
    for i in range(nq):
        m[i, (i % 4) * bc // 2 : nkv - nq + i + 1] = 0
    return m


def inputs(nq: int, nkv: int, d: int, *, mask: bool = False, bc: int = 64, seed: int = 0):
    rng = np.random.default_rng(seed)
    return {
        "Q": rng.standard_normal((nq, d)).astype(np.float32),
        "K": rng.standard_normal((nkv, d)).astype(np.float16),
        "V": rng.standard_normal((nkv, d)).astype(np.float16),
        "Mask": window_mask(nq, nkv, bc) if mask else np.zeros((nq, nkv), np.float16),
        "Out": np.zeros((nq, d), np.float32),
    }


def reference(Q, K, V, Mask, *, scale, **_):
    """Exact attention in float64 (the kernel rounds S, P and P V to fp16)."""
    s = scale * (Q.astype(np.float64) @ K.astype(np.float64).T) + Mask.astype(np.float64)
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return {"Out": (p @ V.astype(np.float64)).astype(np.float32)}
