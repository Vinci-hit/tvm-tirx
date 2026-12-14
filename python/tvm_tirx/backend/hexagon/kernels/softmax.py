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
"""Softmax over rows, with scale and optional additive mask (``HTP_OP_SOFTMAX``).

Reference: ``softmax-ops.c`` and ``hvx_fast_softmax_*`` in llama.cpp: per row,
``x * scale (+ mask)`` into the work row, max reduction, one fused pass of
``exp(x - max)`` that also sums, then a multiply by ``1 / sum``.  Without a
mask it is ``dma_pipe_io_run`` (one load, one store); with a mask
``dma_pipe_io2_run`` (two loads) -- here both are the same ``hxl.stream``.

Rows may have any length: the max and the sum keep their old lanes past the
row (``row_reduce``), and the last vector is stored masked.  The mask may be
float16, as ggml's KQ mask usually is (``HTP_SOFTMAX_KERNEL_MASK_F16``).

A row too long for VTCM (llama.cpp then declines the op: its layout holds two
whole rows per thread) goes in column chunks, and the team shares each row:

1. every worker streams its share of the row's chunks and folds them into a
   running max ``m`` and a running sum ``s`` of ``exp(v - m)``, rescaling
   ``s`` by ``exp(m_old - m_new)`` when the max grows (the online softmax of
   flash attention); worker 0 also folds the columns that fill no chunk;
2. after a barrier every worker merges the team's states,
   ``M = max m_w`` and ``S = sum s_w exp(m_w - M)``;
3. every worker streams its chunks again and stores ``exp(v - M) / S``.

So a row crosses DDR twice on the way in, and VTCM no longer grows with it.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import dataclasses

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

#: Columns per chunk of a row too long for VTCM (32 KiB of f32 per slot).
CHUNK = 8192
#: The running max starts here: "minus infinity" that keeps ``exp(m_old - m_new)``
#: a number when a whole chunk is masked.
NEG_BIG = -1.0e30


@dataclasses.dataclass(frozen=True)
class Layout:
    """How :func:`make_kernel` holds the rows in VTCM."""

    #: Whole rows per DMA slot, or ``None`` when the rows go in chunks.
    block: int | None
    #: Columns per chunk, or ``None`` for whole rows.
    chunk: int | None
    #: VTCM bytes of the kernel.
    vtcm: int


def layout(
    rows: int,
    cols: int,
    *,
    mask: bool = False,
    mask_dtype: str = "float32",
    block: int | None = None,
    chunk: int | None = None,
    workers: int = 6,
    budget: int | None = None,
) -> Layout:
    """Whole rows, two per slot or else one, when they fit ``budget`` (default
    ``hxl.vtcm_budget()``); otherwise chunks of ``CHUNK`` columns.  ``block``
    or ``chunk`` fixes the choice."""
    if block is not None and chunk is not None:
        raise ValueError("give block (whole rows per slot) or chunk (columns), not both")
    budget = hxl.vtcm_budget() if budget is None else budget

    def whole_rows(b):
        per_worker = 2 * hxl.vtcm_bytes((b, cols), "float32", stages=2)
        if mask:
            per_worker += hxl.vtcm_bytes((b, cols), mask_dtype, stages=2)
        return Layout(b, None, workers * per_worker)

    def chunks(c):
        c = min(c, cols)
        rest = cols % c
        per_worker = 2 * hxl.vtcm_bytes((1, c), "float32", stages=2)
        shared = hxl.vtcm_bytes((2 * workers, 2 * hi.F32_LANES), "float32")
        if mask:
            per_worker += hxl.vtcm_bytes((1, c), mask_dtype, stages=2)
        if rest:
            shared += hxl.vtcm_bytes((1, rest), "float32")
            if mask:
                shared += hxl.vtcm_bytes((1, rest), mask_dtype)
        return Layout(None, c, shared + workers * per_worker)

    if block is not None:
        return whole_rows(block)
    if chunk is not None:
        return chunks(chunk)
    for b in (2, 1):
        if whole_rows(b).vtcm <= budget:
            return whole_rows(b)
    return chunks(CHUNK)


def make_kernel(
    rows: int,
    cols: int,
    *,
    scale: float = 1.0,
    mask: bool = False,
    mask_dtype: str = "float32",
    block: int | None = None,
    chunk: int | None = None,
    workers: int = 6,
    budget: int | None = None,
):
    """``Y = softmax(X * scale + M)`` along the last axis, ``rows x cols`` float32.

    ``M`` (if ``mask``) is ``mask_dtype``, float32 or float16.  The rows go
    whole or in chunks as :func:`layout` says for ``budget`` bytes of VTCM;
    ``block`` (whole rows per slot) or ``chunk`` (columns per chunk) fixes it.
    """
    plan = layout(
        rows,
        cols,
        mask=mask,
        mask_dtype=mask_dtype,
        block=block,
        chunk=chunk,
        workers=workers,
        budget=budget,
    )
    matrix = hxl.Tensor((rows, cols), "float32")
    mask_matrix = hxl.Tensor((rows, cols), mask_dtype)
    if plan.chunk is None:
        body = _whole_rows(rows, cols, scale, mask_dtype, plan.block, workers)
    else:
        body = _chunked(rows, cols, scale, mask_dtype, plan.chunk, workers)

    if mask:

        def softmax(X: matrix, M: mask_matrix, Y: matrix):
            body(X, Y, M)
    else:

        def softmax(X: matrix, Y: matrix):
            body(X, Y)

    return hxl.kernel()(softmax)


def _whole_rows(rows, cols, scale, mask_dtype, block, workers):
    """Each worker streams its share of the rows, ``block`` whole rows per slot."""

    def body(X, Y, M=None):
        hxl.device_entry(workers=workers)
        blocks = hi.row_blocks(rows, block)
        loads = [(hxl.vtcm((block, cols), "float32", stages=2, name="x"), blocks.of(X))]
        if M is not None:
            loads.append((hxl.vtcm((block, cols), mask_dtype, stages=2, name="m"), blocks.of(M)))
        y_slots = hxl.vtcm((block, cols), "float32", stages=2, name="y")

        def compute(t, ins, outs):
            y = outs[0]
            with hxl.serial(blocks.nrows(t)) as r:
                s = hi.splat_f32(scale)
                if M is None:
                    hi.row_map(lambda v: hi.mul_f32(v, s), y[r], [ins[0][r]])
                else:
                    hi.row_map(
                        lambda v, m: hi.add_f32(hi.mul_f32(v, s), m),
                        y[r],
                        [ins[0][r], ins[1][r]],
                        compute="float32",
                    )
                mx = hi.reduce_max_f32(hi.row_reduce(hi.max_f32, hi.splat_f32(-np.inf), [y[r]]))

                def exp_and_sum(acc, v):
                    e = hi.exp_f32(hi.sub_f32(v, mx))
                    return hi.add_f32(acc, e), e

                total = hi.reduce_sum_f32(
                    hi.row_reduce(exp_and_sum, hi.splat_f32(0.0), [y[r]], outs=[y[r]])
                )
                inv = hi.inverse_f32(total)
                hi.row_map(lambda v: hi.mul_f32(v, inv), y[r], [y[r]])

        hxl.stream(blocks.count, loads=loads, stores=[(y_slots, blocks.of(Y))], compute=compute)

    return body


def _chunked(rows, cols, scale, mask_dtype, chunk, workers):
    """The team shares each row, ``chunk`` columns at a time (module docstring)."""
    whole, rest = divmod(cols, chunk)
    width = hi.F32_LANES

    def body(X, Y, M=None):
        # Before the entry, the team's copies: per row parity and worker, the
        # running max (lanes 0-31) and sum (32-63); worker 0's columns past the chunks.
        states = hxl.vtcm((2 * workers, 2 * width), "float32", name="states")
        if rest:
            last_x = hxl.vtcm((1, rest), "float32", name="last_x")
            last_m = hxl.vtcm((1, rest), mask_dtype, name="last_m") if M is not None else None
        hxl.device_entry(workers=workers)
        # The shares from the last worker down: worker 0's ends where the rest starts.
        first, count = hi.split(whole, worker=workers - 1 - hxl.worker_id())
        x_slots = hxl.vtcm((1, chunk), "float32", stages=2, name="x")
        m_slots = hxl.vtcm((1, chunk), mask_dtype, stages=2, name="m") if M is not None else None
        y_slots = hxl.vtcm((1, chunk), "float32", stages=2, name="y")
        s, neg, zero = hi.splat_f32(scale), hi.splat_f32(NEG_BIG), hi.splat_f32(0.0)

        def logit(x, m=None):  # v = x * scale (+ mask)
            v = hi.mul_f32(x, s)
            return v if m is None else hi.add_f32(v, m)

        with hxl.serial(rows) as r:
            mine = states[(r % 2) * workers + hxl.worker_id()]
            mine.vstore(0, neg)
            mine.vstore(width, zero)

            def fold(views):  # the running max and sum, one more run of columns
                cm = hi.reduce_max_f32(
                    hi.row_reduce(
                        lambda acc, *xs: hi.max_f32(acc, logit(*xs)),
                        neg,
                        views,
                        compute="float32",
                    )
                )
                m_old = mine.vload(0)
                m_new = hi.max_f32(m_old, cm)
                total = hi.reduce_sum_f32(
                    hi.row_reduce(
                        lambda acc, *xs: hi.add_f32(acc, hi.exp_f32(hi.sub_f32(logit(*xs), m_new))),
                        zero,
                        views,
                        compute="float32",
                    )
                )
                rescale = hi.exp_f32(hi.sub_f32(m_old, m_new))
                mine.vstore(0, m_new)
                mine.vstore(width, hi.add_f32(hi.mul_f32(mine.vload(width), rescale), total))

            def window(tensor):
                return lambda t: hxl.rows(tensor, r, 1, cols=((first + t) * chunk, chunk))

            loads = [(x_slots, window(X))]
            if M is not None:
                loads.append((m_slots, window(M)))
            hxl.stream(count, loads=loads, compute=lambda t, ins, outs: fold([v[0] for v in ins]))
            if rest:
                lasts = [last_x] if M is None else [last_x, last_m]
                with hxl.leader():
                    hi.copy(hxl.rows(last_x), hxl.rows(X, r, 1, cols=(whole * chunk, rest)))
                    if M is not None:
                        hi.copy(hxl.rows(last_m), hxl.rows(M, r, 1, cols=(whole * chunk, rest)))
                    fold([v[0] for v in lasts])
            hxl.barrier()  # every worker's state of row r is written

            team = [states[(r % 2) * workers + w] for w in range(workers)]
            top = team[0].vload(0)
            for w in range(1, workers):
                top = hi.max_f32(top, team[w].vload(0))
            total = hi.mul_f32(team[0].vload(width), hi.exp_f32(hi.sub_f32(team[0].vload(0), top)))
            for w in range(1, workers):
                part = hi.exp_f32(hi.sub_f32(team[w].vload(0), top))
                total = hi.add_f32(total, hi.mul_f32(team[w].vload(width), part))
            inv = hi.inverse_f32(total)

            def normalize(out, views):
                hi.row_map(
                    lambda *xs: hi.mul_f32(hi.exp_f32(hi.sub_f32(logit(*xs), top)), inv),
                    out,
                    views,
                    compute="float32",
                )

            hxl.stream(
                count,
                loads=loads,
                stores=[(y_slots, window(Y))],
                compute=lambda t, ins, outs: normalize(outs[0][0], [v[0] for v in ins]),
            )
            if rest:  # worker 0 still holds the rest of the row
                with hxl.leader():
                    normalize(last_x[0], [v[0] for v in lasts])
                    hi.copy(hxl.rows(Y, r, 1, cols=(whole * chunk, rest)), hxl.rows(last_x))

    return body


def reference(X, M=None, scale: float = 1.0, **_):
    x = X.astype(np.float64) * scale
    if M is not None:
        x = x + M.astype(np.float64)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return {"Y": (e / e.sum(axis=1, keepdims=True)).astype(np.float32)}


def inputs(rows: int, cols: int, *, mask: bool = False, mask_dtype: str = "float32", seed: int = 0):
    rng = np.random.default_rng(seed)
    data = {"X": rng.standard_normal((rows, cols)).astype(np.float32) * 3}
    if mask:
        m = np.zeros((rows, cols), mask_dtype)
        m[np.triu_indices(rows, 1, cols)] = -np.inf  # causal mask
        data["M"] = m
    data["Y"] = np.zeros((rows, cols), np.float32)
    return data
