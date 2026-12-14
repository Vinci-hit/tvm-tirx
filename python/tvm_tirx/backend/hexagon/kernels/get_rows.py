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
"""``get_rows`` (``HTP_OP_GET_ROWS``, ``get-rows-ops.c``): ``Y[i] = W[Idx[i]]``.

The rows to read depend on data, which is the whole point of the op: the
index vector comes into shared VTCM once, and every DMA descriptor takes its
source row from a scalar load of it.  The team splits the output rows.

* same type: one DDR -> DDR copy per row, no VTCM hop and no HVX
  (``get_rows_thread_sametype``), as ``hxl.copies``;
* f16, bf16 or f8 (e4m3) table, f32 output: each row streams through VTCM
  and HVX widens it (``get_rows_thread_flat``), as ``hxl.stream`` whose load
  address is data-dependent.  An f8 vector holds 128 values: two f16 vectors
  (:func:`~tvm_tirx.backend.hexagon.lite.idioms.f16_from_f8_e4m3`, exact),
  four f32 ones.  ggml's f8 NaN (``0x7f``) comes out as 480 there.

An index out of range is a bad DMA source: the harness reports the access
out of bounds for the inputs it runs, and ``symcheck`` reports any
data-dependent address as ``review``.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

#: ggml's ``GGML_TYPE_F8_E4M3``: 4 exponent bits (bias 7), 3 mantissa bits, no infinity.
F8 = "float8_e4m3fn"

CONVERSIONS = (
    ("float32", "float32"),
    ("float16", "float16"),
    ("bfloat16", "bfloat16"),
    (F8, F8),
    ("float16", "float32"),
    ("bfloat16", "float32"),
    (F8, "float32"),
)

#: f8 values per HVX vector.
F8_LANES = 128


def widen_f8_row(dst, src, n: int):
    """``dst[:n] = src[:n]``: a VTCM row of f8 (e4m3) values to a row of f32 ones.

    Per 128 values: one ``vmem`` load, :func:`~.idioms.f16_from_f8_e4m3` (two f16
    vectors), :func:`~.idioms.f16_to_f32` on each, four stores, the last ones of
    the row masked.  Whole vectors in a serial loop, then the tail.
    """

    def chunk(c, count):
        halves = hi.f16_from_f8_e4m3(src.vload(c))
        parts = [part for half in halves for part in hi.f16_to_f32(half)]
        for p, part in enumerate(parts):
            left = count - hi.F32_LANES * p
            if left > 0:
                dst.vstore(c + hi.F32_LANES * p, part, count=left if left < hi.F32_LANES else None)

    full, tail = divmod(n, F8_LANES)
    if full:
        with hxl.serial(full) as i:
            chunk(i * F8_LANES, F8_LANES)
    if tail:
        chunk(full * F8_LANES, tail)


def make_kernel(
    n_src: int,
    n_idx: int,
    cols: int,
    *,
    dtype: str = "float32",
    out_dtype: str | None = None,
    workers: int = 6,
    in_flight: int = 8,
):
    """``Y (n_idx x cols, out_dtype) = W (n_src x cols, dtype)[Idx]``."""
    out_dtype = out_dtype or dtype
    if (dtype, out_dtype) not in CONVERSIONS:
        raise ValueError(f"get_rows {dtype} -> {out_dtype}: supported are {CONVERSIONS}")

    @hxl.kernel()
    def get_rows(
        W: hxl.Tensor((n_src, cols), dtype),
        Idx: hxl.Tensor((n_idx,), "int32"),
        Y: hxl.Tensor((n_idx, cols), out_dtype),
    ):
        idx = hxl.vtcm((n_idx,), "int32", name="idx")  # shared by the team
        hxl.device_entry(workers=workers)
        hi.copy_shared(hxl.rows(idx), hxl.rows(Idx))
        begin, count = hi.split(n_idx)

        def row_of(t):  # the source row of output row begin + t, read from VTCM
            return hxl.rows(W, idx.load(begin + t), 1)

        if dtype == out_dtype:
            hxl.copies(
                count, dst=lambda t: hxl.rows(Y, begin + t, 1), src=row_of, in_flight=in_flight
            )
            return

        w_slots = hxl.vtcm((1, cols), dtype, stages=2, name="w")
        y_slots = hxl.vtcm((1, cols), out_dtype, stages=2, name="y")

        def widen(t, ins, outs):  # the cpy row loop: f16 or bf16 in, f32 out, any width
            if dtype == F8:
                widen_f8_row(outs[0][0], ins[0][0], cols)
            else:
                hi.row_map(lambda v: v, outs[0][0], [ins[0][0]], compute="float32")

        hxl.stream(
            count,
            loads=[(w_slots, row_of)],
            stores=[(y_slots, lambda t: hxl.rows(Y, begin + t, 1))],
            compute=widen,
        )

    return get_rows


def inputs(n_src: int, n_idx: int, cols: int, *, dtype="float32", out_dtype=None, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "W": (rng.standard_normal((n_src, cols)) * 4).astype(dtype),
        "Idx": rng.integers(0, n_src, n_idx).astype(np.int32),
        "Y": np.zeros((n_idx, cols), out_dtype or dtype),
    }


def reference(W, Idx, Y, **_):
    return {"Y": W[Idx].astype(Y.dtype)}
