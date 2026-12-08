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
* f16 table, f32 output: each row streams through VTCM and HVX widens it
  (``get_rows_thread_flat``), as ``hxl.stream`` whose load address is
  data-dependent.

An index out of range is a bad DMA source: the harness reports the access
out of bounds for the inputs it runs, and ``symcheck`` reports any
data-dependent address as ``review``.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

CONVERSIONS = (("float32", "float32"), ("float16", "float16"), ("float16", "float32"))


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
    if dtype != out_dtype and cols % 64:
        raise ValueError(f"cols={cols} must be a multiple of 64 to convert f16 rows on HVX")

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

        def widen(t, ins, outs):
            for c in range(cols // 64):
                lo, hi_ = hi.f16_to_f32(ins[0].vload(0, 64 * c))
                outs[0].vstore(0, 64 * c, lo)
                outs[0].vstore(0, 64 * c + 32, hi_)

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
        "W": rng.standard_normal((n_src, cols)).astype(dtype),
        "Idx": rng.integers(0, n_src, n_idx).astype(np.int32),
        "Y": np.zeros((n_idx, cols), out_dtype or dtype),
    }


def reference(W, Idx, Y, **_):
    return {"Y": W[Idx].astype(Y.dtype)}
