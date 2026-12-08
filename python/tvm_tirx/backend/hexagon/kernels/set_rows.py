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
"""``set_rows`` (``HTP_OP_SET_ROWS``, ``set-rows-ops.c``): ``Y[Idx[i]] = X[i]``.

The mirror of ``get_rows``: there the source row of a DMA descriptor comes
from data, here the destination row does.  The index vector comes into shared
VTCM once, and the team splits the rows of ``X``.

* same type: one DDR -> DDR copy per row (``hxl.copies``), no VTCM hop and no
  HVX.  llama.cpp passes these rows through VTCM as well, with a plain copy
  in between;
* f32 <-> f16: each row streams through VTCM and HVX converts it, as
  ``hxl.stream`` whose store address is data-dependent.

The rows of ``Y`` that no index names keep what they held.  Two equal
indices are two DMA jobs that write one row.  When both are in flight at
once the harness reports a race, on one thread too (the model does not
order the jobs of a queue among themselves); when the first has landed
before the second is pushed, the later row stays.  An index out of range is
a bad DMA destination, reported out of bounds; ggml's CPU backend asserts
the range, llama.cpp's Hexagon backend skips such rows.

Not covered: quantizing the rows to Q8_0 (``hvx_quantize_row_q8_0_*``).
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

DTYPES = ("float32", "float16")


def make_kernel(
    n_dst: int,
    n_idx: int,
    cols: int,
    *,
    dtype: str = "float32",
    out_dtype: str | None = None,
    workers: int = 6,
    in_flight: int = 8,
):
    """``Y (n_dst x cols, out_dtype)[Idx] = X (n_idx x cols, dtype)``."""
    out_dtype = out_dtype or dtype
    if dtype not in DTYPES or out_dtype not in DTYPES:
        raise ValueError(f"set_rows moves {DTYPES}, got {dtype!r} -> {out_dtype!r}")

    @hxl.kernel()
    def set_rows(
        X: hxl.Tensor((n_idx, cols), dtype),
        Idx: hxl.Tensor((n_idx,), "int32"),
        Y: hxl.Tensor((n_dst, cols), out_dtype),
    ):
        idx = hxl.vtcm((n_idx,), "int32", name="idx")  # shared by the team
        hxl.device_entry(workers=workers)
        hi.copy_shared(hxl.rows(idx), hxl.rows(Idx))
        begin, count = hi.split(n_idx)

        def row_of(t):  # the row of Y that row begin + t of X goes to, read from VTCM
            return hxl.rows(Y, idx.load(begin + t), 1)

        def src(t):
            return hxl.rows(X, begin + t, 1)

        if dtype == out_dtype:
            hxl.copies(count, dst=row_of, src=src, in_flight=in_flight)
            return

        x_slots = hxl.vtcm((1, cols), dtype, stages=2, name="x")
        y_slots = hxl.vtcm((1, cols), out_dtype, stages=2, name="y")

        def convert(t, ins, outs):
            hi.row_map(lambda v: v, outs[0][0], [ins[0][0]], compute="float32")

        hxl.stream(count, loads=[(x_slots, src)], stores=[(y_slots, row_of)], compute=convert)

    return set_rows


def inputs(n_dst: int, n_idx: int, cols: int, *, dtype="float32", out_dtype=None, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "X": rng.standard_normal((n_idx, cols)).astype(dtype),
        "Idx": rng.permutation(n_dst)[:n_idx].astype(np.int32),  # no row twice
        "Y": rng.standard_normal((n_dst, cols)).astype(out_dtype or dtype),
    }


def reference(X, Idx, Y, **_):
    out = Y.copy()
    out[Idx] = X.astype(Y.dtype)
    return {"Y": out}
