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

ggml's ``set_rows`` is batched: ``X.ne = [cols, n_idx, ne2, ne3]`` writes
into ``Y.ne = [cols, n_dst, ne2, ne3]``, and the indices of batch ``b`` are
rows *of that batch*.  With ``batches = ne2 * ne3`` the kernel sees ``X`` as
``(batches * n_idx, cols)`` and ``Y`` as ``(batches * n_dst, cols)``, and row
``j`` of batch ``b`` goes to ``Y`` row ``b * n_dst + Idx[...]``.  Handing the
flattened tensors to the unbatched kernel instead would write every batch
into the first ``n_dst`` rows (``Y.ne = [1, 8, 1, 3]``, local rows 0 and 1 in
each batch must land in global rows 0, 1, 8, 9, 16, 17).  The index tensor
may broadcast over the batches as in ggml (``idx.ne = [n_idx, ne11, ne12]``
with ``ne2 % ne11 == 0`` and ``ne3 % ne12 == 0``): ``idx_batches = (ne11,
ne12)``.  An index outside its batch lands in another batch, which the bounds
check does not see; the reference rejects it.

Not covered: int64 indices (ggml's default ``I64``; narrow them to int32 on
the host or add the type), quantizing the rows to Q8_0 (``hvx_quantize_row_q8_0_*``).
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
    batches=1,
    idx_batches=None,
):
    """``Y (n_dst x cols, out_dtype)[Idx] = X (n_idx x cols, dtype)``, per batch.

    ``batches`` is the number of batches, or ggml's ``(ne2, ne3)``; ``X`` is
    ``(batches * n_idx, cols)``, ``Y`` is ``(batches * n_dst, cols)``.
    ``idx_batches = (ne11, ne12)`` are the index tensor's batch axes, which
    broadcast over ``(ne2, ne3)`` (default: the same, one index row per batch);
    ``Idx`` is ``(ne11 * ne12 * n_idx,)``.
    """
    out_dtype = out_dtype or dtype
    ne2, ne3 = (batches, 1) if isinstance(batches, int) else tuple(batches)
    ne11, ne12 = (ne2, ne3) if idx_batches is None else tuple(idx_batches)
    if ne2 % ne11 or ne3 % ne12:
        raise ValueError(f"index batches {(ne11, ne12)} do not broadcast to {(ne2, ne3)}")
    n_batch, n_idx_all = ne2 * ne3, ne11 * ne12 * n_idx
    n_src = n_batch * n_idx
    if dtype not in DTYPES or out_dtype not in DTYPES:
        raise ValueError(f"set_rows moves {DTYPES}, got {dtype!r} -> {out_dtype!r}")

    @hxl.kernel()
    def set_rows(
        X: hxl.Tensor((n_src, cols), dtype),
        Idx: hxl.Tensor((n_idx_all,), "int32"),
        Y: hxl.Tensor((n_batch * n_dst, cols), out_dtype),
    ):
        idx = hxl.vtcm((n_idx_all,), "int32", name="idx")  # shared by the team
        hxl.device_entry(workers=workers)
        hi.copy_shared(hxl.rows(idx), hxl.rows(Idx))
        begin, count = hi.split(n_src)

        def idx_of(g):  # where row g of X finds its index
            if n_batch == 1:
                return g
            b, j = g // n_idx, g % n_idx
            b2, b3 = b % ne2, b // ne2
            return ((b3 % ne12) * ne11 + b2 % ne11) * n_idx + j

        def row_of(t):  # the row of Y that row begin + t of X goes to, read from VTCM
            g = begin + t
            if n_batch == 1:
                return hxl.rows(Y, idx.load(g), 1)
            return hxl.rows(Y, (g // n_idx) * n_dst + idx.load(idx_of(g)), 1)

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


def ggml_inputs(n_dst, n_idx, cols, batches, idx_batches=None, *, dtype="float32", seed=0):
    """Batched inputs: each index row a choice of distinct rows of one batch."""
    ne2, ne3 = (batches, 1) if isinstance(batches, int) else tuple(batches)
    ne11, ne12 = (ne2, ne3) if idx_batches is None else tuple(idx_batches)
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.permutation(n_dst)[:n_idx] for _ in range(ne11 * ne12)])
    return {
        "X": rng.standard_normal((ne2 * ne3 * n_idx, cols)).astype(dtype),
        "Idx": idx.astype(np.int32),
        "Y": rng.standard_normal((ne2 * ne3 * n_dst, cols)).astype(dtype),
    }


def ggml_reference(X, Idx, Y, *, n_dst, n_idx, batches, idx_batches=None, **_):
    """ggml's ``ggml_set_rows`` loop (``ggml-cpu/ops.cpp``) over flattened batches."""
    ne2, ne3 = (batches, 1) if isinstance(batches, int) else tuple(batches)
    ne11, ne12 = (ne2, ne3) if idx_batches is None else tuple(idx_batches)
    out = Y.copy()
    for i3 in range(ne3):
        for i2 in range(ne2):
            b = i3 * ne2 + i2
            ib = (i3 % ne12) * ne11 + i2 % ne11
            for j in range(n_idx):
                r = int(Idx[ib * n_idx + j])
                if not 0 <= r < n_dst:
                    raise ValueError(f"index {r} of batch {b} is outside 0..{n_dst - 1}")
                out[b * n_dst + r] = X[b * n_idx + j].astype(Y.dtype)
    return {"Y": out}


def reference(X, Idx, Y, **_):
    out = Y.copy()
    out[Idx] = X.astype(Y.dtype)
    return {"Y": out}
