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
"""``repeat`` (``HTP_OP_REPEAT``, ``repeat-ops.c``): ``Y`` is ``X`` tiled.

``Y[i, j] = X[i mod rows, j mod cols]`` for a ``Y`` of ``rows * nr1`` by
``cols * nr0``: numpy's ``np.tile(X, (nr1, nr0))``.  ggml uses it to
broadcast, so ``X`` is often a single column or a short row, and a copy per
repetition would be a DMA job per few bytes.  Like llama.cpp
(``repeat_thread``), the kernel builds each result row in VTCM and moves it
out whole:

* rows of ``X`` stream into VTCM, a block at a time; a block is loaded once
  for each of the ``nr1`` places it goes to;
* one ``row_map`` copies a row to the start of its result row, converting
  f16 <-> f32 if the types differ;
* ``hi.repeat_row`` repeats that start along the row: unaligned ``vmemu``
  stores, since repetition ``k`` starts at element ``k * cols``.  It doubles
  what is in place, so the stores follow the row's length and not the unit,
  and a single element broadcast needs no special case (llama.cpp copies
  the unit ``nr0`` times and has a splat for the unit of one).

Not covered: rows too long for VTCM (llama.cpp's ``repeat_thread_tiled``,
which stages a part of the row and writes it ``nr0`` times with DMA).
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

#: One VTCM slot of result rows, as for the converting ``cpy``.
BLOCK_BYTES = 32 * 1024

DTYPES = ("float32", "float16")


def make_kernel(
    rows: int,
    cols: int,
    reps,
    *,
    dtype: str = "float32",
    out_dtype: str | None = None,
    block: int | None = None,
    workers: int = 6,
):
    """``Y = np.tile(X, reps)`` for a ``rows x cols`` ``X``: ``reps = (nr1, nr0)``.

    ``X`` is ``dtype``, ``Y`` ``out_dtype`` (or ``dtype``).  ``block`` is
    the rows of ``X`` per VTCM slot: by default what fills 32 KiB of result rows.
    """
    out_dtype = out_dtype or dtype
    if dtype not in DTYPES or out_dtype not in DTYPES:
        raise ValueError(f"repeat moves {DTYPES}, got {dtype!r} -> {out_dtype!r}")
    nr1, nr0 = reps
    if nr1 < 1 or nr0 < 1:
        raise ValueError(f"reps are at least 1, got {tuple(reps)}")
    pitch = hi.repeat_pitch(cols, nr0, out_dtype)  # room for the last unaligned store
    block = block or max(1, min(rows, BLOCK_BYTES // (pitch * np.dtype(out_dtype).itemsize)))
    n_blocks = -(-rows // block)
    convert = None if dtype == out_dtype else "float32"

    @hxl.kernel()
    def repeat(
        X: hxl.Tensor((rows, cols), dtype),
        Y: hxl.Tensor((rows * nr1, cols * nr0), out_dtype),
    ):
        hxl.device_entry(workers=workers)
        x_slots = hxl.vtcm((block, cols), dtype, stages=2, name="x")
        y_slots = hxl.vtcm((block, cols * nr0), out_dtype, stages=2, pitch=pitch, name="y")
        begin, count = hi.split(nr1 * n_blocks)

        def place(t):  # repetition along the rows, first row and rows of this worker's task t
            g = begin + t
            r0 = (g % n_blocks) * block
            return g // n_blocks, r0, block if rows % block == 0 else hxl.min(block, rows - r0)

        def src(t):
            _, r0, n = place(t)
            return hxl.rows(X, r0, n)

        def dst(t):
            k, r0, n = place(t)
            return hxl.rows(Y, k * rows + r0, n)

        def compute(t, ins, outs):
            with hxl.serial(place(t)[2]) as r:
                hi.row_map(lambda v: v, outs[0][r], [ins[0][r]], cols, compute=convert)
                hi.repeat_row(outs[0][r], cols, nr0)

        hxl.stream(count, loads=[(x_slots, src)], stores=[(y_slots, dst)], compute=compute)

    return repeat


def inputs(rows: int, cols: int, reps, *, dtype="float32", out_dtype=None, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((rows, cols)) * 100).astype(dtype)
    return {"X": x, "Y": np.zeros((rows * reps[0], cols * reps[1]), out_dtype or dtype)}


def reference(X, Y, **_):
    reps = (Y.shape[0] // X.shape[0], Y.shape[1] // X.shape[1])
    return {"Y": np.tile(X, reps).astype(Y.dtype)}
