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
"""``roll`` (``HTP_OP_ROLL``, ``roll-ops.c``): ``Y = X`` shifted cyclically along its axes.

``Y[i, j] = X[(i - s1) mod rows, (j - s0) mod cols]``, numpy's
``np.roll(X, (s1, s0), axis=(0, 1))``.  The tensor is cut where it wraps:
two runs of rows times two runs of columns, each a window of ``X`` that
lands in a window of ``Y``.  That is llama.cpp's default path
(``roll_dma_contiguous``): four 2-D descriptors from one thread, DDR to DDR,
no VTCM, no HVX, no team.  ``hi.copy_wrapped`` writes them.

ggml's ``roll`` shifts each of four axes independently, which is not a
2-D roll of the tensor flattened to a matrix (``ne = [10, 5, 4, 3]`` with
shifts ``(3, -2, 1, -1)`` is not ``np.roll`` of a 60 x 10 matrix).
:func:`make_ggml_kernel` does it exactly: every batch ``(i2, i3)`` of ``Y`` is
the 2-D roll of batch ``(i2 - s2, i3 - s3)`` (mod) of ``X`` by ``(s1, s0)``,
four descriptors per batch, the batches unrolled at build time.  A shift on
one axis only is also one 2-D roll (:func:`ggml_single_axis`): with ``inner``
the elements below the axis, ``ne = [42, 512, 1, 1]`` shifted ``(4, 0, 0, 0)``
is ``make_kernel(512, 42, (0, 4))``.

Not covered: llama.cpp's per-thread VTCM path (``roll_thread``), which it
only takes when a graph is split over several devices.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi
from tvm_tirx.backend.hexagon.lite.memory import MAX_DMA_ROWS


def make_kernel(rows: int, cols: int, shift, *, dtype: str = "float32", block: int = MAX_DMA_ROWS):
    """``Y = np.roll(X, shift, axis=(0, 1))``: ``shift = (rows down, columns right)``.

    ``block`` is the rows per DMA descriptor (default: the descriptor's limit).
    """
    down, right = shift

    @hxl.kernel()
    def roll(X: hxl.Tensor((rows, cols), dtype), Y: hxl.Tensor((rows, cols), dtype)):
        hxl.device_entry(workers=1)  # nothing to compute: the DMA engine does the work
        hi.copy_wrapped(Y, X, origin=(-down, -right), block=block)

    return roll


def _ne4(ne, shift):
    ne, shift = list(ne) + [1] * (4 - len(ne)), list(shift) + [0] * (4 - len(shift))
    return [int(n) for n in ne], [int(s) % int(n) for s, n in zip(shift, ne)]


def ggml_single_axis(ne, shift):
    """``(rows, cols, (down, right))`` of :func:`make_kernel` for a ggml ``roll`` that
    shifts at most one axis, or ``None`` when it shifts more than one.

    Shifting axis ``k`` by ``s``: the rows are the axes above ``k``, a row holds
    axis ``k`` and everything below it, and the row rolls right by ``s`` times
    the elements below ``k``.
    """
    ne, shift = _ne4(ne, shift)
    axes = [k for k in range(4) if shift[k] != 0]
    if len(axes) > 1:
        return None
    k = axes[0] if axes else 0
    inner = int(np.prod(ne[:k]))
    return int(np.prod(ne[k + 1 :])), inner * ne[k], (0, shift[k] * inner)


def make_ggml_kernel(ne, shift, *, dtype: str = "float32", block: int = MAX_DMA_ROWS):
    """ggml's ``roll`` of a contiguous tensor ``ne`` by ``shift`` (both innermost axis first).

    A roll of at most one axis is :func:`make_kernel` on the matrix of
    :func:`ggml_single_axis` (pass the contiguous data with that shape).
    Otherwise ``X`` and ``Y`` are ``(ne3 * ne2 * ne1, ne0)`` matrices, ggml's
    memory order, and each of the ``ne2 * ne3`` batches is a 2-D roll of the
    batch it comes from.
    """
    single = ggml_single_axis(ne, shift)
    if single is not None:
        return make_kernel(*single, dtype=dtype, block=block)
    (n0, n1, n2, n3), (s0, s1, s2, s3) = _ne4(ne, shift)

    @hxl.kernel()
    def roll4(X: hxl.Tensor((n3 * n2 * n1, n0), dtype), Y: hxl.Tensor((n3 * n2 * n1, n0), dtype)):
        hxl.device_entry(workers=1)  # nothing to compute: the DMA engine does the work
        for i3 in range(n3):
            for i2 in range(n2):
                src = ((i3 - s3) % n3) * n2 + (i2 - s2) % n2
                dst = i3 * n2 + i2
                hi.copy_wrapped(
                    hxl.rows(Y, dst * n1, n1),
                    hxl.rows(X, src * n1, n1),
                    origin=(-s1, -s0),
                    block=block,
                )

    return roll4


def ggml_reference(X, *, shift):
    """ggml's ``roll`` on a numpy array in ggml's axis order reversed (``ne[3]`` first)."""
    shift = list(shift) + [0] * (X.ndim - len(shift))
    return np.roll(X, shift[: X.ndim], axis=tuple(range(X.ndim - 1, -1, -1)))


def inputs(rows: int, cols: int, *, dtype: str = "float32", seed: int = 0):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((rows, cols)) * 100).astype(dtype)
    return {"X": x, "Y": np.zeros_like(x)}


def reference(X, *, shift, **_):
    return {"Y": np.roll(X, shift, axis=(0, 1))}
