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
"""Gated linear units, ``Y = act(x) * g`` (llama.cpp ``glu-ops.c``).

The feed-forward block of a transformer: ``x`` goes through an activation and
is multiplied by the gate ``g``.  ``swiglu`` (SiLU: the feed-forward of Llama
and Qwen), ``geglu`` (GELU: Gemma's) with ``geglu_quick`` and ``geglu_erf``
(the other two GELUs), ``reglu`` (ReLU), ``sigmoid``, and the two clamped
SwiGLUs: ``swiglu_oai`` (``x`` capped at ``limit``, ``g`` clamped to
``+-limit`` plus one, the sigmoid of ``alpha x``; gpt-oss, with 1.702 and 7)
and ``swiglu_clamp`` (the same caps, no ``alpha`` and no plus one).

``x`` and ``g`` are two tensors, or the two halves of each row of one tensor
(``halves=True``: ggml's one-input GLU, where a row is the concatenated
output of the up projection; ``swapped`` exchanges the halves).  Either way a
task is two DMA loads of ``cols`` elements per row and one store, so the
kernel is the binary element-wise kernel with other sources: for the halves,
two column windows of one tensor (``hxl.rows(XG, r0, n, cols=(c0, cols))``),
which the DMA engine reads with the tensor's row pitch as stride.

Each op is its activation's vector function and one more multiply, in one
pass over the row.  llama.cpp's f32 row functions make up to six passes
(``swiglu_oai``: min, clamp, add, scale, sigmoid, mul-mul, each a loop over
the row in VTCM).
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.kernels.elementwise import (
    UNARY,
    Op,
    _check_dtype,
    check_params,
    reference_values,
    vector_function,
)
from tvm_tirx.backend.hexagon.lite import idioms as hi


def _gated(activation: str) -> Op:
    """``act(x) * g`` for a unary op of :mod:`.elementwise`."""
    act = UNARY[activation]
    f16 = None
    if act.f16 is not None:

        def f16(x, g):
            return hi.mul_f16(act.f16(x), g)

    return Op(lambda x, g: hi.mul_f32(act.f32(x), g), lambda x, g: act.ref(x) * g, f16=f16)


def _capped(x, g, limit):
    """``min(x, limit)`` and ``g`` clamped to ``+-limit``, as the clamped SwiGLUs take them."""
    return hi.min_f32(x, hi.splat_f32(limit)), hi.clamp_f32(g, -limit, limit)


def _swiglu_oai(x, g, alpha, limit):
    x, g = _capped(x, g, limit)
    gate = hi.add_f32(g, hi.splat_f32(1.0))
    return hi.mul_f32(hi.mul_f32(x, hi.sigmoid_f32(hi.mul_f32(x, hi.splat_f32(alpha)))), gate)


def _swiglu_clamp(x, g, limit):
    x, g = _capped(x, g, limit)
    return hi.mul_f32(hi.silu_f32(x), g)


def _sigmoid(x):
    return UNARY["sigmoid"].ref(x)


def _swiglu_oai_ref(x, g, alpha, limit):
    x = np.minimum(x, limit)
    return x * _sigmoid(alpha * x) * (np.clip(g, -limit, limit) + 1)


def _swiglu_clamp_ref(x, g, limit):
    x = np.minimum(x, limit)
    return x * _sigmoid(x) * np.clip(g, -limit, limit)


GLU = {
    "swiglu": _gated("silu"),
    "swiglu_oai": Op(_swiglu_oai, _swiglu_oai_ref, params=("alpha", "limit")),
    "swiglu_clamp": Op(_swiglu_clamp, _swiglu_clamp_ref, params=("limit",)),
    "geglu": _gated("gelu"),
    "geglu_quick": _gated("gelu_quick"),
    "geglu_erf": _gated("gelu_erf"),
    "reglu": _gated("relu"),
    "sigmoid": _gated("sigmoid"),
}


def make_kernel(
    op: str,
    rows: int,
    cols: int,
    *,
    params=(),
    dtype: str = "float32",
    halves: bool = False,
    swapped: bool = False,
    block: int = 2,
    workers: int = 6,
):
    """``Y = act(x) * g``, ``rows x cols`` values of ``dtype``.

    ``X`` and ``G`` are two ``rows x cols`` tensors; with ``halves=True`` they
    are the two halves of each row of one ``rows x 2 cols`` tensor ``XG``,
    ``x`` first (``g`` first if ``swapped``).  ``params`` are the op's scalar
    parameters: ``(alpha, limit)`` for ``swiglu_oai``, ``(limit,)`` for
    ``swiglu_clamp``.
    """
    spec = GLU[op]
    _check_dtype(dtype)
    params = check_params(op, spec, params)
    if swapped and not halves:
        raise ValueError("swapped exchanges the halves of a row: it needs halves=True")
    fn, compute_in = vector_function(spec, (dtype,), params)

    def body(x_rows, g_rows, Y):
        """The stream; ``x_rows(blocks)`` / ``g_rows(blocks)`` give the two load sources."""
        hxl.device_entry(workers=workers)
        blocks = hi.row_blocks(rows, block)
        x_slots = hxl.vtcm((block, cols), dtype, stages=2, name="x")
        g_slots = hxl.vtcm((block, cols), dtype, stages=2, name="g")
        y_slots = hxl.vtcm((block, cols), dtype, stages=2, name="y")

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                hi.row_map(fn, outs[0][r], [ins[0][r], ins[1][r]], compute=compute_in)

        hxl.stream(
            blocks.count,
            loads=[(x_slots, x_rows(blocks)), (g_slots, g_rows(blocks))],
            stores=[(y_slots, blocks.of(Y))],
            compute=compute,
        )

    if halves:
        x0, g0 = (cols, 0) if swapped else (0, cols)

        @hxl.kernel()
        def glu(XG: hxl.Tensor((rows, 2 * cols), dtype), Y: hxl.Tensor((rows, cols), dtype)):
            body(
                lambda blocks: blocks.of(XG, cols=(x0, cols)),
                lambda blocks: blocks.of(XG, cols=(g0, cols)),
                Y,
            )

        return glu

    @hxl.kernel()
    def glu(
        X: hxl.Tensor((rows, cols), dtype),
        G: hxl.Tensor((rows, cols), dtype),
        Y: hxl.Tensor((rows, cols), dtype),
    ):
        body(lambda blocks: blocks.of(X), lambda blocks: blocks.of(G), Y)

    return glu


def reference(op: str, params=(), *, swapped: bool = False):
    """The numpy reference for either layout (it takes ``X`` and ``G``, or ``XG``)."""
    spec = GLU[op]

    def ref(Y, X=None, G=None, XG=None, **_):
        if XG is not None:
            cols = Y.shape[1]
            X, G = XG[:, :cols], XG[:, cols:]
            if swapped:
                X, G = G, X
        return {"Y": reference_values(spec, Y.dtype, [X, G], params)}

    return ref


def inputs(
    rows: int,
    cols: int,
    seed: int = 0,
    *,
    dtype: str = "float32",
    halves: bool = False,
    scale: float = 4.0,
):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((rows, cols)) * scale).astype(dtype)
    g = (rng.standard_normal((rows, cols)) * scale).astype(dtype)
    y = np.zeros((rows, cols), dtype)
    if halves:
        return {"XG": np.concatenate([x, g], axis=1), "Y": y}
    return {"X": x, "G": g, "Y": y}
