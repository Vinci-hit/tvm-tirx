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
"""The normalisations of a row and what llama.cpp fuses behind them.

``HTP_OP_RMS_NORM``, ``RMS_NORM_MUL``, ``RMS_NORM_MUL_ADD``,
``RMS_NORM_MUL_GLU``, ``NORM`` and ``L2_NORM`` of ``unary-ops.c`` (row
functions in ``hvx-norm.h``).  Every one of them is two numbers per row and
then a map of the row::

    y = (x - offset) * scale

=============== ================================== ===========
kind            scale                              offset
=============== ================================== ===========
rms_norm        ``1 / sqrt(mean(x^2) + eps)``      none
norm            ``1 / sqrt(var(x) + eps)``         ``mean(x)``
norm_one_pass   as ``norm``                        as ``norm``
l2_norm         ``1 / max(sqrt(sum(x^2)), eps)``   none
=============== ================================== ===========

so a kind is one row of :data:`NORMS`: the function that reduces a VTCM row
to its two numbers (:func:`~tvm_tirx.backend.hexagon.lite.idioms.row_reduce`)
and a numpy reference.  What follows the normalisation is a tail of the same
map, chosen when the kernel is made:

* ``weight``: ``* W``, one weight row for all rows (``"row"``, kept in shared
  VTCM), a few weight rows that repeat (an int: row ``r`` takes row ``r mod
  k``, llama.cpp's ``broadcast_src1``) or one per row (``"rows"``, streamed
  with ``X``);
* ``add``: ``+ B``, the residual of a post-norm block, a row per row of ``X``;
* ``glu``: ``Y = act(Z) * (the normalised row * W)``, the gate of a
  feed-forward block taken straight from the norm (any parameterless row of
  :data:`~tvm_tirx.backend.hexagon.kernels.glu.GLU`);
* ``scale``: a constant factor (a ``ggml_scale`` fused behind the norm),
  folded into the row's scale, so it costs one multiply per row.

``X``, ``W``, ``B``, ``Z`` and ``Y`` may each be float32 or float16: the row
loops compute in f32 and convert f16 rows on the way in and out.  llama.cpp
has a row function per combination of types (4 for ``RMS_NORM``, 8 with the
multiply, 16 with the add, and as many again for its wide-row mode) and runs
the GLU as a second pass over the output; here the types are arguments of one
loop and the tail is one pass.

The layer norm comes twice.  ``norm`` takes its variance about the mean, in a
second pass over the row, as ggml's CPU op does.  ``norm_one_pass`` is
llama.cpp's Hexagon row function (``hvx_fast_norm_f32``): the sum and the sum
of squares folded together, ``var = mean(x^2) - mean(x)^2``, 7 instructions a
vector where the two passes take 9.  That difference cancels when the mean is
large against the spread: for rows with a spread of 1 around 1000 the one
pass is off by up to 0.4 and the two passes by 1e-4, around 100 by 6e-3 and
1e-5 (in the harness, which computes qf32 as IEEE f32).

The team streams row blocks DDR -> VTCM -> HVX -> VTCM -> DDR through
double-buffered rings (``unary_thread_rms_norm_mul`` and its siblings).  Not
written: llama.cpp's second mode for rows too long for VTCM (two passes over
column tiles), and its v79 f16 sum of squares (``Wsf_vmpyacc_WsfVhfVhf``).
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.kernels.glu import GLU
from tvm_tirx.backend.hexagon.lite import idioms as hi

H = hxl.hvx

_FLOATS = ("float32", "float16", "bfloat16")


class Norm(NamedTuple):
    """One normalisation: ``y = (x - offset) * scale`` with two numbers per row.

    ``stat(x_row, n, eps)`` reduces a VTCM row of ``n`` elements to ``(scale,
    offset)``, f32 vectors with the number in every lane (``offset`` may be
    ``None``); ``ref(x, eps)`` is the same for a float64 matrix, as arrays of
    one column.
    """

    stat: Callable
    ref: Callable


def _sum_of_squares(x_row):
    squares = hi.row_reduce(
        lambda acc, v: hi.mac_qf32(acc, v, v), hi.zero(), [x_row], compute="float32"
    )
    return hi.reduce_sum_f32(hi.from_qf32(squares))


def _rms_stat(x_row, n, eps):
    mean = hi.mul_f32(_sum_of_squares(x_row), hi.splat_f32(1.0 / n))
    return hi.rsqrt_f32(hi.add_f32(mean, hi.splat_f32(eps))), None


def _norm_stat(x_row, n, eps):
    inv_n = hi.splat_f32(1.0 / n)
    total = hi.row_reduce(
        lambda acc, v: hi.let(H.Vqf32_vadd_Vqf32Vsf(acc, v)), hi.zero(), [x_row], compute="float32"
    )
    mean = hi.mul_f32(hi.reduce_sum_f32(hi.from_qf32(total)), inv_n)

    def centred_square(acc, v):
        d = hi.sub_f32(v, mean)
        return hi.mac_qf32(acc, d, d)

    squares = hi.row_reduce(centred_square, hi.zero(), [x_row], compute="float32")
    var = hi.mul_f32(hi.reduce_sum_f32(hi.from_qf32(squares)), inv_n)
    return hi.rsqrt_f32(hi.add_f32(var, hi.splat_f32(eps))), mean


def _norm_one_pass_stat(x_row, n, eps):
    def fold(acc, v):
        squares, total = acc
        return hi.mac_qf32(squares, v, v), hi.let(H.Vqf32_vadd_Vqf32Vsf(total, v))

    squares, total = hi.row_reduce(fold, (hi.zero(), hi.zero()), [x_row], compute="float32")
    inv_n = hi.splat_f32(1.0 / n)
    mean = hi.mul_f32(hi.reduce_sum_f32(hi.from_qf32(total)), inv_n)
    mean_sq = H.Vqf32_vmpy_VsfVsf(hi.reduce_sum_f32(hi.from_qf32(squares)), inv_n)
    # the subtraction cancels, so it stays in qf32 up to the eps (as llama.cpp's does)
    var = H.Vqf32_vsub_Vqf32Vqf32(mean_sq, H.Vqf32_vmpy_VsfVsf(mean, mean))
    spread = hi.from_qf32(H.Vqf32_vadd_Vqf32Vsf(var, hi.splat_f32(eps)))
    return hi.rsqrt_f32(spread), mean


def _l2_stat(x_row, n, eps):
    # 1 / max(sqrt(s), eps) == rsqrt(max(s, eps^2)), the form of llama.cpp's f16 row
    # function (its f32 one goes rsqrt, inverse, max, inverse)
    floor = np.float32(eps) * np.float32(eps)
    if not floor >= np.finfo(np.float32).tiny:
        raise ValueError(f"l2_norm: eps={eps} squared is not a normal float32")
    return hi.rsqrt_f32(hi.max_f32(_sum_of_squares(x_row), hi.splat_f32(float(floor)))), None


def _rms_ref(x, eps):
    return 1 / np.sqrt((x * x).mean(axis=1, keepdims=True) + eps), 0.0


def _norm_ref(x, eps):
    return 1 / np.sqrt(x.var(axis=1, keepdims=True) + eps), x.mean(axis=1, keepdims=True)


def _l2_ref(x, eps):
    return 1 / np.maximum(np.sqrt((x * x).sum(axis=1, keepdims=True)), eps), 0.0


NORMS = {
    "rms_norm": Norm(_rms_stat, _rms_ref),
    "norm": Norm(_norm_stat, _norm_ref),
    "norm_one_pass": Norm(_norm_one_pass_stat, _norm_ref),
    "l2_norm": Norm(_l2_stat, _l2_ref),
}


def _weight_rows(weight, rows: int) -> int:
    """How many rows ``W`` has: 0 for no weight, ``rows`` for one per row."""
    if weight is None:
        return 0
    if weight == "row":
        return 1
    if weight == "rows":
        return rows
    if isinstance(weight, bool) or not isinstance(weight, int):
        raise ValueError(
            f"weight is None, 'row', 'rows' or a number of weight rows, got {weight!r}"
        )
    if not 0 < weight <= rows or rows % weight:
        raise ValueError(f"{rows} rows are not a whole number of repeats of {weight} weight rows")
    return weight


def operands(
    rows: int,
    cols: int,
    *,
    weight="row",
    add: bool = False,
    glu: str | None = None,
    dtype: str = "float32",
    w_dtype: str = "float32",
    b_dtype: str | None = None,
    z_dtype: str | None = None,
    out_dtype: str | None = None,
):
    """The kernel's tensors in ABI order, name to ``(shape, dtype)``: ``X``, then ``W``,
    ``B``, ``Z`` as the options ask, then ``Y``.  ``B``, ``Z`` and ``Y`` take ``dtype``
    unless given their own."""
    if glu is not None:
        if glu not in GLU or GLU[glu].params:
            plain = sorted(name for name, op in GLU.items() if not op.params)
            raise ValueError(f"glu is one of {plain}, got {glu!r}")
        if add:
            raise ValueError("a norm kernel has an add or a GLU behind it, not both")
    w_rows = _weight_rows(weight, rows)
    row = (rows, cols)
    table = {"X": (row, dtype)}
    if w_rows:
        table["W"] = ((cols,) if weight == "row" else (w_rows, cols), w_dtype)
    if add:
        table["B"] = (row, b_dtype or dtype)
    if glu is not None:
        table["Z"] = (row, z_dtype or dtype)
    table["Y"] = (row, out_dtype or dtype)
    for name, (_, kind) in table.items():
        if kind not in _FLOATS:
            raise ValueError(f"{name} is float32, float16 or bfloat16, got {kind!r}")
    return table


def make_kernel(
    rows: int,
    cols: int,
    *,
    kind: str = "rms_norm",
    weight="row",
    add: bool = False,
    glu: str | None = None,
    eps: float = 1e-6,
    scale: float | None = None,
    block: int = 2,
    workers: int = 6,
    x_view=None,
    **dtypes,
):
    """Trace a norm of ``rows x cols``; the defaults are llama.cpp's ``rms_norm_mul``.

    ``kind`` is a row of :data:`NORMS`; ``weight``, ``add``, ``glu`` and
    ``scale`` choose the tail (see the module).  ``dtypes`` are ``dtype``
    (``X``), ``w_dtype``, ``b_dtype``, ``z_dtype`` and ``out_dtype``, each
    float32, float16 or bfloat16.  The kernel is named after what it does:
    ``rms_norm_mul_add``, ``l2_norm``, ...

    ``x_view=(parent_rows, group, stride, offset)``: ``X`` is a view of a
    ``parent_rows x cols`` tensor whose rows come in runs of ``group``, ``stride``
    rows apart from ``offset`` (ggml's strided ``q`` / ``k`` / ``v`` views of a
    fused projection, :meth:`~.idioms.RowBlocks.of_view`); ``X`` is the parent.
    """
    spec = NORMS[kind]
    table = operands(rows, cols, weight=weight, add=add, glu=glu, **dtypes)
    if x_view is not None:
        parent_rows, group, stride, offset = x_view
        if (rows - 1) // group * stride + offset + (rows - 1) % group >= parent_rows:
            raise ValueError(f"x_view {tuple(x_view)} reads past {parent_rows} parent rows")
        table["X"] = ((parent_rows, cols), table["X"][1])
    w_rows = _weight_rows(weight, rows)
    tail_names = [name for name in ("W", "B", "Z") if name in table]
    # a tensor with a row per row of X is streamed with it; fewer weight rows are shared
    streamed = ["X", *[name for name in tail_names if table[name][0] == (rows, cols)]]
    shared_weight = "W" in table and "W" not in streamed
    gate = GLU[glu].f32 if glu is not None else None

    def body(X, Y, W=None, B=None, Z=None):
        if shared_weight:
            w = hxl.vtcm(*table["W"], name="w")  # before the entry: the team's copy
        hxl.device_entry(workers=workers)
        if shared_weight:
            hi.copy_shared(hxl.rows(w, 0, w_rows), hxl.rows(W, 0, w_rows))
        blocks = hi.row_blocks(rows, block)

        def slots(name):
            return hxl.vtcm((block, cols), table[name][1], stages=2, name=name.lower())

        tensors = {"X": X, "W": W, "B": B, "Z": Z}

        def compute(t, ins, outs):
            loaded = dict(zip(streamed, ins))
            with hxl.serial(blocks.nrows(t)) as r:
                row = {name: view[r] for name, view in loaded.items()}
                if shared_weight:  # weight row r mod k
                    at = 0 if w_rows == 1 else hxl.floormod(blocks.row0(t) + r, w_rows)
                    row["W"] = w if weight == "row" else w[at]
                row_scale, offset = spec.stat(row["X"], cols, eps)
                if scale is not None:
                    row_scale = hi.mul_f32(row_scale, hi.splat_f32(scale))

                def tail(x, *more):
                    more = dict(zip(tail_names, more))
                    y = hi.mul_f32(x if offset is None else hi.sub_f32(x, offset), row_scale)
                    if "W" in more:
                        y = hi.mul_f32(y, more["W"])
                    if "B" in more:
                        y = hi.add_f32(y, more["B"])
                    if "Z" in more:
                        y = gate(more["Z"], y)
                    return y

                hi.row_map(
                    tail,
                    outs[0][r],
                    [row["X"], *[row[name] for name in tail_names]],
                    compute="float32",
                )

        def rows_of(name):
            if name == "X" and x_view is not None:
                return blocks.of_view(X, *x_view[1:])
            return blocks.of(tensors[name])

        hxl.stream(
            blocks.count,
            loads=[(slots(name), rows_of(name)) for name in streamed],
            stores=[(slots("Y"), blocks.of(Y))],
            compute=compute,
        )

    body.__name__ = kind + "".join(
        suffix for suffix, on in (("_mul", w_rows), ("_add", add), ("_glu", glu)) if on
    )
    abi = {name: hxl.Tensor(shape, dtype) for name, (shape, dtype) in table.items()}
    return hxl.kernel(operands=abi)(body)


def reference(
    kind: str = "rms_norm",
    *,
    eps: float = 1e-6,
    scale: float | None = None,
    glu: str | None = None,
    x_view=None,
    **_,
):
    """The numpy reference of ``make_kernel(rows, cols, **options)``, given the same
    options (float64 inside)."""
    spec = NORMS[kind]

    def ref(X, Y, W=None, B=None, Z=None, **_):
        if x_view is not None:  # the rows of the view, in order
            _, group, stride, offset = x_view
            r = np.arange(Y.shape[0])
            X = X[r // group * stride + offset + r % group]
        x = X.astype(np.float64)
        row_scale, offset = spec.ref(x, eps)
        y = (x - offset) * row_scale * (1.0 if scale is None else scale)
        if W is not None:  # weight row r mod k
            w = W.astype(np.float64).reshape(-1, x.shape[1])
            y = y * np.tile(w, (x.shape[0] // w.shape[0], 1))
        if B is not None:
            y = y + B.astype(np.float64)
        if Z is not None:
            y = GLU[glu].ref(Z.astype(np.float64), y)
        return {"Y": y.astype(Y.dtype)}

    return ref


#: The options of ``make_kernel`` that choose its tensors.
_TENSOR_OPTIONS = ("weight", "add", "glu", "dtype", "w_dtype", "b_dtype", "z_dtype", "out_dtype")


def inputs(rows: int, cols: int, seed: int = 0, **options):
    """Random operands for ``make_kernel(rows, cols, **options)``, given the same options."""
    rng = np.random.default_rng(seed)
    table = operands(rows, cols, **{k: v for k, v in options.items() if k in _TENSOR_OPTIONS})
    if options.get("x_view") is not None:
        table["X"] = ((options["x_view"][0], cols), table["X"][1])
    data = {
        name: rng.standard_normal(shape).astype(dtype)
        for name, (shape, dtype) in table.items()
        if name != "Y"
    }
    data["Y"] = np.zeros(*table["Y"])
    return data
