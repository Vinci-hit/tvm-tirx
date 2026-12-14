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
"""Element-wise unary and binary ops (llama.cpp ``unary-ops.c`` / ``binary-ops.c``).

Both are one ``hxl.stream`` over row blocks plus one ``row_map`` per row; only
the per-vector function differs.  This is the shape of most of ggml-hexagon:
the unary ops, the binary ops, glu, scale, clamp and cpy differ only in that
function and in how many rows are streamed in.  So an op is one line of a
table: the function on vectors (an idiom, or a few of them) and the numpy
reference the harness compares with.

Rows may have any length (the last vector of a row is stored masked) and be
float32 or float16.  The table's ``f32`` function runs whatever the rows hold
(``compute="float32"``: f16 rows are widened and narrowed around it, as in
llama.cpp's f16 paths through f32); ``cpy`` is the identity, so a type change
is all it does.  Where an op has an ``f16`` function and every row is f16, that
one runs instead, on 64 lanes per instruction and with no conversion: the
sign-bit and compare ops, ``sqr``, and ``add`` / ``sub`` / ``mul`` with v79's
IEEE half arithmetic.

A unary op may be fused with a scale and bias on either side
(``make_unary(..., pre=, post=)``: ``post_scale * op(pre_scale * x + pre_bias)
+ post_bias``, llama.cpp's ``HTP_UNARY_FLAG_SCALE_BIAS``).  Here that is the
same kernel with a longer vector function; llama.cpp generates a second row
function per op and type for it.

``make_binary(..., broadcast=True)`` takes a single-row ``B`` (ggml's
``ne11 == 1`` broadcast): it is copied once to shared VTCM, like the weight
of ``rms_norm_mul``.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

H = hxl.hvx

#: The largest finite f16: what a saturated result is clamped to.
F16_MAX = 65504.0


class Op(NamedTuple):
    """One element-wise op.

    ``f32(*vectors, *params)`` computes it on f32 vectors and ``ref`` is the
    same in numpy.  ``f16``, if the op has one, computes it on f16 vectors
    directly.  ``params`` names the op's scalar parameters (ggml's
    ``op_params``), Python floats when the kernel is made.  ``saturate``: an
    f16 result is clamped to the largest finite f16 before it is narrowed (the
    ops llama.cpp clamps: the result can leave the f16 range).  ``positive``:
    defined for positive inputs only.
    """

    f32: Callable
    ref: Callable
    f16: Callable | None = None
    params: tuple = ()
    saturate: bool = False
    positive: bool = False


def _exp(x):
    """``exp`` as llama.cpp's op has it: ``+inf`` past the largest finite result."""
    overflows = H.Q_vcmp_gt_VsfVsf(x, hi.splat_f32(88.7228))
    return H.V_vmux_QVV(overflows, hi.splat_f32(math.inf), hi.exp_f32(x))


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _gelu(x):  # ggml's GELU: the tanh approximation
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * x * (1 + 0.044715 * x * x)))


_erf = np.vectorize(math.erf, otypes=[np.float64])

UNARY = {
    "cpy": Op(lambda x: x, lambda x: x, f16=lambda x: x),
    "neg": Op(hi.neg_f32, np.negative, f16=hi.neg_f16),
    "abs": Op(hi.abs_f32, np.abs, f16=hi.abs_f16),
    "sgn": Op(hi.sgn_f32, np.sign),
    "step": Op(hi.step_f32, lambda x: np.where(x > 0, 1.0, 0.0), f16=hi.step_f16),
    "ceil": Op(hi.ceil_f32, np.ceil),
    "relu": Op(hi.relu_f32, lambda x: np.maximum(x, 0), f16=hi.relu_f16),
    "sqr": Op(lambda x: hi.mul_f32(x, x), np.square, f16=lambda x: hi.mul_f16(x, x)),
    "sqrt": Op(hi.sqrt_f32, np.sqrt, positive=True),
    "log": Op(hi.log_f32, np.log, positive=True),
    "exp": Op(_exp, np.exp, saturate=True),
    "sigmoid": Op(hi.sigmoid_f32, _sigmoid),
    "silu": Op(hi.silu_f32, lambda x: x * _sigmoid(x)),
    "tanh": Op(hi.tanh_f32, np.tanh),
    "gelu": Op(hi.gelu_f32, _gelu),
    "gelu_quick": Op(hi.gelu_quick_f32, lambda x: x * _sigmoid(1.702 * x)),
    "gelu_erf": Op(
        hi.gelu_erf_f32, lambda x: 0.5 * x * (1 + _erf(x / math.sqrt(2))), saturate=True
    ),
    "softplus": Op(hi.softplus_f32, lambda x: np.logaddexp(0, x), saturate=True),
    "clamp": Op(hi.clamp_f32, np.clip, f16=hi.clamp_f16, params=("min", "max")),
    "leaky_relu": Op(
        hi.leaky_relu_f32,
        lambda x, slope: np.where(x > 0, x, slope * x),
        params=("slope",),
        saturate=True,
    ),
    "scale": Op(
        hi.scale_offset_f32, lambda x, scale, bias: x * scale + bias, params=("scale", "bias")
    ),
}


def _div(a, b):  # llama.cpp's guarded inverse: a division by zero gives 0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b == 0, 0.0, a / b)


BINARY = {
    "add": Op(hi.add_f32, np.add, f16=hi.add_f16),
    "sub": Op(hi.sub_f32, np.subtract, f16=hi.sub_f16),
    "mul": Op(hi.mul_f32, np.multiply, f16=hi.mul_f16),
    "div": Op(hi.div_f32, _div),
}

DTYPES = ("float32", "float16", "bfloat16")


def _check_dtype(*dtypes):
    for dtype in dtypes:
        if dtype not in DTYPES:
            raise ValueError(f"element-wise rows are float32, float16 or bfloat16, got {dtype!r}")


def check_params(op: str, spec: Op, params):
    """``params`` as a tuple of floats, one per parameter of the op."""
    params = tuple(float(p) for p in params)
    if len(params) != len(spec.params):
        names = ", ".join(spec.params) or "no parameters"
        raise ValueError(f"{op} takes ({names}), got {len(params)} value(s)")
    return params


def vector_function(spec: Op, dtypes, params=(), *, pre=None, post=None):
    """The function ``row_map`` runs for ``spec`` on rows of ``dtypes``, and its ``compute``.

    ``dtypes`` are the rows' types, the output's last.  All f16 and an op with
    an ``f16`` function (and nothing fused): that function, on the vectors as
    loaded.  Otherwise the ``f32`` function between the fused ``pre`` and
    ``post`` (``(scale, bias)`` each), clamped to the f16 range if the output
    is f16 and the op saturates or is fused, run with ``compute="float32"``.
    """
    fused = pre is not None or post is not None
    if spec.f16 is not None and set(dtypes) == {"float16"} and not fused:
        return (lambda *vectors: spec.f16(*vectors, *params)), None
    saturate = dtypes[-1] == "float16" and (spec.saturate or fused)

    def fn(x, *rest):
        if pre is not None:
            x = hi.scale_offset_f32(x, *pre)
        y = spec.f32(x, *rest, *params)
        if post is not None:
            y = hi.scale_offset_f32(y, *post)
        return hi.clamp_f16_f32(y) if saturate else y

    return fn, "float32"


def make_unary(
    op: str,
    rows: int,
    cols: int,
    *,
    params=(),
    pre=None,
    post=None,
    dtype: str = "float32",
    out_dtype: str | None = None,
    block: int = 2,
    workers: int = 6,
):
    """``Y = op(X)``, ``rows x cols``: ``X`` is ``dtype``, ``Y`` ``out_dtype`` (or ``dtype``).

    ``params`` are the op's scalar parameters (``clamp``: min and max;
    ``leaky_relu``: the slope; ``scale``: scale and bias).  ``pre`` and ``post``
    are ``(scale, bias)`` pairs fused before and after the op.
    """
    spec = UNARY[op]
    out_dtype = out_dtype or dtype
    _check_dtype(dtype, out_dtype)
    params = check_params(op, spec, params)
    fn, compute_in = vector_function(spec, (dtype, out_dtype), params, pre=pre, post=post)

    @hxl.kernel()
    def unary(X: hxl.Tensor((rows, cols), dtype), Y: hxl.Tensor((rows, cols), out_dtype)):
        hxl.device_entry(workers=workers)
        x_slots = hxl.vtcm((block, cols), dtype, stages=2, name="x")
        y_slots = hxl.vtcm((block, cols), out_dtype, stages=2, name="y")
        blocks = hi.row_blocks(rows, block)

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                hi.row_map(fn, outs[0][r], [ins[0][r]], compute=compute_in)

        hxl.stream(
            blocks.count,
            loads=[(x_slots, blocks.of(X))],
            stores=[(y_slots, blocks.of(Y))],
            compute=compute,
        )

    return unary


def make_binary(
    op: str,
    rows: int,
    cols: int,
    *,
    dtype: str = "float32",
    broadcast: bool = False,
    block: int = 2,
    workers: int = 6,
):
    """``C = op(A, B)`` on ``dtype`` rows; ``B`` is ``rows x cols``, or one row if ``broadcast``."""
    _check_dtype(dtype)
    fn, compute_in = vector_function(BINARY[op], (dtype,))
    b_shape = (cols,) if broadcast else (rows, cols)

    @hxl.kernel()
    def binary(
        A: hxl.Tensor((rows, cols), dtype),
        B: hxl.Tensor(b_shape, dtype),
        C: hxl.Tensor((rows, cols), dtype),
    ):
        b_row = hxl.vtcm((cols,), dtype, name="b_row") if broadcast else None  # shared
        hxl.device_entry(workers=workers)
        if broadcast:
            hi.copy_shared(hxl.rows(b_row), hxl.rows(B))
        blocks = hi.row_blocks(rows, block)
        loads = [(hxl.vtcm((block, cols), dtype, stages=2, name="a"), blocks.of(A))]
        if not broadcast:
            loads.append((hxl.vtcm((block, cols), dtype, stages=2, name="b"), blocks.of(B)))
        c_slots = hxl.vtcm((block, cols), dtype, stages=2, name="c")

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                b = b_row if broadcast else ins[1][r]
                hi.row_map(fn, outs[0][r], [ins[0][r], b], compute=compute_in)

        hxl.stream(blocks.count, loads=loads, stores=[(c_slots, blocks.of(C))], compute=compute)

    return binary


def reference_values(spec: Op, out_dtype, inputs, params=(), *, pre=None, post=None):
    """What :func:`vector_function` computes, in numpy: float64 in, ``out_dtype`` out."""
    x, *rest = (np.asarray(v, np.float64) for v in inputs)
    fused = pre is not None or post is not None
    with np.errstate(over="ignore"):
        if pre is not None:
            x = x * pre[0] + pre[1]
        y = spec.ref(x, *rest, *params)
        if post is not None:
            y = y * post[0] + post[1]
        if np.dtype(out_dtype) == np.float16 and (spec.saturate or fused):
            y = np.clip(y, -F16_MAX, F16_MAX)
        return np.asarray(y).astype(out_dtype)


def unary_reference(op, params=(), *, pre=None, post=None):
    spec = UNARY[op]
    return lambda X, Y, **_: {"Y": reference_values(spec, Y.dtype, [X], params, pre=pre, post=post)}


def binary_reference(op):
    spec = BINARY[op]
    return lambda A, B, C, **_: {"C": reference_values(spec, C.dtype, [A, B])}


def unary_inputs(
    rows: int,
    cols: int,
    seed: int = 0,
    *,
    op: str | None = None,
    dtype="float32",
    out_dtype=None,
    scale: float = 4.0,
):
    """Normal values times ``scale``; their magnitudes (plus 0.01) for a ``positive`` op."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, cols)) * scale
    if op is not None and UNARY[op].positive:
        x = np.abs(x) + 0.01
    return {"X": x.astype(dtype), "Y": np.zeros((rows, cols), out_dtype or dtype)}


def binary_inputs(
    rows: int, cols: int, *, broadcast: bool = False, seed: int = 0, dtype: str = "float32"
):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((rows, cols)).astype(dtype)
    b = rng.standard_normal((cols,) if broadcast else (rows, cols)).astype(dtype)
    return {"A": a, "B": b, "C": np.zeros_like(a)}
