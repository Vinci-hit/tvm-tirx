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
"""Rotary position embedding (``HTP_OP_ROPE``, ``rope-ops.c``), f32.

ggml's layout: ``X`` is ``n_tokens x n_heads`` rows of ``d`` (one row per head
of a token), ``Pos`` one position per token.  Pair ``i`` of a row turns by
``theta_i = pos * freq_i`` with ``freq_i = base^(-2i/d)``:

* ``mode="normal"``: pairs are adjacent elements ``(x[2i], x[2i+1])``; a
  ``vdeal`` of words splits 64 elements into evens and odds and a ``vshuff``
  puts them back (``hvx_rope_f32_aa``);
* ``mode="neox"``: pairs are ``(x[i], x[i + d/2])``, the two halves of the row
  (``hvx_rope_neox_f32_aa``).

Like llama.cpp, a worker computes the token's ``[cos | sin]`` cache once per
token, 32 pairs per ``sincos``, then rotates every head of the token with it;
tokens stream through VTCM, ``n_heads`` rows at a time.  The frequencies are
constants of the kernel: ``d/64`` vector literals (``hi.const_vec``), which the
compiler keeps in the object's constant data like llama.cpp's static tables.
A model's own frequencies (ggml's ``freq_factors`` already multiplied in) go
in as ``freq``.  YaRN scaling, partial rotation and M-RoPE are not covered.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi

MODES = ("normal", "neox")


def make_kernel(
    n_tokens: int,
    n_heads: int,
    d: int,
    *,
    mode: str = "normal",
    freq=None,
    workers: int = 6,
    shared_cache: bool = False,
):
    """``Y = rope(X, Pos)`` for ``n_tokens`` tokens of ``n_heads`` heads of size ``d``.

    ``freq`` is the ``d/2`` frequencies, by default :func:`frequencies`.
    ``shared_cache=True`` plants a bug: one cos/sin cache for the whole team
    (allocated before ``device_entry``), which the harness reports as a race.
    """
    if mode not in MODES:
        raise ValueError(f"unknown rope mode {mode!r}; expected one of {MODES}")
    if d % 64:
        raise ValueError(f"d={d} must be a multiple of 64 (32 pairs per vector)")
    blocks, half = d // 64, d // 2
    freq = frequencies(d) if freq is None else np.asarray(freq, np.float32)
    if freq.shape != (half,):
        raise ValueError(f"rope of d={d} takes {half} frequencies, got {freq.shape}")

    @hxl.kernel()
    def rope(
        X: hxl.Tensor((n_tokens * n_heads, d), "float32"),
        Pos: hxl.Tensor((n_tokens,), "int32"),
        Y: hxl.Tensor((n_tokens * n_heads, d), "float32"),
    ):
        pos = hxl.vtcm((n_tokens,), "int32", name="pos")  # shared by the team
        if shared_cache:
            cache = hxl.vtcm((blocks, 64), "float32", name="cache")
        hxl.device_entry(workers=workers)
        hi.copy_shared(hxl.rows(pos), hxl.rows(Pos))
        x_slots = hxl.vtcm((n_heads, d), "float32", stages=2, name="x")
        y_slots = hxl.vtcm((n_heads, d), "float32", stages=2, name="y")
        if not shared_cache:
            cache = hxl.vtcm((blocks, 64), "float32", name="cache")  # per block [cos | sin]
        table = [  # 32 frequencies per vector literal
            hi.const_vec(freq[32 * b : 32 * b + 32].tolist(), "float32", name=f"freq{b}")
            for b in range(blocks)
        ]
        begin, count = hi.split(n_tokens)

        def compute(t, ins, outs):
            (x,), (y,) = ins, outs
            p = hi.splat_f32(hxl.Cast("float32", pos.load(begin + t)))
            for b in range(blocks):  # this token's cos/sin, 32 pairs at a time
                c, s = hi.sincos_f32(hi.mul_f32(p, table[b]))
                cache.vstore(b, 0, c)
                cache.vstore(b, 32, s)
            with hxl.serial(n_heads) as h:
                for b in range(blocks):
                    c, s = cache.vload(b, 0), cache.vload(b, 32)
                    if mode == "normal":
                        x0, x1 = hi.deinterleave_f32(x.vload(h, 64 * b), x.vload(h, 64 * b + 32))
                        lo, hi_ = hi.interleave_f32(*hi.rotate_f32(x0, x1, c, s))
                        y.vstore(h, 64 * b, lo)
                        y.vstore(h, 64 * b + 32, hi_)
                    else:
                        x0, x1 = x.vload(h, 32 * b), x.vload(h, half + 32 * b)
                        o0, o1 = hi.rotate_f32(x0, x1, c, s)
                        y.vstore(h, 32 * b, o0)
                        y.vstore(h, half + 32 * b, o1)

        hxl.stream(
            count,
            loads=[(x_slots, lambda t: hxl.rows(X, (begin + t) * n_heads, n_heads))],
            stores=[(y_slots, lambda t: hxl.rows(Y, (begin + t) * n_heads, n_heads))],
            compute=compute,
        )

    return rope


def frequencies(d: int, base: float = 10000.0) -> np.ndarray:
    """``freq_i = base^(-2i/d)``, ``i < d/2`` (ggml's ``theta_scale^i``)."""
    return (base ** (-2.0 * np.arange(d // 2) / d)).astype(np.float32)


def inputs(n_tokens: int, n_heads: int, d: int, *, max_pos: int = 512, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_tokens * n_heads, d)).astype(np.float32)
    return {
        "X": x,
        "Pos": rng.integers(0, max_pos, n_tokens).astype(np.int32),
        "Y": np.zeros_like(x),
    }


def reference(X, Pos, *, mode: str, freq=None, **_):
    """Exact rotation in float64 (``cos`` / ``sin`` of ``pos * freq``)."""
    n_tokens, d = Pos.shape[0], X.shape[1]
    x = X.reshape(n_tokens, -1, d).astype(np.float64)
    freq = frequencies(d) if freq is None else np.asarray(freq, np.float32)
    theta = Pos.astype(np.float64)[:, None, None] * freq.astype(np.float64)[None, None, :]
    c, s = np.cos(theta), np.sin(theta)
    pairs = (
        (slice(0, None, 2), slice(1, None, 2))
        if mode == "normal"
        else (
            slice(0, d // 2),
            slice(d // 2, None),
        )
    )
    x0, x1 = x[..., pairs[0]], x[..., pairs[1]]
    out = np.empty_like(x)
    out[..., pairs[0]] = x0 * c - x1 * s
    out[..., pairs[1]] = x0 * s + x1 * c
    return {"Y": out.reshape(X.shape).astype(np.float32)}
