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
"""Rotary position embedding (``HTP_OP_ROPE``, ``rope-ops.c``): ggml's ``rope_ext``,
``rope_multi`` and their backward ops.

ggml's layout: ``X`` is ``n_tokens x n_heads`` rows of ``d`` (one row per head
of a token), ``Pos`` one position per token (four for the multi modes: time,
height, width, extra, each a block of ``n_tokens``).  Pair ``k`` of a row
turns by ``theta_k = pos * base^(-2 e_k / n_dims)``:

* ``mode="normal"``: pairs are adjacent elements ``(x[2k], x[2k+1])``, ``k <
  n_dims/2``; a ``vdeal`` of words splits 64 elements into evens and odds and a
  ``vshuff`` puts them back (``hvx_rope_f32_aa``);
* ``mode="neox"``: pairs are ``(x[k], x[k + n_dims/2])``
  (``hvx_rope_neox_f32_aa``);
* ``mode="mrope"`` / ``"imrope"`` (Qwen2-VL / Qwen3-VL): neox pairs whose
  position is one of the four, by ``sections``: contiguous runs of pairs for
  ``mrope``, interleaved ``t h w t h w ...`` for ``imrope``;
* ``mode="vision"`` (Qwen2-VL's ViT): every element turns, pairs ``(x[k], x[k +
  n_dims])`` with ``n_dims = d/2``, and each section counts its exponent from
  0 again (ggml's ``indep_sects``).

``e_k`` is ``k`` except in the vision sections.  The elements past the rotated
ones (``n_dims < d``, partial rotation) are copied.  The choice of position
and exponent of every pair follows from the mode and ``sections`` alone, so it
is worked out when the kernel is made (:func:`pair_plan`, a replay of ggml's
``ggml_mrope_cache_init``): per 32 pairs one vector literal of frequencies and,
for the multi modes, one of position indices, from which a token's angles are
two ``V_vmux_QVV`` per position kind.

Like llama.cpp, a worker computes the token's ``[cos | sin]`` cache once per
token, 32 pairs per ``sincos``, then rotates every head of the token with it;
tokens stream through VTCM, ``n_heads`` rows at a time.  ``freq_factors=True``
adds ggml's ``freq_factors`` tensor ``FF`` (``theta_k / FF[k]``): each worker
divides the frequencies by it once.  ``backward=True`` is ``rope_back``: the
transposed rotation (``sin`` negated).  f16 and bf16 rows are widened into f32
rows in VTCM, rotated, and narrowed back.  ``src_rows`` reads ``X`` as a view:
the rows of token ``t`` start at row ``t * src_rows`` of a wider tensor (ggml's
non-contiguous ``rope`` source).  Pairs that do not fill whole vectors (a
rotation of 20 elements, a vision half of 40) are stored masked, the second
half of a neox row with ``vmemu`` over the row as it stands.  YaRN scaling is
not covered.

The same kernel is test-backend-ops' ``RMS_NORM_MUL_ROPE`` graph in one pass
(llama.cpp's HTP backend fuses only the norm and the multiply, and runs the
rope and the ``set_rows`` as two more ops): ``norm_eps`` puts ggml's
``rms_norm`` of every head row (and with ``norm_weight`` its ``mul`` by a
``W`` of ``d``) in front of the rotation, into the f32 row the rotation reads;
``out_dtype`` narrows the result; ``dst_rows`` writes token ``t``'s heads to
row ``Idx[t]`` of a ``dst_rows x n_heads * d`` tensor (``set_rows`` of a K
cache), the DMA destination read from VTCM as in ``set_rows``.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.kernels import norm
from tvm_tirx.backend.hexagon.lite import idioms as hi

MODES = ("normal", "neox", "mrope", "imrope", "vision")
MULTI_MODES = ("mrope", "imrope", "vision")
DTYPES = ("float32", "float16", "bfloat16")
F32 = "float32"
#: Pairs per vector of f32 angles.
PAIRS = hi.F32_LANES


def default_n_dims(mode: str, d: int) -> int:
    """ggml's ``n_dims`` when the whole head turns: ``d``, or ``d/2`` for vision."""
    return d // 2 if mode == "vision" else d


def default_sections(mode: str, n_dims: int) -> tuple[int, int, int, int]:
    """The sections test-backend-ops (and Qwen2-VL) uses: thirds, or halves for vision."""
    if mode == "vision":
        return (n_dims // 2, n_dims // 2, 0, 0)
    return (n_dims // 3, n_dims // 3, n_dims // 3, 0)


def pair_plan(mode: str, n_dims: int, sections=None) -> tuple[list[int], list[int]]:
    """``(c_k, e_k)`` of every rotated pair: ``theta_k = pos[c_k] * base^(-2 e_k / n_dims)``.

    The component is 0 (time) .. 3 (extra).  For the multi modes this replays
    ggml's ``ggml_mrope_cache_init`` (its sector arithmetic and, for vision,
    the reset of a section's angle where the section starts).
    """
    n_pairs = n_dims if mode == "vision" else n_dims // 2
    if mode not in MULTI_MODES:
        return [0] * n_pairs, list(range(n_pairs))
    s0, s1, s2, s3 = sections
    sect_dims, sec_w = s0 + s1 + s2 + s3, s0 + s1
    sec_e = sec_w + s2
    exps, comps, out = [0, 0, 0, 0], [], []
    for k in range(n_pairs):
        sector = k % sect_dims
        if mode == "vision":  # indep_sects: each section starts from its base angle
            for c, start in enumerate((0, s0, sec_w, sec_e)):
                if sector == start:
                    exps[c] = 0
                    break
        if mode == "imrope":
            if sector % 3 == 1 and sector < 3 * s1:
                c = 1
            elif sector % 3 == 2 and sector < 3 * s2:
                c = 2
            elif sector % 3 == 0 and sector < 3 * s0:
                c = 0
            else:
                c = 3
        elif s0 <= sector < sec_w:
            c = 1
        elif sec_w <= sector < sec_e:
            c = 2
        elif sector >= sec_e:
            c = 3
        else:
            c = 0
        comps.append(c)
        out.append(exps[c])
        exps = [e + 1 for e in exps]
    return comps, out


class Plan:
    """What a kernel rotates: the pairs, their layout and their angles (all static)."""

    def __init__(self, mode, d, n_dims, sections, freq, freq_base):
        if mode not in MODES:
            raise ValueError(f"unknown rope mode {mode!r}; expected one of {MODES}")
        self.mode, self.d = mode, d
        self.n_dims = default_n_dims(mode, d) if n_dims is None else n_dims
        if mode == "vision" and self.n_dims * 2 != d:
            raise ValueError(f"vision rope turns the whole head: n_dims must be d/2={d // 2}")
        if self.n_dims % 2 or not 0 < self.n_dims <= d:
            raise ValueError(f"n_dims={self.n_dims} must be even and in 2..d={d}")
        self.multi = mode in MULTI_MODES
        if self.multi:
            sections = default_sections(mode, self.n_dims) if sections is None else sections
            sections = tuple(int(x) for x in sections)
            if len(sections) != 4 or min(sections) < 0 or not any(sections[:3]):
                raise ValueError(f"sections are 4 counts of pairs, not all zero: {sections}")
        elif sections is not None:
            raise ValueError(f"sections are for the multi modes {MULTI_MODES}, not {mode!r}")
        self.sections = sections
        self.comps, exps = pair_plan(mode, self.n_dims, sections)
        self.n_pairs = len(exps)
        #: Elements between the two of a pair: 1 (normal) or the half (the rest).
        self.offset = 1 if mode == "normal" else self.n_pairs
        self.rotated = 2 * self.n_pairs  # elements 0 .. rotated - 1 turn, the rest are copied
        if freq is None:
            scale = np.float64(freq_base) ** (-2.0 / self.n_dims)
            freq = scale ** np.asarray(exps, np.float64)
        freq = np.asarray(freq, np.float32)
        if freq.shape != (self.n_pairs,):
            raise ValueError(
                f"rope of {self.n_pairs} pairs takes {self.n_pairs} frequencies, got {freq.shape}"
            )
        self.freq = freq
        self.blocks = -(-self.n_pairs // PAIRS)

    @property
    def aligned(self) -> bool:
        """Every pair vector whole and every half on a vector boundary."""
        return self.n_pairs % PAIRS == 0 and self.rotated == self.d

    def pitch(self) -> int:
        """Row pitch (elements) of the f32 rows the rotation reads and writes."""
        width = -(-self.d // hi.F32_LANES) * hi.F32_LANES
        return width if self.aligned else width + hi.F32_LANES


def make_kernel(
    n_tokens: int,
    n_heads: int,
    d: int,
    *,
    mode: str = "normal",
    n_dims: int | None = None,
    sections=None,
    freq=None,
    freq_base: float = 10000.0,
    freq_factors: bool = False,
    backward: bool = False,
    dtype: str = "float32",
    src_rows: int | None = None,
    workers: int = 6,
    shared_cache: bool = False,
    norm_eps: float | None = None,
    norm_weight: bool = False,
    out_dtype: str | None = None,
    dst_rows: int | None = None,
):
    """``Y = rope(X, Pos)`` for ``n_tokens`` tokens of ``n_heads`` heads of size ``d``.

    ``n_dims`` is ggml's: the rotated elements (default all of the head; for
    vision ``d/2``, the pairs).  ``sections`` (multi modes) are ggml's four
    counts of pairs per position kind.  ``freq`` overrides the ``n_pairs``
    frequencies (by default ``freq_base^(-2 e_k / n_dims)``, see
    :func:`pair_plan`).  ``freq_factors`` adds the ``FF`` operand (``n_pairs``
    f32), ``backward`` turns the other way, ``dtype`` is the type of ``X`` and
    ``Y``.  ``src_rows`` reads ``X`` as a view (ggml's non-contiguous source):
    ``(rows, cols)`` of a token in the wider tensor (an int: ``(rows, d)``), its
    heads being the first ``n_heads`` rows and their first ``d`` columns; ``X``
    is ``n_tokens * rows x cols``.  ``shared_cache=True`` plants a bug: one
    cos/sin cache for the whole team (allocated before ``device_entry``),
    which the harness reports as a race.

    The fused graph (see the module): ``norm_eps`` normalizes every head row
    first (``rms_norm``), ``norm_weight`` adds the ``W`` operand (``d`` f32)
    that multiplies it, ``out_dtype`` is ``Y``'s type (default ``dtype``), and
    ``dst_rows`` adds ``Idx`` (``n_tokens`` int32, no row twice) and makes
    ``Y`` the ``dst_rows * n_heads x d`` rows of the destination.
    """
    plan = Plan(mode, d, n_dims, sections, freq, freq_base)
    out_dtype = out_dtype or dtype
    for name, kind in (("X", dtype), ("Y", out_dtype)):
        if kind not in DTYPES:
            raise ValueError(f"rope rows are one of {DTYPES}, got {name} {kind!r}")
    if norm_weight and norm_eps is None:
        raise ValueError("norm_weight multiplies the rms_norm: give norm_eps")
    view_rows, view_cols = (n_heads, d) if src_rows is None else _view(src_rows, n_heads, d)
    blocks, n_pairs, pitch = plan.blocks, plan.n_pairs, plan.pitch()
    n_pos = 4 * n_tokens if plan.multi else n_tokens
    # f32 rows to rotate from (a widened or normalized X) and into (a Y to narrow)
    x_work_rows, y_work_rows = dtype != F32 or norm_eps is not None, out_dtype != F32
    abi = {
        "X": hxl.Tensor((n_tokens * view_rows, view_cols), dtype),
        "Pos": hxl.Tensor((n_pos,), "int32"),
    }
    if freq_factors:
        abi["FF"] = hxl.Tensor((n_pairs,), F32)
    if norm_weight:
        abi["W"] = hxl.Tensor((d,), F32)
    if dst_rows is not None:
        abi["Idx"] = hxl.Tensor((n_tokens,), "int32")
    abi["Y"] = hxl.Tensor(((n_tokens if dst_rows is None else dst_rows) * n_heads, d), out_dtype)
    # per vector of pairs, the position kinds it uses and their lanes
    kinds = [sorted(set(plan.comps[PAIRS * b : PAIRS * (b + 1)])) for b in range(blocks)]

    def rope(X, Pos, Y, FF=None, W=None, Idx=None):
        pos = hxl.vtcm((n_pos,), "int32", name="pos")  # shared by the team
        if norm_weight:
            w = hxl.vtcm((d,), F32, name="w")
        if dst_rows is not None:
            idx = hxl.vtcm((n_tokens,), "int32", name="idx")
        if shared_cache:
            cache = hxl.vtcm((blocks, 64), F32, name="cache")
        hxl.device_entry(workers=workers)
        hi.copy_shared(hxl.rows(pos), hxl.rows(Pos))
        if norm_weight:
            hi.copy_shared(hxl.rows(w), hxl.rows(W))
        if dst_rows is not None:
            hi.copy_shared(hxl.rows(idx), hxl.rows(Idx))
        x_pitch = None if x_work_rows else pitch
        y_pitch = None if y_work_rows else pitch
        x_slots = hxl.vtcm((n_heads, d), dtype, stages=2, pitch=x_pitch, name="x")
        y_slots = hxl.vtcm((n_heads, d), out_dtype, stages=2, pitch=y_pitch, name="y")
        if x_work_rows:  # f32 rows to rotate
            x_work = hxl.vtcm((n_heads, d), F32, pitch=pitch, name="x_f32")
        if y_work_rows:
            y_work = hxl.vtcm((n_heads, d), F32, pitch=pitch, name="y_f32")
        if not shared_cache:
            cache = hxl.vtcm((blocks, 64), F32, name="cache")  # per block [cos | sin]
        table = [  # 32 frequencies per vector literal
            hi.const_vec(_lanes(plan.freq, b, 1.0), F32, name=f"freq{b}") for b in range(blocks)
        ]
        if freq_factors:  # this worker's frequencies over FF, once
            ff = hxl.vtcm((n_pairs,), F32, name="ff")
            freqs = hxl.vtcm((blocks, PAIRS), F32, name="freqs")
            hi.copy(hxl.rows(ff), hxl.rows(FF))
            for b in range(blocks):
                freqs.vstore(b, 0, hi.div_f32(table[b], ff.vload(PAIRS * b)))
        lanes = [
            hi.const_vec(_lanes(plan.comps, b, 0), "int32", name=f"kind{b}")
            if len(kinds[b]) > 1
            else None
            for b in range(blocks)
        ]
        begin, count = hi.split(n_tokens)

        def angles(t, b):
            """The positions of block ``b``'s pairs for token ``begin + t``, as f32 lanes."""

            def position(c):
                return hi.splat_f32(hxl.Cast(F32, pos.load(c * n_tokens + begin + t)))

            first, *rest = kinds[b]
            p = position(first)
            for c in rest:
                p = hi.select_f32(
                    hxl.hvx.Q_vcmp_eq_VwVw(lanes[b], hxl.hvx.V_vsplat_R(c)), position(c), p
                )
            f = freqs.vload(b, 0) if freq_factors else table[b]
            return hi.mul_f32(p, f)

        def compute(t, ins, outs):
            (x,), (y,) = ins, outs
            for b in range(blocks):  # this token's cos/sin, 32 pairs at a time
                c, s = hi.sincos_f32(angles(t, b))
                cache.vstore(b, 0, c)
                cache.vstore(b, 32, hi.neg_f32(s) if backward else s)
            with hxl.serial(n_heads) as h:
                source, result = x[h], y[h]
                if norm_eps is not None:  # rms_norm (and mul) of the head, into f32
                    row_scale, _ = norm.NORMS["rms_norm"].stat(x[h], d, norm_eps)

                    def scaled(v, *weight):
                        v = hi.mul_f32(v, row_scale)
                        return hi.mul_f32(v, weight[0]) if weight else v

                    weights = [w] if norm_weight else []
                    hi.row_map(scaled, x_work[h], [x[h], *weights], n=d, compute=F32)
                    source = x_work[h]
                elif x_work_rows:
                    hi.row_map(lambda v: v, x_work[h], [x[h]], n=d, compute=F32)
                    source = x_work[h]
                rotate_row(plan, y_work[h] if y_work_rows else result, source, cache)
                if y_work_rows:
                    hi.row_map(lambda v: v, result, [y_work[h]], n=d, compute=F32)

        def src(t):
            window = None if view_cols == d else (0, d)
            return hxl.rows(X, (begin + t) * view_rows, n_heads, cols=window)

        def dst(t):  # the token's rows, or its row of the destination (set_rows)
            row = begin + t if dst_rows is None else idx.load(begin + t)
            return hxl.rows(Y, row * n_heads, n_heads)

        hxl.stream(count, loads=[(x_slots, src)], stores=[(y_slots, dst)], compute=compute)

    return hxl.kernel(operands=abi)(rope)


def _view(src_rows, n_heads, d):
    rows, cols = (src_rows, d) if isinstance(src_rows, int) else src_rows
    if rows < n_heads or cols < d:
        raise ValueError(f"a token of {n_heads} rows of {d} does not fit a view of {rows}x{cols}")
    return rows, cols


def _lanes(values, b, fill):
    chunk = list(np.asarray(values)[PAIRS * b : PAIRS * (b + 1)])
    return [v.item() if hasattr(v, "item") else v for v in chunk] + [fill] * (PAIRS - len(chunk))


def rotate_row(plan: Plan, dst, src, cache):
    """``dst`` = ``src`` turned by the angles in ``cache`` (f32 rows of ``plan.pitch()``).

    Elements past the rotated ones are copied first; a pair vector that is not
    whole is stored masked, and the second half of a neox row that does not
    start on a vector boundary goes out with ``vmemu`` stores in rising order,
    the last one's lanes past the pairs taken from ``src`` (``V_vmux_QVV``):
    the copied elements, or the row's padding.
    """
    if plan.rotated < plan.d:
        hi.row_map(lambda v: v, dst, [src], n=plan.d)
    half_aligned = plan.offset % PAIRS == 0
    for b in range(plan.blocks):
        live = min(PAIRS, plan.n_pairs - PAIRS * b)
        c, s = cache.vload(b, 0), cache.vload(b, 32)
        if plan.offset == 1:  # normal: 32 adjacent pairs from 64 elements
            x0, x1 = hi.deinterleave_f32(src.vload(64 * b), src.vload(64 * b + 32))
            lo, high = hi.interleave_f32(*hi.rotate_f32(x0, x1, c, s))
            n = 2 * live
            dst.vstore(64 * b, lo, count=n if n < 32 else None)
            if n > 32:
                dst.vstore(64 * b + 32, high, count=n - 32 if n < 64 else None)
            continue
        at = plan.offset + PAIRS * b
        x1 = src.vload(at) if half_aligned else src.vloadu(at)
        o0, o1 = hi.rotate_f32(src.vload(PAIRS * b), x1, c, s)
        dst.vstore(PAIRS * b, o0, count=live if live < PAIRS else None)
        if half_aligned:
            dst.vstore(at, o1, count=live if live < PAIRS else None)
        elif live == PAIRS:
            dst.vstoreu(at, o1)
        else:  # the lanes past the pairs keep what X holds there: the copied elements
            dst.vstoreu(at, hi.select_f32(hi.leading_lanes(live), o1, x1))


def frequencies(d: int, base: float = 10000.0) -> np.ndarray:
    """``freq_i = base^(-2i/d)``, ``i < d/2`` (ggml's ``theta_scale^i``)."""
    return (base ** (-2.0 * np.arange(d // 2) / d)).astype(np.float32)


def inputs(
    n_tokens: int,
    n_heads: int,
    d: int,
    *,
    max_pos: int = 512,
    seed: int = 0,
    mode: str = "normal",
    n_dims: int | None = None,
    freq_factors: bool = False,
    dtype: str = "float32",
    src_rows=None,
    norm_weight: bool = False,
    out_dtype: str | None = None,
    dst_rows: int | None = None,
    **_,
):
    """Operands for ``make_kernel`` with the same options (factors in [0.9, 1.1] as in ggml)."""
    rng = np.random.default_rng(seed)
    rows, cols = (n_heads, d) if src_rows is None else _view(src_rows, n_heads, d)
    n_pos = 4 * n_tokens if mode in MULTI_MODES else n_tokens
    data = {
        "X": rng.standard_normal((n_tokens * rows, cols)).astype(dtype),
        "Pos": rng.integers(0, max_pos, n_pos).astype(np.int32),
    }
    if freq_factors:
        n_pairs = Plan(mode, d, n_dims, None, None, 10000.0).n_pairs
        data["FF"] = rng.uniform(0.9, 1.1, n_pairs).astype(np.float32)
    if norm_weight:
        data["W"] = rng.uniform(0.5, 1.5, d).astype(np.float32)
    if dst_rows is not None:
        data["Idx"] = rng.permutation(dst_rows)[:n_tokens].astype(np.int32)
    out_rows = (n_tokens if dst_rows is None else dst_rows) * n_heads
    data["Y"] = np.zeros((out_rows, d), out_dtype or dtype)
    return data


def _ggml_cache(p, ne0, n_dims, mode, sections, ff, freq_base, sin_sign):
    """ggml-cpu's ``ggml_rope_cache_init`` / ``ggml_mrope_cache_init`` in float64."""
    theta_scale = freq_base ** (-2.0 / n_dims)
    cache = np.zeros(ne0)
    if mode not in MULTI_MODES:
        theta = float(p[0])
        for i0 in range(0, ne0, 2):
            f = ff[i0 // 2] if ff is not None and i0 // 2 < len(ff) else 1.0
            cache[i0], cache[i0 + 1] = np.cos(theta / f), np.sin(theta / f) * sin_sign
            theta *= theta_scale
        return cache
    s0, s1, s2, s3 = sections
    sect_dims, sec_w = s0 + s1 + s2 + s3, s1 + s0
    sec_e = s2 + sec_w
    theta_t, theta_h, theta_w, theta_e = (float(x) for x in p)
    for i0 in range(0, ne0, 2):
        f = ff[i0 // 2] if ff is not None and i0 // 2 < len(ff) else 1.0
        sector = (i0 // 2) % sect_dims
        if mode == "vision":  # indep_sects
            if sector == 0:
                theta_t = float(p[0])
            elif sector == s0:
                theta_h = float(p[1])
            elif sector == sec_w:
                theta_w = float(p[2])
            elif sector == sec_e:
                theta_e = float(p[3])
        theta = theta_t
        if mode == "imrope":
            if sector % 3 == 1 and sector < 3 * s1:
                theta = theta_h
            elif sector % 3 == 2 and sector < 3 * s2:
                theta = theta_w
            elif sector % 3 == 0 and sector < 3 * s0:
                theta = theta_t
            else:
                theta = theta_e
        elif s0 <= sector < sec_w:
            theta = theta_h
        elif sec_w <= sector < sec_w + s2:
            theta = theta_w
        elif sector >= sec_w + s2:
            theta = theta_e
        cache[i0], cache[i0 + 1] = np.cos(theta / f), np.sin(theta / f) * sin_sign
        theta_t, theta_h, theta_w, theta_e = (
            x * theta_scale for x in (theta_t, theta_h, theta_w, theta_e)
        )
    return cache


def reference(
    X,
    Pos,
    Y=None,
    FF=None,
    W=None,
    Idx=None,
    *,
    mode: str,
    freq=None,
    n_dims=None,
    sections=None,
    freq_base: float = 10000.0,
    backward: bool = False,
    norm_eps: float | None = None,
    n_heads: int | None = None,
    **_,
):
    """ggml-cpu's ``rope`` in float64, written after its loops (not after :func:`pair_plan`).

    ``freq`` (a kernel's own frequencies) replaces the cache's angles by ``pos *
    freq`` for the plain modes.  The fused graph: ``norm_eps`` normalizes each
    head row first (times ``W`` when given), and ``Idx`` scatters the tokens
    into the rows of ``Y`` (the rest keep what ``Y`` holds); ``n_heads`` is
    needed then only for a strided source.
    """
    multi = mode in MULTI_MODES
    n_tokens = Pos.shape[0] // (4 if multi else 1)
    d = Y.shape[1]
    if Idx is None:
        n_heads = Y.shape[0] // n_tokens
    elif n_heads is None:  # a contiguous source: its rows are the tokens' heads
        n_heads = X.shape[0] // n_tokens
    x = X.reshape(n_tokens, -1, X.shape[1])[:, :n_heads, :d].astype(np.float64)
    if norm_eps is not None:  # ggml's rms_norm, then mul by W
        x = x / np.sqrt((x * x).mean(axis=2, keepdims=True) + norm_eps)
        if W is not None:
            x = x * W.astype(np.float64)
    n_dims = default_n_dims(mode, d) if n_dims is None else n_dims
    if multi and sections is None:
        sections = default_sections(mode, n_dims)
    ff = None if FF is None else FF.astype(np.float64)
    sign = -1.0 if backward else 1.0
    out = x.copy()
    for t in range(n_tokens):
        p = Pos[t::n_tokens] if multi else Pos[t : t + 1]
        if freq is not None:
            theta = float(p[0]) * np.asarray(freq, np.float64)
            cache = np.zeros(d)
            cache[0 : 2 * len(theta) : 2], cache[1 : 2 * len(theta) : 2] = (
                np.cos(theta),
                np.sin(theta) * sign,
            )
        else:
            cache = _ggml_cache(p, d, n_dims, mode, sections, ff, freq_base, sign)
        # rotate_pairs(n, n_offset, scale): normal (n_dims, 1, 1), neox and the multi
        # modes (n_dims, n_dims / 2), vision (ne0, n_dims)
        if mode == "normal":
            n, n_offset, scale = n_dims, 1, 1
        elif mode == "vision":
            n, n_offset, scale = d, n_dims, 2
        else:
            n, n_offset, scale = n_dims, n_dims // 2, 2
        for i0 in range(0, n, 2):
            ic = i0 // scale
            c, s = cache[i0], cache[i0 + 1]
            x0, x1 = x[t, :, ic], x[t, :, ic + n_offset]
            out[t, :, ic] = x0 * c - x1 * s
            out[t, :, ic + n_offset] = x0 * s + x1 * c
    if Idx is None:
        return {"Y": out.reshape(n_tokens * n_heads, d).astype(Y.dtype)}
    y = Y.copy().reshape(-1, n_heads, d)
    y[Idx] = out.astype(Y.dtype)  # set_rows: the f32 result rounded once
    return {"Y": y.reshape(Y.shape)}
