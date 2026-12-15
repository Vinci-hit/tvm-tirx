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
"""Every hexagon-lite kernel at the shapes llama.cpp measures, against the VTCM budget.

The shapes are the perf cases of ``make_test_cases_perf()`` in
``tests/test-backend-ops.cpp`` of ggml-org/llama.cpp at commit
:data:`LLAMA_CPP_COMMIT` (``test-backend-ops perf``).  Each case builds the
kernel the way a device branch would call it and checks that the kernel's
VTCM fits ``qcom/sm8750`` (8 MiB).  Nothing runs: only the trace, which is
where ``@hxl.kernel`` refuses a kernel that asks for more VTCM than the chip has.

Three kinds of case:

* ``FITS``: the kernel builds and fits.
* ``OVER``: the kernel asks for more than 8 MiB.  Marked ``xfail(strict=True)``
  with what is resident that should be streamed, so the suite stays green and
  this list is the to-do list; a kernel that is fixed turns its case XPASS,
  which fails the suite until the mark is removed.
* ``CANNOT``: the kernel cannot express the case at all (a type, a layout or
  a mode it lacks).  Skipped with the reason.

A perf case of an op that has no hexagon-lite kernel is not listed.  Ops with
a kernel but no perf case are in :data:`NO_PERF_CASE`.  Run this file as a
script for the table: ``python tests/python/backend/hexagon/lite/test_perf_shapes.py``.
"""

import dataclasses
import math
import re
import sys
from collections.abc import Callable

import pytest

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.kernels import (
    concat,
    cpy,
    cumsum,
    elementwise,
    flash_attn,
    get_rows,
    glu,
    hadamard,
    matmul,
    norm,
    reduce,
    roll,
    rope,
    softmax,
    tri,
)

#: ggml-org/llama.cpp master on 2026-12-11; ``make_test_cases_perf()`` starts at line 16872.
LLAMA_CPP_COMMIT = "0a78c1a33c0ad28446f8ae33df7dde43aa2d6901"

#: ``qcom/sm8750`` (Snapdragon 8 Elite, v79) has 8 MiB; ggml-hexagon keeps a
#: 128-byte guard at the end (``htp_vtcm_usable_size``), so a kernel gets this much.
VTCM_BYTES = 8 * 1024 * 1024 - 128

F32, F16, BF16 = "float32", "float16", "bfloat16"

FITS, OVER, CANNOT = "fits", "over", "cannot"


@dataclasses.dataclass
class Case:
    """One perf case: ``op`` and ``ne`` as test-backend-ops prints them."""

    op: str
    ne: str
    dtype: str
    expect: str
    build: Callable | None = None
    #: OVER: what is resident that should be streamed.  CANNOT: what is missing.
    why: str = ""

    @property
    def id(self):
        return f"{self.op}-{self.ne}-{self.dtype}".replace(" ", "")


def _rows(ne):
    """Rows of a contiguous ggml tensor: the product of ne[1:]."""
    n = 1
    for d in ne[1:]:
        n *= d
    return n


# ---------------------------------------------------------------------------- the cases


def _cases():
    cases = []
    add = cases.append

    # MUL_MAT 4096 x 14336 at bs 1..512 (test_mul_mat(type_a, F32, 4096, bs, 14336)).
    # ggml m = 4096 outputs, n = bs tokens; the kernels take (tokens, outputs, k).
    # These were over budget while all of the activations stayed in VTCM (q4_0 at
    # bs=512 asked for 49,960,960 bytes on the device, 2026-12-11); the kernels now
    # hold one block of activation rows at a time (matmul.layout / hmx_layout).
    for bs in (1, 2, 3, 4, 5, 8, 512):
        add(
            Case(
                "MUL_MAT",
                f"m=4096 n={bs} k=14336",
                "f32 x f32",
                None,
                lambda bs=bs: matmul.make_kernel(bs, 4096, 14336),
            )
        )
        for w in ("f16", "q4_0", "q8_0"):
            add(
                Case(
                    "MUL_MAT",
                    f"m=4096 n={bs} k=14336",
                    f"{w} x f32 (hmx)",
                    None,
                    lambda bs=bs, w=w: matmul.make_hmx_kernel(bs, 4096, 14336, weights=w),
                )
            )
    # LoRA at prefill: test_mul_mat(F16, F32, 2048, 512, k); k = 16 and 48 are padded
    # to whole tiles with zeros.
    for k in (16, 32, 48, 64):
        add(
            Case(
                "MUL_MAT",
                f"m=2048 n=512 k={k}",
                "f16 x f32 (hmx)",
                None,
                lambda k=k: matmul.make_hmx_kernel(512, 2048, k),
            )
        )
    # Grouped-query attention at decode: 8 K/V heads, 32 query heads, 16416 keys.  KQ: K
    # stored token by token (perm [0,2,1,3]: a row of K is 8 heads of 128); KQV: V^T
    # rows of k_v = 2 * 16416.
    add(
        Case(
            "MUL_MAT",
            "m=16416 n=1 k=128 bs=[8,1] nr=[4,1] perm",
            "f16 x f32",
            None,
            lambda: matmul.make_batched(
                16416, 1, 128, batches=32, ratio=4, a_cols=8 * 128, a_stride=128
            ),
        )
    )
    add(
        Case(
            "MUL_MAT",
            "m=128 n=1 k=16416 bs=[8,1] nr=[4,1] k_v=32832",
            "f16 x f32",
            None,
            lambda: matmul.make_batched(128, 1, 16416, batches=32, ratio=4, a_cols=2 * 16416),
        )
    )

    # FLASH_ATTN_EXT, f16 K/V.  VTCM depends on the query heads that share a KV head
    # (stacked in one block), not on how many KV heads there are: one KV head of each
    # case with its G query heads (G = 1 where the case list does not say).
    for kv in (4096, 65536):
        for hs in (64, 128, 256, 512):
            for nb in (1, 4096):
                add(
                    Case(
                        "FLASH_ATTN_EXT",
                        f"hs={hs} kv={kv} nb={nb} mask",
                        "f16 kv",
                        None,
                        lambda hs=hs, kv=kv, nb=nb: flash_attn.make_kernel(
                            nb, kv, hs, scale=hs**-0.5, mask=True
                        ),
                    )
                )
    for kv in (4096, 16384, 65536, 131072):
        for nb in (1, 512):
            if nb == 1 and kv in (4096, 65536):
                continue  # the same head as in the grid above
            add(
                Case(
                    "FLASH_ATTN_EXT",
                    f"hs=256 kv={kv} nb={nb} mask",
                    "f16 kv",
                    None,
                    lambda kv=kv, nb=nb: flash_attn.make_kernel(
                        nb, kv, 256, scale=256**-0.5, mask=True
                    ),
                )
            )
    # Long context with keys that fill no whole KV block (10000 = 156 x 64 + 16).
    for kv in (10000, 20000):
        for nb in (1, 512):
            add(
                Case(
                    "FLASH_ATTN_EXT",
                    f"hs=256 kv={kv} nb={nb} mask",
                    "f16 kv",
                    None,
                    lambda kv=kv, nb=nb: flash_attn.make_kernel(
                        nb, kv, 256, scale=256**-0.5, mask=True
                    ),
                )
            )
    # Vision encoders, no mask: head sizes padded to 64 (Qwen3-VL 72, 40; Qwen2.5-VL 80).
    for hs, kv in ((72, 5776), (40, 5776), (80, 4096)):
        add(
            Case(
                "FLASH_ATTN_EXT",
                f"hs={hs} kv={kv} nb={kv}",
                "f16 kv",
                None,
                lambda hs=hs, kv=kv: flash_attn.make_kernel(kv, kv, hs, scale=hs**-0.5),
            )
        )
    # MLA (DeepSeek gqa16, GLM 4.7 Flash gqa20): K rows of 576, V rows of 512.
    for kv, nb, kvt, gqa in (
        (4096, 1, "f16", 16),
        (16384, 1, "f16", 16),
        (32768, 1, "f16", 16),
        (49152, 1, "f16", 16),
        (8192, 32, "f16", 20),
        (8192, 512, "f16", 20),
        (32768, 512, "q8_0", 1),
    ):
        add(
            Case(
                "FLASH_ATTN_EXT",
                f"hsk=576 hsv=512 kv={kv} nb={nb} gqa={gqa} mask",
                f"{kvt} kv",
                None,
                lambda kv=kv, nb=nb, kvt=kvt, gqa=gqa: flash_attn.make_kernel(
                    nb,
                    kv,
                    576,
                    dv=512,
                    scale=576**-0.5,
                    mask=True,
                    kv_type=kvt,
                    heads=gqa,
                    kv_heads=1,
                ),
            )
        )
    # K and V stored as a KV cache: bf16, f8_e4m3, q8_0 and q4_0 rows.
    # Qwen QSA decode is gqa12, the 7680-key head size 64 cases gqa8.
    typed = [(256, kv, 1, t, 12) for kv in (4096, 16384, 32768) for t in ("q8_0", "q4_0", "bf16")]
    typed += [(256, kv, 1, "f8_e4m3", 12) for kv in (4096, 16384, 32768)]
    typed += [(64, 7680, nb, t, 8) for nb in (1, 512) for t in ("q4_0", "q8_0")]
    typed += [(96, 8192, 128, "q8_0", 8)]
    typed += [(192, kv, nq, "q8_0", 1) for kv in (8192, 32768) for nq in (128, 256, 512, 1024)]
    typed += [(256, 32768, nq, "q8_0", 1) for nq in (256, 512, 1024, 2048)]
    typed += [(128, 4096, nq, "q8_0", 1) for nq in (512, 1024)]
    typed += [(256, kv, 1, "q8_0", 1) for kv in (128, 512, 1024, 2048, 10000, 20000)]
    typed += [(256, kv, 512, "q8_0", 1) for kv in (10000, 20000)]
    for hs, kv, nb, kvt, gqa in typed:
        add(
            Case(
                "FLASH_ATTN_EXT",
                f"hs={hs} kv={kv} nb={nb}" + (f" gqa={gqa}" if gqa > 1 else "") + " mask",
                f"{kvt} kv",
                None,
                lambda hs=hs, kv=kv, nb=nb, kvt=kvt, gqa=gqa: flash_attn.make_kernel(
                    nb, kv, hs, scale=hs**-0.5, mask=True, kv_type=kvt, heads=gqa, kv_heads=1
                ),
            )
        )

    # GLU: SWIGLU at a 27B FFN width, fused [gate|up] and split.
    for dt, name in ((F32, "f32"), (F16, "f16"), (BF16, "bf16")):
        for n in (512, 2048):
            add(
                Case(
                    "GLU swiglu",
                    f"[2*17408, {n}]",
                    name,
                    None,
                    lambda dt=dt, n=n: glu.make_kernel("swiglu", n, 17408, dtype=dt, halves=True),
                )
            )
            add(
                Case(
                    "GLU swiglu split",
                    f"[17408, {n}]",
                    name,
                    None,
                    lambda dt=dt, n=n: glu.make_kernel("swiglu", n, 17408, dtype=dt),
                )
            )

    # UNARY: LEAKY_RELU at FFN width.
    for n in (512, 2048):
        add(
            Case(
                "LEAKY_RELU",
                f"[17408, {n}]",
                "f32",
                None,
                lambda n=n: elementwise.make_unary("leaky_relu", n, 17408, params=(0.1,)),
            )
        )

    # ADD with a broadcast row.
    add(
        Case(
            "ADD",
            "[4096, 1] + [4096, 1]",
            "f32",
            None,
            lambda: elementwise.make_binary("add", 1, 4096),
        )
    )
    add(
        Case(
            "ADD",
            "[4096, 512] + [4096, 1]",
            "f32",
            None,
            lambda: elementwise.make_binary("add", 512, 4096, broadcast=True),
        )
    )

    # RMS_NORM (no weight) and L2_NORM.
    for n in (1, 512):
        for ne in ((4096, n), (128, 32 * n)):
            for dt, name in ((F32, "f32"), (BF16, "bf16")):
                add(
                    Case(
                        "RMS_NORM",
                        f"[{ne[0]}, {ne[1]}]",
                        name,
                        None,
                        lambda ne=ne, dt=dt: norm.make_kernel(
                            ne[1], ne[0], kind="rms_norm", weight=None, dtype=dt
                        ),
                    )
                )
    # RMS_NORM_MUL_ROPE (a whole graph): rms_norm * w of [4096, n] alone (rope=false) is
    # rms_norm_mul; of heads of 128, then neox rope; the K heads then set_rows into f16
    # rows of a destination twice the tokens (dst [1024, 2n]).
    for n in (1, 512):
        add(
            Case(
                "RMS_NORM_MUL_ROPE",
                f"[4096, {n}] rope=0",
                "f32",
                None,
                lambda n=n: norm.make_kernel(n, 4096, eps=1e-6),
            )
        )
        add(
            Case(
                "RMS_NORM_MUL_ROPE",
                f"[128, 32, {n}] neox",
                "f32",
                None,
                lambda n=n: rope.make_kernel(
                    n, 32, 128, mode="neox", norm_eps=1e-6, norm_weight=True
                ),
            )
        )
        add(
            Case(
                "RMS_NORM_MUL_ROPE",
                f"[128, 8, {n}] neox set_rows",
                "f32 -> f16",
                None,
                lambda n=n: rope.make_kernel(
                    n,
                    8,
                    128,
                    mode="neox",
                    norm_eps=1e-6,
                    norm_weight=True,
                    out_dtype=F16,
                    dst_rows=2 * n,
                ),
            )
        )
    for n in (128, 256):
        add(
            Case(
                "L2_NORM",
                f"[{n}, 16, 16]",
                "f32",
                None,
                lambda n=n: norm.make_kernel(256, n, kind="l2_norm", weight=None, eps=1e-12),
            )
        )
    # L2_NORM_BATCH: 2 or 4 norms of views into one [n, 16 * N, 16] qkv buffer (the
    # last view; every one has the same VTCM).
    for n in (128, 256):
        for parts in (2, 4):
            add(
                Case(
                    "L2_NORM batch",
                    f"[{n}, 16, 16] x{parts} strided",
                    "f32",
                    None,
                    lambda n=n, parts=parts: norm.make_kernel(
                        256,
                        n,
                        kind="l2_norm",
                        weight=None,
                        eps=1e-12,
                        x_view=(256 * parts, 16, 16 * parts, 16 * (parts - 1)),
                    ),
                )
            )

    # SOFT_MAX without a mask.
    for ne in (
        (4096, 4096, 5),
        (12888, 256, 5),
        (77, 4096, 5),
        (1024, 1024, 10),
        (77, 1024, 10),
        (256, 256, 20),
        (64, 64, 20),
        (77, 64, 20),
        (16, 65537, 1),
    ):
        add(
            Case(
                "SOFT_MAX",
                str(list(ne)),
                "f32",
                None,
                lambda ne=ne: softmax.make_kernel(_rows(ne), ne[0]),
            )
        )
    for col in (8192, 16384, 32768, 65536, 131072, 262144, 524288):
        for rows in (1, 4, 16):
            add(
                Case(
                    "SOFT_MAX",
                    f"[{col}, {rows}]",
                    "f32",
                    None,
                    lambda col=col, rows=rows: softmax.make_kernel(rows, col),
                )
            )

    # Reductions.
    for ne in ((32, 10), (1024, 10), (32000, 512)):
        add(
            Case(
                "ARGMAX",
                str(list(ne)),
                "f32",
                None,
                lambda ne=ne: reduce.make_kernel(ne[1], ne[0], kind="argmax"),
            )
        )
    for ne in ((8192, 1), (8192, 8192), (128, 8192)):
        add(
            Case(
                "SUM_ROWS",
                str(list(ne)),
                "f32",
                None,
                lambda ne=ne: reduce.make_kernel(ne[1], ne[0], kind="sum"),
            )
        )
        add(
            Case(
                "SUM",
                str(list(ne)),
                "f32",
                None,
                lambda ne=ne: reduce.make_flat(ne[0] * ne[1], kind="sum"),
            )
        )
    # MEAN: one mean per row of ne0 (ggml_mean), the sum's kernel times 1/ne0.
    for ne in ((256, 256, 3), (512, 1), (281, 1536), (8192, 1), (8192, 8192), (128, 8192)):
        add(
            Case(
                "MEAN",
                str(list(ne)),
                "f32",
                None,
                lambda ne=ne: reduce.make_kernel(math.prod(ne[1:]), ne[0], kind="mean"),
            )
        )
    for ne in ((128, 128, 4, 4), (2048, 16, 5, 4), (20000, 10, 4, 1)):
        add(
            Case(
                "CUMSUM",
                str(list(ne)),
                "f32",
                None,
                lambda ne=ne: cumsum.make_kernel(_rows(ne), ne[0]),
            )
        )

    # TRI.
    add(
        Case(
            "TRI lower",
            "[256, 256, 4, 4]",
            "f32",
            None,
            lambda: tri.make_kernel("lower", 256 * 16, 256, height=256),
        )
    )
    add(
        Case(
            "TRI upper_diag",
            "[1024, 1024, 8, 4]",
            "f32",
            None,
            lambda: tri.make_kernel("upper_diag", 1024 * 32, 1024, height=1024),
        )
    )

    # ROPE: test_rope(type, ne = [d, heads, tokens], n_dims, mode, ..., ff, v, fw) for
    # forward and backward, f32 / f16 / bf16, with and without freq factors, contiguous
    # and as a view (v=1: ne0 x2, ne1 x4, ne2 x3 parent).  test-backend-ops' n_dims of
    # the vision case is the pair count times 2: ggml_rope_multi gets n_dims / 2.
    rope_shapes = [
        ((128, 32, 512), 128, "normal"),
        ((128, 64, 512), 128, "normal"),
        ((80, 32, 512), 20, "neox"),
        ((64, 8, 512), 64, "neox"),
        ((128, 12, 512), 128, "mrope"),
        ((128, 12, 512), 128, "imrope"),
        ((80, 16, 2), 40, "vision"),
    ]

    def rope_case(ne, n_dims, mode, dt, ff, v, fw):
        d, heads, tokens = ne
        name = {F32: "f32", F16: "f16", BF16: "bf16"}[dt] + ("" if fw else " back")
        add(
            Case(
                f"ROPE {mode}",
                f"{list(ne)} n_dims={n_dims} ff={int(ff)} v={v}",
                name,
                None,
                lambda: rope.make_kernel(
                    tokens,
                    heads,
                    d,
                    mode=mode,
                    n_dims=n_dims,
                    freq_factors=ff,
                    backward=not fw,
                    dtype=dt,
                    src_rows=(4 * heads, 2 * d) if v else None,
                ),
            )
        )

    for fw in (True, False):
        for dt in (F32, F16, BF16):
            for ff in (False, True):
                for v in (0, 1):
                    for ne, n_dims, mode in rope_shapes:
                        rope_case(ne, n_dims, mode, dt, ff, v, fw)
    # Real models, forward, 512-token prefill: Qwen3.5 (imrope of 64 of 256), Gemma 4.
    for dt in (F32, F16):
        for ne, n_dims, mode, ff in (
            ((256, 8, 512), 64, "imrope", False),
            ((256, 16, 512), 64, "imrope", False),
            ((256, 8, 512), 256, "neox", False),
            ((512, 8, 512), 128, "neox", True),
        ):
            rope_case(ne, n_dims, mode, dt, ff, 0, True)

    # GET_ROWS: embedding lookups.
    for r in (1, 2048):
        add(
            Case(
                "GET_ROWS",
                f"[2560, 65536] r={r}",
                "f16 -> f32",
                None,
                lambda r=r: get_rows.make_kernel(65536, r, 2560, dtype=F16, out_dtype=F32),
            )
        )
    # The n-gram table of an f8 model: 2,000,000 rows of 160 e4m3 values.
    for r in (16, 32768):
        add(
            Case(
                "GET_ROWS",
                f"[160, 2000000] r={r}",
                "f8_e4m3 -> f32",
                None,
                lambda r=r: get_rows.make_kernel(2000000, r, 160, dtype=get_rows.F8, out_dtype=F32),
            )
        )

    # ROLL.
    for ne in ((42, 512, 1, 1), (380, 512, 1, 1)):
        add(
            Case(
                "ROLL",
                f"{list(ne)} shift=4",
                "f32",
                None,
                lambda ne=ne: roll.make_ggml_kernel(list(ne), (4, 0, 0, 0)),
            )
        )

    # CONCAT, contiguous operands.
    for dt, name in ((F32, "f32"), (F16, "f16")):
        shapes = [((ne0, 8, 256, 1), 256, 2) for ne0 in (64, 1024, 4096, 16384)]
        shapes += [((2050, 8, 256, 1), 256, 2), ((1024, 8, 2048, 1), 2048, 2)]
        shapes += [((ne0, 8, 256, 1), 256, 0) for ne0 in (64, 1024, 4096, 16384)]
        shapes += [((2050, 8, 256, 1), 255, 0)]
        if dt == F32:
            shapes += [((32, 18, 2, ne3), 5, 2) for ne3 in (1, 128, 1024)]
            shapes += [((64, 36, 2, 128), 5, 2)]
        for ne_a, nb, dim in shapes:
            ne_b = list(ne_a)
            ne_b[dim] = nb

            def build(ne_a=ne_a, ne_b=ne_b, dim=dim, dt=dt):
                a, b, axis = concat.ggml_view(list(ne_a), ne_b, dim)
                return concat.make_kernel(a, b, axis, dtype=dt)

            add(Case("CONCAT", f"{list(ne_a)} + {nb} dim={dim}", name, None, build))
    # GDN conv input: [3, channels] and the tokens as a transposed B (v=16); a view A.
    gdn = [((3, ch, 1, 1), tok, 16) for ch in (8192, 10240) for tok in (512, 2048, 4096)]
    gdn += [((3, 8192, 4, 1), 1, 1), ((3, 8192, 1, 1), 61, 16)]
    for ne_a, nb, v in gdn:
        ne_b = [nb, *ne_a[1:]]
        add(
            Case(
                "CONCAT",
                f"{list(ne_a)} + {nb} dim=0 v={v}",
                "f32",
                None,
                lambda ne_a=ne_a, ne_b=ne_b, v=v: concat.make_ggml_kernel(ne_a, ne_b, 0, v=v),
            )
        )

    def q8_0_concat():  # blocks move whole: a concatenation of halfword rows
        a, b, axis = concat.ggml_view([512, 1, 2, 1024], [512, 1, 5, 1024], 2, fmt="q8_0")
        return concat.make_kernel(a, b, axis, dtype="uint16")

    add(Case("CONCAT", "[512, 1, 2, 1024] + 5 dim=2", "q8_0", None, q8_0_concat))

    # CPY.
    add(
        Case(
            "CPY",
            "[512, 3072]",
            "f32 -> f16",
            None,
            lambda: cpy.make_kernel(3072, 512, dtype=F32, out_dtype=F16),
        )
    )
    for dt, name in ((F32, "f32"), (F16, "f16")):
        add(
            Case(
                "CPY transpose",
                "[786432, 256] perm=[1,0,2,3]",
                name,
                None,
                lambda dt=dt: cpy.make_transposed(256, 768 * 1024, dtype=dt),
            )
        )
        add(
            Case(
                "CPY transpose",
                "[786432, 256] src transposed",
                name,
                None,
                lambda dt=dt: cpy.make_transposed(256, 768 * 1024, dtype=dt),
            )
        )
    for ne0 in (8192, 3072):
        add(
            Case(
                "CPY",
                f"[{ne0}, 512, 2] perm=[0,2,1,3]",
                "f32",
                None,
                lambda ne0=ne0: cpy.make_permuted([ne0, 512, 2, 1], [0, 2, 1, 3]),
            )
        )
    for dt, name in ((F16, "f16"), (BF16, "bf16")):
        for how in ("perm=[1,0,2,3]", "src transposed"):
            add(
                Case(
                    "CPY transpose",
                    f"[768, 1024, 256] {how}",
                    name,
                    None,
                    lambda dt=dt: cpy.make_transposed(1024, 768, dtype=dt, batch=256),
                )
            )
    for src, dst in ((F32, "q4_0"), ("q4_0", F32)):
        add(
            Case(
                "CPY",
                "[8192, 512, 2]",
                f"{src.replace('float', 'f')} -> {dst.replace('float', 'f')}",
                None,
                lambda src=src, dst=dst: cpy.make_kernel(1024, 8192, dtype=src, out_dtype=dst),
            )
        )

    # HADAMARD (MUL_MAT with the hadamard hint): rows = n, size = k.
    for dt, name in ((F32, "f32"), (F16, "f16")):
        sizes = [
            (128, 1),
            (64, 1),
            (256, 1),
            (128, 32),
            (64, 2048),
            (128, 2048),
            (256, 2048),
            (512, 2048),
        ]
        if dt == F16:
            sizes += [(1024, 2048), (4096, 2048), (8192, 2048)]
        for size, n in sizes:
            add(
                Case(
                    "HADAMARD",
                    f"k={size} n={n}",
                    name,
                    None,
                    lambda size=size, n=n, dt=dt: hadamard.make_kernel(n, size, dtype=dt),
                )
            )
    return cases


#: Ops with a hexagon-lite kernel and no case in ``make_test_cases_perf()``.
NO_PERF_CASE = {
    "SET_ROWS": "no perf case",
    "PAD": "only PAD_REFLECT_1D (reflect mode, which the kernel lacks)",
    "FILL": "no perf case",
    "REPEAT": "no perf case",
    "NORM": "only GROUP_NORM (not in the norm table)",
    "UNARY": "only LEAKY_RELU; the other 20 unary ops have no perf case",
    "GLU": "only SWIGLU",
    "SUB / MUL / DIV": "only ADD",
}


# ---------------------------------------------------------------------------- measuring

_NEEDS = re.compile(r"needs (\d+) bytes of VTCM")


@dataclasses.dataclass
class Measure:
    bytes: int | None
    fits: bool | None
    largest: list
    error: str = ""


def measure(case: Case) -> Measure:
    """Build the case's kernel; its VTCM bytes, whether they fit, the largest buffers."""
    if case.build is None:
        return Measure(None, None, [])
    try:
        kernel = case.build()
    except hxl.VTCMOverflowError as err:
        return Measure(err.session.vtcm_bytes(), False, err.session.vtcm_report(top=3))
    session = kernel.session
    return Measure(
        session.vtcm_bytes(), session.vtcm_bytes() <= VTCM_BYTES, session.vtcm_report(top=3)
    )


#: The cases over budget, from ``--over-ids``: the to-do list.  2026-12-11, main b32c94f:
#: 30 cases; the 10 MUL_MAT ones left the list when the matmuls went to activation blocks,
#: the 8 FLASH_ATTN_EXT ones (4096 queries) when attention went to query blocks, the
#: 12 SOFT_MAX ones (rows of 65536 columns and more) when long rows went to chunks.
_OVER_IDS: set[str] = set()

CASES = _cases()
for _case in CASES:
    if _case.expect is None:
        _case.expect = OVER if _case.id in _OVER_IDS else FITS


def _param(case: Case):
    marks = []
    if case.expect == OVER:
        marks.append(
            pytest.mark.xfail(
                raises=hxl.VTCMOverflowError, strict=True, reason=f"over 8 MiB of VTCM: {case.why}"
            )
        )
    elif case.expect == CANNOT:
        marks.append(pytest.mark.skip(reason=f"the kernel cannot express it: {case.why}"))
    return pytest.param(case, id=case.id, marks=marks)


@pytest.mark.parametrize("case", [_param(c) for c in CASES])
def test_perf_shape_fits_vtcm(case):
    kernel = case.build()
    assert kernel.session.vtcm_bytes() <= VTCM_BYTES


def test_case_ids_are_unique():
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))
    assert _OVER_IDS <= set(ids), _OVER_IDS - set(ids)


def test_overflow_names_the_largest_buffer():
    with pytest.raises(hxl.VTCMOverflowError, match=r"largest: x \(x6\) \d+") as err:
        softmax.make_kernel(1, 524288, block=2)  # whole rows, two per slot
    session = err.value.session
    assert session.vtcm_bytes() > VTCM_BYTES
    assert [name for name, _ in session.vtcm_report()] == ["x (x6)", "y (x6)"]


@pytest.mark.parametrize("weights", ["f16", "q4_0", "q8_0"])
def test_mul_mat_vtcm_does_not_grow_with_the_tokens(weights):
    # The prefill case that did not start on the device, and eight times its tokens.
    for tokens in (512, 4096):
        plan = matmul.hmx_layout(tokens, 4096, 14336, weights=weights)
        assert plan.vtcm <= VTCM_BYTES and plan.m_tiles * 32 < tokens
    assert matmul.layout(4096, 4096, 14336).vtcm <= VTCM_BYTES


@pytest.mark.parametrize("hs", [64, 128, 256, 512])
def test_flash_attn_vtcm_does_not_grow_with_the_queries(hs):
    # The 4096-query cases, and four times their queries: more blocks, not more VTCM.
    for nq in (4096, 16384):
        plan = flash_attn.layout(nq, 4096, hs, mask=True)
        assert plan.vtcm <= VTCM_BYTES and plan.m_tiles * 32 < nq, plan


def _mib(n):
    return f"{n / 2**20:.2f}"


def table(cases=None) -> str:
    """The markdown table of every case (builds each kernel)."""
    lines = [
        "| op | ne | type | VTCM MiB | fits | largest buffers / reason |",
        "|---|---|---|---|---|---|",
    ]
    for case in cases or CASES:
        m = measure(case)
        if m.bytes is None:
            lines.append(f"| {case.op} | {case.ne} | {case.dtype} | - | cannot | {case.why} |")
            continue
        largest = ", ".join(f"{name} {_mib(n)}" for name, n in m.largest)
        verdict = "yes" if m.fits else "**no**"
        lines.append(
            f"| {case.op} | {case.ne} | {case.dtype} | {_mib(m.bytes)} | {verdict} | {largest} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    if "--over-ids" in sys.argv:
        print(sorted(c.id for c in CASES if c.build is not None and measure(c).fits is False))
    else:
        print(table())
