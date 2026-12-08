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
"""f32 matrix multiply on HVX (``HTP_OP_MUL_MAT``, the ``matmul-hvx.c`` path).

ggml's convention: ``W`` is ``N x K`` (weights, ``src0``), ``X`` is ``M x K``
(activations, ``src1``), ``Y[m, n] = sum_k W[n, k] * X[m, k]`` is ``M x N``.

* worker 0 copies all of ``X`` (the small, reused operand) to shared VTCM;
* the team splits the weight rows into blocks of ``nb``; each block streams
  DDR -> VTCM, every (weight row, activation row) pair is one dot product
  (qf32 multiply-accumulate over ``K``, then a lane reduction), and the
  ``M x nb`` result block streams back into columns ``n0 .. n0+nb`` of ``Y``
  with one strided 2-D DMA.

``make_hmx_kernel`` is the HMX path (``matmul-hmx-f16.c``,
``hmx_f16_mm_2d_pipelined``): activations become fp16 tiles once, weights
arrive pre-tiled (the host repack, ``htp-repack.cpp``) and stream through VTCM
a chunk of ``nc`` column tiles at a time.  Each chunk is one HMX job; HVX
turns the output tiles of job ``t - 1`` back into f32 rows of ``Y`` while HMX
runs job ``t``, and the weight DMA of a later chunk overlaps both.  Quantized
weights (``Q4_0`` / ``Q8_0`` in llama.cpp's tiled format) stream the same way
and HVX dequantizes each chunk into fp16 tiles before its job starts, while
HMX still runs the previous one.  As in llama.cpp, one thread drives HMX and
the DMA, and the whole team does the HVX work: the activation tiles, the
dequantization and the output conversion are each split over the workers.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon import quant
from tvm_tirx.backend.hexagon.lite import idioms as hi


def make_kernel(m: int, n: int, k: int, *, nb: int = 8, workers: int = 6):
    """``Y (m x n) = X (m x k) @ W (n x k)^T`` in float32; ``k % 32 == 0``, ``n % nb == 0``."""
    if n % nb:
        raise ValueError(f"n={n} must be a multiple of the weight block nb={nb}")
    n_blocks = n // nb

    @hxl.kernel()
    def matmul(
        W: hxl.Tensor((n, k), "float32"),
        X: hxl.Tensor((m, k), "float32"),
        Y: hxl.Tensor((m, n), "float32"),
    ):
        x_vtcm = hxl.vtcm((m, k), "float32", name="x")  # shared by the team
        hxl.device_entry(workers=workers)
        hi.copy_shared(hxl.rows(x_vtcm, 0, m), hxl.rows(X, 0, m))

        w_slots = hxl.vtcm((nb, k), "float32", stages=2, name="w")
        y_slots = hxl.vtcm((m, nb), "float32", stages=2, name="y")
        begin, count = hi.split(n_blocks)

        def compute(t, ins, outs):
            (w,), (y,) = ins, outs
            with hxl.serial(nb) as j, hxl.serial(m) as i:
                acc = hi.row_reduce(hi.mac_qf32, hi.zero(), [w[j], x_vtcm[i]])
                y.store(i, j, hi.lane0(hi.reduce_sum_f32(hi.from_qf32(acc))))

        hxl.stream(
            count,
            loads=[(w_slots, lambda t: hxl.rows(W, (begin + t) * nb, nb))],
            stores=[(y_slots, lambda t: hxl.rows(Y, 0, m, cols=((begin + t) * nb, nb)))],
            compute=compute,
        )

    return matmul


TILE = 32


WEIGHTS = ("f16", *quant.FORMATS)


def make_hmx_kernel(
    m: int,
    n: int,
    k: int,
    *,
    weights: str = "f16",
    nc: int = 2,
    depth: int = 3,
    w16_stages: int = 2,
    workers: int = 6,
):
    """``Y (m x n) = X (m x k) @ W (n x k)^T`` on HMX: f32 activations, fp16 or quantized weights.

    ``Wt`` is ``W`` tiled by the host (:func:`hmx_inputs`): ``n/32 x k/32``
    tiles, column tile major, either fp16 tiles in HMX layout (``weights="f16"``)
    or llama.cpp's ``q4_0`` / ``q8_0`` tiles (``hexagon.quant``).  ``m`` is
    padded up to whole 32-row tiles with zero rows; ``k`` and ``n`` must be
    multiples of 32 (``n`` of ``32 * nc``).

    Worker 0 drives HMX and every DMA (the chip has one HMX unit with one job
    queue); the ``workers`` HVX threads share the conversions, as llama.cpp
    runs them with ``work_queue_run``: the activation tiles once, then per
    chunk the dequantization and the output tiles.  The chunk loop is a
    two-stage shared ``hxl.stream``, one barrier per stage:

    0. the team dequantizes chunk ``t`` into fp16 tiles ``w16[t % 2]``
       (quantized weights only); behind the next barrier worker 0 pushes HMX
       job ``t`` into output buffer ``t % 2`` and returns at once;
    1. one iteration later worker 0 pops job ``t``; behind that barrier it
       pushes job ``t + 1``, and the team converts job ``t``'s tiles while HMX
       computes the next chunk.

    ``depth=3`` (one slot more than the stages, the least a shared stream
    takes) lets the weight DMA of a chunk run under the iteration before it.
    ``w16_stages=1`` plants the bug of one dequant buffer (the harness reports
    it).
    """
    if weights not in WEIGHTS:
        raise ValueError(f"unknown weights {weights!r}; expected one of {WEIGHTS}")
    if k % TILE or n % (TILE * nc):
        raise ValueError(f"k={k} must be a multiple of 32 and n={n} of {TILE * nc}")
    mt, kt, n_chunks = -(-m // TILE), k // TILE, n // (TILE * nc)
    quantized = weights != "f16"
    if quantized:
        w_type = hxl.Tensor((n // TILE * kt, quant.TILE_BYTES[weights]), "uint8")
    else:
        w_type = hxl.Tensor((n // TILE * kt, 1024), "float16")

    @hxl.kernel()
    def matmul_hmx(Wt: w_type, X: hxl.Tensor((m, k), "float32"), Y: hxl.Tensor((m, n), "float32")):
        # Every buffer is shared by the team: allocated before the entry.
        x_rows = hxl.vtcm((mt * TILE, k), "float32", name="x_rows")
        act = hxl.hmx_tiles(mt * kt, name="act")
        scales = hxl.vtcm((128,), "float16", name="scales", align=256)
        if quantized:
            w_slots = hxl.vtcm(
                (nc * kt, quant.TILE_BYTES[weights]), "uint8", stages=depth, name="wq"
            )
            w16 = hxl.hmx_tiles(nc * kt, stages=w16_stages, name="w16")  # job t reads w16[t % 2]
        else:
            w_slots = hxl.hmx_tiles(nc * kt, stages=depth, name="w")
        y_slots = hxl.vtcm((mt * TILE, nc * TILE), "float32", stages=depth, name="y")
        out = hxl.hmx_tiles(mt * nc, stages=2, name="out")  # job t writes out[t % 2]
        hxl.device_entry(workers=workers)

        with hxl.leader():  # activations DDR -> VTCM rows (zero padding rows), HMX scales
            if m < mt * TILE:
                with hxl.serial(m, mt * TILE) as i, hxl.serial(kt) as d:
                    x_rows.vstore(i, d * TILE, hi.splat_f32(0.0))
            hi.copy(hxl.rows(x_rows, 0, m), hxl.rows(X, 0, m))
            hi.hmx_scales(scales)
        hxl.barrier()
        hi.tiles_from_rows(act, x_rows, mt, kt, parallel=True)  # fp16 tiles [r][d]
        hxl.barrier()

        def dequantize(t, ins, outs):  # the team: chunk t's weights -> fp16 tiles
            with hxl.parallel(nc * kt) as i:
                hi.dequant_tile(w16[t % w16_stages], i, ins[0], i, weights)

        def start(t, ins, outs):  # worker 0: HMX job t
            w = w16[t % w16_stages] if quantized else ins[0]
            hxl.hexagon.hmx_push(
                out[t % 2].ptr(0, 0), act.ptr(0, 0), w.ptr(0, 0), scales.ptr(0), mt, nc, kt
            )

        def wait(t, ins, outs):  # worker 0, one iteration later
            hxl.hexagon.hmx_pop()

        def convert(t, ins, outs):  # the team: job t's tiles -> f32 rows
            hi.rows_from_tiles(outs[0], out[t % 2], mt, nc, parallel=True)

        hxl.stream(
            n_chunks,
            loads=[(w_slots, lambda t: hxl.rows(Wt, t * nc * kt, nc * kt))],
            stores=[(y_slots, lambda t: hxl.rows(Y, 0, m, cols=(t * nc * TILE, nc * TILE)))],
            stages=[
                hxl.stage(dequantize if quantized else None, after=start),
                hxl.stage(convert, before=wait),
            ],
            depth=depth,
            shared=True,
        )

    return matmul_hmx


def hmx_inputs(m: int, n: int, k: int, seed: int = 0, *, weights: str = "f16"):
    """Inputs of :func:`make_hmx_kernel`: ``W`` tiled as the host repacks it.

    ``weights="f16"``: fp16 tiles in HMX layout; ``"q4_0"`` / ``"q8_0"``: ``W``
    quantized with ggml's reference quantizer, in llama.cpp's tiled format.
    """
    from tvm_tirx.backend.hexagon import hmx  # pylint: disable=import-outside-toplevel

    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, k))
    if weights == "f16":
        wt = hmx.tiles_from_matrix(w.astype(np.float16).T, transpose=True)
    else:
        wt = quant.tiles(*quant.quantize(w, weights), weights)
    return {
        "Wt": wt,
        "X": rng.standard_normal((m, k)).astype(np.float32),
        "Y": np.zeros((m, n), np.float32),
    }


def hmx_reference(Wt, X, *, weights: str = "f16", **_):
    """fp16 inputs, f32 accumulate, fp16 output tiles: what the HMX jobs compute.

    Quantized weights enter as the dequantizer leaves them, ``fp16(q * d)``.
    """
    from tvm_tirx.backend.hexagon import hmx  # pylint: disable=import-outside-toplevel

    k = X.shape[1]
    kt = k // TILE
    if weights == "f16":
        # Tile c * kt + d is block (d, c) of W^T, i.e. W^T[32d:32d+32, 32c:32c+32].
        w_t = np.block(
            [[hmx.from_tile(Wt[c * kt + d]) for c in range(Wt.shape[0] // kt)] for d in range(kt)]
        )
    else:
        n = Wt.shape[0] // kt * TILE
        w_t = quant.dequantize(*quant.untile(Wt, weights, n, k)).T
    x16 = X.astype(np.float16).astype(np.float32)
    return {"Y": (x16 @ w_t.astype(np.float32)).astype(np.float16).astype(np.float32)}


def reference(W, X, **_):
    return {"Y": (X.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32)}


def inputs(m: int, n: int, k: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    return {
        "W": rng.standard_normal((n, k)).astype(np.float32),
        "X": rng.standard_normal((m, k)).astype(np.float32),
        "Y": np.zeros((m, n), np.float32),
    }
