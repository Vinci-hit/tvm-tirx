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
"""Reductions: one number for a row, or for a whole tensor.

``HTP_OP_SUM_ROWS``, ``HTP_OP_SUM`` and ``HTP_OP_ARGMAX`` of llama.cpp's
``sum-rows-ops.c``, and ggml's ``mean`` (which llama.cpp's HTP backend leaves to
the CPU).  A reduction walks a *run* of consecutive elements and
keeps a *state* of a few vectors; one row of :data:`REDUCTIONS` is four
functions of that state:

``init(base)``
    the state of the empty run that starts at element ``base``;
``fold(state, v)``
    the state after 32 more elements, the f32 vector ``v``;
``merge(state, later)``
    the state of a run followed by the run ``later``;
``finish(state)``
    the result, in every lane of one vector.

====== ================================ ============================ ==========
kind   state                            fold                         per vector
====== ================================ ============================ ==========
sum    partial sums (qf32)              ``Vqf32_vadd_Vqf32Vsf``      1
mean   the same; ``finish`` times 1/n   ``Vqf32_vadd_Vqf32Vsf``      1
argmax largest so far, where, position  compare, two muxes, ``+32``  4
====== ================================ ============================ ==========

The state is lane-wise: lane ``j`` has seen every 32nd element.  ``finish``
combines the 32 lanes, once per result.  For ``argmax`` that is the largest
value and the smallest index among those that hold it, so the result is the
first of the largest elements, as ``numpy.argmax`` has it (a NaN is never
greater than anything, so it is passed over; a row of nothing but NaN or
``-inf`` gives 0).

Two kernels are made from a row of the table.

:func:`make_kernel`, one number per row (``sum_rows``, ``argmax`` of several
rows): the team streams blocks of rows through VTCM, a row is one
``hi.row_reduce``, and ``hi.store_lane`` writes its number to element ``r`` of
the block's results, so those go back to DDR as one DMA row (the masked store
of llama.cpp's ``sum_rows_block_*`` and ``hvx_vtcm_store_lane_i32``).

:func:`make_flat`, one number for the tensor read as a single run (``sum``,
``argmax`` of one row, e.g. of the logits): each worker streams its share in
chunks, input only, and keeps its state in a row of a team-shared VTCM
buffer.  Worker 0 has the end of the tensor: the share that may be short, and
the elements that did not fill a chunk.  After a barrier it merges the rows
in the order of the elements, finishes and writes the result.  llama.cpp does
the same with a scalar per thread (``partial_sums[ith]``, ``partial_max[ith]``)
that it gets by combining the lanes after every chunk; here the lanes are
combined once.

``X`` may be float32 or float16, and so may a sum; an index is int32.  f16
rows are widened to f32 on the way in: even and odd elements for the sum,
which no order can change (no shuffle, llama.cpp's ``_shuff`` conversion), and
in element order for ``argmax``, whose positions count.  An f16 sum is
clamped to +-65504 before it is narrowed.

Not written: rows too long for VTCM in :func:`make_kernel` (llama.cpp's
``argmax`` of several rows streams each row in chunks) and the split of the
rows among several devices.
"""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi
from tvm_tirx.backend.hexagon.lite.memory import lanes, padded

H = hxl.hvx

_FLOATS = ("float32", "float16")

#: One VTCM slot of row blocks: many short rows per DMA descriptor (as the converting copy).
BLOCK_BYTES = 32 * 1024

#: The most elements of a chunk of :func:`make_flat` (llama.cpp ``chunk_elems``).
CHUNK_ELEMS = 4096

#: Below this many elements one thread reduces a tensor (llama.cpp: ``n_hvx = 1``).
TEAM_ELEMS = 1024


class Reduction(NamedTuple):
    """One reduction: see the module.  ``state`` is a tuple of ``accs`` vectors.

    ``ref(x)`` is the numpy result per row of a float64 matrix.  ``out`` is
    the result's type when it is not a float (``"int32"``: an index).
    ``ordered``: ``fold`` must get the elements in the run's order.
    ``mean``: the result is ``finish`` over the number of elements reduced, as
    ggml-cpu's ``mean`` divides each row's sum by ``ne00`` (here one multiply
    by the f32 ``1/n``).
    """

    init: Callable
    fold: Callable
    merge: Callable
    finish: Callable
    ref: Callable
    accs: int = 1
    out: str | None = None
    ordered: bool = False
    mean: bool = False


def _sum_init(_base):
    return (hi.zero(),)


def _sum_fold(state, v):
    return (hi.let(H.Vqf32_vadd_Vqf32Vsf(state[0], v)),)


def _sum_merge(state, later):
    return (hi.let(H.Vqf32_vadd_Vqf32Vqf32(state[0], later[0])),)


def _sum_finish(state):
    return hi.reduce_sum_f32(hi.from_qf32(state[0]))


def _argmax_init(base):
    # (the largest of each lane, where it was, the element each lane sees next)
    position = H.Vw_vadd_VwVw(H.V_vsplat_R(base), hi.const_vec(range(hi.F32_LANES), "int32"))
    return hi.splat_f32(-math.inf), hi.zero(), hi.let(position)


def _argmax_fold(state, v):
    best, where, position = state
    greater = hi.let(H.Q_vcmp_gt_VsfVsf(v, best))
    return (
        hi.let(H.V_vmux_QVV(greater, v, best)),
        hi.let(H.V_vmux_QVV(greater, position, where)),
        hi.let(H.Vw_vadd_VwVw(position, H.V_vsplat_R(hi.F32_LANES))),
    )


def _argmax_merge(state, later):
    # the later run wins only where it is greater: of equal maxima the first stays
    best, where, _ = state
    their_best, their_where, position = later
    greater = hi.let(H.Q_vcmp_gt_VsfVsf(their_best, best))
    return (
        hi.let(H.V_vmux_QVV(greater, their_best, best)),
        hi.let(H.V_vmux_QVV(greater, their_where, where)),
        position,
    )


def _argmax_finish(state):
    return hi.reduce_argmax_f32(state[0], state[1])[1]


REDUCTIONS = {
    "sum": Reduction(_sum_init, _sum_fold, _sum_merge, _sum_finish, lambda x: x.sum(axis=1)),
    "mean": Reduction(
        _sum_init, _sum_fold, _sum_merge, _sum_finish, lambda x: x.mean(axis=1), mean=True
    ),
    "argmax": Reduction(
        _argmax_init,
        _argmax_fold,
        _argmax_merge,
        _argmax_finish,
        lambda x: x.argmax(axis=1),
        accs=3,
        out="int32",
        ordered=True,
    ),
}


def out_type(kind: str, dtype: str = "float32", out_dtype: str | None = None) -> str:
    """The type of ``Y``: the reduction's own (an index), else ``out_dtype`` or ``dtype``."""
    spec = REDUCTIONS[kind]
    if dtype not in _FLOATS:
        raise ValueError(f"X is float32 or float16, got {dtype!r}")
    if spec.out is not None:
        if out_dtype not in (None, spec.out):
            raise ValueError(f"the result of {kind} is {spec.out}, not {out_dtype}")
        return spec.out
    out_dtype = out_dtype or dtype
    if out_dtype not in _FLOATS:
        raise ValueError(f"the result of {kind} is float32 or float16, got {out_dtype!r}")
    return out_dtype


def _result(spec: Reduction, state, out_dtype: str, n: int):
    """``finish`` of ``n`` elements as lanes of ``out_dtype``: an f16 result is clamped,
    then narrowed."""
    value = spec.finish(state)
    if spec.mean:
        value = hi.mul_f32(value, hi.splat_f32(float(np.float32(1.0 / n))))
    if out_dtype == "float16":
        value = hi.clamp_f16_f32(value)
        return hi.f32_to_f16_shuff(value, value)
    return value


def _run(spec: Reduction, state, row):
    """Fold one VTCM row (or chunk) into ``state``."""
    return hi.row_reduce(spec.fold, state, [row], compute="float32", ordered=spec.ordered)


def make_kernel(
    rows: int,
    cols: int,
    *,
    kind: str = "sum",
    dtype: str = "float32",
    out_dtype: str | None = None,
    block: int | None = None,
    workers: int = 6,
):
    """``Y[r] = reduce(X[r, :])``: ``X`` is ``rows x cols``, ``Y`` one number per row.

    ``kind`` is a row of :data:`REDUCTIONS`.  ``block`` is the rows per DMA
    descriptor: by default a worker's share of the rows, at most what fills
    a 32 KiB slot.  The kernel is named ``sum_rows``, ``mean_rows``,
    ``argmax_rows``.
    """
    spec = REDUCTIONS[kind]
    out_dtype = out_type(kind, dtype, out_dtype)
    row_bytes = padded(cols, dtype) * np.dtype(dtype).itemsize
    block = block or max(1, min(-(-rows // workers), BLOCK_BYTES // row_bytes))

    def body(X, Y):
        hxl.device_entry(workers=workers)
        blocks = hi.row_blocks(rows, block)
        x_slots = hxl.vtcm((block, cols), dtype, stages=2, name="x")
        y_slots = hxl.vtcm((block,), out_dtype, stages=2, name="y")

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                state = _run(spec, spec.init(0), ins[0][r])
                hi.store_lane(outs[0], r, _result(spec, state, out_dtype, cols))

        hxl.stream(
            blocks.count,
            loads=[(x_slots, blocks.of(X))],
            stores=[(y_slots, blocks.per_row(Y))],
            compute=compute,
        )

    body.__name__ = f"{kind}_rows"
    abi = {"X": hxl.Tensor((rows, cols), dtype), "Y": hxl.Tensor((rows,), out_dtype)}
    return hxl.kernel(operands=abi)(body)


def flat_layout(n: int, dtype: str = "float32", chunk: int | None = None, workers=None):
    """``(chunk, workers)`` of :func:`make_flat` for ``n`` elements, after llama.cpp.

    The team for 1024 elements or more, one thread below.  A worker's share is
    ``n / workers`` elements in whole vectors (llama.cpp's ``elems_per_hvx``),
    read in chunks of at most 4096 elements.  llama.cpp's chunks are 4096
    elements and what is left of the share; here a share is equal chunks, so
    that one row loop folds them all.
    """
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"a tensor of {n!r} elements has nothing to reduce")
    if workers is None:
        workers = 6 if n >= TEAM_ELEMS else 1
    if chunk is None:
        share = padded(-(-n // workers), dtype)
        chunk = padded(-(-share // -(-share // CHUNK_ELEMS)), dtype)
    if not isinstance(chunk, int) or chunk < 1 or chunk % lanes(dtype):
        raise ValueError(f"chunk={chunk}: a chunk is whole vectors of {lanes(dtype)} {dtype}")
    return chunk, workers


def make_flat(
    n: int,
    *,
    kind: str = "sum",
    dtype: str = "float32",
    out_dtype: str | None = None,
    chunk: int | None = None,
    workers: int | None = None,
):
    """``Y[0] = reduce(X)``: ``X`` is ``n`` elements read as one run.

    The workers split the whole chunks of ``chunk`` elements among them, each
    a contiguous share.  The shares are dealt from the last worker down, so
    worker 0 has the end of the tensor: the share that may be short, and
    behind it the ``n mod chunk`` elements that fill no chunk, which it folds
    as well.  After a barrier it merges the states in the order of the
    elements.  ``chunk`` and ``workers`` default to :func:`flat_layout`.  The
    kernel is named after its ``kind``.
    """
    spec = REDUCTIONS[kind]
    out_dtype = out_type(kind, dtype, out_dtype)
    chunk, workers = flat_layout(n, dtype, chunk, workers)
    whole, rest = divmod(n, chunk)
    width = hi.F32_LANES

    def load(view):
        return tuple(view.vload(width * k) for k in range(spec.accs))

    def store(view, state):
        for k, value in enumerate(state):
            view.vstore(width * k, value)

    def body(X, Y):
        # before the entry: the team's copies
        states = hxl.vtcm((workers, width * spec.accs), "float32", name="states")
        last = hxl.vtcm((rest,), dtype, name="last") if rest else None
        result = hxl.vtcm((1,), out_dtype, name="result")
        hxl.device_entry(workers=workers)
        # The shares from the last worker down: worker 0's is the end of the tensor.
        first, count = hi.split(whole, worker=workers - 1 - hxl.worker_id())
        mine = states[hxl.worker_id()]
        store(mine, spec.init(first * chunk))
        if whole:
            x_slots = hxl.vtcm((chunk,), dtype, stages=2, name="x")

            def compute(t, ins, outs):
                store(mine, _run(spec, load(mine), ins[0]))

            hxl.stream(
                count,
                loads=[(x_slots, lambda t: hxl.rows(X, 0, 1, cols=((first + t) * chunk, chunk)))],
                compute=compute,
            )
        if rest:
            with hxl.leader():  # its own chunks, then the empty run where the rest starts
                hi.copy(hxl.rows(last), hxl.rows(X, 0, 1, cols=(whole * chunk, rest)))
                state = spec.merge(load(mine), spec.init(whole * chunk))
                store(mine, _run(spec, state, last))
        hxl.barrier()  # every worker's state is written
        with hxl.leader():
            state = load(states[workers - 1])
            for worker in reversed(range(workers - 1)):
                state = spec.merge(state, load(states[worker]))
            result.vstore(0, _result(spec, state, out_dtype, n))
            hi.copy(hxl.rows(Y), hxl.rows(result))

    body.__name__ = kind
    abi = {"X": hxl.Tensor((n,), dtype), "Y": hxl.Tensor((1,), out_dtype)}
    return hxl.kernel(operands=abi)(body)


def reference(kind: str = "sum", **_):
    """The numpy reference of either kernel: per row of ``X``, a 1-D ``X`` being one row."""
    spec = REDUCTIONS[kind]

    def ref(X, Y, **_):
        y = spec.ref(X.astype(np.float64).reshape(-1, X.shape[-1]))
        if Y.dtype == np.float16:
            y = np.clip(y, -65504.0, 65504.0)
        return {"Y": y.astype(Y.dtype)}

    return ref


def inputs(
    rows: int | None,
    cols: int,
    seed: int = 0,
    *,
    kind: str = "sum",
    dtype: str = "float32",
    out_dtype: str | None = None,
    **_,
):
    """Random operands for ``make_kernel(rows, cols, ...)``, or with ``rows=None`` for
    ``make_flat(cols, ...)``."""
    rng = np.random.default_rng(seed)
    shape = (cols,) if rows is None else (rows, cols)
    y = np.zeros(1 if rows is None else rows, out_type(kind, dtype, out_dtype))
    return {"X": rng.standard_normal(shape).astype(dtype), "Y": y}
