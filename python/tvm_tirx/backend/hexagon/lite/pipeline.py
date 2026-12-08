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
"""The DMA ring: ``hxl.stream``, the one pipeline protocol of hexagon-lite.

Hexagon's DMA queue is a FIFO per hardware thread: ``dma_pop`` retires the
*oldest* job.  Nothing in the ISA says which pop belongs to which push, and that
bookkeeping is where hand-written pipelines go wrong (a missing pop retires the
wrong job; a reused slot is overwritten while its store is in flight).  This is
the third primitive family, the counterpart of tirx-lite's ``RingState`` /
``Pipeline``: the kernel says *what* moves, the protocol decides *when*.

It is llama.cpp's ``dma_pipe_{io,io2,in,out}_run`` (``htp/dma-pipeline.h``)
generalized to any number of loads and stores per task.  The trick is the
same: the prologue pushes a zero-row dummy job per output slot, so every
iteration pops exactly ``len(stores) + len(loads)`` jobs, in a fixed order.

Exact expansion for ``depth=2``, one load ``L`` and one store ``S``
(``finish=`` gives the lagged variant, see :func:`stream`)::

    for b in 0, 1:                                  # prologue
        if b < n:
            dma_push(S.slot[b], S.slot[b], nrows=0)  # dummy: frees out slot b
            dma_push(L.slot[b] <- src(b))
    for t in range(n):                              # runtime loop
        s = t % 2
        dma_pop()     # store of task t - 2, or the dummy: out slot s is free
        dma_pop()     # load of task t: in slot s is full
        compute(t, [L.slot[s]], [S.slot[s]])
        dma_push(dst(t) <- S.slot[s])
        if t + 2 < n:
            dma_push(L.slot[s] <- src(t + 2))      # refill the slot just read
    dma_flush()

The lagged variant (``finish=``, ``retire=``; same prologue and pops) is
llama.cpp's ``hmx_f16_mm_2d_pipelined``: ``compute`` only starts an
asynchronous job, and task ``t - 1`` completes while job ``t`` runs::

    for t in range(n):
        dma_pop(); dma_pop()                        # as above
        compute(t, [L.slot[s]], [S.slot[s]])        # e.g. hmx_push(job t)
        if t >= 1:
            p = (t - 1) % 2
            retire()                                # e.g. hmx_pop: job t - 1
            finish(t - 1, [L.slot[p]], [S.slot[p]])
            dma_push(dst(t - 1) <- S.slot[p])
            if t + 1 < n:
                dma_push(L.slot[p] <- src(t + 1))
    if n > 0:
        retire(); finish(n - 1, ...); dma_push(dst(n - 1) <- ...)
    dma_flush()

The pops still line up: iteration ``t`` retires the store of task ``t - 2``
and the load of task ``t``, both pushed by iteration ``t - 1``.  Anything the
asynchronous job writes needs its own two buffers (job ``t`` runs while
``finish(t - 1)`` reads the result of job ``t - 1``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from tvm_tirx.script import tirx as T
from tvm_tirx.script.ir_builder.base import IRBuilder

from .memory import Rows, VBuf, dma, rows


def _slot_rows(slot: VBuf, width: int) -> Rows:
    """All rows of one stage view of a VTCM buffer, ``width`` elements each."""
    return rows(slot, 0, slot.shape[0] if len(slot.shape) == 2 else 1, cols=(0, width))


def _check_slots(kind: str, slots: VBuf, depth: int):
    if not isinstance(slots, VBuf):
        raise TypeError(f"{kind} slots must be an hxl.vtcm buffer with a stage axis")
    if not slots.shape or not isinstance(slots.shape[0], int) or slots.shape[0] < depth:
        raise ValueError(
            f"{kind} buffer {slots.name} needs a leading stage axis of at least {depth}; "
            f"allocate it with hxl.vtcm(..., stages={depth})"
        )


def _guarded(cond, emit: Callable):
    """``emit()`` under ``if cond``; a Python bool decides at trace time."""
    if isinstance(cond, bool):
        if cond:
            emit()
        return
    with T.if_(cond):
        with T.then_():
            emit()


def stream(
    n,
    *,
    loads: Sequence[tuple[VBuf, Callable]] = (),
    stores: Sequence[tuple[VBuf, Callable]] = (),
    compute: Callable,
    finish: Callable | None = None,
    retire: Callable | None = None,
    depth: int = 2,
):
    """Run tasks ``0 .. n-1`` through a ``depth``-deep DDR->VTCM->HVX->VTCM->DDR ring.

    Parameters
    ----------
    n : int or Expr
        Number of tasks for this worker (may be a runtime value).
    loads : [(slots, src)]
        ``slots`` is a VTCM buffer with ``depth`` stages; ``src(t)`` returns the
        DDR rows (``hxl.rows``) task ``t`` reads into ``slots[t % depth]``.
    stores : [(slots, dst)]
        ``dst(t)`` returns the DDR rows that ``slots[t % depth]`` goes to.
    compute : (t, ins, outs) -> None
        Emits task ``t``'s HVX code; ``ins`` / ``outs`` are this task's stage
        views of the load / store buffers, in order.
    finish : (t, ins, outs) -> None, optional
        Makes the pipeline *lagged*: ``compute(t)`` may start asynchronous work
        (an HMX job) and ``finish(t)`` completes task ``t`` one iteration later,
        after ``compute(t + 1)`` has started the next job.  The store of task
        ``t`` and the refill of its load slots wait until after ``finish(t)``.
        This is ``hmx_f16_mm_2d_pipelined``'s overlap of HMX with HVX.
    retire : () -> None, optional
        Emitted right before each ``finish``: waits for the task's asynchronous
        job, e.g. ``hxl.hexagon.hmx_pop``.  Each ``compute`` must start exactly
        one such job.
    depth : int
        Pipeline depth (2 = double buffering; a lagged pipeline needs >= 2).

    Every task issues exactly one DMA job per load and per store; to skip a
    transfer return rows with ``n=0`` (a dummy job).  The lagged expansion is
    the plain one with ``finish(t - 1)`` + its store + its refill moved after
    ``compute(t)``; the per-iteration pops are unchanged.
    """
    if not loads and not stores:
        raise ValueError("stream needs at least one load or store")
    if not isinstance(depth, int) or depth < 1:
        raise ValueError(f"depth must be a positive int, got {depth!r}")
    if retire is not None and finish is None:
        raise ValueError("retire needs finish: it runs right before finish(t)")
    if finish is not None and depth < 2:
        raise ValueError("a lagged stream (finish=...) needs depth >= 2")
    for slots, _ in loads:
        _check_slots("load", slots, depth)
    for slots, _ in stores:
        _check_slots("store", slots, depth)

    def push_load(slots, src, t, stage):
        ddr = src(t)
        dma(_slot_rows(slots[stage], ddr.width), ddr)

    def push_store(slots, dst, t, stage):
        ddr = dst(t)
        dma(ddr, _slot_rows(slots[stage], ddr.width), nrows=ddr.n)

    def push_dummy(slots, stage):
        here = _slot_rows(slots[stage], slots.shape[-1])
        dma(here, here, nrows=0)

    def views(t):
        stage = t % depth if depth > 1 else 0
        return stage, [s[stage] for s, _ in loads], [s[stage] for s, _ in stores]

    def complete(t, refill: bool):
        """finish(t) if lagged, then task t's stores and the refill of its load slots."""
        stage, ins, outs = views(t)
        if finish is not None:
            if retire is not None:
                retire()
            finish(t, ins, outs)
        for slots, dst in stores:
            push_store(slots, dst, t, stage)
        if loads and refill:

            def refill_slots():
                for slots, src in loads:
                    push_load(slots, src, t + depth, stage)

            _guarded(t + depth < n, refill_slots)

    # Prologue: fill the ring.
    for b in range(depth):

        def fill(b=b):
            for slots, _ in stores:
                push_dummy(slots, b)
            for slots, src in loads:
                push_load(slots, src, b, b)

        _guarded(b < n, fill)

    with T.serial(n) as t:
        IRBuilder.name("t", t)  # reports then read `w[(t - 1) % 2, ...]`
        for _ in range(len(stores) + len(loads)):
            T.hexagon.dma_pop()
        _, ins, outs = views(t)
        compute(t, ins, outs)
        if finish is None:
            complete(t, refill=True)
        else:
            _guarded(t >= 1, lambda: complete(t - 1, refill=True))
    if finish is not None:
        _guarded(n > 0, lambda: complete(n - 1, refill=False))
    T.hexagon.dma_flush()
