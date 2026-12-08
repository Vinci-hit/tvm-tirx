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

Exact expansion for ``depth=2``, one load ``L`` and one store ``S``::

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
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from tvm_tirx.script import tirx as T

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


def stream(
    n,
    *,
    loads: Sequence[tuple[VBuf, Callable]] = (),
    stores: Sequence[tuple[VBuf, Callable]] = (),
    compute: Callable,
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
    depth : int
        Pipeline depth (2 = double buffering).

    Every task issues exactly one DMA job per load and per store; to skip a
    transfer return rows with ``n=0`` (a dummy job).
    """
    if not loads and not stores:
        raise ValueError("stream needs at least one load or store")
    if not isinstance(depth, int) or depth < 1:
        raise ValueError(f"depth must be a positive int, got {depth!r}")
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

    # Prologue: fill the ring.
    for b in range(depth):
        with T.if_(b < n):
            with T.then_():
                for slots, _ in stores:
                    push_dummy(slots, b)
                for slots, src in loads:
                    push_load(slots, src, b, b)

    with T.serial(n) as t:
        stage = t % depth if depth > 1 else 0
        for _ in range(len(stores) + len(loads)):
            T.hexagon.dma_pop()
        compute(t, [s[stage] for s, _ in loads], [s[stage] for s, _ in stores])
        for slots, dst in stores:
            push_store(slots, dst, t, stage)
        if loads:
            with T.if_(t + depth < n):
                with T.then_():
                    for slots, src in loads:
                        push_load(slots, src, t + depth, stage)
    T.hexagon.dma_flush()
