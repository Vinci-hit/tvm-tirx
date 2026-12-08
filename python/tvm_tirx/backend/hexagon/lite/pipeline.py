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

With ``stages=[f0, f1, ..., f(K-1)]`` the stream is a software pipeline: stage
``k`` of task ``t`` runs in iteration ``t + k``, and an iteration runs its
stages in order, stage 0 of the newest task first.  A stage typically starts an
asynchronous job (an HMX job) that a later stage of the same task waits for, so
HMX runs task ``t``'s job while HVX works on older tasks.  Same prologue; a
task's slots stay its own from its first stage to its last, which is why
``depth >= K``::

    for i in range(n + K - 1):
        if i < n:
            dma_pop(); dma_pop()                    # store of i - depth, load of i
        for k in range(K):
            t = i - k
            if 0 <= t < n:
                f_k(t, [L.slot[t % depth]], [S.slot[t % depth]])
                if k == K - 1:                      # task t is done
                    dma_push(dst(t) <- S.slot[t % depth])
                    if t + depth < n:
                        dma_push(L.slot[t % depth] <- src(t + depth))
    dma_flush()

The pops still line up: iteration ``i`` retires the store of task
``i - depth`` and the load of task ``i``, both pushed by iteration
``i - depth + K - 1 < i``.  The kernel pops its own asynchronous jobs: HMX
jobs retire in push order too, so a stage that waits for task ``t``'s job pops
it once every job pushed before it has been popped.  Anything such a job
writes, or reads while HVX moves on, needs its own buffer per task in flight
(``hxl.hmx_tiles(..., stages=2)``); the harness reports a missing one.

``shared=True`` runs one stream for the whole team instead of one per worker:
the slots are team-shared VTCM, worker 0 issues every DMA push, pop and the
flush, and every worker runs every stage (each does its share, e.g. with
``hxl.parallel``).  Two barriers per iteration make the leader's DMA and the
team's compute meet, the fork and the join of llama.cpp's ``work_queue_run``::

    for i in range(n + K - 1):
        if i < n:
            leader: dma_pop(); dma_pop()
            barrier()                               # task i's loads are in
        for each active stage k, task t = i - k:
            f_k(t, ...)                             # every worker
            if k == K - 1:
                barrier()                           # task t's results are out
                leader: dma_push(store t); dma_push(load t + depth)
    leader: dma_flush()
    barrier()

A stage that hands work to the leader or takes it back (an HMX push after
the team's dequantization, the team's conversion after the leader's pop) puts
its own ``hxl.barrier()`` in between.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence

from tvm_tirx import tirx as _tx
from tvm_tirx.script import tirx as T
from tvm_tirx.script.ir_builder.base import IRBuilder

from . import entry
from .memory import Rows, VBuf, dma, is_shared, rows


def _slot_rows(slot: VBuf, width: int) -> Rows:
    """All rows of one stage view of a VTCM buffer, ``width`` elements each."""
    return rows(slot, 0, slot.shape[0] if len(slot.shape) == 2 else 1, cols=(0, width))


def _check_slots(kind: str, slots: VBuf, depth: int, shared: bool):
    if not isinstance(slots, VBuf):
        raise TypeError(f"{kind} slots must be an hxl.vtcm buffer with a stage axis")
    if not slots.shape or not isinstance(slots.shape[0], int) or slots.shape[0] < depth:
        raise ValueError(
            f"{kind} buffer {slots.name} needs a leading stage axis of at least {depth}; "
            f"allocate it with hxl.vtcm(..., stages={depth})"
        )
    if shared and not is_shared(slots.tensor):
        raise ValueError(
            f"a shared stream's {kind} buffer {slots.name} is filled by worker 0 and used by "
            "every worker: allocate it with hxl.vtcm(...) before hxl.device_entry"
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
    compute: Callable | None = None,
    stages: Sequence[Callable] | None = None,
    depth: int = 2,
    shared: bool = False,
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
        Emits task ``t``'s code; ``ins`` / ``outs`` are this task's stage views
        of the load / store buffers, in order.  Shorthand for ``stages=[compute]``.
    stages : [(t, ins, outs) -> None]
        A software pipeline: stage ``k`` of task ``t`` runs ``k`` iterations
        after stage 0 (see the module docstring).  The task's stores and the
        refill of its load slots follow its last stage.
    depth : int
        Ring depth (2 = double buffering); at least the number of stages.
    shared : bool
        One stream for the team (see the module docstring): team-shared
        slots, worker 0 moves the data, every worker computes; ``n`` must be
        the same on every worker.  Default: each worker runs its own stream
        over its own slots.

    Every task issues exactly one DMA job per load and per store; to skip a
    transfer return rows with ``n=0`` (a dummy job).
    """
    if (compute is None) == (stages is None):
        raise ValueError("stream takes either compute= or stages=")
    stages = [compute] if compute is not None else list(stages)
    n_stages = len(stages)
    if not n_stages:
        raise ValueError("stages must not be empty")
    if not loads and not stores:
        raise ValueError("stream needs at least one load or store")
    if not isinstance(depth, int) or depth < 1:
        raise ValueError(f"depth must be a positive int, got {depth!r}")
    if depth < n_stages:
        raise ValueError(
            f"a {n_stages}-stage stream needs depth >= {n_stages}: a task keeps its slots "
            "from its first stage to its last"
        )
    for slots, _ in loads:
        _check_slots("load", slots, depth, shared)
    for slots, _ in stores:
        _check_slots("store", slots, depth, shared)
    # The DMA of a shared stream is the leader's; the barriers are no-ops for one worker.
    lead = entry.leader if shared else contextlib.nullcontext
    meet = entry.barrier if shared else (lambda: None)

    def push_load(slots, src, t, stage):
        ddr = src(t)
        dma(_slot_rows(slots[stage], ddr.width), ddr)

    def push_store(slots, dst, t, stage):
        ddr = dst(t)
        dma(ddr, _slot_rows(slots[stage], ddr.width), nrows=ddr.n)

    def push_dummy(slots, stage):
        here = _slot_rows(slots[stage], slots.shape[-1])
        dma(here, here, nrows=0)

    def run(k, t):
        """Stage k of task t; after the last stage, t's stores and its slots' refill."""
        stage = t % depth if depth > 1 else 0
        stages[k](t, [s[stage] for s, _ in loads], [s[stage] for s, _ in stores])
        if k < n_stages - 1:
            return
        meet()
        with lead():
            for slots, dst in stores:
                push_store(slots, dst, t, stage)
            if loads:

                def refill():
                    for slots, src in loads:
                        push_load(slots, src, t + depth, stage)

                _guarded(t + depth < n, refill)

    # Prologue: fill the ring.
    with lead():
        for b in range(depth):

            def fill(b=b):
                for slots, _ in stores:
                    push_dummy(slots, b)
                for slots, src in loads:
                    push_load(slots, src, b, b)

            _guarded(b < n, fill)

    def pops():
        with lead():
            for _ in range(len(stores) + len(loads)):
                T.hexagon.dma_pop()
        meet()

    if n_stages == 1:
        with T.serial(n) as t:
            IRBuilder.name("t", t)  # reports then read `x[t % 2, ...]`
            pops()
            run(0, t)
    else:
        last = n_stages - 1
        with T.serial(n + last) as i:
            IRBuilder.name("i", i)
            _guarded(i < n, pops)
            for k in range(n_stages):
                if k == 0:
                    active = i < n
                elif k == last:
                    active = i >= k
                else:
                    active = _tx.And(i >= k, i < n + k)
                _guarded(active, lambda k=k: run(k, i - k))
    with lead():
        T.hexagon.dma_flush()
    meet()


def copies(n, *, dst: Callable, src: Callable, in_flight: int = 8):
    """``n`` DMA copies ``dst(t) <- src(t)`` with at most ``in_flight`` outstanding.

    The ring without VTCM slots: llama.cpp's push-until-full loop for copies
    that need no compute (``get_rows`` of one type, ``cpy``, ``concat``), DDR to
    DDR or into VTCM.  Nothing is reused, so the bound only keeps the queue
    (255 jobs) from overflowing::

        for t in range(n):
            dma_push(dst(t) <- src(t))
            dma_wait(in_flight)
        dma_flush()

    ``src(t)`` may read memory (a row index loaded from VTCM): that is how a
    gather of rows is written.
    """
    if not 0 < in_flight < 255:
        raise ValueError(f"in_flight={in_flight} must be in 1..254 (the queue holds 255 jobs)")
    with T.serial(n) as t:
        IRBuilder.name("t", t)
        dma(dst(t), src(t))
        T.hexagon.dma_wait(in_flight)
    T.hexagon.dma_flush()
