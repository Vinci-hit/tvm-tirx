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
the slots are team-shared VTCM, worker 0 (the leader) issues every DMA push
and pop, and every worker runs every stage and does its share of it
(``hxl.parallel``).  A stage may name what the leader does around it,
``hxl.stage(work, before=, after=)``: ``before`` waits for what the stage
reads (``hmx_pop``), ``after`` starts what consumes its results
(``hmx_push``).  The protocol puts exactly one barrier in front of each
stage; the leader's ``before`` of that stage runs ahead of the barrier and
the ``after`` of the stage that just ended runs behind it.  The DMA pops are
the ``before`` of stage 0, and a task's stores and the refill of its slots
are the ``after`` of its last stage::

    for i in range(n + K):                          # K stages
        for k in range(K):                          # stage k runs task t = i - k
            leader: (k == 0: dma_pop(); dma_pop());  before_k(t)
            barrier()
            leader: after_(k-1)(t + 1)              # k == 0: after_(K-1)(i - K),
                                                    #   then that task's DMA pushes
            work_k(t)                               # every worker
    leader: dma_flush()
    barrier()                                       # the stream is over for everyone

So the team meets once per stage, where llama.cpp's ``work_queue_run`` forks
and joins around each one, and a kernel cannot leave out the barrier between
the team's tiles and the leader's HMX job.  A task's DMA pushes come one
barrier after its last stage, which is why a shared stream needs
``depth >= K + 1``.  Everything else is the per-worker protocol: a stage
without ``before`` / ``after`` just runs, and a stage's own ``hxl.barrier()``
or ``hxl.leader()`` still means what it says.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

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


@dataclass(frozen=True)
class Stage:
    """One stage of a staged stream: see :func:`stage`."""

    work: Callable | None = None
    before: Callable | None = None
    after: Callable | None = None


def stage(
    work: Callable | None = None,
    *,
    before: Callable | None = None,
    after: Callable | None = None,
) -> Stage:
    """A stage of ``hxl.stream(stages=[...])`` with what the leader does around it.

    All three take ``(t, ins, outs)`` like a plain stage function.

    * ``before``: wait for what the stage reads, typically ``hmx_pop()`` of the
      job an earlier stage of this task started.
    * ``work``: the stage itself.
    * ``after``: start what consumes the stage's results, typically
      ``hmx_push(...)`` of a job a later stage of this task pops.

    In a shared stream ``work`` runs on every worker and ``before`` / ``after``
    on worker 0 only, on the far sides of the barriers that open and close the
    stage, so the team's writes are ordered before the push and the pop before
    the team's reads.  In a per-worker stream the three just run in order.
    """
    return Stage(work, before, after)


def _between(i, lo: int, hi):
    """``lo <= i < hi`` as a condition on the loop variable (``i >= 0`` always holds)."""
    upper = i < hi
    return upper if lo == 0 else _tx.And(i >= lo, upper)


def _parse_load(entry_load, last: int) -> tuple[VBuf, Callable, int]:
    """Normalize a ``loads`` entry to ``(slots, src, release_stage)``."""
    if len(entry_load) == 2:
        return entry_load[0], entry_load[1], last
    if len(entry_load) == 3:
        slots, src, release = entry_load
        if not isinstance(release, int) or isinstance(release, bool) or not 0 <= release <= last:
            raise ValueError(f"load release stage must be an int in 0..{last}, got {release!r}")
        return slots, src, release
    raise ValueError(
        f"load entry must be (slots, src) or (slots, src, release), got {entry_load!r}"
    )


def stream(
    n,
    *,
    loads: Sequence[tuple[VBuf, Callable] | tuple[VBuf, Callable, int]] = (),
    stores: Sequence[tuple[VBuf, Callable]] = (),
    compute: Callable | Stage | None = None,
    stages: Sequence[Callable | Stage] | None = None,
    depth: int | None = None,
    shared: bool = False,
):
    """Run tasks ``0 .. n-1`` through a ``depth``-deep DDR->VTCM->HVX->VTCM->DDR ring.

    Parameters
    ----------
    n : int or Expr
        Number of tasks for this worker (may be a runtime value).
    loads : [(slots, src)] or [(slots, src, release)]
        ``slots`` is a VTCM buffer with ``depth`` stages; ``src(t)`` returns the
        DDR rows (``hxl.rows``) task ``t`` reads into ``slots[t % depth]``.  In
        a ``shared=True`` stream, an optional ``release`` stage index
        (``0 <= release < len(stages)``, in non-decreasing order across loads)
        lets a buffer be refilled right after the barrier closing stage
        ``release``, requiring only ``depth + release`` slots (default
        ``depth=2``) instead of ``len(stages) + 1``.  When combined with
        ``stores``, every load must have ``release == 0``, and each store buffer
        needs ``depth`` slots (stores are popped before the last stage's barrier
        so stage 0 never stalls waiting for a prior store behind the load).
    stores : [(slots, dst)]
        ``dst(t)`` returns the DDR rows that ``slots[t % depth]`` goes to.
    compute : (t, ins, outs) -> None, or hxl.stage(...)
        Emits task ``t``'s code; ``ins`` / ``outs`` are this task's stage views
        of the load / store buffers, in order.  Shorthand for ``stages=[compute]``.
    stages : [(t, ins, outs) -> None, or hxl.stage(...)]
        A software pipeline: stage ``k`` of task ``t`` runs ``k`` iterations
        after stage 0 (see the module docstring).  The task's stores and the
        refill of its load slots follow its last stage.
    depth : int
        Ring depth, at least the number of stages.  Default: one more than
        the stages (double buffering for one stage), so that a task's loads
        run under the iteration before it.  With per-load ``release`` stages,
        ``depth`` is the prologue fill depth (default 2, at least 2) and each
        load needs ``depth + release`` slots.
    shared : bool
        One stream for the team (see the module docstring): team-shared
        slots, worker 0 moves the data, every worker computes, one barrier
        per stage; ``n`` must be the same on every worker and ``depth`` at
        least one more than the stages.  Default: each worker runs its own
        stream over its own slots.

    Every task issues exactly one DMA job per load and per store; to skip a
    transfer return rows with ``n=0`` (a dummy job).
    """
    if (compute is None) == (stages is None):
        raise ValueError("stream takes either compute= or stages=")
    stages = [compute] if compute is not None else list(stages)
    stages = [s if isinstance(s, Stage) else Stage(s) for s in stages]
    n_stages = len(stages)
    if not n_stages:
        raise ValueError("stages must not be empty")
    if not loads and not stores:
        raise ValueError("stream needs at least one load or store")
    last = n_stages - 1
    parsed_loads = [_parse_load(entry_load, last) for entry_load in loads]
    early_release = any(rel < last for _, _, rel in parsed_loads)
    if early_release:
        if not shared:
            raise ValueError("per-load release stages are only supported for shared=True streams")
        releases = [rel for _, _, rel in parsed_loads]
        if stores and any(rel != 0 for rel in releases):
            raise ValueError(
                "per-load release with stores requires all load release stages to be 0, "
                f"got {releases}"
            )
        if releases != sorted(releases):
            raise ValueError(
                f"loads with release stages must be in non-decreasing stage order, got {releases}"
            )
        fill_depth = 2 if depth is None else depth
        if not isinstance(fill_depth, int) or isinstance(fill_depth, bool) or fill_depth < 2:
            raise ValueError(f"depth must be an int >= 2 with per-load release, got {fill_depth!r}")
        load_specs = [(slots, src, rel, fill_depth + rel) for slots, src, rel in parsed_loads]
        for slots, _, _, slot_depth in load_specs:
            _check_slots("load", slots, slot_depth, shared)
    else:
        if depth is None:
            depth = n_stages + 1
        if not isinstance(depth, int) or depth < 1:
            raise ValueError(f"depth must be a positive int, got {depth!r}")
        if depth < n_stages:
            raise ValueError(
                f"a {n_stages}-stage stream needs depth >= {n_stages}: a task keeps its slots "
                "from its first stage to its last"
            )
        if shared and depth < n_stages + 1:
            raise ValueError(
                f"a shared {n_stages}-stage stream needs depth >= {n_stages + 1}: worker 0 pushes "
                "a task's stores and refills its slots one barrier after its last stage"
            )
        fill_depth = depth
        load_specs = [(slots, src, last, depth) for slots, src, _ in parsed_loads]
        for slots, _, _, slot_depth in load_specs:
            _check_slots("load", slots, slot_depth, shared)
    for slots, _ in stores:
        _check_slots("store", slots, fill_depth, shared)

    def push_load(slots, src, t, slot):
        ddr = src(t)
        dma(_slot_rows(slots[slot], ddr.width), ddr)

    def push_store(slots, dst, t, slot):
        ddr = dst(t)
        dma(ddr, _slot_rows(slots[slot], ddr.width), nrows=ddr.n)

    def push_dummy(slots, slot):
        here = _slot_rows(slots[slot], slots.shape[-1])
        dma(here, here, nrows=0)

    def call(fn, t):
        """``fn`` on task ``t``'s stage views of the load and store buffers."""
        if fn is not None:
            ins = [s[t % d if d > 1 else 0] for s, _, _, d in load_specs]
            outs = [s[t % fill_depth if fill_depth > 1 else 0] for s, _ in stores]
            fn(t, ins, outs)

    def finish(t):
        """Task ``t`` is done: its stores, and the refill of its load slots."""
        slot = t % fill_depth if fill_depth > 1 else 0
        for slots, dst in stores:
            push_store(slots, dst, t, slot)
        if load_specs and not early_release:

            def refill():
                for slots, src, _, _ in load_specs:
                    push_load(slots, src, t + fill_depth, slot)

            _guarded(t + fill_depth < n, refill)

    def fill_ring():
        for b in range(fill_depth):

            def fill(b=b):
                if not early_release:
                    for slots, _ in stores:
                        push_dummy(slots, b)
                for slots, src, _, _ in load_specs:
                    push_load(slots, src, b, b)

            _guarded(b < n, fill)

    def pops():
        n_pops = len(load_specs) if early_release else len(stores) + len(load_specs)
        for _ in range(n_pops):
            T.hexagon.dma_pop()

    def pop_stores():
        for _ in range(len(stores)):
            T.hexagon.dma_pop()

    if shared:
        # One barrier in front of each stage.  Ahead of it the leader waits for
        # what the stage reads; behind it the leader starts what consumes the
        # stage that just ended (for stage 0: the last stage of iteration i - 1,
        # whose task is then done).
        with entry.leader():
            fill_ring()
        with T.serial(n + n_stages) as i:
            IRBuilder.name("i", i)
            for k in range(n_stages):
                task = i - k if k else i  # stage k runs task i - k
                active = _between(i, k, n + k)
                if k == 0:
                    ended = i >= n_stages  # task i - K left the last stage
                    always = isinstance(n, int) and n >= n_stages
                    meet = True if always else _tx.Or(active, ended)
                else:
                    ended = _between(i, k - 1, n + k - 1)  # stage k - 1 ran task i - k + 1
                    meet = _between(i, k - 1, n + k)

                def before(k=k, task=task):
                    with entry.leader():
                        if k == 0:
                            pops()
                        call(stages[k].before, task)

                def after(k=k):
                    with entry.leader():
                        if k == 0:
                            call(stages[last].after, i - n_stages)
                            finish(i - n_stages)
                        else:
                            call(stages[k - 1].after, i - (k - 1) if k > 1 else i)

                if k == 0 or stages[k].before is not None:
                    _guarded(active, before)
                has_store_pops = not (isinstance(n, int) and n <= fill_depth)
                if k == last and early_release and stores and has_store_pops:
                    store_pop_cond = _between(i, n_stages + fill_depth - 1, n + n_stages - 1)

                    def before_stores():
                        with entry.leader():
                            pop_stores()

                    _guarded(store_pop_cond, before_stores)
                _guarded(meet, entry.barrier)
                after_k0 = (not early_release or bool(stores)) and k == 0
                has_after = after_k0 or stages[k - 1].after is not None
                if has_after:
                    _guarded(ended, after)
                if early_release and not (isinstance(n, int) and n <= fill_depth):
                    rel_stage = last if k == 0 else k - 1
                    refill_loads = [spec for spec in load_specs if spec[2] == rel_stage]
                    if refill_loads:
                        nxt = (i - 1) + fill_depth if k == 0 else i + fill_depth
                        cond = _tx.And(i >= 1, nxt < n) if k == 0 else nxt < n

                        def refill_early(refill_loads=refill_loads, nxt=nxt):
                            with entry.leader():
                                for slots, src, _, slot_depth in refill_loads:
                                    push_load(slots, src, nxt, nxt % slot_depth)

                        _guarded(cond, refill_early)
                if stages[k].work is not None:
                    _guarded(active, lambda k=k, task=task: call(stages[k].work, task))
        with entry.leader():
            T.hexagon.dma_flush()
        entry.barrier()  # the last stores have landed, the slots are free: for every worker
        return

    def run(k, t):
        """Stage k of task t; after the last stage, t's stores and its slots' refill."""
        call(stages[k].before, t)
        call(stages[k].work, t)
        call(stages[k].after, t)
        if k == last:
            finish(t)

    fill_ring()
    if n_stages == 1:
        with T.serial(n) as t:
            IRBuilder.name("t", t)  # reports then read `x[t % 2, ...]`
            pops()
            run(0, t)
    else:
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
    T.hexagon.dma_flush()


def copies(n, *, dst: Callable, src: Callable, in_flight: int = 8):
    """``n`` DMA copies ``dst(t) <- src(t)`` with at most ``in_flight`` outstanding.

    The ring without VTCM slots: llama.cpp's push-until-full loop for copies
    that need no compute (``get_rows`` and ``set_rows`` of one type, the pieces
    of ``hi.fill``), DDR to DDR or between DDR and VTCM.  Nothing is reused, so
    the bound only keeps the queue (255 jobs) from overflowing::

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
