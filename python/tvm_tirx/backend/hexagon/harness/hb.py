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
"""Happens-before race detection over actors and byte footprints.

This is the event model of :mod:`tvm_tirx.backend.hexagon.dma`, made
executable.  It knows nothing about the IR: the interpreter reports events
(an actor accesses bytes, a thread pushes or pops a DMA job) and this module
decides which pairs of accesses race.

Actors
------
An *actor* is anything that touches memory concurrently with something else.
Today there are two kinds:

* ``thread``: a hardware thread running the kernel (like a CUDA thread, but a
  Hexagon thread is a whole scalar+HVX core context; there are 6 on SM8750).
* ``dma``: one DMA job, created by a ``dma_push`` (like one ``cp.async`` /
  TMA copy in flight).

Later kinds (HMX jobs, ``parallel_launch`` threads) are new actors; barriers
and mutexes are new edges.  Neither needs a change here.

Happens-before
--------------
Every actor carries a vector clock (``vc``), a sparse ``{actor_id: clock}``
map, exactly as in CUDA Racecheck or ThreadSanitizer.  An access made by actor
``a`` when its own clock was ``c`` happens before a later point of actor ``b``
iff ``b.vc[a] >= c``.  Edges are made by :meth:`HBState.fork` (``a`` starts
``b``: push) and :meth:`HBState.join` (``b`` waits for ``a`` to end: pop,
flush, and later barriers).

Shadow memory
-------------
Thread accesses are many and fine-grained (one element at a time), so each
thread keeps per-byte shadow arrays of the clock of its last write and last
read, as FastTrack does.  DMA jobs are few and coarse (one 2D region each), so
their accesses are kept as interval records.  A record is dropped once every
thread has joined the job, because nothing can race with it afterwards.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Allocation:
    """One tensor's backing memory, as flat bytes."""

    id: int
    name: str
    scope: str
    nbytes: int
    data: np.ndarray  # uint8, the values
    initialized: np.ndarray  # bool per byte

    def __repr__(self) -> str:
        return f"{self.name}({self.scope}, {self.nbytes} B)"


@dataclass
class Actor:
    id: int
    kind: str  # "thread" or "dma"
    name: str
    vc: dict = field(default_factory=dict)
    alive: bool = True  # a finished thread no longer needs to learn about other actors

    @property
    def clock(self) -> int:
        return self.vc[self.id]

    def tick(self) -> None:
        self.vc[self.id] += 1


@dataclass(eq=False)
class Event:
    """Where an access came from, for reporting.

    ``node`` is the IR statement; it is rendered only when a finding is made.
    """

    actor: Actor
    op: str  # "load", "store", "dma read", "dma write", ...
    node: object = None

    @property
    def where(self) -> str:
        return render(self.node)

    def __str__(self) -> str:
        return f"{self.actor.name} {self.op} at `{self.where}`"


_RENDERED: dict = {}


_DECL = re.compile(r"^\w+ = T\.(Var|dynamic)\(")


def render(node) -> str:
    """One-line source text of an IR node, with its file and line when known."""
    if node is None:
        return "?"
    key = id(node)
    if key not in _RENDERED:
        try:
            text = node.script()
        except Exception:  # pylint: disable=broad-except
            text = str(node)
        lines = [
            line.strip()
            for line in str(text).splitlines()
            if line.strip() and not line.startswith(("#", "from ")) and not _DECL.match(line)
        ]
        text = " ".join(lines)
        if len(text) > 120:
            text = text[:117] + "..."
        loc = getattr(node, "loc", None)
        line = getattr(loc, "start_line", 0) if loc is not None else 0
        if line:
            name = getattr(getattr(loc, "source_name", None), "name", "")
            text += f" ({os.path.basename(str(name))}:{line})"
        _RENDERED[key] = (node, text)
    return _RENDERED[key][1]


@dataclass
class AsyncRecord:
    actor: Actor
    clock: int
    alloc: Allocation
    intervals: list  # [(start, end)] byte ranges, end exclusive
    is_write: bool
    event: Event


def _overlap(a: list, b: list):
    """First overlapping byte range of two interval lists, or None."""
    for s1, e1 in a:
        for s2, e2 in b:
            lo, hi = max(s1, s2), min(e1, e2)
            if lo < hi:
                return lo, hi
    return None


class _ThreadShadow:
    """Per-byte clocks and events of one thread's last read and write of one allocation."""

    def __init__(self, nbytes: int):
        self.write_clock = np.full(nbytes, -1, dtype=np.int64)
        self.read_clock = np.full(nbytes, -1, dtype=np.int64)
        self.write_event = np.full(nbytes, -1, dtype=np.int32)
        self.read_event = np.full(nbytes, -1, dtype=np.int32)


class HBState:
    """Actors, clocks and shadow memory of one run; reports races to ``on_race``."""

    def __init__(self, on_race):
        self.on_race = on_race  # callable(kind, first: Event, second: Event, alloc, lo, hi)
        self.actors: list[Actor] = []
        self.events: list[Event] = []
        self._shadow: dict[tuple[int, int], _ThreadShadow] = {}
        self._async: list[AsyncRecord] = []

    # -- actors and edges --------------------------------------------------

    def new_actor(self, kind: str, name: str, parent: Actor | None = None) -> Actor:
        actor = Actor(len(self.actors), kind, name)
        if parent is not None:
            actor.vc = dict(parent.vc)
        actor.vc[actor.id] = 1
        self.actors.append(actor)
        return actor

    def fork(self, parent: Actor, kind: str, name: str) -> Actor:
        """``parent`` starts a new actor; everything ``parent`` did so far happens before it."""
        child = self.new_actor(kind, name, parent)
        parent.tick()
        return child

    def join(self, waiter: Actor, done: Actor) -> None:
        """``waiter`` waits for ``done`` to finish; everything ``done`` did happens before."""
        for key, value in done.vc.items():
            if waiter.vc.get(key, 0) < value:
                waiter.vc[key] = value
        waiter.tick()
        if waiter.kind == "thread":
            self.prune()

    def join_own(self, waiter: Actor, done: Actor) -> None:
        """``waiter`` waits for ``done``'s own accesses only, not for what ``done`` waited for."""
        waiter.vc[done.id] = max(waiter.vc.get(done.id, 0), done.vc.get(done.id, 0))
        waiter.tick()
        if waiter.kind == "thread":
            self.prune()

    def prune(self) -> None:
        """Drop asynchronous records that every live thread is ordered after.

        Only a thread's clock decides that, so only a thread's join calls it.
        """
        threads = [a for a in self.actors if a.kind == "thread" and a.alive]
        self._async = [
            r for r in self._async if not all(t.vc.get(r.actor.id, 0) >= r.clock for t in threads)
        ]

    # -- accesses ----------------------------------------------------------

    def _event_id(self, event: Event) -> int:
        self.events.append(event)
        return len(self.events) - 1

    def _shadow_of(self, thread: Actor, alloc: Allocation) -> _ThreadShadow:
        key = (thread.id, alloc.id)
        if key not in self._shadow:
            self._shadow[key] = _ThreadShadow(alloc.nbytes)
        return self._shadow[key]

    def access(self, actor: Actor, alloc: Allocation, intervals: list, is_write: bool, event):
        """Record that ``actor`` reads or writes ``intervals`` of ``alloc``; report races."""
        intervals = [(s, e) for s, e in intervals if e > s]
        if not intervals:
            return
        # Against thread shadows; an actor's own accesses are ordered by program order.
        for (tid, aid), shadow in self._shadow.items():
            if aid != alloc.id or tid == actor.id:
                continue
            known = actor.vc.get(tid, 0)
            for s, e in intervals:
                self._check_shadow(
                    shadow.write_clock,
                    shadow.write_event,
                    s,
                    e,
                    known,
                    "write_write" if is_write else "write_read",
                    alloc,
                    event,
                )
                if is_write:
                    self._check_shadow(
                        shadow.read_clock,
                        shadow.read_event,
                        s,
                        e,
                        known,
                        "read_write",
                        alloc,
                        event,
                    )
        # Against in-flight asynchronous records.
        for record in self._async:
            if record.alloc.id != alloc.id or record.actor.id == actor.id:
                continue
            if not (is_write or record.is_write):
                continue
            if actor.vc.get(record.actor.id, 0) >= record.clock:
                continue
            hit = _overlap(record.intervals, intervals)
            if hit is not None:
                kind = ("write_" if record.is_write else "read_") + (
                    "write" if is_write else "read"
                )
                self.on_race(kind, record.event, event, alloc, *hit)
        # Record.
        if actor.kind == "thread":
            shadow = self._shadow_of(actor, alloc)
            eid = self._event_id(event)
            clocks, events = (
                (shadow.write_clock, shadow.write_event)
                if is_write
                else (shadow.read_clock, shadow.read_event)
            )
            for s, e in intervals:
                clocks[s:e] = actor.clock
                events[s:e] = eid
        else:
            self._async.append(AsyncRecord(actor, actor.clock, alloc, intervals, is_write, event))

    def _check_shadow(self, clocks, events, s, e, known, kind, alloc, event):
        racy = np.nonzero(clocks[s:e] > known)[0]
        if racy.size:
            first = self.events[int(events[s + racy[0]])]
            self.on_race(kind, first, event, alloc, s + int(racy[0]), s + int(racy[-1]) + 1)
