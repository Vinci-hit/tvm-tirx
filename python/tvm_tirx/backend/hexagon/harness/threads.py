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
"""Hardware threads and barriers for the harness interpreter.

The kernel uses TIRx's generic CPU parallel constructs, which map onto
Hexagon hardware threads the way llama.cpp's ``work_queue_run`` does:

* ``with T.parallel_launch(): body`` starts a team of N workers (N = the
  target's ``num-cores``, 6 on SM8750).  Every worker runs ``body``; a tensor
  allocated in ``body`` is private to each worker (like each thread's own
  VTCM slice in llama.cpp), one allocated outside is shared.
* ``for i in T.parallel(n)`` inside the region splits the iterations into N
  contiguous chunks, one per worker.  Outside a region it launches its own
  team for the loop.
* ``T.cpu_parallel_barrier()`` waits until every worker of the team arrives.
  It must not be inside a parallel loop (codegen rejects that, because some
  workers might not reach it).

CUDA analogy: a team is one thread block whose "threads" are the Hexagon
hardware threads, and the barrier is ``__syncthreads()``.  Each worker also
has its own DMA queue, so a ``dma_pop`` only waits for the worker's own jobs.
HMX is the opposite: one unit and one job queue for the whole chip.  Any
worker may push or pop, and a pop retires the oldest job whoever pushed it,
but the runtime does not lock the queue, so two workers that use it need a
barrier between them (the usual shape: worker 0 drives HMX, the team does the
HVX work around each job).

Happens-before edges: the launching thread forks every worker (everything
before the region is visible to all of them), a barrier joins all workers'
vector clocks, and the end of the region joins every worker back into the
launching thread.

Scheduling is deterministic: workers run one at a time in Python threads,
each until it reaches a barrier or ends, then the next one runs.  Races are
found from the happens-before relation, not from the interleaving, so one
legal schedule is enough.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field

#: Hardware threads of SM8750 (Snapdragon 8 Elite), the default chip.
DEFAULT_NUM_THREADS = 6

#: Stack size for worker threads; the interpreter recurses once per IR level.
_STACK_SIZE = 64 * 2**20


@dataclass
class Context:
    """The per-thread state of the interpreter."""

    env: dict
    thread: object  # hb.Actor
    queue: deque = field(default_factory=deque)
    vtcm_pending: list = field(default_factory=list)  # outstanding vscatter/vgather, oldest first
    stmt: object = None
    team: Team | None = None
    worker: int | None = None
    in_parallel_loop: bool = False


class _Abort(BaseException):
    """Unwinds a worker when another worker failed."""


class Team:
    """N workers that run a body in lock step and meet at barriers."""

    def __init__(self, interp, parent: Context, size: int, node):
        self.interp = interp
        self.parent = parent
        self.size = size
        self.node = node
        self.cond = threading.Condition()
        self.turn = 0
        self.state = ["run"] * size  # "run", "barrier" or "done"
        self.barrier_nodes: list = [None] * size
        self.error: BaseException | None = None
        self.contexts: list[Context] = []

    # -- running -------------------------------------------------------------

    def run(self, body) -> None:
        """Run ``body(ctx)`` on every worker; return once all have finished."""
        hb = self.interp.hb
        for k in range(self.size):
            actor = hb.fork(self.parent.thread, "thread", f"thread {k}")
            self.contexts.append(
                Context(env=dict(self.parent.env), thread=actor, team=self, worker=k)
            )
        old_size = threading.stack_size()
        threading.stack_size(_STACK_SIZE)
        try:
            workers = [
                threading.Thread(target=self._worker, args=(k, body), daemon=True)
                for k in range(self.size)
            ]
        finally:
            threading.stack_size(old_size)
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        if self.error is not None:
            raise self.error
        for ctx in self.contexts:
            ctx.thread.alive = False
            hb.join(self.parent.thread, ctx.thread)

    def _worker(self, k: int, body) -> None:
        ctx = self.contexts[k]
        self.interp.set_context(ctx)
        try:
            self._wait_turn(k)
            body(ctx)
            self.interp.finish_thread(ctx)
        except _Abort:
            return
        except BaseException as err:  # pylint: disable=broad-except
            with self.cond:
                if self.error is None:
                    self.error = err
                self.state[k] = "done"
                self.cond.notify_all()
            return
        with self.cond:
            self.state[k] = "done"
            self._pass_turn(k)

    def _wait_turn(self, k: int) -> None:
        with self.cond:
            while self.turn != k and self.error is None:
                self.cond.wait()
            if self.error is not None:
                raise _Abort()

    def _pass_turn(self, k: int) -> None:
        """Give the turn to the next running worker, or release a barrier. Holds ``cond``."""
        for step in range(1, self.size + 1):
            j = (k + step) % self.size
            if self.state[j] == "run":
                self.turn = j
                self.cond.notify_all()
                return
        waiting = [j for j in range(self.size) if self.state[j] == "barrier"]
        if waiting:
            self._release(waiting)
        else:
            self.turn = -1  # everyone is done
        self.cond.notify_all()

    # -- barriers ------------------------------------------------------------

    def barrier(self, ctx: Context, node) -> None:
        """``ctx``'s worker arrives at a barrier; return when the team has passed it."""
        k = ctx.worker
        with self.cond:
            self.state[k] = "barrier"
            self.barrier_nodes[k] = node
            self._pass_turn(k)
        self._wait_turn(k)

    def _release(self, waiting: list) -> None:
        done = [j for j in range(self.size) if self.state[j] == "done"]
        nodes = {self.barrier_nodes[j].__chandle__() for j in waiting}
        if done:
            self.interp.barrier_error(
                f"threads {waiting} wait at a barrier that threads {done} never reach; "
                "on the device this hangs",
                self.barrier_nodes[waiting[0]],
            )
        elif len(nodes) > 1:
            self.interp.barrier_error(
                "threads wait at different barrier statements; on the device they would "
                "pair up wrongly",
                self.barrier_nodes[waiting[0]],
            )
        hb = self.interp.hb
        actors = [self.contexts[j].thread for j in waiting]
        merged: dict = {}
        for actor in actors:
            for key, value in actor.vc.items():
                merged[key] = max(merged.get(key, 0), value)
        for actor in actors:
            actor.vc = dict(merged)
            actor.vc[actor.id] = merged[actor.id] + 1
        hb.prune()
        for j in waiting:
            self.state[j] = "run"
            self.barrier_nodes[j] = None
        self.turn = waiting[0]

    # -- work splitting ------------------------------------------------------

    def chunk(self, k: int, begin: int, end: int, step: int) -> range:
        """The iterations of ``range(begin, end, step)`` that worker ``k`` runs."""
        iters = range(begin, end, step)
        per = -(-len(iters) // self.size)
        return iters[k * per : (k + 1) * per]
