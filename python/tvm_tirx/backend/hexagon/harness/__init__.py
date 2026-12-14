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
"""Correctness harness for agent-written TIRx Hexagon kernels.

Modeled on NumSim / Racecheck in mlc-ai/tirx-harness, but for Hexagon and in
Python.  One call interprets the kernel on the CPU with concrete inputs and
checks two things at once:

* **Numerics**: :func:`check` compares the outputs with a reference.
* **Ordering**: every memory access and DMA event goes through a
  happens-before model (:mod:`.hb`), which reports races, DMA queue protocol
  errors, out-of-bounds accesses and VTCM over-allocation.

Memory nobody has written (VTCM, registers) starts as ``0x00``.  If a run
reads such bytes -- the last vector of a row whose lanes past the row are
padding is the usual case -- :func:`run` interprets the kernel again with
them ``0xFF`` (NaN in every float format) and reports
``uninitialized_dependency`` for each output that changes.  So padding may be
computed on but never reach a result, which a numeric check alone misses
when zeros happen to be harmless (a sum over unmasked padding).

Usage::

    from tvm_tirx.backend.hexagon import harness

    report = harness.check(kernel, {"A": a}, expected={"A": a + 1})
    report.print()
    report.require_clean()

HVX intrinsics (``T.hvx.*``) are executed with the semantics in
:mod:`.hvx_sem`, derived from the assembly syntax column of the instruction
table; vector stores (``vmem``) are checked for 128-byte alignment and go
through the race model like any other access.  Rows the syntax column
cannot express (vdmpy/vmpa/vtmpy, vlut, vcvt, f8/bf16, ...) are hand-written
in :mod:`.hvx_sem_hand`.  Lane orders are taken from the HVX reference and
have not been checked against hexagon-sim or hardware.

``vgather``/``vscatter`` run as asynchronous actors in VTCM: their bytes land
at ``T.hexagon.scatter_release`` (or when a later gather drains them), and
only a vector load of a gather's destination waits for it, so a scalar read,
DMA or HMX of that data without a release is reported as a race.

HMX matrix jobs (``T.hexagon.hmx_push`` / ``hmx_pop``) are async actors too:
the job reads its VTCM tiles at the push and writes the output tiles at the
matching pop; see :mod:`tvm_tirx.backend.hexagon.hmx` for the tile layout.
The chip has one HMX job queue: any thread of a team may push or pop, but two
threads that do without a barrier between them are reported
(``hmx_queue_race``), as are HVX writes of an operand not ordered before the
push and HVX reads of the output not ordered after the pop.

Hardware threads: ``T.parallel_launch`` / ``T.parallel`` loops run on a team
of threads (``num-cores`` of the target, 6 on SM8750), each with its own DMA
queue, and ``T.cpu_parallel_barrier()`` joins them; see :mod:`.threads`.

For all shapes at once, :func:`symcheck` proves with Z3 that accesses and
DMA rows stay in bounds, VTCM suffices, and no DMA job's bytes are touched
while it is in flight, or returns a counterexample shape; see :mod:`.symcheck`.

A Rust port of the interpreter (``rust/tirx-hexagon-harness``) is being built
in stages: :mod:`.native` runs it with the arguments of :func:`run`, and
:mod:`.diff` compares the two engines, one kernel at a time or over the whole
test suite (``$TIRX_HEXAGON_HARNESS_DIFF``).  Stage 1 covers scalar kernels on
one thread; anything else stops its run as ``incomplete``.

Verdicts are ``clean``, ``review``, ``incomplete`` and ``error``, as in
Racecheck.  A run that executes something the harness cannot model (an HVX
instruction without semantics, a nested parallel loop) is ``incomplete``, never
``clean``.
"""

from .api import DEFAULT_VTCM_CAPACITY, RunResult, check, racecheck, run
from .report import FINDING_KINDS, CheckFailed, Finding, Report
from .symcheck import SymcheckResult, symcheck

__all__ = [
    "DEFAULT_VTCM_CAPACITY",
    "FINDING_KINDS",
    "CheckFailed",
    "Finding",
    "Report",
    "RunResult",
    "SymcheckResult",
    "check",
    "racecheck",
    "run",
    "symcheck",
]
