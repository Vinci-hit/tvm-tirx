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
"""Verdicts and findings of the Hexagon correctness harness.

The surface follows the reports of NumSim's Racecheck in mlc-ai/tirx-harness so
that an agent reads both the same way:

* each :class:`Finding` has a ``status`` (``error``, ``incomplete`` or
  ``review``), a ``kind`` and a message;
* the report's verdict is the worst status, with precedence
  ``error > incomplete > review > clean``;
* ``incomplete`` means the run hit something the harness cannot model, so it
  cannot certify the kernel.  It is never reported as clean.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

VERDICT_PRIORITY = {"clean": 0, "review": 1, "incomplete": 2, "error": 3}
FINDING_STATUSES = frozenset(VERDICT_PRIORITY) - {"clean"}

#: Every finding kind the harness emits, with its status and a one-line meaning.
FINDING_KINDS = {
    # Races: two unordered accesses to the same bytes, at least one a write.
    "write_read": ("error", "a read is not ordered after an overlapping write"),
    "read_write": ("error", "a write is not ordered after an overlapping read"),
    "write_write": ("error", "two overlapping writes are not ordered"),
    # DMA queue protocol.
    "dma_pop_empty": ("error", "dma_pop with no outstanding DMA job"),
    "dma_queue_overflow": ("error", "more DMA jobs outstanding than the queue holds"),
    "dma_outstanding_at_exit": ("error", "DMA jobs still outstanding when the thread finishes"),
    "barrier_mismatch": ("error", "threads do not all meet at the same barrier"),
    "dma_descriptor": ("error", "a dma_push breaks a hardware descriptor limit"),
    # Memory.
    "out_of_bounds": ("error", "an access leaves its tensor's allocation"),
    "vtcm_capacity": ("error", "VTCM allocations exceed the chip's VTCM capacity"),
    "hvx_unaligned": (
        "error",
        "an aligned HVX store (vmem) uses an address that is not 128-aligned",
    ),
    "uninitialized_read": ("review", "a read of memory that nothing has written"),
    "uninitialized_dependency": (
        "error",
        "an output changes when memory nothing has written holds other bytes",
    ),
    # HMX queue.
    "hmx_pop_empty": ("error", "hmx_pop with no outstanding HMX job"),
    "hmx_outstanding_at_exit": ("error", "HMX jobs still outstanding when the kernel returns"),
    "hmx_queue_race": (
        "error",
        "two threads push or pop HMX jobs with no barrier between them",
    ),
    "hmx_queue_overflow": ("error", "more HMX jobs outstanding than the runtime holds"),
    "hmx_operand": ("error", "an hmx_push operand is not in VTCM, misaligned, or empty"),
    # HVX gather/scatter.
    "gather_scatter_not_vtcm": ("error", "a vgather or vscatter region is not in VTCM"),
    "scatter_conflict": (
        "error",
        "two lanes of one vscatter write the same bytes; which one wins is undefined",
    ),
    "scatter_unreleased": (
        "error",
        "vscatter/vgather still outstanding when the thread finishes (no scatter_release)",
    ),
    # Numerics.
    "mismatch": ("error", "an output differs from the reference"),
    "assert_failed": ("error", "an AssertStmt in the kernel failed"),
    # Coverage.
    "unsupported": ("incomplete", "the run executed something the harness cannot model"),
    "step_limit": ("incomplete", "the run exceeded the step budget"),
}


def _json_safe(value: Any):
    if is_dataclass(value):
        return {item.name: _json_safe(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


@dataclass(frozen=True)
class Finding:
    """One result of a harness run."""

    status: str
    kind: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in FINDING_STATUSES:
            raise ValueError(f"invalid finding status: {self.status!r}")

    @property
    def id(self) -> str:
        """A stable id built from the kind and details, for deduplication."""
        payload = json.dumps(_json_safe(self.details), sort_keys=True, default=str)
        digest = hashlib.sha256(f"{self.kind}:{payload}".encode()).hexdigest()[:16]
        return f"hexagon:{self.kind}:{digest}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "kind": self.kind,
            "message": self.message,
            "details": _json_safe(self.details),
        }


class CheckFailed(RuntimeError):
    """Raised by :meth:`Report.require_clean` when the verdict is not clean."""


class Report:
    """The findings of one harness run and their verdict."""

    def __init__(self, checker: str = "hexagon-harness"):
        self.checker = checker
        self._findings: dict[str, Finding] = {}

    # -- building ----------------------------------------------------------

    def add(self, kind: str, message: str, status: str | None = None, **details) -> Finding:
        """Record a finding; a finding with the same kind and details is kept once."""
        if status is None:
            status = FINDING_KINDS[kind][0]
        finding = Finding(status, kind, message, details)
        self._findings.setdefault(finding.id, finding)
        return finding

    def extend(self, other: Report) -> None:
        for finding in other.findings:
            self._findings.setdefault(finding.id, finding)

    # -- reading -----------------------------------------------------------

    @property
    def findings(self) -> list[Finding]:
        order = {"error": 0, "incomplete": 1, "review": 2}
        return sorted(self._findings.values(), key=lambda f: (order[f.status], f.kind))

    def by_kind(self, kind: str) -> list[Finding]:
        return [f for f in self.findings if f.kind == kind]

    @property
    def verdict(self) -> str:
        if not self._findings:
            return "clean"
        return max(self._findings.values(), key=lambda f: VERDICT_PRIORITY[f.status]).status

    def format(self) -> str:
        findings = self.findings
        lines = [f"{self.checker}: {self.verdict.upper()} ({len(findings)} findings)"]
        for f in findings:
            lines.append(f"  [{f.status.upper()}] {f.kind}: {f.message}")
            for key in ("first", "second"):
                if key in f.details:
                    lines.append(f"    {key}: {f.details[key]}")
            if "hint" in f.details:
                lines.append(f"    hint: {f.details['hint']}")
        return "\n".join(lines)

    def print(self) -> None:
        print(self.format())

    def to_dict(self) -> dict[str, Any]:
        return {
            "checker": self.checker,
            "verdict": self.verdict,
            "findings": [f.to_dict() for f in self.findings],
        }

    def require_clean(self) -> None:
        """Raise :class:`CheckFailed` unless the verdict is ``clean``."""
        if self.verdict != "clean":
            raise CheckFailed(self.format())

    def __repr__(self) -> str:
        return f"<Report {self.verdict} findings={len(self._findings)}>"
