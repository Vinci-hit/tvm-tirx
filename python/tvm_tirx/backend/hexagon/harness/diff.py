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
"""Compare the Python and the Rust engine of the harness on the same kernels.

Every stage of the Rust port must give the verdicts, finding kinds and outputs that the
Python engine gives, on every kernel the stage covers.  Two ways to check that:

* :func:`run_both` runs one kernel with both engines and returns the comparison.
* **Shadow runs over the test suite**: with ``$TIRX_HEXAGON_HARNESS_DIFF`` set to a file,
  every top-level :func:`.api.run` (so also :func:`.api.check` and :func:`.api.racecheck`)
  runs the Rust engine too and appends one JSON line with the comparison; the Python result is
  returned unchanged.  Then summarize the file::

      TIRX_HEXAGON_HARNESS_DIFF=/tmp/diff.jsonl pytest tests/python/backend/hexagon
      python -m tvm_tirx.backend.hexagon.harness.diff /tmp/diff.jsonl

Each comparison has a ``status``:

``agree``
    Same verdict, same finding kinds, same ``stopped``, and the same outputs (bit for bit,
    or for floats within ``rtol=1e-6``: numpy's math functions may differ from the
    correctly rounded result in the last bit).
``not_covered``
    The Rust run stopped at something this stage does not model (an ``unsupported`` finding
    the Python run does not have).  ``reason`` says what.
``disagree``
    Anything else: a bug of the port, listed in full by the summary.
``rust_error``
    The Rust engine raised; ``reason`` holds the error.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter

import numpy as np

DIFF_ENV = "TIRX_HEXAGON_HARNESS_DIFF"


def _kinds(result) -> list[str]:
    return sorted({f.kind for f in result.report.findings})


def _unsupported_reason(result) -> str:
    for finding in result.report.by_kind("unsupported"):
        # "the harness cannot model X (at `...`); the run stopped there" -> "X"
        message = finding.message.removeprefix("the harness cannot model ")
        return re.split(r" \(at `", message, maxsplit=1)[0]
    return ""


def _outputs_match(py_out: dict, rs_out: dict) -> tuple[str, str]:
    """('exact' | 'close' | 'differ', detail)."""
    if set(py_out) != set(rs_out):
        return "differ", f"tensors {sorted(py_out)} vs {sorted(rs_out)}"
    worst = "exact"
    for name, got in py_out.items():
        other = rs_out[name]
        if got.shape != other.shape or got.dtype != other.dtype:
            return "differ", f"{name}: {got.dtype}{got.shape} vs {other.dtype}{other.shape}"
        if got.tobytes() == other.tobytes():
            continue
        if got.dtype.kind == "f":
            g, o = got.astype(np.float64), other.astype(np.float64)
            if np.allclose(g, o, rtol=1e-6, atol=0, equal_nan=True):
                worst = "close"
                continue
        bad = np.argwhere(got.view(np.uint8) != other.view(np.uint8))
        return "differ", f"{name}: first differing byte {bad[0].tolist() if len(bad) else '?'}"
    return worst, ""


def compare(py, rs) -> dict:
    """Compare two :class:`.api.RunResult` of the same kernel and inputs."""
    record = {
        "py_verdict": py.report.verdict,
        "rs_verdict": rs.report.verdict,
        "py_kinds": _kinds(py),
        "rs_kinds": _kinds(rs),
        "py_steps": py.steps,
        "rs_steps": rs.steps,
        "py_stopped": py.stopped,
        "rs_stopped": rs.stopped,
    }
    rs_unsupported = "unsupported" in record["rs_kinds"]
    if rs_unsupported and "unsupported" not in record["py_kinds"]:
        record.update(status="not_covered", reason=_unsupported_reason(rs))
        return record
    problems = []
    if record["py_verdict"] != record["rs_verdict"]:
        problems.append("verdict")
    if record["py_kinds"] != record["rs_kinds"]:
        problems.append("kinds")
    if py.stopped != rs.stopped:
        problems.append("stopped")
    if not py.stopped and not rs.stopped:
        match, detail = _outputs_match(py.outputs, rs.outputs)
        record["outputs"] = match
        if match == "differ":
            problems.append(f"outputs ({detail})")
        if py.steps != rs.steps:
            problems.append("steps")
    record["status"] = "disagree" if problems else "agree"
    if problems:
        record["reason"] = ", ".join(problems)
    return record


def run_both(func, inputs=None, **kwargs) -> dict:
    """Run ``func`` with both engines (the arguments of :func:`.api.run`) and compare them."""
    from . import api  # pylint: disable=import-outside-toplevel

    py = api.run(func, inputs, _shadow=False, **kwargs)
    return _compare_with_rust(py, func, inputs, kwargs)


def _compare_with_rust(py, func, inputs, kwargs) -> dict:
    from . import native  # pylint: disable=import-outside-toplevel

    try:
        rs = native.run(func, inputs, **kwargs)
    except Exception as err:  # pylint: disable=broad-except
        return {"status": "rust_error", "reason": f"{type(err).__name__}: {err}"}
    return compare(py, rs)


def shadow(py, func, inputs, kwargs) -> None:
    """Called by :func:`.api.run`: with ``$TIRX_HEXAGON_HARNESS_DIFF`` set, run the Rust engine
    too and append the comparison to that file."""
    path = os.environ.get(DIFF_ENV)
    if not path:
        return
    from . import native  # pylint: disable=import-outside-toplevel

    if not native.available():
        record = {"status": "rust_error", "reason": native.load_error()}
    else:
        record = _compare_with_rust(py, func, inputs, kwargs)
    record["test"] = os.environ.get("PYTEST_CURRENT_TEST", "").removesuffix(" (call)")
    attrs = getattr(func, "attrs", None)
    record["kernel"] = str(attrs.get("global_symbol", "")) if attrs is not None else ""
    with open(path, "a", encoding="utf-8") as out:
        out.write(json.dumps(record) + "\n")


def summarize(records: list[dict]) -> str:
    """A text summary of comparisons: counts, what is not covered yet, and every disagreement."""
    status = Counter(r["status"] for r in records)
    lines = [f"{len(records)} runs: " + ", ".join(f"{k} {v}" for k, v in status.most_common())]
    covered = status["agree"] + status["disagree"]
    if covered:
        lines.append(f"covered by the Rust engine: {covered} runs, {status['agree']} agree")
    reasons = Counter(r.get("reason", "") for r in records if r["status"] == "not_covered")
    if reasons:
        lines.append("not covered yet (first unsupported construct):")
        lines += [f"  {n:6d}  {reason}" for reason, n in reasons.most_common(15)]
    bad = [r for r in records if r["status"] in ("disagree", "rust_error")]
    if bad:
        lines.append("disagreements and errors:")
        for r in bad:
            lines.append(
                f"  {r.get('test') or r.get('kernel') or '?'}: {r['status']}: {r.get('reason')}"
            )
            if r["status"] == "disagree":
                lines.append(
                    f"    python {r['py_verdict']} {r['py_kinds']} steps {r['py_steps']}; "
                    f"rust {r['rs_verdict']} {r['rs_kinds']} steps {r['rs_steps']}"
                )
    return "\n".join(lines)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m tvm_tirx.backend.hexagon.harness.diff <diff.jsonl>")
        return 2
    with open(argv[0], encoding="utf-8") as src:
        records = [json.loads(line) for line in src if line.strip()]
    print(summarize(records))
    return 1 if any(r["status"] in ("disagree", "rust_error") for r in records) else 0


if __name__ == "__main__":
    sys.exit(main())
