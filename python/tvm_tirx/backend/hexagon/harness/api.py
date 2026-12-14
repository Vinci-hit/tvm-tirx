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
"""Entry points of the Hexagon correctness harness."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from .. import dma
from .interp import Interpreter, StepLimit, Stopped, Unsupported, _where
from .report import Report
from .threads import DEFAULT_NUM_THREADS

#: VTCM of SM8750 (Snapdragon 8 Elite, Hexagon v79), the default chip.
DEFAULT_VTCM_CAPACITY = 8 * 2**20


@dataclass
class RunResult:
    """What one interpreted run produced."""

    outputs: dict  # parameter name -> numpy array, the final tensor contents
    report: Report
    steps: int
    #: Whether the run ended before the kernel did (an error or a coverage gap).
    stopped: bool = False


def _vtcm_capacity(func, target, vtcm_capacity):
    if vtcm_capacity is not None:
        return int(vtcm_capacity)
    return _target_attr(func, target, "vtcm-capacity") or DEFAULT_VTCM_CAPACITY


def _target_attr(func, target, name):
    if target is None:
        target = func.attrs.get("target") if func.attrs is not None else None
    if target is None:
        return None
    if isinstance(target, (str, dict)):
        from tvm_tirx.target import Target  # pylint: disable=import-outside-toplevel

        target = Target(target)
    value = target.attrs.get(name)
    return int(value) if value is not None and int(value) > 0 else None


def run(
    func,
    inputs: Mapping | None = None,
    *,
    target=None,
    vtcm_capacity: int | None = None,
    num_threads: int | None = None,
    queue_capacity: int = dma.DEFAULT_QUEUE_CAPACITY,
    max_steps: int = 50_000_000,
    fill: int = 0x00,
    check_fill: bool = True,
    _shadow: bool = True,
) -> RunResult:
    """Interpret ``func`` on the CPU with concrete ``inputs``.

    Parameters
    ----------
    func : PrimFunc
        The kernel, written with ``T.hexagon.*`` DMA ops and scalar/vector code.
    inputs : dict
        A value for every parameter: a numpy array for a tensor, a number for a
        scalar.  Arrays are copied; the originals are not changed.
    target : Target, str or dict, optional
        Supplies ``vtcm-capacity`` and ``num-cores``; defaults to the function's
        target attribute, then to SM8750 (8 MiB, 6 hardware threads).
    num_threads : int, optional
        Hardware threads in a ``T.parallel_launch`` team; overrides the target.
    fill : int
        The byte that memory nobody has written holds (VTCM, registers).
    check_fill : bool
        If the run read such bytes, run again with them filled with ``0xFF``
        (NaN in every float format) and report ``uninitialized_dependency``
        for each output that changes: lanes past the end of a row are fine to
        compute on, but must never reach a result.

    Returns
    -------
    RunResult
        ``outputs`` holds every tensor parameter after the run.  ``report``
        holds races, DMA protocol errors, bounds and VTCM errors, and coverage
        gaps (``incomplete``) if the run reached something it cannot model.
    """
    report = Report("hexagon-harness")
    interp = Interpreter(
        func,
        report,
        vtcm_capacity=_vtcm_capacity(func, target, vtcm_capacity),
        queue_capacity=queue_capacity,
        max_steps=max_steps,
        num_threads=num_threads or _target_attr(func, target, "num-cores") or DEFAULT_NUM_THREADS,
        fill=fill,
    )
    stopped = True
    try:
        interp.run(dict(inputs or {}))
        stopped = False
    except Unsupported as err:
        report.add(
            "unsupported",
            f"the harness cannot model {err} (at `{_where(err.node)}`); the run stopped there",
        )
    except Stopped:
        pass
    except StepLimit:
        report.add("step_limit", f"the run exceeded {max_steps} steps and was stopped")
    result = RunResult(interp.outputs(), report, interp.steps, stopped)
    if check_fill and interp.uninit_reads and not stopped:
        other = run(
            func,
            inputs,
            target=target,
            vtcm_capacity=vtcm_capacity,
            num_threads=num_threads,
            queue_capacity=queue_capacity,
            max_steps=2 * interp.steps + 10_000,
            fill=0xFF if fill != 0xFF else 0x00,
            check_fill=False,
            _shadow=False,
        )
        _compare_fills(result, other, fill, interp.uninit_reads)
    if _shadow and os.environ.get("TIRX_HEXAGON_HARNESS_DIFF"):
        from . import diff  # pylint: disable=import-outside-toplevel

        # Shadow run of the Rust engine for harness/diff.py; the result is unchanged.
        options = dict(
            target=target,
            vtcm_capacity=vtcm_capacity,
            num_threads=num_threads,
            queue_capacity=queue_capacity,
            max_steps=max_steps,
            fill=fill,
            check_fill=check_fill,
        )
        diff.shadow(result, func, inputs, options)
    return result


def _compare_fills(result: RunResult, other: RunResult, fill: int, sites: list) -> None:
    """Report each output of ``result`` that ``other`` (another fill byte) changes."""
    where = "; ".join(sites)
    hint = (
        "Lanes past the end of a row hold whatever VTCM held: keep them out of "
        "reductions and cross-lane moves (the hxl row loops mask them), store the "
        "last vector masked, and DMA or store every byte before it is read."
    )
    alt = 0xFF if fill != 0xFF else 0x00
    if other.stopped:
        first = next(
            (f for f in other.report.findings if f.status in ("error", "incomplete")), None
        )
        why = f"{first.kind}: {first.message}" if first is not None else "it stopped"
        result.report.add(
            "uninitialized_dependency",
            f"with never-written memory holding 0x{alt:02X} instead of 0x{fill:02X} the run "
            f"does not finish ({why}); never-written bytes are read by {where}",
            hint=hint,
        )
        return
    for name, got in result.outputs.items():
        alt_out = other.outputs[name]
        unit = np.dtype(f"u{got.dtype.itemsize}") if got.dtype.itemsize in (1, 2, 4, 8) else None
        if unit is None:
            differs = got.view(np.uint8) != alt_out.view(np.uint8)
        else:
            differs = got.view(unit) != alt_out.view(unit)
        if not differs.any():
            continue
        first = tuple(int(i) for i in np.argwhere(differs)[0])
        result.report.add(
            "uninitialized_dependency",
            f"{name}{list(first)} depends on memory nothing has written: it is {got[first]} "
            f"when that memory holds 0x{fill:02X} and {alt_out[first]} when it holds 0x{alt:02X} "
            f"({int(differs.sum())} of {differs.size} elements change); never-written bytes "
            f"are read by {where}",
            tensor=name,
            count=int(differs.sum()),
            first_index=list(first),
            hint=hint,
        )


def racecheck(func, inputs: Mapping | None = None, **kwargs) -> Report:
    """Run ``func`` once and return only the ordering, protocol and memory findings."""
    return run(func, inputs, **kwargs).report


def check(
    func,
    inputs: Mapping,
    expected: Mapping | Callable,
    *,
    rtol: float = 1e-3,
    atol: float = 1e-3,
    **kwargs,
) -> Report:
    """Run ``func``, then compare its outputs with a reference.

    ``expected`` maps parameter names to the arrays they should hold after the
    kernel, or is a callable that takes the inputs as keyword arguments (as
    fresh numpy copies) and returns such a mapping.  Only the named parameters
    are compared.  The report has the race findings of :func:`racecheck` plus a
    ``mismatch`` finding for each output that differs.
    """
    result = run(func, inputs, **kwargs)
    report = result.report
    if callable(expected):
        expected = expected(**{k: np.array(v, copy=True) for k, v in inputs.items()})
    if result.stopped:
        return report  # the outputs of a partial run say nothing
    for name, want in expected.items():
        if name not in result.outputs:
            raise ValueError(f"{name!r} is not a tensor parameter of the kernel")
        got = result.outputs[name]
        want = np.asarray(want)
        if got.shape != want.shape:
            raise ValueError(
                f"expected {name!r} has shape {want.shape}, the kernel's is {got.shape}"
            )
        g, w = got.astype(np.float64), want.astype(np.float64)
        bad = ~np.isclose(g, w, rtol=rtol, atol=atol, equal_nan=True)
        if bad.any():
            first = tuple(int(i) for i in np.argwhere(bad)[0])
            err = np.abs(g - w)[bad]
            report.add(
                "mismatch",
                f"{name}: {int(bad.sum())} of {bad.size} elements differ; first at {list(first)} "
                f"(got {got[first]}, expected {want[first]}); max abs error {float(err.max()):.6g}",
                tensor=name,
                count=int(bad.sum()),
                first_index=list(first),
            )
    return report
