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
"""The Rust engine of the harness (``rust/tirx-hexagon-harness``, ``libtirx_hexagon_harness``).

The Rust engine is the port of :mod:`.interp` in stages.  Stage 1 runs the scalar subset of
a kernel on one hardware thread (bindings, serial loops, ``while``, ``if``, asserts, scalar
arithmetic and math calls, tensor loads and stores, tensor allocation with VTCM accounting);
a run that reaches anything else stops with an ``unsupported`` finding, so its verdict is
``incomplete``, never ``clean``.  :func:`run` takes the arguments of :func:`.api.run` and
returns the same :class:`.api.RunResult`, so :mod:`.diff` can compare the two engines.

The library is found, in order, at ``$TIRX_HEXAGON_HARNESS_LIB`` (a file or a directory),
next to the TIRx libraries, and in the cargo target directories of a source tree
(``build/rust/target`` from the CMake build, ``rust/target`` from ``cargo build``).
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .api import RunResult, _compare_fills, _vtcm_capacity
from .report import Report

LIB_ENV = "TIRX_HEXAGON_HARNESS_LIB"
LIB_NAME = {"darwin": "libtirx_hexagon_harness.dylib", "win32": "tirx_hexagon_harness.dll"}.get(
    sys.platform, "libtirx_hexagon_harness.so"
)

_MODULE = None
_LOAD_ERROR: str | None = None


def library_candidates() -> list[Path]:
    """Where the library is looked for, in order."""
    from tvm_tirx import libinfo  # pylint: disable=import-outside-toplevel

    dirs: list[Path] = []
    env = os.environ.get(LIB_ENV)
    if env:
        path = Path(env)
        if path.is_file() or path.suffix in (".so", ".dylib", ".dll"):
            return [path]
        dirs.append(path)
    dirs += libinfo.package_lib_paths()
    root = Path(__file__).resolve().parents[5]  # the source tree, in a development install
    for target in (root / "build" / "rust" / "target", root / "rust" / "target"):
        dirs += [target / "release", target / "debug"]
    return [d / LIB_NAME for d in dirs]


def load():
    """The loaded library module, or None if it is not built (see :func:`load_error`)."""
    global _MODULE, _LOAD_ERROR  # pylint: disable=global-statement
    if _MODULE is not None or _LOAD_ERROR is not None:
        return _MODULE
    import tvm_ffi  # pylint: disable=import-outside-toplevel

    for path in library_candidates():
        if path.is_file():
            _MODULE = tvm_ffi.load_module(str(path))
            return _MODULE
    _LOAD_ERROR = (
        f"{LIB_NAME} was not found; build it with "
        "`cargo build --release -p tirx-hexagon-harness` in rust/, or set $" + LIB_ENV
    )
    return None


def load_error() -> str | None:
    """Why :func:`load` found no library, or None."""
    load()
    return _LOAD_ERROR


def available() -> bool:
    """Whether the Rust engine is built and loadable."""
    return load() is not None


def _is_tensor_type(ty) -> bool:
    return hasattr(ty, "shape") and hasattr(ty, "scope")


def run(
    func,
    inputs: Mapping | None = None,
    *,
    target=None,
    vtcm_capacity: int | None = None,
    num_threads: int | None = None,  # pylint: disable=unused-argument
    queue_capacity: int | None = None,  # pylint: disable=unused-argument
    max_steps: int = 50_000_000,
    fill: int = 0x00,
    check_fill: bool = True,
) -> RunResult:
    """Interpret ``func`` with the Rust engine; the arguments and result of :func:`.api.run`.

    ``num_threads`` and ``queue_capacity`` are accepted for the same call shape; stage 1 runs no
    thread team and no DMA queue.
    """
    module = load()
    if module is None:
        raise RuntimeError(_LOAD_ERROR)
    inputs = dict(inputs or {})
    arrays: dict[str, np.ndarray] = {}
    packed: dict = {}
    for param in func.params:
        name = param.name
        if name not in inputs:
            continue  # the engine reports the missing input
        value = inputs[name]
        if _is_tensor_type(param.ty):
            array = np.ascontiguousarray(np.asarray(value))
            arrays[name] = array
            packed[name] = [array.tobytes(), list(array.shape), str(array.dtype)]
        else:
            packed[name] = value.item() if isinstance(value, np.generic) else value
    options = {
        "vtcm_capacity": _vtcm_capacity(func, target, vtcm_capacity),
        "max_steps": int(max_steps),
        "fill": int(fill),
    }
    meta_json, out_bytes = module.run(func, packed, options)
    meta = json.loads(str(meta_json))
    report = Report("hexagon-harness")
    for finding in meta["findings"]:
        report.add(finding["kind"], finding["message"], **finding["details"])
    outputs = {}
    for name, data in out_bytes.items():
        array = arrays[str(name)]
        outputs[str(name)] = (
            np.frombuffer(bytes(data), dtype=array.dtype).reshape(array.shape).copy()
        )
    result = RunResult(outputs, report, int(meta["steps"]), bool(meta["stopped"]))
    uninit_reads = list(meta["uninit_reads"])
    if check_fill and uninit_reads and not result.stopped:
        other = run(
            func,
            inputs,
            target=target,
            vtcm_capacity=vtcm_capacity,
            max_steps=2 * result.steps + 10_000,
            fill=0xFF if fill != 0xFF else 0x00,
            check_fill=False,
        )
        _compare_fills(result, other, fill, uninit_reads)
    return result


__all__ = ["available", "library_candidates", "load", "load_error", "run"]
