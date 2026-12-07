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
"""Host tests of the SDK-free Hexagon runtime shims (parallel launch, barrier, VTCM).

The shims are plain C11; this compiles them for the host with POSIX threads
and runs a C driver.  That checks the barrier and the VTCM layout logic, not
the DSP (no device or simulator here).
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[5]
RUNTIME = ROOT / "src" / "backend" / "hexagon" / "runtime"
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    if CC is None:
        pytest.skip("no C compiler")
    out = tmp_path_factory.mktemp("shims") / "shim_test"
    subprocess.run(
        [
            CC,
            "-std=c11",
            "-O1",
            "-Wall",
            "-Werror",
            "-pthread",
            f"-I{RUNTIME}",
            str(Path(__file__).with_name("shim_test_main.c")),
            str(RUNTIME / "tirx_hexagon_parallel.c"),
            str(RUNTIME / "tirx_hexagon_vtcm.c"),
            str(RUNTIME / "tirx_hexagon_hmx.c"),
            "-o",
            str(out),
        ],
        check=True,
    )
    return out


def run(driver, mode="all"):
    return subprocess.run([str(driver), mode], capture_output=True, text=True, timeout=120)


def test_barrier_launch_pool_and_vtcm_layout(driver):
    proc = run(driver)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"


@pytest.mark.parametrize(
    "mode, message",
    [
        ("vtcm_overflow", "kernel needs 512 bytes, 256 bound"),
        ("vtcm_unbound", "no VTCM bound"),
        ("vtcm_workers_overflow", "6 workers need 4096 bytes, 2048 bound"),
        ("hmx_unbound", "built without TIRX_HEXAGON_HMX_ASM"),
        ("hmx_pop_empty", "hmx_pop with no outstanding job"),
        ("hmx_overflow", "more than 16 jobs outstanding"),
    ],
)
def test_misuse_aborts_with_a_message(driver, mode, message):
    proc = run(driver, mode)
    assert proc.returncode != 0
    assert message in proc.stderr
