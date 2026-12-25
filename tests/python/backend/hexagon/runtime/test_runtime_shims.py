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
the DSP (no device or simulator here).  A clang that targets Hexagon, when
there is one, also builds two shims for the DSP to check where their
``syncht`` lands in the machine code.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[5]
RUNTIME = ROOT / "src" / "backend" / "hexagon" / "runtime"
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def build_driver(tmp_path_factory, *defines):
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
            *defines,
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


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    return build_driver(tmp_path_factory)


@pytest.fixture(scope="module")
def trace_driver(tmp_path_factory):
    """The shims with the HMX job body issuing to a trace instead of HMX instructions."""
    return build_driver(tmp_path_factory, "-DTIRX_HEXAGON_HMX_TRACE")


def run(driver, mode="all"):
    return subprocess.run([str(driver), mode], capture_output=True, text=True, timeout=120)


def test_barrier_launch_pool_and_vtcm_layout(driver):
    proc = run(driver)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"


def test_masked_hmx_jobs_issue_only_the_flagged_tiles(trace_driver):
    """SKIP_COLUMNS stores only flagged output tiles; SKIP_DOTS deep-loads the runs of
    flagged dot tiles (at most 32 tile pairs a load) and stores every output tile."""
    proc = run(trace_driver, "hmx_trace")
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
        ("hmx_masked_mode", "masked job mode 2"),
        ("hmx_masked_too_many", "65 flagged tiles a row, at most 64"),
        ("hmx_overflow", "more than 16 jobs outstanding"),
    ],
)
def test_misuse_aborts_with_a_message(driver, mode, message):
    proc = run(driver, mode)
    assert proc.returncode != 0
    assert message in proc.stderr


# -- the DSP build -------------------------------------------------------------

#: Just enough of the C library for the shims' headers in a freestanding build.
LIBC_STUBS = {
    "stdio.h": (
        "#include <stdarg.h>\n#include <stddef.h>\ntypedef struct FILE FILE;\n"
        "extern FILE* stderr;\nint fprintf(FILE*, const char*, ...);\nint fflush(FILE*);\n"
        "int vsnprintf(char*, size_t, const char*, va_list);\n"
    ),
    "stdlib.h": "void abort(void) __attribute__((noreturn));\n",
}


def hexagon_disassembly(tmp_path, source, function):
    """``function`` of ``source`` built for Hexagon v73 at -O2, disassembled."""
    for suffix in ("", "-20", "-19", "-18"):
        cc, dump = shutil.which(f"clang{suffix}"), shutil.which(f"llvm-objdump{suffix}")
        if cc and dump:
            break
    else:
        pytest.skip("no clang and llvm-objdump")
    for name, text in LIBC_STUBS.items():
        (tmp_path / name).write_text(text)
    resource = subprocess.run(
        [cc, "-print-resource-dir"], capture_output=True, text=True, check=True
    ).stdout.strip()
    obj = tmp_path / "shim.o"
    # A host-only clang has no Hexagon target: skip then, fail on anything else.
    build = subprocess.run(
        [
            cc,
            "--target=hexagon",
            "-mcpu=hexagonv73",
            "-O2",
            "-ffreestanding",
            "-nostdinc",
            "-isystem",
            str(tmp_path),
            "-isystem",
            str(Path(resource) / "include"),
            "-DTIRX_HEXAGON_NO_PTHREAD",
            f"-I{RUNTIME}",
            "-c",
            str(RUNTIME / source),
            "-o",
            str(obj),
        ],
        capture_output=True,
        text=True,
    )
    if build.returncode != 0 and "target" in build.stderr and "hexagon" in build.stderr:
        pytest.skip(f"{cc} does not target Hexagon")
    assert build.returncode == 0, build.stderr
    dis = subprocess.run(
        [dump, "-d", "--no-show-raw-insn", "--mcpu=hexagonv73", str(obj)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    body = dis.split(f"<{function}>:\n", 1)
    assert len(body) == 2, f"{function} not in {source}"
    return body[1].split("\n\n", 1)[0]


@pytest.mark.parametrize(
    "source, function, handover",
    [
        # the job goes to the HMX thread through the bound submit function
        ("tirx_hexagon_hmx.c", "tirx_hexagon_hmx_push", "callr"),
        ("tirx_hexagon_hmx.c", "tirx_hexagon_hmx_push_masked", "callr"),
        ("tirx_hexagon_hmx.c", "tirx_hexagon_hmx_push_acc", "callr"),
        ("tirx_hexagon_hmx.c", "tirx_hexagon_hmx_push_acc_masked", "callr"),
        ("tirx_hexagon_hmx.c", "tirx_hexagon_hmx_push_w8a8", "callr"),
        # a worker arrives at the barrier with an LL/SC add
        ("tirx_hexagon_parallel.c", "TVMBackendParallelBarrier", "memw_locked"),
    ],
)
def test_dsp_build_drains_stores_before_the_handover(tmp_path, source, function, handover):
    """HMX reads VTCM outside the HVX memory model, and clang puts no fence in the
    barrier's acquire/release atomics on Hexagon, so a thread runs ``syncht`` before
    it hands VTCM data over: to HMX (push) or to the team (barrier)."""
    code = hexagon_disassembly(tmp_path, source, function)
    assert "syncht" in code and handover in code, code
    assert code.index("syncht") < code.index(handover), code
