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
"""Host test of ``tirx_hexagon_llamacpp_bind`` against mock llama.cpp htp headers.

The context is SM8750's (``threads 8, hvx 6``) and the mock work queue refuses
more jobs than its 6 workers, as llama.cpp's does.  Checks that a default
launch gets 6 workers (the HVX pool, not every hardware thread), that worker
``i`` uses ``ctx->dma[i]``, that the kernel context pointers (parallel launch,
barrier and set-device) are filled, and that VTCM comes from ``ctx``.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RUNTIME = ROOT / "src" / "backend" / "hexagon" / "runtime"
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def test_bind_uses_the_hvx_pool_and_fills_the_context_pointers(tmp_path):
    if CC is None:
        pytest.skip("no C compiler")
    out = tmp_path / "bind_test"
    subprocess.run(
        [
            CC,
            "-std=c11",
            "-O1",
            "-Wall",
            "-Werror",
            "-pthread",
            f"-I{HERE / 'llamacpp_mock'}",
            f"-I{RUNTIME}",
            str(HERE / "llamacpp_bind_main.c"),
            str(RUNTIME / "tirx_hexagon_llamacpp.c"),
            str(RUNTIME / "tirx_hexagon_parallel.c"),
            str(RUNTIME / "tirx_hexagon_vtcm.c"),
            str(RUNTIME / "tirx_hexagon_hmx.c"),
            "-o",
            str(out),
        ],
        check=True,
    )
    proc = subprocess.run([str(out)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip() == "OK"
