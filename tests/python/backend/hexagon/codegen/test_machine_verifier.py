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
"""LLVM's machine verifier on flash attention built for v79 (``qcom/sm8750``).

LLVM 23's post-RA pass ``handle-qfp-spills-refills`` writes zeroes to V30 without checking
that V30 is free, over live vectors; that is why flash attention computed wrong results on the
device (2026-12-17).  ``BuildHexagon`` turns the pass off.  ``-verify-machineinstrs`` makes
LLVM abort on bad machine code.

LLVM options are global to the process and the target's ``llvm-options`` are parsed on its
first Hexagon build, so each build runs in its own interpreter.
"""

import json
import subprocess
import sys

import pytest

import tvm_tirx

BUILD = """
import json, sys, tempfile
import tvm_tirx
from tvm_tirx.backend.hexagon import linker
from tvm_tirx.backend.hexagon.kernels import flash_attn

shape, opts, llvm_options = (json.loads(a) for a in sys.argv[1:])
target = dict(tvm_tirx.target.Target("qcom/sm8750").export(), **{"llvm-options": llvm_options})
with tempfile.TemporaryDirectory() as out:
    linker.export_objects({"fa": flash_attn.make_ggml_kernel(*shape, **opts)}, out, target=target)
"""

# Device ladder steps (FA_PREFILL_DEVICE_TEST.md): L1 runs six workers, L8 one; both failed.
SHAPES = {
    "L1": ([64, 1, 4, 256, 8], {}),
    "L8": ([256, 1, 6, 4096, 512], {"workers": 1}),
}


def has_hexagon_llvm():
    try:
        return tvm_tirx.runtime.enabled("llvm") and "hexagon" in tvm_tirx.codegen.llvm.get_targets()
    except Exception:  # pylint: disable=broad-except
        return False


def build(name, llvm_options):
    shape, opts = SHAPES[name]
    args = [json.dumps(shape), json.dumps(opts), json.dumps(llvm_options)]
    return subprocess.run(
        [sys.executable, "-c", BUILD, *args],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


needs_hexagon_llvm = pytest.mark.skipif(
    not has_hexagon_llvm(), reason="need LLVM with the Hexagon target"
)


@needs_hexagon_llvm
@pytest.mark.parametrize("name", SHAPES)
def test_flash_attn_machine_code_verifies(name):
    proc = build(name, ["-verify-machineinstrs"])
    assert proc.returncode == 0, proc.stderr[-4000:]


@needs_hexagon_llvm
def test_handle_qfp_pass_still_writes_over_live_vectors():
    # Turned back on, the pass must still break L1; this shows the test above can fail.
    proc = build("L1", ["-verify-machineinstrs", "-disable-handle-qfp=false"])
    if "Bad machine code" not in proc.stderr:
        pytest.skip(
            "no bad machine code with handle-qfp-spills-refills on: if this LLVM fixed the "
            "pass, codegen_hexagon.cc can stop turning it off"
        )
    assert "Using an undefined physical register" in proc.stderr
