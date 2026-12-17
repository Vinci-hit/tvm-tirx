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
device (2026-12-17).  ``BuildHexagon`` turns the pass off for its own scope, ahead of the
target's ``llvm-options``.  ``-verify-machineinstrs`` makes LLVM abort on bad machine code.

LLVM options are global to the process and the target's ``llvm-options`` are parsed on its
first Hexagon build, so each case runs in its own interpreter.  A case can also compile the
kernel's LLVM IR a second time outside ``BuildHexagon`` ("re-emit"), where only the global
option values apply.
"""

import json
import subprocess
import sys

import pytest

import tvm_tirx

BUILD = """
import json, pathlib, re, sys, tempfile
import tvm_ffi
import tvm_tirx
from tvm_tirx.backend.hexagon import linker
from tvm_tirx.backend.hexagon.kernels import flash_attn

shape, opts, llvm_options, reemit = (json.loads(a) for a in sys.argv[1:])
target = dict(tvm_tirx.target.Target("qcom/sm8750").export(), **{"llvm-options": llvm_options})
tgt = tvm_tirx.target.Target(target)
func = flash_attn.make_ggml_kernel(*shape, **opts).func.with_attr("global_symbol", "fa")
out = pathlib.Path(tempfile.mkdtemp())
name = "tvm.contrib.hexagon.link_shared"
original = tvm_ffi.get_global_func(name)
tvm_ffi.register_global_func(name, linker._object_keeper(out, []), override=True)
try:
    exe = tvm_tirx.compile(tvm_tirx.IRModule({"fa": func}), target=tvm_tirx.target.Target(tgt, tgt))
finally:
    tvm_ffi.register_global_func(name, original, override=True)
print("built", flush=True)
if reemit:
    ll = next(s for s in (m.inspect_source("ll") for m in [exe.mod, *exe.mod.imports])
              if "llvm.hexagon.V6" in s)
    # The IR names no target; without one the generic path picks a default Hexagon CPU,
    # for which the pass is not even scheduled.
    tag = json.dumps({"kind": "llvm", "mtriple": "hexagon", "mcpu": target["mcpu"],
                      "mattr": list(target["mattr"])}).replace('"', "\\\\22")
    n = 1 + max(int(i) for i in re.findall(r"^!(\\d+) = ", ll, re.M))
    ll += f'\\n!llvm.module.flags = !{{!{n}}}\\n!{n} = !{{i32 1, !"tvm_target", !"{tag}"}}\\n'
    (out / "fa.ll").write_text(ll)
    tvm_ffi.load_module(str(out / "fa.ll")).write_to_file(str(out / "fa.o"))
    print("re-emitted", flush=True)
"""

# Device ladder steps (FA_PREFILL_DEVICE_TEST.md): L1 runs six workers, L8 one; both failed.
SHAPES = {
    "L1": ([64, 1, 4, 256, 8], {}),
    "L8": ([256, 1, 6, 4096, 512], {"workers": 1}),
}
VERIFY = "-verify-machineinstrs"


def has_hexagon_llvm():
    try:
        return tvm_tirx.runtime.enabled("llvm") and "hexagon" in tvm_tirx.codegen.llvm.get_targets()
    except Exception:  # pylint: disable=broad-except
        return False


def build(name, llvm_options, reemit=False):
    shape, opts = SHAPES[name]
    args = [json.dumps(a) for a in (shape, opts, llvm_options, reemit)]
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
# -disable-handle-qfp exists only in LLVM 23 (the pass is new in 23.1; 24 moves the option).
needs_llvm23 = pytest.mark.skipif(
    not has_hexagon_llvm() or tvm_tirx.codegen.llvm.version_major(allow_none=True) != 23,
    reason="handle-qfp-spills-refills and -disable-handle-qfp are LLVM 23's",
)


@needs_hexagon_llvm
@pytest.mark.parametrize("name", SHAPES)
def test_flash_attn_machine_code_verifies(name):
    proc = build(name, [VERIFY])
    assert proc.returncode == 0, proc.stderr[-4000:]


@needs_llvm23
def test_first_build_llvm_options_do_not_turn_the_pass_back_on():
    # The target's llvm-options used to be parsed after BuildHexagon applied its scoped
    # options, so the first build in a process ran the pass again.
    proc = build("L1", [VERIFY, "-disable-handle-qfp=false"])
    assert proc.returncode == 0, proc.stderr[-4000:]


@needs_llvm23
def test_llvm_options_hold_again_after_the_hexagon_build():
    # The values BuildHexagon restores on exit used to predate the first parse of
    # llvm-options, so the target's own -disable-handle-qfp was lost after the build.
    proc = build("L1", [VERIFY, "-disable-handle-qfp=true"], reemit=True)
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert "re-emitted" in proc.stdout


@needs_llvm23
def test_handle_qfp_pass_still_writes_over_live_vectors():
    # The same IR, compiled outside BuildHexagon with the pass on, still has bad machine code:
    # this shows the tests above can fail.
    proc = build("L1", [VERIFY], reemit=True)
    assert "built" in proc.stdout, proc.stderr[-4000:]
    if "Bad machine code" not in proc.stderr:
        pytest.skip(
            "no bad machine code with handle-qfp-spills-refills on: if this LLVM fixed the "
            "pass, codegen_hexagon.cc can stop turning it off"
        )
    assert "Using an undefined physical register" in proc.stderr
