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
"""Flash attention built for v79 must not spill qf32 values, checked at compile time.

HVX on v79 holds a qf32 or qf16 value with 4 more bits than a vector store writes, so a
spilled qf value comes back changed.  LLVM 23's pass ``handle-qfp-spills-refills`` converts
such spills to IEEE, but it also writes over live vectors (``test_machine_verifier.py``), so
``BuildHexagon`` turns it off and qf values spill raw.

The softmax used to hold all ``bc / 32`` column vectors of a row pair at once: at ``bc = 512``
LLVM spilled 164-168 qf32 vectors, and some of those builds gave +-inf on the phone.  A longer
row now streams over its columns (``flash_attn.ROW_TILES_IN_REGISTERS``) in fp16, in loops that
LLVM software-pipelines but does not unroll; the rows' qf32 sums stay in registers from step to
step.  ``bc = 64`` keeps the code that ran on the phone, with 10-28 qf spills from the
pipelined loop over row pairs.

The count reads the machine code after register allocation, printed after the pass (a no-op
when off).  A spill is a vector store to a stack slot.  It spills a qf value if a definition
of the stored register that reaches it, across blocks and through copies, is an instruction
that makes qf values (by opcode name, as ``HexagonII::getOpRegType`` would say).
"""

import json
import re
import subprocess
import sys

import pytest

import tvm_tirx

BUILD = """
import json, sys, tempfile
import tvm_tirx
from tvm_tirx.backend.hexagon import linker
from tvm_tirx.backend.hexagon.kernels import flash_attn

shape, opts, module_values = (json.loads(a) for a in sys.argv[1:])
for name, value in module_values.items():
    setattr(flash_attn, name, value)
target = dict(tvm_tirx.target.Target("qcom/sm8750").export())
target["llvm-options"] = ["-print-after=handle-qfp-spills-refills"]
kernel = flash_attn.make_ggml_kernel(*shape, **opts)
linker.export_objects({"fa": kernel}, tempfile.mkdtemp(), target=target)
"""

SPILLS = ("PS_vstorerv_ai", "PS_vstorerw_ai")
COPIES = ("COPY", "V6_vassign")
# Opcodes without "qf" in the name whose result is qf32 or qf16 ...
MAKE_QF = {"V6_vadd_sf", "V6_vsub_sf", "V6_vadd_hf", "V6_vsub_hf", "V6_vmpy_rt_sf", "V6_vmpy_rt_hf"}
# ... and with "qf" in the name whose result is IEEE.
FROM_QF = ("V6_vconv_sf_qf32", "V6_vconv_hf_qf16", "V6_vconv_hf_qf32", "V6_vconv_bf_qf32")
FROM_QF += ("V6_vconv_f8_qf16",)
INSTR = re.compile(r"^\s+(?:(.*?)\s=\s)?([A-Z][A-Za-z0-9_]+)\b(.*)$")
VECTOR = re.compile(r"\$(v|w|wr)(\d+)\b")
IMPLICIT = re.compile(r"implicit(-def)?(?: (?:dead|killed|undef))* (\$\w+)")


def makes_qf(opcode):
    return opcode in MAKE_QF or ("qf" in opcode and not opcode.startswith(FROM_QF))


def vectors(text):
    """The HVX vector registers named in ``text``; a pair counts as its two vectors."""
    out = []
    for kind, n in VECTOR.findall(text):
        n = int(n)
        out += [f"v{n}"] if kind == "v" else [f"v{2 * n}", f"v{2 * n + 1}"]
    return out


def parse(mir):
    """``-print-after`` output -> functions as ``{block: (predecessors, instructions)}``,
    an instruction being ``(opcode, defined vectors, used vectors)``."""
    functions, blocks, preds, code = [], None, None, None
    for line in mir.splitlines():
        if line.startswith("# Machine code for function"):
            blocks = {}
            functions.append(blocks)
        elif blocks is not None and (m := re.match(r"bb\.(\d+)", line)):
            preds, code = [], []
            blocks[m.group(1)] = (preds, code)
        elif code is not None and line.startswith("; predecessors:"):
            preds.extend(re.findall(r"%bb\.(\d+)", line))
        elif code is not None and (m := INSTR.match(line)):
            lhs, opcode, rest = m.group(1) or "", m.group(2), m.group(3)
            implicit = IMPLICIT.findall(rest)
            defs = vectors(lhs) + vectors(" ".join(r for is_def, r in implicit if is_def))
            code.append((opcode, defs, vectors(IMPLICIT.sub("", rest))))
    return functions


def reaching(blocks, block, index, reg, seen):
    """The opcodes of the definitions of ``reg`` that may reach instruction ``index``."""
    found, work, visited = [], [(block, index)], set()
    while work:
        block, index = work.pop()
        code = blocks[block][1]
        for i in range(index - 1, -1, -1):
            opcode, defs, uses = code[i]
            if reg not in defs:
                continue
            source = uses[defs.index(reg)] if len(uses) == len(defs) else (uses or [None])[0]
            if opcode in COPIES and source and (block, i, source) not in seen:
                seen.add((block, i, source))
                found += reaching(blocks, block, i, source, seen)
            else:
                found.append(opcode)
            break
        else:
            for pred in blocks[block][0]:
                if pred not in visited:
                    visited.add(pred)
                    work.append((pred, len(blocks[pred][1])))
    return found


def count_spills(mir):
    """(spills of qf values, all vector spills) in ``-print-after`` output."""
    qf = total = 0
    for blocks in parse(mir):
        for block, (_, code) in blocks.items():
            for i, (opcode, _, uses) in enumerate(code):
                if opcode not in SPILLS:
                    continue
                total += 1
                stored = uses[-2:] if opcode == "PS_vstorerw_ai" else uses[-1:]
                if any(makes_qf(o) for r in stored for o in reaching(blocks, block, i, r, set())):
                    qf += 1
    return qf, total


def build(case, bc, **module_values):
    """Compiles the case at ``bc`` in its own interpreter (LLVM options are per process)."""
    from tvm_tirx.backend.hexagon.kernels import flash_attn

    args = (flash_attn.PREFILL_CASES[case], {"bc": bc, "workers": 6}, module_values)
    proc = subprocess.run(
        [sys.executable, "-c", BUILD, *(json.dumps(a) for a in args)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return count_spills(proc.stderr)


def has_hexagon_llvm():
    try:
        return tvm_tirx.runtime.enabled("llvm") and "hexagon" in tvm_tirx.codegen.llvm.get_targets()
    except Exception:  # pylint: disable=broad-except
        return False


# The pass is new in LLVM 23.1; from LLVM 24 it runs again (V30 reserved), qf spills are safe.
needs_llvm23 = pytest.mark.skipif(
    not has_hexagon_llvm() or tvm_tirx.codegen.llvm.version_major(allow_none=True) != 23,
    reason="qf values spill raw only with LLVM 23's handle-qfp-spills-refills turned off",
)


@needs_llvm23
@pytest.mark.parametrize(
    "case,bc",
    # The layouts that gave +-inf on the phone (2026-12-17), and the shortest streamed row.
    [("P3", 512), ("P4", 256), ("P4", 512), ("P1", 1024), ("P2", 1024), ("P2", 128)],
)
def test_flash_attn_streamed_softmax_spills_no_qf_values(case, bc):
    qf, total = build(case, bc)
    assert total > 0, "no vector spills at all: is the machine code still printed?"
    assert qf == 0, f"{qf} of {total} vector spills hold qf values"


@needs_llvm23
def test_rows_held_in_registers_spill_qf_values():
    # The same kernel with its rows of four column tiles held in registers: shows the count
    # finds qf spills, so the test above can fail.
    qf, total = build("P2", 128, ROW_TILES_IN_REGISTERS=4)
    assert qf > 0, f"no qf spills among {total} vector spills"
