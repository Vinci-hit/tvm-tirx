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
"""``linker.export_objects``: kernel objects for linking into llama.cpp's DSP library.

Needs LLVM with the Hexagon target (the source build has it), not the SDK.
"""

import pytest
import tvm_ffi

import tvm_tirx
from tvm_tirx.backend.hexagon import linker
from tvm_tirx.backend.hexagon.kernels import elementwise


def has_hexagon_llvm():
    try:
        return tvm_tirx.runtime.enabled("llvm") and "hexagon" in tvm_tirx.codegen.llvm.get_targets()
    except Exception:  # pylint: disable=broad-except
        return False


def test_keeper_numbers_objects_across_calls(tmp_path):
    # Compilation may call link_shared more than once; numbering each call from 0
    # overwrote the first call's kernels on the device (2026-12-10).
    src = tmp_path / "src"
    src.mkdir()
    for name in "abc":
        (src / f"{name}.o").write_bytes(name.encode())
    out = tmp_path / "out"
    out.mkdir()
    written = []
    keep = linker._object_keeper(out, written)  # pylint: disable=protected-access
    keep(str(tmp_path / "1.so"), [str(src / "a.o"), str(src / "b.o")])
    keep(str(tmp_path / "2.so"), [str(src / "c.o")])
    assert [p.name for p in written] == ["tirx_0.o", "tirx_1.o", "tirx_2.o"]
    assert [p.read_bytes() for p in written] == [b"a", b"b", b"c"]


@pytest.mark.skipif(not has_hexagon_llvm(), reason="need LLVM with the Hexagon target")
def test_export_objects_keeps_every_kernel(tmp_path):
    name = "tvm.contrib.hexagon.link_shared"
    before = tvm_ffi.get_global_func(name)
    kernels = {
        "tirx_add_5x10": elementwise.make_binary("add", 5, 10),
        "tirx_sub_5x10": elementwise.make_binary("sub", 5, 10),
    }
    objs = linker.export_objects(kernels, tmp_path)
    assert objs and len({p.name for p in objs}) == len(objs)
    data = b"".join(p.read_bytes() for p in objs)
    assert all(p.read_bytes()[:4] == b"\x7fELF" for p in objs)
    for k in kernels:
        assert f"__tvm_ffi_{k}".encode() in data
    assert tvm_ffi.get_global_func(name).same_as(before)  # the linker is restored
