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
"""Hexagon shared-library linking and custom linker registration."""

import functools
import itertools
import os
import shutil
from pathlib import Path

import tvm_ffi

import tvm_tirx
from tvm_tirx.ir import StringImm
from tvm_tirx.support import cc

HEXAGON_TOOLCHAIN = os.environ.get("HEXAGON_TOOLCHAIN", "")
HEXAGON_LINK_MAIN = Path(HEXAGON_TOOLCHAIN) / "bin" / "hexagon-link"


def register_linker(f):
    """Register a function that will return the path to the Hexagon linker."""
    return tvm_ffi.register_global_func("tvm.contrib.hexagon.hexagon_link", f, True)


@tvm_ffi.register_global_func("tvm.contrib.hexagon.hexagon_link")
def hexagon_link() -> str:
    """Return path to the Hexagon linker."""
    return str(HEXAGON_LINK_MAIN)


@tvm_ffi.register_global_func("tvm.contrib.hexagon.link_shared")
def link_shared(so_name, objs, extra_args=None):
    """Link shared library on Hexagon using the registered Hexagon linker.

    Parameters
    ----------
    so_name : str
        Name of the shared library file.
    objs : list[str, tvm_tirx.ir.StringImm]
    extra_args : dict (str->str) or Map<String,String>
        Additional arguments:
            'hex_arch' - Hexagon architecture, e.g. v68
            'verbose'  - Print additional information if the key is present

    Returns
    -------
    ret_val : int
        This function returns 0 at the moment.
    """

    # The list of object files can be passed as built-in Python strings,
    # or as tvm.ir.StringImm's.
    def to_str(s):
        if isinstance(s, StringImm):
            return s.value
        assert isinstance(s, str), 'argument "' + str(s) + '" should be a string or StrImm'
        return s

    objs = [to_str(s) for s in objs]

    if not extra_args:
        extra_args = {}
    hex_arch = extra_args.get("hex_arch") or "v68"
    linker = tvm_ffi.get_global_func("tvm.contrib.hexagon.hexagon_link")()
    if extra_args.get("verbose"):
        print("tvm.contrib.hexagon.link_shared:")
        print("  Using linker:", linker)
        print("  Library name:", so_name)
        print("  Object files:", objs)
        print("  Architecture:", hex_arch)
    if not os.access(linker, os.X_OK):
        message = 'The linker "' + linker + '" does not exist or is not executable.'
        if not os.environ.get("HEXAGON_TOOLCHAIN"):
            message += (
                " The environment variable HEXAGON_TOOLCHAIN is unset. Please export "
                + "HEXAGON_TOOLCHAIN in your environment, so that ${HEXAGON_TOOLCHAIN}/bin/"
                + "hexagon-link exists."
            )
        else:
            message += (
                " Please verify the value of the HEXAGON_LINKER environment variable "
                + '(currently set to "'
                + HEXAGON_TOOLCHAIN
                + '").'
            )
        raise Exception(message)

    libpath = os.path.join(HEXAGON_TOOLCHAIN, "target", "hexagon", "lib", hex_arch, "G0")
    cc.create_shared(
        so_name,
        objs,
        # pylint: disable=bad-whitespace
        options=[
            "-Bdynamic",
            "-shared",
            "-export-dynamic",
            os.path.join(libpath, "pic", "libgcc.so"),
        ],
        cc=linker,
    )
    return 0


@functools.cache
def has_hexagon_toolchain() -> bool:
    """True if the Hexagon toolchain is available for compilation."""
    try:
        return (
            tvm_tirx.runtime.enabled("llvm")
            and "hexagon" in tvm_tirx.codegen.llvm.get_targets()
            and "HEXAGON_TOOLCHAIN" in os.environ
        )
    except Exception:  # pylint: disable=broad-except
        return False


def _object_keeper(out: Path, written: list):
    """A ``link_shared`` that copies the objects to ``out``, numbered across calls."""
    counter = itertools.count()

    def keep_objects(so_name, objs, extra_args=None):  # pylint: disable=unused-argument
        for obj in objs:
            dst = out / f"tirx_{next(counter)}.o"
            shutil.copy(getattr(obj, "value", obj), dst)
            written.append(dst)
        Path(so_name).write_bytes(b"")
        return 0

    return keep_objects


def export_objects(
    kernels,
    out_dir,
    target="qcom/sm8750",
    *,
    backend: str = "llvm",
    clang=None,
    extra_cflags=(),
):
    """Compile ``kernels`` for Hexagon and keep the object files, for linking elsewhere.

    For linking TIRx kernels into another DSP library (llama.cpp's
    ``libggml-htp``) rather than loading them through TVM.  ``kernels`` maps an
    exported name to a ``tirx.Function`` or an object with a ``.func`` (an
    ``hxl`` kernel); all go into one translation unit / IRModule, and each
    exports ``__tvm_ffi_<name>`` (tvm-ffi's ``TVMFFISafeCallType``).

    ``backend`` selects the compiler backend:

    - ``"llvm"`` (default): TVM's built-in LLVM Hexagon backend.  While
      compiling, ``tvm.contrib.hexagon.link_shared`` is replaced by a function
      that copies the objects to ``out_dir`` instead of linking them.
    - ``"c"``: :mod:`.codegen_c` emits Hexagon C11 (``Q6_*`` HVX intrinsics +
      runtime shims) and compiles it with Qualcomm SDK ``hexagon-clang``.

    Returns the paths of all objects written: link every one of them.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if backend == "c":
        from . import codegen_c  # pylint: disable=import-outside-toplevel

        c_src = codegen_c.emit_c(kernels, target=target)
        obj = codegen_c.compile_c(
            c_src,
            out / "tirx_0.o",
            target=target,
            clang=clang,
            extra_cflags=extra_cflags,
        )
        return [obj]
    if backend != "llvm":
        raise ValueError(f"unknown Hexagon backend {backend!r}; expected 'llvm' or 'c'")

    written = []
    keep_objects = _object_keeper(out, written)

    funcs = {
        name: getattr(k, "func", k).with_attr("global_symbol", name).with_attr("tirx.noalias", True)
        for name, k in kernels.items()
    }
    name = "tvm.contrib.hexagon.link_shared"
    original = tvm_ffi.get_global_func(name)
    tvm_ffi.register_global_func(name, keep_objects, override=True)
    try:
        tgt = tvm_tirx.target.Target(target)
        tvm_tirx.compile(tvm_tirx.IRModule(funcs), target=tvm_tirx.target.Target(tgt, tgt))
    finally:
        tvm_ffi.register_global_func(name, original, override=True)
    return written
