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
"""Inline HMX IR primitives for ``hexagon-lite``.

Breaks the black-box C HMX shim: instead of calling a fixed matmul template in
``tirx_hexagon_hmx.c``, a kernel opens ``with hxl.hmx_task():`` and composes
atomic HMX instructions directly with ordinary TIRx loops, branches, bitmasks,
and VTCM pointer arithmetic::

    with hxl.leader():
        with hxl.hmx_task():
            hxl.hmx.bias_hf(scales.ptr(0))
            with hxl.serial(nr) as r:
                with hxl.serial(nc) as c:
                    hxl.hmx.clear_hf()
                    hxl.hmx.dot_hf(act.ptr(r * nd, 0), wt.ptr(c * nd, 0), nd)
                    hxl.hmx.store_hf(out.ptr(r * nc + c, 0))
        hxl.hmx_pop()

In ``backend="c"``, :mod:`tvm_tirx.backend.hexagon.codegen_c` outlines the task
body into a ``static`` ``-mhmx`` function with ``__restrict__`` VTCM pointers
and submits it to ``hmx_queue`` via ``tirx_hexagon_hmx_push_fn``.  In the host
harness, :mod:`tvm_tirx.backend.hexagon.harness.interp` simulates the exact HMX
accumulator, bias banks, asynchronous FIFO, and happens-before race checks.
"""

from __future__ import annotations

import contextlib

import tvm_tirx
from tvm_tirx.script import tirx as T
from tvm_tirx.tirx.script import ir_builder as I

from . import entry

#: For-loop annotation marking an outlined inline HMX task body.
HMX_TASK_ATTR = "hexagon.hmx_task"

#: Prefix of internal atomic HMX call_extern names recognized by contract/codegen/harness.
HMX_EXTERN_PREFIX = "__tirx_hmx_"

HMX_OP_BIAS_HF = "__tirx_hmx_bias_hf"
HMX_OP_CLEAR_HF = "__tirx_hmx_clear_hf"
HMX_OP_DOT_HF = "__tirx_hmx_dot_hf"
HMX_OP_STORE_HF = "__tirx_hmx_store_hf"
HMX_OP_BIAS_I8 = "__tirx_hmx_bias_i8"
HMX_OP_CLEAR_I8 = "__tirx_hmx_clear_i8"
HMX_OP_DOT_W8A8_64C = "__tirx_hmx_dot_w8a8_64c"
HMX_OP_DOT_W8A8_32C = "__tirx_hmx_dot_w8a8_32c"
HMX_OP_CVT_STORE_U8 = "__tirx_hmx_cvt_store_u8"

#: Positional operand indices (0-based after the op name) that carry VTCM pointers.
HMX_PTR_ARG_INDICES: dict[str, tuple[int, ...]] = {
    HMX_OP_BIAS_HF: (0,),
    HMX_OP_CLEAR_HF: (),
    HMX_OP_DOT_HF: (0, 1),
    HMX_OP_STORE_HF: (0,),
    HMX_OP_BIAS_I8: (0,),
    HMX_OP_CLEAR_I8: (),
    HMX_OP_DOT_W8A8_64C: (0, 1),
    HMX_OP_DOT_W8A8_32C: (0, 1),
    HMX_OP_CVT_STORE_U8: (0,),
}


def is_inline_hmx_op(name: str | None) -> bool:
    """Return True if ``name`` is one of the atomic inline HMX IR ops."""
    return name is not None and name in HMX_PTR_ARG_INDICES


def _const_int(value) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, tvm_tirx.ir.IntImm):
        return int(value.value)
    return None


def _i32(value):
    if isinstance(value, int) and not isinstance(value, bool):
        return tvm_tirx.ir.IntImm("int32", value)
    return value


def _require_hmx_task(op_label: str) -> None:
    session = entry.current()
    if session.hmx_task_depth <= 0:
        raise RuntimeError(
            f"hxl.hmx.{op_label}() must be called inside `with hxl.hmx_task():` "
            "(atomic HMX instructions run on the HMX thread)"
        )


def _emit_hmx_op(op_name: str, *args) -> None:
    I.evaluate(tvm_tirx.tirx.call_extern(op_name, *args, ty="void"))


@contextlib.contextmanager
def hmx_task():
    """``with hxl.hmx_task():`` enqueue an inline HMX IR program onto the HMX queue.

    The body runs asynchronously on the HMX thread (or inline when no queue is
    bound), with a ``syncht`` drain before submission.  Retire it with
    ``hxl.hmx_pop()`` (or ``hxl.hexagon.hmx_pop()``) before reading its VTCM
    outputs or overwriting its VTCM inputs.
    """
    session = entry.current()
    if session.hmx_task_depth > 0:
        raise RuntimeError("hxl.hmx_task() cannot be nested")
    session.hmx_task_depth += 1
    try:
        with T.serial(1, annotations={HMX_TASK_ATTR: True}):
            yield
    finally:
        session.hmx_task_depth -= 1


def hmx_pop() -> None:
    """Wait for the oldest queued HMX job (inline ``hmx_task`` or legacy ``hmx_push*``)."""
    T.hexagon.hmx_pop()


class _HMXNamespace:
    """Atomic HMX instructions valid inside ``with hxl.hmx_task():``."""

    # -- FP16 (32x32 interleaved tiles) ---------------------------------------

    @staticmethod
    def bias_hf(scales_ptr) -> None:
        """Load 256-byte fp16 per-column ``(scale, bias)`` table (``bias = mxmem2``)."""
        _require_hmx_task("bias_hf")
        _emit_hmx_op(HMX_OP_BIAS_HF, scales_ptr)

    @staticmethod
    def clear_hf() -> None:
        """Clear the 32x32 fp16 HMX accumulator (``mxclracc.hf``)."""
        _require_hmx_task("clear_hf")
        _emit_hmx_op(HMX_OP_CLEAR_HF)

    @staticmethod
    def dot_hf(act_ptr, wt_ptr, n_tiles=1) -> None:
        """Deep-load multiply-accumulate ``n_tiles`` (1..32) consecutive 2048 B fp16 tile pairs."""
        _require_hmx_task("dot_hf")
        c = _const_int(n_tiles)
        if c is not None and not 1 <= c <= 32:
            raise ValueError(f"hxl.hmx.dot_hf n_tiles must be in 1..32, got {c}")
        _emit_hmx_op(HMX_OP_DOT_HF, act_ptr, wt_ptr, _i32(n_tiles))

    @staticmethod
    def store_hf(out_ptr, scale_reg=0) -> None:
        """Store scaled/biased fp16 32x32 tile (``mxmem(out, scale_reg):after.hf = acc``)."""
        _require_hmx_task("store_hf")
        _emit_hmx_op(HMX_OP_STORE_HF, out_ptr, _i32(scale_reg))

    # -- W8A8 int8 (64x32 u8 act, paired 64-col / single 32-col s8 wt) --------

    @staticmethod
    def bias_i8(bias_ptr, bank=0) -> None:
        """Load a 256-byte W8A8 bias bank (``exp<<10`` + ``int32`` bias) into ``bank`` (0..3)."""
        _require_hmx_task("bias_i8")
        c = _const_int(bank)
        if c is not None and not 0 <= c <= 3:
            raise ValueError(f"hxl.hmx.bias_i8 bank must be in 0..3, got {c}")
        _emit_hmx_op(HMX_OP_BIAS_I8, bias_ptr, _i32(bank))

    @staticmethod
    def clear_i8() -> None:
        """Clear the 64x64 int32 W8A8 HMX accumulator (``mxclracc``)."""
        _require_hmx_task("clear_i8")
        _emit_hmx_op(HMX_OP_CLEAR_I8)

    @staticmethod
    def dot_w8a8_64c(act_ptr, wt_pair_ptr, n_kt) -> None:
        """Deep-load multiply-accumulate ``n_kt`` (1..32) W8A8 64x32 u8 x paired 64-col s8 tiles."""
        _require_hmx_task("dot_w8a8_64c")
        c = _const_int(n_kt)
        if c is not None and not 1 <= c <= 32:
            raise ValueError(f"hxl.hmx.dot_w8a8_64c n_kt must be in 1..32, got {c}")
        _emit_hmx_op(HMX_OP_DOT_W8A8_64C, act_ptr, wt_pair_ptr, _i32(n_kt))

    @staticmethod
    def dot_w8a8_32c(act_ptr, wt_ptr, n_kt) -> None:
        """Deep-load multiply-accumulate ``n_kt`` (1..64) W8A8 64x32 u8 x single 32-col s8 tiles."""
        _require_hmx_task("dot_w8a8_32c")
        c = _const_int(n_kt)
        if c is not None and not 1 <= c <= 64:
            raise ValueError(f"hxl.hmx.dot_w8a8_32c n_kt must be in 1..64, got {c}")
        _emit_hmx_op(HMX_OP_DOT_W8A8_32C, act_ptr, wt_ptr, _i32(n_kt))

    @staticmethod
    def cvt_ctrl(bank: int, *, frac_only: int = 0, sat_mode: int = 0, retain_acc: int = 1) -> int:
        """Encode the 16-bit ``cvt.ub = acc(ctrl)`` control word for W8A8 output conversion."""
        if not 0 <= bank <= 3:
            raise ValueError(f"bank must be in 0..3, got {bank}")
        return (
            (1 << 15)
            | ((frac_only & 1) << 14)
            | ((bank & 3) << 12)
            | ((sat_mode & 1) << 1)
            | (retain_acc & 1)
        )

    @staticmethod
    def cvt_store_u8(out_ptr, ctrl) -> None:
        """Convert W8A8 accumulator half with ``ctrl`` and store 64x32 u8 tile to ``out_ptr``."""
        _require_hmx_task("cvt_store_u8")
        _emit_hmx_op(HMX_OP_CVT_STORE_U8, out_ptr, _i32(ctrl))


hmx = _HMXNamespace()

__all__ = [
    "HMX_EXTERN_PREFIX",
    "HMX_OP_BIAS_HF",
    "HMX_OP_BIAS_I8",
    "HMX_OP_CLEAR_HF",
    "HMX_OP_CLEAR_I8",
    "HMX_OP_CVT_STORE_U8",
    "HMX_OP_DOT_HF",
    "HMX_OP_DOT_W8A8_32C",
    "HMX_OP_DOT_W8A8_64C",
    "HMX_OP_STORE_HF",
    "HMX_PTR_ARG_INDICES",
    "HMX_TASK_ATTR",
    "hmx",
    "hmx_pop",
    "hmx_task",
    "is_inline_hmx_op",
]
