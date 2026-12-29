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
"""Hexagon C code generator: TIRx -> Hexagon C11 (Q6_* HVX + runtime shims) -> SDK clang.

Like ``CodeGenCUDA`` emitting ``.cu`` for ``nvcc``, this backend lowers TIRx
Hexagon kernels (before LLVM intrinsic expansion) to clean C11 using the
official Qualcomm ``<hvx_hexagon_protos.h>`` / ``<hexagon_protos.h>`` macros
and compiles them with Qualcomm Hexagon SDK ``hexagon-clang``.

Benefits over upstream LLVM 23 direct object emission:
- Uses Qualcomm's tuned SDK clang backend (no upstream LLVM 23 ``V30`` /
  ``qf32`` spill bug and no ``-disable-handle-qfp`` workaround).
- Unlocks direct inline HMX assembly (``-mhmx``) alongside HVX in generated
  kernels without hardcoding every fusion inside C runtime shims.
- Every DDR tensor and VTCM buffer is passed into the kernel/worker body as a
  separate ``__restrict__`` pointer parameter, giving clang exact non-aliasing
  across VTCM buffers.
- Exports the exact same ``__tvm_ffi_<name>`` ABI (``TVMFFISafeCallType``) as
  ``linker.export_objects``, drop-in compatible with ``llama.cpp`` and
  standalone Hexagon runners.
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import tvm_ffi

import tvm_tirx
from tvm_tirx import ir, tirx
from tvm_tirx.ir import prim

from .hvx import table as hvx_table
from .lite import entry as _lite_entry
from .lite import hmx_ir as _hmx_ir

_REPO_ROOT = Path(__file__).resolve().parents[4]
_RUNTIME_DIR = _REPO_ROOT / "src" / "backend" / "hexagon" / "runtime"
_DEFAULT_FFI_INCLUDE_DIR = _REPO_ROOT / "3rdparty" / "tvm-ffi" / "include"
_DEFAULT_DLPACK_INCLUDE_DIR = (
    _REPO_ROOT / "3rdparty" / "tvm-ffi" / "3rdparty" / "dlpack" / "include"
)

_TABLE_BY_OP: dict[str, hvx_table.Instruction] = {e.op_name: e for e in hvx_table.ENTRIES}

_C_KEYWORDS = frozenset(
    {
        "auto",
        "bool",
        "break",
        "case",
        "char",
        "const",
        "continue",
        "default",
        "do",
        "double",
        "else",
        "enum",
        "extern",
        "false",
        "float",
        "for",
        "goto",
        "if",
        "inline",
        "int",
        "long",
        "register",
        "restrict",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "struct",
        "switch",
        "true",
        "typedef",
        "union",
        "unsigned",
        "void",
        "volatile",
        "while",
        "NULL",
        "I",
    }
)

_SCALAR_C_TYPES = {
    "bool": "bool",
    "int8": "int8_t",
    "uint8": "uint8_t",
    "int16": "int16_t",
    "uint16": "uint16_t",
    "int32": "int32_t",
    "uint32": "uint32_t",
    "int64": "int64_t",
    "uint64": "uint64_t",
    "float16": "uint16_t",
    "bfloat16": "uint16_t",
    "float32": "float",
    "float64": "double",
    "void": "void",
}

_ELEM_BYTES = {
    "bool": 1,
    "int8": 1,
    "uint8": 1,
    "int16": 2,
    "uint16": 2,
    "float16": 2,
    "bfloat16": 2,
    "int32": 4,
    "uint32": 4,
    "float32": 4,
    "int64": 8,
    "uint64": 8,
    "float64": 8,
}

_DL_DTYPE = {
    "int8": ("kDLInt", 8),
    "int16": ("kDLInt", 16),
    "int32": ("kDLInt", 32),
    "int64": ("kDLInt", 64),
    "uint8": ("kDLUInt", 8),
    "uint16": ("kDLUInt", 16),
    "uint32": ("kDLUInt", 32),
    "uint64": ("kDLUInt", 64),
    "float16": ("kDLFloat", 16),
    "float32": ("kDLFloat", 32),
    "float64": ("kDLFloat", 64),
    "bfloat16": ("kDLBfloat", 16),
    "bool": ("kDLBool", 8),
}

_BINARY_OPS = {
    prim.Add: "+",
    prim.Sub: "-",
    prim.Mul: "*",
    prim.Div: "/",
    prim.Mod: "%",
    prim.EQ: "==",
    prim.NE: "!=",
    prim.LT: "<",
    prim.LE: "<=",
    prim.GT: ">",
    prim.GE: ">=",
    prim.And: "&&",
    prim.Or: "||",
    prim.BitwiseAnd: "&",
    prim.BitwiseOr: "|",
    prim.BitwiseXor: "^",
    prim.LShift: "<<",
    prim.RShift: ">>",
}

_MATH_F32 = {
    "prim.exp": "expf",
    "prim.exp2": "exp2f",
    "prim.log": "logf",
    "prim.log2": "log2f",
    "prim.sqrt": "sqrtf",
    "prim.tanh": "tanhf",
    "prim.fabs": "fabsf",
    "prim.abs": "fabsf",
    "prim.floor": "floorf",
    "prim.ceil": "ceilf",
    "prim.round": "roundf",
    "prim.nearbyint": "nearbyintf",
    "prim.trunc": "truncf",
    "prim.sin": "sinf",
    "prim.cos": "cosf",
}

_MATH_F64 = {k: v[:-1] for k, v in _MATH_F32.items()}

_PREAMBLE = """\
/* Generated by tvm_tirx.backend.hexagon.codegen_c */
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/c_api.h>

#include "tirx_hexagon_dma.h"
#include "tirx_hexagon_hmx.h"
#include "tirx_hexagon_parallel.h"
#include "tirx_hexagon_vtcm.h"

typedef HVX_Vector tirx_hvx_vec_t __attribute__((aligned(128), __may_alias__));
typedef HVX_Vector tirx_hvx_uvec_t __attribute__((aligned(1), __may_alias__));

static inline int32_t tirx_f32_to_i32(float x) {
  union {
    float f;
    int32_t i;
  } u;
  u.f = x;
  return u.i;
}

static inline float tirx_i32_to_f32(int32_t x) {
  union {
    int32_t i;
    float f;
  } u;
  u.i = x;
  return u.f;
}

static inline int64_t tirx_f64_to_i64(double x) {
  union {
    double f;
    int64_t i;
  } u;
  u.f = x;
  return u.i;
}

static inline double tirx_i64_to_f64(int64_t x) {
  union {
    int64_t i;
    double f;
  } u;
  u.i = x;
  return u.f;
}

static inline int32_t tirx_floordiv_i32(int32_t a, int32_t b) {
  int32_t q = a / b;
  int32_t r = a % b;
  return q - ((r != 0) && ((r ^ b) < 0));
}

static inline int32_t tirx_floormod_i32(int32_t a, int32_t b) {
  int32_t r = a % b;
  return r + (((r != 0) && ((r ^ b) < 0)) ? b : 0);
}

static inline int64_t tirx_floordiv_i64(int64_t a, int64_t b) {
  int64_t q = a / b;
  int64_t r = a % b;
  return q - ((r != 0) && ((r ^ b) < 0));
}

static inline int64_t tirx_floormod_i64(int64_t a, int64_t b) {
  int64_t r = a % b;
  return r + (((r != 0) && ((r ^ b) < 0)) ? b : 0);
}

static inline const DLTensor* tirx_unpack_tensor(const TVMFFIAny* a) {
  if (a->type_index == kTVMFFIDLTensorPtr) {
    return (const DLTensor*)a->v_ptr;
  }
  if (a->type_index == kTVMFFITensor) {
    return (const DLTensor*)((const uint8_t*)a->v_ptr + sizeof(TVMFFIObject));
  }
  return NULL;
}
"""

_INLINE_HMX_HELPERS = """\
#if defined(__hexagon__)
static inline void tirx_hmx_bias_hf(const void* scales) {
  __asm__ __volatile__("bias = mxmem2(%0)\\n" ::"r"((uint32_t)(uintptr_t)scales) : "memory");
}

static inline void tirx_hmx_clear_hf(void) {
  __asm__ __volatile__("mxclracc.hf\\n" ::: "memory");
}

static inline void tirx_hmx_dot_hf(const void* act, const void* wt, uint32_t n_tiles) {
  uint32_t range = 2048u * n_tiles - 1u;
  __asm__ __volatile__(
      "{\\n"
      "  activation.hf = mxmem(%1, %0):deep\\n"
      "  weight.hf = mxmem(%2, %0)\\n"
      "}\\n" ::"r"(range),
      "r"(act), "r"(wt)
      : "memory");
}

static inline void tirx_hmx_store_hf(void* out, uint32_t scale_reg) {
  __asm__ __volatile__("mxmem(%0, %1):after.hf = acc\\n" ::"r"(out), "r"(scale_reg) : "memory");
}

static inline void tirx_hmx_bias_i8(const void* bias, uint32_t bank) {
  uint32_t rs = ((uint32_t)(uintptr_t)bias & ~255u) | (bank & 3u);
  __asm__ __volatile__("bias = mxmem2(%0)\\n" ::"r"(rs) : "memory");
}

static inline void tirx_hmx_clear_i8(void) {
  __asm__ __volatile__("mxclracc\\n" ::: "memory");
}

static inline void tirx_hmx_dot_w8a8_64c(const void* act, const void* wt, uint32_t n_kt) {
  uint32_t ar = 2048u * n_kt - 1u;
  uint32_t wr = ((2048u * n_kt - 128u) & ~127u) | 0x7Fu;
  __asm__ __volatile__(
      "{\\n"
      "  activation.ub = mxmem(%0, %1):deep:cm\\n"
      "  weight.b = mxmem(%2, %3):deep\\n"
      "}\\n" ::"r"(act),
      "r"(ar), "r"(wt), "r"(wr)
      : "memory");
}

static inline void tirx_hmx_dot_w8a8_32c(const void* act, const void* wt, uint32_t n_kt) {
  uint32_t ar = 2048u * n_kt - 1u;
  uint32_t wr = ((1024u * n_kt - 128u) & ~127u) | 0x7Fu;
  __asm__ __volatile__(
      "{\\n"
      "  activation.ub = mxmem(%0, %1):deep:cm\\n"
      "  weight.b = mxmem(%2, %3)\\n"
      "}\\n" ::"r"(act),
      "r"(ar), "r"(wt), "r"(wr)
      : "memory");
}

static inline void tirx_hmx_cvt_store_u8(void* out, uint32_t ctrl) {
  uint32_t range = (0x3Fu << 5);
  __asm__ __volatile__("cvt.ub = acc(%0)\\n" ::"r"(ctrl) : "memory");
  __asm__ __volatile__("mxmem(%0, %1):cm = cvt\\n" ::"r"(out), "r"(range) : "memory");
}
#else
static inline void tirx_hmx_bias_hf(const void* scales) { (void)scales; __builtin_trap(); }
static inline void tirx_hmx_clear_hf(void) { __builtin_trap(); }
static inline void tirx_hmx_dot_hf(const void* act, const void* wt, uint32_t n_tiles) {
  (void)act; (void)wt; (void)n_tiles; __builtin_trap();
}
static inline void tirx_hmx_store_hf(void* out, uint32_t scale_reg) {
  (void)out; (void)scale_reg; __builtin_trap();
}
static inline void tirx_hmx_bias_i8(const void* bias, uint32_t bank) {
  (void)bias; (void)bank; __builtin_trap();
}
static inline void tirx_hmx_clear_i8(void) { __builtin_trap(); }
static inline void tirx_hmx_dot_w8a8_64c(const void* act, const void* wt, uint32_t n_kt) {
  (void)act; (void)wt; (void)n_kt; __builtin_trap();
}
static inline void tirx_hmx_dot_w8a8_32c(const void* act, const void* wt, uint32_t n_kt) {
  (void)act; (void)wt; (void)n_kt; __builtin_trap();
}
static inline void tirx_hmx_cvt_store_u8(void* out, uint32_t ctrl) {
  (void)out; (void)ctrl; __builtin_trap();
}
#endif
"""


def _key(var) -> int:
    """Hashable identity of an IR variable (its C++ object handle)."""
    return var.__chandle__()


def _parse_dtype(dtype_obj) -> tuple[str, int]:
    """Return ``(scalar_dtype_str, lanes)`` from a ``PrimType`` or dtype string."""
    s = str(dtype_obj.dtype if hasattr(dtype_obj, "dtype") else dtype_obj)
    if "x" in s:
        base, _, lanes_s = s.rpartition("x")
        if lanes_s.isdigit():
            return base, int(lanes_s)
    return s, 1


def _is_tensor_type(ty) -> bool:
    return hasattr(ty, "shape") and hasattr(ty, "scope")


def _is_ptr_type(ty) -> bool:
    return isinstance(ty, ir.PtrType)


def _const_int(expr) -> int | None:
    if isinstance(expr, int) and not isinstance(expr, bool):
        return expr
    if isinstance(expr, ir.IntImm):
        return int(expr.value)
    if isinstance(expr, prim.Cast):
        return _const_int(expr.value)
    return None


def _c_value_type(ty) -> str:
    """C type of a TIRx value (scalar, HVX vector/pair/pred, or pointer)."""
    if _is_ptr_type(ty):
        return "void*"
    if _is_tensor_type(ty):
        return f"{_c_elem_type(ty.dtype)}*"
    base, lanes = _parse_dtype(ty)
    if lanes == 1:
        if base not in _SCALAR_C_TYPES:
            raise ValueError(f"unsupported scalar dtype {base!r}")
        return _SCALAR_C_TYPES[base]
    if base == "bool" and lanes == 128:
        return "HVX_VectorPred"
    nbytes = _ELEM_BYTES.get(base, 0) * lanes
    if nbytes == 128:
        return "HVX_Vector"
    if nbytes == 256:
        return "HVX_VectorPair"
    raise ValueError(f"unsupported Hexagon vector dtype {base}x{lanes} ({nbytes} bytes)")


def _c_elem_type(dtype_obj) -> str:
    base, lanes = _parse_dtype(dtype_obj)
    if lanes != 1 or base not in _SCALAR_C_TYPES:
        raise ValueError(f"unsupported tensor element dtype {base}x{lanes}")
    return _SCALAR_C_TYPES[base]


def _elem_bytes(dtype_obj) -> int:
    base, _ = _parse_dtype(dtype_obj)
    return _ELEM_BYTES[base]


def _format_int_imm(value: int, base: str) -> str:
    if base == "bool":
        return "true" if value else "false"
    if base == "int32":
        if value == -(1 << 31):
            return "(-2147483647 - 1)"
        return str(value)
    if base == "uint32":
        return f"((uint32_t){value & 0xFFFFFFFF}u)"
    if base == "int64":
        if value == -(1 << 63):
            return "(-9223372036854775807LL - 1)"
        return f"{value}LL"
    if base == "uint64":
        return f"{value & 0xFFFFFFFFFFFFFFFF}ULL"
    if base in ("int8", "uint8", "int16", "uint16"):
        return f"(({_SCALAR_C_TYPES[base]}){value})"
    raise ValueError(f"unsupported integer literal dtype {base!r}")


def _format_float_imm(value: float, base: str) -> str:
    if math.isnan(value):
        return '__builtin_nanf("")' if base == "float32" else '__builtin_nan("")'
    if math.isinf(value):
        sign = "-" if value < 0 else ""
        fn = "__builtin_inff()" if base == "float32" else "__builtin_inf()"
        return f"({sign}{fn})"
    if base == "float32":
        return f"{float(value).hex()}f"
    if base == "float64":
        return float(value).hex()
    if base == "float16":
        bits = struct.unpack("<H", struct.pack("<e", float(value)))[0]
        return f"((uint16_t)0x{bits:04x}u)"
    if base == "bfloat16":
        bits = struct.unpack("<H", struct.pack("<f", float(value))[2:])[0]
        return f"((uint16_t)0x{bits:04x}u)"
    raise ValueError(f"unsupported float literal dtype {base!r}")


def _pack_scalar(value, base: str) -> bytes:
    if base == "int8":
        return struct.pack("<b", int(value))
    if base == "uint8":
        return struct.pack("<B", int(value))
    if base == "int16":
        return struct.pack("<h", int(value))
    if base == "uint16":
        return struct.pack("<H", int(value))
    if base == "int32":
        return struct.pack("<i", int(value))
    if base == "uint32":
        return struct.pack("<I", int(value))
    if base == "int64":
        return struct.pack("<q", int(value))
    if base == "uint64":
        return struct.pack("<Q", int(value))
    if base == "float16":
        return struct.pack("<e", float(value))
    if base == "bfloat16":
        return struct.pack("<f", float(value))[2:]
    if base == "float32":
        return struct.pack("<f", float(value))
    if base == "float64":
        return struct.pack("<d", float(value))
    raise ValueError(f"cannot pack constant vector element of dtype {base!r}")


@dataclasses.dataclass
class _TensorInfo:
    var: object
    c_name: str
    elem_dtype: str
    elem_c_type: str
    elem_bytes: int
    shape: tuple  # tuple of ints or PrimExprs
    strides: tuple  # tuple of ints or PrimExprs (in elements)
    scope: str
    align: int
    # If set, a pure-HVX local tensor stored as `HVX_Vector name[local_vecs]`
    # or scalarized SSA locals `HVX_Vector local_vec_names[0], ...`.
    local_vecs: int | None = None
    local_vec_names: tuple[str, ...] | None = None
    # Key of the root allocation (for alias-safe __restrict__ qualification).
    alias_root: int | None = None


@dataclasses.dataclass
class _ParamSpec:
    name: str
    c_name: str
    is_tensor: bool
    dtype: str
    shape: tuple  # original unflattened dims (int or ir.Var) for ABI checks
    param_var: object


@dataclasses.dataclass
class _VtcmAlloc:
    var: object
    offset: int
    nbytes: int
    align: int
    elem_dtype: str
    shape: tuple


def _row_major_strides(shape: tuple) -> tuple:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        s_next = strides[i + 1]
        d_next = shape[i + 1]
        if isinstance(s_next, int) and isinstance(d_next, int):
            strides[i] = s_next * d_next
        else:
            strides[i] = d_next * s_next
    return tuple(strides)


def _walk_expr(expr, on_expr):
    """Depth-first walk of a TIRx expression."""
    on_expr(expr)
    if isinstance(expr, (ir.IntImm, ir.FloatImm, ir.StringImm, ir.Var)):
        return
    if isinstance(expr, ir.TensorLoad):
        _walk_expr(expr.source, on_expr)
        for idx in expr.indices:
            _walk_expr(idx, on_expr)
        return
    if isinstance(expr, ir.Call):
        for arg in expr.args:
            _walk_expr(arg, on_expr)
        return
    if isinstance(expr, prim.Cast):
        _walk_expr(expr.value, on_expr)
        return
    if isinstance(expr, (prim.Not, prim.BitwiseNot)):
        _walk_expr(expr.a, on_expr)
        return
    if isinstance(expr, prim.Select):
        _walk_expr(expr.condition, on_expr)
        _walk_expr(expr.true_value, on_expr)
        _walk_expr(expr.false_value, on_expr)
        return
    if isinstance(expr, prim.Ramp):
        _walk_expr(expr.base, on_expr)
        _walk_expr(expr.stride, on_expr)
        return
    if isinstance(expr, prim.Broadcast):
        _walk_expr(expr.value, on_expr)
        return
    if isinstance(expr, prim.Shuffle):
        for v in expr.vectors:
            _walk_expr(v, on_expr)
        for idx in expr.indices:
            _walk_expr(idx, on_expr)
        return
    if isinstance(expr, prim.Let):
        _walk_expr(expr.value, on_expr)
        _walk_expr(expr.body, on_expr)
        return
    if hasattr(expr, "a") and hasattr(expr, "b"):
        _walk_expr(expr.a, on_expr)
        _walk_expr(expr.b, on_expr)


def _walk_stmt(stmt, on_stmt, on_expr):
    """Depth-first walk of a TIRx statement."""
    if stmt is None:
        return
    on_stmt(stmt)
    if isinstance(stmt, ir.SeqStmt):
        for s in stmt.seq:
            _walk_stmt(s, on_stmt, on_expr)
    elif isinstance(stmt, ir.Bind):
        _walk_expr(stmt.value, on_expr)
    elif isinstance(stmt, ir.For):
        _walk_expr(stmt.begin, on_expr)
        _walk_expr(stmt.end, on_expr)
        _walk_expr(stmt.step, on_expr)
        _walk_stmt(stmt.body, on_stmt, on_expr)
    elif isinstance(stmt, ir.While):
        _walk_expr(stmt.condition, on_expr)
        _walk_stmt(stmt.body, on_stmt, on_expr)
    elif isinstance(stmt, ir.If):
        _walk_expr(stmt.condition, on_expr)
        _walk_stmt(stmt.then_case, on_stmt, on_expr)
        if stmt.else_case is not None:
            _walk_stmt(stmt.else_case, on_stmt, on_expr)
    elif isinstance(stmt, ir.Evaluate):
        _walk_expr(stmt.value, on_expr)
    elif isinstance(stmt, ir.TensorStore):
        _walk_expr(stmt.dest, on_expr)
        for idx in stmt.indices:
            _walk_expr(idx, on_expr)
        _walk_expr(stmt.value, on_expr)
    elif isinstance(stmt, ir.RegionStmt):
        for arg in stmt.args:
            _walk_expr(arg, on_expr)
        _walk_stmt(stmt.body, on_stmt, on_expr)
    elif isinstance(stmt, ir.AssertStmt):
        _walk_expr(stmt.condition, on_expr)
    elif isinstance(stmt, ir.Return):
        if stmt.value is not None:
            _walk_expr(stmt.value, on_expr)


def _uses_parallel_env(stmt) -> bool:
    """Return True if ``stmt`` directly uses ``task_id`` / ``penv`` (parallel loop or barrier)."""
    found = False

    def on_stmt(s):
        nonlocal found
        if isinstance(s, ir.For) and int(s.kind) == int(ir.ForKind.PARALLEL):
            found = True
        elif isinstance(s, ir.Evaluate) and isinstance(s.value, ir.Call):
            if isinstance(s.value.op, ir.Op) and s.value.op.name == "tirx.cpu_parallel_barrier":
                found = True

    def on_expr(_e):
        pass

    _walk_stmt(stmt, on_stmt, on_expr)
    return found


def _is_alloc_tensor(expr) -> bool:
    return (
        isinstance(expr, ir.Call)
        and isinstance(expr.op, ir.Op)
        and expr.op.name == "tirx.alloc_tensor"
    )


def _is_decl_tensor(expr) -> bool:
    return (
        isinstance(expr, ir.Call)
        and isinstance(expr.op, ir.Op)
        and expr.op.name == "tirx.decl_tensor"
    )


def _tensor_data_source(expr):
    """Unwrap pointer wrappers to find the underlying tensor ``Var``, if any."""
    cur = expr
    while isinstance(cur, ir.Call) and isinstance(cur.op, ir.Op):
        if cur.op.name in ("tirx.tensor_data_ptr", "tirx.reinterpret") and len(cur.args) == 1:
            cur = cur.args[0]
            continue
        if cur.op.name == "tirx.ptr_byte_offset" and len(cur.args) == 2:
            cur = cur.args[0]
            continue
        if (
            cur.op.name == "tirx.address_of"
            and len(cur.args) == 1
            and isinstance(cur.args[0], ir.TensorLoad)
        ):
            cur = cur.args[0].source
            continue
        break
    return cur if isinstance(cur, ir.Var) else None


def _c_string_literal(text: str) -> str:
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _analyze_local_vector_tensors(stmt) -> dict[int, tuple[int, bool]]:
    """Return ``{var_key: (n_vecs, all_const_idx)}`` for pure-HVX ``local`` tensors."""
    candidates: dict[int, tuple[int, int]] = {}  # key -> (n_vecs, lanes)
    disqualified: set[int] = set()
    dynamic_idx: set[int] = set()
    var_div: dict[int, int] = {}

    def on_stmt(s):
        if isinstance(s, ir.Bind):
            if _is_alloc_tensor(s.value):
                ty = s.value.ty_args[0]
                if str(ty.scope) != "local":
                    return
                dims = [_const_int(d) for d in ty.shape]
                if any(d is None or d <= 0 for d in dims):
                    return
                eb = _elem_bytes(ty.dtype)
                nbytes = math.prod(dims) * eb
                if nbytes > 0 and nbytes % 128 == 0:
                    candidates[_key(s.var)] = (nbytes // 128, 128 // eb)
            elif _is_decl_tensor(s.value):
                src = _tensor_data_source(s.value.args[0])
                if src is not None:
                    disqualified.add(_key(src))
            else:
                div = _expr_divisor(s.value, var_div)
                if div != 1:
                    var_div[_key(s.var)] = div
        elif isinstance(s, ir.For):
            step_c = _const_int(s.step)
            if step_c is not None and step_c != 0:
                div = math.gcd(_expr_divisor(s.begin, var_div), abs(step_c))
                if div != 1:
                    var_div[_key(s.var)] = div
        elif isinstance(s, ir.TensorStore):
            k = _key(s.dest)
            if k in candidates:
                _, lanes = candidates[k]
                if not _is_aligned_vector_access(s.indices, lanes, var_div):
                    disqualified.add(k)
                elif _const_int(s.indices[0].base) is None:
                    dynamic_idx.add(k)

    def on_expr(e):
        if isinstance(e, ir.Call) and isinstance(e.op, ir.Op) and e.op.name == "tirx.address_of":
            arg = e.args[0]
            if isinstance(arg, ir.TensorLoad):
                disqualified.add(_key(arg.source))
        elif isinstance(e, ir.TensorLoad):
            k = _key(e.source)
            if k in candidates:
                _, lanes = candidates[k]
                if not _is_aligned_vector_access(e.indices, lanes, var_div):
                    disqualified.add(k)
                elif _const_int(e.indices[0].base) is None:
                    dynamic_idx.add(k)

    _walk_stmt(stmt, on_stmt, on_expr)
    return {
        k: (nv, k not in dynamic_idx) for k, (nv, _) in candidates.items() if k not in disqualified
    }


def _is_aligned_vector_access(indices, lanes: int, var_div: dict[int, int]) -> bool:
    if len(indices) != 1:
        return False
    idx = indices[0]
    if not isinstance(idx, prim.Ramp):
        return False
    if _const_int(idx.stride) != 1 or _const_int(idx.lanes) != lanes:
        return False
    return _expr_divisor(idx.base, var_div) % lanes == 0


def _expr_divisor(expr, var_div: dict[int, int]) -> int:
    """Return a positive integer dividing ``expr`` (0 means ``expr == 0``)."""
    c = _const_int(expr)
    if c is not None:
        return abs(c)
    if isinstance(expr, ir.Var):
        return var_div.get(_key(expr), 1)
    if isinstance(expr, (prim.Add, prim.Sub)):
        return math.gcd(_expr_divisor(expr.a, var_div), _expr_divisor(expr.b, var_div))
    if isinstance(expr, prim.Mul):
        return _expr_divisor(expr.a, var_div) * _expr_divisor(expr.b, var_div)
    if isinstance(expr, prim.LShift):
        sh = _const_int(expr.b)
        if sh is not None and 0 <= sh < 31:
            return _expr_divisor(expr.a, var_div) << sh
    if isinstance(expr, prim.Cast):
        return _expr_divisor(expr.value, var_div)
    return 1


def _is_nonneg(expr, nonneg_vars: set[int]) -> bool:
    c = _const_int(expr)
    if c is not None:
        return c >= 0
    if isinstance(expr, ir.Var):
        return _key(expr) in nonneg_vars
    if isinstance(expr, prim.Add):
        return _is_nonneg(expr.a, nonneg_vars) and _is_nonneg(expr.b, nonneg_vars)
    if isinstance(expr, prim.Mul):
        return _is_nonneg(expr.a, nonneg_vars) and _is_nonneg(expr.b, nonneg_vars)
    if isinstance(expr, (prim.FloorDiv, prim.FloorMod, prim.Div, prim.Mod)):
        cb = _const_int(expr.b)
        return cb is not None and cb > 0 and _is_nonneg(expr.a, nonneg_vars)
    if isinstance(expr, prim.Min):
        return _is_nonneg(expr.a, nonneg_vars) and _is_nonneg(expr.b, nonneg_vars)
    if isinstance(expr, prim.Max):
        return _is_nonneg(expr.a, nonneg_vars) or _is_nonneg(expr.b, nonneg_vars)
    if isinstance(expr, prim.Cast):
        base, _ = _parse_dtype(expr.ty)
        return base.startswith("uint") or _is_nonneg(expr.value, nonneg_vars)
    return False


def _match_linear_dim(expr):
    """Match ``factor * var + offset`` (``factor > 0``) for ABI shape unpacking."""
    offset = 0
    cur = expr
    if isinstance(cur, prim.Add):
        ca, cb = _const_int(cur.a), _const_int(cur.b)
        if cb is not None:
            cur, offset = cur.a, cb
        elif ca is not None:
            cur, offset = cur.b, ca
        else:
            return None
    factor = 1
    if isinstance(cur, prim.Mul):
        ca, cb = _const_int(cur.a), _const_int(cur.b)
        if cb is not None and cb > 0:
            cur, factor = cur.a, cb
        elif ca is not None and ca > 0:
            cur, factor = cur.b, ca
        else:
            return None
    if isinstance(cur, ir.Var):
        return (cur, factor, offset)
    return None


class _ModuleCodeGen:
    """Translates one or more TIRx Hexagon functions into a single C11 translation unit."""

    def __init__(self, target: tvm_tirx.target.Target):
        self.target = target
        self.const_vecs: dict[bytes, str] = {}
        self.const_decls: list[str] = []
        self.helper_defs: list[str] = []
        self.func_defs: list[str] = []
        self.uses_inline_hmx = False
        self._tmp_counter = 0

    def intern_const_vec(self, raw: bytes) -> str:
        assert len(raw) == 128
        name = self.const_vecs.get(raw)
        if name is not None:
            return name
        name = f"__tirx_cvec_{len(self.const_vecs)}"
        self.const_vecs[raw] = name
        rows = []
        for off in range(0, 128, 16):
            chunk = ", ".join(f"0x{b:02x}" for b in raw[off : off + 16])
            rows.append(f"    {chunk},")
        decl = (
            f"static const uint8_t {name}[128] __attribute__((aligned(128))) = {{\n"
            + "\n".join(rows)
            + "\n};\n"
        )
        self.const_decls.append(decl)
        return name

    def add_kernel(self, export_name: str, func: tirx.Function, *, simplify: bool = True) -> None:
        # Capture original multi-D parameter ABI specs before flattening.
        orig_params: list[_ParamSpec] = []
        used_param_names: set[str] = set()
        for p in func.params:
            c_name = _unique_name(p.name, used_param_names)
            if _is_tensor_type(p.ty):
                shape = tuple(_const_int(d) if _const_int(d) is not None else d for d in p.ty.shape)
                orig_params.append(_ParamSpec(p.name, c_name, True, str(p.ty.dtype), shape, p))
            else:
                orig_params.append(_ParamSpec(p.name, c_name, False, str(p.ty.dtype), (), p))

        lowered = _prepare_func(func, self.target) if simplify else func
        # Match lowered params by position to original ABI specs.
        emitter = _FuncEmitter(self, export_name, lowered, orig_params)
        emitter.emit()

    def finish(self) -> str:
        parts = [_PREAMBLE]
        if self.uses_inline_hmx:
            parts.append(_INLINE_HMX_HELPERS)
        if self.const_decls:
            parts.append("\n".join(self.const_decls))
        if self.helper_defs:
            parts.append("\n".join(self.helper_defs))
        if self.func_defs:
            parts.append("\n".join(self.func_defs))
        return "\n".join(parts)


def _prepare_func(func: tirx.Function, target: tvm_tirx.target.Target) -> tirx.Function:
    """Flatten tensor layouts and simplify indices without running LLVM intrinsic lowering."""
    mod = tvm_tirx.IRModule({"main": func})
    seq = tvm_tirx.ir.transform.Sequential(
        [
            tirx.transform.BindTarget(target),
            tirx.transform.LowerTensorLayouts(),
            tirx.transform.StmtSimplify(),
            tirx.transform.FlattenTensor(),
            tirx.transform.NarrowDataType(32),
            tirx.transform.StmtSimplify(),
            tirx.transform.CommonSubexprElim(),
        ]
    )
    return seq(mod)["main"]


def _unique_name(raw: str, used: set[str]) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]", "_", raw) or "v"
    if clean[0].isdigit() or clean in _C_KEYWORDS or clean.startswith("__"):
        clean = "v_" + clean
    cand = clean
    n = 1
    while cand in used:
        cand = f"{clean}_{n}"
        n += 1
    used.add(cand)
    return cand


class _FuncEmitter:
    """Emits one Hexagon kernel's body, parallel worker(s), and ``__tvm_ffi_`` entry."""

    def __init__(
        self,
        mod: _ModuleCodeGen,
        export_name: str,
        func: tirx.Function,
        orig_params: list[_ParamSpec],
    ):
        self.mod = mod
        self.export_name = export_name
        self.func = func
        self.orig_params = orig_params
        self.used_names: set[str] = {p.c_name for p in orig_params}
        self.var_names: dict[int, str] = {}
        self.var_types: dict[int, str] = {}
        self.inline_consts: dict[int, str] = {}
        self.tensors: dict[int, _TensorInfo] = {}
        self.var_div: dict[int, int] = {}
        self.nonneg_vars: set[int] = set()
        self.local_vec_tensors: dict[int, tuple[int, bool]] = _analyze_local_vector_tensors(
            func.body
        )
        self.shared_vtcm: dict[int, _VtcmAlloc] = {}
        self.shared_vtcm_bytes = 0
        self.worker_vtcm: dict[int, tuple[dict[int, _VtcmAlloc], int]] = {}
        self._parallel_idx = 0
        self._outline_idx = 0
        self._hmx_idx = 0
        self._tmp_idx = 0
        self._in_parallel = False
        self._static_num_task = 0

        # Bind lowered parameters to the original parameter names.
        for spec, p in zip(orig_params, func.params):
            k = _key(p)
            self.var_names[k] = spec.c_name
            if _is_tensor_type(p.ty):
                dims = tuple(_const_int(d) if _const_int(d) is not None else d for d in p.ty.shape)
                eb = _elem_bytes(p.ty.dtype)
                ct = _c_elem_type(p.ty.dtype)
                self.tensors[k] = _TensorInfo(
                    var=p,
                    c_name=spec.c_name,
                    elem_dtype=str(p.ty.dtype),
                    elem_c_type=ct,
                    elem_bytes=eb,
                    shape=dims,
                    strides=_row_major_strides(dims),
                    scope=str(p.ty.scope),
                    align=max(1, int(p.ty.data_alignment)),
                    alias_root=k,
                )
                self.var_types[k] = f"{ct}*"
            else:
                ct = _c_value_type(p.ty)
                self.var_types[k] = ct
                if str(p.ty.dtype).startswith("uint"):
                    self.nonneg_vars.add(k)

        # Bind symbolic dimension variables from original tensor shapes (3-pass like
        # TVMFFIABIBuilder: bare vars first, then linear `factor * var + offset`), and match
        # any narrowed copies that NarrowDataType may have created in lowered.params.
        self.dim_vars: list[tuple[int, str, str, int, int, int, int]] = []
        self.bound_dim_axes: set[tuple[int, int]] = set()
        dim_by_name: dict[str, tuple[str, str]] = {}

        def _register_dim(var, spec_idx: int, axis: int, factor: int, offset: int) -> None:
            dk = _key(var)
            dname = self._alloc_name(var)
            dct = _c_value_type(var.ty)
            self.var_names[dk] = dname
            self.var_types[dk] = dct
            self.nonneg_vars.add(dk)
            dim_by_name[var.name] = (dname, dct)
            self.dim_vars.append((dk, dname, dct, spec_idx, axis, factor, offset))
            self.bound_dim_axes.add((spec_idx, axis))

        for spec_idx, spec in enumerate(orig_params):
            for axis, dim in enumerate(spec.shape):
                if isinstance(dim, ir.Var) and _key(dim) not in self.var_names:
                    _register_dim(dim, spec_idx, axis, 1, 0)

        for spec_idx, spec in enumerate(orig_params):
            for axis, dim in enumerate(spec.shape):
                if (spec_idx, axis) in self.bound_dim_axes or isinstance(dim, int):
                    continue
                lin = _match_linear_dim(dim)
                if lin is not None:
                    var, factor, offset = lin
                    if _key(var) not in self.var_names:
                        _register_dim(var, spec_idx, axis, factor, offset)

        def _bind_dim_var(e):
            if isinstance(e, ir.Var) and _key(e) not in self.var_names:
                if e.name in dim_by_name:
                    dname, dct = dim_by_name[e.name]
                    self.var_names[_key(e)] = dname
                    self.var_types[_key(e)] = dct
                    self.nonneg_vars.add(_key(e))

        for p in func.params:
            if _is_tensor_type(p.ty):
                for dim in p.ty.shape:
                    _walk_expr(dim, _bind_dim_var)

        self._scan_vtcm()

    def _alloc_name(self, var) -> str:
        return _unique_name(var.name, self.used_names)

    def _fresh(self, prefix: str = "t") -> str:
        name = f"__{prefix}{self._tmp_idx}"
        self._tmp_idx += 1
        return name

    def _scan_vtcm(self) -> None:
        """Compute static offsets for shared and per-worker ``global.vtcm`` tensors."""
        shared_top = 0

        def walk(stmt, region_key: int | None):
            nonlocal shared_top
            if stmt is None:
                return
            if isinstance(stmt, ir.SeqStmt):
                for s in stmt.seq:
                    walk(s, region_key)
            elif isinstance(stmt, ir.Bind) and _is_alloc_tensor(stmt.value):
                ty = stmt.value.ty_args[0]
                if str(ty.scope) != "global.vtcm":
                    return
                dims = tuple(_const_int(d) for d in ty.shape)
                if any(d is None or d <= 0 for d in dims):
                    raise ValueError(f"global.vtcm tensor {stmt.var.name} needs constant size")
                eb = _elem_bytes(ty.dtype)
                nbytes = math.prod(dims) * eb
                align = max(128, int(ty.data_alignment))
                if region_key is None:
                    off = (shared_top + align - 1) // align * align
                    shared_top = off + nbytes
                    self.shared_vtcm[_key(stmt.var)] = _VtcmAlloc(
                        stmt.var, off, nbytes, align, str(ty.dtype), dims
                    )
                else:
                    allocs, top = self.worker_vtcm[region_key]
                    off = (top + align - 1) // align * align
                    top = off + nbytes
                    allocs[_key(stmt.var)] = _VtcmAlloc(
                        stmt.var, off, nbytes, align, str(ty.dtype), dims
                    )
                    self.worker_vtcm[region_key] = (allocs, top)
            elif isinstance(stmt, ir.RegionStmt) and stmt.op.name == "tirx.parallel_launch":
                rk = _key(stmt)
                self.worker_vtcm[rk] = ({}, 0)
                walk(stmt.body, rk)
            elif isinstance(stmt, ir.For):
                walk(stmt.body, region_key)
            elif isinstance(stmt, ir.While):
                walk(stmt.body, region_key)
            elif isinstance(stmt, ir.If):
                walk(stmt.then_case, region_key)
                walk(stmt.else_case, region_key)
            elif isinstance(stmt, ir.RegionStmt):
                walk(stmt.body, region_key)

        walk(self.func.body, None)
        self.shared_vtcm_bytes = shared_top

    def _register_vtcm_tensor(self, alloc: _VtcmAlloc) -> _TensorInfo:
        k = _key(alloc.var)
        if k in self.tensors:
            return self.tensors[k]
        c_name = self._alloc_name(alloc.var)
        ct = _c_elem_type(alloc.elem_dtype)
        eb = _elem_bytes(alloc.elem_dtype)
        info = _TensorInfo(
            var=alloc.var,
            c_name=c_name,
            elem_dtype=alloc.elem_dtype,
            elem_c_type=ct,
            elem_bytes=eb,
            shape=alloc.shape,
            strides=_row_major_strides(alloc.shape),
            scope="global.vtcm",
            align=alloc.align,
            alias_root=k,
        )
        self.var_names[k] = c_name
        self.var_types[k] = f"{ct}*"
        self.tensors[k] = info
        return info

    def emit(self) -> None:
        # Register all shared VTCM tensors up front so they become __restrict__ params of body.
        shared_infos = [self._register_vtcm_tensor(a) for a in self.shared_vtcm.values()]

        # Emit body function with all DDR tensors and shared VTCM buffers as __restrict__ params.
        body_name = f"__tirx_body_{self.export_name}"
        body_params: list[str] = []
        body_call_args: list[str] = []
        for spec, p in zip(self.orig_params, self.func.params):
            k = _key(p)
            if spec.is_tensor:
                ct = self.tensors[k].elem_c_type
                body_params.append(f"{ct}* __restrict__ {spec.c_name}")
            else:
                body_params.append(f"{self.var_types[k]} {spec.c_name}")
            body_call_args.append(spec.c_name)
        for _, dname, dct, _, _, _, _ in self.dim_vars:
            body_params.append(f"{dct} {dname}")
            body_call_args.append(dname)
        for info in shared_infos:
            body_params.append(f"{info.elem_c_type}* __restrict__ {info.c_name}")
            body_call_args.append(info.c_name)

        body_lines: list[str] = []
        self._emit_stmt(self.func.body, body_lines, indent=2)

        sig_params = ",\n    ".join(body_params) if body_params else "void"
        body_fn = (
            f"static int {body_name}(\n    {sig_params}) {{\n"
            + "".join(body_lines)
            + "  return 0;\n"
            + "}\n"
        )
        self.mod.helper_defs.append(body_fn)

        # Emit TVM FFI entry wrapper: __tvm_ffi_<export_name>.
        w: list[str] = []
        w.append('#ifdef __cplusplus\nextern "C"\n#endif\n')
        w.append(
            f"int __tvm_ffi_{self.export_name}("
            "void* self, const TVMFFIAny* args, int32_t num_args, TVMFFIAny* result) {\n"
        )
        w.append("  (void)self;\n")
        w.append(f"  if (num_args != {len(self.orig_params)}) return -1;\n")
        for idx, spec in enumerate(self.orig_params):
            if spec.is_tensor:
                w.append(f"  const DLTensor* __t{idx} = tirx_unpack_tensor(&args[{idx}]);\n")
                w.append(f"  if (__t{idx} == NULL) return -1;\n")
                w.append(f"  if (__t{idx}->ndim != {len(spec.shape)}) return -1;\n")
                dl_code, dl_bits = _DL_DTYPE[spec.dtype]
                w.append(
                    f"  if (__t{idx}->dtype.code != {dl_code} || "
                    f"__t{idx}->dtype.bits != {dl_bits} || "
                    f"__t{idx}->dtype.lanes != 1) return -1;\n"
                )
                for axis, dim in enumerate(spec.shape):
                    if isinstance(dim, int):
                        w.append(f"  if (__t{idx}->shape[{axis}] != {dim}LL) return -1;\n")
                ct = _c_elem_type(spec.dtype)
                w.append(
                    f"  {ct}* {spec.c_name} = ({ct}*)((uint8_t*)__t{idx}->data + "
                    f"__t{idx}->byte_offset);\n"
                )
            else:
                ct = _c_value_type(spec.param_var.ty)
                base, _ = _parse_dtype(spec.dtype)
                if base == "bool":
                    w.append(
                        f"  if (args[{idx}].type_index != kTVMFFIBool && "
                        f"args[{idx}].type_index != kTVMFFIInt) return -1;\n"
                    )
                    w.append(f"  bool {spec.c_name} = (args[{idx}].v_int64 != 0);\n")
                elif base.startswith(("int", "uint")):
                    w.append(
                        f"  if (args[{idx}].type_index != kTVMFFIInt && "
                        f"args[{idx}].type_index != kTVMFFIBool) return -1;\n"
                    )
                    w.append(f"  {ct} {spec.c_name} = ({ct})args[{idx}].v_int64;\n")
                elif base in ("float32", "float64"):
                    w.append(
                        f"  {ct} {spec.c_name};\n"
                        f"  if (args[{idx}].type_index == kTVMFFIFloat) "
                        f"{spec.c_name} = ({ct})args[{idx}].v_float64;\n"
                        f"  else if (args[{idx}].type_index == kTVMFFIInt || "
                        f"args[{idx}].type_index == kTVMFFIBool) "
                        f"{spec.c_name} = ({ct})args[{idx}].v_int64;\n"
                        f"  else return -1;\n"
                    )
                else:
                    raise ValueError(f"unsupported scalar parameter dtype {spec.dtype!r}")

        for _, dname, dct, p_idx, axis, factor, offset in self.dim_vars:
            if factor == 1 and offset == 0:
                w.append(f"  {dct} {dname} = ({dct})__t{p_idx}->shape[{axis}];\n")
            else:
                tmp = f"__dim_{dname}"
                rhs = f"__t{p_idx}->shape[{axis}]"
                if offset != 0:
                    rhs = f"({rhs} - ({offset}LL))"
                w.append(f"  int64_t {tmp} = {rhs};\n")
                if factor != 1:
                    w.append(f"  if ({tmp} < 0 || ({tmp} % {factor}LL) != 0) return -1;\n")
                    w.append(f"  {dct} {dname} = ({dct})({tmp} / {factor}LL);\n")
                else:
                    w.append(f"  if ({tmp} < 0) return -1;\n")
                    w.append(f"  {dct} {dname} = ({dct}){tmp};\n")
        for idx, spec in enumerate(self.orig_params):
            if not spec.is_tensor:
                continue
            for axis, dim in enumerate(spec.shape):
                if isinstance(dim, int) or (idx, axis) in self.bound_dim_axes:
                    continue
                dim_s = self._emit_expr(dim, w, indent=2)
                w.append(f"  if (__t{idx}->shape[{axis}] != (int64_t)({dim_s})) return -1;\n")

        if self.shared_vtcm_bytes > 0:
            w.append(
                f"  uint8_t* __vtcm = (uint8_t*)tirx_hexagon_vtcm_acquire("
                f"{self.shared_vtcm_bytes}u);\n"
            )
            for info in shared_infos:
                alloc = self.shared_vtcm[_key(info.var)]
                w.append(
                    f"  {info.elem_c_type}* {info.c_name} = "
                    f"({info.elem_c_type}*)(__vtcm + {alloc.offset}u);\n"
                )

        w.append(f"  int __rc = {body_name}(" + ", ".join(body_call_args) + ");\n")
        w.append(
            "  if (result != NULL) {\n"
            "    result->type_index = kTVMFFINone;\n"
            "    result->zero_padding = 0;\n"
            "    result->v_int64 = 0;\n"
            "  }\n"
            "  return __rc;\n"
            "}\n"
        )
        self.mod.func_defs.append("".join(w))

    # -- Statements ---------------------------------------------------------

    def _emit_stmt(self, stmt, out: list[str], indent: int) -> None:
        if stmt is None:
            return
        pad = " " * indent
        if isinstance(stmt, ir.SeqStmt):
            for s in stmt.seq:
                self._emit_stmt(s, out, indent)
            return
        if isinstance(stmt, ir.Bind):
            self._emit_bind(stmt, out, indent)
            return
        if isinstance(stmt, ir.For):
            self._emit_for(stmt, out, indent)
            return
        if isinstance(stmt, ir.While):
            cond_stmts: list[str] = []
            cond = self._emit_expr(stmt.condition, cond_stmts, indent + 2)
            if cond_stmts:
                out.append(f"{pad}while (1) {{\n")
                out.extend(cond_stmts)
                out.append(f"{pad}  if (!({cond})) break;\n")
                self._emit_stmt(stmt.body, out, indent + 2)
                out.append(f"{pad}}}\n")
            else:
                out.append(f"{pad}while ({cond}) {{\n")
                self._emit_stmt(stmt.body, out, indent + 2)
                out.append(f"{pad}}}\n")
            return
        if isinstance(stmt, ir.If):
            cond = self._emit_expr(stmt.condition, out, indent)
            out.append(f"{pad}if ({cond}) {{\n")
            self._emit_stmt(stmt.then_case, out, indent + 2)
            if stmt.else_case is not None:
                out.append(f"{pad}}} else {{\n")
                self._emit_stmt(stmt.else_case, out, indent + 2)
            out.append(f"{pad}}}\n")
            return
        if isinstance(stmt, ir.TensorStore):
            self._emit_store(stmt, out, indent)
            return
        if isinstance(stmt, ir.Evaluate):
            self._emit_evaluate(stmt, out, indent)
            return
        if isinstance(stmt, ir.RegionStmt):
            if stmt.op.name == "tirx.parallel_launch":
                self._emit_parallel_launch(stmt, out, indent)
                return
            if stmt.op.name in ("tirx.compute_scope", "tirx.device_context"):
                self._emit_stmt(stmt.body, out, indent)
                return
            raise ValueError(f"unsupported RegionStmt {stmt.op.name!r}")
        if isinstance(stmt, ir.AssertStmt):
            cond = self._emit_expr(stmt.condition, out, indent)
            out.append(f"{pad}if (!({cond})) return -1;\n")
            return
        if isinstance(stmt, ir.Break):
            out.append(f"{pad}break;\n")
            return
        if isinstance(stmt, ir.Continue):
            out.append(f"{pad}continue;\n")
            return
        if isinstance(stmt, ir.Return):
            out.append(f"{pad}return 0;\n")
            return
        raise ValueError(f"unsupported TIRx statement {type(stmt).__name__}")

    def _emit_bind(self, stmt: ir.Bind, out: list[str], indent: int) -> None:
        pad = " " * indent
        k = _key(stmt.var)
        if _is_alloc_tensor(stmt.value):
            ty = stmt.value.ty_args[0]
            scope = str(ty.scope)
            if scope == "global.vtcm":
                # Already allocated at outer entry or worker entry via __restrict__ param.
                return
            if scope != "local":
                raise ValueError(f"unsupported alloc_tensor scope {scope!r}")
            dims = tuple(_const_int(d) for d in ty.shape)
            if any(d is None or d <= 0 for d in dims):
                raise ValueError(f"local tensor {stmt.var.name} needs constant size")
            c_name = self._alloc_name(stmt.var)
            ct = _c_elem_type(ty.dtype)
            eb = _elem_bytes(ty.dtype)
            total_elems = math.prod(dims)
            local_entry = self.local_vec_tensors.get(k)
            local_vecs = local_entry[0] if local_entry is not None else None
            local_vec_names = None
            if local_entry is not None and local_entry[1]:
                if local_vecs == 1:
                    local_vec_names = (c_name,)
                else:
                    local_vec_names = tuple(
                        _unique_name(f"{c_name}_{i}", self.used_names) for i in range(local_vecs)
                    )
            info = _TensorInfo(
                var=stmt.var,
                c_name=c_name,
                elem_dtype=str(ty.dtype),
                elem_c_type=ct,
                elem_bytes=eb,
                shape=dims,
                strides=_row_major_strides(dims),
                scope="local",
                align=128 if total_elems * eb >= 128 else eb,
                local_vecs=local_vecs,
                local_vec_names=local_vec_names,
                alias_root=k,
            )
            self.var_names[k] = c_name
            self.tensors[k] = info
            if local_vec_names is not None:
                self.var_types[k] = "HVX_Vector"
                out.append(f"{pad}HVX_Vector {', '.join(local_vec_names)};\n")
            elif local_vecs is not None:
                self.var_types[k] = "HVX_Vector*"
                out.append(f"{pad}HVX_Vector {c_name}[{local_vecs}];\n")
            else:
                self.var_types[k] = f"{ct}*"
                align_attr = " __attribute__((aligned(128)))" if total_elems * eb >= 128 else ""
                out.append(f"{pad}{ct} {c_name}[{total_elems}]{align_attr};\n")
            return

        if _is_decl_tensor(stmt.value):
            self._emit_decl_tensor(stmt, out, indent)
            return

        if isinstance(stmt.value, prim.Shuffle):
            self.inline_consts[k] = self._emit_shuffle(stmt.value)
            return
        if isinstance(stmt.value, ir.Var) and _key(stmt.value) in self.inline_consts:
            self.inline_consts[k] = self.inline_consts[_key(stmt.value)]
            return

        c_name = self._alloc_name(stmt.var)
        ct = _c_value_type(stmt.var.ty)
        self.var_names[k] = c_name
        self.var_types[k] = ct
        val = self._emit_expr(stmt.value, out, indent)
        div = _expr_divisor(stmt.value, self.var_div)
        if div != 1:
            self.var_div[k] = div
        if _is_nonneg(stmt.value, self.nonneg_vars):
            self.nonneg_vars.add(k)
        out.append(f"{pad}const {ct} {c_name} = {val};\n")

    def _emit_decl_tensor(self, stmt: ir.Bind, out: list[str], indent: int) -> None:
        pad = " " * indent
        k = _key(stmt.var)
        call = stmt.value
        ty = call.ty_args[0] if call.ty_args else stmt.var.ty
        dims = tuple(_const_int(d) if _const_int(d) is not None else d for d in ty.shape)
        ct = _c_elem_type(ty.dtype)
        eb = _elem_bytes(ty.dtype)
        data = call.args[0]
        src_var = _tensor_data_source(data)
        src_info = self.tensors.get(_key(src_var)) if src_var is not None else None
        scope = src_info.scope if src_info is not None else str(ty.scope)
        alias_root = src_info.alias_root if src_info is not None else k

        # Direct alias onto an existing tensor with the same C element type (the common
        # flattened-parameter case): reuse its C variable name directly so __restrict__ holds.
        is_direct_data = isinstance(data, ir.Var) or (
            isinstance(data, ir.Call)
            and isinstance(data.op, ir.Op)
            and data.op.name == "tirx.tensor_data_ptr"
        )
        if is_direct_data:
            align = max(1, int(ty.data_alignment), src_info.align if src_info is not None else 1)
        else:
            align = max(1, int(ty.data_alignment))
        if src_info is not None and is_direct_data and src_info.elem_c_type == ct:
            self.var_names[k] = src_info.c_name
            self.var_types[k] = f"{ct}*"
            self.tensors[k] = _TensorInfo(
                var=stmt.var,
                c_name=src_info.c_name,
                elem_dtype=str(ty.dtype),
                elem_c_type=ct,
                elem_bytes=eb,
                shape=dims,
                strides=_row_major_strides(dims),
                scope=scope,
                align=align,
                local_vecs=src_info.local_vecs,
                alias_root=alias_root,
            )
            return

        c_name = self._alloc_name(stmt.var)
        val_s = self._emit_expr(data, out, indent)
        self.var_names[k] = c_name
        self.var_types[k] = f"{ct}*"
        self.tensors[k] = _TensorInfo(
            var=stmt.var,
            c_name=c_name,
            elem_dtype=str(ty.dtype),
            elem_c_type=ct,
            elem_bytes=eb,
            shape=dims,
            strides=_row_major_strides(dims),
            scope=scope,
            align=align,
            alias_root=alias_root,
        )
        out.append(f"{pad}{ct}* {c_name} = ({ct}*)({val_s});\n")

    def _alias_root_counts(self, keys: list[int]) -> dict[int, int]:
        counts: dict[int, int] = {}
        for vk in keys:
            info = self.tensors.get(vk)
            if info is not None and info.alias_root is not None:
                counts[info.alias_root] = counts.get(info.alias_root, 0) + 1
        return counts

    def _restrict_qual(self, vk: int, root_counts: dict[int, int]) -> str:
        info = self.tensors.get(vk)
        if (
            info is not None
            and info.alias_root is not None
            and root_counts.get(info.alias_root, 0) > 1
        ):
            return ""
        return " __restrict__"

    def _emit_outlined_for(self, stmt: ir.For, out: list[str], indent: int) -> bool:
        """Outline a loop marked ``codegen_c.outline`` into a ``noinline`` C helper.

        Keeps hot compute phases (e.g. ``softmax_streamed`` and ``scan_mask``) in
        small independent stack frames so clang allocates registers cleanly and
        cannot blow the Hexagon DSP worker thread stack when multiple dynamic
        paths coexist in one kernel.
        """
        captured = self._collect_captured_vars(stmt)
        params: list[str] = []
        call_args: list[str] = []
        needs_penv = self._in_parallel and _uses_parallel_env(stmt)
        if needs_penv:
            params.extend(["int32_t task_id", "TVMParallelGroupEnv* penv"])
            call_args.extend(["task_id", "penv"])
        root_counts = self._alias_root_counts(captured)
        for vk in captured:
            vname = self.var_names[vk]
            if vk in self.tensors:
                info = self.tensors[vk]
                if info.local_vec_names is not None:
                    return False
                qual = self._restrict_qual(vk, root_counts)
                if info.local_vecs is not None:
                    params.append(f"HVX_Vector*{qual} {vname}")
                else:
                    params.append(f"{info.elem_c_type}*{qual} {vname}")
            else:
                vt = self.var_types[vk]
                if vt == "HVX_VectorPred":
                    return False
                params.append(f"{vt} {vname}")
            call_args.append(vname)

        oidx = self._outline_idx
        self._outline_idx += 1
        fn_name = f"__tirx_{self.export_name}_o{oidx}"

        body_lines: list[str] = []
        if needs_penv:
            body_lines.append("  (void)task_id;\n")
            body_lines.append("  (void)penv;\n")
        if (
            int(stmt.kind) == int(ir.ForKind.DEFAULT)
            and _const_int(stmt.begin) == 0
            and _const_int(stmt.end) == 1
            and _const_int(stmt.step) == 1
        ):
            k = _key(stmt.var)
            vname = self._alloc_name(stmt.var)
            vt = _c_value_type(stmt.var.ty)
            self.var_names[k] = vname
            self.var_types[k] = vt
            body_lines.append(f"  const {vt} {vname} = ({vt})0;\n")
            body_lines.append(f"  (void){vname};\n")
            self._emit_stmt(stmt.body, body_lines, indent=2)
        else:
            self._emit_for(stmt, body_lines, indent=2, allow_outline=False)

        sig = ",\n    ".join(params) if params else "void"
        helper = (
            f"static __attribute__((noinline)) void {fn_name}(\n    {sig}) {{\n"
            + "".join(body_lines)
            + "}\n"
        )
        self.mod.helper_defs.append(helper)
        pad = " " * indent
        out.append(f"{pad}{fn_name}({', '.join(call_args)});\n")
        return True

    def _emit_hmx_task(self, stmt: ir.For, out: list[str], indent: int) -> None:
        """Outline an ``hexagon.hmx_task`` body and enqueue it via ``tirx_hexagon_hmx_push_fn``."""
        self.mod.uses_inline_hmx = True
        captured = self._collect_captured_vars(stmt.body)
        hidx = self._hmx_idx
        self._hmx_idx += 1
        prefix = f"__tirx_{self.export_name}_hmx{hidx}"

        fields: list[str] = []
        bparams: list[str] = []
        bcall_args: list[str] = []
        root_counts = self._alias_root_counts(captured)
        for vk in captured:
            vname = self.var_names[vk]
            if vk in self.tensors:
                info = self.tensors[vk]
                if info.local_vec_names is not None or info.local_vecs is not None:
                    raise ValueError(
                        f"inline hmx_task cannot capture HVX local tensor {vname!r}; "
                        "pass VTCM buffers and scalars"
                    )
                ct = info.elem_c_type
                qual = self._restrict_qual(vk, root_counts)
                fields.append(f"  {ct}* {vname};\n")
                bparams.append(f"{ct}*{qual} {vname}")
                bcall_args.append(f"__a->{vname}")
            else:
                vt = self.var_types[vk]
                if vt in ("HVX_Vector", "HVX_VectorPair", "HVX_VectorPred"):
                    raise ValueError(
                        f"inline hmx_task cannot capture HVX register {vname!r} ({vt}); "
                        "pass VTCM buffers and scalars"
                    )
                fields.append(f"  {vt} {vname};\n")
                bparams.append(f"{vt} {vname}")
                bcall_args.append(f"__a->{vname}")

        prev_in_p = self._in_parallel
        self._in_parallel = False
        body_lines: list[str] = []
        self._emit_stmt(stmt.body, body_lines, indent=2)
        self._in_parallel = prev_in_p

        sig = ",\n    ".join(bparams) if bparams else "void"
        body_fn = f"static void {prefix}_body(\n    {sig}) {{\n" + "".join(body_lines) + "}\n"

        pad = " " * indent
        if fields:
            struct_def = (
                f"typedef struct {{\n{''.join(fields)}}} {prefix}_args_t;\n"
                f"_Static_assert(sizeof({prefix}_args_t) <= TIRX_HEXAGON_HMX_CUSTOM_ARG_BYTES,\n"
                '               "inline HMX task closure exceeds '
                'TIRX_HEXAGON_HMX_CUSTOM_ARG_BYTES");\n'
            )
            entry_fn = (
                f"static void {prefix}_entry(const void* __raw) {{\n"
                f"  const {prefix}_args_t* __a = (const {prefix}_args_t*)__raw;\n"
                f"  {prefix}_body({', '.join(bcall_args)});\n"
                "}\n"
            )
            self.mod.helper_defs.append(struct_def + "\n" + body_fn + "\n" + entry_fn)
            arg_var = self._fresh("hargs")
            inits = ", ".join(f".{self.var_names[vk]} = {self.var_names[vk]}" for vk in captured)
            out.append(f"{pad}{prefix}_args_t {arg_var} = {{{inits}}};\n")
            out.append(
                f"{pad}tirx_hexagon_hmx_push_fn({prefix}_entry, &{arg_var}, "
                f"(uint32_t)sizeof({arg_var}));\n"
            )
        else:
            entry_fn = (
                f"static void {prefix}_entry(const void* __raw) {{\n"
                "  (void)__raw;\n"
                f"  {prefix}_body();\n"
                "}\n"
            )
            self.mod.helper_defs.append(body_fn + "\n" + entry_fn)
            out.append(f"{pad}tirx_hexagon_hmx_push_fn({prefix}_entry, NULL, 0u);\n")

    def _emit_for(
        self, stmt: ir.For, out: list[str], indent: int, *, allow_outline: bool = True
    ) -> None:
        pad = " " * indent
        kind = int(stmt.kind)
        ann = stmt.annotations if stmt.annotations is not None else {}
        if allow_outline and ann.get(_hmx_ir.HMX_TASK_ATTR):
            self._emit_hmx_task(stmt, out, indent)
            return
        if (
            allow_outline
            and ann.get("codegen_c.outline")
            and (kind != int(ir.ForKind.PARALLEL) or self._in_parallel)
        ):
            if self._emit_outlined_for(stmt, out, indent):
                return
        if kind == int(ir.ForKind.PARALLEL):
            if not self._in_parallel:
                self._emit_bare_parallel_for(stmt, out, indent)
                return
            self._emit_parallel_for_slice(stmt, out, indent)
            return

        k = _key(stmt.var)
        vname = self._alloc_name(stmt.var)
        vt = _c_value_type(stmt.var.ty)
        self.var_names[k] = vname
        self.var_types[k] = vt

        begin_s = self._emit_expr(stmt.begin, out, indent)
        end_s = self._emit_expr(stmt.end, out, indent)
        step_c = _const_int(stmt.step)
        step_s = self._emit_expr(stmt.step, out, indent) if step_c is None else str(step_c)

        was_nonneg = k in self.nonneg_vars
        prev_div = self.var_div.get(k)
        if _is_nonneg(stmt.begin, self.nonneg_vars) and (step_c is None or step_c > 0):
            self.nonneg_vars.add(k)
        if step_c is not None and step_c != 0:
            loop_div = math.gcd(_expr_divisor(stmt.begin, self.var_div), abs(step_c))
            if loop_div != 1:
                self.var_div[k] = loop_div

        if ann.get("codegen.disable_software_pipelining"):
            # Qualcomm SDK Clang drops llvm.loop.pipeline.disable when combined
            # with interleave(disable) or vectorize(disable) on the same loop.
            if ann.get("tirx.disable_unroll"):
                out.append(f"{pad}#pragma clang loop pipeline(disable) unroll(disable)\n")
            else:
                out.append(f"{pad}#pragma clang loop pipeline(disable)\n")
                if ann.get("tirx.pragma_unroll") is not None:
                    pu = ann.get("tirx.pragma_unroll")
                    pu_c = _const_int(pu)
                    if isinstance(pu, bool) or pu_c == 1:
                        out.append(f"{pad}#pragma clang loop unroll(full)\n")
                    elif pu_c is not None and pu_c > 1:
                        out.append(f"{pad}#pragma clang loop unroll_count({pu_c})\n")
        else:
            if ann.get("tirx.disable_unroll"):
                out.append(f"{pad}#pragma clang loop unroll(disable)\n")
                out.append(f"{pad}#pragma clang loop interleave(disable)\n")
            elif ann.get("tirx.pragma_unroll") is not None:
                pu = ann.get("tirx.pragma_unroll")
                pu_c = _const_int(pu)
                if isinstance(pu, bool) or pu_c == 1:
                    out.append(f"{pad}#pragma clang loop unroll(full)\n")
                elif pu_c is not None and pu_c > 1:
                    out.append(f"{pad}#pragma clang loop unroll_count({pu_c})\n")
            out.append(f"{pad}#pragma clang loop vectorize(disable)\n")

        if step_c == 1:
            out.append(f"{pad}for ({vt} {vname} = {begin_s}; {vname} < {end_s}; ++{vname}) {{\n")
        elif step_c is not None and step_c < 0:
            out.append(
                f"{pad}for ({vt} {vname} = {begin_s}; {vname} > {end_s}; {vname} += {step_c}) {{\n"
            )
        else:
            out.append(
                f"{pad}for ({vt} {vname} = {begin_s}; {vname} < {end_s}; {vname} += {step_s}) {{\n"
            )
        self._emit_stmt(stmt.body, out, indent + 2)
        out.append(f"{pad}}}\n")
        if not was_nonneg:
            self.nonneg_vars.discard(k)
        if prev_div is None:
            self.var_div.pop(k, None)
        else:
            self.var_div[k] = prev_div

    def _emit_parallel_for_slice(self, stmt: ir.For, out: list[str], indent: int) -> None:
        pad = " " * indent
        k = _key(stmt.var)
        vname = self._alloc_name(stmt.var)
        vt = _c_value_type(stmt.var.ty)
        self.var_names[k] = vname
        self.var_types[k] = vt

        begin_s = self._emit_expr(stmt.begin, out, indent)
        end_s = self._emit_expr(stmt.end, out, indent)
        step_c = _const_int(stmt.step)
        nth = str(self._static_num_task) if self._static_num_task > 0 else "penv->num_task"
        ann = stmt.annotations if stmt.annotations is not None else {}
        stride_pat = bool(ann.get("parallel_stride_pattern"))

        pn = self._fresh("pn")
        pk = self._fresh("pk")

        out.append(f"{pad}{{\n")
        p2 = pad + "  "
        if step_c == 1:
            out.append(f"{p2}const int32_t {pn} = (int32_t)(({end_s}) - ({begin_s}));\n")
        else:
            step_s = self._emit_expr(stmt.step, out, indent + 2)
            out.append(
                f"{p2}const int32_t {pn} = (int32_t)((({end_s}) - ({begin_s}) + ({step_s}) - 1) "
                f"/ ({step_s}));\n"
            )
        if stride_pat:
            out.append(f"{p2}#pragma clang loop vectorize(disable)\n")
            out.append(f"{p2}for (int32_t {pk} = task_id; {pk} < {pn}; {pk} += ({nth})) {{\n")
        else:
            pchunk = self._fresh("pchunk")
            pstart = self._fresh("pstart")
            pstop = self._fresh("pstop")
            out.append(f"{p2}if ({pn} > 0) {{\n")
            p2 = p2 + "  "
            out.append(f"{p2}const int32_t {pchunk} = ({pn} + ({nth}) - 1) / ({nth});\n")
            out.append(f"{p2}const int32_t {pstart} = task_id * {pchunk};\n")
            out.append(f"{p2}int32_t {pstop} = {pstart} + {pchunk};\n")
            out.append(f"{p2}if ({pstop} > {pn}) {pstop} = {pn};\n")
            out.append(f"{p2}#pragma clang loop vectorize(disable)\n")
            out.append(f"{p2}for (int32_t {pk} = {pstart}; {pk} < {pstop}; ++{pk}) {{\n")
        if step_c == 1:
            if _const_int(stmt.begin) == 0:
                out.append(f"{p2}  const {vt} {vname} = ({vt}){pk};\n")
            else:
                out.append(f"{p2}  const {vt} {vname} = ({vt})(({begin_s}) + {pk});\n")
        else:
            step_s = self._emit_expr(stmt.step, out, indent + 6)
            out.append(f"{p2}  const {vt} {vname} = ({vt})(({begin_s}) + {pk} * ({step_s}));\n")

        was_nonneg = k in self.nonneg_vars
        if _is_nonneg(stmt.begin, self.nonneg_vars) and (step_c is None or step_c > 0):
            self.nonneg_vars.add(k)
        self._emit_stmt(stmt.body, out, len(p2) + 2)
        if not was_nonneg:
            self.nonneg_vars.discard(k)
        out.append(f"{p2}}}\n")
        if not stride_pat:
            out.append(f"{pad}  }}\n")
        out.append(f"{pad}}}\n")

    def _collect_captured_vars(self, body_stmt) -> list[int]:
        """Return ordered keys of outer variables referenced inside ``body_stmt``."""
        inner_defs: set[int] = set()
        captured: list[int] = []
        seen_names: set[str] = set()

        def on_stmt(s):
            if isinstance(s, ir.Bind):
                inner_defs.add(_key(s.var))
            elif isinstance(s, ir.For):
                inner_defs.add(_key(s.var))
            elif isinstance(s, ir.RegionStmt):
                for bp in s.body_params:
                    inner_defs.add(_key(bp))
                for rv in s.result_vars:
                    inner_defs.add(_key(rv))

        def on_expr(e):
            if isinstance(e, prim.Let):
                inner_defs.add(_key(e.var))
            elif isinstance(e, ir.Var):
                vk = _key(e)
                cname = self.var_names.get(vk)
                if cname is not None and vk not in inner_defs and cname not in seen_names:
                    seen_names.add(cname)
                    captured.append(vk)

        _walk_stmt(body_stmt, on_stmt, on_expr)
        return captured

    def _emit_parallel_launch(self, stmt: ir.RegionStmt, out: list[str], indent: int) -> None:
        num_task = 0
        if stmt.attrs is not None:
            raw_nt = stmt.attrs.get("tirx.parallel_num_task")
            if raw_nt is not None:
                num_task = int(raw_nt.value if isinstance(raw_nt, ir.IntImm) else raw_nt)
        rk = _key(stmt)
        worker_allocs, worker_vtcm_bytes = self.worker_vtcm.get(rk, ({}, 0))
        self._outline_parallel(stmt.body, num_task, worker_allocs, worker_vtcm_bytes, out, indent)

    def _emit_bare_parallel_for(self, stmt: ir.For, out: list[str], indent: int) -> None:
        self._outline_parallel(stmt, 0, {}, 0, out, indent)

    def _outline_parallel(
        self,
        body_stmt,
        num_task: int,
        worker_allocs: dict[int, _VtcmAlloc],
        worker_vtcm_bytes: int,
        out: list[str],
        indent: int,
    ) -> None:
        pad = " " * indent
        pidx = self._parallel_idx
        self._parallel_idx += 1
        prefix = f"__tirx_{self.export_name}_p{pidx}"
        captured = self._collect_captured_vars(body_stmt)

        # Register per-worker VTCM tensors so they become __restrict__ params of the worker body.
        worker_infos = [self._register_vtcm_tensor(a) for a in worker_allocs.values()]

        # Closure struct.
        fields = []
        for vk in captured:
            fields.append(f"  {self.var_types[vk]} {self.var_names[vk]};\n")
        if not fields:
            fields.append("  int dummy;\n")
        struct_def = f"typedef struct {{\n{''.join(fields)}}} {prefix}_args_t;\n"

        # Worker body with __restrict__ pointer parameters for exact clang alias analysis.
        wparams = ["int32_t task_id", "TVMParallelGroupEnv* penv"]
        wcall_args = ["task_id", "penv"]
        root_counts = self._alias_root_counts(captured)
        for vk in captured:
            vname = self.var_names[vk]
            if vk in self.tensors:
                ct = self.tensors[vk].elem_c_type
                qual = self._restrict_qual(vk, root_counts)
                wparams.append(f"{ct}*{qual} {vname}")
            else:
                wparams.append(f"{self.var_types[vk]} {vname}")
            wcall_args.append(f"__a->{vname}")
        for info in worker_infos:
            wparams.append(f"{info.elem_c_type}* __restrict__ {info.c_name}")
            wcall_args.append(info.c_name)

        prev_in_p = self._in_parallel
        prev_nt = self._static_num_task
        self._in_parallel = True
        self._static_num_task = num_task
        wbody_lines: list[str] = []
        self._emit_stmt(body_stmt, wbody_lines, indent=2)
        self._in_parallel = prev_in_p
        self._static_num_task = prev_nt

        body_fn = (
            f"static int {prefix}_body(\n    "
            + ",\n    ".join(wparams)
            + ") {\n"
            + "  (void)task_id;\n"
            + "  (void)penv;\n"
            + "".join(wbody_lines)
            + "  return 0;\n"
            + "}\n"
        )

        # Trampoline matching FTVMParallelLambda.
        tramp: list[str] = [
            f"static int {prefix}_worker(int task_id, TVMParallelGroupEnv* penv, void* cdata) {{\n",
            f"  const {prefix}_args_t* __a = (const {prefix}_args_t*)cdata;\n",
            "  (void)__a;\n",
        ]
        if worker_vtcm_bytes > 0:
            max_align = max((a.align for a in worker_allocs.values()), default=128)
            worker_off = (self.shared_vtcm_bytes + max_align - 1) // max_align * max_align
            worker_stride = (worker_vtcm_bytes + max_align - 1) // max_align * max_align
            tramp.append(
                f"  uint8_t* __wvtcm = (uint8_t*)tirx_hexagon_vtcm_worker("
                f"{worker_off}u, {worker_stride}u, task_id, penv);\n"
            )
            for info in worker_infos:
                alloc = worker_allocs[_key(info.var)]
                tramp.append(
                    f"  {info.elem_c_type}* {info.c_name} = "
                    f"({info.elem_c_type}*)(__wvtcm + {alloc.offset}u);\n"
                )
        tramp.append(f"  return {prefix}_body(" + ", ".join(wcall_args) + ");\n")
        tramp.append("}\n")

        self.mod.helper_defs.append(struct_def + "\n" + body_fn + "\n" + "".join(tramp))

        # Launch call in outer function.
        arg_var = self._fresh("pargs")
        if captured:
            inits = ", ".join(f".{self.var_names[vk]} = {self.var_names[vk]}" for vk in captured)
            out.append(f"{pad}{prefix}_args_t {arg_var} = {{{inits}}};\n")
        else:
            out.append(f"{pad}{prefix}_args_t {arg_var} = {{0}};\n")
        out.append(
            f"{pad}if (TVMBackendParallelLaunch({prefix}_worker, &{arg_var}, {num_task}) != 0) "
            "return -1;\n"
        )

    def _flat_elem_index(self, info: _TensorInfo, indices, out: list[str], indent: int):
        """Return ``(elem_index_expr, c_str, lanes)`` for ``info[indices]``."""
        if len(indices) != len(info.shape):
            raise ValueError(
                f"tensor {info.c_name} has rank {len(info.shape)}, got {len(indices)} indices"
            )
        lanes = 1
        elem_expr = None
        for axis, (idx, stride) in enumerate(zip(indices, info.strides)):
            if isinstance(idx, prim.Ramp):
                if axis != len(indices) - 1 or _const_int(idx.stride) != 1:
                    raise ValueError(f"unsupported non-contiguous Ramp index on {info.c_name}")
                lanes = int(_const_int(idx.lanes))
                term = idx.base
            else:
                term = idx
            if _const_int(stride) != 1:
                term = term * stride
            elem_expr = term if elem_expr is None else (elem_expr + term)
        if elem_expr is None:
            elem_expr = ir.IntImm("int32", 0)
        return elem_expr, self._emit_expr(elem_expr, out, indent), lanes

    def _emit_store(self, stmt: ir.TensorStore, out: list[str], indent: int) -> None:
        pad = " " * indent
        info = self.tensors[_key(stmt.dest)]
        elem_expr, elem_s, lanes = self._flat_elem_index(info, stmt.indices, out, indent)
        val_s = self._emit_expr(stmt.value, out, indent)
        if lanes == 1:
            out.append(f"{pad}{info.c_name}[{elem_s}] = ({info.elem_c_type})({val_s});\n")
            return
        if lanes * info.elem_bytes != 128:
            raise ValueError(
                f"unsupported vector store width {lanes * info.elem_bytes} B on {info.c_name}"
            )
        if info.local_vec_names is not None:
            c = _const_int(elem_expr)
            assert c is not None
            out.append(f"{pad}{info.local_vec_names[c // lanes]} = {val_s};\n")
            return
        if info.local_vecs is not None:
            vec_idx = self._vec_index_str(elem_expr, lanes, out, indent)
            out.append(f"{pad}{info.c_name}[{vec_idx}] = {val_s};\n")
            return
        aligned = self._is_128b_aligned(info, elem_expr)
        ptr_ty = "tirx_hvx_vec_t*" if aligned else "tirx_hvx_uvec_t*"
        off_s = f"(size_t)({elem_s}) * {info.elem_bytes}u"
        out.append(f"{pad}*({ptr_ty})((uint8_t*){info.c_name} + {off_s}) = {val_s};\n")

    def _vec_index_str(self, elem_expr, lanes: int, out: list[str], indent: int) -> str:
        c = _const_int(elem_expr)
        if c is not None:
            return str(c // lanes)
        elem_s = self._emit_expr(elem_expr, out, indent)
        return f"((uint32_t)({elem_s}) / {lanes}u)"

    def _is_128b_aligned(self, info: _TensorInfo, elem_expr) -> bool:
        if info.align % 128 != 0:
            return False
        div = _expr_divisor(elem_expr, self.var_div)
        return (div * info.elem_bytes) % 128 == 0

    def _emit_evaluate(self, stmt: ir.Evaluate, out: list[str], indent: int) -> None:
        pad = " " * indent
        v = stmt.value
        if isinstance(v, ir.Call) and isinstance(v.op, ir.Op):
            name = v.op.name
            if name == "tirx.cpu_parallel_barrier":
                out.append(f"{pad}TVMBackendParallelBarrier(task_id, penv);\n")
                return
            if name == "tirx.hexagon.dma_push":
                args = [self._emit_expr(a, out, indent) for a in v.args]
                out.append(
                    f"{pad}tirx_hexagon_dma_push((void*)({args[0]}), (const void*)({args[1]}), "
                    f"(uint32_t)({args[2]}), (uint32_t)({args[3]}), "
                    f"(uint32_t)({args[4]}), (uint32_t)({args[5]}));\n"
                )
                return
            if name == "tirx.hexagon.dma_pop":
                out.append(f"{pad}tirx_hexagon_dma_pop();\n")
                return
            if name == "tirx.hexagon.dma_flush":
                out.append(f"{pad}tirx_hexagon_dma_flush();\n")
                return
            if name == "tirx.hexagon.dma_wait":
                n = self._emit_expr(v.args[0], out, indent)
                out.append(f"{pad}tirx_hexagon_dma_wait((uint32_t)({n}));\n")
                return
            if name == "tirx.hexagon.hmx_push":
                args = [self._emit_expr(a, out, indent) for a in v.args]
                out.append(
                    f"{pad}tirx_hexagon_hmx_push((void*)({args[0]}), (const void*)({args[1]}), "
                    f"(const void*)({args[2]}), (const void*)({args[3]}), "
                    f"(uint32_t)({args[4]}), (uint32_t)({args[5]}), (uint32_t)({args[6]}));\n"
                )
                return
            if name == "tirx.hexagon.hmx_push_masked":
                args = [self._emit_expr(a, out, indent) for a in v.args]
                out.append(
                    f"{pad}tirx_hexagon_hmx_push_masked((void*)({args[0]}), "
                    f"(const void*)({args[1]}), (const void*)({args[2]}), "
                    f"(const void*)({args[3]}), (uint32_t)({args[4]}), (uint32_t)({args[5]}), "
                    f"(uint32_t)({args[6]}), (const uint64_t*)({args[7]}), "
                    f"(uint32_t)({args[8]}));\n"
                )
                return
            if name == "tirx.hexagon.hmx_push_acc":
                args = [self._emit_expr(a, out, indent) for a in v.args]
                out.append(
                    f"{pad}tirx_hexagon_hmx_push_acc((void*)({args[0]}), "
                    f"(const void*)({args[1]}), (const void*)({args[2]}), "
                    f"(const void*)({args[3]}), (const void*)({args[4]}), "
                    f"(uint32_t)({args[5]}), (uint32_t)({args[6]}), (uint32_t)({args[7]}));\n"
                )
                return
            if name == "tirx.hexagon.hmx_push_acc_masked":
                args = [self._emit_expr(a, out, indent) for a in v.args]
                out.append(
                    f"{pad}tirx_hexagon_hmx_push_acc_masked((void*)({args[0]}), "
                    f"(const void*)({args[1]}), (const void*)({args[2]}), "
                    f"(const void*)({args[3]}), (const void*)({args[4]}), "
                    f"(uint32_t)({args[5]}), (uint32_t)({args[6]}), (uint32_t)({args[7]}), "
                    f"(const uint64_t*)({args[8]}));\n"
                )
                return
            if name == "tirx.hexagon.hmx_push_w8a8":
                args = [self._emit_expr(a, out, indent) for a in v.args]
                out.append(
                    f"{pad}tirx_hexagon_hmx_push_w8a8((void*)({args[0]}), "
                    f"(const void*)({args[1]}), (const void*)({args[2]}), "
                    f"(const void*)({args[3]}), (uint32_t)({args[4]}), "
                    f"(uint32_t)({args[5]}), (uint32_t)({args[6]}));\n"
                )
                return
            if name == "tirx.hexagon.hmx_pop":
                out.append(f"{pad}tirx_hexagon_hmx_pop();\n")
                return
            if (
                name == "tirx.call_extern"
                and v.args
                and isinstance(v.args[0], ir.StringImm)
                and _hmx_ir.is_inline_hmx_op(str(v.args[0].value))
            ):
                self._emit_inline_hmx_call(str(v.args[0].value), v.args[1:], out, indent)
                return
            if (
                name == "tirx.call_extern"
                and v.args
                and isinstance(v.args[0], ir.StringImm)
                and str(v.args[0].value) == _lite_entry.INLINE_ASM_STMT
            ):
                self._emit_inline_asm_stmt(v.args[1:], out, indent)
                return
            if (
                name in ("tirx.call_extern", "tirx.call_pure_extern")
                and _parse_dtype(v.ty)[0] == "void"
            ):
                expr_s = self._emit_expr(v, out, indent)
                out.append(f"{pad}{expr_s};\n")
                return
            if name == "tirx.hexagon.scatter_release":
                addr = self._emit_expr(v.args[0], out, indent)
                out.append(f"{pad}tirx_hexagon_scatter_release((void*)({addr}));\n")
                return
            if name in ("prim.assume", "tirx.assume_always"):
                cond = self._emit_expr(v.args[0], out, indent)
                out.append(f"{pad}__builtin_assume({cond});\n")
                return
            if name in _TABLE_BY_OP:
                entry = _TABLE_BY_OP[name]
                call_s = self._emit_table_call(entry, v, out, indent)
                if entry.ret == "":
                    out.append(f"{pad}{call_s};\n")
                else:
                    out.append(f"{pad}(void)({call_s});\n")
                return
        if isinstance(v, ir.IntImm):
            return
        expr_s = self._emit_expr(v, out, indent)
        out.append(f"{pad}(void)({expr_s});\n")

    def _emit_inline_hmx_call(self, op_name: str, raw_args, out: list[str], indent: int) -> None:
        self.mod.uses_inline_hmx = True
        pad = " " * indent
        args = [self._emit_expr(a, out, indent) for a in raw_args]
        if op_name == _hmx_ir.HMX_OP_BIAS_HF:
            out.append(f"{pad}tirx_hmx_bias_hf((const void*)({args[0]}));\n")
        elif op_name == _hmx_ir.HMX_OP_CLEAR_HF:
            out.append(f"{pad}tirx_hmx_clear_hf();\n")
        elif op_name == _hmx_ir.HMX_OP_DOT_HF:
            out.append(
                f"{pad}tirx_hmx_dot_hf((const void*)({args[0]}), (const void*)({args[1]}), "
                f"(uint32_t)({args[2]}));\n"
            )
        elif op_name == _hmx_ir.HMX_OP_STORE_HF:
            out.append(f"{pad}tirx_hmx_store_hf((void*)({args[0]}), (uint32_t)({args[1]}));\n")
        elif op_name == _hmx_ir.HMX_OP_BIAS_I8:
            out.append(f"{pad}tirx_hmx_bias_i8((const void*)({args[0]}), (uint32_t)({args[1]}));\n")
        elif op_name == _hmx_ir.HMX_OP_CLEAR_I8:
            out.append(f"{pad}tirx_hmx_clear_i8();\n")
        elif op_name == _hmx_ir.HMX_OP_DOT_W8A8_64C:
            out.append(
                f"{pad}tirx_hmx_dot_w8a8_64c((const void*)({args[0]}), (const void*)({args[1]}), "
                f"(uint32_t)({args[2]}));\n"
            )
        elif op_name == _hmx_ir.HMX_OP_DOT_W8A8_32C:
            out.append(
                f"{pad}tirx_hmx_dot_w8a8_32c((const void*)({args[0]}), (const void*)({args[1]}), "
                f"(uint32_t)({args[2]}));\n"
            )
        elif op_name == _hmx_ir.HMX_OP_CVT_STORE_U8:
            out.append(f"{pad}tirx_hmx_cvt_store_u8((void*)({args[0]}), (uint32_t)({args[1]}));\n")
        else:
            raise ValueError(f"unsupported inline HMX op {op_name!r}")

    def _emit_inline_asm_stmt(self, raw_args, out: list[str], indent: int) -> None:
        pad = " " * indent
        template = str(raw_args[0].value)
        clobbers_raw = str(raw_args[1].value)
        volatile = bool(_const_int(raw_args[2]))
        pairs = raw_args[3:]
        if len(pairs) % 2 != 0:
            raise ValueError("inline_asm expects (constraint, expr) pairs")
        in_ops: list[str] = []
        for idx in range(0, len(pairs), 2):
            c_str = str(pairs[idx].value)
            val_s = self._emit_expr(pairs[idx + 1], out, indent)
            in_ops.append(f"{_c_string_literal(c_str)}({val_s})")
        clob_list = [c.strip() for c in clobbers_raw.split(",") if c.strip()]
        vol = " __volatile__" if volatile else ""
        tmpl_s = _c_string_literal(template)
        if clob_list:
            clob_s = ", ".join(_c_string_literal(c) for c in clob_list)
            out.append(f"{pad}__asm__{vol}({tmpl_s} : : {', '.join(in_ops)} : {clob_s});\n")
        elif in_ops:
            out.append(f"{pad}__asm__{vol}({tmpl_s} : : {', '.join(in_ops)});\n")
        else:
            out.append(f"{pad}__asm__{vol}({tmpl_s});\n")

    def _emit_inline_asm_expr(self, call: ir.Call, out: list[str], indent: int) -> str:
        pad = " " * indent
        raw_args = call.args[1:]
        template = str(raw_args[0].value)
        out_c = str(raw_args[1].value)
        clobbers_raw = str(raw_args[2].value)
        volatile = bool(_const_int(raw_args[3]))
        pairs = raw_args[4:]
        if len(pairs) % 2 != 0:
            raise ValueError("inline_asm_expr expects (constraint, expr) pairs")
        in_ops: list[str] = []
        for idx in range(0, len(pairs), 2):
            c_str = str(pairs[idx].value)
            val_s = self._emit_expr(pairs[idx + 1], out, indent)
            in_ops.append(f"{_c_string_literal(c_str)}({val_s})")
        clob_list = [c.strip() for c in clobbers_raw.split(",") if c.strip()]
        tmp = self._fresh("asm")
        ct = _c_value_type(call.ty)
        vol = " __volatile__" if volatile else ""
        tmpl_s = _c_string_literal(template)
        out_op = f"{_c_string_literal(out_c)}({tmp})"
        out.append(f"{pad}{ct} {tmp};\n")
        if clob_list:
            clob_s = ", ".join(_c_string_literal(c) for c in clob_list)
            out.append(
                f"{pad}__asm__{vol}({tmpl_s} : {out_op} : {', '.join(in_ops)} : {clob_s});\n"
            )
        elif in_ops:
            out.append(f"{pad}__asm__{vol}({tmpl_s} : {out_op} : {', '.join(in_ops)});\n")
        else:
            out.append(f"{pad}__asm__{vol}({tmpl_s} : {out_op});\n")
        return tmp

    # -- Expressions --------------------------------------------------------

    def _emit_expr(self, expr, out: list[str], indent: int) -> str:
        if isinstance(expr, bool):
            return "true" if expr else "false"
        if isinstance(expr, int):
            return _format_int_imm(expr, "int32")
        if isinstance(expr, float):
            return _format_float_imm(expr, "float32")
        if isinstance(expr, ir.IntImm):
            base, _ = _parse_dtype(expr.ty)
            return _format_int_imm(int(expr.value), base)
        if isinstance(expr, ir.FloatImm):
            base, _ = _parse_dtype(expr.ty)
            return _format_float_imm(float(expr.value), base)
        if isinstance(expr, ir.Var):
            vk = _key(expr)
            if vk in self.inline_consts:
                return self.inline_consts[vk]
            return self.var_names[vk]
        if isinstance(expr, ir.TensorLoad):
            return self._emit_load(expr, out, indent)
        if isinstance(expr, prim.Cast):
            return self._emit_cast(expr, out, indent)
        if isinstance(expr, prim.Not):
            return f"(!({self._emit_expr(expr.a, out, indent)}))"
        if isinstance(expr, prim.BitwiseNot):
            return f"(~({self._emit_expr(expr.a, out, indent)}))"
        if isinstance(expr, prim.Select):
            c = self._emit_expr(expr.condition, out, indent)
            t = self._emit_expr(expr.true_value, out, indent)
            f = self._emit_expr(expr.false_value, out, indent)
            return f"(({c}) ? ({t}) : ({f}))"
        if isinstance(expr, prim.Min):
            a = self._emit_expr(expr.a, out, indent)
            b = self._emit_expr(expr.b, out, indent)
            ta, tb = self._fresh("min_a"), self._fresh("min_b")
            ct = _c_value_type(expr.ty)
            pad = " " * indent
            out.append(f"{pad}const {ct} {ta} = {a}, {tb} = {b};\n")
            return f"(({ta} < {tb}) ? {ta} : {tb})"
        if isinstance(expr, prim.Max):
            a = self._emit_expr(expr.a, out, indent)
            b = self._emit_expr(expr.b, out, indent)
            ta, tb = self._fresh("max_a"), self._fresh("max_b")
            ct = _c_value_type(expr.ty)
            pad = " " * indent
            out.append(f"{pad}const {ct} {ta} = {a}, {tb} = {b};\n")
            return f"(({ta} > {tb}) ? {ta} : {tb})"
        if isinstance(expr, (prim.FloorDiv, prim.FloorMod)):
            return self._emit_floordivmod(expr, out, indent)
        bin_op = _BINARY_OPS.get(type(expr))
        if bin_op is not None:
            a = self._emit_expr(expr.a, out, indent)
            b = self._emit_expr(expr.b, out, indent)
            return f"(({a}) {bin_op} ({b}))"
        if isinstance(expr, prim.Shuffle):
            return self._emit_shuffle(expr)
        if isinstance(expr, prim.Broadcast):
            return self._emit_broadcast(expr, out, indent)
        if isinstance(expr, prim.Ramp):
            return self._emit_ramp_vec(expr, out, indent)
        if isinstance(expr, prim.Let):
            lk = _key(expr.var)
            if isinstance(expr.value, prim.Shuffle):
                self.inline_consts[lk] = self._emit_shuffle(expr.value)
                return self._emit_expr(expr.body, out, indent)
            if isinstance(expr.value, ir.Var) and _key(expr.value) in self.inline_consts:
                self.inline_consts[lk] = self.inline_consts[_key(expr.value)]
                return self._emit_expr(expr.body, out, indent)
            pad = " " * indent
            lname = self._alloc_name(expr.var)
            lct = _c_value_type(expr.var.ty)
            self.var_names[lk] = lname
            self.var_types[lk] = lct
            val_s = self._emit_expr(expr.value, out, indent)
            out.append(f"{pad}const {lct} {lname} = {val_s};\n")
            return self._emit_expr(expr.body, out, indent)
        if isinstance(expr, ir.Call):
            return self._emit_call(expr, out, indent)
        raise ValueError(f"unsupported TIRx expression {type(expr).__name__}")

    def _emit_load(self, expr: ir.TensorLoad, out: list[str], indent: int) -> str:
        info = self.tensors[_key(expr.source)]
        elem_expr, elem_s, lanes = self._flat_elem_index(info, expr.indices, out, indent)
        if lanes == 1:
            return f"{info.c_name}[{elem_s}]"
        if lanes * info.elem_bytes != 128:
            raise ValueError(
                f"unsupported vector load width {lanes * info.elem_bytes} B on {info.c_name}"
            )
        if info.local_vec_names is not None:
            c = _const_int(elem_expr)
            assert c is not None
            return info.local_vec_names[c // lanes]
        if info.local_vecs is not None:
            vec_idx = self._vec_index_str(elem_expr, lanes, out, indent)
            return f"{info.c_name}[{vec_idx}]"
        aligned = self._is_128b_aligned(info, elem_expr)
        ptr_ty = "const tirx_hvx_vec_t*" if aligned else "const tirx_hvx_uvec_t*"
        off_s = f"(size_t)({elem_s}) * {info.elem_bytes}u"
        return f"(*({ptr_ty})((const uint8_t*){info.c_name} + {off_s}))"

    def _emit_cast(self, expr: prim.Cast, out: list[str], indent: int) -> str:
        val_s = self._emit_expr(expr.value, out, indent)
        dst_base, _ = _parse_dtype(expr.ty)
        src_base, _ = _parse_dtype(expr.value.ty)
        if dst_base != src_base and (
            dst_base in ("float16", "bfloat16") or src_base in ("float16", "bfloat16")
        ):
            raise ValueError(f"unsupported scalar cast between {src_base!r} and {dst_base!r}")
        dst_ct = _c_value_type(expr.ty)
        src_ct = _c_value_type(expr.value.ty)
        if dst_ct == src_ct:
            return val_s
        return f"(({dst_ct})({val_s}))"

    def _emit_floordivmod(self, expr, out: list[str], indent: int) -> str:
        a = self._emit_expr(expr.a, out, indent)
        b = self._emit_expr(expr.b, out, indent)
        base, _ = _parse_dtype(expr.ty)
        is_div = isinstance(expr, prim.FloorDiv)
        cb = _const_int(expr.b)
        if base.startswith("uint") or (
            cb is not None and cb > 0 and _is_nonneg(expr.a, self.nonneg_vars)
        ):
            op = "/" if is_div else "%"
            return f"(({a}) {op} ({b}))"
        if base == "int64":
            fn = "tirx_floordiv_i64" if is_div else "tirx_floormod_i64"
            return f"{fn}((int64_t)({a}), (int64_t)({b}))"
        fn = "tirx_floordiv_i32" if is_div else "tirx_floormod_i32"
        return f"{fn}((int32_t)({a}), (int32_t)({b}))"

    def _emit_shuffle(self, expr: prim.Shuffle) -> str:
        base, lanes = _parse_dtype(expr.ty)
        if _ELEM_BYTES.get(base, 0) * lanes != 128:
            raise ValueError(f"unsupported Shuffle vector type {base}x{lanes}")
        scalars = []
        for v in expr.vectors:
            if isinstance(v, ir.IntImm):
                scalars.append(int(v.value))
            elif isinstance(v, ir.FloatImm):
                scalars.append(float(v.value))
            else:
                raise ValueError(f"non-constant Shuffle operand {type(v).__name__}")
        raw = b"".join(_pack_scalar(scalars[int(i.value)], base) for i in expr.indices)
        cname = self.mod.intern_const_vec(raw)
        return f"(*(const tirx_hvx_vec_t*){cname})"

    def _emit_broadcast(self, expr: prim.Broadcast, out: list[str], indent: int) -> str:
        base, lanes = _parse_dtype(expr.ty)
        eb = _ELEM_BYTES.get(base, 0)
        if eb * lanes != 128:
            raise ValueError(f"unsupported Broadcast type {base}x{lanes}")
        val_s = self._emit_expr(expr.value, out, indent)
        if eb == 4:
            if base == "float32":
                return f"Q6_V_vsplat_R(tirx_f32_to_i32({val_s}))"
            return f"Q6_V_vsplat_R((int32_t)({val_s}))"
        if eb == 2:
            return f"Q6_Vh_vsplat_R((int32_t)({val_s}))"
        if eb == 1:
            return f"Q6_Vb_vsplat_R((int32_t)({val_s}))"
        raise ValueError(f"unsupported Broadcast element size {eb}")

    def _emit_ramp_vec(self, expr: prim.Ramp, out: list[str], indent: int) -> str:
        base, lanes = _parse_dtype(expr.ty)
        stride_c = _const_int(expr.stride)
        if base not in ("int32", "uint32") or lanes != 32 or stride_c is None:
            raise ValueError(f"unsupported standalone Ramp {expr}")
        raw = b"".join(struct.pack("<i", i * stride_c) for i in range(32))
        cname = self.mod.intern_const_vec(raw)
        base_s = self._emit_expr(expr.base, out, indent)
        return (
            f"Q6_Vw_vadd_VwVw(Q6_V_vsplat_R((int32_t)({base_s})), "
            f"(*(const tirx_hvx_vec_t*){cname}))"
        )

    def _emit_call(self, call: ir.Call, out: list[str], indent: int) -> str:
        name = call.op.name if isinstance(call.op, ir.Op) else str(call.op)
        if name == "tirx.address_of":
            (arg,) = call.args
            if not isinstance(arg, ir.TensorLoad):
                raise ValueError(f"unsupported address_of operand {type(arg).__name__}")
            info = self.tensors[_key(arg.source)]
            _, elem_s, _ = self._flat_elem_index(info, arg.indices, out, indent)
            return f"((void*)((uint8_t*){info.c_name} + (size_t)({elem_s}) * {info.elem_bytes}u))"
        if name == "tirx.tensor_data_ptr":
            (arg,) = call.args
            return f"((void*)({self._emit_expr(arg, out, indent)}))"
        if name == "tirx.ptr_byte_offset":
            base_s = self._emit_expr(call.args[0], out, indent)
            off_s = self._emit_expr(call.args[1], out, indent)
            return f"((void*)((uint8_t*)({base_s}) + (size_t)({off_s})))"
        if name == "tirx.reinterpret":
            return self._emit_reinterpret(call, out, indent)
        if name == "prim.if_then_else":
            c = self._emit_expr(call.args[0], out, indent)
            t_stmts: list[str] = []
            f_stmts: list[str] = []
            t = self._emit_expr(call.args[1], t_stmts, indent + 2)
            f = self._emit_expr(call.args[2], f_stmts, indent + 2)
            if not t_stmts and not f_stmts:
                return f"(({c}) ? ({t}) : ({f}))"
            tmp = self._fresh("ite")
            ct = _c_value_type(call.ty)
            pad = " " * indent
            out.append(f"{pad}{ct} {tmp};\n")
            out.append(f"{pad}if ({c}) {{\n")
            out.extend(t_stmts)
            out.append(f"{pad}  {tmp} = {t};\n")
            out.append(f"{pad}}} else {{\n")
            out.extend(f_stmts)
            out.append(f"{pad}  {tmp} = {f};\n")
            out.append(f"{pad}}}\n")
            return tmp
        if name == "prim.likely":
            return f"__builtin_expect((long)({self._emit_expr(call.args[0], out, indent)}), 1)"
        if name in _TABLE_BY_OP:
            return self._emit_table_call(_TABLE_BY_OP[name], call, out, indent)
        if name in _MATH_F32:
            base, _ = _parse_dtype(call.ty)
            fn = _MATH_F64[name] if base == "float64" else _MATH_F32[name]
            return f"{fn}({self._emit_expr(call.args[0], out, indent)})"
        if name == "prim.pow":
            base, _ = _parse_dtype(call.ty)
            fn = "pow" if base == "float64" else "powf"
            a = self._emit_expr(call.args[0], out, indent)
            b = self._emit_expr(call.args[1], out, indent)
            return f"{fn}({a}, {b})"
        if name == "prim.fma":
            base, _ = _parse_dtype(call.ty)
            fn = "fma" if base == "float64" else "fmaf"
            a = self._emit_expr(call.args[0], out, indent)
            b = self._emit_expr(call.args[1], out, indent)
            c = self._emit_expr(call.args[2], out, indent)
            return f"{fn}({a}, {b}, {c})"
        if name == "prim.fmod":
            base, _ = _parse_dtype(call.ty)
            fn = "fmod" if base == "float64" else "fmodf"
            a = self._emit_expr(call.args[0], out, indent)
            b = self._emit_expr(call.args[1], out, indent)
            return f"{fn}({a}, {b})"
        if name == "prim.copysign":
            base, _ = _parse_dtype(call.ty)
            fn = "copysign" if base == "float64" else "copysignf"
            a = self._emit_expr(call.args[0], out, indent)
            b = self._emit_expr(call.args[1], out, indent)
            return f"{fn}({a}, {b})"
        if name == "prim.rsqrt":
            base, _ = _parse_dtype(call.ty)
            x = self._emit_expr(call.args[0], out, indent)
            return f"(1.0 / sqrt({x}))" if base == "float64" else f"(1.0f / sqrtf({x}))"
        if name in ("prim.isnan", "prim.isinf", "prim.isfinite"):
            fn = name.split(".", 1)[1]
            return f"((bool){fn}({self._emit_expr(call.args[0], out, indent)}))"
        if name == "prim.clz":
            base, _ = _parse_dtype(call.args[0].ty)
            x = self._emit_expr(call.args[0], out, indent)
            if base.endswith("64"):
                return f"__builtin_clzll((uint64_t)({x}))"
            return f"__builtin_clz((uint32_t)({x}))"
        if name == "prim.popcount":
            base, _ = _parse_dtype(call.args[0].ty)
            x = self._emit_expr(call.args[0], out, indent)
            if base.endswith("64"):
                return f"__builtin_popcountll((uint64_t)({x}))"
            return f"__builtin_popcount((uint32_t)({x}))"
        if name in ("tirx.call_extern", "tirx.call_pure_extern"):
            fn_name = str(call.args[0].value)
            if fn_name == _lite_entry.INLINE_ASM_EXPR:
                return self._emit_inline_asm_expr(call, out, indent)
            c_args = ", ".join(self._emit_expr(a, out, indent) for a in call.args[1:])
            return f"{fn_name}({c_args})"
        raise ValueError(f"unsupported call op {name!r} in Hexagon C codegen")

    def _emit_reinterpret(self, call: ir.Call, out: list[str], indent: int) -> str:
        arg = call.args[0]
        arg_s = self._emit_expr(arg, out, indent)
        dst_ct = _c_value_type(call.ty)
        src_ct = _c_value_type(arg.ty)
        if dst_ct == src_ct:
            return arg_s
        if _is_ptr_type(arg.ty) and dst_ct in ("int32_t", "uint32_t", "int64_t", "uint64_t"):
            return f"(({dst_ct})(uintptr_t)({arg_s}))"
        if src_ct == "float" and dst_ct == "int32_t":
            return f"tirx_f32_to_i32({arg_s})"
        if src_ct == "float" and dst_ct == "uint32_t":
            return f"((uint32_t)tirx_f32_to_i32({arg_s}))"
        if src_ct in ("int32_t", "uint32_t") and dst_ct == "float":
            return f"tirx_i32_to_f32((int32_t)({arg_s}))"
        if src_ct == "double" and dst_ct == "int64_t":
            return f"tirx_f64_to_i64({arg_s})"
        if src_ct == "double" and dst_ct == "uint64_t":
            return f"((uint64_t)tirx_f64_to_i64({arg_s}))"
        if src_ct in ("int64_t", "uint64_t") and dst_ct == "double":
            return f"tirx_i64_to_f64((int64_t)({arg_s}))"
        if (
            (src_ct in ("int32_t", "uint32_t") and dst_ct in ("int32_t", "uint32_t"))
            or (src_ct in ("int16_t", "uint16_t") and dst_ct in ("int16_t", "uint16_t"))
            or (src_ct in ("int8_t", "uint8_t") and dst_ct in ("int8_t", "uint8_t"))
            or (src_ct in ("int64_t", "uint64_t") and dst_ct in ("int64_t", "uint64_t"))
        ):
            return f"(({dst_ct})({arg_s}))"
        raise ValueError(
            f"unsupported reinterpret from {arg.ty} ({src_ct}) to {call.ty} ({dst_ct})"
        )

    def _emit_table_call(
        self, entry: hvx_table.Instruction, call: ir.Call, out: list[str], indent: int
    ) -> str:
        c_args: list[str] = []
        for operand, arg in zip(entry.operands, call.args):
            arg_s = self._emit_expr(arg, out, indent)
            if operand.llvm == "ptr":
                ptr_cast = "HVX_Vector*" if entry.namespace == "hvx" else "void*"
                c_args.append(f"({ptr_cast})({arg_s})")
            elif operand.llvm == "i32":
                c = _const_int(arg)
                c_args.append(str(c) if (operand.imm and c is not None) else f"(int32_t)({arg_s})")
            elif operand.llvm == "i64":
                c_args.append(f"(int64_t)({arg_s})")
            else:
                c_args.append(arg_s)
        return f"{entry.c_name}({', '.join(c_args)})"


def emit_c(kernels, target: str | tvm_tirx.target.Target = "qcom/sm8750", *, simplify: bool = True):
    """Emit a self-contained Hexagon C11 source string for ``kernels``.

    ``kernels`` is either a mapping ``{export_name: kernel_or_func}`` (as
    :func:`~tvm_tirx.backend.hexagon.linker.export_objects` takes) or a single
    ``tirx.Function`` / ``hxl.Kernel``.
    """
    tgt = tvm_tirx.target.Target(target)
    if not isinstance(kernels, dict):
        func = getattr(kernels, "func", kernels)
        sym = func.attrs.get("global_symbol") if func.attrs is not None else None
        kernels = {str(sym) if sym else "main": func}
    cg = _ModuleCodeGen(tgt)
    for name, k in kernels.items():
        func = getattr(k, "func", k)
        cg.add_kernel(name, func, simplify=simplify)
    return cg.finish()


def _include_dirs() -> list[Path]:
    """Return include directories for Hexagon runtime shims, TVM FFI, and DLPack."""
    dirs = [_RUNTIME_DIR]
    ffi_inc = None
    dlpack_inc = None
    try:
        ffi_inc = Path(tvm_ffi.libinfo.find_include_path())
    except Exception:  # pylint: disable=broad-except
        ffi_inc = _DEFAULT_FFI_INCLUDE_DIR
    try:
        dlpack_inc = Path(tvm_ffi.libinfo.find_dlpack_include_path())
    except Exception:  # pylint: disable=broad-except
        dlpack_inc = _DEFAULT_DLPACK_INCLUDE_DIR
    for inc in (ffi_inc, dlpack_inc):
        if inc is not None and inc.is_dir() and inc not in dirs:
            dirs.append(inc)
    return dirs


def find_hexagon_clang(clang: str | os.PathLike | None = None) -> str:
    """Locate Qualcomm Hexagon SDK ``hexagon-clang``."""
    if clang is not None:
        return str(clang)
    env_cc = os.environ.get("HEXAGON_CLANG")
    if env_cc:
        return env_cc
    for env_root in ("HEXAGON_TOOLCHAIN", "HEXAGON_TOOLS_ROOT", "DEFAULT_HEXAGON_TOOLS_ROOT"):
        tc = os.environ.get(env_root)
        if tc:
            cand = Path(tc) / "bin" / "hexagon-clang"
            if cand.is_file():
                return str(cand)
    found = shutil.which("hexagon-clang")
    if found:
        return found
    raise FileNotFoundError(
        "hexagon-clang not found; pass clang=..., set HEXAGON_CLANG or HEXAGON_TOOLCHAIN, "
        "or put hexagon-clang on PATH"
    )


def clang_flags_for_target(target: str | tvm_tirx.target.Target = "qcom/sm8750") -> list[str]:
    """Build ``hexagon-clang`` architecture and feature flags from a TVM Target."""
    tgt = tvm_tirx.target.Target(target)
    mcpu = str(tgt.attrs.get("mcpu") or "hexagonv79")
    mattr = [str(m) for m in (tgt.attrs.get("mattr") or ())]
    flags = [f"-mcpu={mcpu}", "-fPIC", "-G0", "-fno-math-errno"]
    has_hvx = any(m.startswith("+hvx") for m in mattr)
    if has_hvx:
        flags.append("-mhvx")
        if "+hvx-length128b" in mattr:
            flags.append("-mhvx-length=128B")
        elif "+hvx-length64b" in mattr:
            flags.append("-mhvx-length=64B")
        for feat in ("+hvx-qfloat", "+hvx-ieee-fp", "-hvx-ieee-fp"):
            if feat in mattr:
                flags.extend(["-Xclang", "-target-feature", "-Xclang", feat])
    arch_m = re.search(r"v(\d+)$", mcpu)
    if arch_m and int(arch_m.group(1)) >= 68:
        flags.append("-mhmx")
    return flags


def compile_c(
    c_source: str,
    obj_path: str | os.PathLike,
    *,
    target: str | tvm_tirx.target.Target = "qcom/sm8750",
    clang: str | os.PathLike | None = None,
    opt: str = "-O3",
    extra_cflags: tuple[str, ...] | list[str] = (),
    keep_source: bool = True,
) -> Path:
    """Compile generated Hexagon C source to a 32-bit Hexagon ELF ``.o`` via SDK clang."""
    cc = find_hexagon_clang(clang)
    obj = Path(obj_path)
    obj.parent.mkdir(parents=True, exist_ok=True)
    c_path = obj.with_suffix(".c")
    c_path.write_text(c_source)
    target_flag = [] if Path(cc).name.startswith("hexagon-") else ["--target=hexagon"]
    inc_flags = [f"-I{d}" for d in _include_dirs()]
    cmd = [
        cc,
        *target_flag,
        "-std=c11",
        opt,
        *clang_flags_for_target(target),
        *inc_flags,
        *[str(f) for f in extra_cflags],
        "-c",
        str(c_path),
        "-o",
        str(obj),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if not keep_source and c_path.exists():
        c_path.unlink()
    if proc.returncode != 0:
        raise RuntimeError(
            f"hexagon-clang failed (rc={proc.returncode}):\ncmd: {' '.join(cmd)}\n{proc.stderr}"
        )
    return obj


__all__ = [
    "clang_flags_for_target",
    "compile_c",
    "emit_c",
    "find_hexagon_clang",
]
