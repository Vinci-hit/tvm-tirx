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
"""Static HVX floating-point format checker (``qf32`` / ``qf16`` vs IEEE ``sf`` / ``hf``).

On Hexagon HVX, QFloat registers (``qf32`` / ``qf16``) and IEEE float registers
(``sf`` / ``hf``) share the same ``HVX_Vector`` (``int32x32``) IR type, so
feeding a ``qf32`` accumulator into an IEEE ``Vsf_*`` instruction (or vice
versa) compiles cleanly but produces silent NaNs / garbage on silicon.

This pass derives exact operand/result float formats directly from
:mod:`tvm_tirx.backend.hexagon.hvx.table`, tracks vector formats across SSA
values, ``local``/VTCM buffers, branches, and loop-carried accumulators (via a
fixed-point pass), and raises :class:`HVXFormatError` at trace/compile time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from tvm_tirx import ir
from tvm_tirx.ir import prim

from .hvx import table as hvx_table

_FLOAT_FMTS = frozenset({"qf32", "qf16", "sf", "hf", "bf", "f8"})
_QFLOAT_FMTS = frozenset({"qf32", "qf16"})
_IEEE_FMTS = frozenset({"sf", "hf", "bf", "f8"})

_PRESERVE_OPS = frozenset(
    {
        "tirx.hvx.V_equals_V",
        "tirx.hvx.W_equals_W",
        "tirx.hvx.V_lo_W",
        "tirx.hvx.V_hi_W",
        "tirx.hvx.W_vcombine_VV",
        "tirx.hvx.V_vmux_QVV",
        "tirx.hvx.V_vror_VR",
        "tirx.hvx.V_valign_VVR",
        "tirx.hvx.V_valign_VVI",
        "tirx.hvx.V_vlalign_VVR",
        "tirx.hvx.V_vlalign_VVI",
        "tirx.hvx.V_valign4_VVR",
        "tirx.hvx.V_vdelta_VV",
        "tirx.hvx.V_vrdelta_VV",
        "tirx.hvx.V_vshuff_VVR",
        "tirx.hvx.W_vshuff_VVR",
        "tirx.hvx.W_vdeal_VVR",
        "tirx.hvx.Vh_vshuff_Vh",
        "tirx.hvx.Vh_vdeal_Vh",
        "tirx.hvx.Vb_vshuff_Vb",
        "tirx.hvx.Vb_vdeal_Vb",
        "tirx.hvx.Vb_vshuffe_VbVb",
        "tirx.hvx.Vb_vshuffo_VbVb",
        "tirx.hvx.Vh_vshuffe_VhVh",
        "tirx.hvx.Vh_vshuffo_VhVh",
        "tirx.hvx.Vb_vdeale_VbVb",
    }
)


@dataclass(frozen=True)
class FormatFinding:
    """One static HVX vector format mismatch."""

    kind: str
    op: str
    detail: str
    span: str | None


class HVXFormatError(ValueError):
    """Raised when a kernel mixes incompatible HVX QFloat and IEEE float formats."""

    def __init__(self, findings: list[FormatFinding]):
        self.findings = list(findings)
        lines = [
            f"  {f.kind} ({f.op}): {f.detail}" + (f"  ({f.span})" if f.span else "")
            for f in findings
        ]
        super().__init__("HVX vector format mismatch:\n" + "\n".join(lines))


def _parse_table_sig(entry: hvx_table.Instruction) -> tuple[str | None, tuple[str | None, ...]]:
    syn = entry.syntax
    lhs, _, _ = syn.partition("=")
    lhs_m = re.search(r"\.(qf32|qf16|sf|hf|bf|f8)\b", lhs)
    ret_fmt = lhs_m.group(1) if lhs_m and entry.ret in ("v32i32", "v64i32") else None
    op_fmts: list[str | None] = []
    for operand in entry.operands:
        if operand.llvm not in ("v32i32", "v64i32"):
            op_fmts.append(None)
            continue
        m = re.search(rf"\b{operand.name}32\.(qf32|qf16|sf|hf|bf|f8)\b", syn)
        op_fmts.append(m.group(1) if m else None)
    return ret_fmt, tuple(op_fmts)


def _build_sig_table() -> dict[str, tuple[str | None, tuple[str | None, ...]]]:
    table: dict[str, tuple[str | None, tuple[str | None, ...]]] = {}
    for entry in hvx_table.ENTRIES:
        ret_fmt, op_fmts = _parse_table_sig(entry)
        if ret_fmt is not None or any(x is not None for x in op_fmts):
            table[entry.op_name] = (ret_fmt, op_fmts)
    return table


_HVX_SIGS = _build_sig_table()


def _key(var) -> int:
    return var.__chandle__()


def _const_int(expr) -> int | None:
    if isinstance(expr, int) and not isinstance(expr, bool):
        return expr
    if isinstance(expr, ir.IntImm):
        return int(expr.value)
    return None


def _span(node) -> str | None:
    span = getattr(node, "loc", None)
    if span is None or isinstance(span, ir.UnknownLoc):
        return None
    source = getattr(getattr(span, "source_name", None), "name", None)
    line = getattr(span, "start_line", None)
    return f"{source}:{line}" if source is not None and line is not None else str(span)


def _tensor_default_fmt(tensor_var) -> frozenset[str]:
    ty = getattr(tensor_var, "ty", None)
    dtype = str(getattr(ty, "dtype", "")) if ty is not None else ""
    if dtype == "float32":
        return frozenset({"sf"})
    if dtype == "float16":
        return frozenset({"hf"})
    if dtype == "bfloat16":
        return frozenset({"bf"})
    return frozenset()


def _slot_key(tensor_var, indices) -> tuple[int, tuple[int, ...] | None]:
    tk = _key(tensor_var)
    const_idx: list[int] = []
    for idx in indices:
        if isinstance(idx, prim.Ramp):
            c = _const_int(idx.base)
            if c is None:
                return (tk, None)
            const_idx.append(c)
        else:
            c = _const_int(idx)
            if c is None:
                return (tk, None)
            const_idx.append(c)
    return (tk, tuple(const_idx))


def _is_vector_store_or_load(indices) -> bool:
    return any(isinstance(i, prim.Ramp) for i in indices)


def _incompatible_formats(expected: str, actual: frozenset[str]) -> list[str]:
    """Return any formats in ``actual`` that conflict with ``expected`` on Hexagon HVX."""
    bad: list[str] = []
    if expected in _QFLOAT_FMTS:
        for fmt in sorted(actual):
            if fmt != expected and fmt != "zero" and fmt in _FLOAT_FMTS:
                bad.append(fmt)
    elif expected in _IEEE_FMTS:
        for fmt in sorted(actual):
            if fmt in _QFLOAT_FMTS:
                bad.append(fmt)
    return bad


def _pointee_tensor(expr):
    cur = expr
    while isinstance(cur, ir.Call) and isinstance(cur.op, ir.Op):
        if cur.op.name in ("tirx.reinterpret", "tirx.tensor_data_ptr") and len(cur.args) == 1:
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
            return cur.args[0].source
        break
    return cur if isinstance(cur, ir.Var) and hasattr(cur.ty, "scope") else None


def _clone_buf_state(
    state: dict[tuple[int, tuple[int, ...] | None], frozenset[str]],
) -> dict[tuple[int, tuple[int, ...] | None], frozenset[str]]:
    return dict(state)


def _join_buf_state(
    a: dict[tuple[int, tuple[int, ...] | None], frozenset[str]],
    b: dict[tuple[int, tuple[int, ...] | None], frozenset[str]],
) -> dict[tuple[int, tuple[int, ...] | None], frozenset[str]]:
    out = dict(a)
    for k, v in b.items():
        out[k] = out[k] | v if k in out else v
    return out


def _all_fmts_of_tensor(
    buf_state: dict[tuple[int, tuple[int, ...] | None], frozenset[str]], tk: int
) -> frozenset[str]:
    acc: set[str] = set()
    for (k, _), fmts in buf_state.items():
        if k == tk:
            acc.update(fmts)
    return frozenset(acc)


class _FormatChecker:
    """Flow-sensitive static HVX format analyzer with 2-pass loop fixed point."""

    def __init__(self, func):
        self.func = func
        self.var_fmts: dict[int, frozenset[str]] = {}
        self.buf_fmts: dict[tuple[int, tuple[int, ...] | None], frozenset[str]] = {}
        self.alias_root: dict[int, int] = {}
        self.findings: list[FormatFinding] = []
        self._seen: set[tuple[str, str, str, str | None]] = set()
        self._report = True

    def _record(self, kind: str, op: str, detail: str, node) -> None:
        if not self._report:
            return
        span = _span(node)
        sig = (kind, op, detail, span)
        if sig not in self._seen:
            self._seen.add(sig)
            self.findings.append(FormatFinding(kind, op, detail, span))

    def _root_key(self, tensor_var) -> int:
        tk = _key(tensor_var)
        return self.alias_root.get(tk, tk)

    def _load_buf_fmt(self, tensor_var, indices) -> frozenset[str]:
        rk = self._root_key(tensor_var)
        _, idx_key = _slot_key(tensor_var, indices)
        exact = self.buf_fmts.get((rk, idx_key))
        wild = self.buf_fmts.get((rk, None))
        if exact is not None or wild is not None:
            return (exact or frozenset()) | (wild or frozenset())
        return _tensor_default_fmt(tensor_var)

    def _store_buf_fmt(self, tensor_var, indices, fmts: frozenset[str]) -> None:
        rk = self._root_key(tensor_var)
        _, idx_key = _slot_key(tensor_var, indices)
        slot = (rk, idx_key)
        if idx_key is None:
            prev = self.buf_fmts.get(slot, frozenset())
            self.buf_fmts[slot] = prev | fmts
        else:
            self.buf_fmts[slot] = fmts

    def check(self) -> list[FormatFinding]:
        self._visit_stmt(self.func.body)
        return self.findings

    def _visit_stmt(self, stmt) -> None:
        if stmt is None:
            return
        if isinstance(stmt, ir.SeqStmt):
            for s in stmt.seq:
                self._visit_stmt(s)
            return
        if isinstance(stmt, ir.Bind):
            val = stmt.value
            if isinstance(val, ir.Call) and isinstance(val.op, ir.Op):
                if val.op.name == "tirx.decl_tensor" and val.args:
                    src = _pointee_tensor(val.args[0])
                    if src is not None:
                        self.alias_root[_key(stmt.var)] = self._root_key(src)
                    return
                if val.op.name == "tirx.alloc_tensor":
                    self.alias_root[_key(stmt.var)] = _key(stmt.var)
                    return
            self.var_fmts[_key(stmt.var)] = self._visit_expr(val, stmt)
            return
        if isinstance(stmt, ir.TensorStore):
            val_fmt = self._visit_expr(stmt.value, stmt)
            for idx in stmt.indices:
                self._visit_expr(idx, stmt)
            if _is_vector_store_or_load(stmt.indices):
                self._store_buf_fmt(stmt.dest, stmt.indices, val_fmt)
            return
        if isinstance(stmt, ir.If):
            self._visit_expr(stmt.condition, stmt)
            before = _clone_buf_state(self.buf_fmts)
            self._visit_stmt(stmt.then_case)
            after_then = self.buf_fmts
            self.buf_fmts = _clone_buf_state(before)
            if stmt.else_case is not None:
                self._visit_stmt(stmt.else_case)
            self.buf_fmts = _join_buf_state(after_then, self.buf_fmts)
            return
        if isinstance(stmt, (ir.For, ir.While)):
            if isinstance(stmt, ir.For):
                self._visit_expr(stmt.begin, stmt)
                self._visit_expr(stmt.end, stmt)
                self._visit_expr(stmt.step, stmt)
            else:
                self._visit_expr(stmt.condition, stmt)
            # Two-pass fixed point over the loop body so loop-carried qf32/sf bugs are caught
            # while unconditional constant-index re-definitions inside the loop stay precise.
            pre = _clone_buf_state(self.buf_fmts)
            prev_report = self._report
            self._report = False
            self._visit_stmt(stmt.body)
            self.buf_fmts = _join_buf_state(pre, self.buf_fmts)
            self._report = prev_report
            if isinstance(stmt, ir.While):
                self._visit_expr(stmt.condition, stmt)
            self._visit_stmt(stmt.body)
            self.buf_fmts = _join_buf_state(pre, self.buf_fmts)
            return
        if isinstance(stmt, ir.Evaluate):
            self._visit_expr(stmt.value, stmt)
            return
        if isinstance(stmt, ir.RegionStmt):
            for arg in stmt.args:
                self._visit_expr(arg, stmt)
            self._visit_stmt(stmt.body)
            return
        if isinstance(stmt, ir.AssertStmt):
            self._visit_expr(stmt.condition, stmt)
            return
        if isinstance(stmt, ir.Return) and stmt.value is not None:
            self._visit_expr(stmt.value, stmt)

    def _visit_expr(self, expr, stmt) -> frozenset[str]:
        if expr is None or isinstance(expr, (ir.IntImm, ir.FloatImm, ir.StringImm)):
            return frozenset()
        if isinstance(expr, ir.Var):
            return self.var_fmts.get(_key(expr), frozenset())
        if isinstance(expr, ir.TensorLoad):
            for idx in expr.indices:
                self._visit_expr(idx, stmt)
            if _is_vector_store_or_load(expr.indices):
                return self._load_buf_fmt(expr.source, expr.indices)
            return frozenset()
        if isinstance(expr, prim.Let):
            self.var_fmts[_key(expr.var)] = self._visit_expr(expr.value, stmt)
            return self._visit_expr(expr.body, stmt)
        if isinstance(expr, prim.Select):
            self._visit_expr(expr.condition, stmt)
            return self._visit_expr(expr.true_value, stmt) | self._visit_expr(
                expr.false_value, stmt
            )
        if isinstance(expr, prim.Broadcast):
            self._visit_expr(expr.value, stmt)
            return frozenset()
        if isinstance(expr, prim.Ramp):
            self._visit_expr(expr.base, stmt)
            self._visit_expr(expr.stride, stmt)
            return frozenset()
        if isinstance(expr, prim.Shuffle):
            for v in expr.vectors:
                self._visit_expr(v, stmt)
            return frozenset()
        if isinstance(expr, prim.Cast):
            self._visit_expr(expr.value, stmt)
            return frozenset()
        if isinstance(expr, (prim.Not, prim.BitwiseNot)):
            self._visit_expr(expr.a, stmt)
            return frozenset()
        if hasattr(expr, "a") and hasattr(expr, "b"):
            self._visit_expr(expr.a, stmt)
            self._visit_expr(expr.b, stmt)
            return frozenset()
        if isinstance(expr, ir.Call):
            return self._visit_call(expr, stmt)
        return frozenset()

    def _visit_call(self, call: ir.Call, stmt) -> frozenset[str]:
        name = call.op.name if isinstance(call.op, ir.Op) else str(call.op)
        if name == "tirx.address_of":
            if call.args and isinstance(call.args[0], ir.TensorLoad):
                for idx in call.args[0].indices:
                    self._visit_expr(idx, stmt)
            return frozenset()
        arg_fmts = [self._visit_expr(a, stmt) for a in call.args]
        if name == "tirx.reinterpret":
            return arg_fmts[0] if arg_fmts else frozenset()
        if name == "tirx.hvx.V_vzero":
            return frozenset({"zero"})
        if name == "prim.if_then_else" and len(arg_fmts) == 3:
            return arg_fmts[1] | arg_fmts[2]
        if name in _PRESERVE_OPS:
            if name == "tirx.hvx.V_vmux_QVV" and len(arg_fmts) >= 3:
                return arg_fmts[1] | arg_fmts[2]
            if name == "tirx.hvx.W_vcombine_VV" and len(arg_fmts) >= 2:
                return arg_fmts[0] | arg_fmts[1]
            return arg_fmts[0] if arg_fmts else frozenset()
        if name in (
            "tirx.hvx.vmem_QRIV",
            "tirx.hvx.vmem_QnRIV",
            "tirx.hvx.vmem_QRIV_nt",
            "tirx.hvx.vmem_QnRIV_nt",
        ):
            if len(call.args) >= 3:
                dst = _pointee_tensor(call.args[1])
                if dst is not None:
                    rk = self._root_key(dst)
                    prev = self.buf_fmts.get((rk, None), frozenset())
                    self.buf_fmts[(rk, None)] = prev | arg_fmts[2]
            return frozenset()
        if name == "tirx.hexagon.dma_push" and len(call.args) >= 2:
            dst = _pointee_tensor(call.args[0])
            src = _pointee_tensor(call.args[1])
            if dst is not None and src is not None:
                if str(dst.ty.scope) == "global" and str(dst.ty.dtype) in ("float32", "float16"):
                    src_fmts = _all_fmts_of_tensor(self.buf_fmts, self._root_key(src))
                    qf_allowed = _QFLOAT_FMTS | {"zero"}
                    only_qf = bool(src_fmts & _QFLOAT_FMTS) and src_fmts <= qf_allowed
                    if only_qf:
                        self._record(
                            "qf_to_ddr",
                            name,
                            f"DMA from {src.name} holding raw {sorted(src_fmts & _QFLOAT_FMTS)} "
                            f"to IEEE {dst.ty.dtype} DDR tensor {dst.name}; convert with "
                            "Vsf_equals_Vqf32 / Vhf_equals_Vqf16 first",
                            stmt,
                        )
            return frozenset()
        sig = _HVX_SIGS.get(name)
        if sig is not None:
            ret_fmt, op_fmts = sig
            for idx, req in enumerate(op_fmts):
                if req is None or idx >= len(arg_fmts):
                    continue
                bad = _incompatible_formats(req, arg_fmts[idx])
                if bad:
                    self._record(
                        "hvx_format_mismatch",
                        name.removeprefix("tirx.hvx."),
                        f"operand {idx} expects {req}, got {'/'.join(bad)}",
                        stmt,
                    )
            return frozenset({ret_fmt}) if ret_fmt is not None else frozenset()
        return frozenset()


def inspect_hvx_formats(func) -> list[FormatFinding]:
    """Return all static HVX QFloat/IEEE format mismatches in ``func``."""
    return _FormatChecker(func).check()


def check_hvx_formats(func) -> None:
    """Raise :class:`HVXFormatError` if ``func`` mixes incompatible HVX float formats."""
    findings = inspect_hvx_formats(func)
    if findings:
        raise HVXFormatError(findings)


__all__ = [
    "FormatFinding",
    "HVXFormatError",
    "check_hvx_formats",
    "inspect_hvx_formats",
]
