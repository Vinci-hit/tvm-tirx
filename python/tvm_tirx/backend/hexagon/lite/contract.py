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
"""The hexagon-lite IR contract, checked on every traced kernel.

The counterpart of tirx-lite's ``low_level_ir.py``: a kernel is instruction-
level TIRx whose memory traffic the harness can model exactly.

* No tile ops (any op with an ``FTileOpDispatch`` attribute): one call is one
  instruction, or an idiom that documents its instructions.
* DDR (``global`` scope) is reached only through DMA: no tensor load or store
  of a ``global`` tensor in the kernel body, no masked ``vmem`` store
  (``T.hvx.vmem_QRIV`` and its kin) to one, and no ``vgather`` / ``vscatter``
  whose destination or region is one (the hardware gathers and scatters
  within VTCM only).  Taking its address for a ``dma_push`` is fine.  HVX and
  scalar code read and write VTCM (``global.vtcm``) or registers (``local``).
* No ``call_extern`` / ``call_packed``: everything the kernel does is visible to
  the harness.
"""

from __future__ import annotations

from dataclasses import dataclass

from tvm_ffi import structural_visit

import tvm_tirx

from .hmx_ir import HMX_PTR_ARG_INDICES, is_inline_hmx_op

_ALLOWED_SCOPES = ("global.vtcm", "local")
_ADDRESS_OF = "tirx.address_of"
_EXTERN_CALLS = ("tirx.call_extern", "tirx.call_packed", "tirx.call_pure_extern")
_HVX_STORES = tuple(f"tirx.hvx.vmem_{form}" for form in ("QRIV", "QnRIV", "QRIV_nt", "QnRIV_nt"))
_GATHER_SCATTER = ("tirx.hvx.vgather_", "tirx.hvx.vscatter")
_REINTERPRET = "tirx.reinterpret"


@dataclass(frozen=True)
class Finding:
    kind: str
    detail: str
    span: str | None


def _span(node) -> str | None:
    span = getattr(node, "loc", None)
    if span is None or isinstance(span, tvm_tirx.ir.UnknownLoc):
        return None
    source = getattr(getattr(span, "source_name", None), "name", None)
    line = getattr(span, "start_line", None)
    return f"{source}:{line}" if source is not None and line is not None else str(span)


def _pointee(expr):
    """The tensor an address operand points into, or None if it is not an address.

    ``T.address_of(t[...])``, as it is or reinterpreted to an integer (the
    region operand of ``vgather`` / ``vscatter`` is an ``int32``).
    """
    while isinstance(expr, tvm_tirx.ir.Call) and getattr(expr.op, "name", None) == _REINTERPRET:
        expr = expr.args[0]
    if (
        isinstance(expr, tvm_tirx.ir.Call)
        and getattr(expr.op, "name", None) == _ADDRESS_OF
        and isinstance(expr.args[0], tvm_tirx.ir.TensorLoad)
    ):
        return expr.args[0].source
    return None


class ContractError(ValueError):
    """The traced kernel breaks the hexagon-lite contract."""

    def __init__(self, findings):
        self.findings = list(findings)
        lines = [f"  {f.kind}: {f.detail}" + (f"  ({f.span})" if f.span else "") for f in findings]
        super().__init__("hexagon-lite IR contract violated:\n" + "\n".join(lines))


def inspect_contract(func, *, allow_extern: bool = False) -> list[Finding]:
    """Return every contract finding of a traced ``Function`` (empty if it conforms)."""
    findings: list[Finding] = []

    def scope_ok(scope: str) -> bool:
        return scope in _ALLOWED_SCOPES

    def visit_load(op, visitor):
        scope = str(op.source.scope())
        if not scope_ok(scope):
            findings.append(
                Finding(
                    "ddr_load",
                    f"load of {op.source.name} ({scope}); move it to VTCM with hxl.dma",
                    _span(op),
                )
            )
        for index in op.indices:
            visitor.visit(index)

    def visit_store(op, visitor):
        scope = str(op.dest.scope())
        if not scope_ok(scope):
            findings.append(
                Finding(
                    "ddr_store",
                    f"store to {op.dest.name} ({scope}); write VTCM and DMA it out",
                    _span(op),
                )
            )
        visitor.visit(op.value)
        for index in op.indices:
            visitor.visit(index)

    def visit_call(op, visitor):
        name = getattr(op.op, "name", None)
        if isinstance(op.op, tvm_tirx.ir.Op):
            if op.op.has_attr("FTileOpDispatch") and op.op.get_attr("FTileOpDispatch") is not None:
                findings.append(Finding("tile_op", f"{name} is a tile op", _span(op)))
            if name in _EXTERN_CALLS:
                fn_name = (
                    str(op.args[0].value)
                    if op.args and isinstance(op.args[0], tvm_tirx.ir.StringImm)
                    else None
                )
                if name == "tirx.call_extern" and is_inline_hmx_op(fn_name):
                    for idx in HMX_PTR_ARG_INDICES[fn_name]:
                        if 1 + idx < len(op.args):
                            target = _pointee(op.args[1 + idx])
                            if target is not None and str(target.scope()) != "global.vtcm":
                                findings.append(
                                    Finding(
                                        "hmx_not_vtcm",
                                        f"{fn_name} addresses {target.name} ({target.scope()}); "
                                        "HMX operands must live in VTCM",
                                        _span(op),
                                    )
                                )
                elif not allow_extern:
                    findings.append(
                        Finding("extern_call", f"{name} hides work from the harness", _span(op))
                    )
            if name in _HVX_STORES:
                target = _pointee(op.args[1])
                if target is not None and not scope_ok(str(target.scope())):
                    findings.append(
                        Finding(
                            "ddr_store",
                            f"{name} stores to {target.name} ({target.scope()}); write VTCM "
                            "and DMA it out",
                            _span(op),
                        )
                    )
            if name is not None and name.startswith(_GATHER_SCATTER):
                for arg in op.args:  # the destination vector of a gather, and the region
                    target = _pointee(arg)
                    if target is not None and str(target.scope()) != "global.vtcm":
                        findings.append(
                            Finding(
                                "gather_not_vtcm" if "vgather" in name else "scatter_not_vtcm",
                                f"{name} addresses {target.name} ({target.scope()}); gathers "
                                "and scatters work within VTCM: move the data with hxl.dma",
                                _span(op),
                            )
                        )
        if (
            name == _ADDRESS_OF
            and len(op.args) == 1
            and isinstance(op.args[0], tvm_tirx.ir.TensorLoad)
        ):
            # Pointer syntax, not a read; its indices are still real expressions.
            for index in op.args[0].indices:
                visitor.visit(index)
            return
        visitor.default_visit(op)

    structural_visit(
        func.body,
        [
            (tvm_tirx.ir.TensorLoad, visit_load),
            (tvm_tirx.ir.TensorStore, visit_store),
            (tvm_tirx.ir.Call, visit_call),
        ],
    )
    return findings


def check_contract(func, *, allow_extern: bool = False) -> None:
    """Raise :class:`ContractError` if ``func`` breaks the contract."""
    findings = inspect_contract(func, allow_extern=allow_extern)
    if findings:
        raise ContractError(findings)
