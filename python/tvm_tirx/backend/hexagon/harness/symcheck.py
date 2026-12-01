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
"""Symbolic checks of a Hexagon kernel for every shape, with Z3.

:func:`~.api.run` checks one input.  :func:`symcheck` checks the kernel's
structure for *all* values of its symbolic extents (``n`` in
``T.Tensor((n, 256))``) and scalar parameters, within the bounds you give.
It proves three properties, or returns a counterexample (concrete extents and
loop iterations) that an agent can replay with :func:`~.api.run`:

1. **Bounds**: every element access, every DMA row and every ``vmem`` store
   stays inside its tensor, and every DMA descriptor is within the hardware
   limits.
2. **VTCM**: the VTCM tensors fit the chip (a tensor allocated inside a
   ``T.parallel_launch`` region counts once per hardware thread).
3. **DMA slots**: no access, and no other DMA job, touches the bytes of a
   DMA job between its ``dma_push`` and the pop or flush that retires it;
   no ``dma_pop`` finds the queue empty; the queue is empty at the end.

How property 3 works: in llama.cpp-style pipelines the DMA operations sit in
one loop (or at top level), guarded by conditions such as ``b + 1 < nb``.
Then the number of pushes and pops executed before any program point has a
closed form in the loop index, and job ``#n`` is in flight at point X iff it
was pushed before X and fewer than ``n + 1`` jobs were retired before X.
Each (job, access) pair becomes one satisfiability query over two symbolic
iterations ``i`` (the push) and ``j`` (the access).

What is not covered (reported as ``incomplete``, never as proven):

* DMA operations nested two loops deep, inside ``T.parallel_launch``, or
  under a condition that is not a conjunction of comparisons linear in the
  loop variable with coefficient 1;
* indices or conditions that depend on memory contents (they are treated as
  unknown; a counterexample that relies on one is reported as ``review``).

Like :func:`~.api.run`, this checks the TIRx semantics; int32 overflow and
numerical results are out of scope.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from tvm_tirx import ir
from tvm_tirx.ir import prim

from .. import dma
from .api import DEFAULT_VTCM_CAPACITY, _target_attr
from .hb import render
from .report import Report
from .threads import DEFAULT_NUM_THREADS

try:
    import z3
except ImportError:  # pragma: no cover
    z3 = None


class _Unsupported(Exception):
    pass


def _key(var):
    return var.__chandle__()


def _itemsize(dtype) -> int:
    name = str(dtype)
    if name == "bool":
        return 1
    base = name.rstrip("0123456789")
    bits = int(name[len(base) :]) if name[len(base) :] else 32
    return max(bits // 8, 1)


@dataclass
class _Loop:
    sym: object  # z3 Int
    begin: object
    end: object
    step: int
    var_name: str


@dataclass
class _Tensor:
    name: str
    scope: str
    shape: list  # z3 Int exprs
    itemsize: int
    nbytes: object = None
    threaded: bool = False

    def __post_init__(self):
        if self.nbytes is None:
            total = z3.IntVal(self.itemsize)
            for extent in self.shape:
                total = total * extent
            self.nbytes = total


@dataclass
class _Site:
    """One access or DMA operation, with its symbolic context."""

    kind: str  # "load", "store", "vmem store", "push", "pop", "flush"
    node: object
    pos: int  # program order within one iteration / at top level
    loops: list  # enclosing _Loop records, outermost first
    path: list  # z3 Bool conditions
    tainted: bool
    threaded: bool
    guard_tainted: bool = False
    tensor: _Tensor | None = None
    offset: object = None  # byte offset (z3)
    size: int = 0  # bytes, for element accesses
    is_write: bool = False
    dma: dict = field(default_factory=dict)  # push: src/dst regions

    @property
    def outer(self):
        return self.loops[0] if self.loops else None


class _Walker:
    """Walks the IR once, collecting symbolic sites and tensors."""

    def __init__(self, func, symbols: dict):
        self.func = func
        self.env: dict = dict(symbols)
        self.tensors: dict = {}
        self.sites: list[_Site] = []
        self.loops: list[_Loop] = []
        self.path: list = []
        self.path_taint: list = []
        self.tainted_vars: set = set()
        self.taint_count = 0
        self.pos = 0
        self.threaded = False
        self.loop_ids = itertools.count()
        self.unsupported: list[str] = []

    # -- expressions -----------------------------------------------------------

    def fresh(self, hint):
        self.taint_count += 1
        return z3.FreshInt(hint)

    def expr(self, e):
        """Return (z3 expr, tainted)."""
        if isinstance(e, (int, bool)):
            return z3.IntVal(int(e)), False
        if isinstance(e, ir.IntImm):
            if str(e.ty.dtype) == "bool":
                return z3.BoolVal(bool(e.value)), False
            return z3.IntVal(int(e.value)), False
        if isinstance(e, ir.Var):
            value = self.env.get(_key(e))
            if value is None:
                return self.fresh(e.name), True
            return value, _key(e) in self.tainted_vars
        binary = {
            prim.Add: lambda a, b: a + b,
            prim.Sub: lambda a, b: a - b,
            prim.Mul: lambda a, b: a * b,
            prim.FloorDiv: lambda a, b: a / b,
            prim.FloorMod: lambda a, b: a % b,
            prim.Min: lambda a, b: z3.If(a < b, a, b),
            prim.Max: lambda a, b: z3.If(a > b, a, b),
            prim.EQ: lambda a, b: a == b,
            prim.NE: lambda a, b: a != b,
            prim.LT: lambda a, b: a < b,
            prim.LE: lambda a, b: a <= b,
            prim.GT: lambda a, b: a > b,
            prim.GE: lambda a, b: a >= b,
            prim.LShift: lambda a, b: a * (2**b) if z3.is_int_value(b) else None,
        }
        fn = binary.get(type(e))
        if fn is not None and _is_int(e.a) and _is_int(e.b):
            (a, ta), (b, tb) = self.expr(e.a), self.expr(e.b)
            if type(e) in (prim.FloorDiv, prim.FloorMod) and not _positive_const(b):
                return self.fresh("div"), True
            if type(e) is prim.LShift:
                b = z3.simplify(b)
            out = fn(a, b)
            if out is None:
                return self.fresh("shl"), True
            return out, ta or tb
        if isinstance(e, (prim.Div, prim.Mod)) and _is_int(e.a):
            (a, ta), (b, tb) = self.expr(e.a), self.expr(e.b)
            if not _positive_const(b):
                return self.fresh("div"), True
            q = z3.If(a >= 0, a / b, -((-a) / b))  # truncating division
            return (q if isinstance(e, prim.Div) else a - q * b), ta or tb
        if isinstance(e, prim.And):
            (a, ta), (b, tb) = self.expr(e.a), self.expr(e.b)
            return z3.And(a, b), ta or tb
        if isinstance(e, prim.Or):
            (a, ta), (b, tb) = self.expr(e.a), self.expr(e.b)
            return z3.Or(a, b), ta or tb
        if isinstance(e, prim.Not):
            a, ta = self.expr(e.a)
            return z3.Not(a), ta
        if isinstance(e, prim.Cast) and _is_int(e) and _is_int(e.value):
            return self.expr(e.value)
        if isinstance(e, prim.Select) and _is_int(e):
            (c, tc), (a, ta), (b, tb) = (
                self.expr(e.condition),
                self.expr(e.true_value),
                self.expr(e.false_value),
            )
            return z3.If(c, a, b), tc or ta or tb
        if isinstance(e, ir.TensorLoad):
            self.access(e.source, e.indices, False, "load", e)
            return (z3.FreshBool("mem") if str(e.ty.dtype) == "bool" else self.fresh("mem")), True
        if isinstance(e, ir.Call):
            for arg in e.args:
                if isinstance(arg, ir.Expr) and not (
                    isinstance(arg, ir.Call) and arg.op.name == "tirx.address_of"
                ):
                    self.expr(arg)
            name = e.op.name if isinstance(e.op, ir.Op) else ""
            if name == "prim.likely":
                return self.expr(e.args[0])
            if name == "tirx.hvx.vmem_QRIV" or name.startswith("tirx.hvx.vmem_"):
                self.vmem_store(e)
            if str(e.ty.dtype) == "bool":
                return z3.FreshBool("call"), True
            return self.fresh("call"), True
        if isinstance(e, (prim.Ramp, prim.Broadcast)):
            return self.fresh("vec"), True
        # Floats and anything else: walk the operands for their accesses.
        for attr in ("a", "b", "value", "condition", "true_value", "false_value"):
            sub = getattr(e, attr, None)
            if isinstance(sub, ir.Expr):
                self.expr(sub)
        if str(getattr(e.ty, "dtype", "")) == "bool":
            return z3.FreshBool("val"), True
        return self.fresh("val"), True

    # -- sites ---------------------------------------------------------------------

    def _site(self, kind, node, tainted, **kw) -> _Site:
        self.pos += 1
        site = _Site(
            kind=kind,
            node=node,
            pos=self.pos,
            loops=list(self.loops),
            path=list(self.path),
            tainted=tainted,
            threaded=self.threaded,
            guard_tainted=any(self.path_taint),
            **kw,
        )
        self.sites.append(site)
        return site

    def tensor(self, expr) -> _Tensor:
        if not isinstance(expr, ir.Var) or _key(expr) not in self.tensors:
            raise _Unsupported(f"tensor {expr}")
        return self.tensors[_key(expr)]

    def element_offset(self, tensor: _Tensor, indices):
        """Byte offset, lanes, per-dimension (index, extent) pairs, tainted."""
        tainted = False
        lanes = 1
        flat = []
        for k, index in enumerate(indices):
            if isinstance(index, prim.Ramp):
                base, tb = self.expr(index.base)
                stride, ts = self.expr(index.stride)
                if not (
                    z3.is_int_value(z3.simplify(stride)) and z3.simplify(stride).as_long() == 1
                ):
                    raise _Unsupported("non-contiguous vector index")
                if k != len(indices) - 1:
                    raise _Unsupported("vector index outside the last dimension")
                lanes = int(index.lanes)
                flat.append(base)
                tainted |= tb or ts
            else:
                value, t = self.expr(index)
                flat.append(value)
                tainted |= t
        offset = z3.IntVal(0)
        for value, extent in zip(flat, tensor.shape):
            offset = offset * extent + value
        return offset * tensor.itemsize, lanes, list(zip(flat, tensor.shape)), tainted

    def access(self, tensor_expr, indices, is_write, kind, node):
        try:
            tensor = self.tensor(tensor_expr)
            offset, lanes, dims, tainted = self.element_offset(tensor, indices)
        except _Unsupported as err:
            self.unsupported.append(f"{err} at `{render(node)}`")
            return
        site = self._site(
            kind,
            node,
            tainted,
            tensor=tensor,
            offset=offset,
            size=lanes * tensor.itemsize,
            is_write=is_write,
        )
        site.dma["dims"] = dims
        site.dma["lanes"] = lanes

    def pointer(self, expr):
        if isinstance(expr, ir.Call) and expr.op.name == "tirx.address_of":
            (arg,) = expr.args
            if isinstance(arg, ir.TensorLoad):
                tensor = self.tensor(arg.source)
                offset, _, _, tainted = self.element_offset(tensor, arg.indices)
                return tensor, offset, tainted
        raise _Unsupported(f"pointer {expr}")

    def vmem_store(self, call):
        try:
            tensor, offset, tainted = self.pointer(call.args[1])
        except _Unsupported as err:
            self.unsupported.append(str(err))
            return
        self._site(
            "vmem store", self.stmt, tainted, tensor=tensor, offset=offset, size=128, is_write=True
        )

    def dma_op(self, call, stmt):
        kind = dma.describe(call).kind
        if kind != "push":
            self._site(kind, stmt, False)
            return
        try:
            dst_t, dst_off, t1 = self.pointer(call.args[0])
            src_t, src_off, t2 = self.pointer(call.args[1])
        except _Unsupported as err:
            self.unsupported.append(f"{err} at `{render(stmt)}`")
            return
        (dst_stride, t3), (src_stride, t4), (row_size, t5), (nrows, t6) = (
            self.expr(a) for a in call.args[2:]
        )
        self._site(
            "push",
            stmt,
            t1 or t2 or t3 or t4 or t5 or t6,
            dma={
                "dst": (dst_t, dst_off, dst_stride),
                "src": (src_t, src_off, src_stride),
                "row_size": row_size,
                "nrows": nrows,
            },
        )

    # -- statements ------------------------------------------------------------------

    def walk(self, stmt):
        if isinstance(stmt, ir.SeqStmt):
            for s in stmt.seq:
                self.walk(s)
            return
        self.stmt = stmt
        if isinstance(stmt, ir.Bind):
            value = stmt.value
            if isinstance(value, ir.Call) and value.op.name == "tirx.alloc_tensor":
                self.declare(stmt.var, value.ty)
            elif _is_int(stmt.var) or str(getattr(stmt.var.ty, "dtype", "")) == "bool":
                value, tainted = self.expr(value)
                self.env[_key(stmt.var)] = value
                if tainted:
                    self.tainted_vars.add(_key(stmt.var))
            else:
                self.expr(value)
        elif isinstance(stmt, ir.For):
            (begin, _), (end, _), (step, _) = (
                self.expr(stmt.begin),
                self.expr(stmt.end),
                self.expr(stmt.step),
            )
            step = z3.simplify(step)
            if not z3.is_int_value(step) or step.as_long() <= 0:
                self.unsupported.append(f"loop step {stmt.step} at `{render(stmt)}`")
                return
            sym = z3.Int(f"{stmt.var.name}#{next(self.loop_ids)}")
            loop = _Loop(sym, begin, end, step.as_long(), stmt.var.name)
            threaded = self.threaded
            if int(stmt.kind) == int(ir.ForKind.PARALLEL):
                self.threaded = True
            self.env[_key(stmt.var)] = sym
            self.loops.append(loop)
            try:
                self.walk(stmt.body)
            finally:
                self.loops.pop()
                self.threaded = threaded
        elif isinstance(stmt, ir.While):
            self.unsupported.append(f"while loop at `{render(stmt)}`")
        elif isinstance(stmt, ir.If):
            cond, cond_tainted = self.expr(stmt.condition)
            cond = z3.simplify(cond)
            for branch, guard in ((stmt.then_case, cond), (stmt.else_case, z3.Not(cond))):
                guard = z3.simplify(guard)
                if branch is None or z3.is_false(guard):
                    continue  # a branch that never runs
                if z3.is_true(guard):
                    self.walk(branch)
                    continue
                self.path.append(guard)
                self.path_taint.append(cond_tainted)
                self.walk(branch)
                self.path.pop()
                self.path_taint.pop()
        elif isinstance(stmt, ir.Evaluate):
            if dma.is_dma_call(stmt.value):
                self.dma_op(stmt.value, stmt)
            else:
                self.expr(stmt.value)
        elif isinstance(stmt, ir.TensorStore):
            self.expr(stmt.value)
            self.access(stmt.dest, stmt.indices, True, "store", stmt)
        elif isinstance(stmt, ir.RegionStmt) and stmt.op.name == "tirx.parallel_launch":
            threaded = self.threaded
            self.threaded = True
            self.walk(stmt.body)
            self.threaded = threaded
        elif isinstance(stmt, ir.AssertStmt):
            pass
        else:
            self.unsupported.append(f"statement {type(stmt).__name__} at `{render(stmt)}`")

    def declare(self, var, ty, extents=None):
        shape = extents if extents is not None else [self.expr(s)[0] for s in ty.shape]
        layout = getattr(ty, "layout", None)
        if layout is not None and not ty.has_default_layout():
            raise _Unsupported(f"layout of {var.name}")
        self.tensors[_key(var)] = _Tensor(
            name=var.name,
            scope=str(ty.scope),
            shape=shape,
            itemsize=_itemsize(ty.dtype),
            threaded=self.threaded,
        )


def _is_int(e) -> bool:
    dtype = str(getattr(getattr(e, "ty", None), "dtype", ""))
    return dtype.startswith(("int", "uint")) and "x" not in dtype


def _positive_const(e) -> bool:
    e = z3.simplify(e)
    return z3.is_int_value(e) and e.as_long() > 0


# -- counting executions -------------------------------------------------------------


def _linear_in(d, sym):
    """If ``d`` is ``c * sym + r`` with c in {-1, 0, 1}, return (c, r); else None."""
    zero = z3.substitute(d, (sym, z3.IntVal(0)))
    one = z3.substitute(d, (sym, z3.IntVal(1)))
    two = z3.substitute(d, (sym, z3.IntVal(2)))
    c1 = z3.simplify(one - zero)
    c2 = z3.simplify(two - one)
    if not (z3.is_int_value(c1) and z3.is_int_value(c2)) or c1.as_long() != c2.as_long():
        return None
    c = c1.as_long()
    if c not in (-1, 0, 1):
        return None
    # Check linearity everywhere, not just at 0, 1, 2.
    s = z3.Solver()
    s.add(d != c * sym + zero)
    if s.check() != z3.unsat:
        return None
    return c, z3.simplify(zero)


def _atoms(cond):
    """Split a conjunction into atoms."""
    if z3.is_and(cond):
        out = []
        for child in cond.children():
            out.extend(_atoms(child))
        return out
    return [cond]


def _interval(guards, sym, lo, hi):
    """(count of sym in [lo, hi) where all guards hold, as a z3 Int) or None."""
    invariant = []
    for g in guards:
        for atom in _atoms(z3.simplify(g)):
            if not _mentions(atom, sym):
                invariant.append(atom)
                continue
            if z3.is_not(atom) and len(atom.children()) == 1:
                inner = atom.children()[0]
                flipped = _negate_cmp(inner)
                if flipped is None:
                    return None
                atom = flipped
            bound = _bound(atom, sym)
            if bound is None:
                return None
            kind, value = bound
            if kind == "lo":
                lo = z3.If(value > lo, value, lo)
            elif kind == "hi":
                hi = z3.If(value < hi, value, hi)
            else:  # eq
                lo = z3.If(value > lo, value, lo)
                hi = z3.If(value + 1 < hi, value + 1, hi)
    count = z3.If(hi > lo, hi - lo, 0)
    if invariant:
        count = z3.If(z3.And(*invariant), count, 0)
    return count


def _mentions(e, sym) -> bool:
    if z3.eq(e, sym):
        return True
    return any(_mentions(c, sym) for c in e.children())


def _negate_cmp(atom):
    if not z3.is_app(atom) or len(atom.children()) != 2:
        return None
    a, b = atom.children()
    k = atom.decl().kind()
    table = {
        z3.Z3_OP_LT: lambda: a >= b,
        z3.Z3_OP_LE: lambda: a > b,
        z3.Z3_OP_GT: lambda: a <= b,
        z3.Z3_OP_GE: lambda: a < b,
    }
    return table[k]() if k in table else None


def _bound(atom, sym):
    """An atom ``a cmp b`` as ("lo"|"hi"|"eq", value) for sym; None if not linear."""
    if not z3.is_app(atom) or len(atom.children()) != 2:
        return None
    a, b = atom.children()
    k = atom.decl().kind()
    if k not in (z3.Z3_OP_LT, z3.Z3_OP_LE, z3.Z3_OP_GT, z3.Z3_OP_GE, z3.Z3_OP_EQ):
        return None
    lin = _linear_in(a - b, sym)
    if lin is None or lin[0] == 0:
        return None
    c, r = lin  # a - b == c * sym + r
    # c * sym + r  cmp  0
    if k == z3.Z3_OP_EQ:
        return "eq", (-r if c == 1 else r)
    if c == -1:  # -sym + r cmp 0  <=>  sym  cmp'  r
        k = {
            z3.Z3_OP_LT: z3.Z3_OP_GT,
            z3.Z3_OP_LE: z3.Z3_OP_GE,
            z3.Z3_OP_GT: z3.Z3_OP_LT,
            z3.Z3_OP_GE: z3.Z3_OP_LE,
        }[k]
    else:
        r = -r  # sym cmp -r
    if k == z3.Z3_OP_LT:
        return "hi", r
    if k == z3.Z3_OP_LE:
        return "hi", r + 1
    if k == z3.Z3_OP_GT:
        return "lo", r + 1
    return "lo", r


# -- the checker -------------------------------------------------------------------------


@dataclass
class SymcheckResult:
    """The report plus what was proven."""

    report: Report
    proven: list  # names of the properties proven for every shape
    symbols: dict  # name -> z3 symbol of each symbolic extent / scalar parameter


class _Checker:
    def __init__(self, func, assume, bounds, vtcm_capacity, num_threads, timeout_ms):
        self.func = func
        self.report = Report("hexagon-symcheck")
        self.symbols: dict = {}
        self.timeout_ms = timeout_ms
        self.vtcm_capacity = vtcm_capacity
        self.num_threads = num_threads
        env = {}
        for param in func.params:
            ty = param.ty
            if hasattr(ty, "shape") and hasattr(ty, "scope"):
                for dim in ty.shape:
                    if isinstance(dim, ir.Var) and _key(dim) not in env:
                        env[_key(dim)] = self._symbol(dim.name)
            elif _is_int(param):
                env[_key(param)] = self._symbol(param.name)
        self.assumptions = []
        for name, sym in self.symbols.items():
            lo, hi = bounds.get(name, bounds.get("*", (1, 1 << 16)))
            self.assumptions += [sym >= lo, sym <= hi]
        if assume is not None:
            extra = assume(dict(self.symbols))
            self.assumptions += list(extra) if isinstance(extra, (list, tuple)) else [extra]
        self.walker = _Walker(func, env)
        for param in func.params:
            ty = param.ty
            if hasattr(ty, "shape") and hasattr(ty, "scope"):
                self.walker.declare(param, ty)

    def _symbol(self, name):
        sym = z3.Int(name)
        self.symbols[name] = sym
        return sym

    # -- solving -------------------------------------------------------------------

    def solve(self, *constraints):
        s = z3.Solver()
        s.set("timeout", self.timeout_ms)
        s.add(*self.assumptions)
        s.add(*constraints)
        result = s.check()
        return result, (s.model() if result == z3.sat else None)

    def witness(self, model, extra: Mapping | None = None) -> dict:
        out = {
            name: model.eval(sym, model_completion=True).as_long()
            for name, sym in self.symbols.items()
        }
        for label, sym in (extra or {}).items():
            out[label] = model.eval(sym, model_completion=True).as_long()
        return out

    def ranges(self, loops):
        out = []
        for loop in loops:
            out += [loop.sym >= loop.begin, loop.sym < loop.end]
            if loop.step != 1:
                out.append((loop.sym - loop.begin) % loop.step == 0)
        return out

    def fail(self, kind, message, model, site, extra=None, tainted=False, **details):
        cex = self.witness(model, extra)
        where = render(site.node) if site is not None else ""
        status = "review" if tainted else None
        text = f"{message}; counterexample {cex}" + (f" at `{where}`" if where else "")
        if tainted:
            text += " (depends on memory contents; may be spurious)"
        self.report.add(kind, text, status=status, counterexample=cex, **details)

    def unknown(self, what):
        self.report.add(
            "unsupported", f"symcheck could not decide {what} (solver timeout or unknown)"
        )

    # -- property 1: bounds ---------------------------------------------------------

    def check_bounds(self):
        ok = True
        for site in self.walker.sites:
            ctx = self.ranges(site.loops) + site.path
            if site.kind in ("load", "store"):
                last = len(site.dma["dims"]) - 1
                for k, (index, extent) in enumerate(site.dma["dims"]):
                    top = index + (site.dma["lanes"] - 1 if k == last else 0)
                    res, model = self.solve(*ctx, z3.Or(index < 0, top >= extent))
                    if res == z3.sat:
                        ok = False
                        self.fail(
                            "out_of_bounds",
                            f"{site.kind} of {site.tensor.name} indexes dimension {k} outside "
                            f"[0, extent)",
                            model,
                            site,
                            {**self._loop_labels(site.loops), "index": index, "extent": extent},
                            site.tainted,
                        )
                        break
                    if res == z3.unknown:
                        ok = False
                        self.unknown(f"the bounds of `{render(site.node)}`")
            elif site.kind == "vmem store":
                t = site.tensor
                res, model = self.solve(
                    *ctx,
                    z3.Or(site.offset < 0, site.offset + 128 > t.nbytes, site.offset % 128 != 0),
                )
                if res == z3.sat:
                    ok = False
                    self.fail(
                        "out_of_bounds",
                        f"vmem store into {t.name} is unaligned or leaves the tensor",
                        model,
                        site,
                        {**self._loop_labels(site.loops), "offset": site.offset},
                        site.tainted,
                    )
            elif site.kind == "push":
                ok &= self._check_push(site, ctx)
        return ok

    def _check_push(self, site, ctx):
        d = site.dma
        nrows, row = d["nrows"], d["row_size"]
        ok = True
        labels = self._loop_labels(site.loops)
        for role in ("src", "dst"):
            tensor, offset, stride = d[role]
            last = offset + (nrows - 1) * stride + row
            res, model = self.solve(
                *ctx, nrows > 0, row > 0, z3.Or(offset < 0, last > tensor.nbytes)
            )
            if res == z3.sat:
                ok = False
                self.fail(
                    "out_of_bounds",
                    f"DMA {role} rows leave {tensor.name}",
                    model,
                    site,
                    {**labels, "first_byte": offset, "end_byte": last, "nbytes": tensor.nbytes},
                    site.tainted,
                )
        limits = z3.Or(
            nrows > dma.MAX_NROWS,
            row > dma.MAX_ROW_SIZE,
            d["dst"][2] > dma.MAX_STRIDE,
            d["src"][2] > dma.MAX_STRIDE,
            nrows < 0,
            row < 0,
            z3.And(nrows > 1, d["dst"][2] < row),
        )
        res, model = self.solve(*ctx, limits)
        if res == z3.sat:
            ok = False
            self.fail(
                "dma_descriptor",
                "DMA descriptor out of range or destination rows overlap",
                model,
                site,
                {**labels, "nrows": nrows, "row_size": row, "dst_stride": d["dst"][2]},
                site.tainted,
            )
        return ok

    def _loop_labels(self, loops):
        return {loop.var_name: loop.sym for loop in loops}

    # -- property 2: VTCM ---------------------------------------------------------------

    def check_vtcm(self):
        total = z3.IntVal(0)
        for tensor in self.walker.tensors.values():
            if tensor.scope == "global.vtcm":
                total = total + tensor.nbytes * (self.num_threads if tensor.threaded else 1)
        res, model = self.solve(total > self.vtcm_capacity)
        if res == z3.sat:
            self.fail(
                "vtcm_capacity",
                f"VTCM tensors need more than {self.vtcm_capacity} B",
                model,
                None,
                {"vtcm_bytes": total},
            )
            return False
        if res == z3.unknown:
            self.unknown("the VTCM total")
            return False
        return True

    # -- property 3: DMA slots -------------------------------------------------------

    def check_dma(self):
        sites = self.walker.sites
        dmas = [s for s in sites if s.kind in ("push", "pop", "flush")]
        if not dmas:
            return True
        reasons = []
        for s in dmas:
            if s.threaded:
                reasons.append(f"DMA inside a parallel region at `{render(s.node)}`")
            elif len(s.loops) > 1:
                reasons.append(f"DMA nested in two loops at `{render(s.node)}`")
            elif s.guard_tainted:
                reasons.append(f"DMA guarded by memory contents at `{render(s.node)}`")
            elif s.kind == "flush" and s.path:
                reasons.append(f"conditional dma_flush at `{render(s.node)}`")
            elif s.loops and s.loops[0].step != 1:
                reasons.append(f"DMA loop with step {s.loops[0].step}")
        if any(s.threaded for s in sites):
            reasons.append("accesses inside a parallel region in a kernel with DMA")
        if reasons:
            for r in reasons:
                self.report.add("unsupported", f"symcheck cannot prove DMA ordering: {r}")
            return False
        self.dmas = dmas
        ok = True
        pushes = [s for s in dmas if s.kind == "push"]
        for push in pushes:
            for other in sites:
                if other.kind in ("pop", "flush"):
                    continue
                ok &= self._check_pair(push, other)
        for pop in [s for s in dmas if s.kind == "pop"]:
            ok &= self._check_pop(pop)
        ok &= self._check_exit()
        return ok

    def _copy(self, site, tag):
        """Rename the loop symbols of ``site`` with ``tag``: (substitution, loops)."""
        subst, loops = [], []
        for loop in site.loops:
            fresh = z3.Int(f"{loop.sym}{tag}")
            subst.append((loop.sym, fresh))
            loops.append(_Loop(fresh, loop.begin, loop.end, loop.step, loop.var_name + tag))
        return subst, loops

    def _sub(self, e, subst):
        return z3.substitute(e, *subst) if subst else e

    def _count(self, site, x_pos, x_outer, x_iter):
        """Executions of ``site`` (a DMA op) before program point (x_pos, x_outer, x_iter)."""
        path = site.path
        if not site.loops:
            if site.pos >= x_pos:
                return z3.IntVal(0)
            return z3.If(z3.And(*path), 1, 0) if path else z3.IntVal(1)
        loop = site.loops[0]
        if x_outer is not loop:
            if site.pos < x_pos:
                count = _interval(path, loop.sym, loop.begin, loop.end)
                if count is None:
                    raise _Unsupported(f"guard of `{render(site.node)}`")
                return count
            return z3.IntVal(0)
        count = _interval(path, loop.sym, loop.begin, x_iter)
        if count is None:
            raise _Unsupported(f"guard of `{render(site.node)}`")
        if site.pos < x_pos:
            g = [z3.substitute(p, (loop.sym, x_iter)) for p in path]
            count = count + (z3.If(z3.And(*g), 1, 0) if g else 1)
        return count

    def _totals(self, x_pos, x_outer, x_iter):
        """(pushes, retired) before a program point, as z3 Ints."""
        pushes = sum(
            (self._count(s, x_pos, x_outer, x_iter) for s in self.dmas if s.kind == "push"),
            z3.IntVal(0),
        )
        pops = sum(
            (self._count(s, x_pos, x_outer, x_iter) for s in self.dmas if s.kind == "pop"),
            z3.IntVal(0),
        )
        retired = pops
        for flush in [s for s in self.dmas if s.kind == "flush"]:
            # The latest execution of this flush before X.
            if flush.loops and flush.loops[0] is x_outer:
                it = x_iter if flush.pos < x_pos else x_iter - 1
                exists = it >= flush.loops[0].begin
            elif flush.loops:
                loop = flush.loops[0]
                if flush.pos > x_pos:
                    continue
                it = loop.end - 1
                exists = loop.end > loop.begin
            else:
                if flush.pos > x_pos:
                    continue
                it, exists = None, z3.BoolVal(True)
            f_outer = flush.loops[0] if flush.loops else None
            f_push, f_pop = self._totals_raw(flush.pos, f_outer, it)
            retired = z3.If(
                z3.And(exists, f_push + pops - f_pop > retired), f_push + pops - f_pop, retired
            )
        return pushes, retired

    def _totals_raw(self, x_pos, x_outer, x_iter):
        pushes = sum(
            (self._count(s, x_pos, x_outer, x_iter) for s in self.dmas if s.kind == "push"),
            z3.IntVal(0),
        )
        pops = sum(
            (self._count(s, x_pos, x_outer, x_iter) for s in self.dmas if s.kind == "pop"),
            z3.IntVal(0),
        )
        return pushes, pops

    def _check_pair(self, push, other):
        regions = []
        d = push.dma
        if other.kind == "push":
            if other is push:
                return True
            od = other.dma
            for p_role, p_write in (("dst", True), ("src", False)):
                for o_role, o_write in (("dst", True), ("src", False)):
                    if p_write or o_write:
                        regions.append((p_role, ("region", o_role, od), o_write))
        else:
            for p_role, p_write in (("dst", True), ("src", False)):
                if p_write or other.is_write:
                    regions.append((p_role, ("bytes", other), other.is_write))
        ok = True
        for p_role, target, o_write in regions:
            tensor_p = d[p_role][0]
            tensor_o = target[2][target[1]][0] if target[0] == "region" else target[1].tensor
            if tensor_p is not tensor_o:
                continue
            ok &= self._query_overlap(push, p_role, other, target, o_write)
        return ok

    def _query_overlap(self, push, p_role, other, target, o_write):
        p_sub, p_loops = self._copy(push, "@push")
        o_sub, o_loops = self._copy(other, "@at")
        ctx = self.ranges(p_loops) + self.ranges(o_loops)
        ctx += [self._sub(c, p_sub) for c in push.path]
        ctx += [self._sub(c, o_sub) for c in other.path]
        # The job's bytes.
        _, offset, stride = push.dma[p_role]
        offset, stride = self._sub(offset, p_sub), self._sub(stride, p_sub)
        nrows, row = self._sub(push.dma["nrows"], p_sub), self._sub(push.dma["row_size"], p_sub)
        r, c = z3.FreshInt("row"), z3.FreshInt("col")
        byte = offset + r * stride + c
        ctx += [r >= 0, r < nrows, c >= 0, c < row]
        # The other side's bytes.
        if target[0] == "region":
            _, o_role, od = target
            _, o_off, o_stride = od[o_role]
            o_off, o_stride = self._sub(o_off, o_sub), self._sub(o_stride, o_sub)
            o_nrows, o_row = self._sub(od["nrows"], o_sub), self._sub(od["row_size"], o_sub)
            r2, c2 = z3.FreshInt("row"), z3.FreshInt("col")
            ctx += [r2 >= 0, r2 < o_nrows, c2 >= 0, c2 < o_row, byte == o_off + r2 * o_stride + c2]
        else:
            o_off = self._sub(other.offset, o_sub)
            ctx += [byte >= o_off, byte < o_off + other.size]
        # In flight: pushed before `other`, and not yet retired there.
        try:
            p_iter = p_loops[0].sym if p_loops else None
            o_outer = other.loops[0] if other.loops else None
            o_iter = o_loops[0].sym if o_loops else None
            seq = self._totals_raw(push.pos, push.outer, p_iter)[0]  # jobs pushed before this one
            seq = self._sub(seq, p_sub) if p_sub else seq
            x_push, x_ret = self._totals(other.pos, o_outer, o_iter)
            x_push, x_ret = self._sub(x_push, o_sub), self._sub(x_ret, o_sub)
        except _Unsupported as err:
            self.report.add("unsupported", f"symcheck cannot prove DMA ordering: {err}")
            return False
        # The push loop symbol was renamed; rewrite counts that mention the original.
        if push.loops and other.loops and push.loops[0] is other.loops[0]:
            before = z3.Or(p_iter < o_iter, z3.And(p_iter == o_iter, push.pos < other.pos))
        elif push.loops and other.loops:
            before = z3.BoolVal(push.pos < other.pos)
        else:
            before = z3.BoolVal(push.pos < other.pos)
        ctx += [before, x_ret <= seq]
        res, model = self.solve(*ctx)
        if res == z3.unsat:
            return True
        if res == z3.unknown:
            self.unknown(f"DMA ordering of `{render(push.node)}`")
            return False
        labels = {}
        for loop in p_loops:
            labels[f"{loop.var_name.split('@')[0]} (push)"] = loop.sym
        for loop in o_loops:
            labels[f"{loop.var_name.split('@')[0]} (access)"] = loop.sym
        p_write = p_role == "dst"
        kind = ("write_" if p_write else "read_") + ("write" if o_write else "read")
        what = "the DMA job pushed at " if other.kind == "push" else ""
        self.fail(
            kind,
            f"the DMA job pushed at `{render(push.node)}` is still in flight when "
            f"{what}`{render(other.node)}` touches its "
            f"{'destination' if p_write else 'source'} {push.dma[p_role][0].name}",
            model,
            None,
            labels,
            push.tainted or other.tainted,
        )
        return False

    def _check_pop(self, pop):
        sub, loops = self._copy(pop, "@pop")
        outer = pop.loops[0] if pop.loops else None
        it = loops[0].sym if loops else None
        try:
            pushes, retired = self._totals(pop.pos, outer, it)
        except _Unsupported as err:
            self.report.add("unsupported", f"symcheck cannot prove DMA ordering: {err}")
            return False
        pushes, retired = self._sub(pushes, sub), self._sub(retired, sub)
        ctx = self.ranges(loops) + [self._sub(c, sub) for c in pop.path]
        res, model = self.solve(*ctx, retired >= pushes)
        if res == z3.sat:
            self.fail(
                "dma_pop_empty",
                f"dma_pop finds the queue empty at `{render(pop.node)}`",
                model,
                None,
                {loop.var_name.split("@")[0]: loop.sym for loop in loops},
            )
            return False
        return res == z3.unsat

    def _check_exit(self):
        end = 1 << 30
        pushes, retired = self._totals(end, None, None)
        res, model = self.solve(pushes > retired)
        if res == z3.sat:
            self.fail(
                "dma_outstanding_at_exit",
                "DMA jobs are still outstanding when the kernel ends",
                model,
                None,
                {"outstanding": pushes - retired},
            )
            return False
        return res == z3.unsat


def symcheck(
    func,
    *,
    bounds: Mapping | None = None,
    assume: Callable | None = None,
    target=None,
    vtcm_capacity: int | None = None,
    num_threads: int | None = None,
    timeout_ms: int = 10_000,
) -> SymcheckResult:
    """Prove bounds, VTCM and DMA-slot properties for every allowed shape.

    Parameters
    ----------
    func : PrimFunc
        The kernel.  Symbolic extents (``n = T.dynamic("n")`` used in
        ``T.Tensor((n, 256))``) and integer scalar parameters are the unknowns.
    bounds : dict, optional
        ``{name: (lo, hi)}`` inclusive bounds per unknown; ``"*"`` sets the
        default, which is ``(1, 65536)``.
    assume : callable, optional
        ``assume(symbols) -> list of z3 constraints`` for relations such as
        ``symbols["n"] % 4 == 0``.

    Returns
    -------
    SymcheckResult
        ``report`` has the findings (each failure carries a counterexample),
        ``proven`` lists the properties that hold for every allowed shape.
    """
    if z3 is None:
        raise ImportError("symcheck needs the z3-solver package")
    capacity = vtcm_capacity or _target_attr(func, target, "vtcm-capacity") or DEFAULT_VTCM_CAPACITY
    threads = num_threads or _target_attr(func, target, "num-cores") or DEFAULT_NUM_THREADS
    checker = _Checker(func, assume, dict(bounds or {}), capacity, threads, timeout_ms)
    proven = []
    try:
        checker.walker.walk(func.body)
    except _Unsupported as err:
        checker.report.add("unsupported", f"symcheck cannot model {err}")
        return SymcheckResult(checker.report, proven, checker.symbols)
    for what in checker.walker.unsupported:
        checker.report.add("unsupported", f"symcheck cannot model {what}")
    if checker.check_bounds() and not checker.walker.unsupported:
        proven.append("bounds")
    if checker.check_vtcm():
        proven.append("vtcm")
    if checker.check_dma() and not checker.walker.unsupported:
        proven.append("dma")
    return SymcheckResult(checker.report, proven, checker.symbols)
