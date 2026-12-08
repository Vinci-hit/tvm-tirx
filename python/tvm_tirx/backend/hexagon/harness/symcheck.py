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
   DMA job between its ``dma_push`` and the pop, flush or wait that retires it;
   no ``dma_pop`` finds the queue empty; the queue is empty at the end.

How property 3 works: in llama.cpp-style pipelines the DMA operations sit in
one or two loops (or at top level), guarded by conditions such as
``b + 1 < nb``.  Then the number of pushes and pops executed before any
program point has a closed form in the loop indices, and job ``#n`` is in
flight at point X iff it was pushed before X and fewer than ``n + 1`` jobs
were retired before X.  Each (job, access) pair becomes one satisfiability
query over two symbolic iterations (the push and the access).

Branches are paths: an ``if``/``else`` with one push in each branch (a real
copy, or a dummy ``nrows = 0`` job in the last iteration, as in llama.cpp's
``dma_pipe``) counts one job per iteration.  ``dma_wait(n)`` retires all but
the newest ``n`` jobs; when it follows pops in the same loop, the retired
count is under-estimated, which can only add spurious reports.

Two nested loops make those counts products such as ``r * nk``, which Z3
cannot reliably decide.  symcheck first proves (linearly) that the queue
gains the same number of jobs in every outer iteration except the first and
the last; counts are then taken relative to the push's outer iteration,
with separate cases for an access in the same, the next, or a later outer
iteration.

Hardware threads: in a ``T.parallel_launch`` region (or a bare
``T.parallel`` loop) each worker has its own queue, and a parallel loop runs
the worker's chunk of iterations.  The checks above run per worker, with the
worker index symbolic.  In addition, a DMA job of one worker and any access
or job of another worker to the same shared bytes, in the same phase
between barriers, are reported as a race; tensors allocated inside the
region are private to each worker.  A job must not be in flight across a
barrier or when the region starts, and every worker's queue must be empty
when the region ends.

What is not covered (reported as ``incomplete``, never as proven):

* DMA operations nested three loops deep, two-deep nests on one queue whose
  per-iteration job count is not steady, or ones whose inner range depends
  on the outer index;
* conditions that are not a conjunction of comparisons linear in the loop
  variable with coefficient 1, conditional ``dma_flush`` / ``dma_wait``, and
  ``dma_wait(n)`` whose ``n`` changes from one iteration to the next;
* barriers inside loops or conditions, nested parallel loops;
* indices or conditions that depend on memory contents (they are treated as
  unknown; a counterexample that relies on one is reported as ``review``).
  A thread index read back from memory is such a value: use the
  ``T.parallel`` loop variable instead.

Races between plain loads and stores of different threads (no DMA involved)
are not checked here; :func:`~.api.run` finds them for one input.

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


_NAMES = itertools.count()


def _fresh_int(hint):
    """A new symbol; names restart for every symcheck call, so runs are repeatable."""
    return z3.Int(f"{hint}!{next(_NAMES)}")


def _fresh_bool(hint):
    return z3.Bool(f"{hint}!{next(_NAMES)}")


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
    begin: object  # the iterations one worker runs (a chunk, for a parallel loop)
    end: object
    step: int
    var_name: str
    full_begin: object = None  # the whole iteration space
    full_end: object = None
    start_pos: int = 0  # program positions just before and just after the body
    end_pos: int = 0

    def __post_init__(self):
        if self.full_begin is None:
            self.full_begin, self.full_end = self.begin, self.end


@dataclass(eq=False)
class _Region:
    """A team of hardware threads: a ``parallel_launch`` or a bare parallel loop.

    Every worker runs the region with its own DMA queue; ``worker`` is the
    symbolic index of one of them.
    """

    worker: object  # z3 Int
    start: int  # program positions of the region's entry and exit
    end: int = 0
    barriers: list = field(default_factory=list)  # positions of its barriers
    node: object = None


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

    kind: str  # "load", "store", "vmem store", "push", "pop", "flush", "wait"
    node: object
    pos: int  # program order within one iteration / at top level
    loops: list  # enclosing _Loop records, outermost first
    path: list  # z3 Bool conditions
    tainted: bool
    threaded: bool
    guard_tainted: bool = False
    region: _Region | None = None  # None: the launching (main) thread
    phase: int = 0  # barriers of the region passed before this site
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
        self.region: _Region | None = None
        self.regions: list[_Region] = []
        self.phase = 0
        self.in_parallel_loop = False
        self.num_threads = 1
        self.loop_ids = itertools.count()
        self.unsupported: list[str] = []

    # -- expressions -----------------------------------------------------------

    def fresh(self, hint):
        self.taint_count += 1
        return _fresh_int(hint)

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
            return (_fresh_bool("mem") if str(e.ty.dtype) == "bool" else self.fresh("mem")), True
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
            if name in ("tirx.hexagon.hmx_push", "tirx.hexagon.hmx_pop"):
                raise _Unsupported(f"{name}: the HMX queue is checked by the interpreter only")
            if name.startswith(("tirx.hvx.vgather", "tirx.hvx.vscatter")):
                # Data-dependent addresses: bounds are checked per run by the interpreter.
                raise _Unsupported(f"{name}: gather/scatter addresses come from vector data")
            if str(e.ty.dtype) == "bool":
                return _fresh_bool("call"), True
            return self.fresh("call"), True
        if isinstance(e, (prim.Ramp, prim.Broadcast)):
            return self.fresh("vec"), True
        # Floats and anything else: walk the operands for their accesses.
        for attr in ("a", "b", "value", "condition", "true_value", "false_value"):
            sub = getattr(e, attr, None)
            if isinstance(sub, ir.Expr):
                self.expr(sub)
        if str(getattr(e.ty, "dtype", "")) == "bool":
            return _fresh_bool("val"), True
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
            region=self.region,
            phase=self.phase,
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
        if kind == "wait":
            keep, tainted = self.expr(call.args[0])
            self._site(kind, stmt, tainted, dma={"keep": keep})
            return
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
            parallel = int(stmt.kind) == int(ir.ForKind.PARALLEL)
            if parallel and self.in_parallel_loop:
                self.unsupported.append(f"nested parallel loops at `{render(stmt)}`")
                return
            if parallel and self.region is None:
                # A bare parallel loop launches its own team.
                self.enter_region(stmt)
                try:
                    self.walk(stmt)
                finally:
                    self.exit_region()
                return
            if parallel:
                if loop.step != 1:
                    self.unsupported.append(f"parallel loop with step at `{render(stmt)}`")
                    return
                # Worker w runs the w-th contiguous chunk, as threads.Team.chunk.
                n = self.num_threads
                per = (end - begin + (n - 1)) / n
                w = self.region.worker
                loop.begin = begin + w * per
                loop.end = z3.If(end < begin + (w + 1) * per, end, begin + (w + 1) * per)
            self.env[_key(stmt.var)] = sym
            self.loops.append(loop)
            self.in_parallel_loop |= parallel
            self.pos += 1
            loop.start_pos = self.pos
            try:
                self.walk(stmt.body)
            finally:
                self.loops.pop()
                if parallel:
                    self.in_parallel_loop = False
            self.pos += 1
            loop.end_pos = self.pos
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
            value = stmt.value
            if isinstance(value, ir.Call) and getattr(value.op, "name", "") == (
                "tirx.cpu_parallel_barrier"
            ):
                self.barrier(stmt)
            elif dma.is_dma_call(stmt.value):
                self.dma_op(stmt.value, stmt)
            else:
                self.expr(stmt.value)
        elif isinstance(stmt, ir.TensorStore):
            self.expr(stmt.value)
            self.access(stmt.dest, stmt.indices, True, "store", stmt)
        elif isinstance(stmt, ir.RegionStmt) and stmt.op.name == "tirx.parallel_launch":
            if self.region is not None:
                self.unsupported.append(f"nested parallel_launch at `{render(stmt)}`")
                return
            self.enter_region(stmt)
            try:
                self.walk(stmt.body)
            finally:
                self.exit_region()
        elif isinstance(stmt, ir.AssertStmt):
            pass
        else:
            self.unsupported.append(f"statement {type(stmt).__name__} at `{render(stmt)}`")

    def enter_region(self, node):
        self.pos += 1
        region = _Region(z3.Int(f"thread#{len(self.regions)}"), self.pos, node=node)
        self.regions.append(region)
        self.region, self.threaded, self.phase = region, True, 0

    def exit_region(self):
        self.pos += 1
        self.region.end = self.pos
        self.region, self.threaded, self.phase = None, False, 0

    def barrier(self, stmt):
        """A barrier splits the region into phases; only top-level barriers are modeled."""
        if self.region is None or self.loops or self.path:
            self.unsupported.append(
                f"barrier outside the top level of a parallel region at `{render(stmt)}`"
            )
            return
        self.pos += 1
        self.region.barriers.append(self.pos)
        self.phase += 1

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
class _Rel:
    """Counting relative to iteration ``base`` of a steady loop (see _Checker._rel)."""

    loop: _Loop
    base: object
    d: int
    v: dict  # id(site) -> executions in the loop's iterations before ``base``
    lemma: list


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
        self.walker.num_threads = num_threads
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
        self._last = constraints
        return result, (s.model() if result == z3.sat else None)

    def smallest(self, model, extra):
        """Re-solve the last satisfiable query for the smallest shape, then loop indices.

        A counterexample with n = 2 is easier to read and to replay than one
        with n = 65536.  Falls back to ``model`` if the optimizer gives up.
        """
        terms = [list(self.symbols.values())]
        terms.append(
            [
                v
                for v in (extra or {}).values()
                if z3.is_const(v) and z3.is_int(v) and not z3.is_int_value(v)
            ]
        )
        opt = z3.Optimize()
        opt.set("timeout", min(self.timeout_ms, 2000))
        opt.add(*self.assumptions)
        opt.add(*self._last)
        for group in terms:
            if group:
                opt.minimize(z3.Sum(*group))
        if opt.check() == z3.sat:
            return opt.model()
        return model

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
        for loop in loops:  # the whole iteration space, over every thread
            out += [loop.sym >= loop.full_begin, loop.sym < loop.full_end]
            if loop.step != 1:
                out.append((loop.sym - loop.full_begin) % loop.step == 0)
        return out

    def fail(self, kind, message, model, site, extra=None, tainted=False, **details):
        cex = self.witness(self.smallest(model, extra), extra)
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
                # Each tensor sits at a 128-byte aligned offset of the arena (codegen).
                padded = (tensor.nbytes + 127) / 128 * 128
                total = total + padded * (self.num_threads if tensor.threaded else 1)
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
        dmas = [s for s in sites if s.kind in ("push", "pop", "flush", "wait")]
        if not dmas:
            return True
        reasons = []
        for s in dmas:
            if len(s.loops) > 2:
                reasons.append(f"DMA nested in more than two loops at `{render(s.node)}`")
            elif s.guard_tainted:
                reasons.append(f"DMA guarded by memory contents at `{render(s.node)}`")
            elif s.kind in ("flush", "wait") and s.path:
                reasons.append(f"conditional dma_{s.kind} at `{render(s.node)}`")
            elif s.kind == "wait" and (
                s.tainted or any(_mentions(s.dma["keep"], loop.sym) for loop in s.loops)
            ):
                reasons.append(f"dma_wait count that varies at `{render(s.node)}`")
            elif any(loop.step != 1 for loop in s.loops):
                reasons.append(f"DMA loop with a step at `{render(s.node)}`")
        if reasons:
            for r in reasons:
                self.report.add("unsupported", f"symcheck cannot prove DMA ordering: {r}")
            return False
        self.dmas = dmas
        try:
            return self._check_dma(sites)
        except _Unsupported as err:
            self.report.add("unsupported", f"symcheck cannot prove DMA ordering: {err}")
            return False

    def _check_dma(self, sites):
        ok = True
        self.steady = {region: self._steady(region) for region in [None, *self.walker.regions]}
        for push in [s for s in self.dmas if s.kind == "push"]:
            for other in sites:
                if other.kind in ("pop", "flush"):
                    continue
                if other.region is push.region and other is not push:
                    ok &= self._check_pair(push, other, cross=False)
                if (
                    push.region is not None
                    and other.region is push.region
                    and other.phase == push.phase
                ):
                    ok &= self._check_pair(push, other, cross=True)
        for pop in [s for s in self.dmas if s.kind == "pop"]:
            ok &= self._check_pop(pop)
        ok &= self._check_exit()
        for region in self.walker.regions:
            ok &= self._check_region(region)
        return ok

    # -- program points and counts ---------------------------------------------------

    def _instance(self, site, tag, worker=None):
        """Fresh loop symbols for one execution of ``site``.

        Returns (substitution, iteration symbols, constraints).  With
        ``worker``, the region's worker symbol is replaced too (another thread).
        """
        subst = []
        if worker is not None and site.region is not None:
            subst.append((site.region.worker, worker))
        iters, ctx = [], []
        for loop in site.loops:
            fresh = z3.Int(f"{loop.sym}{tag}")
            begin, end = self._sub(loop.begin, subst), self._sub(loop.end, subst)
            subst.append((loop.sym, fresh))
            iters.append(fresh)
            ctx += [fresh >= begin, fresh < end]
        ctx += [self._sub(c, subst) for c in site.path]
        ctx += self._worker_range(site.region, subst)
        return subst, iters, ctx

    def _worker_range(self, region, subst=()):
        if region is None:
            return []
        w = self._sub(region.worker, list(subst))
        return [w >= 0, w < self.num_threads]

    def _sub(self, e, subst):
        return z3.substitute(e, *subst) if subst else e

    def _domain(self, region):
        """The DMA operations on one queue: the main thread's, or one worker's."""
        return [s for s in self.dmas if s.region is region]

    def _count(self, site, pos, loops, iters, rel=None, skip_first=False):
        """Executions of ``site`` before the point ``pos`` in iteration ``iters`` of ``loops``.

        With ``rel`` (see :meth:`_rel`), executions in the steady loop's
        iterations before ``rel.base`` are the symbol ``rel.v[site]``.
        """
        if rel is not None and site.loops and site.loops[0] is rel.loop:
            loop = rel.loop
            if pos < loop.start_pos:
                return z3.IntVal(0)
            total = rel.v[id(site)]
            for j in range(rel.d):
                total = total + self._full(site, rel.base + j)
            if loops and loops[0] is loop:
                total = total + self._count(site, pos, loops, iters, skip_first=True)
            return total
        common = 0
        while common < min(len(site.loops), len(loops)) and site.loops[common] is loops[common]:
            common += 1
        total = z3.IntVal(0)
        # Executions in an earlier iteration of the d-th shared loop.
        for d in range(1 if skip_first else 0, common):
            fix = [(site.loops[j].sym, iters[j]) for j in range(d)]
            specs = [(site.loops[d].sym, self._sub(site.loops[d].begin, fix), iters[d])]
            specs += [
                (lp.sym, self._sub(lp.begin, fix), self._sub(lp.end, fix))
                for lp in site.loops[d + 1 :]
            ]
            total = total + self._nest(site, [self._sub(p, fix) for p in site.path], specs)
        # Executions in the current iteration of every shared loop.
        if site.pos < pos:
            fix = [(site.loops[j].sym, iters[j]) for j in range(common)]
            specs = [
                (lp.sym, self._sub(lp.begin, fix), self._sub(lp.end, fix))
                for lp in site.loops[common:]
            ]
            total = total + self._nest(site, [self._sub(p, fix) for p in site.path], specs)
        return total

    def _full(self, site, r):
        """Executions of ``site`` in iteration ``r`` of its outermost loop."""
        fix = [(site.loops[0].sym, r)]
        specs = [
            (lp.sym, self._sub(lp.begin, fix), self._sub(lp.end, fix)) for lp in site.loops[1:]
        ]
        return self._nest(site, [self._sub(p, fix) for p in site.path], specs)

    # -- steady loops ----------------------------------------------------------------------
    #
    # A job count over two nested loops is (outer iterations) x (inner count),
    # a product of two unknowns that Z3 often cannot decide.  Pipelines avoid
    # it: the queue gains the same number of jobs in every outer iteration
    # except the first and the last.  _steady proves that (a linear query);
    # then counts are taken relative to the start of one outer iteration
    # `base`, and the product only appears as the queue occupancy there,
    # which has a closed form.

    def _steady(self, region):
        """The outer loop of the 2-deep DMA nest on ``region``'s queue, if it is steady."""
        domain = self._domain(region)
        outer = {id(s.loops[0]): s.loops[0] for s in domain if len(s.loops) == 2}
        if len(outer) != 1:
            return None
        (loop,) = outer.values()
        if any(s.kind in ("flush", "wait") and s.loops and s.loops[0] is loop for s in domain):
            return None
        r = _fresh_int(f"{loop.var_name}~")
        try:
            net = self._net(domain, loop, r)
        except _Unsupported:
            return None
        res, _ = self.solve(
            *self._worker_range(region), r >= loop.begin + 1, r <= loop.end - 2, net != 0
        )
        return loop if res == z3.unsat else None

    def _net(self, domain, loop, r):
        """Jobs pushed minus jobs popped during iteration ``r`` of ``loop``."""
        net = z3.IntVal(0)
        for s in domain:
            if s.loops and s.loops[0] is loop and s.kind in ("push", "pop"):
                count = self._full(s, r)
                net = net + count if s.kind == "push" else net - count
        return net

    def _rel(self, region, base, d=0):
        """Counting relative to the start of iteration ``base`` of the steady loop.

        The point the counts are for is in iteration ``base + d`` (or after the
        loop, with ``base + d`` its end).  Returns None if ``region`` has no
        steady loop.
        """
        loop = self.steady.get(region)
        if loop is None:
            return None
        domain = self._domain(region)
        v = {id(s): _fresh_int(f"done[{s.kind}]") for s in domain if s.loops and s.loops[0] is loop}
        lo, hi = loop.begin, loop.end
        occupancy = self._net(domain, loop, lo) + z3.If(
            z3.And(base == hi, hi - 1 > lo), self._net(domain, loop, hi - 1), 0
        )
        gained = sum(
            (v[id(s)] if s.kind == "push" else -v[id(s)] for s in domain if id(s) in v),
            z3.IntVal(0),
        )
        lemma = [x >= 0 for x in v.values()]
        lemma.append(z3.Implies(base <= lo, z3.And(*[x == 0 for x in v.values()])))
        lemma.append(z3.Implies(base > lo, gained == occupancy))
        return _Rel(loop, base, d, v, lemma)

    def _point_rel(self, region, pos, loops, iters):
        """The relative counting for one point, or None for absolute counting."""
        loop = self.steady.get(region)
        if loop is None:
            return None
        if loops and loops[0] is loop:
            return self._rel(region, iters[0])
        if pos > loop.end_pos:
            return self._rel(region, loop.end)
        return None

    def _nest(self, site, path, specs):
        """How often ``path`` holds over the loop nest ``specs`` [(sym, lo, hi)], at most 2 deep."""
        if not specs:
            return z3.If(z3.And(*path), 1, 0) if path else z3.IntVal(1)
        if len(specs) == 1:
            sym, lo, hi = specs[0]
            count = _interval(path, sym, lo, hi)
            if count is None:
                raise _Unsupported(f"the guard of `{render(site.node)}`")
            return count
        (outer, lo_o, hi_o), (inner, lo_i, hi_i) = specs
        if _mentions(lo_i, outer) or _mentions(hi_i, outer):
            raise _Unsupported(
                f"an inner loop whose range depends on the outer one, around `{render(site.node)}`"
            )
        atoms = [a for p in path for a in _atoms(z3.simplify(p))]
        inner_count = _interval([a for a in atoms if _mentions(a, inner)], inner, lo_i, hi_i)
        outer_count = _interval([a for a in atoms if not _mentions(a, inner)], outer, lo_o, hi_o)
        if inner_count is None or outer_count is None or _mentions(inner_count, outer):
            raise _Unsupported(f"the guard of `{render(site.node)}`")
        return outer_count * inner_count

    def _latest(self, flush, pos, loops, iters):
        """The latest execution of ``flush`` before a point: (iters, exists), or None."""
        common = 0
        while common < min(len(flush.loops), len(loops)) and flush.loops[common] is loops[common]:
            common += 1
        if flush.pos < pos:
            base, exists = list(iters[:common]), z3.BoolVal(True)
        elif common == 0:
            return None
        elif common == 1:
            base, exists = [iters[0] - 1], iters[0] - 1 >= flush.loops[0].begin
        else:
            l0, l1 = flush.loops[:2]
            if _mentions(l1.begin, l0.sym) or _mentions(l1.end, l0.sym):
                raise _Unsupported(f"dma_flush in a triangular loop at `{render(flush.node)}`")
            same = iters[1] - 1 >= l1.begin
            base = [z3.If(same, iters[0], iters[0] - 1), z3.If(same, iters[1] - 1, l1.end - 1)]
            exists = z3.Or(same, z3.And(iters[0] - 1 >= l0.begin, l1.end > l1.begin))
        for loop in flush.loops[common:]:
            fix = [(lp.sym, v) for lp, v in zip(flush.loops, base)]
            begin, end = self._sub(loop.begin, fix), self._sub(loop.end, fix)
            exists = z3.And(exists, end > begin)
            base.append(end - 1)
        return base, exists

    def _totals(self, region, pos, loops, iters, rel=None):
        """(jobs pushed, jobs retired) on ``region``'s queue before a point."""
        domain = self._domain(region)
        pushes, pops = self._raw(domain, pos, loops, iters, rel)
        retired = pops
        for flush in [s for s in domain if s.kind in ("flush", "wait")]:
            latest = self._latest(flush, pos, loops, iters)
            if latest is None:
                continue
            f_iters, exists = latest
            f_push, f_pop = self._raw(domain, flush.pos, flush.loops, f_iters, rel)
            # Everything pushed before the flush (all but the newest `keep`, for a wait) is
            # retired; each later pop retires one more.
            keep = flush.dma["keep"] if flush.kind == "wait" else 0
            after = f_push - keep + pops - f_pop
            retired = z3.If(z3.And(exists, after > retired), after, retired)
        return pushes, retired

    def _raw(self, domain, pos, loops, iters, rel=None):
        pushes = sum(
            (self._count(s, pos, loops, iters, rel) for s in domain if s.kind == "push"),
            z3.IntVal(0),
        )
        pops = sum(
            (self._count(s, pos, loops, iters, rel) for s in domain if s.kind == "pop"),
            z3.IntVal(0),
        )
        return pushes, pops

    # -- pairs ---------------------------------------------------------------------------

    def _check_pair(self, push, other, cross):
        regions = []
        d = push.dma
        if other.kind == "push":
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
            if tensor_p is not tensor_o or (cross and tensor_p.threaded):
                continue  # different tensors, or each thread has its own copy
            ok &= self._query_overlap(push, p_role, other, target, o_write, cross)
        return ok

    def _query_overlap(self, push, p_role, other, target, o_write, cross):
        p_sub, p_iters, ctx = self._instance(push, "@push")
        other_worker = _fresh_int("thread") if cross else None
        o_sub, o_iters, o_ctx = self._instance(other, "@at", other_worker)
        ctx += o_ctx
        # The job's bytes.
        _, offset, stride = push.dma[p_role]
        offset, stride = self._sub(offset, p_sub), self._sub(stride, p_sub)
        nrows, row = self._sub(push.dma["nrows"], p_sub), self._sub(push.dma["row_size"], p_sub)
        r, c = _fresh_int("row"), _fresh_int("col")
        byte = offset + r * stride + c
        ctx += [r >= 0, r < nrows, c >= 0, c < row]
        # The other side's bytes.
        if target[0] == "region":
            _, o_role, od = target
            _, o_off, o_stride = od[o_role]
            o_off, o_stride = self._sub(o_off, o_sub), self._sub(o_stride, o_sub)
            o_nrows, o_row = self._sub(od["nrows"], o_sub), self._sub(od["row_size"], o_sub)
            r2, c2 = _fresh_int("row"), _fresh_int("col")
            ctx += [r2 >= 0, r2 < o_nrows, c2 >= 0, c2 < o_row, byte == o_off + r2 * o_stride + c2]
        else:
            o_off = self._sub(other.offset, o_sub)
            ctx += [byte >= o_off, byte < o_off + other.size]
        if cross:
            # Another thread in the same phase: nothing orders the two, whatever the queue.
            ctx.append(other_worker != push.region.worker)
        if cross:
            res, model = self.solve(*ctx)
        else:
            # Same queue: the job is in flight, i.e. pushed before `other` and not yet retired.
            ctx.append(self._before(push, p_iters, other, o_iters))
            res, model = self._in_flight(push, p_iters, other, o_iters, ctx)
        if res == z3.unsat:
            return True
        if res == z3.unknown:
            self.unknown(f"the DMA ordering of `{render(push.node)}`")
            return False
        labels = {}
        if push.region is not None:
            labels["thread (push)"] = push.region.worker
        for loop, sym in zip(push.loops, p_iters):
            labels[f"{loop.var_name} (push)"] = sym
        if push.region is not None:
            labels["thread (access)"] = other_worker if cross else push.region.worker
        for loop, sym in zip(other.loops, o_iters):
            labels[f"{loop.var_name} (access)"] = sym
        p_write = p_role == "dst"
        kind = ("write_" if p_write else "read_") + ("write" if o_write else "read")
        what = "the DMA job pushed at " if other.kind == "push" else ""
        touched = f"{'destination' if p_write else 'source'} {push.dma[p_role][0].name}"
        if cross:
            message = (
                f"the DMA job pushed at `{render(push.node)}` on one thread and {what}"
                f"`{render(other.node)}` on another thread touch its {touched} with no barrier "
                "between them"
            )
        else:
            message = (
                f"the DMA job pushed at `{render(push.node)}` is still in flight when "
                f"{what}`{render(other.node)}` touches its {touched}"
            )
        self.fail(kind, message, model, None, labels, push.tainted or other.tainted)
        return False

    def _in_flight(self, push, p_iters, other, o_iters, ctx):
        """Solve ``ctx`` plus "the job pushed at ``p_iters`` is not retired at ``other``"."""
        region = push.region
        domain = self._domain(region)

        def seq_at(rel):  # jobs pushed before this one
            return self._raw(domain, push.pos, push.loops, p_iters, rel)[0]

        def retired_at(pos, loops, iters, rel):
            return self._totals(region, pos, loops, iters, rel)[1]

        def absolute(extra):
            return self.solve(
                *ctx, *extra, retired_at(other.pos, other.loops, o_iters, None) <= seq_at(None)
            )

        loop = self.steady.get(region)
        if loop is None:
            return absolute([])
        p_in = bool(push.loops) and push.loops[0] is loop
        o_in = bool(other.loops) and other.loops[0] is loop
        o_after = not o_in and other.pos > loop.end_pos
        if not p_in:
            # Both points are counted from the same base: the other point's iteration, or
            # the end of the loop.
            rel = self._point_rel(region, other.pos, other.loops, o_iters)
            if rel is None:
                return absolute([])
            p_rel = rel if push.pos > loop.start_pos else None
            return self.solve(
                *ctx,
                *rel.lemma,
                retired_at(other.pos, other.loops, o_iters, rel) <= seq_at(p_rel),
            )
        if not (o_in or o_after):
            return absolute([])  # `other` runs before the loop: never after the push
        r_p = p_iters[0]
        # Split on how many iterations of the loop separate the push from `other`.
        if o_in:
            r_o = o_iters[0]
            exact = [(r_o == r_p, 0), (r_o == r_p + 1, 1)]
            later = r_o >= r_p + 2
        else:
            exact = [(r_p == loop.end - 1, 1), (r_p == loop.end - 2, 2)]
            later = r_p <= loop.end - 3
        for cond, d in exact:
            rel_p, rel_o = self._rel(region, r_p), None
            rel_o = _Rel(rel_p.loop, r_p, d, rel_p.v, rel_p.lemma)
            res, model = self.solve(
                *ctx,
                cond,
                *rel_p.lemma,
                retired_at(other.pos, other.loops, o_iters, rel_o) <= seq_at(rel_p),
            )
            if res != z3.unsat:
                return res, model
        # Two or more iterations later: the job is retired if it already is at the start of
        # iteration r_p + 2 (the retired count only grows).
        rel_p = self._rel(region, r_p)
        rel_2 = _Rel(rel_p.loop, r_p, 2, rel_p.v, rel_p.lemma)
        res, model = self.solve(
            *ctx,
            later,
            *rel_p.lemma,
            retired_at(loop.start_pos, [loop], [r_p + 2], rel_2) <= seq_at(rel_p),
        )
        if res == z3.unsat:
            return res, model
        return absolute([later])

    @staticmethod
    def _before(a, a_iters, b, b_iters):
        """Whether execution ``a_iters`` of site ``a`` precedes execution ``b_iters`` of ``b``."""
        common = 0
        while common < min(len(a.loops), len(b.loops)) and a.loops[common] is b.loops[common]:
            common += 1
        result = z3.BoolVal(a.pos < b.pos)
        for k in reversed(range(common)):
            result = z3.Or(a_iters[k] < b_iters[k], z3.And(a_iters[k] == b_iters[k], result))
        return result

    # -- queue states ----------------------------------------------------------------------

    def _check_pop(self, pop):
        _, iters, ctx = self._instance(pop, "@pop")
        rel = self._point_rel(pop.region, pop.pos, pop.loops, iters)
        pushes, retired = self._totals(pop.region, pop.pos, pop.loops, iters, rel)
        res, model = self.solve(*ctx, *(rel.lemma if rel else []), retired >= pushes)
        if res == z3.sat:
            labels = {loop.var_name: sym for loop, sym in zip(pop.loops, iters)}
            if pop.region is not None:
                labels = {"thread": pop.region.worker, **labels}
            self.fail(
                "dma_pop_empty",
                f"dma_pop finds the queue empty at `{render(pop.node)}`",
                model,
                None,
                labels,
            )
            return False
        if res == z3.unknown:
            self.unknown(f"whether `{render(pop.node)}` finds a job")
        return res == z3.unsat

    def _outstanding(self, region, pos):
        rel = self._point_rel(region, pos, [], [])
        pushes, retired = self._totals(region, pos, [], [], rel)
        lemma = rel.lemma if rel else []
        return self.solve(*self._worker_range(region), *lemma, pushes > retired), pushes - retired

    def _check_exit(self):
        (res, model), left = self._outstanding(None, 1 << 30)
        if res == z3.sat:
            self.fail(
                "dma_outstanding_at_exit",
                "DMA jobs are still outstanding when the kernel ends",
                model,
                None,
                {"outstanding": left},
            )
            return False
        return res == z3.unsat

    def _check_region(self, region):
        ok = True
        # Jobs of the launching thread must not be in flight while the workers run.
        (res, model), left = self._outstanding(None, region.start)
        if res != z3.unsat:
            self.report.add(
                "unsupported",
                f"symcheck cannot prove DMA ordering: DMA jobs of the launching thread may be "
                f"in flight when the parallel region at `{render(region.node)}` starts",
            )
            ok = False
        # A job in flight across a barrier would span two phases.
        for pos in region.barriers:
            (res, model), left = self._outstanding(region, pos)
            if res != z3.unsat:
                self.report.add(
                    "unsupported",
                    "symcheck cannot prove DMA ordering: a DMA job may be in flight across a "
                    f"barrier of the parallel region at `{render(region.node)}`",
                )
                ok = False
        (res, model), left = self._outstanding(region, region.end)
        if res == z3.sat:
            self.fail(
                "dma_outstanding_at_exit",
                f"DMA jobs of a thread are still outstanding when the parallel region at "
                f"`{render(region.node)}` ends",
                model,
                None,
                {"thread": region.worker, "outstanding": left},
            )
            ok = False
        return ok and res == z3.unsat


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
    global _NAMES  # pylint: disable=global-statement
    _NAMES = itertools.count()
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
