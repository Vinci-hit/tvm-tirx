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
"""A CPU interpreter for TIRx Hexagon kernels.

It walks the IR of one ``PrimFunc`` with concrete inputs, like NumSim does for
CUDA kernels, but in Python and without transpiling.  It computes real values
(so outputs can be compared with a reference) and reports every memory access
and DMA event to :class:`~.hb.HBState` (so races can be found).

DMA timing model: a job reads its source when it is pushed and writes its
destination when it is popped.  This is the latest the hardware may write, so
a kernel that reads the destination too early sees stale data in the outputs
as well as a race in the report.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

from tvm_tirx import ir
from tvm_tirx.ir import prim

from .. import dma
from . import hvx_sem
from .hb import Allocation, Event, HBState, render
from .report import Report
from .threads import DEFAULT_NUM_THREADS, Context, Team


class Unsupported(Exception):
    """The run reached something the interpreter cannot model."""

    def __init__(self, message: str, node=None):
        super().__init__(message)
        self.node = node


class StepLimit(Exception):
    pass


class Stopped(Exception):
    """The run cannot continue after an error that is already in the report."""


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Return(Exception):
    pass


@dataclass(frozen=True)
class Pointer:
    alloc: Allocation
    offset: int  # bytes


@dataclass(frozen=True)
class TensorValue:
    """A tensor bound to its allocation: element ``idx`` lives at ``offset + dot(idx, strides)``."""

    alloc: Allocation
    shape: tuple
    dtype: np.dtype
    strides: tuple  # elements
    offset: int = 0  # elements

    def byte_offset(self, indices) -> int:
        return (
            self.offset + sum(i * s for i, s in zip(indices, self.strides))
        ) * self.dtype.itemsize


def np_dtype(dtype) -> np.dtype:
    """numpy dtype of a TIRx scalar dtype string."""
    name = str(dtype)
    if name == "bool":
        return np.dtype(np.bool_)
    try:
        return np.dtype(name)
    except TypeError as err:
        raise Unsupported(f"dtype {name} has no numpy equivalent") from err


def _row_major(shape) -> tuple:
    strides, acc = [], 1
    for extent in reversed(shape):
        strides.append(acc)
        acc *= extent
    return tuple(reversed(strides))


def _scalar_dtype(ty):
    dtype = str(getattr(ty, "dtype", ty))
    if "x" in dtype and not dtype.startswith("x"):
        base, _, lanes = dtype.rpartition("x")
        if lanes.isdigit():
            return base, int(lanes)
    return dtype, 1


_BINARY = {
    prim.Add: np.add,
    prim.Sub: np.subtract,
    prim.Mul: np.multiply,
    prim.Min: np.minimum,
    prim.Max: np.maximum,
    prim.EQ: np.equal,
    prim.NE: np.not_equal,
    prim.LT: np.less,
    prim.LE: np.less_equal,
    prim.GT: np.greater,
    prim.GE: np.greater_equal,
    prim.BitwiseAnd: np.bitwise_and,
    prim.BitwiseOr: np.bitwise_or,
    prim.BitwiseXor: np.bitwise_xor,
    prim.LShift: np.left_shift,
    prim.RShift: np.right_shift,
}

_MATH = {
    "prim.exp": np.exp,
    "prim.exp2": np.exp2,
    "prim.log": np.log,
    "prim.log2": np.log2,
    "prim.sqrt": np.sqrt,
    "prim.rsqrt": lambda x: (1 / np.sqrt(x)).astype(np.asarray(x).dtype),
    "prim.tanh": np.tanh,
    "prim.sigmoid": lambda x: (1 / (1 + np.exp(-x))).astype(np.asarray(x).dtype),
    "prim.fabs": np.abs,
    "prim.abs": np.abs,
    "prim.floor": np.floor,
    "prim.ceil": np.ceil,
    "prim.round": np.round,
    "prim.trunc": np.trunc,
    "prim.sin": np.sin,
    "prim.cos": np.cos,
}


class Interpreter:
    """Run one kernel on one hardware thread."""

    def __init__(
        self,
        func,
        report: Report,
        *,
        vtcm_capacity: int,
        queue_capacity: int = dma.DEFAULT_QUEUE_CAPACITY,
        max_steps: int = 50_000_000,
        num_threads: int = DEFAULT_NUM_THREADS,
    ):
        self.func = func
        self.num_threads = num_threads
        self.report = report
        self.vtcm_capacity = vtcm_capacity
        self.queue_capacity = queue_capacity
        self.max_steps = max_steps
        self.steps = 0
        self.hb = HBState(self._on_race)
        self.allocs: list[Allocation] = []
        self._tls = threading.local()
        self.main = Context(env={}, thread=self.hb.new_actor("thread", "main thread"))
        self.set_context(self.main)
        self.pushes = 0
        self.vtcm_used = 0
        self._seen: set = set()

    # -- per-thread state ----------------------------------------------------

    def set_context(self, ctx: Context) -> None:
        """Make ``ctx`` the state of the calling Python thread."""
        self._tls.ctx = ctx

    @property
    def ctx(self) -> Context:
        return self._tls.ctx

    @property
    def env(self) -> dict:
        return self._tls.ctx.env

    @property
    def thread(self):
        return self._tls.ctx.thread

    @property
    def queue(self) -> deque:
        return self._tls.ctx.queue

    @property
    def _stmt(self):
        return self._tls.ctx.stmt

    @_stmt.setter
    def _stmt(self, stmt):
        self._tls.ctx.stmt = stmt

    def finish_thread(self, ctx: Context) -> None:
        """Checks at the end of a thread: its DMA queue must be empty."""
        if ctx.queue:
            self.report.add(
                "dma_outstanding_at_exit",
                f"{len(ctx.queue)} DMA job(s) of {ctx.thread.name} are still outstanding when "
                f"it finishes; the oldest was pushed at `{_where(ctx.queue[0]['node'])}`",
                hint="Every dma_push needs a dma_pop, or a dma_flush before the thread ends. "
                "Each hardware thread has its own queue.",
            )

    def barrier_error(self, message: str, node) -> None:
        self._once("barrier_mismatch", f"{message} (at `{_where(node)}`)")

    # -- memory ------------------------------------------------------------

    def allocate(self, name: str, scope: str, nbytes: int, init: np.ndarray | None = None):
        data = np.zeros(nbytes, dtype=np.uint8)
        initialized = np.zeros(nbytes, dtype=bool)
        if init is not None:
            data[:] = np.frombuffer(np.ascontiguousarray(init).tobytes(), dtype=np.uint8)
            initialized[:] = True
        alloc = Allocation(len(self.allocs), name, scope, nbytes, data, initialized)
        self.allocs.append(alloc)
        if scope == "global.vtcm":
            # The code generator puts each VTCM tensor at a 128-byte aligned offset.
            self.vtcm_used += -(-nbytes // 128) * 128
            if self.vtcm_used > self.vtcm_capacity:
                self.report.add(
                    "vtcm_capacity",
                    f"VTCM allocations reach {self.vtcm_used} B after `{name}`, "
                    f"over the capacity of {self.vtcm_capacity} B",
                    alloc=name,
                    hint="Shrink tiles or reuse VTCM buffers; the capacity comes from the target.",
                )
        return alloc

    def tensor_type_layout(self, ty, node=None):
        shape = tuple(self.eval_int(s) for s in ty.shape)
        layout = getattr(ty, "layout", None)
        if layout is not None and not ty.has_default_layout():
            raise Unsupported(f"tensor layout {layout} is not row-major", node)
        return shape, np_dtype(ty.dtype), _row_major(shape)

    # -- races and findings --------------------------------------------------

    def _on_race(self, kind, first: Event, second: Event, alloc, lo, hi):
        key = (kind, first.op, first.where, second.op, second.where, alloc.name)
        if key in self._seen:
            return
        self._seen.add(key)
        hint = (
            "Two hardware threads touch the same bytes with no barrier between them; "
            "add T.cpu_parallel_barrier() or give each thread its own range."
        )
        if first.actor.kind == "dma" or second.actor.kind == "dma":
            hint = (
                "A DMA job's memory belongs to the job from dma_push until the dma_pop or "
                "dma_flush that retires it; touch it only after that. Another thread also "
                "needs a barrier after that pop."
            )
        self.report.add(
            kind,
            f"{alloc.name} bytes [{lo}, {hi}): {first.op} by {_who(first.actor)} and "
            f"{second.op} by {_who(second.actor)} are not ordered",
            first=str(first),
            second=str(second),
            tensor=alloc.name,
            scope=alloc.scope,
            hint=hint,
        )

    def _once(self, kind, message, **details):
        key = (kind, message)
        if key not in self._seen:
            self._seen.add(key)
            self.report.add(kind, message, **details)

    def _check_bounds(self, alloc, intervals, node, what):
        clipped = []
        for s, e in intervals:
            if s < 0 or e > alloc.nbytes:
                self._once(
                    "out_of_bounds",
                    f"{what} touches bytes [{s}, {e}) of {alloc.name}, which has {alloc.nbytes} B",
                    where=_where(node),
                )
            s, e = max(s, 0), min(e, alloc.nbytes)
            if e > s:
                clipped.append((s, e))
        return clipped

    def _access(self, actor, alloc, intervals, is_write, op, node):
        intervals = self._check_bounds(alloc, intervals, node, f"{actor.name} {op}")
        if not is_write:
            for s, e in intervals:
                if not alloc.initialized[s:e].all():
                    self._once(
                        "uninitialized_read",
                        f"{op} of {alloc.name} reads bytes nothing has written, "
                        f"at `{_where(node)}`",
                    )
                    break
        self.hb.access(actor, alloc, intervals, is_write, Event(actor, op, node))
        return intervals

    # -- running -------------------------------------------------------------

    def run(self, inputs: dict):
        for param in self.func.params:
            self.bind_param(param, inputs)
        try:
            self.exec(self.func.body)
        except _Return:
            pass
        self.finish_thread(self.main)

    def bind_param(self, param, inputs):
        name = param.name
        ty = param.ty
        if name not in inputs:
            raise ValueError(f"missing input for parameter {name!r}")
        value = inputs[name]
        if hasattr(ty, "shape") and hasattr(ty, "scope"):
            array = np.asarray(value)
            # A symbolic extent such as ``n`` in ``T.Tensor((n, 256))`` takes its value
            # from the input array.
            for dim, extent in zip(ty.shape, array.shape):
                if isinstance(dim, ir.Var) and _key(dim) not in self.env:
                    self.env[_key(dim)] = np_dtype(dim.ty.dtype).type(extent)
            shape, dtype, strides = self.tensor_type_layout(ty)
            if tuple(array.shape) != shape or array.dtype != dtype or array.ndim != len(shape):
                raise ValueError(
                    f"input {name!r} must be {dtype}{list(shape)}, "
                    f"got {array.dtype}{list(array.shape)}"
                )
            scope = str(ty.scope)
            alloc = self.allocate(name, scope, array.nbytes, init=array)
            self.env[_key(param)] = TensorValue(alloc, shape, dtype, strides)
        else:
            self.env[_key(param)] = value

    def outputs(self) -> dict:
        """The final contents of every tensor parameter, as numpy arrays."""
        out = {}
        for param in self.func.params:
            value = self.env.get(_key(param))
            if isinstance(value, TensorValue):
                out[param.name] = value.alloc.data.view(value.dtype).reshape(value.shape).copy()
        return out

    def _step(self):
        self.steps += 1
        if self.steps > self.max_steps:
            raise StepLimit()

    def exec(self, stmt):  # pylint: disable=too-many-branches
        self._step()
        if isinstance(stmt, ir.SeqStmt):
            for s in stmt.seq:
                self.exec(s)
            return
        self._stmt = stmt
        if isinstance(stmt, ir.Bind):
            self.env[_key(stmt.var)] = self.bind_value(stmt.var, stmt.value)
        elif isinstance(stmt, ir.For):
            begin, end, step = (self.eval_int(x) for x in (stmt.begin, stmt.end, stmt.step))
            iters = range(begin, end, step)
            ctx = self.ctx
            if int(stmt.kind) == int(ir.ForKind.PARALLEL):
                if ctx.team is None:  # a bare parallel loop launches its own team
                    self.launch(stmt, lambda _ctx: self.exec(stmt))
                    return
                if ctx.in_parallel_loop:
                    raise Unsupported("nested parallel loops", stmt)
                iters = ctx.team.chunk(ctx.worker, begin, end, step)
                ctx.in_parallel_loop = True
                try:
                    self._loop(stmt, iters)
                finally:
                    ctx.in_parallel_loop = False
                return
            self._loop(stmt, iters)
        elif isinstance(stmt, ir.RegionStmt) and stmt.op.name == "tirx.parallel_launch":
            if self.ctx.team is not None:
                raise Unsupported("nested parallel_launch", stmt)
            self.launch(stmt, lambda _ctx: self.exec(stmt.body))
        elif isinstance(stmt, ir.While):
            while bool(self.eval(stmt.condition)):
                self._step()
                try:
                    self.exec(stmt.body)
                except _Break:
                    break
                except _Continue:
                    continue
        elif isinstance(stmt, ir.If):
            if bool(self.eval(stmt.condition)):
                self.exec(stmt.then_case)
            elif stmt.else_case is not None:
                self.exec(stmt.else_case)
        elif isinstance(stmt, ir.Evaluate):
            value = stmt.value
            if dma.is_dma_call(value):
                self.exec_dma(value, stmt)
            elif isinstance(value, ir.Call) and value.op.name == "tirx.cpu_parallel_barrier":
                self.exec_barrier(stmt)
            else:
                self.eval(value)
        elif isinstance(stmt, ir.TensorStore):
            self.exec_store(stmt)
        elif isinstance(stmt, ir.AssertStmt):
            if not bool(self.eval(stmt.condition)):
                self._once("assert_failed", f"assertion failed: `{_where(stmt)}`")
        elif isinstance(stmt, ir.Break):
            raise _Break()
        elif isinstance(stmt, ir.Continue):
            raise _Continue()
        elif isinstance(stmt, ir.Return):
            raise _Return()
        else:
            raise Unsupported(f"statement {type(stmt).__name__}", stmt)

    def _loop(self, stmt, iters):
        key = _key(stmt.var)
        dtype = np_dtype(stmt.var.ty.dtype)
        for i in iters:
            self.env[key] = dtype.type(i)
            try:
                self.exec(stmt.body)
            except _Break:
                break
            except _Continue:
                continue

    # -- threads -------------------------------------------------------------

    def launch(self, node, body) -> None:
        """Run ``body`` on a team of hardware threads, then join them."""
        parent = self.ctx
        Team(self, parent, self.num_threads, node).run(body)
        self.set_context(parent)

    def exec_barrier(self, stmt) -> None:
        ctx = self.ctx
        if ctx.team is None:
            self._once(
                "barrier_mismatch",
                f"cpu_parallel_barrier at `{_where(stmt)}` is not inside a parallel_launch "
                "region; there are no other threads to wait for",
            )
            return
        if ctx.in_parallel_loop:
            self._once(
                "barrier_mismatch",
                f"cpu_parallel_barrier at `{_where(stmt)}` is inside a parallel loop; workers "
                "with no iterations never reach it (codegen rejects this)",
            )
        ctx.team.barrier(ctx, stmt)

    def bind_value(self, var, value):
        if isinstance(value, ir.Call) and value.op.name == "tirx.alloc_tensor":
            ty = value.ty
            shape, dtype, strides = self.tensor_type_layout(ty, value)
            nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            worker = self.ctx.worker
            name = var.name if worker is None else f"{var.name} (thread {worker})"
            alloc = self.allocate(name, str(ty.scope), nbytes)
            return TensorValue(alloc, shape, dtype, strides)
        return self.eval(value)

    # -- tensors -----------------------------------------------------------

    def tensor(self, expr) -> TensorValue:
        value = self.eval(expr)
        if not isinstance(value, TensorValue):
            raise Unsupported(f"{expr} is not a tensor the harness allocated", expr)
        return value

    def element(self, tensor_expr, index_exprs, node):
        """Resolve tensor[indices] to (tensor, byte offset, lanes)."""
        tensor = self.tensor(tensor_expr)
        indices = [self.eval(i) for i in index_exprs]
        lanes = 1
        flat = []
        for k, i in enumerate(indices):
            arr = np.asarray(i)
            if arr.ndim == 1:
                # A Ramp index: only contiguous innermost ramps are modeled.
                if k != len(indices) - 1 or arr.size < 1 or np.any(np.diff(arr) != 1):
                    raise Unsupported("non-contiguous vector index", node)
                lanes = int(arr.size)
                flat.append(int(arr[0]))
            else:
                flat.append(int(arr))
        if len(flat) != len(tensor.shape):
            raise Unsupported(f"{len(flat)} indices for a {len(tensor.shape)}-d tensor", node)
        for k, (i, extent) in enumerate(zip(flat, tensor.shape)):
            last = i + (lanes - 1 if k == len(flat) - 1 else 0)
            if i < 0 or last >= extent:
                self._once(
                    "out_of_bounds",
                    f"index {flat} is outside {tensor.alloc.name}{list(tensor.shape)} "
                    f"at `{_where(node)}`",
                )
                raise Stopped()
        return tensor, tensor.byte_offset(flat), lanes

    def exec_store(self, stmt):
        tensor, offset, lanes = self.element(stmt.dest, stmt.indices, stmt)
        value = np.asarray(self.eval(stmt.value)).astype(tensor.dtype)
        if value.size not in (1, lanes):
            raise Unsupported("store of a vector whose lanes do not match the index", stmt)
        value = np.broadcast_to(value, (lanes,))
        size = lanes * tensor.dtype.itemsize
        self._access(self.thread, tensor.alloc, [(offset, offset + size)], True, "store", stmt)
        tensor.alloc.data[offset : offset + size] = np.frombuffer(
            np.ascontiguousarray(value).tobytes(), dtype=np.uint8
        )
        tensor.alloc.initialized[offset : offset + size] = True

    def load(self, expr):
        node = self._stmt
        tensor, offset, lanes = self.element(expr.source, expr.indices, expr)
        size = lanes * tensor.dtype.itemsize
        self._access(self.thread, tensor.alloc, [(offset, offset + size)], False, "load", node)
        values = tensor.alloc.data[offset : offset + size].view(tensor.dtype)
        return values[0] if lanes == 1 else values.copy()

    # -- DMA -----------------------------------------------------------------

    def pointer(self, expr) -> Pointer:
        if isinstance(expr, ir.Call) and expr.op.name == "tirx.address_of":
            (arg,) = expr.args
            if isinstance(arg, ir.TensorLoad):
                tensor, offset, _ = self.element(arg.source, arg.indices, expr)
                return Pointer(tensor.alloc, offset)
        value = self.eval(expr)
        if isinstance(value, Pointer):
            return value
        raise Unsupported(f"pointer {expr} does not resolve to a tensor", expr)

    def exec_dma(self, call, stmt):
        kind = dma.describe(call).kind
        if kind == "push":
            self.dma_push(call, stmt)
        elif kind == "pop":
            if not self.queue:
                self._once(
                    "dma_pop_empty",
                    f"dma_pop at `{_where(stmt)}` has no outstanding DMA job to wait for",
                    hint="Count pushes and pops on every path; each push is popped exactly once.",
                )
                return
            self.dma_retire(self.queue.popleft())
        elif kind == "wait":
            keep = self.eval_int(call.args[0])
            if keep < 0:
                raise Unsupported(f"dma_wait with a negative count {keep}", call)
            while len(self.queue) > keep:
                self.dma_retire(self.queue.popleft())
        else:
            while self.queue:
                self.dma_retire(self.queue.popleft())

    def dma_push(self, call, stmt):
        dst = self.pointer(call.args[0])
        src = self.pointer(call.args[1])
        dst_stride, src_stride, row_size, nrows = (self.eval_int(a) for a in call.args[2:])
        problems = []
        if min(dst_stride, src_stride, row_size, nrows) < 0:
            problems.append("a negative size or stride")
        if nrows > dma.MAX_NROWS:
            problems.append(f"nrows {nrows} > {dma.MAX_NROWS}")
        if row_size > dma.MAX_ROW_SIZE:
            problems.append(f"row_size {row_size} > {dma.MAX_ROW_SIZE}")
        for name, value in (("dst_stride", dst_stride), ("src_stride", src_stride)):
            if value > dma.MAX_STRIDE:
                problems.append(f"{name} {value} > {dma.MAX_STRIDE}")
        if nrows > 1 and dst_stride < row_size:
            problems.append(f"dst_stride {dst_stride} < row_size {row_size} (rows overlap)")
        if problems:
            self._once(
                "dma_descriptor",
                f"dma_push at `{_where(stmt)}`: " + "; ".join(problems),
            )
        nrows, row_size = max(nrows, 0), max(row_size, 0)
        src_rows = [
            (src.offset + r * src_stride, src.offset + r * src_stride + row_size)
            for r in range(nrows)
        ]
        dst_rows = [
            (dst.offset + r * dst_stride, dst.offset + r * dst_stride + row_size)
            for r in range(nrows)
        ]

        self.pushes += 1
        job = self.hb.fork(self.thread, "dma", f"DMA job #{self.pushes} of {self.thread.name}")
        src_rows = self._access(job, src.alloc, src_rows, False, "dma read", stmt)
        dst_rows = self._access(job, dst.alloc, dst_rows, True, "dma write", stmt)
        payload = b"".join(src.alloc.data[s:e].tobytes() for s, e in src_rows)
        for s, e in dst_rows:  # the bytes will be written; reads after the pop are fine
            dst.alloc.initialized[s:e] = True
        self.queue.append(
            {"job": job, "dst": dst.alloc, "rows": dst_rows, "payload": payload, "node": stmt}
        )
        if len(self.queue) > self.queue_capacity - 1:
            self._once(
                "dma_queue_overflow",
                f"{len(self.queue)} DMA jobs outstanding at `{_where(stmt)}`; the queue holds "
                f"{self.queue_capacity - 1}",
            )

    def dma_retire(self, entry):
        payload = np.frombuffer(entry["payload"], dtype=np.uint8)
        pos = 0
        for s, e in entry["rows"]:
            entry["dst"].data[s:e] = payload[pos : pos + (e - s)]
            pos += e - s
        self.hb.join(self.thread, entry["job"])

    # -- expressions ---------------------------------------------------------

    def eval_int(self, expr) -> int:
        return int(self.eval(expr))

    def eval(self, expr):  # pylint: disable=too-many-return-statements,too-many-branches
        if isinstance(expr, (int, float, bool)):
            return expr
        if isinstance(expr, ir.IntImm):
            return np_dtype(expr.ty.dtype).type(expr.value)
        if isinstance(expr, ir.FloatImm):
            return np_dtype(expr.ty.dtype).type(expr.value)
        if isinstance(expr, ir.Var):
            key = _key(expr)
            if key not in self.env:
                raise Unsupported(f"variable {expr.name} has no value", expr)
            return self.env[key]
        if isinstance(expr, ir.TensorLoad):
            return self.load(expr)
        op = _BINARY.get(type(expr))
        if op is not None:
            a, b = self.eval(expr.a), self.eval(expr.b)
            with np.errstate(all="ignore"):
                return self._typed(op(a, b), expr)
        if isinstance(expr, (prim.Div, prim.Mod, prim.FloorDiv, prim.FloorMod)):
            return self._divmod(expr)
        if isinstance(expr, prim.And):
            return np.logical_and(self.eval(expr.a), self.eval(expr.b))
        if isinstance(expr, prim.Or):
            return np.logical_or(self.eval(expr.a), self.eval(expr.b))
        if isinstance(expr, prim.Not):
            return np.logical_not(self.eval(expr.a))
        if isinstance(expr, prim.BitwiseNot):
            return np.invert(self.eval(expr.a))
        if isinstance(expr, prim.Cast):
            with np.errstate(all="ignore"):
                return self._typed(self.eval(expr.value), expr)
        if isinstance(expr, prim.Select):
            c = self.eval(expr.condition)
            return np.where(c, self.eval(expr.true_value), self.eval(expr.false_value))[()]
        if isinstance(expr, prim.Ramp):
            base, stride = self.eval_int(expr.base), self.eval_int(expr.stride)
            lanes = int(expr.lanes)
            return np.arange(lanes, dtype=np.int64) * stride + base
        if isinstance(expr, prim.Broadcast):
            value = self.eval(expr.value)
            return np.full(int(expr.lanes), value, dtype=np.asarray(value).dtype)
        if isinstance(expr, prim.Let):
            self.env[_key(expr.var)] = self.eval(expr.value)
            return self.eval(expr.body)
        if isinstance(expr, ir.Call):
            return self.eval_call(expr)
        raise Unsupported(f"expression {type(expr).__name__}", expr)

    def _typed(self, value, expr):
        base, _ = _scalar_dtype(expr.ty)
        dtype = np_dtype(base)
        arr = np.asarray(value).astype(dtype)
        return arr[()] if arr.ndim == 0 else arr

    def _divmod(self, expr):
        a, b = self.eval(expr.a), self.eval(expr.b)
        base, _ = _scalar_dtype(expr.ty)
        dtype = np_dtype(base)
        if dtype.kind == "f":
            with np.errstate(all="ignore"):
                if isinstance(expr, (prim.Div,)):
                    return self._typed(np.true_divide(a, b), expr)
                if isinstance(expr, prim.FloorDiv):
                    return self._typed(np.floor_divide(a, b), expr)
                return self._typed(np.mod(a, b), expr)
        if np.any(np.asarray(b) == 0):
            raise Unsupported(f"integer division by zero in `{expr}`", expr)
        a64, b64 = np.asarray(a).astype(np.int64), np.asarray(b).astype(np.int64)
        if isinstance(expr, prim.FloorDiv):
            out = np.floor_divide(a64, b64)
        elif isinstance(expr, prim.FloorMod):
            out = np.mod(a64, b64)
        else:  # truncating, as in C
            q = np.trunc(a64 / b64).astype(np.int64)
            out = q if isinstance(expr, prim.Div) else a64 - q * b64
        return self._typed(out, expr)

    def eval_call(self, call):
        name = call.op.name if isinstance(call.op, ir.Op) else str(call.op)
        if name in _MATH:
            (x,) = (self.eval(a) for a in call.args)
            with np.errstate(all="ignore"):
                return self._typed(_MATH[name](x), call)
        if name == "prim.pow":
            a, b = (self.eval(x) for x in call.args)
            return self._typed(np.power(a, b), call)
        if name == "prim.if_then_else":
            c, t, f = call.args
            return self.eval(t) if bool(self.eval(c)) else self.eval(f)
        if name == "prim.likely":
            return self.eval(call.args[0])
        if name == "tirx.address_of":
            return self.pointer(call)
        if name == "tirx.reinterpret":
            return self._from_bytes(hvx_sem.raw(self.eval(call.args[0])), call)
        if dma.is_dma_call(call):
            raise Unsupported("a DMA call used as a value", call)
        if name.startswith(("tirx.hvx.", "tirx.hexagon.")):
            return self.eval_hvx(name.split(".", 2)[2], call)
        raise Unsupported(f"op {name}", call)

    # -- HVX -----------------------------------------------------------------

    def eval_hvx(self, short, call):
        entry = _HVX_ENTRIES.get(short)
        if entry is None:
            raise Unsupported(f"op {call.op.name}", call)
        if short in hvx_sem.NO_EFFECT:
            return None
        if short in hvx_sem.STORES:
            return self.hvx_store(call, negate=hvx_sem.STORES[short])
        supported, missing = hvx_sem.table()
        fn = supported.get(short)
        if fn is None:
            reason = missing.get(short, "no semantics")
            raise Unsupported(f"op {call.op.name} ({reason})", call)
        args = []
        for operand, arg in zip(entry.operands, call.args):
            if operand.llvm == "ptr":
                args.append(self.pointer(arg))
            else:
                args.append(self.eval(arg))
        try:
            with np.errstate(all="ignore"):
                out = fn(*args)
        except hvx_sem.NoSemantics as err:
            raise Unsupported(f"op {call.op.name} ({err})", call) from err
        return self._from_bytes(out, call)

    def _from_bytes(self, value, expr):
        """Reinterpret a numpy result as the IR type of ``expr``."""
        base, lanes = _scalar_dtype(expr.ty)
        arr = np.asarray(value)
        if base == "bool":
            return arr.astype(bool).reshape(-1)
        dtype = np_dtype(base)
        if lanes == 1:
            if arr.dtype == dtype and arr.size == 1:
                return dtype.type(arr.reshape(-1)[0])
            if arr.dtype == np.bool_ or arr.nbytes != dtype.itemsize:
                raise Unsupported(f"{arr.nbytes}-byte result for scalar type {base}", expr)
            return np.ascontiguousarray(arr).reshape(-1).view(np.uint8).view(dtype)[0]
        out = np.ascontiguousarray(arr).reshape(-1).view(np.uint8).view(dtype)
        if out.size != lanes:
            raise Unsupported(f"{arr.nbytes}-byte result for type {base}x{lanes}", expr)
        return out

    def hvx_store(self, call, negate):
        q, ptr_expr, value = call.args
        mask = hvx_sem.pred(self.eval(q))
        if negate:
            mask = ~mask
        data = hvx_sem.raw(self.eval(value))
        ptr = self.pointer(ptr_expr)
        offset = ptr.offset
        if offset % hvx_sem.VBYTES:
            self._once(
                "hvx_unaligned",
                f"vmem store at `{_where(self._stmt)}` uses byte offset {offset} of "
                f"{ptr.alloc.name}, which is not a multiple of 128; the hardware ignores the "
                "low 7 address bits and stores to the aligned address below",
            )
            offset -= offset % hvx_sem.VBYTES
        runs = _runs(mask)
        intervals = [(offset + s, offset + e) for s, e in runs]
        intervals = self._access(self.thread, ptr.alloc, intervals, True, "vmem store", self._stmt)
        for s, e in intervals:
            ptr.alloc.data[s:e] = data[s - offset : e - offset]
            ptr.alloc.initialized[s:e] = True
        return None


def _who(actor) -> str:
    return actor.name


def _runs(mask) -> list:
    """Contiguous runs of True in a boolean array, as (start, end) pairs."""
    padded = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist()))


def _hvx_entries():
    from ..hvx.table import ENTRIES  # pylint: disable=import-outside-toplevel

    return {e.name: e for e in ENTRIES}


_HVX_ENTRIES = _hvx_entries()


def _key(var):
    """Hashable identity of an IR variable (its object handle)."""
    return var.__chandle__()


def _where(node) -> str:
    return render(node)
