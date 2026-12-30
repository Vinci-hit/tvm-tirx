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
from dataclasses import dataclass, field

import numpy as np

from tvm_tirx import ir
from tvm_tirx.ir import prim

from .. import dma, hmx
from ..lite import hmx_ir as _hmx_ir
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


@dataclass
class _InlineHmxState:
    """Mutable HMX register file and staged VTCM writes during one inline ``hmx_task``."""

    job: object
    fp16_scale: np.ndarray = field(default_factory=lambda: np.ones(hmx.TILE, dtype=np.float32))
    fp16_bias: np.ndarray = field(default_factory=lambda: np.zeros(hmx.TILE, dtype=np.float32))
    fp16_acc: np.ndarray = field(
        default_factory=lambda: np.zeros((hmx.TILE, hmx.TILE), dtype=np.float32)
    )
    i8_shift: list = field(
        default_factory=lambda: [np.zeros(hmx.W8A8_COL_TILE, dtype=np.int64) for _ in range(4)]
    )
    i8_ib: list = field(
        default_factory=lambda: [np.zeros(hmx.W8A8_COL_TILE, dtype=np.int64) for _ in range(4)]
    )
    i8_acc: np.ndarray = field(
        default_factory=lambda: np.zeros((hmx.W8A8_ROW_TILE, 2 * hmx.W8A8_COL_TILE), dtype=np.int64)
    )
    #: Active W8A8 output half cursor: 0=primary (cols 0..31), 1=secondary (32..63), 2=drained.
    i8_half: int = 0
    shadow: dict = field(default_factory=dict)
    writes: list = field(default_factory=list)


@dataclass(frozen=True)
class Pointer:
    alloc: Allocation
    offset: int  # bytes


@dataclass(frozen=True)
class TensorValue:
    """A tensor bound to its allocation: element ``idx`` lives at ``byte_offset``."""

    alloc: Allocation
    shape: tuple
    dtype: np.dtype
    strides: tuple  # elements
    offset: int = 0  # elements
    byte_offset_base: int = 0  # bytes

    def byte_offset(self, indices) -> int:
        return (
            self.byte_offset_base
            + (self.offset + sum(i * s for i, s in zip(indices, self.strides)))
            * self.dtype.itemsize
        )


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
        fill: int = 0,
    ):
        self.func = func
        self.num_threads = num_threads
        #: The byte every allocation without an initial value starts with.
        self.fill = fill
        #: Where the run read bytes nothing had written (at most a few sites).
        self.uninit_reads: list[str] = []
        self._uninit_seen: set = set()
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
        #: The chip's one HMX job queue, oldest first: any thread may push or pop.
        self.hmx_jobs: deque = deque()
        #: One byte every hmx_push / hmx_pop writes, so unordered users of the queue race.
        self._hmx_queue: Allocation | None = None
        #: Active inline HMX task register state while interpreting an ``hmx_task``.
        self._hmx_state: _InlineHmxState | None = None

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
        """Checks at the end of a thread: its DMA queue and gather/scatter unit must be drained."""
        if ctx.vtcm_pending:
            first = ctx.vtcm_pending[0]
            self.report.add(
                "scatter_unreleased",
                f"{len(ctx.vtcm_pending)} vscatter/vgather operation(s) of {ctx.thread.name} are "
                f"still outstanding when it finishes; the oldest is the {first['kind']} at "
                f"`{_where(first['node'])}`",
                hint="Call T.hexagon.scatter_release(addr) after the scatters and gathers, before "
                "their bytes are DMA-ed, read by scalar code, or the kernel returns.",
            )
            for entry in ctx.vtcm_pending:
                self._apply_scatter(entry)
            ctx.vtcm_pending.clear()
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
        data = np.full(nbytes, self.fill, dtype=np.uint8)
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
        if alloc is self._hmx_queue:
            self.report.add(
                "hmx_queue_race",
                f"{first.op} by {_who(first.actor)} and {second.op} by {_who(second.actor)} use "
                "the HMX job queue with no barrier between them",
                first=str(first),
                second=str(second),
                hint="The chip has one HMX unit with one job queue, and the runtime does not "
                "lock it: push and pop every HMX job from one worker (`with hxl.leader():`), "
                "or put a barrier between workers that take turns.",
            )
            return
        kinds = {first.actor.kind, second.actor.kind}
        if "hmx" in kinds:
            hint = (
                "An HMX job reads its tiles at hmx_push and writes its output until the "
                "hmx_pop that retires it: finish writing the operands before the push and "
                "touch the output only after the pop. A worker other than the one that pushes "
                "or pops also needs a barrier in between."
            )
        elif kinds & {"scatter", "gather"}:
            hint = (
                "vscatter and vgather run asynchronously; scalar code, DMA and other vector "
                "accesses of their bytes need T.hexagon.scatter_release(addr) first (only a "
                "vector load of a gather's destination waits by itself), and another thread "
                "also needs a barrier."
            )
        elif "dma" in kinds:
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
                written = alloc.initialized[s:e]
                if not written.all():
                    self._uninitialized(op, alloc, node, partial=bool(written.any()))
                    break
        self.hb.access(actor, alloc, intervals, is_write, Event(actor, op, node))
        return intervals

    def _uninitialized(self, op, alloc, node, partial):
        """Note a read of never-written bytes; ``api.run`` then checks that it does not matter.

        A vector load that also reads written bytes is the last vector of a row:
        its lanes past the row are padding by design (llama.cpp computes them and
        masks the store or the reduction).  Every other such read is also flagged
        for review.  Either way the outputs must not depend on those bytes; the
        second run with another fill byte checks exactly that.
        """
        key = (op, alloc.name, id(node), partial)
        if key in self._uninit_seen:
            return
        self._uninit_seen.add(key)
        site = f"{op} of {alloc.name} at `{_where(node)}`"
        if len(self.uninit_reads) < 4 and site not in self.uninit_reads:
            self.uninit_reads.append(site)
        if not (op == "vector load" and partial):
            self._once("uninitialized_read", f"{site} reads bytes nothing has written")

    # -- running -------------------------------------------------------------

    def _match_linear_dim(self, expr):
        offset, cur = 0, expr
        if isinstance(cur, prim.Add):
            if isinstance(cur.b, ir.IntImm):
                cur, offset = cur.a, int(cur.b.value)
            elif isinstance(cur.a, ir.IntImm):
                cur, offset = cur.b, int(cur.a.value)
            else:
                return None
        factor = 1
        if isinstance(cur, prim.Mul):
            if isinstance(cur.b, ir.IntImm) and int(cur.b.value) > 0:
                cur, factor = cur.a, int(cur.b.value)
            elif isinstance(cur.a, ir.IntImm) and int(cur.a.value) > 0:
                cur, factor = cur.b, int(cur.a.value)
            else:
                return None
        if isinstance(cur, ir.Var):
            return cur, factor, offset
        return None

    def run(self, inputs: dict):
        # 3-pass binding like TVMFFIABIBuilder: scalars + bare shape Vars first, then
        # linear `factor * var + offset` shape dimensions, then full tensor validation.
        tensor_params = []
        for param in self.func.params:
            if param.name not in inputs:
                raise ValueError(f"missing input for parameter {param.name!r}")
            if hasattr(param.ty, "shape") and hasattr(param.ty, "scope"):
                tensor_params.append((param, np.asarray(inputs[param.name])))
            else:
                self.env[_key(param)] = inputs[param.name]
        for param, array in tensor_params:
            for dim, extent in zip(param.ty.shape, array.shape):
                if isinstance(dim, ir.Var) and _key(dim) not in self.env:
                    self.env[_key(dim)] = np_dtype(dim.ty.dtype).type(extent)
        for param, array in tensor_params:
            for dim, extent in zip(param.ty.shape, array.shape):
                lin = self._match_linear_dim(dim)
                if lin is None:
                    continue
                var, factor, offset = lin
                if _key(var) not in self.env:
                    rem = int(extent) - offset
                    if rem < 0 or rem % factor != 0:
                        raise ValueError(
                            f"input {param.name!r} extent {extent} cannot satisfy {dim}"
                        )
                    self.env[_key(var)] = np_dtype(var.ty.dtype).type(rem // factor)
        for param, _ in tensor_params:
            self.bind_param(param, inputs)
        try:
            self.exec(self.func.body)
        except _Return:
            pass
        self.finish_thread(self.main)
        if self.hmx_jobs:
            first = self.hmx_jobs[0]
            self.report.add(
                "hmx_outstanding_at_exit",
                f"{len(self.hmx_jobs)} HMX job(s) are still outstanding when the kernel returns; "
                f"the oldest was pushed by {first['by']} at `{_where(first['node'])}`",
                hint="Every hmx_push needs an hmx_pop before its output is used or the kernel "
                "returns.",
            )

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
            ann = stmt.annotations if stmt.annotations is not None else {}
            if ann.get(_hmx_ir.HMX_TASK_ATTR):
                self._exec_hmx_task(stmt)
                return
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
            elif hmx.is_hmx_call(value):
                self.exec_hmx(value, stmt)
            elif (
                isinstance(value, ir.Call)
                and value.op.name == "tirx.call_extern"
                and value.args
                and isinstance(value.args[0], ir.StringImm)
                and _hmx_ir.is_inline_hmx_op(str(value.args[0].value))
            ):
                self._exec_inline_hmx_op(value, stmt)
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
        if isinstance(value, ir.Call) and value.op.name == "tirx.decl_tensor":
            ptr = self.pointer(value.args[0])
            ty = value.ty_args[0] if value.ty_args else value.ty
            shape, dtype, strides = self.tensor_type_layout(ty, value)
            nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            if ptr.offset < 0 or ptr.offset + nbytes > len(ptr.alloc.data):
                self._once(
                    "out_of_bounds",
                    f"decl_tensor {var.name} [{ptr.offset}..{ptr.offset + nbytes}) leaves "
                    f"{ptr.alloc.name} ({len(ptr.alloc.data)} B) at `{_where(self._stmt)}`",
                )
                raise Stopped()
            return TensorValue(ptr.alloc, shape, dtype, strides, byte_offset_base=ptr.offset)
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
        if lanes > 1 and self.ctx.vtcm_pending:
            self.vector_load_waits_for_gathers(tensor.alloc, offset, offset + size)
        op = "vector load" if lanes > 1 else "load"
        self._access(self.thread, tensor.alloc, [(offset, offset + size)], False, op, node)
        values = tensor.alloc.data[offset : offset + size].view(tensor.dtype)
        return values[0] if lanes == 1 else values.copy()

    # -- DMA -----------------------------------------------------------------

    def pointer(self, expr) -> Pointer:
        if isinstance(expr, ir.Call) and expr.op.name == "tirx.reinterpret":
            return self.pointer(expr.args[0])  # an address as an int32, for vgather/vscatter
        if isinstance(expr, ir.Call) and expr.op.name == "tirx.tensor_data_ptr":
            tensor = self.tensor(expr.args[0])
            return Pointer(
                tensor.alloc,
                tensor.byte_offset_base + tensor.offset * tensor.dtype.itemsize,
            )
        if isinstance(expr, ir.Call) and expr.op.name == "tirx.ptr_byte_offset":
            base = self.pointer(expr.args[0])
            return Pointer(base.alloc, base.offset + self.eval_int(expr.args[1]))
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
        self._access(job, src.alloc, src_rows, False, "dma read", stmt)
        self._access(job, dst.alloc, dst_rows, True, "dma write", stmt)
        # A row that leaves either tensor has been reported; the job moves the
        # bytes of it that exist on both sides, so the run can go on.
        moved, chunks = [], []
        for (src_at, _), (dst_at, _) in zip(src_rows, dst_rows):
            first = max(0, -src_at, -dst_at)
            last = min(row_size, src.alloc.nbytes - src_at, dst.alloc.nbytes - dst_at)
            if last > first:
                moved.append((dst_at + first, dst_at + last))
                chunks.append(src.alloc.data[src_at + first : src_at + last].tobytes())
        for s, e in moved:  # the bytes will be written; reads after the pop are fine
            dst.alloc.initialized[s:e] = True
        self.queue.append(
            {
                "job": job,
                "dst": dst.alloc,
                "rows": moved,
                "payload": b"".join(chunks),
                "node": stmt,
            }
        )
        if len(self.queue) > self.queue_capacity - 1:
            self._once(
                "dma_queue_overflow",
                f"{len(self.queue)} DMA jobs outstanding at `{_where(stmt)}`; the queue holds "
                f"{self.queue_capacity - 1}",
            )

    # -- HMX ------------------------------------------------------------------
    #
    # An HMX job is an asynchronous actor like a DMA job: it reads its operands
    # at the push and writes its output at the pop that retires it.  The chip
    # has one HMX unit and one job queue: any thread may push or pop (the pop
    # retires the oldest job of the whole queue), but the queue lives in plain
    # memory, so every push and pop also writes one byte that stands for it.
    # Two threads that use it with no barrier between them race on that byte.

    def _use_hmx_queue(self, op: str, stmt) -> None:
        if self._hmx_queue is None:
            self._hmx_queue = self.allocate("HMX queue", "hmx", 1)
        self._access(self.thread, self._hmx_queue, [(0, 1)], True, op, stmt)

    def exec_hmx(self, call, stmt):
        if call.op.same_as(hmx.HMX_POP):
            self._use_hmx_queue("hmx_pop", stmt)
            if not self.hmx_jobs:
                self._once(
                    "hmx_pop_empty",
                    f"hmx_pop at `{_where(stmt)}` has no outstanding HMX job to wait for",
                    hint="Each hmx_push is popped exactly once, in order.",
                )
                return
            entry = self.hmx_jobs.popleft()
            for (alloc, s, e), data in zip(entry["out"], entry["payload"]):
                alloc.data[s:e] = data
            self.hb.join(self.thread, entry["job"])
            return
        if call.op.same_as(hmx.HMX_PUSH_W8A8):
            self._exec_hmx_w8a8(call, stmt)
            return
        acc = call.op.same_as(hmx.HMX_PUSH_ACC) or call.op.same_as(hmx.HMX_PUSH_ACC_MASKED)
        masked = call.op.same_as(hmx.HMX_PUSH_MASKED) or call.op.same_as(hmx.HMX_PUSH_ACC_MASKED)
        op_name = call.op.name.rsplit(".", 1)[-1]
        self._use_hmx_queue(op_name, stmt)
        if acc:
            out, diag_ptr, act, wt, scales = (self.pointer(a) for a in call.args[:5])
            nr, nc, nd = (self.eval_int(a) for a in call.args[5:8])
        else:
            diag_ptr = None
            out, act, wt, scales = (self.pointer(a) for a in call.args[:4])
            nr, nc, nd = (self.eval_int(a) for a in call.args[4:7])
        problems = []
        if min(nr, nc, nd) <= 0:
            problems.append(f"tile counts ({nr}, {nc}, {nd}) must be positive")
        operands = [
            ("out", out, hmx.TILE_BYTES),
            *([] if diag_ptr is None else [("diag", diag_ptr, hmx.TILE_BYTES)]),
            ("act", act, hmx.TILE_BYTES),
            ("wt", wt, hmx.TILE_BYTES),
            ("scales", scales, 256),
        ]
        flags_ptr, mode = None, hmx.SKIP_DOTS if acc else hmx.SKIP_COLUMNS
        if masked:
            if acc:
                flags_ptr, mode = self.pointer(call.args[8]), hmx.SKIP_DOTS
            else:
                flags_ptr, mode = self.pointer(call.args[7]), self.eval_int(call.args[8])
            operands.append(("flags", flags_ptr, hmx.FLAGS_BYTES))
            flagged = {hmx.SKIP_COLUMNS: nc, hmx.SKIP_DOTS: nd}.get(mode)
            if flagged is None:
                problems.append(f"mode {mode} is neither SKIP_COLUMNS (0) nor SKIP_DOTS (1)")
            elif flagged > hmx.MAX_FLAGGED:
                problems.append(f"{flagged} flagged tiles a row; the flags name {hmx.MAX_FLAGGED}")
        for name, ptr, align in operands:
            if ptr.alloc.scope != "global.vtcm":
                problems.append(f"{name} is {ptr.alloc.name} in {ptr.alloc.scope}, not VTCM")
            if ptr.offset % align:
                problems.append(
                    f"{name} is at byte {ptr.offset} of {ptr.alloc.name}, not {align}-byte aligned"
                )
        if problems:
            self._once("hmx_operand", f"{op_name} at `{_where(stmt)}`: " + "; ".join(problems))
        nr, nc, nd = max(nr, 0), max(nc, 0), max(nd, 0)
        job = self.hb.fork(self.thread, "hmx", f"HMX job of {self.thread.name}")
        if self.hmx_jobs:
            # One HMX unit executes queued jobs strictly in FIFO order (syncht between jobs).
            self.hb.join(job, self.hmx_jobs[-1]["job"])
        tb = hmx.TILE_BYTES

        def read(name, ptr, spans, size):
            # The bytes the job reads (``spans``, offsets into the operand) are checked;
            # all ``size`` bytes are handed on, the unread ones never shape the result.
            got = self._access(
                job,
                ptr.alloc,
                [(ptr.offset + s, ptr.offset + e) for s, e in spans],
                False,
                f"HMX {name} read",
                stmt,
            )
            if sum(e - s for s, e in got) != sum(e - s for s, e in spans):
                raise Unsupported(f"{op_name} {name} leaves its tensor", call)
            if ptr.offset + size > len(ptr.alloc.data):
                raise Unsupported(f"{op_name} {name} leaves its tensor", call)
            return ptr.alloc.data[ptr.offset : ptr.offset + size].tobytes()

        flags = None
        written = np.ones((nr, nc), dtype=bool)
        act_read = np.ones((nr, nd), dtype=bool)
        wt_read = np.ones((nc, nd), dtype=bool)
        if masked:
            size = nr * hmx.FLAGS_BYTES
            raw = read("flags", flags_ptr, [(0, size)], size)
            flags = np.frombuffer(raw, dtype="<u8")
            if mode not in (hmx.SKIP_COLUMNS, hmx.SKIP_DOTS) or max(nc, nd) > 1 << 16:
                raise Unsupported(f"{op_name} with a bad mode or tile count", call)
            written = hmx.written_tiles(flags, nr, nc, mode)
            act_read, wt_read = hmx.read_dot_tiles(flags, nr, nc, nd, mode)
        data = {
            "act": read("act", act, _tile_runs(act_read, tb), nr * nd * tb),
            "wt": read("wt", wt, _tile_runs(wt_read, tb), nc * nd * tb),
            "scales": read("scales", scales, [(0, hmx.SCALES_BYTES)], hmx.SCALES_BYTES),
        }
        diag_data = acc_in_data = None
        if acc:
            diag_data = read("diag", diag_ptr, [(0, nr * tb)], nr * tb)
            acc_in_data = read("out", out, [(0, nr * nc * tb)], nr * nc * tb)
        out_span = [(out.offset + s, out.offset + e) for s, e in _tile_runs(written, tb)]
        out_span = self._access(job, out.alloc, out_span, True, "HMX out write", stmt)
        result = hmx.compute(
            data["act"],
            data["wt"],
            data["scales"],
            nr,
            nc,
            nd,
            flags=flags,
            mode=mode,
            diag=diag_data,
            acc_in=acc_in_data,
        )
        result = result.view(np.uint8).reshape(-1)
        payload, outs = [], []
        for s, e in out_span:
            outs.append((out.alloc, s, e))
            payload.append(result[s - out.offset : e - out.offset].copy())
            out.alloc.initialized[s:e] = True
        self.hmx_jobs.append(
            {"job": job, "out": outs, "payload": payload, "node": stmt, "by": self.thread.name}
        )
        if len(self.hmx_jobs) > hmx.MAX_JOBS:
            self._once(
                "hmx_queue_overflow",
                f"{len(self.hmx_jobs)} HMX jobs outstanding at `{_where(stmt)}`; the runtime "
                f"holds {hmx.MAX_JOBS}",
                hint=f"At most {hmx.MAX_JOBS} HMX jobs may be outstanding "
                "(TIRX_HEXAGON_HMX_MAX_JOBS): pop the oldest before pushing more.",
            )

    def _exec_hmx_w8a8(self, call, stmt):
        self._use_hmx_queue("hmx_push_w8a8", stmt)
        out, act, wt, bias = (self.pointer(a) for a in call.args[:4])
        nr64, nc, nk = (self.eval_int(a) for a in call.args[4:7])
        problems = []
        if min(nr64, nc, nk) <= 0:
            problems.append(f"tile counts ({nr64}, {nc}, {nk}) must be positive")
        for name, ptr, align in (
            ("out", out, hmx.W8A8_ACT_TILE_BYTES),
            ("act", act, hmx.W8A8_ACT_TILE_BYTES),
            ("wt", wt, hmx.W8A8_ACT_TILE_BYTES),
            ("bias", bias, hmx.W8A8_BIAS_BANK_BYTES),
        ):
            if ptr.alloc.scope != "global.vtcm":
                problems.append(f"{name} is {ptr.alloc.name} in {ptr.alloc.scope}, not VTCM")
            if ptr.offset % align:
                problems.append(
                    f"{name} is at byte {ptr.offset} of {ptr.alloc.name}, not {align}-byte aligned"
                )
        if problems:
            self._once("hmx_operand", f"hmx_push_w8a8 at `{_where(stmt)}`: " + "; ".join(problems))
        nr64, nc, nk = max(nr64, 0), max(nc, 0), max(nk, 0)
        ng = (nk + hmx.W8A8_KGROUP_TILES - 1) // hmx.W8A8_KGROUP_TILES if nk else 0
        job = self.hb.fork(self.thread, "hmx", f"HMX W8A8 job of {self.thread.name}")
        if self.hmx_jobs:
            self.hb.join(job, self.hmx_jobs[-1]["job"])

        def read(name, ptr, size):
            got = self._access(
                job,
                ptr.alloc,
                [(ptr.offset, ptr.offset + size)],
                False,
                f"HMX {name} read",
                stmt,
            )
            if sum(e - s for s, e in got) != size or ptr.offset + size > len(ptr.alloc.data):
                raise Unsupported(f"hmx_push_w8a8 {name} leaves its tensor", call)
            return ptr.alloc.data[ptr.offset : ptr.offset + size].tobytes()

        act_data = read("act", act, nr64 * nk * hmx.W8A8_ACT_TILE_BYTES)
        wt_data = read("wt", wt, nc * nk * hmx.W8A8_WT_TILE_BYTES)
        bias_data = read("bias", bias, nc * ng * 2 * hmx.W8A8_BIAS_BANK_BYTES)
        out_bytes = ng * nr64 * nc * 2 * hmx.W8A8_ACT_TILE_BYTES
        out_span = self._access(
            job, out.alloc, [(out.offset, out.offset + out_bytes)], True, "HMX out write", stmt
        )
        result = hmx.compute_w8a8(act_data, wt_data, bias_data, nr64, nc, nk).reshape(-1)
        payload, outs = [], []
        for s, e in out_span:
            outs.append((out.alloc, s, e))
            payload.append(result[s - out.offset : e - out.offset].copy())
            out.alloc.initialized[s:e] = True
        self.hmx_jobs.append(
            {"job": job, "out": outs, "payload": payload, "node": stmt, "by": self.thread.name}
        )
        if len(self.hmx_jobs) > hmx.MAX_JOBS:
            self._once(
                "hmx_queue_overflow",
                f"{len(self.hmx_jobs)} HMX jobs outstanding at `{_where(stmt)}`; the runtime "
                f"holds {hmx.MAX_JOBS}",
                hint=f"At most {hmx.MAX_JOBS} HMX jobs may be outstanding "
                "(TIRX_HEXAGON_HMX_MAX_JOBS): pop the oldest before pushing more.",
            )

    def _exec_hmx_task(self, stmt):
        if self._hmx_state is not None:
            raise Unsupported("nested hmx_task", stmt)
        self._use_hmx_queue("hmx_task", stmt)
        caller_thread = self.ctx.thread
        job = self.hb.fork(caller_thread, "hmx", f"inline HMX task of {caller_thread.name}")
        if self.hmx_jobs:
            self.hb.join(job, self.hmx_jobs[-1]["job"])
        state = _InlineHmxState(job=job)
        begin, end, step = (self.eval_int(x) for x in (stmt.begin, stmt.end, stmt.step))
        self.ctx.thread = job
        self._hmx_state = state
        try:
            self._loop(stmt, range(begin, end, step))
        finally:
            self.ctx.thread = caller_thread
            self._hmx_state = None
        outs = [entry[0] for entry in state.writes]
        payload = [entry[1] for entry in state.writes]
        self.hmx_jobs.append(
            {"job": job, "out": outs, "payload": payload, "node": stmt, "by": caller_thread.name}
        )
        if len(self.hmx_jobs) > hmx.MAX_JOBS:
            self._once(
                "hmx_queue_overflow",
                f"{len(self.hmx_jobs)} HMX jobs outstanding at `{_where(stmt)}`; the runtime "
                f"holds {hmx.MAX_JOBS}",
                hint=f"At most {hmx.MAX_JOBS} HMX jobs may be outstanding "
                "(TIRX_HEXAGON_HMX_MAX_JOBS): pop the oldest before pushing more.",
            )

    def _inline_hmx_check_ptr(self, op_name: str, label: str, ptr: Pointer, align: int, stmt):
        problems = []
        if ptr.alloc.scope != "global.vtcm":
            problems.append(f"{label} is {ptr.alloc.name} in {ptr.alloc.scope}, not VTCM")
        if ptr.offset % align:
            problems.append(
                f"{label} is at byte {ptr.offset} of {ptr.alloc.name}, not {align}-byte aligned"
            )
        if problems:
            self._once("hmx_operand", f"{op_name} at `{_where(stmt)}`: " + "; ".join(problems))

    def _inline_hmx_read(
        self,
        state: _InlineHmxState,
        op_name: str,
        label: str,
        ptr: Pointer,
        size: int,
        align: int,
        call,
        stmt,
    ) -> bytes:
        self._inline_hmx_check_ptr(op_name, label, ptr, align, stmt)
        got = self._access(
            state.job,
            ptr.alloc,
            [(ptr.offset, ptr.offset + size)],
            False,
            f"HMX {label} read",
            stmt,
        )
        if sum(e - s for s, e in got) != size or ptr.offset + size > len(ptr.alloc.data):
            raise Unsupported(f"{op_name} {label} leaves its tensor", call)
        buf = state.shadow.get(id(ptr.alloc), ptr.alloc.data)
        return buf[ptr.offset : ptr.offset + size].tobytes()

    def _inline_hmx_write(
        self,
        state: _InlineHmxState,
        op_name: str,
        label: str,
        ptr: Pointer,
        data: bytes,
        align: int,
        call,
        stmt,
    ) -> None:
        self._inline_hmx_check_ptr(op_name, label, ptr, align, stmt)
        size = len(data)
        if ptr.offset + size > len(ptr.alloc.data):
            raise Unsupported(f"{op_name} {label} leaves its tensor", call)
        span = self._access(
            state.job,
            ptr.alloc,
            [(ptr.offset, ptr.offset + size)],
            True,
            f"HMX {label} write",
            stmt,
        )
        arr = np.frombuffer(data, dtype=np.uint8)
        shadow = state.shadow.get(id(ptr.alloc))
        if shadow is None:
            shadow = ptr.alloc.data.copy()
            state.shadow[id(ptr.alloc)] = shadow
        for s, e in span:
            chunk = arr[s - ptr.offset : e - ptr.offset].copy()
            shadow[s:e] = chunk
            ptr.alloc.initialized[s:e] = True
            state.writes.append(((ptr.alloc, s, e), chunk))

    def _exec_inline_hmx_op(self, call, stmt):
        op_name = str(call.args[0].value)
        state = self._hmx_state
        if state is None:
            raise Unsupported(f"{op_name} called outside hmx_task", call)
        args = call.args[1:]
        if op_name == _hmx_ir.HMX_OP_BIAS_HF:
            raw = self._inline_hmx_read(
                state, op_name, "scales", self.pointer(args[0]), hmx.SCALES_BYTES, 256, call, stmt
            )
            sb = np.frombuffer(raw[:128], dtype=np.float16).astype(np.float32)
            state.fp16_scale = sb[0::2].copy()
            state.fp16_bias = sb[1::2].copy()
            return
        if op_name == _hmx_ir.HMX_OP_CLEAR_HF:
            state.fp16_acc.fill(0.0)
            return
        if op_name == _hmx_ir.HMX_OP_DOT_HF:
            act_ptr, wt_ptr = self.pointer(args[0]), self.pointer(args[1])
            n_tiles = self.eval_int(args[2])
            if not 1 <= n_tiles <= 32:
                self._once(
                    "hmx_operand",
                    f"{op_name} at `{_where(stmt)}`: n_tiles={n_tiles} must be in 1..32",
                )
                return
            size = n_tiles * hmx.TILE_BYTES
            a_raw = self._inline_hmx_read(
                state, op_name, "act", act_ptr, size, hmx.TILE_BYTES, call, stmt
            )
            w_raw = self._inline_hmx_read(
                state, op_name, "wt", wt_ptr, size, hmx.TILE_BYTES, call, stmt
            )
            a = np.frombuffer(a_raw, dtype=np.float16).reshape(n_tiles, -1)
            w = np.frombuffer(w_raw, dtype=np.float16).reshape(n_tiles, -1)
            with np.errstate(all="ignore"):
                for t in range(n_tiles):
                    state.fp16_acc += hmx.from_tile(a[t]).astype(np.float32) @ hmx.from_tile(
                        w[t]
                    ).astype(np.float32)
            return
        if op_name == _hmx_ir.HMX_OP_STORE_HF:
            out_ptr = self.pointer(args[0])
            scale_reg = self.eval_int(args[1])
            if scale_reg != 0:
                raise Unsupported(f"{op_name} non-zero scale_reg={scale_reg}", call)
            with np.errstate(all="ignore"):
                tile = hmx.to_tile(
                    (state.fp16_acc * state.fp16_scale + state.fp16_bias).astype(np.float16)
                )
            self._inline_hmx_write(
                state, op_name, "out", out_ptr, tile.tobytes(), hmx.TILE_BYTES, call, stmt
            )
            return
        if op_name == _hmx_ir.HMX_OP_BIAS_I8:
            bank = self.eval_int(args[1])
            if not 0 <= bank <= 3:
                self._once(
                    "hmx_operand", f"{op_name} at `{_where(stmt)}`: bank={bank} must be in 0..3"
                )
                return
            raw = self._inline_hmx_read(
                state,
                op_name,
                "bias",
                self.pointer(args[0]),
                hmx.W8A8_BIAS_BANK_BYTES,
                hmx.W8A8_BIAS_BANK_BYTES,
                call,
                stmt,
            )
            b_i32 = np.frombuffer(raw, dtype=np.int32).reshape(2, hmx.W8A8_COL_TILE)
            state.i8_shift[bank] = (24 - (b_i32[0] >> 10)).astype(np.int64)
            state.i8_ib[bank] = b_i32[1].astype(np.int64)
            return
        if op_name == _hmx_ir.HMX_OP_CLEAR_I8:
            state.i8_acc.fill(0)
            state.i8_half = 0
            return
        if op_name == _hmx_ir.HMX_OP_DOT_W8A8_64C:
            act_ptr, wt_ptr = self.pointer(args[0]), self.pointer(args[1])
            n_kt = self.eval_int(args[2])
            if not 1 <= n_kt <= 32:
                self._once(
                    "hmx_operand", f"{op_name} at `{_where(stmt)}`: n_kt={n_kt} must be in 1..32"
                )
                return
            a_raw = self._inline_hmx_read(
                state,
                op_name,
                "act",
                act_ptr,
                n_kt * hmx.W8A8_ACT_TILE_BYTES,
                hmx.W8A8_ACT_TILE_BYTES,
                call,
                stmt,
            )
            w_raw = self._inline_hmx_read(
                state,
                op_name,
                "wt",
                wt_ptr,
                n_kt * (2 * hmx.W8A8_WT_TILE_BYTES),
                hmx.W8A8_ACT_TILE_BYTES,
                call,
                stmt,
            )
            a = (
                np.frombuffer(a_raw, dtype=np.uint8)
                .reshape(n_kt, hmx.W8A8_ROW_TILE, hmx.W8A8_K_TILE)
                .transpose(1, 0, 2)
                .reshape(hmx.W8A8_ROW_TILE, -1)
                .astype(np.int64)
            )
            w_both = np.frombuffer(w_raw, dtype=np.int8).reshape(n_kt, 2, 8, hmx.W8A8_COL_TILE, 4)
            w0 = w_both[:, 0].transpose(0, 1, 3, 2).reshape(-1, hmx.W8A8_COL_TILE).astype(np.int64)
            w1 = w_both[:, 1].transpose(0, 1, 3, 2).reshape(-1, hmx.W8A8_COL_TILE).astype(np.int64)
            state.i8_acc[:, : hmx.W8A8_COL_TILE] += a @ w0
            state.i8_acc[:, hmx.W8A8_COL_TILE :] += a @ w1
            return
        if op_name == _hmx_ir.HMX_OP_DOT_W8A8_32C:
            act_ptr, wt_ptr = self.pointer(args[0]), self.pointer(args[1])
            n_kt = self.eval_int(args[2])
            if not 1 <= n_kt <= 64:
                self._once(
                    "hmx_operand", f"{op_name} at `{_where(stmt)}`: n_kt={n_kt} must be in 1..64"
                )
                return
            a_raw = self._inline_hmx_read(
                state,
                op_name,
                "act",
                act_ptr,
                n_kt * hmx.W8A8_ACT_TILE_BYTES,
                hmx.W8A8_ACT_TILE_BYTES,
                call,
                stmt,
            )
            w_raw = self._inline_hmx_read(
                state,
                op_name,
                "wt",
                wt_ptr,
                n_kt * hmx.W8A8_WT_TILE_BYTES,
                hmx.W8A8_WT_TILE_BYTES,
                call,
                stmt,
            )
            a = (
                np.frombuffer(a_raw, dtype=np.uint8)
                .reshape(n_kt, hmx.W8A8_ROW_TILE, hmx.W8A8_K_TILE)
                .transpose(1, 0, 2)
                .reshape(hmx.W8A8_ROW_TILE, -1)
                .astype(np.int64)
            )
            w0 = (
                np.frombuffer(w_raw, dtype=np.int8)
                .reshape(n_kt, 8, hmx.W8A8_COL_TILE, 4)
                .transpose(0, 1, 3, 2)
                .reshape(-1, hmx.W8A8_COL_TILE)
                .astype(np.int64)
            )
            state.i8_acc[:, : hmx.W8A8_COL_TILE] += a @ w0
            return
        if op_name == _hmx_ir.HMX_OP_CVT_STORE_U8:
            out_ptr = self.pointer(args[0])
            ctrl = self.eval_int(args[1])
            bank = (ctrl >> 12) & 3
            sat_mode = (ctrl >> 1) & 1
            retain_acc = ctrl & 1
            if state.i8_half >= 2:
                self._once(
                    "hmx_operand",
                    f"{op_name} at `{_where(stmt)}`: W8A8 accumulator already drained "
                    "(both primary and secondary halves were popped with retain_acc=0)",
                )
                return
            acc_half = (
                state.i8_acc[:, : hmx.W8A8_COL_TILE]
                if state.i8_half == 0
                else state.i8_acc[:, hmx.W8A8_COL_TILE :]
            )
            if retain_acc == 0:
                state.i8_half += 1
            shifted = (acc_half + state.i8_ib[bank]) >> state.i8_shift[bank]
            if sat_mode == 0:
                plane = np.clip(shifted, 0, 255).astype(np.uint8)
            else:
                plane = (shifted & 0xFF).astype(np.uint8)
            self._inline_hmx_write(
                state,
                op_name,
                "out",
                out_ptr,
                plane.tobytes(),
                hmx.W8A8_ACT_TILE_BYTES,
                call,
                stmt,
            )
            return
        raise Unsupported(f"unsupported inline HMX op {op_name}", call)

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
            # An index vector, or a vector value of the ramp's own element type (the
            # offsets of a vgather).
            base, stride = self.eval_int(expr.base), self.eval_int(expr.stride)
            lanes = int(expr.lanes)
            return self._typed(np.arange(lanes, dtype=np.int64) * stride + base, expr)
        if isinstance(expr, prim.Broadcast):
            value = self.eval(expr.value)
            return np.full(int(expr.lanes), value, dtype=np.asarray(value).dtype)
        if isinstance(expr, prim.Shuffle):
            # Lanes picked from the concatenated operands; of scalars, a vector literal.
            parts = [np.atleast_1d(np.asarray(self.eval(v))) for v in expr.vectors]
            picks = [self.eval_int(i) for i in expr.indices]
            return self._typed(np.concatenate(parts)[picks], expr)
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
        if name == "prim.clz":
            val = int(self.eval(call.args[0]))
            bits = 64 if _scalar_dtype(call.args[0].ty)[0].endswith("64") else 32
            val &= (1 << bits) - 1
            return self._typed(bits - val.bit_length(), call)
        if name == "prim.if_then_else":
            c, t, f = call.args
            return self.eval(t) if bool(self.eval(c)) else self.eval(f)
        if name == "prim.likely":
            return self.eval(call.args[0])
        if name in ("tirx.address_of", "tirx.tensor_data_ptr", "tirx.ptr_byte_offset"):
            return self.pointer(call)
        if name == "tirx.reinterpret":
            value = self.eval(call.args[0])
            if isinstance(value, Pointer):
                return value  # an address kept as an int32 (the Rt of vgather/vscatter)
            return self._from_bytes(hvx_sem.raw(value), call)
        if name == "tirx.hexagon.scatter_release":
            self.pointer(call.args[0])
            self.scatter_release()
            return None
        if dma.is_dma_call(call) or hmx.is_hmx_call(call):
            raise Unsupported("a DMA or HMX call used as a value", call)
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
        if short.startswith("vgather_"):
            return self.hvx_gather(short, entry, call)
        if short.startswith("vscatter"):
            return self.hvx_scatter(short, entry, call)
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

    # -- gather / scatter ---------------------------------------------------------
    #
    # Model (llama.cpp ggml-hexagon, hvx-base.h: "Async: call hvx_gather_sync()
    # before DMA, HMX, or scalar access"): every vscatter and vgather is an
    # asynchronous actor of the thread's gather/scatter unit, which runs them in
    # order.  T.hexagon.scatter_release (llama.cpp's hvx_gather_sync) orders the
    # thread after all of them.  Besides that, an HVX vector load of a vgather's
    # destination stalls until that gather is done.  A scatter's bytes land in
    # memory at the release (or when a later gather runs), so a racy load also
    # sees stale data.

    def _gather_scatter_operands(self, short, entry, call):
        args = dict(zip([o.name for o in entry.operands], call.args))
        elem = 4 if short.endswith(("Vw", "VwV")) else 2
        base = self.pointer(args["Rt"])
        region = (self.eval_int(args["Mu"]) | (elem - 1)) & 0xFFFFFFFF
        align = base.offset - base.offset % elem
        if "Vvv" in args:  # pair of word offsets, halfword elements: lane 2i+j from v[j].uw[i]
            words = hvx_sem.lanes(self.eval(args["Vvv"]), "uw")
            offsets = np.empty(64, dtype=np.int64)
            offsets[0::2], offsets[1::2] = words[:32], words[32:]
        else:
            offsets = hvx_sem.lanes(self.eval(args["Vv"]), "uh" if elem == 2 else "uw").astype(
                np.int64
            )
        if "Qs" in args:
            q = hvx_sem.pred(self.eval(args["Qs"]))
        else:
            q = np.ones(hvx_sem.VBYTES, dtype=bool)
        mask = q.reshape(-1, elem)[: offsets.size] & (offsets <= region)[:, None]
        if base.alloc.scope != "global.vtcm":
            self._once(
                "gather_scatter_not_vtcm",
                f"{short} at `{_where(self._stmt)}` addresses {base.alloc.name} in "
                f"{base.alloc.scope}; the region must be in VTCM",
            )
        return args, elem, Pointer(base.alloc, align), offsets, mask

    def hvx_gather(self, short, entry, call):
        args, elem, base, offsets, mask = self._gather_scatter_operands(short, entry, call)
        dst = self.pointer(args["Rs"])
        if dst.alloc.scope != "global.vtcm":
            self._once(
                "gather_scatter_not_vtcm",
                f"{short} at `{_where(self._stmt)}` writes {dst.alloc.name} in "
                f"{dst.alloc.scope}; the destination must be in VTCM",
            )
        dst_off = dst.offset - dst.offset % hvx_sem.VBYTES
        actor = self.hb.fork(self.thread, "gather", f"vgather of {self.thread.name}")
        for earlier in self.ctx.vtcm_pending:  # the unit runs earlier operations first
            self._apply_scatter(earlier)
        if self.ctx.vtcm_pending:  # each one waited for the one before it: a chain
            self.hb.join(actor, self.ctx.vtcm_pending[-1]["actor"])
        reads, writes, data = [], [], {}
        for i, off in enumerate(offsets.tolist()):
            for b in range(elem):
                if mask[i, b]:
                    src = base.offset + off + b
                    reads.append((src, src + 1))
                    writes.append((dst_off + elem * i + b, dst_off + elem * i + b + 1))
                    data[writes[-1][0]] = src
        reads = self._access(actor, base.alloc, _merge(reads), False, "vgather read", self._stmt)
        writes = self._access(actor, dst.alloc, _merge(writes), True, "vgather write", self._stmt)
        readable = set()
        for s, e in reads:
            readable.update(range(s, e))
        for s, e in writes:
            for d in range(s, e):
                src = data.get(d)
                if src in readable:
                    dst.alloc.data[d] = base.alloc.data[src]
                dst.alloc.initialized[d] = True
        self.ctx.vtcm_pending.append(
            {
                "kind": "vgather",
                "actor": actor,
                "alloc": dst.alloc,
                "writes": writes,
                "node": self._stmt,
                "applied": True,
            }
        )
        return None

    def vector_load_waits_for_gathers(self, alloc, lo, hi):
        """An HVX load of a pending gather's destination stalls until the gather is done."""
        for entry in self.ctx.vtcm_pending:
            if entry["kind"] == "vgather" and entry["alloc"] is alloc:
                if any(s < hi and lo < e for s, e in entry["writes"]):
                    self.hb.join_own(self.thread, entry["actor"])

    def hvx_scatter(self, short, entry, call):
        args, elem, base, offsets, mask = self._gather_scatter_operands(short, entry, call)
        add = short.startswith("vscatteracc")
        value = hvx_sem.raw(self.eval(args["Vw"]))
        if add:
            offsets = offsets - offsets % elem
        writes, payload, seen = [], [], {}
        conflict = False
        for i, off in enumerate(offsets.tolist()):
            for b in range(elem):
                if not mask[i, b]:
                    continue
                addr = base.offset + off + b
                if addr in seen and not add:
                    conflict = True
                seen[addr] = i
                writes.append((addr, addr + 1))
                payload.append((addr, int(value[elem * i + b]), i))
        if conflict:
            self._once(
                "scatter_conflict",
                f"{short} at `{_where(self._stmt)}` has two lanes with the same offset",
                hint="Make the offsets distinct, or use the accumulating vscatter (+=).",
            )
        actor = self.hb.fork(self.thread, "scatter", f"vscatter of {self.thread.name}")
        if self.ctx.vtcm_pending:  # the unit completes its operations in order
            self.hb.join(actor, self.ctx.vtcm_pending[-1]["actor"])
        merged = _merge(writes)
        if add:
            merged = self._access(actor, base.alloc, merged, False, "vscatter+= read", self._stmt)
        merged = self._access(actor, base.alloc, merged, True, "vscatter write", self._stmt)
        kept = set()
        for s, e in merged:
            kept.update(range(s, e))
        self.ctx.vtcm_pending.append(
            {
                "kind": "vscatter",
                "actor": actor,
                "alloc": base.alloc,
                "payload": [p for p in payload if p[0] in kept],
                "add": add,
                "elem": elem,
                "node": self._stmt,
                "applied": False,
            }
        )
        return None

    def _apply_scatter(self, entry):
        if entry.get("applied"):
            return
        entry["applied"] = True
        data = entry["alloc"].data
        if not entry["add"]:
            for addr, byte, _ in entry["payload"]:
                data[addr] = byte
                entry["alloc"].initialized[addr] = True
            return
        # Accumulate element-wise (wrapping), lane by lane.
        elem = entry["elem"]
        dtype = np.dtype(np.int16 if elem == 2 else np.int32)
        lanes_: dict = {}
        for addr, byte, lane in entry["payload"]:
            lanes_.setdefault(lane, {})[addr] = byte
        for parts in lanes_.values():
            start = min(parts)
            if len(parts) != elem:
                continue
            inc = np.frombuffer(bytes(parts[start + b] for b in range(elem)), dtype=dtype)[0]
            old = data[start : start + elem].view(dtype)[0]
            new = np.array([old + inc], dtype=dtype)  # wraps
            data[start : start + elem] = new.view(np.uint8)
            entry["alloc"].initialized[start : start + elem] = True

    def scatter_release(self):
        for entry in self.ctx.vtcm_pending:
            self._apply_scatter(entry)
            self.hb.join(self.thread, entry["actor"])
        self.ctx.vtcm_pending.clear()


def _merge(intervals) -> list:
    """Sort and merge byte intervals."""
    out: list = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _who(actor) -> str:
    return actor.name


def _runs(mask) -> list:
    """Contiguous runs of True in a boolean array, as (start, end) pairs."""
    padded = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist()))


def _tile_runs(tiles, tile_bytes: int) -> list:
    """Byte spans of the True entries of ``tiles`` (any shape, row-major tile order)."""
    return [(s * tile_bytes, e * tile_bytes) for s, e in _runs(np.asarray(tiles).reshape(-1))]


def _hvx_entries():
    from ..hvx.table import ENTRIES  # pylint: disable=import-outside-toplevel

    return {e.name: e for e in ENTRIES}


_HVX_ENTRIES = _hvx_entries()


def _key(var):
    """Hashable identity of an IR variable (its object handle)."""
    return var.__chandle__()


def _where(node) -> str:
    return render(node)
