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
"""Kernel entry: ``hxl.kernel``, ``hxl.device_entry`` and the worker coordinates.

The decorator owns an ``IRBuilder`` and traces the decorated function once, at
decoration time.  Plain Python in the body is macro expansion; runtime control
flow is spelled ``with hxl.serial(n) as i:`` / ``with hxl.if_(c), hxl.then_():``.
Nothing goes through the TVMScript parser.

CUDA analogy: ``device_entry(workers=6)`` is a launch of one thread block whose
"threads" are the six HVX hardware threads of SM8750, and ``worker_id()`` is
``threadIdx.x``.  llama.cpp spells the same thing ``work_queue_run(q, fn, data,
n_hvx)`` and reads ``ith`` / ``nth`` in ``fn``.
"""

from __future__ import annotations

import contextlib
import inspect
import sys
import threading
from pathlib import Path

import tvm_tirx
from tvm_tirx.script.ir_builder import IRBuilder
from tvm_tirx.tirx.script import ir_builder as I

#: SM8750 (Snapdragon 8 Elite): six HVX contexts, 8 MiB of VTCM.
DEFAULT_TARGET = "qcom/sm8750"

#: Bytes ggml-hexagon keeps free at the end of VTCM (``HTP_VTCM_GUARD_SIZE``).
VTCM_GUARD = 128

#: Attribute of a ``parallel_launch`` region: the number of tasks it starts
#: (``tvm::tirx::attr::kParallelNumTask``; absent, the runtime pool decides).
PARALLEL_NUM_TASK = "tirx.parallel_num_task"

_TLS = threading.local()
_LITE_ROOT = Path(__file__).resolve().parent


def vtcm_budget(target: str = DEFAULT_TARGET) -> int:
    """The VTCM bytes a kernel may plan with on ``target``.

    The target's ``vtcm-capacity`` less the guard llama.cpp leaves at the end
    (``htp_vtcm_usable_size``), so a kernel sized to it also fits the arena
    ggml-hexagon hands out.  A kernel whose buffers grow with a tensor
    dimension sizes its blocks to this number with ``hxl.vtcm_bytes``.
    """
    capacity = int(tvm_tirx.target.Target(target).attrs.get("vtcm-capacity", 0) or 0)
    if not capacity:
        raise ValueError(f"target {target!r} does not say how much VTCM it has")
    return capacity - VTCM_GUARD


def current(required: bool = True) -> Session | None:
    """The device session being traced on this thread."""
    session = getattr(_TLS, "session", None)
    if session is None and required:
        raise RuntimeError("this call needs an active hxl.device_entry inside an @hxl.kernel body")
    return session


class VTCMOverflowError(ValueError):
    """A kernel asks for more VTCM than its target has; ``session`` has the buffers."""

    def __init__(self, message: str, session: Session):
        super().__init__(message)
        self.session = session


class Session:
    """Trace-time state of the device region of one ``@hxl.kernel``."""

    def __init__(self, name: str, workers: int, vtcm_capacity: int):
        self.name = name
        self.workers = workers
        self.vtcm_capacity = vtcm_capacity
        self.worker_id = None
        #: How many ``with hxl.leader():`` blocks the trace is inside.
        self.leader_depth = 0
        #: How many ``with hxl.hmx_task():`` blocks the trace is inside.
        self.hmx_task_depth = 0
        #: VTCM bytes of buffers shared by the team, and per worker.
        self.vtcm_shared = 0
        self.vtcm_private = 0
        #: Every VTCM buffer of the kernel: ``(name, bytes, shared)``; a buffer
        #: that is not shared is one per worker.
        self.vtcm_buffers = []

    def vtcm_bytes(self) -> int:
        return self.vtcm_shared + self.workers * self.vtcm_private

    def vtcm_report(self, top: int | None = None) -> list[tuple[str, int]]:
        """The VTCM buffers, largest first: ``(name, total bytes)``.

        A per-worker buffer counts once for each worker and is named
        ``name (x workers)``.
        """
        rows = [
            (name if shared else f"{name} (x{self.workers})", n if shared else n * self.workers)
            for name, n, shared in self.vtcm_buffers
        ]
        rows.sort(key=lambda row: -row[1])
        return rows if top is None else rows[:top]


class Kernel:
    """A traced kernel: the TIRx ``Function`` plus its launch facts.

    ``func`` is what the harness, the symbolic checker and the compiler read.
    """

    def __init__(self, func, session: Session, target: str):
        self.func = func
        self.session = session
        self.name = session.name
        self.workers = session.workers
        self.target = target

    @property
    def mod(self):
        return tvm_tirx.IRModule({"main": self.func})

    def run(self, inputs, **kwargs):
        """Interpret once in the harness with this kernel's team size."""
        from tvm_tirx.backend.hexagon import harness  # pylint: disable=import-outside-toplevel

        kwargs.setdefault("num_threads", self.workers)
        kwargs.setdefault("target", self.target)
        return harness.run(self.func, inputs, **kwargs)

    def check(self, inputs, expected, **kwargs):
        """``harness.check`` with this kernel's team size: races, DMA protocol, numerics."""
        from tvm_tirx.backend.hexagon import harness  # pylint: disable=import-outside-toplevel

        kwargs.setdefault("num_threads", self.workers)
        kwargs.setdefault("target", self.target)
        return harness.check(self.func, inputs, expected, **kwargs)

    def compile(self, target=None):
        """Compile for Hexagon (default: the kernel's chip tag)."""
        target = tvm_tirx.target.Target(target or self.target)
        mod = tvm_tirx.IRModule({"main": self.func.with_attr("tirx.noalias", True)})
        return tvm_tirx.compile(mod, target=tvm_tirx.target.Target(target, target))

    def llvm_ir(self, target=None) -> str:
        return self.compile(target).mod.imports[0].inspect_source("ll")

    def __repr__(self):
        return f"<hxl.kernel {self.name} workers={self.workers}>"


class _TraceContext:
    def __init__(self, name, params, builder, target):
        self.name = name
        self.params = params
        self.builder = builder
        self.function_frame = builder.frames[-1]
        self.target = target
        self.entry = None
        #: VTCM bytes allocated before the entry (shared by the team).
        self.vtcm_shared = 0
        #: The VTCM tensors every worker sees (allocated before the entry).
        self.shared_tensors = []
        #: ``(name, bytes, shared)`` of the buffers allocated before the entry.
        self.vtcm_buffers = []


class _DeviceEntry:
    """The worker team, opened once at function scope and closed by the decorator."""

    def __init__(self, context: _TraceContext, workers: int):
        if context.entry is not None:
            raise RuntimeError("an hxl.kernel declares exactly one device_entry")
        if not context.builder.frames[-1].same_as(context.function_frame):
            raise RuntimeError("device_entry must be at function scope, outside loops and branches")
        target = tvm_tirx.target.Target(context.target)
        cores = int(target.attrs.get("num-cores", 0) or 0)
        if workers is None:
            workers = cores or 1
        if not isinstance(workers, int) or workers < 1:
            raise ValueError(f"workers must be a positive int, got {workers!r}")
        if cores and workers > cores:
            raise ValueError(f"{context.target} has {cores} HVX threads; workers={workers}")
        capacity = int(target.attrs.get("vtcm-capacity", 0) or 0)
        self.session = Session(context.name, workers, capacity)
        self.session.vtcm_shared = context.vtcm_shared
        self.session.vtcm_buffers = list(context.vtcm_buffers)
        self.frame = None
        if workers > 1:
            # Exactly ``workers`` tasks: the work is split and per-worker VTCM is reserved for
            # that many.  Without the count the runtime starts every thread of its pool, and
            # the extra ones run with no worker id (``T.parallel(workers)`` gives them no
            # iteration) and take VTCM the layout never planned.
            self.frame = I.parallel_launch(attrs={PARALLEL_NUM_TASK: workers})
            self.frame.__enter__()
        context.entry = self
        _TLS.session = self.session
        self.session.worker_id = self._bind_worker_id(workers)

    @staticmethod
    def _bind_worker_id(workers: int):
        # ``for t in T.parallel(W)`` gives each of the W workers one iteration,
        # so the loop variable is the worker id.  Its value is kept in a
        # one-element register tensor, read once after the loop.
        if workers == 1:
            return tvm_tirx.ir.IntImm("int32", 0)
        me = I.bind_(I.alloc_tensor(ty_args=[I.Tensor((1,), "int32", scope="local")]), name="me")
        with I.parallel(workers) as t:
            I.tensor_store(me, [0], t)
        return I.bind_(me[0], name="worker")

    def close(self, exc_type=None, exc=None, tb=None):
        try:
            if self.frame is not None:
                self.frame.__exit__(exc_type, exc, tb)
        finally:
            _TLS.session = None


def device_entry(*, workers: int | None = None):
    """Start the device region: a team of ``workers`` HVX hardware threads.

    Everything after the call, to the end of the function, runs once on every
    worker (SPMD).  ``workers`` defaults to the chip's HVX count (6 on SM8750).
    VTCM tensors allocated after the entry are private to each worker; those
    allocated before it are shared by the team.
    """
    context = getattr(_TLS, "trace", None)
    if context is None:
        raise RuntimeError("device_entry is only valid inside an @hxl.kernel body")
    _DeviceEntry(context, workers)


def _declare_param(name, annotation):
    if isinstance(annotation, str):
        try:
            annotation = tvm_tirx.ir.PrimType(annotation)
        except ValueError:
            raise TypeError(
                f"kernel parameter {name!r} has the annotation string {annotation!r}. "
                "hexagon-lite reads live annotations: remove `from __future__ import "
                "annotations` from the kernel's module"
            ) from None
    return I.arg_(name, annotation)


#: Special ``tirx.call_extern`` names for controlled inline assembly escape hatches.
INLINE_ASM_STMT = "__tirx_inline_asm"
INLINE_ASM_EXPR = "__tirx_inline_asm_expr"


def kernel(
    *,
    target: str = DEFAULT_TARGET,
    check_ir: bool = True,
    check_well_formed: bool = True,
    check_hvx_formats: bool = True,
    allow_extern: bool = False,
    operands: dict | None = None,
):
    """Trace a function with one ``hxl.device_entry`` into a Hexagon kernel.

    Parameter annotations are the ABI: ``hxl.Tensor((rows, cols), "float32")``
    for DDR tensors, a dtype string for scalars.  ``check_ir`` runs the
    hexagon-lite IR contract (:mod:`.contract`) on the traced function.
    ``check_well_formed`` checks TIRx scoping and SSA well-formedness on the
    traced function, catching loop- or branch-local bindings referenced after
    their ``hxl.serial`` / ``hxl.if_`` / ``hxl.while_`` block.
    ``check_hvx_formats`` runs :func:`~tvm_tirx.backend.hexagon.hvx_check.check_hvx_formats`
    to reject ``qf32``/``qf16`` vs IEEE ``sf``/``hf`` format mismatches before
    code generation.  ``allow_extern`` permits explicit ``hxl.extern`` /
    ``hxl.inline_asm`` escape hatches while still enforcing DDR-via-DMA and
    VTCM-only rules.

    ``operands`` gives the ABI as a dict instead, name to annotation in ABI
    order, for a kernel whose operands depend on how it is made (an optional
    weight, one input or two).  The function is then called with them by
    name, so it can give the optional ones a default of ``None``.
    """

    def decorator(fn):
        if operands is None:
            declared = {
                name: param.annotation for name, param in inspect.signature(fn).parameters.items()
            }
        else:
            declared = dict(operands)
        params = {}
        previous_trace = getattr(_TLS, "trace", None)
        previous_session = getattr(_TLS, "session", None)
        function_loc = None
        context = None
        try:
            _TLS.trace = None
            _TLS.session = None
            with IRBuilder() as ib:
                tracer = ib.line_trace_scope(exclude_paths=(_LITE_ROOT,))
                code = getattr(fn, "__code__", None)
                if code is not None:
                    function_loc = tracer.source_loc(code.co_filename, code.co_firstlineno)
                with I.function_():
                    I.func_name_(fn.__name__)
                    I.func_attr({"global_symbol": fn.__name__})
                    for pname, annotation in declared.items():
                        if annotation is inspect.Parameter.empty:
                            raise TypeError(f"kernel parameter {pname!r} needs an annotation")
                        params[pname] = _declare_param(pname, annotation)
                    context = _TraceContext(fn.__name__, params, ib, target)
                    _TLS.trace = context
                    with tracer:
                        try:
                            if operands is None:
                                fn(*params.values())
                            else:
                                fn(**params)
                        except BaseException:
                            if context.entry is not None:
                                context.entry.close(*sys.exc_info())
                            raise
                        if context.entry is None:
                            raise RuntimeError("an hxl.kernel declares exactly one device_entry")
                        context.entry.close()
                    session = context.entry.session
            func = ib.get()
        finally:
            _TLS.trace = previous_trace
            _TLS.session = previous_session
        if function_loc is not None:
            func = func.with_body(func.body, loc=function_loc)
        if session.vtcm_capacity and session.vtcm_bytes() > session.vtcm_capacity:
            largest = ", ".join(f"{name} {n}" for name, n in session.vtcm_report(top=3))
            raise VTCMOverflowError(
                f"{fn.__name__} needs {session.vtcm_bytes()} bytes of VTCM "
                f"({session.vtcm_shared} shared + {session.workers} x {session.vtcm_private} "
                f"per worker); {target} has {session.vtcm_capacity}; largest: {largest}",
                session,
            )
        if check_well_formed:
            try:
                tvm_tirx.tirx.analysis.check_well_formed(func)
            except Exception as err:  # pylint: disable=broad-except
                raise ValueError(
                    f"hexagon-lite kernel {fn.__name__!r} produced ill-formed TIR "
                    "(values bound inside hxl.serial / hxl.if_ / hxl.while_ cannot be "
                    "used after the block; store loop-carried values in hxl.local):\n"
                    f"{err}"
                ) from err
        if check_ir:
            from .contract import check_contract  # pylint: disable=import-outside-toplevel

            check_contract(func, allow_extern=allow_extern)
        if check_hvx_formats:
            from ..hvx_check import (
                check_hvx_formats as _check_hvx_formats,  # pylint: disable=import-outside-toplevel
            )

            _check_hvx_formats(func)
        return Kernel(func, session, target)

    return decorator


def worker_id():
    """This worker's index in ``[0, num_workers())``, like ``threadIdx.x``."""
    return current().worker_id


def num_workers() -> int:
    """The team size, a trace-time int (llama.cpp's ``nth``)."""
    return current().workers


def _not_in_leader(session: Session, what: str, why: str):
    if session.leader_depth:
        raise RuntimeError(
            f"{what} inside hxl.leader() (or a stream stage's before= / after=): {why}"
        )
    if session.hmx_task_depth:
        raise RuntimeError(f"{what} inside hxl.hmx_task(): {why}")


def barrier():
    """Wait until every worker of the team arrives (``__syncthreads()``).

    Lowers to ``TVMBackendParallelBarrier``.  Not valid inside ``hxl.parallel``
    or ``hxl.leader()``.
    """
    session = current()
    _not_in_leader(session, "hxl.barrier()", "only worker 0 would arrive at it")
    if session.workers > 1:
        from tvm_tirx.script import tirx as T  # pylint: disable=import-outside-toplevel

        T.cpu_parallel_barrier()


@contextlib.contextmanager
def leader():
    """``with hxl.leader():`` the body runs on worker 0 only (``if (threadIdx.x == 0)``).

    No barrier: the other workers go on at once, like OpenMP ``master``.  For
    what one thread does for the team: shared DMA (``copy_shared``, a
    ``stream(..., shared=True)``) and driving HMX, whose one job queue must
    not be used by two workers at once.  Put ``hxl.barrier()`` between what
    the leader does and what the others read (not inside the block: the team
    never gets there, and neither does its share of an ``hxl.parallel``).
    """
    from tvm_tirx.script import tirx as T  # pylint: disable=import-outside-toplevel

    session = current()
    session.leader_depth += 1
    try:
        if session.workers == 1:
            yield
        else:
            with T.if_(session.worker_id == 0):
                with T.then_():
                    yield
    finally:
        session.leader_depth -= 1


def serial(
    start,
    stop=None,
    *,
    step=None,
    unroll=None,
    pipeline: bool | None = None,
    outline: bool = False,
    annotations: dict | None = None,
    dtype: str | None = None,
):
    """``with hxl.serial(...) as i:`` with first-class Hexagon loop scheduling controls.

    * ``unroll``: ``True`` (full), ``False`` (disable), or positive ``int`` (``unroll_count``).
    * ``pipeline=False``: emit ``llvm.loop.pipeline.disable`` (for manual software pipelining).
    * ``outline=True``: outline the loop into a ``noinline`` C helper in ``backend='c'`` to
      isolate register pressure and worker stack frames.
    """
    from tvm_tirx.script import tirx as T  # pylint: disable=import-outside-toplevel

    ann = dict(annotations) if annotations else {}
    if pipeline is False:
        ann["codegen.disable_software_pipelining"] = True
    if outline:
        ann["codegen_c.outline"] = True
    return T.serial(
        start,
        stop,
        step=step,
        unroll=unroll,
        annotations=ann or None,
        dtype=dtype,
    )


@contextlib.contextmanager
def outlined():
    """``with hxl.outlined():`` outline a block into a ``noinline`` helper in ``backend='c'``."""
    from tvm_tirx.script import tirx as T  # pylint: disable=import-outside-toplevel

    with T.serial(1, annotations={"codegen_c.outline": True}):
        yield


def parallel(n, *, outline: bool = False, annotations=None):
    """``with hxl.parallel(n) as i:``: the team shares the iterations ``0 .. n-1``.

    Each worker runs a contiguous chunk of ``ceil(n / num_workers())``
    iterations (the last ones may get fewer or none), like an OpenMP ``for``
    inside a parallel region or llama.cpp's per-thread range from ``ith`` /
    ``nth``.  ``T.parallel`` inside the device region; a serial loop for one
    worker.  No barrier at the end, and none allowed inside.  Every worker must
    reach it with the same ``n``, so it is not valid inside ``hxl.leader()``.
    Set ``outline=True`` to emit the loop in a ``noinline`` C helper.
    """
    from tvm_tirx.script import tirx as T  # pylint: disable=import-outside-toplevel

    session = current()
    _not_in_leader(session, "hxl.parallel", "only worker 0 would run its share of the loop")
    ann = dict(annotations) if annotations else {}
    if outline:
        ann["codegen_c.outline"] = True
    ann_arg = ann or None
    if session.workers == 1:
        return T.serial(n, annotations=ann_arg)
    return T.parallel(n, annotations=ann_arg)


def _default_asm_constraint(expr) -> str:
    ty = getattr(expr, "ty", None)
    dtype = str(getattr(ty, "dtype", "")) if ty is not None else ""
    if "x" in dtype:
        base, _, lanes_s = dtype.rpartition("x")
        if lanes_s.isdigit():
            if base == "bool" and int(lanes_s) == 128:
                return "q"
            if int(lanes_s) >= 32:
                return "v"
    return "r"


def _flatten_asm_inputs(inputs) -> list:
    flat = []
    for item in inputs:
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            constraint, expr = item
        else:
            expr = item
            constraint = _default_asm_constraint(expr)
        flat.append(constraint)
        flat.append(expr)
    return flat


def extern(fn_name: str, *args, dtype: str = "void", pure: bool = False):
    """Controlled escape hatch to any C/SDK function or scalar ``Q6_R_*`` intrinsic macro.

    Requires ``@hxl.kernel(allow_extern=True)``.  With ``dtype='void'`` emits a
    statement; otherwise binds and returns the typed expression.
    """
    if dtype == "void":
        I.evaluate(tvm_tirx.tirx.call_extern(fn_name, *args, ty="void"))
        return None
    call = (
        tvm_tirx.tirx.call_pure_extern(fn_name, *args, ty=dtype)
        if pure
        else tvm_tirx.tirx.call_extern(fn_name, *args, ty=dtype)
    )
    return I.bind_(call)


def inline_asm(
    template: str,
    *inputs,
    clobbers: str = "memory",
    volatile: bool = True,
) -> None:
    """Emit a Hexagon inline assembly statement in ``backend='c'``.

    Requires ``@hxl.kernel(allow_extern=True)``.  Each entry of ``inputs`` is
    either ``(constraint, expr)`` (e.g. ``("r", ptr)``, ``("v", vec)``) or a
    bare expression (defaults to ``"v"`` for HVX vectors, ``"q"`` for predicates,
    ``"r"`` for scalars and pointers).
    """
    flat = _flatten_asm_inputs(inputs)
    I.evaluate(
        tvm_tirx.tirx.call_extern(
            INLINE_ASM_STMT,
            template,
            clobbers,
            tvm_tirx.ir.IntImm("int32", 1 if volatile else 0),
            *flat,
            ty="void",
        )
    )


def inline_asm_expr(
    template: str,
    out_constraint: str,
    *inputs,
    dtype: str = "int32",
    clobbers: str = "",
    volatile: bool = True,
):
    """Emit a value-returning Hexagon inline assembly expression in ``backend='c'``.

    Requires ``@hxl.kernel(allow_extern=True)``.  ``%0`` in ``template`` refers
    to the output (constrained by ``out_constraint``, e.g. ``"=r"`` or ``"=v"``);
    ``%1``, ``%2``, ... refer to ``inputs`` in order.
    """
    flat = _flatten_asm_inputs(inputs)
    return I.bind_(
        tvm_tirx.tirx.call_extern(
            INLINE_ASM_EXPR,
            template,
            out_constraint,
            clobbers,
            tvm_tirx.ir.IntImm("int32", 1 if volatile else 0),
            *flat,
            ty=dtype,
        )
    )
