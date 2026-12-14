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
"""hexagon-lite (``hxl``): an instruction-level Hexagon kernel DSL over TIRx.

Modeled on tirx-lite (``tirx_kernels.tirx_lite`` in mlc-ai/TIRx-kernels), the
traced PTX-level DSL TIRx kernels are written in.  Same three layers::

    import tvm_tirx.backend.hexagon.lite as hxl

1. **Instructions, used as-is.**  ``hxl.hvx.*`` is the 541-row HVX table
   (``T.hvx``), ``hxl.hexagon.*`` the DMA / HMX / cache ops (``T.hexagon``).
   One call is one instruction, spelled as in C without ``Q6_``.

2. **Three primitive families**, only for what the ISA has no word for:

   entry
       ``@hxl.kernel`` (``operands=`` when the tensors depend on how the
       kernel is made), ``hxl.device_entry(workers=6)``, ``hxl.worker_id()``,
       ``hxl.num_workers()``, ``hxl.barrier()``, ``hxl.leader()``,
       ``hxl.parallel(n)``: the team of HVX hardware threads (llama.cpp's
       ``work_queue_run``), what one of them does for all, and a loop they
       share.
   memory
       ``hxl.vtcm(shape, dtype, stages=k)``, ``buf[stage]``,
       ``buf.vload / vstore / vloadu / vstoreu / ptr``, ``hxl.rows(...)``,
       ``view.take(...)``, ``hxl.dma(dst, src)`` and
       ``buf.vgather(idx, region, offsets)``: VTCM placement, the aligned and
       the unaligned vector access, and the fields of a DMA descriptor or a
       gather computed from shapes.  ``hxl.vtcm_budget()`` and
       ``hxl.vtcm_bytes(shape, dtype, stages=)`` size a kernel's blocks to the
       8 MiB before it allocates them.
   pipeline
       ``hxl.stream(n, loads=..., stores=..., compute= | stages=...)``: the
       FIFO DMA ring (llama.cpp's ``dma_pipe_*_run``), which owns every
       push/pop, and with ``shared=True`` and ``hxl.stage(work, before=,
       after=)`` every barrier between the team and the thread that drives
       HMX; ``hxl.copies(n, dst=, src=)`` is the ring without slots.

3. **``hxl.idioms``, a library**: plain functions over bare instructions,
   each documenting the sequence it expands to (``add_f32``, ``exp_f32``,
   ``reduce_sum_f32``, ``row_map``, ``split``, ...).  Kept as its own
   namespace so a call site shows whether it names an instruction or a shape.

Everything else (``serial``, ``if_``, ``then_``, ``else_``, ``while_``,
``Tensor``, ``cast``, ``reinterpret``, ``max``, ``min``, ...) resolves to
``tvm_tirx.script.tirx``.  Every kernel is checked against the IR contract in
:mod:`.contract` when it is traced: no tile ops, DDR only through DMA.

See ``README.md`` next to this file for the authoring guide.
"""

from tvm_tirx.script import tirx as _T

from . import idioms
from .contract import ContractError, check_contract, inspect_contract
from .entry import (
    Kernel,
    VTCMOverflowError,
    barrier,
    device_entry,
    kernel,
    leader,
    num_workers,
    parallel,
    vtcm_budget,
    worker_id,
)
from .memory import (
    Rows,
    VBuf,
    dma,
    hmx_tiles,
    hmx_tiles_bytes,
    local,
    rows,
    vtcm,
    vtcm_bytes,
)
from .pipeline import Stage, copies, stage, stream

hvx = _T.hvx
hexagon = _T.hexagon


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(_T, name)


__all__ = [
    "ContractError",
    "Kernel",
    "Rows",
    "Stage",
    "VBuf",
    "VTCMOverflowError",
    "barrier",
    "check_contract",
    "copies",
    "device_entry",
    "dma",
    "hexagon",
    "hmx_tiles",
    "hmx_tiles_bytes",
    "hvx",
    "idioms",
    "inspect_contract",
    "kernel",
    "leader",
    "local",
    "num_workers",
    "parallel",
    "rows",
    "stage",
    "stream",
    "vtcm",
    "vtcm_budget",
    "vtcm_bytes",
    "worker_id",
]
