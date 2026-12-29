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
"""Addresses: VTCM buffers, vector views and DMA row descriptors.

Nothing in the ISA names these, so they are hexagon-lite's second primitive
family, the counterpart of tirx-lite's ``smem_pool`` / ``tile[stage]`` /
``ptr_to`` / ``mma_desc``:

``hxl.vtcm(shape, dtype, stages=k)``
    A VTCM tensor (``scope="global.vtcm"``), optionally with ``k`` pipeline
    stages in front.  ``buf[s]`` is the stage-``s`` view.  Allocated before
    ``hxl.device_entry`` it is shared by the team; after it, each worker has
    its own copy (llama.cpp gives each thread its own VTCM slice).  Every row
    (the last axis) is padded to whole 128-byte vectors, as llama.cpp rounds
    each VTCM row up with ``hex_round_up(row_size, 128)``: a row of any width
    starts on a vector, and the vector holding its last elements stays inside
    the row.  ``buf.shape`` is the logical shape; ``buf.pitch`` the padded row.
    ``pitch=`` sets the row distance instead, for a buffer no vector access
    touches (the staged source of a gather).

``buf.vload(*idx)`` / ``buf.vstore(*idx, v, count=None, mask=None)``
    One aligned ``vmem``: the 128-byte HVX vector starting at element ``idx``.
    With ``count``, a masked store of the first ``count`` elements only
    (``if (Q) vmem = v`` with ``Q = vsetq(count * size)``): a row's tail.
    With ``mask``, the same store under any predicate (one lane of a vector:
    a result that is one number per row).

``buf.vloadu(*idx)`` / ``buf.vstoreu(*idx, v)``
    One ``vmemu``: the same vector at any element, for an offset that the
    data's shape decides (a row repeated or shifted inside VTCM).  All 128
    bytes move, so a store past a row's data needs room in the row.

``hxl.rows(t, r0, n, cols=(c0, w), step=1)``
    ``n`` rows of a 2-D view of a DDR or VTCM tensor.  ``hxl.dma(dst, src)``
    turns two row views into one ``T.hexagon.dma_push`` whose strides, row size
    and row count all come from the shapes, so they cannot disagree.  ``n`` and
    ``w`` may be run-time values (the last, short block of a tensor).
    ``step`` takes every ``step``-th row (rows of interleaved groups).

``buf.vgather(*idx, region, offsets)``
    One ``vgather`` into the vector at ``idx``: lane ``i`` gets the element
    ``offsets[i]`` bytes into ``region`` (``hxl.rows`` of a VTCM view).  The
    base address, the limit past which a lane is left alone (the instruction's
    ``Mu``) and the element size come from the views, as a DMA descriptor's
    fields do.

Only ``load``/``store``/``vload``/``vstore``/``vloadu``/``vstoreu``/``vgather``
and ``dma`` emit anything.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import tvm_ffi

import tvm_tirx
from tvm_tirx.script import tirx as T
from tvm_tirx.tirx.script import ir_builder as I

from . import entry

VECTOR_BYTES = 128
VTCM = "global.vtcm"


def _const(value):
    """The Python int of a constant expression, else None."""
    if isinstance(value, int):
        return value
    if isinstance(value, tvm_tirx.ir.IntImm):
        return int(value.value)
    return None


def _upper_bound(value) -> int:
    """The largest value an int expression can take, as far as its own terms tell."""
    if _const(value) is not None:
        return _const(value)
    return int(tvm_tirx.sym.Analyzer().const_int_bound(value).max_value)


def _shape_of(tensor):
    return [(_const(d) if _const(d) is not None else d) for d in tensor.ty.shape]


def _dtype_of(tensor) -> str:
    return str(tensor.ty.dtype)


def _itemsize(dtype: str) -> int:
    return tvm_ffi.dtype(dtype).bits // 8


def _vector_dtype(dtype: str) -> str:
    return f"{dtype}x{VECTOR_BYTES // _itemsize(dtype)}"


def lanes(dtype: str) -> int:
    """Elements of ``dtype`` per 128-byte HVX vector (32 for float32, 64 for float16)."""
    return VECTOR_BYTES // _itemsize(dtype)


def padded(n: int, dtype: str) -> int:
    """``n`` elements of ``dtype`` rounded up to whole 128-byte vectors."""
    return -(-n // lanes(dtype)) * lanes(dtype)


class VBuf:
    """A VTCM tensor or a view of it with some leading indices fixed.

    ``width`` is the logical row length when the tensor's rows are padded to
    whole vectors (``hxl.vtcm`` does that); ``None`` means the row is all data.
    """

    def __init__(self, tensor, prefix=(), name=None, width=None):
        self.tensor = tensor
        self.prefix = tuple(prefix)
        self.name = name
        self.width = width

    # -- shape ------------------------------------------------------------
    @property
    def dtype(self) -> str:
        return _dtype_of(self.tensor)

    @property
    def shape(self):
        """The logical shape of this view (rows at their unpadded width)."""
        shape = list(_shape_of(self.tensor)[len(self.prefix) :])
        if self.width is not None and shape:
            shape[-1] = self.width
        return tuple(shape)

    @property
    def pitch(self) -> int:
        """Elements from one row to the next: the padded row length."""
        return _shape_of(self.tensor)[-1]

    @property
    def lanes(self) -> int:
        """Elements per HVX vector (32 for float32, 64 for float16)."""
        return lanes(self.dtype)

    @property
    def vector_dtype(self) -> str:
        return _vector_dtype(self.dtype)

    @property
    def nbytes(self) -> int:
        """Total bytes spanned by this view in its backing tensor."""
        raw_shape = _shape_of(self.tensor)[len(self.prefix) :]
        if not all(isinstance(d, int) for d in raw_shape):
            raise TypeError(f"{self.name} has dynamic shape {raw_shape}; nbytes is not static")
        return math.prod(raw_shape) * _itemsize(self.dtype)

    def view_as(
        self,
        shape,
        dtype: str,
        *,
        byte_offset=0,
        align: int | None = None,
        pitch: int | None = None,
        name: str | None = None,
    ) -> VBuf:
        """Alias a slice of this VTCM/local buffer as a new typed :class:`VBuf` at zero VTCM cost.

        ``byte_offset`` (bytes from the start of this view) may be static or a
        runtime expression.  Static offsets are bounds- and alignment-checked at
        trace time.  Both ``backend='c'`` and the host harness model the alias on
        the same backing allocation (so overlapping reads/writes without a
        barrier are still caught as races).
        """
        scope = str(self.tensor.ty.scope)
        if scope not in (VTCM, "local"):
            raise ValueError(f"view_as requires a VTCM or local buffer, got scope {scope!r}")
        padded_shape, _, width = _vtcm_layout(shape, dtype, stages=None, align=align, pitch=pitch)
        req_align = (
            align if align is not None else (VECTOR_BYTES if pitch is None else _itemsize(dtype))
        )
        view_bytes = math.prod(padded_shape) * _itemsize(dtype)
        off_c = _const(byte_offset)
        if off_c is not None:
            if off_c < 0:
                raise ValueError(f"view_as byte_offset must be >= 0, got {off_c}")
            if off_c % req_align != 0:
                raise ValueError(
                    f"view_as byte_offset={off_c} is not a multiple of alignment {req_align}"
                )
            if off_c + view_bytes > self.nbytes:
                raise ValueError(
                    f"view_as needs {off_c} + {view_bytes} = {off_c + view_bytes} B, "
                    f"exceeding {self.name} ({self.nbytes} B)"
                )
        if self.prefix:
            base_ptr = self.ptr(*((0,) * len(self.shape)))
        else:
            base_ptr = self.tensor.data
        if off_c == 0:
            data_ptr = base_ptr
        else:
            off_expr = (
                tvm_tirx.ir.IntImm("int32", off_c) if isinstance(byte_offset, int) else byte_offset
            )
            data_ptr = tvm_tirx.tirx.ptr_byte_offset(
                base_ptr, off_expr, ty=tvm_tirx.ir.PtrType(dtype, scope)
            )
        view_name = name or f"{self.name}_{dtype}"
        ty = I.Tensor(padded_shape, dtype, scope=scope, align=req_align)
        tensor = I.bind_(I.decl_tensor(data_ptr, ty_args=[ty]), name=view_name)
        context = getattr(entry._TLS, "trace", None)  # pylint: disable=protected-access
        if context is not None and is_shared(self.tensor):
            context.shared_tensors.append(tensor)
        return VBuf(
            tensor,
            name=view_name,
            width=width if width != padded_shape[-1] else None,
        )

    def __getitem__(self, index):
        """Fix the next leading index: ``buf[stage]`` or ``buf[stage][row]``."""
        if len(self.shape) < 2:
            raise IndexError("a 1-D VTCM view has no sub-view; use vload/vstore/ptr")
        return VBuf(self.tensor, (*self.prefix, index), self.name, self.width)

    # -- operands -----------------------------------------------------------
    def _full(self, idx):
        idx = self.prefix + tuple(idx)
        if len(idx) != len(_shape_of(self.tensor)):
            raise IndexError(
                f"{self.name or 'VTCM tensor'} has rank {len(_shape_of(self.tensor))}, "
                f"got {len(idx)} indices"
            )
        return idx

    def ptr(self, *idx):
        """The address of element ``idx``, for a DMA descriptor or a pointer operand."""
        return T.address_of(self.tensor[self._full(idx)])

    def _vector_index(self, idx, aligned: bool = True):
        idx = self._full(idx)
        last = _const(idx[-1])
        row = _shape_of(self.tensor)[-1]
        if not aligned:
            if last is not None and isinstance(row, int) and not 0 <= last <= row - self.lanes:
                raise ValueError(
                    f"vmemu at element {last} of {self.name} moves {self.lanes} elements, past "
                    f"the {row} of its row; give the row room (hxl.vtcm(..., pitch=))"
                )
            return [*list(idx[:-1]), T.Ramp(idx[-1], 1, self.lanes)]
        if last is not None and last % self.lanes:
            raise ValueError(
                f"vector access at element {last} of {self.name}: an aligned vmem needs a "
                f"multiple of {self.lanes} ({self.dtype}); vloadu / vstoreu take any element"
            )
        if isinstance(row, int) and (row * _itemsize(self.dtype)) % VECTOR_BYTES and len(idx) > 1:
            raise ValueError(
                f"{self.name}: a row of {row} x {self.dtype} is not a multiple of "
                f"{VECTOR_BYTES} bytes, so its rows are not vector aligned; pad the row"
            )
        return [*list(idx[:-1]), T.Ramp(idx[-1], 1, self.lanes)]

    def load(self, *idx):
        """One scalar load of element ``idx``."""
        return I.bind_(self.tensor[self._full(idx)])

    def store(self, *args):
        """``store(*idx, value)``: one scalar store of element ``idx``."""
        *idx, value = args
        I.tensor_store(self.tensor, list(self._full(idx)), value)

    def vload(self, *idx):
        """One aligned ``vmem`` load: the vector at elements ``idx[-1] ... + lanes - 1``."""
        return I.bind_(self.tensor[self._vector_index(idx)])

    def vstore(self, *args, count: int | None = None, mask=None):
        """``vstore(*idx, value)``: one aligned ``vmem`` store of an HVX vector.

        The value is reinterpreted to this buffer's element type, so qf32 or
        integer results can be stored without a cast (a cast would convert).
        With ``count`` (``0 < count < lanes``, static), only the first ``count``
        elements are written: ``vmem_QRIV(Q_vsetq_R(count * size), ptr, value)``
        (llama.cpp ``hvx_vec_store_a``), the store of a row's last vector.
        With ``mask`` (a predicate), only the elements whose bytes it sets are
        written: ``vmem_QRIV(mask, ptr, value)``.  The index is the first
        element of an aligned vector, as for every ``vstore``, also when it is
        a run-time value: an aligned ``vmem`` ignores the low bits of its
        address (the harness reports ``hvx_unaligned``).
        """
        *idx, value = args
        index = self._vector_index(idx)
        if str(value.ty.dtype) != self.vector_dtype:
            value = T.reinterpret(value, ty=self.vector_dtype)
        if mask is not None:
            if count is not None:
                raise ValueError("a masked vstore takes count= or mask=, not both")
            T.hvx.vmem_QRIV(mask, self.ptr(*idx), value)
            return
        if count is None or count == self.lanes:
            I.tensor_store(self.tensor, index, value)
            return
        if not isinstance(count, int) or not 0 < count < self.lanes:
            raise ValueError(
                f"a masked vstore of {self.name} takes a static count in 1..{self.lanes - 1}, "
                f"got {count!r}"
            )
        T.hvx.vmem_QRIV(T.hvx.Q_vsetq_R(count * _itemsize(self.dtype)), self.ptr(*idx), value)

    def vloadu(self, *idx):
        """One ``vmemu`` load: the vector at elements ``idx[-1] ... + lanes - 1``, any ``idx``.

        The unaligned form of :meth:`vload`, for a position that the data's
        shape decides.  (Where the compiler can prove the element a multiple
        of the lanes it emits the aligned ``vmem``.)
        """
        return I.bind_(self.tensor[self._vector_index(idx, aligned=False)])

    def vstoreu(self, *args):
        """``vstoreu(*idx, value)``: one ``vmemu`` store of an HVX vector at any element.

        All ``lanes`` elements are written: there is no masked form, so the
        elements behind the ones that matter must be free to overwrite (stores
        in rising order, each covering the tail of the one before, and room for
        the last one in the row: ``hxl.vtcm(..., pitch=)``).
        """
        *idx, value = args
        index = self._vector_index(idx, aligned=False)
        if str(value.ty.dtype) != self.vector_dtype:
            value = T.reinterpret(value, ty=self.vector_dtype)
        I.tensor_store(self.tensor, index, value)

    def vgather(self, *args, mask=None):
        """``vgather(*idx, region, offsets)``: one ``vgather`` into the vector at ``idx``.

        Lane ``i`` gets the element that lies ``offsets[i]`` bytes past the
        first element of ``region`` (``hxl.rows`` of a VTCM view).  A lane
        whose offset is past the region's last element keeps what it held:
        that is the instruction's limit ``Mu``, here the extent of ``region``,
        and how a partial block leaves its missing rows out.  The base
        address, the limit and the element size all come from the two views:
        ``Q6_vgather_ARMVw`` with 32 word offsets for 4-byte elements,
        ``Q6_vgather_ARMVh`` with 64 halfword offsets for 2-byte ones.  With
        ``mask`` (a predicate) it is the ``_AQRM`` form, which gathers only
        the lanes whose bytes are set.

        Asynchronous: an HVX load of the destination vector waits for it, but
        scalar code, DMA, HMX and other workers need
        ``hxl.hexagon.scatter_release(buf.ptr(...))`` first (llama.cpp's
        ``hvx_gather_sync``).
        """
        *idx, region, offsets = args
        if not isinstance(region, Rows):
            raise TypeError("vgather takes its region as hxl.rows(...) of a VTCM view")
        if str(self.tensor.ty.scope) != VTCM or region.scope != VTCM:
            raise ValueError(
                "vgather reads and writes VTCM only: move DDR rows in with hxl.dma, and use "
                "hxl.vtcm for the destination"
            )
        size = _itemsize(self.dtype)
        if size not in (2, 4) or _itemsize(region.dtype) != size:
            raise ValueError(
                f"vgather moves 2- or 4-byte elements of one size; {self.name} holds "
                f"{self.dtype}, the region {region.dtype}"
            )
        self._vector_index(idx)  # the destination is one aligned vector
        if _const(region.n) is not None and _const(region.n) < 1:
            raise ValueError("a vgather region needs at least one row")  # its limit would wrap
        dtype = str(offsets.ty.dtype)
        if dtype not in (f"int{8 * size}x{self.lanes}", f"uint{8 * size}x{self.lanes}"):
            raise ValueError(
                f"vgather of {self.dtype} takes {self.lanes} integer offsets of {8 * size} "
                f"bits, got {dtype}"
            )
        limit = region.limit
        if size == 2:
            # 16-bit offsets; llama.cpp keeps such regions within 32 KiB.
            bound = min(_upper_bound(limit), region.extent_bytes - 1)
            if bound >= HALFWORD_REGION:
                raise ValueError(
                    f"a vgather of 2-byte elements addresses its region with 16-bit offsets: "
                    f"this one may span {bound + 1} bytes, more than {HALFWORD_REGION} (give "
                    "the region a row count with a static bound, such as hxl.min(64, ...))"
                )
        form = "Vw" if size == 4 else "Vh"
        where = T.reinterpret(region.ptr(), ty="int32")
        if mask is None:
            getattr(T.hvx, f"vgather_ARM{form}")(self.ptr(*idx), where, limit, offsets)
        else:
            getattr(T.hvx, f"vgather_AQRM{form}")(self.ptr(*idx), mask, where, limit, offsets)

    def __repr__(self):
        return f"<hxl.VBuf {self.name} {self.shape} {self.dtype}>"


def _vtcm_layout(shape, dtype, stages, align, pitch):
    """``(tensor shape, arena bytes, logical row width)`` of an ``hxl.vtcm`` buffer."""
    shape = tuple(shape)
    if align is not None and (align < VECTOR_BYTES or align & (align - 1)):
        raise ValueError(f"align must be a power of two >= {VECTOR_BYTES}, got {align}")
    pad = align or VECTOR_BYTES
    if not shape or not all(isinstance(d, int) for d in shape):
        raise TypeError(f"VTCM shapes are static; got {shape}")
    width = shape[-1]
    if pitch is None:
        pitch = padded(width, dtype)
    elif len(shape) < 2:
        raise ValueError("pitch is the distance between the rows of a buffer: it needs two axes")
    elif not isinstance(pitch, int) or pitch < width:
        raise ValueError(f"pitch must be an int >= the row width {width}, got {pitch!r}")
    shape = (*shape[:-1], pitch)
    if stages is not None:
        if not isinstance(stages, int) or stages < 1:
            raise ValueError(f"stages must be a positive int, got {stages!r}")
        shape = (stages, *shape)
    nbytes = _itemsize(dtype)
    for d in shape:
        nbytes *= d
    nbytes = (nbytes + pad - 1) // pad * pad + (pad - VECTOR_BYTES)  # worst-case padding
    return shape, nbytes, width


def vtcm_bytes(
    shape,
    dtype: str = "float32",
    *,
    stages: int | None = None,
    align: int | None = None,
    pitch: int | None = None,
) -> int:
    """The VTCM bytes ``hxl.vtcm`` with the same arguments takes from the arena.

    Trace-time arithmetic, valid anywhere: for a kernel that sizes its blocks
    to the VTCM budget before it allocates them (llama.cpp solves its chunk
    sizes the same way on the host, ``htp-kparams.cpp``).
    """
    return _vtcm_layout(shape, dtype, stages, align, pitch)[1]


def vtcm(
    shape,
    dtype: str = "float32",
    *,
    stages: int | None = None,
    name: str | None = None,
    align: int | None = None,
    pitch: int | None = None,
):
    """Allocate a VTCM tensor of ``shape`` (with ``stages`` copies in front).

    Shared by the team if allocated before ``hxl.device_entry``, private to
    each worker after it.  The arena places it 128-byte aligned, or
    ``align``-byte aligned (a power of two, e.g. 2048 for HMX tiles).  The last
    axis is padded to whole vectors (see the module docstring); the view keeps
    the logical width, so ``hxl.rows`` moves only the data and the row loops
    of ``hxl.idioms`` mask the last vector.

    ``pitch`` (elements from one row to the next, at least the width) replaces
    that padding.  A pitch that is not whole vectors is for a buffer that only
    DMA and ``vgather`` address: its rows are not vector aligned, so ``vload`` /
    ``vstore`` of them raise.  llama.cpp gives the staged source of a gather
    ``width + 1`` ("pad row pitch by 1 element to avoid VTCM bank conflicts":
    the lanes of one gather are a pitch apart).  A larger pitch of whole
    vectors gives a row room behind its data, for ``vstoreu``.
    """
    shape, nbytes, width = _vtcm_layout(shape, dtype, stages, align, pitch)
    session = entry.current(required=False)
    context = getattr(entry._TLS, "trace", None)  # pylint: disable=protected-access
    if context is None:
        raise RuntimeError("hxl.vtcm is only valid inside an @hxl.kernel body")
    shared = session is None or session.workers == 1
    record = (name or "vtcm", nbytes, shared)
    if session is None:
        context.vtcm_shared += nbytes
        context.vtcm_buffers.append(record)
    elif session.workers > 1:
        session.vtcm_private += nbytes
        session.vtcm_buffers.append(record)
    else:
        session.vtcm_shared += nbytes
        session.vtcm_buffers.append(record)
    ty = I.Tensor(shape, dtype, scope=VTCM, align=align or -1)
    tensor = I.bind_(I.alloc_tensor(ty_args=[ty]), name=name)
    if shared:
        context.shared_tensors.append(tensor)
    return VBuf(tensor, name=name or "vtcm", width=width if width != shape[-1] else None)


#: An HMX tile: 32 x 32 fp16 with row pairs interleaved (see ``backend.hexagon.hmx``).
HMX_TILE_ELEMS = 1024
HMX_TILE_BYTES = 2048


def hmx_tiles(count: int, *, stages: int | None = None, name: str | None = None):
    """``count`` HMX tiles in VTCM: a ``(count, 1024)`` fp16 buffer, 2048-byte aligned.

    ``buf.ptr(i, 0)`` is tile ``i``, the operand form ``hmx_push`` takes; a tile
    row pair ``p`` is the vector at ``buf.vload(i, 64 * p)``.
    """
    return vtcm((count, HMX_TILE_ELEMS), "float16", stages=stages, name=name, align=HMX_TILE_BYTES)


def hmx_tiles_bytes(count: int, *, stages: int | None = None) -> int:
    """The VTCM bytes of ``hxl.hmx_tiles(count, stages=stages)``."""
    return vtcm_bytes((count, HMX_TILE_ELEMS), "float16", stages=stages, align=HMX_TILE_BYTES)


def vtcm_arena(nbytes: int, *, align: int = HMX_TILE_BYTES, name: str = "arena") -> VBuf:
    """Allocate a raw byte-addressed VTCM scratchpad pool for multi-view ``.view_as(...)`` reuse."""
    if not isinstance(nbytes, int) or nbytes < 1:
        raise ValueError(f"vtcm_arena nbytes must be a positive int, got {nbytes!r}")
    return vtcm((padded(nbytes, "uint8"),), "uint8", align=align, name=name)


def vscatter(region: Rows, offsets, value, *, mask=None, acc: bool = False) -> None:
    """One ``vscatter`` (or accumulating ``vscatter +=`` with ``acc=True``) into VTCM ``region``.

    Mirrors :meth:`VBuf.vgather`: ``offsets`` gives byte offsets into ``region``
    (32 words for 4-byte elements, 64 halfwords for 2-byte elements).  Follow
    with :func:`scatter_release` before DMA, HMX, scalar reads, or kernel exit.
    """
    if not isinstance(region, Rows):
        raise TypeError("vscatter takes its region as hxl.rows(...) of a VTCM view")
    if region.scope != VTCM:
        raise ValueError("vscatter writes VTCM only: use hxl.vtcm for the target region")
    size = _itemsize(region.dtype)
    if size not in (2, 4):
        raise ValueError(f"vscatter moves 2- or 4-byte elements; region holds {region.dtype}")
    if _const(region.n) is not None and _const(region.n) < 1:
        raise ValueError("a vscatter region needs at least one row")
    n_lanes = lanes(region.dtype)
    off_dtype = str(offsets.ty.dtype)
    if off_dtype not in (f"int{8 * size}x{n_lanes}", f"uint{8 * size}x{n_lanes}"):
        raise ValueError(
            f"vscatter of {region.dtype} takes {n_lanes} integer offsets of {8 * size} bits, "
            f"got {off_dtype}"
        )
    limit = region.limit
    if size == 2:
        bound = min(_upper_bound(limit), region.extent_bytes - 1)
        if bound >= HALFWORD_REGION:
            raise ValueError(
                f"a vscatter of 2-byte elements addresses its region with 16-bit offsets: "
                f"this one may span {bound + 1} bytes, more than {HALFWORD_REGION}"
            )
    form = "Vw" if size == 4 else "Vh"
    where = T.reinterpret(region.ptr(), ty="int32")
    if str(value.ty.dtype) != "int32x32":
        value = T.reinterpret(value, ty="int32x32")
    stem = "vscatteracc" if acc else "vscatter"
    if mask is None:
        getattr(T.hvx, f"{stem}_RM{form}V")(where, limit, offsets, value)
    else:
        getattr(T.hvx, f"{stem}_QRM{form}V")(mask, where, limit, offsets, value)


def scatter_release(addr) -> None:
    """Wait for this thread's outstanding HVX ``vgather``/``vscatter`` operations to VTCM."""
    T.hexagon.scatter_release(addr)


def l2fetch(ptr, width_bytes, height=1, stride_bytes=None) -> None:
    """Emit a 2-D L2 cache prefetch (``Q6_l2fetch_AR`` / ``Q6_l2fetch_AP``)."""
    if stride_bytes is None:
        stride_bytes = width_bytes
    w = _const(width_bytes)
    h = _const(height)
    s = _const(stride_bytes)
    if None not in (w, h, s):
        if 0 <= w <= 0xFF and 0 <= h <= 0xFF and 0 <= s <= 0xFF:
            T.hexagon.l2fetch_AR(ptr, ((s & 0xFF) << 16) | ((w & 0xFF) << 8) | (h & 0xFF))
            return
        desc = tvm_tirx.ir.IntImm(
            "int64", ((s & 0xFFFF) << 32) | ((w & 0xFFFF) << 16) | (h & 0xFFFF)
        )
        T.hexagon.l2fetch_AP(ptr, desc)
        return
    w64 = T.cast(width_bytes, "int64") & tvm_tirx.ir.IntImm("int64", 0xFFFF)
    h64 = T.cast(height, "int64") & tvm_tirx.ir.IntImm("int64", 0xFFFF)
    s64 = T.cast(stride_bytes, "int64") & tvm_tirx.ir.IntImm("int64", 0xFFFF)
    T.hexagon.l2fetch_AP(ptr, (s64 << 32) | (w64 << 16) | h64)


def is_shared(tensor) -> bool:
    """Whether a VTCM tensor of the kernel being traced is shared by the team."""
    context = getattr(entry._TLS, "trace", None)  # pylint: disable=protected-access
    return context is not None and any(t.same_as(tensor) for t in context.shared_tensors)


def local(shape, dtype: str = "float32", *, name: str | None = None):
    """A register tensor (scope ``local``): loop-carried vectors and scalars."""
    tensor = I.bind_(
        I.alloc_tensor(ty_args=[I.Tensor(tuple(shape), dtype, scope="local")]), name=name
    )
    return VBuf(tensor, name=name or "local")


# ---------------------------------------------------------------------------
# DMA row descriptors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rows:
    """``n`` rows of a 2-D view of a tensor: the operand of one DMA descriptor, or
    the region of a gather."""

    tensor: object
    lead: tuple  # fixed leading indices of the tensor
    r0: object
    n: object
    c0: object
    width: object  # elements per row moved: an int, or an expression (a last, short block)
    pitch: object  # elements between two rows of the view (``step`` rows of the tensor)
    step: int = 1  # rows of the tensor from one row of the view to the next

    @property
    def dtype(self) -> str:
        return _dtype_of(self.tensor)

    @property
    def row_bytes(self):
        return self.width * _itemsize(self.dtype)

    @property
    def pitch_bytes(self) -> int:
        return self.pitch * _itemsize(self.dtype)

    @property
    def limit(self):
        """Byte offset of the view's last byte from its first: the ``Mu`` of a gather."""
        return ((self.n - 1) * self.pitch + self.width) * _itemsize(self.dtype) - 1

    @property
    def _row_stride(self):
        """Elements between adjacent rows of the underlying 2-D layout."""
        return self.pitch if self.step == 1 else self.pitch // self.step

    @property
    def extent_bytes(self) -> int:
        """Bytes of the tensor's last two axes: no view of them spans more."""
        shape = _shape_of(self.tensor)
        count = shape[-2] if len(shape) > 1 else 1
        return count * self._row_stride * _itemsize(self.dtype)

    @property
    def scope(self) -> str:
        return str(self.tensor.ty.scope)

    def ptr(self):
        shape = _shape_of(self.tensor)
        row_stride = self._row_stride
        if len(shape) == 1:
            elem = self.c0 if _const(self.r0) == 0 else self.r0 * row_stride + self.c0
            return T.address_of(self.tensor[elem])
        if _same_size(row_stride, shape[-1]) or (_const(self.r0) == 0 and _const(self.c0) == 0):
            return T.address_of(self.tensor[(*self.lead, self.r0, self.c0)])
        elem = self.c0 if _const(self.r0) == 0 else self.r0 * row_stride + self.c0
        cols = shape[-1]
        return T.address_of(self.tensor[(*self.lead, elem // cols, elem % cols)])

    def take(self, first, n, cols=None) -> Rows:
        """Rows ``first .. first + n - 1`` of this view, and ``cols=(c0, width)`` of each.

        A window of a window: positions count from this view's first row and
        column, so a copy in blocks can step through any view.
        """
        c0, width = (0, self.width) if cols is None else cols
        for what, start, count, have in (
            ("rows", first, n, self.n),
            ("columns", c0, width, self.width),
        ):
            if None in (_const(start), _const(count), _const(have)):
                continue
            last = _const(start) + _const(count) - 1
            if _const(start) < 0 or _const(count) < 1 or last >= _const(have):
                raise ValueError(
                    f"{what} {_const(start)}..{last} are not inside a view of {_const(have)}"
                )
        return replace(self, r0=self.r0 + first * self.step, n=n, c0=self.c0 + c0, width=width)


def rows(t, r0=0, n=1, *, cols=None, step=1, pitch=None):
    """``n`` rows starting at row ``r0`` of tensor or VTCM view ``t``.

    ``t`` is seen as a matrix over its last two axes.  A 1-D tensor, or a view
    with only one axis left (``buf[stage][row]``), is a single row.
    ``cols=(c0, width)`` takes a column range of each row instead of all of it.
    ``step`` takes rows ``r0, r0 + step, r0 + 2 * step, ...``: one of ``step``
    interleaved groups of rows (a DMA descriptor's row pitch is ``step`` rows).
    ``pitch`` overrides the element distance between adjacent rows (for a DDR
    tensor whose runtime row stride differs from its declared last dimension).
    """
    if not isinstance(step, int) or step < 1:
        raise ValueError(f"step={step!r} must be a positive int")
    if isinstance(t, VBuf):
        tensor, lead, left = t.tensor, tuple(t.prefix), len(t.shape)
    else:
        tensor, lead, left = t, (), len(_shape_of(t))
    shape = _shape_of(tensor)
    row_pitch = shape[-1] if pitch is None else pitch
    if isinstance(t, VBuf) and pitch is None and not isinstance(row_pitch, int):
        raise TypeError("rows() needs a static row length on VTCM views")
    data = t.width if isinstance(t, VBuf) and pitch is None and t.width is not None else row_pitch
    if left == 1:
        if lead:  # the row index is the last fixed index
            lead, r0 = lead[:-1], lead[-1]
        elif _const(r0) != 0 and pitch is None:
            raise ValueError("a 1-D tensor is one row; r0 must be 0")
    elif left != 2:
        raise ValueError(f"rows() needs a 2-D view; this one has {left} axes left")
    c0, width = (0, data) if cols is None else cols
    if _const(width) is not None and isinstance(row_pitch, int):
        width = _const(width)
        if not 0 < width <= row_pitch:
            raise ValueError(f"a row view takes 1..{row_pitch} elements of a row, got {width}")
        first = _const(c0)
        if first is not None and not 0 <= first <= row_pitch - width:
            raise ValueError(
                f"columns {first}..{first + width - 1} are not inside a row of {row_pitch}"
            )
    if step > 1 and left == 1 and pitch is None:
        raise ValueError("a single row has no other rows to step to")
    stride = row_pitch if step == 1 else row_pitch * step
    return Rows(tensor, lead, r0, n, c0, width, stride, step)


#: The UDMA descriptor's row count field is 16 bits (llama.cpp dma_queue).
MAX_DMA_ROWS = 65535

#: Bytes a ``vgather`` of 2-byte elements may span: its offsets are 16 bits, and
#: llama.cpp keeps them non-negative as ``int16`` (``region_size <= 32768``).
HALFWORD_REGION = 32768


def _same_size(a, b) -> bool:
    """Whether two row sizes are surely equal: one int, or one expression."""
    if _const(a) is not None or _const(b) is not None:
        return _const(a) == _const(b)
    return tvm_ffi.structural_equal(a, b)


def dma(dst: Rows, src: Rows, *, nrows=None):
    """Push one 2-D DMA job copying ``src`` rows to ``dst`` rows.

    Emits exactly one ``T.hexagon.dma_push(dst, src, dst_pitch, src_pitch,
    row_bytes, nrows)``.  ``nrows`` defaults to ``src.n``; pass ``0`` for a
    dummy push that only occupies a queue slot.  A row width that is only
    known at run time (the last, short block of a row) must be the same
    expression on both sides.
    """
    if not _same_size(dst.row_bytes, src.row_bytes):
        raise ValueError(
            f"DMA row size mismatch: dst rows are {dst.row_bytes} B, src rows {src.row_bytes} B"
        )
    n = src.n if nrows is None else nrows
    cap = _const(dst.n)
    if cap is not None and _const(n) is not None and _const(n) > cap:
        raise ValueError(f"DMA moves {_const(n)} rows into a {cap}-row destination")
    T.hexagon.dma_push(dst.ptr(), src.ptr(), dst.pitch_bytes, src.pitch_bytes, src.row_bytes, n)


#: Hardware UDMA row_size field limit (16 bits).
MAX_DMA_ROW_BYTES = 65535


def dma_1d(dst_ptr, src_ptr, nbytes, *, dummy: bool = False) -> None:
    """Push one 1-D byte-addressed DMA copy (for irregular/ragged/MoE/paged-KV transfers)."""
    c = _const(nbytes)
    if c is not None and not 0 <= c <= MAX_DMA_ROW_BYTES:
        raise ValueError(
            f"dma_1d transfers at most {MAX_DMA_ROW_BYTES} bytes per descriptor, got {c}; "
            "use dma_2d or split into chunks"
        )
    nrows = 0 if dummy else 1
    T.hexagon.dma_push(dst_ptr, src_ptr, nbytes, nbytes, nbytes, nrows)


def dma_2d(dst_ptr, src_ptr, dst_stride_bytes, src_stride_bytes, row_bytes, nrows) -> None:
    """Push one raw 2-D byte-addressed DMA copy with arbitrary dynamic strides and counts."""
    T.hexagon.dma_push(dst_ptr, src_ptr, dst_stride_bytes, src_stride_bytes, row_bytes, nrows)
