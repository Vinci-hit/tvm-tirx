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
"""hexagon-lite primitives: entry, memory, the DMA stream, idioms and the IR contract."""

# No `from __future__ import annotations`: @hxl.kernel reads live annotations.

import math
import re

import numpy as np
import pytest

import tvm_tirx.backend.hexagon.lite as hxl
import tvm_tirx.testing
from tvm_tirx.backend.hexagon.lite import idioms as hi

F32 = "float32"
F16 = "float16"
I32 = "int32"  # a scalar parameter's annotation is its dtype


def kinds(report):
    return {f.kind for f in report.findings}


# -- the IR contract -----------------------------------------------------------


def test_contract_rejects_a_direct_ddr_load():
    with pytest.raises(hxl.ContractError, match="ddr_load"):

        @hxl.kernel()
        def bad(X: hxl.Tensor((4, 32), F32), Y: hxl.Tensor((4, 32), F32)):
            hxl.device_entry(workers=1)
            buf = hxl.vtcm((32,), F32)
            buf.vstore(0, X[0, hxl.Ramp(0, 1, 32)])
            hi.copy(hxl.rows(Y, 0, 1), hxl.rows(buf))


def test_contract_rejects_a_direct_ddr_store():
    with pytest.raises(hxl.ContractError, match="ddr_store"):

        @hxl.kernel()
        def bad(Y: hxl.Tensor((4, 32), F32)):
            hxl.device_entry(workers=1)
            hxl.tensor_store(Y, [0, 0], hxl.float32(1))


def test_contract_rejects_a_masked_store_to_ddr():
    with pytest.raises(hxl.ContractError, match=r"ddr_store.*vmem_QRIV"):

        @hxl.kernel()
        def bad(Y: hxl.Tensor((4, 32), F32)):
            hxl.device_entry(workers=1)
            hxl.hvx.vmem_QRIV(hxl.hvx.Q_vsetq_R(8), hxl.address_of(Y[0, 0]), hi.splat_f32(1.0))


def test_contract_allows_ddr_addresses_for_dma():
    @hxl.kernel()
    def ok(X: hxl.Tensor((4, 32), F32), Y: hxl.Tensor((4, 32), F32)):
        hxl.device_entry(workers=1)
        buf = hxl.vtcm((4, 32), F32)
        hi.copy(hxl.rows(buf, 0, 4), hxl.rows(X, 0, 4))
        hi.copy(hxl.rows(Y, 0, 4), hxl.rows(buf, 0, 4))

    assert hxl.inspect_contract(ok.func) == []


def _region(view):
    return hxl.reinterpret(view, ty="int32")


@pytest.mark.parametrize("what", ["region", "destination", "scatter"])
def test_contract_rejects_a_gather_or_scatter_outside_vtcm(what):
    kind = "scatter_not_vtcm" if what == "scatter" else "gather_not_vtcm"
    with pytest.raises(hxl.ContractError, match=rf"{kind}.* X \(global\)"):

        @hxl.kernel()
        def bad(X: hxl.Tensor((32, 32), F32)):
            hxl.device_entry(workers=1)
            buf = hxl.vtcm((32, 32), F32)
            offsets = hi.const_vec(range(0, 128, 4))
            ddr, vtcm = hxl.address_of(X[0, 0]), buf.ptr(0, 0)
            if what == "region":
                hxl.hvx.vgather_ARMVw(vtcm, _region(ddr), 127, offsets)
            elif what == "destination":
                hxl.hvx.vgather_ARMVw(ddr, _region(vtcm), 127, offsets)
            else:
                hxl.hvx.vscatter_RMVwV(_region(ddr), 127, offsets, hi.zero())


def test_string_annotations_get_a_clear_error():
    with pytest.raises(TypeError, match="from __future__ import annotations"):

        @hxl.kernel()
        def bad(X: "hxl.Tensor((4, 32), 'float32')"):
            hxl.device_entry(workers=1)


# -- entry and memory ------------------------------------------------------------


def test_vtcm_capacity_is_checked_at_trace_time():
    with pytest.raises(ValueError, match="bytes of VTCM"):

        @hxl.kernel()
        def big(X: hxl.Tensor((4, 32), F32)):
            hxl.device_entry(workers=6)
            hxl.vtcm((8192, 64), F32)  # 2 MiB per worker x 6 > 8 MiB


def test_dma_rejects_mismatched_rows():
    with pytest.raises(ValueError, match="row size mismatch"):

        @hxl.kernel()
        def bad(X: hxl.Tensor((4, 64), F32)):
            hxl.device_entry(workers=1)
            buf = hxl.vtcm((4, 32), F32)
            hxl.dma(hxl.rows(buf, 0, 4), hxl.rows(X, 0, 4))


def test_rows_with_a_step_interleave_groups():
    """``hxl.rows(..., step=G)``: every G-th row, one DMA descriptor with a G-row pitch.
    Two groups of 3 rows go to the even and the odd rows of a buffer and back out."""

    seen = {}

    @hxl.kernel()
    def interleave(X: hxl.Tensor((6, 32), F32), Y: hxl.Tensor((6, 32), F32)):
        hxl.device_entry(workers=1)
        buf = hxl.vtcm((6, 32), F32)
        hi.copy_all([(hxl.rows(buf, g, 3, step=2), hxl.rows(X, 3 * g, 3)) for g in (0, 1)])
        hi.copy(hxl.rows(Y, 0, 6), hxl.rows(buf, 0, 6))
        seen["view"] = hxl.rows(X, 1, 2, step=2)
        with pytest.raises(ValueError, match="positive int"):
            hxl.rows(X, 0, 2, step=0)

    x = np.arange(6 * 32, dtype=np.float32).reshape(6, 32)
    want = x[[0, 3, 1, 4, 2, 5]]
    report = interleave.check({"X": x, "Y": np.zeros_like(x)}, lambda **_: {"Y": want})
    assert report.verdict == "clean", report.format()
    view = seen["view"]  # rows 1 and 3 of X: a pitch of two rows; its second row is row 3
    assert (view.pitch, view.step, view.take(1, 1).r0) == (64, 2, 3)


def test_vector_access_must_be_aligned():
    with pytest.raises(ValueError, match="multiple of 32"):

        @hxl.kernel()
        def bad(X: hxl.Tensor((4, 64), F32)):
            hxl.device_entry(workers=1)
            hxl.vtcm((64,), F32).vload(16)


def test_vtcm_rows_are_padded_to_whole_vectors():
    seen = {}

    @hxl.kernel()
    def k(X: hxl.Tensor((3, 100), F32), H: hxl.Tensor((37,), F16)):
        hxl.device_entry(workers=1)
        x = hxl.vtcm((3, 100), F32, stages=2)
        h = hxl.vtcm((37,), F16)
        seen.update(x=x, h=h, rows=hxl.rows(x[1], 0, 3), row=hxl.rows(h))

    x, h = seen["x"], seen["h"]
    assert x.shape == (2, 3, 100) and x[1].shape == (3, 100) and x[1][2].shape == (100,)
    assert x.pitch == 128 and tuple(int(d) for d in x.tensor.ty.shape) == (2, 3, 128)
    assert h.shape == (37,) and h.pitch == 64
    # A DMA moves the data, not the padding; rows start a whole vector apart.
    rows = seen["rows"]
    assert (rows.width, rows.pitch, rows.row_bytes, rows.pitch_bytes) == (100, 128, 400, 512)
    assert (seen["row"].width, seen["row"].row_bytes) == (37, 74)
    script = k.func.script()
    assert "T.hexagon.dma_push" not in script  # nothing moved: the views alone


def test_masked_vstore_writes_the_first_elements():
    @hxl.kernel()
    def k(X: hxl.Tensor((32,), F32), Y: hxl.Tensor((32,), F32)):
        hxl.device_entry(workers=1)
        v = hxl.vtcm((32,), F32)
        hi.copy(hxl.rows(v), hxl.rows(X))
        out = hxl.vtcm((32,), F32)
        hi.copy(hxl.rows(out), hxl.rows(Y))
        out.vstore(0, hi.mul_f32(v.vload(0), hi.splat_f32(2.0)), count=5)
        hi.copy(hxl.rows(Y), hxl.rows(out))

    assert "T.hvx.vmem_QRIV(T.hvx.Q_vsetq_R(20)" in k.func.script()
    x = np.arange(32, dtype=np.float32)
    y = np.full(32, -1.0, np.float32)
    want = y.copy()
    want[:5] = 2 * x[:5]
    assert k.check({"X": x, "Y": y}, {"Y": want}, rtol=0, atol=0).verdict == "clean"
    with pytest.raises(ValueError, match=r"static count in 1\.\.31"):

        @hxl.kernel()
        def bad(X: hxl.Tensor((32,), F32)):
            hxl.device_entry(workers=1)
            hxl.vtcm((32,), F32).vstore(0, hi.zero(), count=32 + 1)


def test_copy_shared_needs_a_shared_buffer():
    with pytest.raises(ValueError, match=r"before hxl\.device_entry"):

        @hxl.kernel()
        def bad(W: hxl.Tensor((32,), F32)):
            hxl.device_entry(workers=6)
            private = hxl.vtcm((32,), F32)
            hi.copy_shared(hxl.rows(private), hxl.rows(W))


def test_worker_ids_cover_the_team():
    @hxl.kernel()
    def ids(Y: hxl.Tensor((6, 32), "int32")):
        hxl.device_entry(workers=6)
        buf = hxl.vtcm((32,), "int32")
        buf.vstore(0, hxl.hvx.V_vsplat_R(hxl.worker_id()))
        hi.copy(hxl.rows(Y, hxl.worker_id(), 1), hxl.rows(buf))

    report = ids.check(
        {"Y": np.zeros((6, 32), np.int32)},
        {"Y": np.repeat(np.arange(6, dtype=np.int32)[:, None], 32, 1)},
    )
    assert report.verdict == "clean", report.format()


def leader_and_parallel(workers):
    @hxl.kernel()
    def k(X: hxl.Tensor((32,), F32)):
        buf = hxl.vtcm((4, 32), F32, name="buf")
        hxl.device_entry(workers=workers)
        with hxl.leader():
            buf.vstore(0, 0, hi.zero())
        with hxl.parallel(4) as i:
            buf.vstore(i, 0, hi.zero())

    return k.func.script()


def test_leader_and_parallel_are_plain_code_for_one_worker():
    team = leader_and_parallel(6)
    assert "if worker == 0:" in team and "T.parallel(0, 4)" in team, team
    one = leader_and_parallel(1)
    assert "if " not in one and "parallel" not in one and "range(4)" in one, one


# What only worker 0 reaches cannot be team work; one worker or six, the trace says so.
@pytest.mark.parametrize("workers", [1, 6])
@pytest.mark.parametrize("what", ["barrier", "parallel"])
def test_team_calls_inside_leader_are_rejected(what, workers):
    with pytest.raises(RuntimeError, match=rf"hxl\.{what}.* inside hxl\.leader\(\)"):

        @hxl.kernel()
        def bad(X: hxl.Tensor((32,), F32)):
            buf = hxl.vtcm((4, 32), F32, name="buf")
            hxl.device_entry(workers=workers)
            with hxl.leader():
                if what == "barrier":
                    hxl.barrier()
                else:
                    hi.tiles_from_rows(hxl.hmx_tiles(1), buf, 1, 1, parallel=True)


# -- the DMA stream ----------------------------------------------------------------


def make_copy_kernel(rows, cols=32, block=2, depth=2, workers=3):
    """Y = X + 1 through one stream: the smallest load/compute/store pipeline."""

    @hxl.kernel()
    def plus_one(X: hxl.Tensor((rows, cols), F32), Y: hxl.Tensor((rows, cols), F32)):
        hxl.device_entry(workers=workers)
        blocks = hi.row_blocks(rows, block)
        xs = hxl.vtcm((block, cols), F32, stages=depth)
        ys = hxl.vtcm((block, cols), F32, stages=depth)

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                one = hi.splat_f32(1.0)
                hi.row_map(lambda v: hi.add_f32(v, one), outs[0][r], [ins[0][r]])

        hxl.stream(
            blocks.count,
            loads=[(xs, blocks.of(X))],
            stores=[(ys, blocks.of(Y))],
            compute=compute,
            depth=depth,
        )

    return plus_one


@pytest.mark.parametrize("rows", [1, 2, 3, 5, 7, 12, 13])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_stream_is_clean_for_any_task_count(rows, depth):
    x = np.random.default_rng(rows).standard_normal((rows, 32)).astype(np.float32)
    report = make_copy_kernel(rows, depth=depth).check(
        {"X": x, "Y": np.zeros_like(x)}, {"Y": x + 1}, rtol=1e-6, atol=1e-6
    )
    assert report.verdict == "clean", report.format()


def test_stream_with_loads_only_and_stores_only():
    rows, cols = 9, 64

    @hxl.kernel()
    def sum_then_fill(
        X: hxl.Tensor((rows, cols), F32),
        S: hxl.Tensor((6, 32), F32),
        Y: hxl.Tensor((rows, cols), F32),
    ):
        hxl.device_entry(workers=6)
        blocks = hi.row_blocks(rows, 2)
        part = hxl.local((32,), F32)
        part.vstore(0, hi.splat_f32(0.0))
        xs = hxl.vtcm((2, cols), F32, stages=2)

        def add_rows(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                total = hi.row_reduce(hi.add_f32, part.vload(0), [ins[0][r]])
                part.vstore(0, total)

        hxl.stream(blocks.count, loads=[(xs, blocks.of(X))], compute=add_rows)  # input only
        out = hxl.vtcm((32,), F32)
        out.vstore(0, hi.reduce_sum_f32(part.vload(0)))
        hi.copy(hxl.rows(S, hxl.worker_id(), 1), hxl.rows(out))

        ys = hxl.vtcm((2, cols), F32, stages=2)

        def fill(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                seven = hi.splat_f32(7.0)
                hi.row_map(lambda: seven, outs[0][r], [], n=cols)

        hxl.stream(blocks.count, stores=[(ys, blocks.of(Y))], compute=fill)  # output only

    x = np.random.default_rng(0).standard_normal((rows, cols)).astype(np.float32)
    per_worker = [x[2 * w * 1 : 2 * w + 2].sum() if 2 * w < rows else 0.0 for w in range(6)]
    want_s = np.repeat(np.array(per_worker, np.float32)[:, None], 32, 1)
    report = sum_then_fill.check(
        {"X": x, "S": np.zeros((6, 32), np.float32), "Y": np.zeros_like(x)},
        {"S": want_s, "Y": np.full_like(x, 7.0)},
        rtol=1e-5,
        atol=1e-5,
    )
    assert report.verdict == "clean", report.format()


def make_shared_copy_kernel(rows, cols=64, block=4, depth=2, workers=6):
    """Y = X + 1 through one stream for the whole team: worker 0 moves blocks of
    rows, every worker adds 1 to its share of each block's vectors."""
    per_row = cols // 32

    @hxl.kernel()
    def plus_one_team(X: hxl.Tensor((rows, cols), F32), Y: hxl.Tensor((rows, cols), F32)):
        xs = hxl.vtcm((block, cols), F32, stages=depth, name="xs")  # shared: before the entry
        ys = hxl.vtcm((block, cols), F32, stages=depth, name="ys")
        hxl.device_entry(workers=workers)

        def nrows(t):
            return hxl.min(block, rows - t * block)

        def compute(t, ins, outs):
            one = hi.splat_f32(1.0)
            with hxl.parallel(block * per_row) as u:
                r, c = u // per_row, u % per_row
                with hxl.if_(r < nrows(t)), hxl.then_():
                    outs[0].vstore(r, 32 * c, hi.add_f32(ins[0].vload(r, 32 * c), one))

        hxl.stream(
            -(-rows // block),
            loads=[(xs, lambda t: hxl.rows(X, t * block, nrows(t)))],
            stores=[(ys, lambda t: hxl.rows(Y, t * block, nrows(t)))],
            compute=compute,
            depth=depth,
            shared=True,
        )

    return plus_one_team


@pytest.mark.parametrize("rows", [1, 4, 5, 13])
@pytest.mark.parametrize("depth", [2, 3, 4])
def test_shared_stream_is_clean_for_any_task_count(rows, depth):
    x = np.random.default_rng(rows).standard_normal((rows, 64)).astype(np.float32)
    report = make_shared_copy_kernel(rows, depth=depth).check(
        {"X": x, "Y": np.zeros_like(x)}, {"Y": x + 1}, rtol=1e-6, atol=1e-6
    )
    assert report.verdict == "clean", report.format()


def test_shared_stream_needs_a_slot_more_than_its_stages():
    # Worker 0 pushes a task's stores one barrier after its last stage, when the pops
    # of the next task are already behind it.
    with pytest.raises(ValueError, match="shared 1-stage stream needs depth >= 2"):
        make_shared_copy_kernel(8, depth=1)


def test_slots_are_free_when_a_shared_stream_returns():
    # The stream ends with worker 0's flush and a barrier, so the team may write a
    # store slot at once: without the barrier its last DMA store could still read it.
    rows, block = 12, 4

    @hxl.kernel()
    def reuse(
        X: hxl.Tensor((rows, 32), F32),
        Y: hxl.Tensor((rows, 32), F32),
        Z: hxl.Tensor((block, 32), F32),
    ):
        xs = hxl.vtcm((block, 32), F32, stages=2, name="xs")
        ys = hxl.vtcm((block, 32), F32, stages=2, name="ys")
        hxl.device_entry(workers=6)
        one = hi.splat_f32(1.0)

        def compute(t, ins, outs):
            with hxl.parallel(block) as r:
                outs[0].vstore(r, 0, hi.add_f32(ins[0].vload(r, 0), one))

        hxl.stream(
            rows // block,
            loads=[(xs, lambda t: hxl.rows(X, t * block, block))],
            stores=[(ys, lambda t: hxl.rows(Y, t * block, block))],
            compute=compute,
            shared=True,
        )
        with hxl.parallel(block) as r:
            ys[0].vstore(r, 0, one)
        hxl.barrier()
        with hxl.leader():
            hi.copy(hxl.rows(Z, 0, block), hxl.rows(ys[0], 0, block))

    x = np.random.default_rng(0).standard_normal((rows, 32)).astype(np.float32)
    ones = np.ones((block, 32), np.float32)
    report = reuse.check(
        {"X": x, "Y": np.zeros_like(x), "Z": np.zeros_like(ones)},
        {"Y": x + 1, "Z": ones},
        rtol=1e-6,
        atol=1e-6,
    )
    assert report.verdict == "clean", report.format()


def test_shared_stream_needs_shared_slots():
    with pytest.raises(ValueError, match=r"before hxl\.device_entry"):

        @hxl.kernel()
        def bad(X: hxl.Tensor((4, 32), F32)):
            hxl.device_entry(workers=6)
            xs = hxl.vtcm((1, 32), F32, stages=2)  # private to each worker
            hxl.stream(
                4, loads=[(xs, lambda t: hxl.rows(X, t, 1))], compute=lambda *_: None, shared=True
            )


# -- bugs that hexagon-lite still lets an agent write, and the harness catches ----


def make_broadcast_kernel(bug=None):
    rows, cols = 12, 32

    @hxl.kernel()
    def add_row(
        A: hxl.Tensor((rows, cols), F32),
        B: hxl.Tensor((cols,), F32),
        C: hxl.Tensor((rows, cols), F32),
    ):
        b = hxl.vtcm((cols,), F32, name="b")
        hxl.device_entry(workers=6)
        if bug == "every_worker_copies":
            hi.copy(hxl.rows(b), hxl.rows(B))
            hxl.barrier()
        elif bug == "no_barrier":
            with hxl.if_(hxl.worker_id() == 0), hxl.then_():
                hi.copy(hxl.rows(b), hxl.rows(B))
        else:
            hi.copy_shared(hxl.rows(b), hxl.rows(B))
        blocks = hi.row_blocks(rows, 2)
        if bug == "overlapping_split":
            blocks.begin = hi.let(hxl.worker_id() // 2)  # two workers per block
        a_s = hxl.vtcm((2, cols), F32, stages=2)
        c_s = hxl.vtcm((2, cols), F32, stages=2)

        def compute(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                hi.row_map(hi.add_f32, outs[0][r], [ins[0][r], b])

        hxl.stream(
            blocks.count, loads=[(a_s, blocks.of(A))], stores=[(c_s, blocks.of(C))], compute=compute
        )

    return add_row


def broadcast_check(bug):
    rng = np.random.default_rng(0)
    a = rng.standard_normal((12, 32)).astype(np.float32)
    b = rng.standard_normal(32).astype(np.float32)
    return make_broadcast_kernel(bug).check(
        {"A": a, "B": b, "C": np.zeros_like(a)}, {"C": a + b}, rtol=1e-6, atol=1e-6
    )


def test_broadcast_kernel_is_clean():
    report = broadcast_check(None)
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize(
    "bug, expected",
    [
        ("every_worker_copies", {"write_write"}),
        ("no_barrier", {"write_read"}),
        ("overlapping_split", {"write_write"}),
    ],
)
def test_planted_team_bug_is_caught(bug, expected):
    report = broadcast_check(bug)
    assert report.verdict == "error", report.format()
    assert expected <= kinds(report), report.format()


# -- idioms vs numpy ---------------------------------------------------------------

EDGE = np.array(
    [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        1.5,
        -1.5,
        2.0,
        3.75,
        -3.75,
        1e-3,
        -1e-3,
        7.0,
        -7.0,
        20.0,
        -20.0,
        80.0,
        -80.0,
        100.0,
        -100.0,
        1e6,
        -1e6,
        1e-30,
        8.5e6,
        -8.5e6,
        0.999,
        -0.999,
        2.5,
        -2.5,
        123.456,
        -123.456,
    ],
    np.float32,
)


def run_vector_idiom(fn, x, out_dtype=None):
    """``fn`` over the vectors of ``x`` (f32 or f16); the output is ``out_dtype`` (or x's)."""
    n, dtype = x.size, str(x.dtype)
    out_dtype = out_dtype or dtype

    @hxl.kernel()
    def idiom(X: hxl.Tensor((n,), dtype), Y: hxl.Tensor((n,), out_dtype)):
        hxl.device_entry(workers=1)
        xv = hxl.vtcm((n,), dtype)
        yv = hxl.vtcm((n,), out_dtype)
        hi.copy(hxl.rows(xv), hxl.rows(X))
        hi.row_map(fn, yv, [xv])
        hi.copy(hxl.rows(Y), hxl.rows(yv))

    result = idiom.run({"X": x, "Y": np.zeros(n, out_dtype)})
    assert result.report.verdict == "clean", result.report.format()
    return result.outputs["Y"]


def test_floor_and_truncate_match_numpy():
    got = run_vector_idiom(hi.floor_f32, EDGE)
    want = np.floor(EDGE)
    # llama.cpp's hvx_vec_floor_f32 reads -0.0 as negative with a negative
    # exponent and returns -1.0; the port keeps that (exp_f32 is still exact there).
    want[1] = -1.0
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(
        run_vector_idiom(hi.truncate_f32, EDGE, "int32"), np.trunc(EDGE).astype(np.int32)
    )


@pytest.mark.parametrize(
    "fn, ref, domain, rtol",
    [
        (hi.exp_f32, np.exp, (-80, 80), 1e-5),  # degree-7 polynomial: a few ulp
        (hi.inverse_f32, np.reciprocal, (0.01, 1e4), 2e-6),
        (hi.rsqrt_f32, lambda x: 1 / np.sqrt(x), (1e-4, 1e4), 2e-6),
        (hi.neg_f32, np.negative, (-1e6, 1e6), 0),
        (hi.abs_f32, np.abs, (-1e6, 1e6), 0),
        (hi.relu_f32, lambda x: np.maximum(x, 0), (-1e6, 1e6), 0),
        (hi.step_f32, lambda x: np.where(x > 0, 1.0, 0.0), (-3, 3), 0),
        (hi.sgn_f32, np.sign, (-3, 3), 0),
        (hi.ceil_f32, np.ceil, (-300, 300), 0),
        (hi.clamp_f16_f32, lambda x: np.clip(x, -65504, 65504), (-1e6, 1e6), 0),
        (hi.inverse_f32_guard, np.reciprocal, (0.01, 1e4), 2e-6),
    ],
)
def test_math_idioms_match_numpy(fn, ref, domain, rtol):
    rng = np.random.default_rng(1)
    x = rng.uniform(*domain, 256).astype(np.float32)
    got = run_vector_idiom(fn, x)
    np.testing.assert_allclose(got, ref(x.astype(np.float64)), rtol=rtol, atol=1e-30)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * x * (1 + 0.044715 * x * x)))


erf = np.vectorize(math.erf, otypes=[np.float64])

# idiom, numpy, domain, rtol, atol.  The tolerances are about twice what the
# approximations cost: the fast sigmoid's rational is 3.6e-6 off at worst, erf
# (Abramowitz & Stegun 7.1.26) a few 1e-7, log (4.1.44) 3e-8 plus rounding.
ACTIVATIONS = {
    "fast_sigmoid": (hi.fast_sigmoid_f32, sigmoid, (-86.9, 86.9), 8e-6, 0),
    "sigmoid": (hi.sigmoid_f32, sigmoid, (-86.9, 86.9), 8e-6, 0),
    "silu": (hi.silu_f32, lambda x: x * sigmoid(x), (-30, 30), 8e-6, 0),
    "tanh": (hi.tanh_f32, np.tanh, (-12, 12), 0, 2.5e-6),
    "gelu": (hi.gelu_f32, gelu_tanh, (-12, 12), 1e-6, 2e-6),
    "gelu_quick": (hi.gelu_quick_f32, lambda x: x * sigmoid(1.702 * x), (-12, 12), 1e-6, 2e-6),
    "gelu_erf": (
        hi.gelu_erf_f32,
        lambda x: 0.5 * x * (1 + erf(x / math.sqrt(2))),
        (-12, 12),
        1e-6,
        1e-6,
    ),
    "erf": (hi.erf_f32, erf, (-6, 6), 0, 1.5e-6),
    "softplus": (hi.softplus_f32, lambda x: np.logaddexp(0, x), (-30, 30), 1e-6, 3e-7),
}


@pytest.mark.parametrize("name", sorted(ACTIVATIONS))
def test_activations_match_numpy(name):
    fn, ref, domain, rtol, atol = ACTIVATIONS[name]
    x = np.random.default_rng(1).uniform(*domain, 1024).astype(np.float32)
    got = run_vector_idiom(fn, x)
    np.testing.assert_allclose(got, ref(x.astype(np.float64)), rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "fn, ref, rtol, atol",
    [
        (hi.sqrt_f32, np.sqrt, 5e-7, 0),
        (hi.log_f32, np.log, 1e-6, 1e-7),
    ],
)
def test_sqrt_and_log_match_numpy_over_twelve_decades(fn, ref, rtol, atol):
    x = np.exp(np.random.default_rng(1).uniform(np.log(1e-6), np.log(1e6), 1024))
    x = np.append(x, [1.0, 2.0, 0.5, 1 + 2**-23, 1 - 2**-24]).astype(np.float32)
    got = run_vector_idiom(fn, x)
    np.testing.assert_allclose(got, ref(x.astype(np.float64)), rtol=rtol, atol=atol)


def test_sigmoid_is_guarded_where_the_fast_one_leaves_its_range():
    x = np.array([-1e30, -100, -87, 87, 100, 1e30], np.float32)
    want = np.array([0, 0, 0, 1, 1, 1], np.float32)
    np.testing.assert_array_equal(run_vector_idiom(hi.sigmoid_f32, x), want)
    # Unguarded, 4**n no longer fits the exponent field: nothing like a sigmoid.
    wild = run_vector_idiom(hi.fast_sigmoid_f32, x)
    assert not np.allclose(wild, want, atol=1e-3)
    # The functions built on it inherit the guard.
    np.testing.assert_array_equal(run_vector_idiom(hi.tanh_f32, x), [-1, -1, -1, 1, 1, 1])
    np.testing.assert_array_equal(run_vector_idiom(hi.silu_f32, x)[3:], x[3:])


def test_sign_and_rounding_idioms_at_their_edges():
    nan = np.float32(np.nan)
    np.testing.assert_array_equal(run_vector_idiom(hi.ceil_f32, EDGE), np.ceil(EDGE))
    assert not np.signbit(run_vector_idiom(hi.ceil_f32, EDGE)[0])  # +0 stays +0, not 1
    x = np.array([0.0, -0.0, nan, 1e-30, -1e-30, np.inf, -np.inf], np.float32)
    np.testing.assert_array_equal(run_vector_idiom(hi.sgn_f32, x), [0, 0, 0, 1, -1, 1, -1])
    np.testing.assert_array_equal(run_vector_idiom(hi.step_f32, x), [0, 0, 0, 1, 0, 1, 0])
    # A compare is false for NaN: clamp passes it through, as ggml's CPU clamp does.
    got = run_vector_idiom(lambda v: hi.clamp_f32(v, -1.5, 2.0), x)
    np.testing.assert_array_equal(got, np.array([0, -0.0, nan, 1e-30, -1e-30, 2, -1.5], F32))
    # exp(-x^2) underflows for |x| > 9.4: erf is exactly +-1 there, gelu_erf x or 0.
    far = np.array([-50, -10.5, 10.5, 50], np.float32)
    np.testing.assert_array_equal(run_vector_idiom(hi.erf_f32, far), [-1, -1, 1, 1])
    np.testing.assert_array_equal(run_vector_idiom(hi.gelu_erf_f32, far), [0, 0, 10.5, 50])
    large = np.array([20.5, 50, 1e30], np.float32)  # softplus is x itself past 20
    np.testing.assert_array_equal(run_vector_idiom(hi.softplus_f32, large), large)


def test_division_by_zero_is_zero():
    # llama.cpp's guarded inverse: where 1/b is infinite or NaN the quotient is 0.
    b = np.array([0.0, -0.0, np.inf, np.nan, 4.0, -0.25], np.float32)
    np.testing.assert_allclose(
        run_vector_idiom(hi.inverse_f32_guard, b), [0, 0, 0, 0, 0.25, -4], rtol=1e-6
    )
    got = run_vector_idiom(lambda v: hi.div_f32(hi.splat_f32(3.0), v), b)
    np.testing.assert_allclose(got, [0, 0, 0, 0, 0.75, -12], rtol=1e-6)


def test_clamp_to_the_f16_range_saturates_infinities():
    x = np.array([np.inf, -np.inf, 1e38, -70000, 65504, 65503.5, -1.5], np.float32)
    np.testing.assert_array_equal(
        run_vector_idiom(hi.clamp_f16_f32, x), [65504, -65504, 65504, -65504, 65504, 65503.5, -1.5]
    )


@pytest.mark.parametrize(
    "fn, ref",
    [
        (hi.abs_f16, np.abs),
        (hi.neg_f16, np.negative),
        (hi.relu_f16, lambda x: np.maximum(x, 0)),
        (hi.step_f16, lambda x: np.where(x > 0, 1, 0)),
        (lambda v: hi.clamp_f16(v, -1.5, 0.1), lambda x: np.clip(x, -1.5, np.float16(0.1))),
    ],
)
def test_f16_idioms_run_on_64_lanes_and_match_numpy(fn, ref):
    x = (np.random.default_rng(2).standard_normal(100) * 3).astype(np.float16)
    x[:4] = [0.0, -0.0, np.inf, -np.inf]
    np.testing.assert_array_equal(run_vector_idiom(fn, x), ref(x).astype(np.float16))


def test_neg_inf_to_lowest_f16_changes_only_minus_infinity():
    # A ggml attention mask holds -inf; qf32 arithmetic has no infinity, so the
    # f16 bits are fixed before widening (llama.cpp's flash attention).
    x = (np.random.default_rng(3).standard_normal(100) * 3).astype(np.float16)
    x[:7] = [-np.inf, np.inf, np.nan, -65504, 0.0, -0.0, -np.inf]
    x[-1] = -np.inf  # in the last, partial vector
    want = x.view(np.uint16).copy()
    want[want == 0xFC00] = 0xFBFF
    got = run_vector_idiom(hi.neg_inf_to_lowest_f16, x)
    np.testing.assert_array_equal(got.view(np.uint16), want)


def exp2_neg_f16_model(x):
    """llama.cpp's fixed-point ``2**x`` (``hvx_vec_exp2_neg_f16``, v81) in numpy, with
    the truncating f16 -> int16 conversion of v79."""
    g0, g1, g2 = -12573, 15210, -2645

    def mpy(a, b):  # Vh_vmpy_VhVh_s1_rnd_sat
        return np.clip((a.astype(np.int64) * b * 2 + 0x8000) >> 16, -32768, 32767)

    z = np.minimum(x.view(np.uint16).astype(np.int64) & 0x7FFF, 0x4E40)
    t = np.trunc(((z + 0x2800) & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float64))
    t = t.astype(np.int64)
    frac = t & 0x3FF
    c = mpy(mpy(frac << 5, g2) + g1, frac << 5) + g0
    bits = ((0x6400 - t + mpy(c, frac)) & 0xFFFF).astype(np.uint16)
    return (bits.view(np.float16).astype(np.float64) * 2.0**-10).astype(np.float16)


def test_exp2_neg_f16_is_the_fixed_point_formula_and_close_to_exp2():
    # Every finite half x <= 0 (plus -inf), 64 lanes a vector.
    x = np.arange(0x8000, 0x10000, dtype=np.uint32).astype(np.uint16).view(np.float16)
    x = np.append(x[np.isfinite(x)], np.array([-np.inf, 0.0], np.float16))
    got = run_vector_idiom(hi.exp2_neg_f16, x)
    np.testing.assert_array_equal(got.view(np.uint16), exp2_neg_f16_model(x).view(np.uint16))
    want = np.exp2(x.astype(np.float64))
    assert got[-2] == 0 and got[-1] == 1
    assert np.abs(got - want).max() < 1e-3
    normal = want >= 2.0**-14
    assert (np.abs(got[normal] - want[normal]) / want[normal]).max() < 1e-3


def test_tile_pair_max_f16_keeps_the_two_rows_apart():
    x = (np.random.default_rng(4).standard_normal(4 * 64) * 100).astype(np.float16)
    x[64 + 5] = 30000.0  # a peak in an even lane: row 2p of the second vector
    got = run_vector_idiom(hi.tile_pair_max_f16, x).reshape(4, 64)
    pairs = x.reshape(4, 64)
    np.testing.assert_array_equal(
        got[:, 0::2], np.repeat(pairs[:, 0::2].max(1, keepdims=True), 32, 1)
    )
    np.testing.assert_array_equal(
        got[:, 1::2], np.repeat(pairs[:, 1::2].max(1, keepdims=True), 32, 1)
    )


def test_scalar_arguments_may_be_runtime_values_of_the_kernel():
    n = 100

    @hxl.kernel()
    def kernel(X: hxl.Tensor((n,), F32), Y: hxl.Tensor((n,), F32), low: F32, high: F32, k: F32):
        hxl.device_entry(workers=1)
        xv, yv = hxl.vtcm((n,), F32), hxl.vtcm((n,), F32)
        hi.copy(hxl.rows(xv), hxl.rows(X))

        def fn(x):
            return hi.scale_offset_f32(hi.leaky_relu_f32(hi.clamp_f32(x, low, high), k), k, high)

        hi.row_map(fn, yv, [xv])
        hi.copy(hxl.rows(Y), hxl.rows(yv))

    x = (np.random.default_rng(0).standard_normal(n) * 4).astype(np.float32)
    low, high, k = np.float32(-1.5), np.float32(2.0), np.float32(0.25)
    clamped = np.clip(x, low, high)
    want = np.where(clamped > 0, clamped, clamped * k) * k + high
    data = {"X": x, "Y": np.zeros(n, F32), "low": low, "high": high, "k": k}
    report = kernel.check(data, {"Y": want}, rtol=1e-6, atol=0)
    assert report.verdict == "clean", report.format()
    assert "T.reinterpret(low, ty=T.int32)" in kernel.func.script()  # splat from the register


def test_sincos_matches_numpy():
    x = np.random.default_rng(1).uniform(-100, 100, 256).astype(np.float32)
    cos = run_vector_idiom(lambda v: hi.sincos_f32(v)[0], x)
    sin = run_vector_idiom(lambda v: hi.sincos_f32(v)[1], x)
    # The range reduction x - n pi loses about |x| * 2^-24 radians, like the original.
    tol = 1e-6 + 1e-7 * np.abs(x)
    assert np.all(np.abs(cos - np.cos(x.astype(np.float64))) <= tol)
    assert np.all(np.abs(sin - np.sin(x.astype(np.float64))) <= tol)


def test_deinterleave_splits_even_and_odd_elements():
    @hxl.kernel()
    def lanes(X: hxl.Tensor((64,), F32), E: hxl.Tensor((32,), F32), Z: hxl.Tensor((64,), F32)):
        hxl.device_entry(workers=1)
        xv, ev, zv = hxl.vtcm((64,), F32), hxl.vtcm((32,), F32), hxl.vtcm((64,), F32)
        hi.copy(hxl.rows(xv), hxl.rows(X))
        even, odd = hi.deinterleave_f32(xv.vload(0), xv.vload(32))
        ev.vstore(0, even)
        lo, hi_ = hi.interleave_f32(even, odd)
        zv.vstore(0, lo)
        zv.vstore(32, hi_)
        hi.copy(hxl.rows(E), hxl.rows(ev))
        hi.copy(hxl.rows(Z), hxl.rows(zv))

    x = np.arange(64, dtype=np.float32)
    report = lanes.check(
        {"X": x, "E": np.zeros(32, F32), "Z": np.zeros(64, F32)},
        {"E": x[0::2], "Z": x},
        rtol=0,
        atol=0,
    )
    assert report.verdict == "clean", report.format()


def _convert_rows(kind, raw, d, dp, pitch=None):
    """Run one of the K/V row converters over every row of ``raw`` into ``dp`` f16 columns."""
    from tvm_tirx.backend.hexagon.kernels import flash_attn  # pylint: disable=import-outside-toplevel

    rows, width = raw.shape
    dtype = {np.dtype(np.uint16): "uint16", np.dtype(np.uint8): "uint8"}[raw.dtype]

    @hxl.kernel()
    def convert(K: hxl.Tensor((rows, width), dtype), Y: hxl.Tensor((rows, dp), "float16")):
        hxl.device_entry(workers=1)
        src = hxl.vtcm((rows, width), dtype, pitch=pitch, name="src")
        out = hxl.vtcm((rows, dp), "float16", name="out")
        with hxl.serial(rows) as i:  # the room behind a quantized row: zeros
            hi.row_map(lambda: hxl.hvx.V_vzero(), src[i], [], n=pitch or width)
        hi.copy(hxl.rows(src, 0, rows), hxl.rows(K, 0, rows))
        with hxl.serial(rows) as i:
            flash_attn._to_f16_row(out[i], src[i], kind, d)  # pylint: disable=protected-access
        hi.copy(hxl.rows(Y, 0, rows), hxl.rows(out, 0, rows))

    result = convert.run({"K": raw, "Y": np.zeros((rows, dp), np.float16)})
    assert result.report.verdict == "clean", result.report.format()
    return result.outputs["Y"]


# KV-cache rows to fp16 rows, bit for bit: ggml's q8_0 / q4_0 blocks (a head size of 96
# leaves an odd block and a padding pair), bf16 (the high half of an f32) and f8_e4m3
# (every code but NaN, subnormals included).
@pytest.mark.parametrize("kind", ["q8_0", "q4_0", "bf16", "f8_e4m3"])
@pytest.mark.parametrize("d", [64, 96, 256])
def test_kv_rows_convert_to_f16_exactly(kind, d):
    from tvm_tirx.backend.hexagon.kernels import flash_attn  # pylint: disable=import-outside-toplevel

    rng = np.random.default_rng(d)
    if kind == "f8_e4m3":
        codes = np.arange(256, dtype=np.uint8)
        raw = rng.choice(codes[(codes & 0x7F) != 0x7F], (3, d)).astype(np.uint8)
    else:
        raw = flash_attn.encode_kv(rng.standard_normal((3, d)) * 3, kind)
    row = flash_attn.kv_row(kind, d)
    dp = flash_attn.padded(d)
    got = _convert_rows(kind, raw, d, dp, pitch=row.pitch)
    want = np.zeros((3, dp), np.float16)
    want[:, :d] = flash_attn.decode_kv(raw, kind, d)
    np.testing.assert_array_equal(got, want)


def _bf16_bits(x):
    """ggml's ``ggml_compute_fp32_to_bf16``: round to nearest even, NaN quieted."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    rounded = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    return np.where(nan, ((u >> 16) | 64).astype(np.uint16), rounded)


# f32 -> bf16 -> f32 through the row loops, bit for bit with ggml: the even/odd halves of
# bf16-only rows and the element-order halves next to an f32 row, ties, NaN, infinities,
# subnormals and a masked tail.
@pytest.mark.parametrize("n", [64, 100])
def test_bf16_rows_round_trip_exactly(n):
    import ml_dtypes  # pylint: disable=import-outside-toplevel

    rng = np.random.default_rng(n)
    x = (rng.standard_normal(n) * 1000).astype(np.float32)
    x[:8] = [np.nan, np.inf, -np.inf, -0.0, 1e-40, 1.0 + 2**-8, 1.0 + 3 * 2**-8, 65504.0 * 4]
    bf = "bfloat16"

    @hxl.kernel()
    def trip(
        X: hxl.Tensor((n,), F32),
        B: hxl.Tensor((n,), bf),
        C: hxl.Tensor((n,), bf),
        Y: hxl.Tensor((n,), F32),
    ):
        hxl.device_entry(workers=1)
        xv, yv = hxl.vtcm((n,), F32, name="x"), hxl.vtcm((n,), F32, name="y")
        bv, cv = hxl.vtcm((n,), bf, name="b"), hxl.vtcm((n,), bf, name="c")
        hi.copy(hxl.rows(xv), hxl.rows(X))
        hi.row_map(lambda v: v, bv, [xv], compute="float32")  # f32 -> bf16, element order
        hi.row_map(lambda v: hi.mul_f32(v, hi.splat_f32(1.0)), cv, [bv], compute="float32")
        hi.row_map(lambda v: v, yv, [cv], compute="float32")  # bf16 -> f32
        hi.copy(hxl.rows(B), hxl.rows(bv))
        hi.copy(hxl.rows(C), hxl.rows(cv))
        hi.copy(hxl.rows(Y), hxl.rows(yv))

    zeros = np.zeros(n, ml_dtypes.bfloat16)
    result = trip.run({"X": x, "B": zeros, "C": zeros.copy(), "Y": np.zeros(n, np.float32)})
    assert result.report.verdict == "clean", result.report.format()
    want = _bf16_bits(x)
    np.testing.assert_array_equal(result.outputs["B"].view(np.uint16), want)
    got_c = result.outputs["C"].view(np.uint16)
    keep = ~np.isnan(x)  # the multiply may return another NaN
    np.testing.assert_array_equal(got_c[keep], want[keep])
    assert np.isnan(result.outputs["Y"][~keep]).all()
    np.testing.assert_array_equal(
        result.outputs["Y"][keep], (want[keep].astype(np.uint32) << 16).view(np.float32)
    )


# ggml blocks to f32 values bit for bit (ggml's dequantize_row_*: an fp16 scale times a
# small integer is exact in f32), an odd last block included; and f32 to q4_0 blocks as
# ggml's quantize_row_q4_0_ref writes them: ties of magnitude (the first wins), an
# all-zero block that starts with -0.0, the largest value negative.
@pytest.mark.parametrize("fmt", ["q4_0", "q8_0"])
def test_quant_blocks_to_f32_exactly(fmt):
    from tvm_tirx.backend.hexagon import quant  # pylint: disable=import-outside-toplevel
    from tvm_tirx.backend.hexagon.kernels import cpy  # pylint: disable=import-outside-toplevel

    rows, cols = 3, 160
    data = cpy.quantized_inputs(rows, cols, dtype=fmt, out_dtype=F32)
    kernel = cpy.make_quantized(rows, cols, dtype=fmt, out_dtype=F32)
    result = kernel.run(data)
    assert result.report.verdict == "clean", result.report.format()
    np.testing.assert_array_equal(result.outputs["Y"], quant.dequantize_rows(data["X"], fmt))


def test_q4_0_blocks_from_f32_match_ggml():
    from tvm_tirx.backend.hexagon import quant  # pylint: disable=import-outside-toplevel
    from tvm_tirx.backend.hexagon.kernels import cpy  # pylint: disable=import-outside-toplevel

    rows, cols = 4, 256
    data = cpy.quantized_inputs(rows, cols, seed=5)
    x = data["X"]
    x[0, :32] = 0.0
    x[0, 0] = -0.0
    x[1, :32] = 1.0
    x[1, 3], x[1, 7] = -2.0, 2.0  # equal magnitudes: the first, negative one sets d
    x[1, 32:64] = 0.5
    x[1, 40], x[1, 41] = 3.0, -3.0  # the first, positive one
    x[2, 64:96] = -np.arange(32, dtype=np.float32)
    result = cpy.make_quantized(rows, cols).run(data)
    assert result.report.verdict == "clean", result.report.format()
    np.testing.assert_array_equal(result.outputs["Y"], quant.block_rows(x, "q4_0"))


def test_f16_round_trip_and_widening_order():
    n = 64

    @hxl.kernel()
    def widen(
        X: hxl.Tensor((n,), "float16"), Y: hxl.Tensor((n,), F32), Z: hxl.Tensor((n,), "float16")
    ):
        hxl.device_entry(workers=1)
        xv = hxl.vtcm((n,), "float16")
        yv = hxl.vtcm((n,), F32)
        zv = hxl.vtcm((n,), "float16")
        hi.copy(hxl.rows(xv), hxl.rows(X))
        lo, hi_ = hi.f16_to_f32(xv.vload(0))
        yv.vstore(0, lo)
        yv.vstore(32, hi_)
        zv.vstore(0, hi.f32_to_f16(lo, hi_))
        hi.copy(hxl.rows(Y), hxl.rows(yv))
        hi.copy(hxl.rows(Z), hxl.rows(zv))

    x = (np.arange(n, dtype=np.float32) - 20.5).astype(np.float16)
    report = widen.check(
        {"X": x, "Y": np.zeros(n, np.float32), "Z": np.zeros(n, np.float16)},
        {"Y": x.astype(np.float32), "Z": x},
        rtol=0,
        atol=0,
    )
    assert report.verdict == "clean", report.format()


def test_f16_arithmetic_matches_numpy():
    n = 64
    rng = np.random.default_rng(3)
    a = rng.standard_normal(n).astype(np.float16)
    b = rng.standard_normal(n).astype(np.float16)

    @hxl.kernel()
    def arith(
        A: hxl.Tensor((n,), F16),
        B: hxl.Tensor((n,), F16),
        S: hxl.Tensor((3, n), F16),
    ):
        hxl.device_entry(workers=1)
        av, bv = hxl.vtcm((n,), F16), hxl.vtcm((n,), F16)
        sv = hxl.vtcm((3, n), F16)
        hi.copy(hxl.rows(av), hxl.rows(A))
        hi.copy(hxl.rows(bv), hxl.rows(B))
        for i, fn in enumerate((hi.add_f16, hi.sub_f16, hi.mul_f16)):
            sv[i].vstore(0, fn(av.vload(0), bv.vload(0)))
        hi.copy(hxl.rows(S, 0, 3), hxl.rows(sv, 0, 3))

    # IEEE half arithmetic: the exact result of a op b, rounded once.
    exact = np.stack([a.astype(np.float64) + b, a.astype(np.float64) - b, a.astype(np.float64) * b])
    report = arith.check(
        {"A": a, "B": b, "S": np.zeros((3, n), np.float16)},
        {"S": exact.astype(np.float16)},
        rtol=0,
        atol=0,
    )
    assert report.verdict == "clean", report.format()


# -- rows of any width, f16 rows -------------------------------------------------------


def _row_loop_script(dtypes, *, n=100, reduce=False, ordered=False):
    """The traced code of one row loop over views of ``dtypes``; the first is the output
    (unused by a reduction)."""

    @hxl.kernel()
    def k(X: hxl.Tensor((n,), dtypes[1])):
        hxl.device_entry(workers=1)
        views = [hxl.vtcm((n,), dtype) for dtype in dtypes]
        if reduce:
            hi.row_reduce(hi.add_f32, hi.zero(), views[1:], compute="float32", ordered=ordered)
        else:
            hi.row_map(hi.add_f32, views[0], views[1:], compute="float32")

    return k.func.script()


def test_row_loops_mask_the_last_vector():
    script = _row_loop_script([F32, F32, F32])
    assert "for i in range(3)" in script  # three full vectors, then the tail
    assert "T.hvx.vmem_QRIV(T.hvx.Q_vsetq_R(16)" in script  # 100 - 96 = 4 elements
    script = _row_loop_script([F32, F32], reduce=True)
    assert "T.hvx.V_vmux_QVV(T.hvx.Q_vsetq_R(16)" in script  # tail lanes keep the old acc


def test_f16_row_loops_convert_without_shuffles_unless_f32_rows_share_the_loop():
    only_f16 = _row_loop_script([F16, F16, F16])
    assert "Wsf_vmpy_VhfVhf" in only_f16 and "Vhf_equals_Wqf32" in only_f16
    assert "vshuff" not in only_f16 and "vdeal" not in only_f16
    mixed = _row_loop_script([F16, F16, F32])
    assert "Vh_vshuff_Vh" in mixed and "Vh_vdeal_Vh" in mixed
    # 100 = 64 + 36: in the shuffled order the tail is 18 even and 18 odd elements.
    reduced = _row_loop_script([F16, F16], reduce=True)
    assert reduced.count("T.hvx.Q_vsetq_R(72)") == 2
    # An ordered reduction takes the shuffle: elements 64-95, then the 4 that are left.
    ordered = _row_loop_script([F16, F16], reduce=True, ordered=True)
    assert "Vh_vshuff_Vh" in ordered and "Q_vsetq_R(72)" not in ordered
    assert ordered.count("T.hvx.Q_vsetq_R(16)") == 1


def test_row_loop_dtypes_are_checked():
    with pytest.raises(ValueError, match="compute='float32'"):

        @hxl.kernel()
        def bad(X: hxl.Tensor((64,), F32)):
            hxl.device_entry(workers=1)
            hi.row_map(hi.add_f32, hxl.vtcm((64,), F32), [hxl.vtcm((64,), F16)])


ROWS_T, COLS_T = 4, 100


def _row_sums(unmasked):
    @hxl.kernel()
    def row_sum(X: hxl.Tensor((ROWS_T, COLS_T), F32), S: hxl.Tensor((ROWS_T, 1), F32)):
        hxl.device_entry(workers=1)
        x = hxl.vtcm((ROWS_T, COLS_T), F32, name="x")
        s = hxl.vtcm((ROWS_T, 1), F32, name="s")
        hi.copy(hxl.rows(x, 0, ROWS_T), hxl.rows(X, 0, ROWS_T))
        with hxl.serial(ROWS_T) as r:
            if unmasked:  # all 4 vectors of the padded row: lanes 100..127 are padding
                acc = hi.zero()
                for c in range(4):
                    acc = hi.add_f32(acc, x[r].vload(32 * c))
            else:
                acc = hi.row_reduce(hi.add_f32, hi.zero(), [x[r]])
            s[r].vstore(0, hi.reduce_sum_f32(acc), count=1)
        hi.copy(hxl.rows(S, 0, ROWS_T), hxl.rows(s, 0, ROWS_T))

    return row_sum


def test_an_unmasked_tail_in_a_reduction_is_caught():
    rng = np.random.default_rng(0)
    data = {
        "X": rng.standard_normal((ROWS_T, COLS_T)).astype(np.float32),
        "S": np.zeros((ROWS_T, 1), np.float32),
    }

    def ref(X, **_):
        return {"S": X.astype(np.float64).sum(axis=1, keepdims=True).astype(np.float32)}

    assert _row_sums(False).check(data, ref).verdict == "clean"
    report = _row_sums(True).check(data, ref)
    # Never-written VTCM is zero in the first run, so the sums are even right: only
    # the run with 0xFF padding (NaN) shows that the padding reaches S.
    assert kinds(report) == {"uninitialized_dependency"}, report.format()
    (finding,) = report.findings
    assert finding.details["tensor"] == "S" and "vector load of x" in finding.message


# -- the staged stream ---------------------------------------------------------------


def make_staged_kernel(rows, depth=3, workers=2, block=2):
    """Y = 4X + 3 through a three-stage stream: stage 0 leaves X + 1 in a scratch
    pair, stage 1 adds X, stage 2 doubles and adds 1, each one iteration later."""

    @hxl.kernel()
    def staged(X: hxl.Tensor((rows, 32), F32), Y: hxl.Tensor((rows, 32), F32)):
        hxl.device_entry(workers=workers)
        blocks = hi.row_blocks(rows, block)
        xs = hxl.vtcm((block, 32), F32, stages=depth)
        ys = hxl.vtcm((block, 32), F32, stages=depth)
        mid = hxl.vtcm((block, 32), F32, stages=2)  # stage 0 of t + 1 runs before stage 1 of t
        one = hi.splat_f32(1.0)

        def plus_one(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                hi.row_map(lambda v: hi.add_f32(v, one), mid[t % 2][r], [ins[0][r]])

        def plus_x(t, ins, outs):  # ins[0] is still task t's input: its refill waits
            with hxl.serial(blocks.nrows(t)) as r:
                hi.row_map(hi.add_f32, outs[0][r], [mid[t % 2][r], ins[0][r]])

        def twice_plus_one(t, ins, outs):
            with hxl.serial(blocks.nrows(t)) as r:
                hi.row_map(lambda v: hi.add_f32(hi.add_f32(v, v), one), outs[0][r], [outs[0][r]])

        stages = [plus_one, plus_x, twice_plus_one][: min(depth, 3)]
        hxl.stream(
            blocks.count,
            loads=[(xs, blocks.of(X))],
            stores=[(ys, blocks.of(Y))],
            stages=stages,
            depth=depth,
        )

    return staged


@pytest.mark.parametrize("rows", [1, 2, 3, 5, 9])
@pytest.mark.parametrize("depth", [2, 3])
def test_staged_stream_is_clean_for_any_task_count(rows, depth):
    x = np.random.default_rng(rows).standard_normal((rows, 32)).astype(np.float32)
    want = 2 * x + 1 if depth == 2 else 4 * x + 3
    report = make_staged_kernel(rows, depth).check(
        {"X": x, "Y": np.zeros_like(x)}, {"Y": want}, rtol=1e-6, atol=1e-6
    )
    assert report.verdict == "clean", report.format()


def trace_stream(**options):
    @hxl.kernel()
    def misuse(X: hxl.Tensor((4, 32), F32)):
        hxl.device_entry(workers=1)
        xs = hxl.vtcm((1, 32), F32, stages=2)
        hxl.stream(4, loads=[(xs, lambda t: hxl.rows(X, t, 1))], **options)


def test_staged_stream_options_are_checked():
    with pytest.raises(ValueError, match="depth >= 2"):
        trace_stream(stages=[lambda *_: None] * 2, depth=1)
    with pytest.raises(ValueError, match="either compute= or stages="):
        trace_stream(compute=lambda *_: None, stages=[lambda *_: None])


def make_hooked_kernel(n_tasks, shared, depth=3, block=4):
    """Y = 8X + 7 through a two-stage stream whose stages have both hooks.

    Six steps per block, each reading what the step before it wrote: ``before``,
    the stage, ``after``, twice.  ``shared``: one stream for a team of six, where
    worker 0 runs the hooks and the team shares the stages; else a stream per
    worker, where a worker runs all six in order.
    """
    rows = n_tasks * block

    @hxl.kernel()
    def hooked(X: hxl.Tensor((rows, 32), F32), Y: hxl.Tensor((rows, 32), F32)):
        def buffers():  # the DMA slots, and two scratch blocks (two tasks are in flight)
            slots = [hxl.vtcm((block, 32), F32, stages=depth, name=name) for name in ("xs", "ys")]
            return slots + [hxl.vtcm((block, 32), F32, stages=2, name=name) for name in "ab"]

        if shared:
            xs, ys, a, b = buffers()  # before the entry: shared by the team
        hxl.device_entry(workers=6 if shared else 3)
        if shared:
            count, row0, team = n_tasks, (lambda t: t * block), hxl.parallel
        else:
            xs, ys, a, b = buffers()
            blocks = hi.row_blocks(rows, block)
            count, row0, team = blocks.count, blocks.row0, hxl.serial
        one = hi.splat_f32(1.0)

        def double(v):
            return hi.add_f32(v, v)

        def plus_one(v):
            return hi.add_f32(v, one)

        def block_map(loop, fn, dst, src):
            with loop(block) as r:
                dst.vstore(r, 0, fn(src.vload(r, 0)))

        def from_slot(t, ins, outs):  # worker 0, before stage 0: the slot is loaded
            block_map(hxl.serial, double, a[t % 2], ins[0])  # 2X

        def stage_0(t, ins, outs):  # the team
            block_map(team, plus_one, a[t % 2], a[t % 2])  # 2X + 1

        def between(t, ins, outs):  # worker 0, after stage 0: the team's rows are written
            block_map(hxl.serial, double, b[t % 2], a[t % 2])  # 4X + 2

        def again(t, ins, outs):  # worker 0, before stage 1, an iteration later
            block_map(hxl.serial, plus_one, b[t % 2], b[t % 2])  # 4X + 3

        def stage_1(t, ins, outs):  # the team
            block_map(team, double, outs[0], b[t % 2])  # 8X + 6

        def to_slot(t, ins, outs):  # worker 0, after the last stage: then the store
            block_map(hxl.serial, plus_one, outs[0], outs[0])  # 8X + 7

        hxl.stream(
            count,
            loads=[(xs, lambda t: hxl.rows(X, row0(t), block))],
            stores=[(ys, lambda t: hxl.rows(Y, row0(t), block))],
            stages=[
                hxl.stage(stage_0, before=from_slot, after=between),
                hxl.stage(stage_1, before=again, after=to_slot),
            ],
            depth=depth,
            shared=shared,
        )

    return hooked


# Fewer tasks than stages, as many, and more; the least depth and one more.
@pytest.mark.parametrize("n_tasks", [1, 2, 5])
@pytest.mark.parametrize("shared, depth", [(True, 3), (True, 4), (False, 2), (False, 3)])
def test_stage_hooks_run_around_their_stage(n_tasks, shared, depth):
    x = np.random.default_rng(n_tasks).standard_normal((4 * n_tasks, 32)).astype(np.float32)
    report = make_hooked_kernel(n_tasks, shared, depth).check(
        {"X": x, "Y": np.zeros_like(x)}, {"Y": 8 * x + 7}, rtol=1e-6, atol=1e-5
    )
    assert report.verdict == "clean", report.format()


def test_a_shared_stream_has_one_barrier_per_stage():
    # The team meets once in front of each stage of an iteration, and once when the
    # stream is over; a stream per worker never does.
    assert make_hooked_kernel(5, True).func.script().count("T.cpu_parallel_barrier()") == 2 + 1
    assert "barrier" not in make_hooked_kernel(5, False).func.script()


# -- HMX tiles and jobs ----------------------------------------------------------------


# workers=6: the team shares each conversion (parallel=True), with barriers between.
@pytest.mark.parametrize("workers", [1, 6])
def test_tiles_from_rows_is_the_hmx_tile_layout(workers):
    from tvm_tirx.backend.hexagon import hmx  # pylint: disable=import-outside-toplevel

    team = workers > 1

    @hxl.kernel()
    def tiles(
        X: hxl.Tensor((64, 96), F32),
        Tiles: hxl.Tensor((6, 1024), "float16"),
        Z: hxl.Tensor((64, 96), F32),
    ):
        xv = hxl.vtcm((64, 96), F32)
        tv = hxl.hmx_tiles(6)
        zv = hxl.vtcm((64, 96), F32)
        hxl.device_entry(workers=workers)
        hi.copy_shared(hxl.rows(xv, 0, 64), hxl.rows(X, 0, 64))
        hi.tiles_from_rows(tv, xv, 2, 3, parallel=team)
        hxl.barrier()
        hi.rows_from_tiles(zv, tv, 2, 3, parallel=team)
        hxl.barrier()
        with hxl.leader():
            hi.copy(hxl.rows(Tiles, 0, 6), hxl.rows(tv, 0, 6))
            hi.copy(hxl.rows(Z, 0, 64), hxl.rows(zv, 0, 64))

    x = np.random.default_rng(2).standard_normal((64, 96)).astype(np.float32)
    x16 = x.astype(np.float16)
    report = tiles.check(
        {"X": x, "Tiles": np.zeros((6, 1024), np.float16), "Z": np.zeros_like(x)},
        {"Tiles": hmx.tiles_from_matrix(x16), "Z": x16.astype(np.float32)},
        rtol=0,
        atol=0,
    )
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize("workers", [1, 6])
def test_f16_rows_to_tiles_natural_and_transposed(workers):
    from tvm_tirx.backend.hexagon import hmx  # pylint: disable=import-outside-toplevel

    rt, ct = 2, 4  # a 64 x 128 f16 matrix
    team = workers > 1

    @hxl.kernel()
    def f16_tiles(
        X: hxl.Tensor((32 * rt, 32 * ct), "float16"),
        Tt: hxl.Tensor((rt * ct, 1024), "float16"),
        Tn: hxl.Tensor((rt * ct, 1024), "float16"),
    ):
        xv = hxl.vtcm((32 * rt, 32 * ct), "float16")
        tt, tn = hxl.hmx_tiles(rt * ct), hxl.hmx_tiles(rt * ct)
        hxl.device_entry(workers=workers)
        hi.copy_shared(hxl.rows(xv, 0, 32 * rt), hxl.rows(X, 0, 32 * rt))
        hi.tiles_from_rows(tt, xv, rt, ct, transpose=True, parallel=team)
        column_major = lambda r, c: c * rt + r  # noqa: E731
        hi.tiles_from_rows(tn, xv, rt, ct, index=column_major, parallel=team)
        hxl.barrier()
        with hxl.leader():
            hi.copy(hxl.rows(Tt, 0, rt * ct), hxl.rows(tt, 0, rt * ct))
            hi.copy(hxl.rows(Tn, 0, rt * ct), hxl.rows(tn, 0, rt * ct))

    x = np.random.default_rng(0).standard_normal((32 * rt, 32 * ct)).astype(np.float16)
    block = lambda r, c: x[32 * r : 32 * r + 32, 32 * c : 32 * c + 32]  # noqa: E731
    want_t = np.stack([hmx.to_tile(block(r, c).T) for r in range(rt) for c in range(ct)])
    want_n = np.stack([hmx.to_tile(block(r, c)) for c in range(ct) for r in range(rt)])
    zeros = np.zeros((rt * ct, 1024), np.float16)
    report = f16_tiles.check(
        {"X": x, "Tt": zeros, "Tn": zeros}, {"Tt": want_t, "Tn": want_n}, rtol=0, atol=0
    )
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize("fmt", ["q4_0", "q8_0"])
def test_dequant_tile_is_the_hmx_weight_tile(fmt):
    from tvm_tirx.backend.hexagon import hmx, quant  # pylint: disable=import-outside-toplevel

    n, k = 64, 64
    count, size = (n // 32) * (k // 32), quant.TILE_BYTES[fmt]
    d, q = quant.quantize(np.random.default_rng(3).standard_normal((n, k)), fmt)

    @hxl.kernel()
    def dequant(Wq: hxl.Tensor((count, size), "uint8"), W16: hxl.Tensor((count, 1024), "float16")):
        hxl.device_entry(workers=1)
        src, dst = hxl.vtcm((count, size), "uint8"), hxl.hmx_tiles(count)
        hi.copy(hxl.rows(src, 0, count), hxl.rows(Wq, 0, count))
        with hxl.serial(count) as i:
            hi.dequant_tile(dst, i, src, i, fmt)
        hi.copy(hxl.rows(W16, 0, count), hxl.rows(dst, 0, count))

    # Weight tile (c, b) is block (b, c) of W^T: rows are k, columns the outputs n.
    want = hmx.tiles_from_matrix(quant.dequantize(d, q).T, transpose=True)
    report = dequant.check(
        {"Wq": quant.tiles(d, q, fmt), "W16": np.zeros((count, 1024), np.float16)},
        {"W16": want},
        rtol=0,
        atol=0,
    )
    assert report.verdict == "clean", report.format()


def make_hmx_chain(schedule):
    """Three one-tile HMX jobs ``A @ W[t]`` streamed through VTCM.

    ``sync`` waits for each job in ``compute``; ``pipelined`` overlaps job ``t``
    with copying out job ``t - 1``, and ``hooks`` is the same pipeline with the push
    and the pop as stage hooks; the other two are that pipeline with a bug.
    """
    staged = schedule != "sync"
    out_stages = 1 if schedule in ("sync", "one_out_buffer") else 2

    @hxl.kernel()
    def hmx_chain(
        Wt: hxl.Tensor((3, 1024), "float16"),
        A: hxl.Tensor((1, 1024), "float16"),
        Y: hxl.Tensor((3, 1024), "float16"),
    ):
        hxl.device_entry(workers=1)
        act = hxl.hmx_tiles(1, name="act")
        hi.copy(hxl.rows(act, 0, 1), hxl.rows(A, 0, 1))
        scales = hxl.vtcm((128,), "float16", name="scales", align=256)
        hi.hmx_scales(scales)
        w = hxl.hmx_tiles(1, stages=2, name="w")
        y = hxl.hmx_tiles(1, stages=2, name="y")
        out = hxl.hmx_tiles(1, stages=out_stages, name="out")  # job t writes out[t % stages]

        def copy_out(t, ins, outs):
            with hxl.serial(16) as p:
                outs[0].vstore(0, 64 * p, out[t % out_stages].vload(0, 64 * p))

        def start(t, ins, outs):
            tiles = (out[t % out_stages].ptr(0, 0), act.ptr(0, 0), ins[0].ptr(0, 0), scales.ptr(0))
            if staged:
                hxl.hexagon.hmx_push(*tiles, 1, 1, 1)
            else:
                hi.hmx_matmul(*tiles, 1, 1, 1)
                copy_out(t, ins, outs)

        def finish(t, ins, outs):
            if schedule != "no_pop":
                hxl.hexagon.hmx_pop()
            copy_out(t, ins, outs)

        if schedule == "hooks":  # a stage with nothing but its hook, and a hooked stage
            wait = lambda t, ins, outs: hxl.hexagon.hmx_pop()  # noqa: E731
            stages = [hxl.stage(after=start), hxl.stage(copy_out, before=wait)]
        else:
            stages = [start, finish] if staged else [start]
        hxl.stream(
            3,
            loads=[(w, lambda t: hxl.rows(Wt, t, 1))],
            stores=[(y, lambda t: hxl.rows(Y, t, 1))],
            stages=stages,
            depth=2,  # as many slots as stages: the least a stream per worker takes
        )

    return hmx_chain


def _chain_data():
    from tvm_tirx.backend.hexagon import hmx  # pylint: disable=import-outside-toplevel

    rng = np.random.default_rng(3)
    a = rng.standard_normal((32, 32)).astype(np.float16)
    ws = rng.standard_normal((3, 32, 32)).astype(np.float16)
    want = [
        hmx.to_tile((a.astype(np.float32) @ w.astype(np.float32)).astype(np.float16)) for w in ws
    ]
    data = {
        "Wt": np.stack([hmx.to_tile(w) for w in ws]),
        "A": hmx.to_tile(a)[None],
        "Y": np.zeros((3, 1024), np.float16),
    }
    return data, {"Y": np.stack(want)}


def hmx_chain_check(schedule):
    data, want = _chain_data()
    return make_hmx_chain(schedule).check(data, want, rtol=2e-3, atol=1e-3)


@pytest.mark.parametrize("schedule", ["sync", "pipelined", "hooks"])
def test_hmx_jobs_in_a_stream_are_clean(schedule):
    report = hmx_chain_check(schedule)
    assert report.verdict == "clean", report.format()


def test_one_hmx_out_buffer_in_a_staged_stream_is_a_race():
    # Job t overwrites the tiles finish(t - 1) is still copying.  Consecutive HMX
    # jobs execute strictly FIFO on the single HMX unit (so job t - 1 and job t do
    # not race with each other), while job t's write still races with finish(t - 1)'s
    # read.  The interpreter lands HMX output at the pop, so the values even come
    # out right: only the happens-before check sees it.
    report = hmx_chain_check("one_out_buffer")
    assert "write_read" in kinds(report), report.format()
    assert "mismatch" not in kinds(report), report.format()


def test_a_staged_hmx_stream_without_its_pop_is_caught():
    report = hmx_chain_check("no_pop")
    assert "hmx_outstanding_at_exit" in kinds(report), report.format()


def make_team_hmx_chain(bug=None):
    """The pipelined chain on a team of six, as the HMX matmul runs: worker 0 does the
    DMA and drives HMX from the stage hooks, the team copies tiles.

    Stage 0 of task ``t``: every worker copies its share of weight tile ``t`` into
    ``w16[t % 2]`` (where the matmul dequantizes); after it worker 0 pushes job
    ``t``.  Before stage 1 worker 0 pops the job; the team copies the result out.
    The shared stream puts its barrier between each hook and the stage.  ``bug``
    plants one mistake; ``own_barriers`` is the same kernel without hooks, with
    the two barriers written by hand.
    """
    in_stage = ("push_in_the_stage", "every_worker_drives_hmx", "own_barriers")

    @hxl.kernel()
    def team_chain(
        Wt: hxl.Tensor((3, 1024), "float16"),
        A: hxl.Tensor((1, 1024), "float16"),
        Y: hxl.Tensor((3, 1024), "float16"),
    ):
        act = hxl.hmx_tiles(1, name="act")
        scales = hxl.vtcm((128,), "float16", name="scales", align=256)
        w = hxl.hmx_tiles(1, stages=3, name="w")
        w16 = hxl.hmx_tiles(1, stages=1 if bug == "one_operand_buffer" else 2, name="w16")
        y = hxl.hmx_tiles(1, stages=3, name="y")
        out = hxl.hmx_tiles(1, stages=2, name="out")
        hxl.device_entry(workers=6)
        with hxl.leader():
            hi.copy(hxl.rows(act, 0, 1), hxl.rows(A, 0, 1))
            hi.hmx_scales(scales)
        hxl.barrier()

        def team_copy(dst, src):  # 16 vectors, three per worker
            with hxl.parallel(16) as p:
                dst.vstore(0, 64 * p, src.vload(0, 64 * p))

        def start(t, ins, outs):
            tiles = (out[t % 2].ptr(0, 0), act.ptr(0, 0), w16[0].ptr(0, 0), scales.ptr(0))
            if bug != "one_operand_buffer":
                tiles = (tiles[0], tiles[1], w16[t % 2].ptr(0, 0), tiles[3])
            hxl.hexagon.hmx_push(*tiles, 1, 1, 1)

        def wait(t, ins, outs):
            hxl.hexagon.hmx_pop()

        def copy_in(t, ins, outs):
            team_copy(w16[0 if bug == "one_operand_buffer" else t % 2], ins[0])
            if bug == "own_barriers":
                hxl.barrier()
            if bug == "every_worker_drives_hmx":
                start(t, ins, outs)
            elif bug in in_stage:  # not in `after`: no barrier since the team's writes
                with hxl.leader():
                    start(t, ins, outs)

        def copy_out(t, ins, outs):
            if bug in ("pop_in_the_stage", "own_barriers"):  # not in `before`
                with hxl.leader():
                    wait(t, ins, outs)
            if bug == "own_barriers":
                hxl.barrier()
            team_copy(outs[0], out[t % 2])

        hxl.stream(
            3,
            loads=[(w, lambda t: hxl.rows(Wt, t, 1))],
            stores=[(y, lambda t: hxl.rows(Y, t, 1))],
            stages=[
                hxl.stage(copy_in, after=None if bug in in_stage else start),
                hxl.stage(
                    copy_out, before=None if bug in ("pop_in_the_stage", "own_barriers") else wait
                ),
            ],
            depth=3,
            shared=True,
        )

    return team_chain


def team_chain_check(bug):
    data, want = _chain_data()
    return make_team_hmx_chain(bug).check(data, want, rtol=2e-3, atol=1e-3)


@pytest.mark.parametrize("bug", [None, "own_barriers"])
def test_hmx_driven_by_one_worker_while_the_team_converts_is_clean(bug):
    report = team_chain_check(bug)
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize(
    "bug, expected",
    [
        # HMX job t reads w16 while workers 1-5 may still be writing their share.
        ("push_in_the_stage", {"read_write"}),
        # Workers 1-5 read the job's output that only worker 0 waited for.
        ("pop_in_the_stage", {"write_read"}),
        # The one job queue used by six workers at once.
        ("every_worker_drives_hmx", {"hmx_queue_race"}),
        # The team writes tile t + 1 over the operand that job t is still reading.
        ("one_operand_buffer", {"read_write"}),
    ],
)
def test_planted_team_hmx_bug_is_caught(bug, expected):
    report = team_chain_check(bug)
    assert report.verdict == "error", report.format()
    assert expected <= kinds(report), report.format()


# -- vector literals, VTCM pitch, run-time row widths, vgather ---------------------------


def test_const_vec_is_a_vector_literal():
    rng = np.random.default_rng(5)
    want = {
        "A": rng.integers(-(2**31), 2**31, 32).astype(np.int32),
        "B": rng.integers(-(2**15), 2**15, 64).astype(np.int16),
        "C": rng.standard_normal(32).astype(np.float32),
        "D": rng.integers(0, 256, 128).astype(np.uint8),
    }

    @hxl.kernel()
    def k(
        A: hxl.Tensor((32,), "int32"),
        B: hxl.Tensor((64,), "int16"),
        C: hxl.Tensor((32,), F32),
        D: hxl.Tensor((128,), "uint8"),
    ):
        hxl.device_entry(workers=1)
        for out, values in zip((A, B, C, D), want.values()):
            dtype = str(values.dtype)
            buf = hxl.vtcm((values.size,), dtype)
            buf.vstore(0, hi.const_vec(values.tolist(), dtype))
            hi.copy(hxl.rows(out), hxl.rows(buf))

    assert "T.hvx." not in k.func.script()  # constant data, not instructions
    data = {name: np.zeros_like(values) for name, values in want.items()}
    assert k.check(data, want, rtol=0, atol=0).verdict == "clean"


@pytest.mark.parametrize(
    "values, dtype, message",
    [
        (range(31), "int32", "32 lanes, got 31 values"),
        (range(64), "int32", "32 lanes, got 64 values"),
        (range(32), "int32x32", "scalar element type"),
        (range(16), "int64", "scalar element type"),
        ([True] * 128, "bool", "scalar element type"),
        ([0.0] * 128, "float8", "scalar element type"),
        ([40000] * 64, "int16", "40000 is not representable as int16"),
        ([-1] * 64, "uint16", "-1 is not representable as uint16"),
        ([0.5] * 32, "int32", "0.5 is not representable as int32"),
    ],
)
def test_const_vec_checks_its_lanes(values, dtype, message):
    with pytest.raises(ValueError, match=message):

        @hxl.kernel()
        def bad(X: hxl.Tensor((32,), F32)):
            hxl.device_entry(workers=1)
            hi.const_vec(values, dtype)


def test_vtcm_pitch_replaces_the_padding():
    seen = {}

    @hxl.kernel()
    def k(X: hxl.Tensor((4, 10), F32)):
        hxl.device_entry(workers=1)
        seen["buf"] = buf = hxl.vtcm((4, 10), F32, stages=2, pitch=11)
        seen["rows"] = hxl.rows(buf[1], 0, 4)

    buf, rows = seen["buf"], seen["rows"]
    assert buf.shape == (2, 4, 10) and buf.pitch == 11
    assert tuple(int(d) for d in buf.tensor.ty.shape) == (2, 4, 11)
    assert (rows.width, rows.pitch, rows.row_bytes, rows.pitch_bytes) == (10, 11, 40, 44)
    assert k.session.vtcm_bytes() == 384  # 2 * 4 * 11 * 4 bytes, rounded up to vectors

    def trace(shape, pitch, use=lambda buf: None):
        @hxl.kernel()
        def bad(X: hxl.Tensor((4, 10), F32)):
            hxl.device_entry(workers=1)
            use(hxl.vtcm(shape, F32, pitch=pitch))

    with pytest.raises(ValueError, match="pitch must be an int >= the row width 10"):
        trace((4, 10), 9)
    with pytest.raises(ValueError, match="needs two axes"):
        trace((10,), 11)
    # Rows that are not whole vectors apart: for DMA and gathers, not for vmem.
    with pytest.raises(ValueError, match="not vector aligned"):
        trace((4, 10), 11, lambda buf: buf.vload(1, 0))


def test_dma_takes_run_time_row_widths():
    # Column blocks of 4, 4 and 2: the width of the last one is a run-time value, and
    # the two sides of a descriptor agree on it as an expression.
    @hxl.kernel()
    def k(X: hxl.Tensor((3, 10), F32), Y: hxl.Tensor((3, 10), F32)):
        hxl.device_entry(workers=1)
        buf = hxl.vtcm((3, 4), F32)
        with hxl.serial(3) as b:
            here = hxl.rows(buf, 0, 3, cols=(0, hxl.min(4, 10 - 4 * b)))
            hi.copy(here, hxl.rows(X, 0, 3, cols=(4 * b, hxl.min(4, 10 - 4 * b))))
            hi.copy(hxl.rows(Y, 0, 3, cols=(4 * b, hxl.min(4, 10 - 4 * b))), here)

    x = np.arange(30, dtype=np.float32).reshape(3, 10)
    report = k.check({"X": x, "Y": np.zeros_like(x)}, {"Y": x}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()

    def trace(dst_width, src_width):
        @hxl.kernel()
        def bad(X: hxl.Tensor((3, 10), F32), N: I32):
            hxl.device_entry(workers=1)
            buf = hxl.vtcm((3, 8), F32)
            hxl.dma(
                hxl.rows(buf, 0, 3, cols=(0, dst_width(N))),
                hxl.rows(X, 0, 3, cols=(0, src_width(N))),
            )

    with pytest.raises(ValueError, match="row size mismatch"):
        trace(lambda n: hxl.min(4, n), lambda n: hxl.min(8, n))
    with pytest.raises(ValueError, match="row size mismatch"):
        trace(lambda n: 4, lambda n: hxl.min(4, n))
    # A static width is checked against the row: X has 10 columns.
    with pytest.raises(ValueError, match=r"1\.\.10 elements of a row, got 11"):
        trace(lambda n: 11, lambda n: 11)
    with pytest.raises(ValueError, match="elements of a row, got 0"):
        trace(lambda n: 0, lambda n: 0)


REVERSE_BUGS = {
    None: "correct",
    "no_release": "DMA reads the gathered rows without scatter_release",
    "element_offsets": "offsets count elements, not bytes",
    "short_region": "the region stops at half of the row",
}


REVERSE_LANES = {"int32": 32, "int16": 64}


def make_reverse_kernel(dtype="int32", bug=None, rows=3):
    """``Y[r, i] = X[r, L - 1 - i]``: one gather per row, with one constant offsets vector."""
    lanes = REVERSE_LANES[dtype]
    size = 128 // lanes

    @hxl.kernel()
    def reverse(X: hxl.Tensor((rows, lanes), dtype), Y: hxl.Tensor((rows, lanes), dtype)):
        hxl.device_entry(workers=1)
        src = hxl.vtcm((rows, lanes), dtype, name="src")
        out = hxl.vtcm((rows, lanes), dtype, name="out")
        hi.copy(hxl.rows(src, 0, rows), hxl.rows(X, 0, rows))
        unit = 1 if bug == "element_offsets" else size
        offsets = [(lanes - 1 - i) * unit for i in range(lanes)]
        back = hi.const_vec(offsets, f"int{8 * size}", name="back")
        with hxl.serial(rows) as r:
            width = lanes // 2 if bug == "short_region" else lanes
            out.vgather(r, 0, hxl.rows(src, r, 1, cols=(0, width)), back)
        if bug != "no_release":
            hxl.hexagon.scatter_release(out.ptr(0, 0))
        hi.copy(hxl.rows(Y, 0, rows), hxl.rows(out, 0, rows))

    return reverse


def reverse_check(dtype, bug):
    kernel = make_reverse_kernel(dtype, bug)
    x = np.random.default_rng(2).integers(-30000, 30000, (3, REVERSE_LANES[dtype])).astype(dtype)
    return kernel.check({"X": x, "Y": np.zeros_like(x)}, {"Y": x[:, ::-1]}, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", sorted(REVERSE_LANES))
def test_vgather_reverses_rows(dtype):
    script = make_reverse_kernel(dtype).func.script()
    # The form, the base and the limit (the row's last byte) come from the views.
    form = "vgather_ARMVw" if dtype == "int32" else "vgather_ARMVh"
    call = f"T.hvx.{form}(T.address_of(out[v, 0]), T.reinterpret(T.address_of(src[v, 0]), "
    assert call + "ty=T.int32), 127, back)" in script, script
    report = reverse_check(dtype, None)
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize("dtype", sorted(REVERSE_LANES))
@pytest.mark.parametrize(
    "bug, expected",
    [
        # The gathers may still be writing `out` when the DMA job reads it.
        ("no_release", {"scatter_unreleased", "write_read"}),
        # Lane i reads the bytes at 31 - i: pieces of the first elements.
        ("element_offsets", {"mismatch"}),
        # Offsets past the region are left alone: half of each row is never written.
        ("short_region", {"uninitialized_dependency", "mismatch"}),
    ],
)
def test_planted_gather_bug_is_caught(dtype, bug, expected):
    report = reverse_check(dtype, bug)
    assert report.verdict == "error", report.format()
    assert expected <= kinds(report), report.format()


def test_masked_vgather_leaves_the_other_lanes():
    @hxl.kernel()
    def k(X: hxl.Tensor((32,), F32), Y: hxl.Tensor((32,), F32)):
        hxl.device_entry(workers=1)
        src = hxl.vtcm((32,), F32)
        out = hxl.vtcm((32,), F32)
        hi.copy(hxl.rows(src), hxl.rows(X))
        hi.copy(hxl.rows(out), hxl.rows(Y))
        back = hi.const_vec([4 * (31 - i) for i in range(32)])
        out.vgather(0, hxl.rows(src), back, mask=hxl.hvx.Q_vsetq_R(4 * 5))  # lanes 0..4
        hxl.hexagon.scatter_release(out.ptr(0))
        hi.copy(hxl.rows(Y), hxl.rows(out))

    assert "T.hvx.vgather_AQRMVw(" in k.func.script()
    x = np.arange(32, dtype=np.float32)
    y = np.full(32, -1.0, np.float32)
    want = y.copy()
    want[:5] = x[::-1][:5]
    report = k.check({"X": x, "Y": y}, {"Y": want}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()


def trace_gather(emit):
    @hxl.kernel()
    def k(X: hxl.Tensor((32, 32), F32), N: I32):
        hxl.device_entry(workers=1)
        emit(X, N)


def test_vgather_checks_its_operands():
    def words():
        return hi.const_vec(range(0, 128, 4))

    def halves():
        return hi.const_vec(range(0, 128, 2), "int16")

    def f32(shape=(32, 32)):
        return hxl.vtcm(shape, F32)

    def f16(shape=(64, 64)):
        return hxl.vtcm(shape, F16)

    cases = [
        (TypeError, "region as hxl.rows", lambda X, N: f32().vgather(0, 0, f32(), words())),
        # Both sides are VTCM: DDR comes in by DMA, registers are not addressable.
        (ValueError, "VTCM only", lambda X, N: f32().vgather(0, 0, hxl.rows(X), words())),
        (
            ValueError,
            "VTCM only",
            lambda X, N: hxl.local((32,), F32).vgather(0, hxl.rows(f32()), words()),
        ),
        (
            ValueError,
            "elements of one size",
            lambda X, N: f32().vgather(0, 0, hxl.rows(f16()), words()),
        ),
        (
            ValueError,
            "2- or 4-byte elements",
            lambda X, N: hxl.vtcm((128,), "int8").vgather(
                0, hxl.rows(hxl.vtcm((128,), "int8")), words()
            ),
        ),
        (
            ValueError,
            "takes 32 integer offsets of 32 bits, got int16x64",
            lambda X, N: f32().vgather(0, 0, hxl.rows(f32()), halves()),
        ),
        (
            ValueError,
            "takes 64 integer offsets of 16 bits, got int32x32",
            lambda X, N: f16().vgather(0, 0, hxl.rows(f16()), words()),
        ),
        (
            ValueError,
            "takes 32 integer offsets of 32 bits, got float32x32",
            lambda X, N: f32().vgather(0, 0, hxl.rows(f32()), hi.splat_f32(4.0)),
        ),
        (ValueError, "multiple of 32", lambda X, N: f32().vgather(0, 16, hxl.rows(f32()), words())),
        (
            ValueError,
            "at least one row",
            lambda X, N: f32().vgather(0, 0, hxl.rows(f32(), 0, 0), words()),
        ),
        # 16-bit offsets reach 32 KiB: 300 rows of 128 bytes are too many ...
        (
            ValueError,
            "may span 38400 bytes, more than 32768",
            lambda X, N: f16().vgather(0, 0, hxl.rows(f16((300, 64)), 0, 300), halves()),
        ),
        # ... and so are "N rows" of them, as far as anyone can tell.
        (
            ValueError,
            "may span 38400 bytes, more than 32768",
            lambda X, N: f16().vgather(0, 0, hxl.rows(f16((300, 64)), 0, N), halves()),
        ),
    ]
    for error, message, emit in cases:
        with pytest.raises(error, match=message):
            trace_gather(emit)
    # A row count with a static bound is fine, whatever the buffer's size.
    trace_gather(
        lambda X, N: f16().vgather(0, 0, hxl.rows(f16((300, 64)), 0, hxl.min(64, N)), halves())
    )


if __name__ == "__main__":
    tvm_tirx.testing.main()


# -- unaligned vectors, windows of windows, copies and fills by DMA alone ----------------


def make_row_roll_kernel(n=70, first=45, bug=None):
    """``Y[i] = X[(first + i) mod n]`` inside VTCM (llama.cpp's ``roll_copy_row_vtcm``).

    Two runs: the row's end to the front (unaligned loads, aligned stores), then its
    start behind that (aligned loads, unaligned stores).  Every access is a whole
    vector, so each run reaches past its last element.
    """
    front = n - first  # elements of the first run
    room = 0 if bug == "no_room" else 32

    @hxl.kernel()
    def row_roll(X: hxl.Tensor((1, n), F32), Y: hxl.Tensor((1, n), F32)):
        hxl.device_entry(workers=1)
        x = hxl.vtcm((1, n), F32, pitch=hi.padded(n, F32) + room, name="x")
        y = hxl.vtcm((1, n), F32, pitch=hi.padded(n, F32) + room, name="y")
        hi.copy(hxl.rows(x), hxl.rows(X))

        def end_to_front():
            with hxl.serial(-(-front // 32)) as v:
                y.vstore(0, 32 * v, x.vloadu(0, first + 32 * v))

        def start_behind_it():
            with hxl.serial(-(-first // 32)) as v:
                y.vstoreu(0, front + 32 * v, x.vload(0, 32 * v))

        # Rising order: what a run writes past its end, the next run overwrites.
        runs = [end_to_front, start_behind_it]
        for run in reversed(runs) if bug == "falling" else runs:
            run()
        hi.copy(hxl.rows(Y), hxl.rows(y))

    return row_roll


def row_roll_check(bug=None, n=70, first=45):
    x = np.arange(n, dtype=np.float32).reshape(1, n) + 1
    kernel = make_row_roll_kernel(n, first, bug)
    return kernel.check({"X": x, "Y": np.zeros_like(x)}, {"Y": np.roll(x, -first)}, rtol=0, atol=0)


@pytest.mark.parametrize("n, first", [(70, 45), (70, 3), (64, 32), (33, 32), (200, 101)])
def test_vloadu_and_vstoreu_move_a_vector_at_any_element(n, first):
    script = make_row_roll_kernel(n, first).func.script()
    assert f"x[0, T.Ramp({first}" in script or f"x[0, T.Ramp(v * 32 + {first}" in script, script
    assert "T.hvx." not in script  # tensor loads and stores: vmem or vmemu by the address
    report = row_roll_check(n=n, first=first)
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize(
    "bug, first, expected",
    [
        # The first run's last store reaches into what the second one has written.
        ("falling", 45, {"mismatch"}),
        # The load at element 67 is a whole vector: 3 elements past the padded row.
        ("no_room", 3, {"out_of_bounds"}),
    ],
)
def test_planted_unaligned_bug_is_caught(bug, first, expected):
    report = row_roll_check(bug, first=first)
    assert report.verdict == "error", report.format()
    assert expected <= kinds(report), report.format()


def trace_vtcm(emit, shape=(2, 100), **options):
    @hxl.kernel()
    def k(X: hxl.Tensor((32,), F32)):
        hxl.device_entry(workers=1)
        emit(hxl.vtcm(shape, F32, name="buf", **options))

    return k


def test_unaligned_access_is_checked_against_the_row():
    # 100 elements pad to 128: a vector may start at 96 at most.
    trace_vtcm(lambda buf: buf.vloadu(1, 96))
    with pytest.raises(ValueError, match="vmemu at element 97 of buf moves 32 elements"):
        trace_vtcm(lambda buf: buf.vloadu(1, 97))
    with pytest.raises(ValueError, match=r"past the 128 of its row.*pitch="):
        trace_vtcm(lambda buf: buf.vstoreu(0, 100, hi.zero()))
    trace_vtcm(lambda buf: buf.vstoreu(0, 100, hi.zero()), pitch=160)
    # The aligned form names the other one.
    with pytest.raises(ValueError, match="vloadu / vstoreu take any element"):
        trace_vtcm(lambda buf: buf.vload(0, 5))
    # A buffer whose rows are not whole vectors has no aligned form, but an unaligned one.
    with pytest.raises(ValueError, match="rows are not vector aligned"):
        trace_vtcm(lambda buf: buf.vload(1, 0), pitch=101)
    trace_vtcm(lambda buf: buf.vloadu(1, 0), pitch=101)


def test_take_is_a_window_of_a_window():
    seen = {}

    @hxl.kernel()
    def k(X: hxl.Tensor((9, 40), F32), N: I32):
        hxl.device_entry(workers=1)
        window = hxl.rows(X, 2, 6, cols=(3, 10))
        seen.update(
            inner=window.take(1, 2, cols=(4, 5)),
            rows=window.take(4, 2),
            run_time=window.take(N, hxl.min(2, 6 - N)),
            window=window,
        )

    inner = seen["inner"]
    assert (inner.r0, inner.n, inner.c0, inner.width, inner.pitch) == (3, 2, 7, 5, 40)
    assert (seen["rows"].r0, seen["rows"].n, seen["rows"].c0, seen["rows"].width) == (6, 2, 3, 10)
    assert "N" in str(seen["run_time"].r0)
    window = seen["window"]
    with pytest.raises(ValueError, match=r"rows 5\.\.6 are not inside a view of 6"):
        window.take(5, 2)
    with pytest.raises(ValueError, match=r"columns 8\.\.10 are not inside a view of 10"):
        window.take(0, 1, cols=(8, 3))
    with pytest.raises(ValueError, match="rows -1"):
        window.take(-1, 2)


def test_a_column_window_must_stay_inside_the_row():
    seen = {}

    @hxl.kernel()
    def k(X: hxl.Tensor((9, 40), F32), N: I32):
        hxl.device_entry(workers=1)
        seen["halves"] = [hxl.rows(X, 0, 9, cols=(c0, 20)) for c0 in (0, 20)]
        seen["blocks"] = hi.row_blocks(9, 2).of(X, cols=(20, 20))(1)
        seen["run_time"] = hxl.rows(X, 0, 9, cols=(N, 20))  # checked by the harness instead
        for cols, message in (
            ((21, 20), r"columns 21\.\.40 are not inside a row of 40"),
            ((-1, 8), r"columns -1\.\.6 are not inside a row of 40"),
            ((0, 41), r"takes 1\.\.40 elements of a row, got 41"),
        ):
            with pytest.raises(ValueError, match=message):
                hxl.rows(X, 0, 9, cols=cols)

    first, second = seen["halves"]
    assert (first.c0, first.width, second.c0, second.width) == (0, 20, 20, 20)
    assert first.pitch == second.pitch == 40 and first.row_bytes == 80
    assert (seen["blocks"].c0, seen["blocks"].width) == (20, 20)  # a block's rows, half of each


def make_window_copy(n_rows, block, **options):
    """``Y[1 + i, 2 : 9] = X[i, 5 : 12]``: a window from a window, in blocks of rows."""

    @hxl.kernel()
    def k(X: hxl.Tensor((n_rows, 20), F32), Y: hxl.Tensor((n_rows + 2, 11), F32)):
        hxl.device_entry(workers=1)
        src = hxl.rows(X, 0, n_rows, cols=(5, 7))
        hi.copy(hxl.rows(Y, 1, n_rows, cols=(2, 7)), src, block=block, **options)

    return k


# One descriptor, blocks with a short last one, whole blocks, more blocks than may be
# in flight (the default 8, then 2).
@pytest.mark.parametrize(
    "n_rows, block, options, pushes, waits",
    [
        (10, 65535, {}, 1, 0),
        (10, 4, {}, 3, 0),
        (12, 4, {}, 3, 0),
        (19, 2, {}, 10, 8),
        (10, 4, {"in_flight": 2}, 3, 2),
    ],
)
def test_copy_moves_a_window_in_blocks_of_rows(n_rows, block, options, pushes, waits):
    kernel = make_window_copy(n_rows, block, **options)
    script = kernel.func.script()
    assert script.count("T.hexagon.dma_push(") == 1
    assert (f"for t in range({pushes}):" in script) == (pushes > 1), script
    # A wait after each push only where the queue would hold more than in_flight jobs.
    waited = re.findall(r"T\.hexagon\.dma_wait\((\d+)\)", script)
    assert waited == ([str(waits)] if waits else []) + ["0"], script
    assert kernel.session.vtcm_bytes() == 0 and "T.hvx." not in script
    rng = np.random.default_rng(3)
    x = rng.standard_normal((n_rows, 20)).astype(np.float32)
    y = rng.standard_normal((n_rows + 2, 11)).astype(np.float32)
    want = y.copy()
    want[1 : 1 + n_rows, 2:9] = x[:, 5:12]
    assert kernel.check({"X": x, "Y": y}, {"Y": want}, rtol=0, atol=0).verdict == "clean"


@pytest.mark.parametrize(
    "dst_rows, options, message",
    [
        (9, {"block": 4}, "needs 10 destination rows, got 9"),
        (10, {"block": 0}, "a descriptor moves at least one row"),
        (10, {"in_flight": 255}, "the queue holds 255 jobs"),
        (10, {"in_flight": 0}, "must be in 1..254"),
    ],
)
def test_copy_checks_its_blocks(dst_rows, options, message):
    with pytest.raises(ValueError, match=message):

        @hxl.kernel()
        def bad(X: hxl.Tensor((10, 8), F32), Y: hxl.Tensor((10, 8), F32)):
            hxl.device_entry(workers=1)
            hi.copy(hxl.rows(Y, 0, dst_rows), hxl.rows(X, 0, 10), **options)


def test_wrap_runs_cut_where_the_source_wraps():
    assert hi.wrap_runs(10, 10, 0) == [(0, 0, 10)]
    assert hi.wrap_runs(10, 10, -3) == [(0, 7, 3), (3, 0, 7)]
    assert hi.wrap_runs(10, 10, 13) == [(0, 3, 7), (7, 0, 3)]
    assert hi.wrap_runs(14, 10, -2) == [(0, 8, 2), (2, 0, 10), (12, 0, 2)]
    assert hi.wrap_runs(25, 10, -12) == [(0, 8, 2), (2, 0, 10), (12, 0, 10), (22, 0, 3)]
    assert hi.wrap_runs(4, 10, 8) == [(0, 8, 2), (2, 0, 2)]
    with pytest.raises(ValueError, match="positive sizes"):
        hi.wrap_runs(0, 10, 0)


# Rolled in place, a border that continues the tensor, a crop, a tiling, more windows
# than may be in flight (5 runs of rows x 4 of columns), and blocks of rows inside a window.
WRAPPED = [
    ((10, 7), (10, 7), (-3, 2), {}, 4),
    ((10, 7), (10, 7), (0, 0), {}, 1),
    ((13, 14), (10, 7), (-2, -3), {}, 9),
    ((4, 5), (10, 7), (8, 4), {}, 4),
    ((30, 14), (10, 7), (0, 0), {}, 6),
    ((32, 20), (10, 7), (-1, -3), {}, 20),
    ((13, 7), (10, 7), (-2, 0), {"block": 4}, 3),
]


@pytest.mark.parametrize("dst_shape, src_shape, origin, options, windows", WRAPPED)
def test_copy_wrapped_reads_the_source_cyclically(dst_shape, src_shape, origin, options, windows):
    @hxl.kernel()
    def k(X: hxl.Tensor(src_shape, F32), Y: hxl.Tensor(dst_shape, F32)):
        hxl.device_entry(workers=1)
        hi.copy_wrapped(Y, X, origin, **options)

    script = k.func.script()
    assert script.count("T.hexagon.dma_push(") == windows, script
    assert script.rstrip().endswith("T.hexagon.dma_wait(0)")
    assert k.session.vtcm_bytes() == 0 and "T.hvx." not in script
    rng = np.random.default_rng(4)
    x = rng.standard_normal(src_shape).astype(np.float32)
    rows = (origin[0] + np.arange(dst_shape[0])) % src_shape[0]
    cols = (origin[1] + np.arange(dst_shape[1])) % src_shape[1]
    y = rng.standard_normal(dst_shape).astype(np.float32)  # every element is written
    report = k.check({"X": x, "Y": y}, {"Y": x[rows][:, cols]}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()


def test_copy_wrapped_takes_windows():
    # Rows 2..5 x columns 1..5 of X, read cyclically into a 6 x 9 window of Y; the
    # rest of both tensors stays out of it.
    @hxl.kernel()
    def k(X: hxl.Tensor((8, 7), F32), Y: hxl.Tensor((9, 12), F32), N: I32):
        hxl.device_entry(workers=1)
        hi.copy_wrapped(hxl.rows(Y, 1, 6, cols=(2, 9)), hxl.rows(X, 2, 4, cols=(1, 5)), (-1, 2))
        with pytest.raises(ValueError, match="windows of static size"):
            hi.copy_wrapped(hxl.rows(Y, 0, N), X)

    script = k.func.script()
    assert script.count("T.hexagon.dma_push(") == 9  # 3 runs of rows x 3 of columns
    assert script.count("T.hexagon.dma_wait(8)") == 9  # more than may be in flight
    rng = np.random.default_rng(8)
    x = rng.standard_normal((8, 7)).astype(np.float32)
    y = rng.standard_normal((9, 12)).astype(np.float32)
    want = y.copy()
    want[1:7, 2:11] = x[2:6, 1:6][(np.arange(6) - 1) % 4][:, (np.arange(9) + 2) % 5]
    report = k.check({"X": x, "Y": y, "N": 3}, {"Y": want}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()


def make_fill_kernel(window, tile_elems, workers=1, bug=None, shape=(12, 300)):
    """``Y[window] = 7`` from a tile of sevens; the rest of ``Y`` stays."""
    r0, n, c0, width = window

    @hxl.kernel()
    def k(Y: hxl.Tensor(shape, F32)):
        if bug == "shared_tile":
            tile = hxl.vtcm((tile_elems,), F32, name="tile")
        hxl.device_entry(workers=workers)
        if bug != "shared_tile":
            tile = hxl.vtcm((tile_elems,), F32, name="tile")
        if bug == "first_vector_only":
            tile.vstore(0, hi.splat_f32(7.0))
        else:
            hi.store_all(tile, hi.splat_f32(7.0))
        hi.fill(hxl.rows(Y, r0, n, cols=(c0, width)), tile)

    return k


def fill_check(window, tile_elems, **options):
    kernel = make_fill_kernel(window, tile_elems, **options)
    r0, n, c0, width = window
    y = np.random.default_rng(5).standard_normal(options.get("shape", (12, 300)))
    y = y.astype(np.float32)
    want = y.copy()
    want[r0 : r0 + n, c0 : c0 + width] = 7
    return kernel, kernel.check({"Y": y}, {"Y": want}, rtol=0, atol=0)


# (window, tile elements, workers, the descriptor's row size and row count).  One
# descriptor for the window; tile // width rows each, the last ones fewer; a tile that
# holds less than a row, so pieces of a row, the last one short; the same over a team.
FILLS = [
    ((2, 9, 10, 50), 512, 1, "200, 9"),
    ((0, 12, 0, 300), 1024, 1, "1200, 3"),
    ((1, 10, 3, 7), 32, 1, "28, T.min(4, 10 - g * 4)"),
    ((3, 4, 20, 250), 96, 1, "T.min(96, 250 - g % 3 * 96) * 4, 1"),
    ((0, 12, 0, 300), 1024, 6, "1200, 3"),
    ((1, 10, 3, 7), 32, 6, "28, T.min(4, 10 - g * 4)"),
    ((3, 4, 20, 250), 96, 4, "T.min(96, 250 - g % 3 * 96) * 4, 1"),
    ((5, 1, 0, 300), 64, 6, "T.min(64, 300 - g % 5 * 64) * 4, 1"),
]


@pytest.mark.parametrize("window, tile_elems, workers, descriptor", FILLS)
def test_fill_writes_a_window_from_a_tile(window, tile_elems, workers, descriptor):
    kernel, report = fill_check(window, tile_elems, workers=workers)
    assert report.verdict == "clean", report.format()
    script = kernel.func.script()
    (push,) = re.findall(r"T\.hexagon\.dma_push\((.*)\)\n", script)
    piece = re.sub(r"\((begin|worker) \+ t\)|\bt\b", "g", push)  # g: this worker's piece t
    # Every piece reads the tile from its start, as rows of the piece's own width.
    assert ", T.address_of(tile[0]), 1200, " in piece and piece.endswith(descriptor), script
    assert ("for t in" in script) == (descriptor != "200, 9") and "dma_pop" not in script
    assert script.count("T.hvx.") == 1  # the splat; the stores are plain vmem


@pytest.mark.parametrize(
    "bug, workers, expected",
    [
        # The DMA jobs read all of the tile; only its first vector was stored.
        ("first_vector_only", 1, {"uninitialized_dependency"}),
        # One tile for the team, and every worker stores it while others' jobs read it.
        ("shared_tile", 6, {"write_write", "write_read"}),
    ],
)
def test_planted_fill_bug_is_caught(bug, workers, expected):
    _, report = fill_check((0, 12, 0, 300), 512, workers=workers, bug=bug)
    assert report.verdict == "error", report.format()
    assert expected <= kinds(report), report.format()


def test_fill_checks_its_tile():
    def trace(tile_shape, dtype=F32):
        @hxl.kernel()
        def k(Y: hxl.Tensor((4, 40), F32)):
            hxl.device_entry(workers=1)
            hi.fill(hxl.rows(Y, 0, 4), hxl.vtcm(tile_shape, dtype))

    with pytest.raises(ValueError, match="1-D VTCM buffer"):
        trace((2, 64))
    with pytest.raises(TypeError, match="float32 rows from a tile of float16"):
        trace((64,), F16)


def make_repeat_row_kernel(n, reps, dtype=F32, pitch=True):
    @hxl.kernel()
    def k(X: hxl.Tensor((1, n), dtype), Y: hxl.Tensor((1, n * reps), dtype)):
        hxl.device_entry(workers=1)
        room = {"pitch": hi.repeat_pitch(n, reps, dtype)} if pitch else {}
        row = hxl.vtcm((1, n * reps), dtype, name="row", **room)
        hi.copy(hxl.rows(row, 0, 1, cols=(0, n)), hxl.rows(X))
        hi.repeat_row(row[0], n, reps)
        hi.copy(hxl.rows(Y), hxl.rows(row))

    return k


# A unit of one element, less than a vector, exactly one, one and a bit, several; f16.
REPEATED = [
    (1, 100, F32, 7),
    (5, 7, F32, 3),
    (32, 3, F32, 2),
    (33, 4, F32, 2),
    (100, 3, F32, 2),
    (7, 1, F32, 0),
    (1, 300, F16, 9),
    (70, 5, F16, 3),
]


@pytest.mark.parametrize("n, reps, dtype, passes", REPEATED)
def test_repeat_row_doubles_what_is_in_place(n, reps, dtype, passes):
    kernel = make_repeat_row_kernel(n, reps, dtype)
    script = kernel.func.script()
    # One vmemu store per pass, in a loop where a pass is several vectors.
    assert len(re.findall(r"row\[0, .*:.*\] = ", script)) == passes, script
    x = np.random.default_rng(6).standard_normal((1, n)).astype(dtype)
    data = {"X": x, "Y": np.zeros((1, n * reps), dtype)}
    report = kernel.check(data, {"Y": np.tile(x, (1, reps))}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()


def test_repeat_row_needs_room_for_its_last_store():
    # 35 elements pad to 64; the last store of the last pass is the vector at 20.
    assert hi.repeat_pitch(5, 7, F32) == 64
    # 300 pad to 320, but the vector at 200 + 96 ends at 328.
    assert hi.repeat_pitch(100, 3, F32) == 352
    # Whole vectors repeated: no store reaches past the data.
    assert hi.repeat_pitch(64, 4, F32) == 256 and hi.repeat_pitch(1, 4096, F32) == 4096
    assert hi.repeat_pitch(7, 1, F32) == 32
    with pytest.raises(ValueError, match=r"pitch=hi\.repeat_pitch\(100, 3, 'float32'\)"):
        make_repeat_row_kernel(100, 3, pitch=False)
    make_repeat_row_kernel(64, 4, pitch=False)  # fits the padded row as it is
    with pytest.raises(ValueError, match="static unit and count"):
        trace_vtcm(lambda buf: hi.repeat_row(buf[0], 5, 0))
    with pytest.raises(ValueError, match=r"takes one row \(buf\[stage\]\[r\]\)"):
        trace_vtcm(lambda buf: hi.repeat_row(buf, 5, 2))


# -- positions in a row, several accumulators, the Hadamard transform, operands by name ----

H = hxl.hvx


def make_leading_kernel(dtype, static=None):
    """``Y`` = the first ``count`` lanes of the one vector ``X``, zeros in the others."""
    n = hi.F32_LANES if dtype == F32 else hi.F16_LANES

    @hxl.kernel()
    def k(X: hxl.Tensor((n,), dtype), Y: hxl.Tensor((n,), dtype), count: I32):
        hxl.device_entry(workers=1)
        xv, yv = hxl.vtcm((n,), dtype), hxl.vtcm((n,), dtype)
        hi.copy(hxl.rows(xv), hxl.rows(X))
        first = hi.leading_lanes(count if static is None else static, dtype)
        yv.vstore(0, H.V_vmux_QVV(first, xv.vload(0), H.V_vzero()))
        hi.copy(hxl.rows(Y), hxl.rows(yv))

    return k


@pytest.mark.parametrize("dtype, lanes", [(F32, 32), (F16, 64)])
def test_leading_lanes_is_any_count_of_first_lanes(dtype, lanes):
    x = np.arange(1, lanes + 1).astype(dtype)
    kernel = make_leading_kernel(dtype)
    # None of the lanes, some, all: Q_vsetq_R has no "all" and Q_vsetq2_R no "none".
    for count in (-3, 0, 1, lanes // 2, lanes - 1, lanes, lanes + 1, 1000):
        want = np.where(np.arange(lanes) < count, x, 0).astype(dtype)
        data = {"X": x, "Y": np.zeros(lanes, dtype), "count": np.int32(count)}
        report = kernel.check(data, {"Y": want}, rtol=0, atol=0)
        assert report.verdict == "clean", (count, report.format())
    # One compare with the lane numbers; a count known at trace time is clamped then.
    script = make_leading_kernel(dtype, static=lanes + 5).func.script()
    compare, splat = (
        ("Q_vcmp_gt_VwVw", "V_vsplat_R") if dtype == F32 else ("Q_vcmp_gt_VhVh", "Vh_vsplat_R")
    )
    assert f"T.hvx.{compare}(T.hvx.{splat}({lanes})," in script
    with pytest.raises(ValueError, match="2-byte or 4-byte element type, got int8"):
        hi.leading_lanes(3, "int8")


def make_position_kernel(out_dtype, in_dtype, n=100, compute=None):
    """``Y[i] = i``: a row_map whose function is the position alone."""

    @hxl.kernel()
    def k(X: hxl.Tensor((n,), in_dtype), Y: hxl.Tensor((n,), out_dtype)):
        hxl.device_entry(workers=1)
        xv, yv = hxl.vtcm((n,), in_dtype), hxl.vtcm((n,), out_dtype)
        hi.copy(hxl.rows(xv), hxl.rows(X))

        def position(first, _):
            if out_dtype == "int16":
                return H.Vh_vadd_VhVh(H.Vh_vsplat_R(first), hi.const_vec(range(64), "int16"))
            index = H.Vw_vadd_VwVw(H.V_vsplat_R(first), hi.const_vec(range(32), "int32"))
            return index if out_dtype == "int32" else H.Vsf_equals_Vw(index)

        hi.row_map(position, yv, [xv], index=True, compute=compute)
        hi.copy(hxl.rows(Y), hxl.rows(yv))

    return k


@pytest.mark.parametrize(
    "out_dtype, in_dtype, compute",
    [
        ("int32", "int32", None),  # 32 lanes a step
        ("int16", "int16", None),  # 64 lanes a step
        (F32, F16, F32),  # f16 next to f32 rows: two halves of 32, in element order
        (F16, F32, F32),
        (F16, F16, F32),  # only f16 rows: a function of the position gets them in order too
    ],
)
def test_row_map_hands_fn_the_element_in_lane_0(out_dtype, in_dtype, compute):
    n = 100
    kernel = make_position_kernel(out_dtype, in_dtype, n, compute)
    data = {"X": np.zeros(n, in_dtype), "Y": np.zeros(n, out_dtype)}
    report = kernel.check(data, {"Y": np.arange(n).astype(out_dtype)}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()


def test_row_map_positions_put_f16_rows_in_element_order():
    # f16 rows computed in f32 with no f32 row among them are even and odd elements for
    # a lane-wise function (no shuffle); with index=True they take the shuffle.
    assert "Vh_vshuff_Vh" in make_position_kernel(F16, F16, compute=F32).func.script()
    assert "vshuff" not in _row_loop_script([F16, F16, F16])


def make_stats_kernel(dtype, n=100, rows=3):
    """Per row, in one pass: the sum, the sum of squares and the largest element."""
    out = hxl.Tensor((rows, 1), F32)

    @hxl.kernel()
    def stats(X: hxl.Tensor((rows, n), dtype), Sum: out, Squares: out, Largest: out):
        hxl.device_entry(workers=1)
        x = hxl.vtcm((rows, n), dtype, name="x")
        results = [hxl.vtcm((rows, 1), F32) for _ in range(3)]
        hi.copy(hxl.rows(x, 0, rows), hxl.rows(X, 0, rows))
        with hxl.serial(rows) as r:

            def fold(acc, v):
                total, squares, largest = acc
                return hi.add_f32(total, v), hi.mac_qf32(squares, v, v), hi.max_f32(largest, v)

            init = (hi.zero(), hi.zero(), hi.splat_f32(-math.inf))
            total, squares, largest = hi.row_reduce(fold, init, [x[r]], compute=F32)
            reduced = (
                hi.reduce_sum_f32(total),
                hi.reduce_sum_f32(hi.from_qf32(squares)),
                hi.reduce_max_f32(largest),
            )
            for view, value in zip(results, reduced):
                view[r].vstore(0, value, count=1)
        for tensor, view in zip((Sum, Squares, Largest), results):
            hi.copy(hxl.rows(tensor, 0, rows), hxl.rows(view, 0, rows))

    return stats


@pytest.mark.parametrize("dtype", [F32, F16])
def test_row_reduce_folds_several_accumulators_in_one_pass(dtype):
    rows, n = 3, 100
    kernel = make_stats_kernel(dtype, n, rows)
    x = np.random.default_rng(4).standard_normal((rows, n)).astype(dtype)
    x64 = x.astype(np.float64)
    want = {
        "Sum": x64.sum(axis=1, keepdims=True),
        "Squares": (x64 * x64).sum(axis=1, keepdims=True),
        "Largest": x64.max(axis=1, keepdims=True),
    }
    data = {"X": x, **{name: np.zeros((rows, 1), F32) for name in want}}
    expected = {name: value.astype(F32) for name, value in want.items()}
    report = kernel.check(data, expected, rtol=1e-5, atol=1e-5)
    assert report.verdict == "clean", report.format()
    # One loop over the row for the three of them, each in its own register.
    script = kernel.func.script()
    assert len(re.findall(r"for i(?:_\d+)? in range\(", script)) == 1
    assert all(f"acc{k}" in script for k in range(3))


def test_row_reduce_with_several_accumulators_also_maps():
    # A map and two reductions in one pass over the row: fn returns the accumulators,
    # then the vectors to store.
    n = 100
    one = hxl.Tensor((1,), F32)

    @hxl.kernel()
    def k(X: hxl.Tensor((n,), F32), Y: hxl.Tensor((n,), F32), Sum: one, Largest: one):
        hxl.device_entry(workers=1)
        x, y = hxl.vtcm((n,), F32, name="x"), hxl.vtcm((n,), F32, name="y")
        total_out, largest_out = hxl.vtcm((1,), F32), hxl.vtcm((1,), F32)
        hi.copy(hxl.rows(x), hxl.rows(X))

        def fold(acc, v):
            total, largest = acc
            return (hi.add_f32(total, v), hi.max_f32(largest, v)), hi.add_f32(v, v)

        init = (hi.zero(), hi.splat_f32(-math.inf))
        total, largest = hi.row_reduce(fold, init, [x], outs=[y])
        total_out.vstore(0, hi.reduce_sum_f32(total), count=1)
        largest_out.vstore(0, hi.reduce_max_f32(largest), count=1)
        for tensor, view in ((Y, y), (Sum, total_out), (Largest, largest_out)):
            hi.copy(hxl.rows(tensor), hxl.rows(view))

    x = np.random.default_rng(7).standard_normal(n).astype(F32)
    data = {"X": x, "Y": np.zeros(n, F32), "Sum": np.zeros(1, F32), "Largest": np.zeros(1, F32)}
    want = {
        "Y": x + x,
        "Sum": np.array([x.astype(np.float64).sum()], F32),
        "Largest": np.array([x.max()], F32),
    }
    report = k.check(data, want, rtol=1e-5, atol=1e-5)
    assert report.verdict == "clean", report.format()


def test_row_reduce_checks_the_accumulators_fn_returns():
    with pytest.raises(ValueError, match="fn returned 1 vectors for 2 accumulators"):
        trace_vtcm(
            lambda buf: hi.row_reduce(lambda acc, v: acc[0], (hi.zero(), hi.zero()), [buf[0]])
        )


def hadamard_matrix(n):
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def test_fwht32_pair_transforms_two_vectors_at_once():
    @hxl.kernel()
    def pair(X: hxl.Tensor((64,), F32), Y: hxl.Tensor((64,), F32)):
        hxl.device_entry(workers=1)
        xv, yv = hxl.vtcm((64,), F32), hxl.vtcm((64,), F32)
        hi.copy(hxl.rows(xv), hxl.rows(X))
        a, b = hi.fwht32_pair(xv.vload(0), xv.vload(32), hi.splat_f32(0.25))
        yv.vstore(0, hi.from_qf32(a))
        yv.vstore(32, hi.from_qf32(b))
        hi.copy(hxl.rows(Y), hxl.rows(yv))

    # Small integers: every sum is exact, so the transform is too.
    x = np.random.default_rng(5).integers(-8, 9, 64).astype(F32)
    want = np.concatenate([hadamard_matrix(32) @ x[:32], hadamard_matrix(32) @ x[32:]]) * 0.25
    report = pair.check({"X": x, "Y": np.zeros(64, F32)}, {"Y": want.astype(F32)}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()
    # Two multiplies by the scale, then 5 levels of two shuffles, an add and a subtract.
    calls = re.findall(r"T\.hvx\.(\w+)\(", pair.func.script())
    assert calls.count("W_vshuff_VVR") == 10
    assert calls.count("Vqf32_vadd_Vqf32Vqf32") == calls.count("Vqf32_vsub_Vqf32Vqf32") == 5


def make_fwht_kernel(n, dtype=F32, rows=2, **options):
    @hxl.kernel()
    def fwht(X: hxl.Tensor((rows, n), dtype), Y: hxl.Tensor((rows, n), F32)):
        hxl.device_entry(workers=1)
        x = hxl.vtcm((rows, n), dtype, name="x")
        y = hxl.vtcm((rows, n), F32, name="y")
        hi.copy(hxl.rows(x, 0, rows), hxl.rows(X, 0, rows))
        with hxl.serial(rows) as r:
            hi.fwht_row(y[r], x[r], **options)
        hi.copy(hxl.rows(Y, 0, rows), hxl.rows(y, 0, rows))

    return fwht


# Passes between whole vectors after the first: none, one level, two at once, two and one,
# two passes of two.
@pytest.mark.parametrize("n, passes", [(32, 0), (64, 0), (128, 1), (256, 1), (512, 2), (1024, 2)])
@pytest.mark.parametrize("dtype", [F32, F16])
def test_fwht_row_is_the_hadamard_matrix_times_the_row(n, passes, dtype):
    rows = 2
    x = np.random.default_rng(n).integers(-8, 9, (rows, n)).astype(dtype)
    data = {"X": x, "Y": np.zeros((rows, n), F32)}
    exact = x.astype(np.float64) @ hadamard_matrix(n)
    # Unscaled, a row of small integers transforms exactly ...
    kernel = make_fwht_kernel(n, dtype, scale=1.0)
    report = kernel.check(data, {"Y": exact.astype(F32)}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()
    # ... and the default scale is 1 / sqrt(n), which makes the transform its own inverse.
    kernel = make_fwht_kernel(n, dtype)
    want = (exact / math.sqrt(n)).astype(F32)
    report = kernel.check(data, {"Y": want}, rtol=1e-6, atol=1e-6)
    assert report.verdict == "clean", report.format()
    if dtype == F32:
        again = kernel.run({"X": want, "Y": np.zeros((rows, n), F32)}).outputs["Y"]
        np.testing.assert_allclose(again, x, rtol=0, atol=1e-5)
    # The levels inside a vector are always the ten shuffles of one fwht32_pair.
    script = kernel.func.script()
    assert script.count("T.hvx.W_vshuff_VVR") == 10
    assert len(re.findall(r"for g(?:_\d+)? in range\(", script)) == passes


def test_fwht_row_checks_its_rows():
    for n in (48, 16, 100):
        with pytest.raises(ValueError, match=f"power of two of at least 32 elements, got {n}"):
            make_fwht_kernel(n)
    with pytest.raises(TypeError, match="float32 or float16 rows into float32 rows"):
        make_fwht_kernel(64, "int32")


def test_kernel_operands_may_be_given_by_name():
    # A kernel whose tensors depend on how it is made: the ABI is a dict, in ABI order,
    # and the function takes them by name, the optional ones with a default.
    def make(with_b):
        row = hxl.Tensor((64,), F32)
        operands = {"A": row, **({"B": row} if with_b else {}), "Out": row}

        def add(Out, A, B=None):
            hxl.device_entry(workers=1)
            av, ov = hxl.vtcm((64,), F32), hxl.vtcm((64,), F32)
            hi.copy(hxl.rows(av), hxl.rows(A))
            terms = [av]
            if B is not None:
                terms.append(hxl.vtcm((64,), F32))
                hi.copy(hxl.rows(terms[1]), hxl.rows(B))
            hi.row_map(hi.add_f32 if B is not None else (lambda v: v), ov, terms)
            hi.copy(hxl.rows(Out), hxl.rows(ov))

        add.__name__ = "add" if with_b else "cpy"
        return hxl.kernel(operands=operands)(add)

    a = np.arange(64, dtype=F32)
    b = np.full(64, 0.5, F32)
    out = np.zeros(64, F32)
    two = make(True)
    assert two.name == "add" and [p.name for p in two.func.params] == ["A", "B", "Out"]
    report = two.check({"A": a, "B": b, "Out": out}, {"Out": a + b}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()
    one = make(False)
    assert one.name == "cpy" and [p.name for p in one.func.params] == ["A", "Out"]
    report = one.check({"A": a, "Out": out}, {"Out": a}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()


# -- one lane of a vector, a result per row, scans -------------------------------------


def test_masked_vstore_takes_any_predicate():
    @hxl.kernel()
    def k(X: hxl.Tensor((64,), F32), Y: hxl.Tensor((64,), F32)):
        hxl.device_entry(workers=1)
        v, out = hxl.vtcm((64,), F32), hxl.vtcm((64,), F32)
        hi.copy(hxl.rows(v), hxl.rows(X))
        hi.copy(hxl.rows(out), hxl.rows(Y))
        second = v.vload(32)
        out.vstore(32, second, mask=H.Q_vcmp_gt_VsfVsf(second, H.V_vzero()))
        hi.copy(hxl.rows(Y), hxl.rows(out))

    assert "T.hvx.vmem_QRIV(T.hvx.Q_vcmp_gt_VsfVsf(" in k.func.script()
    x = np.random.default_rng(0).standard_normal(64).astype(F32)
    y = np.full(64, -7.0, F32)
    want = y.copy()
    want[32:] = np.where(x[32:] > 0, x[32:], -7.0)
    report = k.check({"X": x, "Y": y}, {"Y": want}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()
    # One mask a store, and the vector it names is an aligned one.
    with pytest.raises(ValueError, match="count= or mask=, not both"):
        trace_vtcm(lambda buf: buf.vstore(0, 0, hi.zero(), count=3, mask=hi.one_lane(3)))
    with pytest.raises(ValueError, match="an aligned vmem needs a multiple of 32"):
        trace_vtcm(lambda buf: buf.vstore(0, 5, hi.zero(), mask=hi.one_lane(3)))


def test_a_masked_vstore_at_an_unaligned_run_time_element_is_reported():
    # The trace cannot see where a run-time index points: the harness does.  The hardware
    # drops the low bits of the address, so lane 3 of the vector below is written.
    @hxl.kernel()
    def k(X: hxl.Tensor((64,), F32), Y: hxl.Tensor((64,), F32), at: I32):
        hxl.device_entry(workers=1)
        v, out = hxl.vtcm((64,), F32), hxl.vtcm((64,), F32)
        hi.copy(hxl.rows(v), hxl.rows(X))
        hi.copy(hxl.rows(out), hxl.rows(Y))
        out.vstore(at, v.vload(0), mask=hi.one_lane(3))
        hi.copy(hxl.rows(Y), hxl.rows(out))

    x = np.arange(64).astype(F32)
    for at, element in ((0, 3), (32, 35)):
        want = np.full(64, -7.0, F32)
        want[element] = 3.0
        data = {"X": x, "Y": np.full(64, -7.0, F32), "at": np.int32(at)}
        report = k.check(data, {"Y": want}, rtol=0, atol=0)
        assert report.verdict == "clean", report.format()
    for at, element in ((5, 3), (37, 35)):
        result = k.run({"X": x, "Y": np.full(64, -7.0, F32), "at": np.int32(at)})
        assert kinds(result.report) == {"hvx_unaligned"}, result.report.format()
        assert result.outputs["Y"][element] == 3.0


def make_one_lane_kernel(dtype, static=None):
    """``Y`` = lane ``lane`` of the one vector ``X``, zeros in the others."""
    n = hi.F32_LANES if dtype == F32 else hi.F16_LANES

    @hxl.kernel()
    def k(X: hxl.Tensor((n,), dtype), Y: hxl.Tensor((n,), dtype), lane: I32):
        hxl.device_entry(workers=1)
        xv, yv = hxl.vtcm((n,), dtype), hxl.vtcm((n,), dtype)
        hi.copy(hxl.rows(xv), hxl.rows(X))
        only = hi.one_lane(lane if static is None else static, dtype)
        yv.vstore(0, H.V_vmux_QVV(only, xv.vload(0), H.V_vzero()))
        hi.copy(hxl.rows(Y), hxl.rows(yv))

    return k


@pytest.mark.parametrize("dtype, lanes", [(F32, 32), (F16, 64)])
def test_one_lane_is_the_predicate_of_a_single_lane(dtype, lanes):
    x = np.arange(1, lanes + 1).astype(dtype)
    kernel = make_one_lane_kernel(dtype)
    # A lane the vector does not have selects nothing.
    for lane in (-1, 0, 1, lanes // 2, lanes - 1, lanes, 1000):
        want = np.where(np.arange(lanes) == lane, x, 0).astype(dtype)
        data = {"X": x, "Y": np.zeros(lanes, dtype), "lane": np.int32(lane)}
        report = kernel.check(data, {"Y": want}, rtol=0, atol=0)
        assert report.verdict == "clean", (lane, report.format())
    # One compare with the lane numbers.
    script = make_one_lane_kernel(dtype, static=3).func.script()
    compare, splat = (
        ("Q_vcmp_eq_VwVw", "V_vsplat_R") if dtype == F32 else ("Q_vcmp_eq_VhVh", "Vh_vsplat_R")
    )
    assert f"T.hvx.{compare}(T.hvx.{splat}(3)," in script
    with pytest.raises(ValueError, match="one_lane takes a 2-byte or 4-byte element type"):
        hi.one_lane(3, "int8")


def make_store_lane_kernel(n, dtype, static=None):
    """Element ``i`` of the row ``Y`` becomes 7; with ``static="all"``, element ``r``
    becomes ``r`` for every ``r``, one masked store each."""

    @hxl.kernel()
    def k(Y: hxl.Tensor((n,), dtype), i: I32):
        hxl.device_entry(workers=1)
        row = hxl.vtcm((n,), dtype, name="row")
        hi.copy(hxl.rows(row), hxl.rows(Y))
        if static == "all":
            with hxl.serial(n) as r:
                hi.store_lane(row, r, H.V_vsplat_R(r) if dtype == "int32" else H.Vh_vsplat_R(r))
        else:
            seven = hi.splat_f32(7.0) if dtype == F32 else hi.splat_f16(7.0)
            hi.store_lane(row, i if static is None else static, seven)
        hi.copy(hxl.rows(Y), hxl.rows(row))

    return k


# A row of one vector, of several, with a partial last one; 32 and 64 lanes a vector.
@pytest.mark.parametrize("n, dtype", [(20, F32), (100, F32), (64, F16), (150, F16)])
def test_store_lane_writes_one_element_of_a_row(n, dtype):
    kernel = make_store_lane_kernel(n, dtype)
    y = np.arange(n).astype(dtype) + 100
    lanes = 32 if dtype == F32 else 64
    for i in sorted({0, 1, lanes - 1, lanes, n // 2, n - 1} & set(range(n))):
        want = y.copy()
        want[i] = 7.0
        report = kernel.check({"Y": y, "i": np.int32(i)}, {"Y": want}, rtol=0, atol=0)
        assert report.verdict == "clean", (i, report.format())


def test_store_lane_is_one_masked_store_of_the_elements_vector():
    # An element known at trace time: its vector and its lane are constants.
    script = make_store_lane_kernel(100, F32, static=77).func.script()
    assert "T.hvx.Q_vcmp_eq_VwVw(T.hvx.V_vsplat_R(13)," in script
    assert re.search(r"T\.hvx\.vmem_QRIV\(v(?:_\d+)?, T\.address_of\(row\[64\]\), ", script)
    # At run time: the vector's first element, a multiple of the lanes, and the rest.
    script = make_store_lane_kernel(100, F32).func.script()
    assert "= i // 32 * 32" in script and "T.hvx.V_vsplat_R(i - " in script
    # A row of one vector: the element is the lane.
    script = make_store_lane_kernel(20, F32).func.script()
    assert "//" not in script and "T.hvx.V_vsplat_R(i)," in script
    assert "T.address_of(row[0])" in script
    with pytest.raises(ValueError, match=r"store_lane writes an element of a row, got .*\(2, 100"):
        trace_vtcm(lambda buf: hi.store_lane(buf, 3, hi.zero()))
    for element in (100, -1):
        with pytest.raises(ValueError, match=f"element {element} is not in a row of 100"):
            trace_vtcm(lambda buf, i=element: hi.store_lane(buf[0], i, hi.zero()))


@pytest.mark.parametrize("n, dtype", [(100, "int32"), (150, "int16")])
def test_store_lane_in_a_loop_fills_a_row_element_by_element(n, dtype):
    # What a kernel with one result per row does: the numbers of a block lie side by side.
    kernel = make_store_lane_kernel(n, dtype, static="all")
    data = {"Y": np.full(n, -1, dtype), "i": np.int32(0)}
    report = kernel.check(data, {"Y": np.arange(n).astype(dtype)}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()


def _argmax_lanes(v):
    return hi.reduce_argmax_f32(v, hi.const_vec(range(32), "int32"))[1]


def test_reduce_argmax_f32_is_the_first_of_the_largest_lanes():
    rng = np.random.default_rng(3)

    def check(x):
        got = run_vector_idiom(_argmax_lanes, x, "int32").reshape(-1, 32)
        want = x.reshape(-1, 32).argmax(axis=1)
        assert (got == want[:, None]).all(), (got[:, 0], want)  # in every lane

    check(rng.standard_normal(64).astype(F32))
    for _ in range(6):  # many equal maxima: the smallest index
        check(rng.integers(0, 4, 64).astype(F32))
    # 0.0 and -0.0 are equal.
    x = np.zeros(64, F32)
    x[::2] = -0.0
    x[32:] = -1.0
    x[[40, 50]] = -0.0, 0.0
    check(x)
    x = np.full(64, -np.inf, F32)
    x[[13, 63]] = np.inf
    check(x)

    # The value comes with the index: nine instructions a round.
    @hxl.kernel()
    def both(X: hxl.Tensor((32,), F32), Y: hxl.Tensor((32,), F32)):
        hxl.device_entry(workers=1)
        xv, yv = hxl.vtcm((32,), F32), hxl.vtcm((32,), F32)
        hi.copy(hxl.rows(xv), hxl.rows(X))
        yv.vstore(0, hi.reduce_argmax_f32(xv.vload(0), hi.const_vec(range(32), "int32"))[0])
        hi.copy(hxl.rows(Y), hxl.rows(yv))

    x = rng.standard_normal(32).astype(F32)
    report = both.check({"X": x, "Y": np.zeros(32, F32)}, {"Y": np.full(32, x.max())}, rtol=0)
    assert report.verdict == "clean", report.format()
    script = both.func.script()
    assert script.count("T.hvx.V_vror_VR") == 10 and script.count("T.hvx.V_vmux_QVV") == 10
    assert script.count("T.hvx.Q_vcmp_gt_VsfVsf") == 10 and script.count("Q_vcmp_gt_VwVw") == 5
    assert script.count("T.hvx.Q_and_QQn") == 5 and script.count("T.hvx.Q_or_QQ") == 5


@pytest.mark.parametrize("lane", [0, 5, 31, -1])
def test_splat_lane_f32_is_one_lane_in_every_lane(lane):
    x = np.random.default_rng(lane + 1).standard_normal(64).astype(F32)
    got = run_vector_idiom(lambda v: hi.splat_lane_f32(v, lane), x).reshape(2, 32)
    assert (got == x.reshape(2, 32)[:, [lane]]).all()


def test_splat_lane_f32_is_a_rotation_and_a_permute_network():
    def script(lane):
        @hxl.kernel()
        def k(X: hxl.Tensor((32,), F32)):
            hxl.device_entry(workers=1)
            xv = hxl.vtcm((32,), F32)
            xv.vstore(0, hi.splat_lane_f32(xv.vload(0), lane))

        return k.func.script()

    assert "V_vror_VR" not in script(0) and script(0).count("T.hvx.V_vdelta_VV") == 1
    assert re.search(r"T\.hvx\.V_vdelta_VV\(T\.hvx\.V_vror_VR\(v\w*, 20\), ", script(5))
    assert re.search(r"T\.hvx\.V_vror_VR\(v\w*, 124\)", script(-1))  # hvx_splat_last_f32


def test_prefix_sum_f32_is_the_running_sum_of_a_vector():
    rng = np.random.default_rng(6)
    x = rng.integers(-9, 10, 64).astype(F32)  # exact in any order of the additions
    got = run_vector_idiom(hi.prefix_sum_f32, x)
    assert np.array_equal(got.reshape(2, 32), np.cumsum(x.reshape(2, 32), axis=1))
    x = rng.standard_normal(64).astype(F32)
    got = run_vector_idiom(hi.prefix_sum_f32, x)
    np.testing.assert_allclose(got.reshape(2, 32), np.cumsum(x.reshape(2, 32), axis=1), atol=1e-5)

    @hxl.kernel()
    def k(X: hxl.Tensor((32,), F32)):
        hxl.device_entry(workers=1)
        xv = hxl.vtcm((32,), F32)
        xv.vstore(0, hi.prefix_sum_f32(xv.vload(0)))

    script = k.func.script()
    assert script.count("T.hvx.V_vlalign_VVR") == 5 and script.count("T.hvx.Vsf_vadd_VsfVsf") == 5
    assert [int(s) for s in re.findall(r"V_vlalign_VVR\(v\w*, v\w*, (\d+)\)", script)] == [
        4,
        8,
        16,
        32,
        64,
    ]


def make_running_sum_kernel(dtype, out_dtype, n=100, ordered=True):
    """``Y = cumsum(X)`` of one row: a scan, i.e. a ``row_reduce`` that also stores."""

    @hxl.kernel()
    def k(X: hxl.Tensor((n,), dtype), Y: hxl.Tensor((n,), out_dtype)):
        hxl.device_entry(workers=1)
        xv, yv = hxl.vtcm((n,), dtype, name="x"), hxl.vtcm((n,), out_dtype, name="y")
        hi.copy(hxl.rows(xv), hxl.rows(X))

        def scan(carry, v):
            total = hi.let(H.Vsf_vadd_VsfVsf(hi.prefix_sum_f32(v), carry))
            return hi.splat_lane_f32(total, -1), total

        hi.row_reduce(scan, hi.zero(), [xv], [yv], compute=F32, ordered=ordered)
        hi.copy(hxl.rows(Y), hxl.rows(yv))

    return k


def running_sum_data(dtype, out_dtype, n=100):
    x = np.random.default_rng(5).integers(-3, 4, n).astype(dtype)  # the sums are exact
    return {"X": x, "Y": np.zeros(n, out_dtype)}, {"Y": np.cumsum(x).astype(out_dtype)}


@pytest.mark.parametrize("dtype, out_dtype", [(F32, F32), (F16, F16), (F16, F32), (F32, F16)])
def test_a_scan_is_a_row_reduce_in_element_order(dtype, out_dtype):
    data, want = running_sum_data(dtype, out_dtype)
    report = make_running_sum_kernel(dtype, out_dtype).check(data, want, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()


def test_a_scan_of_f16_rows_needs_the_ordered_loop():
    # Lane-wise loops widen f16 rows as even and odd elements; a scan asks for the
    # elements as they lie in the row, which costs a shuffle on the way in and out.
    ordered = make_running_sum_kernel(F16, F16).func.script()
    assert "Vh_vshuff_Vh" in ordered and "Vh_vdeal_Vh" in ordered
    # 100 = 64 + 36: a full half and 4 elements of the second one.
    assert "T.hvx.Q_vsetq_R(16)" in ordered and "T.hvx.Q_vsetq_R(72)" in ordered
    plain = make_running_sum_kernel(F16, F16, ordered=False)
    assert "vshuff" not in plain.func.script()
    data, want = running_sum_data(F16, F16)
    report = plain.check(data, want, rtol=0, atol=0)
    assert "mismatch" in kinds(report), report.format()
    # Rows that are f32, or that share the loop with f32 rows, are in order anyway.
    for dtypes in ((F32, F32), (F16, F32), (F32, F16)):
        data, want = running_sum_data(*dtypes)
        report = make_running_sum_kernel(*dtypes, ordered=False).check(data, want, rtol=0, atol=0)
        assert report.verdict == "clean", report.format()


@pytest.mark.parametrize("workers", [1, 3])
def test_per_row_names_a_blocks_results_as_one_row(workers):
    # 70 rows in blocks of 40 with one number each: block t is elements 40 t onwards of a
    # 1-D tensor, min(40, 70 - 40 t) of them, and moves as a single DMA row.
    n, block = 70, 40

    @hxl.kernel()
    def k(X: hxl.Tensor((n,), F32), Y: hxl.Tensor((n,), F32)):
        hxl.device_entry(workers=workers)
        blocks = hi.row_blocks(n, block)
        buf = hxl.vtcm((block,), F32)
        with hxl.serial(blocks.count) as t:
            src, dst = blocks.per_row(X)(t), blocks.per_row(Y)(t)
            hi.copy(hxl.rows(buf, 0, 1, cols=(0, src.width)), src)
            hi.copy(dst, hxl.rows(buf, 0, 1, cols=(0, dst.width)))

    x = np.arange(n, dtype=F32)
    report = k.check({"X": x, "Y": np.zeros(n, F32)}, {"Y": x}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()
    pushes = re.findall(r"T\.hexagon\.dma_push\((.*)\)", k.func.script())
    assert len(pushes) == 2 and all(push.endswith(" * 4, 1") for push in pushes), pushes


def test_copy_all_batches_windows_into_one_dma_wait():
    @hxl.kernel()
    def k(X: hxl.Tensor((4, 32), F32), Y: hxl.Tensor((4, 32), F32)):
        hxl.device_entry(workers=1)
        hi.copy_all([(hxl.rows(Y, r, 1), hxl.rows(X, 3 - r, 1)) for r in range(4)])

    x = np.arange(4 * 32, dtype=F32).reshape(4, 32)
    report = k.check({"X": x, "Y": np.zeros_like(x)}, {"Y": x[::-1]}, rtol=0, atol=0)
    assert report.verdict == "clean", report.format()
    script = k.func.script()
    assert script.count("T.hexagon.dma_push(") == 4
    assert script.count("T.hexagon.dma_wait(0)") == 1


@pytest.mark.parametrize("n_tasks", [1, 2, 3, 5, 6])
def test_shared_stream_per_load_early_release(n_tasks):
    # Three-stage shared stream: A is read by the team only in stage 0 (2 slots) and B
    # only in stage 1 (3 slots), while stage 2 consumes stage 1's VTCM output.
    @hxl.kernel()
    def k(
        A: hxl.Tensor((2 * n_tasks, 32), F32),
        B: hxl.Tensor((2 * n_tasks, 32), F32),
        Y: hxl.Tensor((2, 32), F32),
    ):
        a_slots = hxl.vtcm((2, 32), F32, stages=2, name="a")
        b_slots = hxl.vtcm((2, 32), F32, stages=3, name="b")
        mid = hxl.vtcm((2, 32), F32, stages=3, name="mid")
        acc = hxl.vtcm((2, 32), F32, name="acc")
        hxl.device_entry(workers=2)
        with hxl.parallel(2) as r:
            acc.vstore(r, 0, hi.splat_f32(0.0))
        hxl.barrier()

        def s0(t, ins, outs):
            with hxl.parallel(2) as r:
                mid[t % 3].vstore(r, 0, ins[0].vload(r, 0))

        def s1(t, ins, outs):
            with hxl.parallel(2) as r:
                mid[t % 3].vstore(r, 0, hi.add_f32(mid[t % 3].vload(r, 0), ins[1].vload(r, 0)))

        def s2(t, ins, outs):
            with hxl.parallel(2) as r:
                acc.vstore(r, 0, hi.add_f32(acc.vload(r, 0), mid[t % 3].vload(r, 0)))

        hxl.stream(
            n_tasks,
            loads=[
                (a_slots, lambda t: hxl.rows(A, 2 * t, 2), 0),
                (b_slots, lambda t: hxl.rows(B, 2 * t, 2), 1),
            ],
            stages=[hxl.stage(s0), hxl.stage(s1), hxl.stage(s2)],
            depth=2,
            shared=True,
        )
        with hxl.leader():
            hi.copy(hxl.rows(Y, 0, 2), hxl.rows(acc, 0, 2))

    rng = np.random.default_rng(n_tasks)
    a = rng.integers(-5, 6, (2 * n_tasks, 32)).astype(F32)
    b = rng.integers(-5, 6, (2 * n_tasks, 32)).astype(F32)
    want = (a + b).reshape(n_tasks, 2, 32).sum(axis=0)
    report = k.check({"A": a, "B": b, "Y": np.zeros((2, 32), F32)}, {"Y": want}, rtol=0)
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize("n_tasks", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("depth", [2, 3])
def test_shared_stream_per_load_early_release_with_stores(n_tasks, depth):
    # Two-stage shared stream: load X is released after stage 0 (needs only `depth` slots)
    # and store Y also uses `depth` slots (no dummy prologue stores; popped before stage 1).
    @hxl.kernel()
    def k(
        X: hxl.Tensor((2 * n_tasks, 32), F32),
        Y: hxl.Tensor((2 * n_tasks, 32), F32),
    ):
        x_slots = hxl.vtcm((2, 32), F32, stages=depth, name="x")
        mid = hxl.vtcm((2, 32), F32, stages=2, name="mid")
        y_slots = hxl.vtcm((2, 32), F32, stages=depth, name="y")
        hxl.device_entry(workers=2)

        def s0(t, ins, _outs):
            one = hi.splat_f32(1.0)
            with hxl.parallel(2) as r:
                mid[t % 2].vstore(r, 0, hi.add_f32(ins[0].vload(r, 0), one))

        def s1(t, _ins, outs):
            two = hi.splat_f32(2.0)
            with hxl.parallel(2) as r:
                outs[0].vstore(r, 0, hi.add_f32(mid[t % 2].vload(r, 0), two))

        hxl.stream(
            n_tasks,
            loads=[(x_slots, lambda t: hxl.rows(X, 2 * t, 2), 0)],
            stores=[(y_slots, lambda t: hxl.rows(Y, 2 * t, 2))],
            stages=[hxl.stage(s0), hxl.stage(s1)],
            depth=depth,
            shared=True,
        )

    rng = np.random.default_rng(10 * depth + n_tasks)
    x = rng.integers(-10, 11, (2 * n_tasks, 32)).astype(F32)
    report = k.check({"X": x, "Y": np.zeros_like(x)}, {"Y": x + 3}, rtol=0)
    assert report.verdict == "clean", report.format()


def test_shared_stream_per_load_early_release_checks_arguments():
    with pytest.raises(ValueError, match="all load release stages to be 0"):

        @hxl.kernel()
        def bad_store_release(A: hxl.Tensor((4, 32), F32), Y: hxl.Tensor((4, 32), F32)):
            a = hxl.vtcm((1, 32), F32, stages=3)
            y = hxl.vtcm((1, 32), F32, stages=2)
            hxl.device_entry(workers=2)
            hxl.stream(
                4,
                loads=[(a, lambda t: hxl.rows(A, t, 1), 1)],
                stores=[(y, lambda t: hxl.rows(Y, t, 1))],
                stages=[hxl.stage(), hxl.stage(), hxl.stage()],
                depth=2,
                shared=True,
            )

    with pytest.raises(ValueError, match="non-decreasing stage order"):

        @hxl.kernel()
        def bad_order(A: hxl.Tensor((4, 32), F32), B: hxl.Tensor((4, 32), F32)):
            a = hxl.vtcm((1, 32), F32, stages=3)
            b = hxl.vtcm((1, 32), F32, stages=2)
            hxl.device_entry(workers=2)
            hxl.stream(
                4,
                loads=[(a, lambda t: hxl.rows(A, t, 1), 1), (b, lambda t: hxl.rows(B, t, 1), 0)],
                stages=[hxl.stage(), hxl.stage(), hxl.stage()],
                depth=2,
                shared=True,
            )

    with pytest.raises(ValueError, match="shared=True"):

        @hxl.kernel()
        def not_shared(A: hxl.Tensor((4, 32), F32)):
            hxl.device_entry(workers=1)
            a = hxl.vtcm((1, 32), F32, stages=2)
            hxl.stream(
                4,
                loads=[(a, lambda t: hxl.rows(A, t, 1), 0)],
                stages=[hxl.stage(), hxl.stage()],
                depth=2,
                shared=False,
            )


def test_kernel_rejects_loop_local_binding_used_after_serial():
    """Out-of-scope bindings from an inner ``hxl.serial`` fail at trace time."""
    for check_ir in (True, False):
        with pytest.raises(ValueError, match=r"ill-formed TIR.*hxl\.local"):

            @hxl.kernel(check_ir=check_ir)
            def leaked(X: hxl.Tensor((128,), F32), Y: hxl.Tensor((128,), F32)):
                hxl.device_entry(workers=1)
                x = hxl.vtcm((128,), F32)
                y = hxl.vtcm((128,), F32)
                hi.copy(hxl.rows(x), hxl.rows(X))
                with hxl.serial(3) as rr:
                    r = rr + 1
                    with hxl.serial(r) as j:
                        acc = hi.add_f32(x.vload(j * 32), hi.splat_f32(1.0))
                    y.vstore(r * 32, acc)
                hi.copy(hxl.rows(Y), hxl.rows(y))

    @hxl.kernel()
    def carried_in_local(X: hxl.Tensor((128,), F32), Y: hxl.Tensor((128,), F32)):
        hxl.device_entry(workers=1)
        x = hxl.vtcm((128,), F32)
        y = hxl.vtcm((128,), F32)
        acc = hxl.local((32,), F32, name="acc")
        hi.copy(hxl.rows(x), hxl.rows(X))
        y.vstore(0, hi.splat_f32(0.0))
        with hxl.serial(3) as rr:
            r = rr + 1
            acc.vstore(0, hi.splat_f32(0.0))
            with hxl.serial(r) as j:
                acc.vstore(0, hi.add_f32(acc.vload(0), x.vload(j * 32)))
            y.vstore(r * 32, acc.vload(0))
        hi.copy(hxl.rows(Y), hxl.rows(y))

    x_in = np.arange(128, dtype=np.float32).reshape(4, 32)
    want = np.zeros_like(x_in)
    for r in range(1, 4):
        want[r] = x_in[:r].sum(axis=0)
    report = carried_in_local.check(
        {"X": x_in.ravel(), "Y": np.zeros(128, dtype=np.float32)},
        {"Y": want.ravel()},
        rtol=0,
        atol=1e-5,
    )
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize("via_rows_helper", [False, True])
def test_rows_custom_pitch_offsets_nonzero_r0(via_rows_helper):
    """Custom-pitch ``hxl.Rows`` / ``hxl.rows(..., pitch=)`` addresses ``r0 * pitch + c0``."""

    @hxl.kernel()
    def copy_pitched(
        X: hxl.Tensor((128, 515), F16),
        Y: hxl.Tensor((128, 128), F16),
        c0: I32,
        n_t: I32,
    ):
        hxl.device_entry(workers=1)
        xr = hxl.vtcm((64, 64), F16, stages=2, name="xr")
        yt = hxl.vtcm((64, 64), F16, stages=2, name="yt")
        x_nt = n_t + 3
        nblk = n_t // 64

        def load_src(b):
            if via_rows_helper:
                return hxl.rows(X, c0, 64, cols=(b * 64, 64), pitch=x_nt)
            return hxl.Rows(X, (), c0, 64, b * 64, 64, x_nt, 1)

        def store_dst(b):
            return hxl.rows(Y, b * 64, 64, cols=(c0, 64))

        def compute(_b, ins, outs):
            with hxl.serial(64) as i:
                outs[0].vstore(i, 0, ins[0].vload(i, 0))

        hxl.stream(nblk, loads=[(xr, load_src)], stores=[(yt, store_dst)], compute=compute)

    rng = np.random.default_rng(7)
    n_t = 128
    x_nt = n_t + 3  # 131 != declared 515
    logical = rng.standard_normal((128, x_nt)).astype(np.float16)
    flat = np.zeros(128 * 515, dtype=np.float16)
    flat[: 128 * x_nt] = logical.ravel()
    x_buf = flat.reshape(128, 515)
    for c0 in (0, 64):
        res = copy_pitched.run(
            {"X": x_buf, "Y": np.zeros((128, 128), dtype=np.float16), "c0": c0, "n_t": n_t},
            check_fill=False,
        )
        assert res.report.verdict == "clean", res.report.format()
        out = res.outputs["Y"]
        for b in range(2):
            np.testing.assert_array_equal(
                out[b * 64 : (b + 1) * 64, c0 : c0 + 64],
                logical[c0 : c0 + 64, b * 64 : (b + 1) * 64],
            )


def test_rows_custom_pitch_take_advances_by_pitch():
    """``Rows.take()`` on a custom-pitch view steps by ``pitch``, not ``shape[-1]``."""

    @hxl.kernel()
    def copy_second_row(X: hxl.Tensor((4, 32), F32), Y: hxl.Tensor((1, 64), F32)):
        hxl.device_entry(workers=1)
        src = hxl.vtcm((4, 32), F32, name="src")
        dst = hxl.vtcm((1, 64), F32, name="dst")
        hi.copy(hxl.rows(src, 0, 4), hxl.rows(X, 0, 4))
        # View src as 2 rows of 64 elements (pitch=64 != shape[-1]=32); take row 1.
        wide = hxl.Rows(src.tensor, (), 0, 2, 0, 64, 64)
        hi.copy(hxl.rows(dst, 0, 1), wide.take(1, 1))
        hi.copy(hxl.rows(Y, 0, 1), hxl.rows(dst, 0, 1))

    x = np.arange(4 * 32, dtype=np.float32).reshape(4, 32)
    want = x[2:4].reshape(1, 64)
    report = copy_second_row.check(
        {"X": x, "Y": np.zeros((1, 64), dtype=np.float32)},
        {"Y": want},
        rtol=0,
        atol=0,
    )
    assert report.verdict == "clean", report.format()
