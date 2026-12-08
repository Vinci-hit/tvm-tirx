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

import numpy as np
import pytest

import tvm_tirx.backend.hexagon.lite as hxl
import tvm_tirx.testing
from tvm_tirx.backend.hexagon.lite import idioms as hi

F32 = "float32"
F16 = "float16"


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


def run_vector_idiom(fn, x, out_dtype=F32):
    n = x.size

    @hxl.kernel()
    def idiom(X: hxl.Tensor((n,), F32), Y: hxl.Tensor((n,), out_dtype)):
        hxl.device_entry(workers=1)
        xv = hxl.vtcm((n,), F32)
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
        (hi.sigmoid_f32, lambda x: 1 / (1 + np.exp(-x)), (-30, 30), 2e-6),
        (hi.neg_f32, np.negative, (-1e6, 1e6), 0),
    ],
)
def test_math_idioms_match_numpy(fn, ref, domain, rtol):
    rng = np.random.default_rng(1)
    x = rng.uniform(*domain, 256).astype(np.float32)
    got = run_vector_idiom(fn, x)
    np.testing.assert_allclose(got, ref(x.astype(np.float64)), rtol=rtol, atol=1e-30)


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


def _row_loop_script(dtypes, *, n=100, reduce=False):
    """The traced code of one row loop over views of ``dtypes``; the first is the output
    (unused by a reduction)."""

    @hxl.kernel()
    def k(X: hxl.Tensor((n,), dtypes[1])):
        hxl.device_entry(workers=1)
        views = [hxl.vtcm((n,), dtype) for dtype in dtypes]
        if reduce:
            hi.row_reduce(hi.add_f32, hi.zero(), views[1:], compute="float32")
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
    # Job t overwrites the tiles finish(t - 1) is still copying.  The interpreter
    # lands HMX output at the pop, so the values even come out right: only the
    # happens-before check sees it.
    report = hmx_chain_check("one_out_buffer")
    assert {"write_read", "write_write"} <= kinds(report), report.format()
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


if __name__ == "__main__":
    tvm_tirx.testing.main()
