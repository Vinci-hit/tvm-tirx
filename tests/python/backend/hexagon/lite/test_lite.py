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


if __name__ == "__main__":
    tvm_tirx.testing.main()
