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
"""Group 8 kernels on ggml's batched shapes, checked against ggml's semantics.

On the device (2026-12-10) CONCAT, SET_ROWS and ROLL were wired to the 2-D
kernels with flattenings that keep the element count but not the meaning.
These tests take ggml's ``ne`` (innermost axis first) from
``test-backend-ops`` cases, build the kernel through the ``ggml_*`` helper,
and compare with a reference written in ggml's terms on the 4-D array.
"""

import numpy as np
import pytest

from tvm_tirx.backend.hexagon.kernels import concat, roll, set_rows

F32 = "float32"


def assert_clean(report):
    assert report.verdict == "clean", report.format()


def np_shape(ne):
    """numpy shape of a contiguous ggml tensor (ne[3] first)."""
    return tuple(reversed(list(ne) + [1] * (4 - len(ne))))


# -- CONCAT --------------------------------------------------------------------


@pytest.mark.parametrize(
    "ne_a, ne_b, dim",
    [
        ([11, 12, 13, 14], [11, 7, 13, 14], 1),  # the device case
        ([11, 12, 13, 14], [5, 12, 13, 14], 0),
        ([11, 12, 3, 4], [11, 12, 2, 4], 2),
        ([11, 12, 3, 4], [11, 12, 3, 1], 3),
    ],
)
def test_concat_ggml(ne_a, ne_b, dim):
    a_shape, b_shape, axis = concat.ggml_view(ne_a, ne_b, dim)
    rng = np.random.default_rng(0)
    a4 = rng.standard_normal(np_shape(ne_a)).astype(F32)
    b4 = rng.standard_normal(np_shape(ne_b)).astype(F32)
    want = concat.ggml_reference(a4, b4, dim=dim)
    kernel = concat.make_kernel(a_shape, b_shape, axis)
    data = {
        "A": a4.reshape(a_shape),
        "B": b4.reshape(b_shape),
        "Y": np.zeros(concat.out_shape(a_shape, b_shape, axis), F32),
    }
    report = kernel.check(data, lambda **_: {"Y": want.reshape(data["Y"].shape)}, rtol=0, atol=0)
    assert_clean(report)


def test_concat_ggml_view_of_the_device_case():
    assert concat.ggml_view([11, 12, 13, 14], [11, 7, 13, 14], 1) == ((182, 132), (182, 77), 1)
    # The flattening used on the device keeps the sizes but joins other pieces.
    rng = np.random.default_rng(1)
    a4 = rng.standard_normal(np_shape([11, 12, 13, 14])).astype(F32)
    b4 = rng.standard_normal(np_shape([11, 7, 13, 14])).astype(F32)
    wrong = np.concatenate([a4.reshape(11, 2184), b4.reshape(11, 1274)], axis=1)
    assert not np.array_equal(wrong.ravel(), concat.ggml_reference(a4, b4, dim=1).ravel())
    with pytest.raises(ValueError, match="other axes differ"):
        concat.ggml_view([11, 12, 13, 14], [11, 7, 12, 14], 1)


# -- ROLL ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "ne, shift",
    [
        ([10, 5, 4, 3], [3, -2, 1, -1]),  # test-backend-ops' default: every axis
        ([42, 512, 1, 1], [4, 0, 0, 0]),  # one axis: one 2-D roll
        ([10, 5, 4, 3], [0, 2, 0, 0]),
        ([10, 5, 4, 3], [0, 0, 0, -1]),
        ([10, 5, 4, 3], [0, 0, 3, 0]),
        ([10, 5, 4, 3], [0, 0, 0, 0]),
        ([6, 5, 4, 1], [7, 0, -1, 0]),
    ],
)
def test_roll_ggml(ne, shift):
    rng = np.random.default_rng(0)
    x4 = (rng.standard_normal(np_shape(ne)) * 100).astype(F32)
    want = roll.ggml_reference(x4, shift=shift)
    kernel = roll.make_ggml_kernel(ne, shift)
    single = roll.ggml_single_axis(ne, shift)
    rows, cols = single[:2] if single is not None else (int(np.prod(ne[1:])), ne[0])
    data = {"X": x4.reshape(rows, cols), "Y": np.zeros((rows, cols), F32)}
    report = kernel.check(data, lambda **_: {"Y": want.reshape(rows, cols)}, rtol=0, atol=0)
    assert_clean(report)


def test_roll_ggml_single_axis_shapes():
    assert roll.ggml_single_axis([42, 512, 1, 1], [4, 0, 0, 0]) == (512, 42, (0, 4))
    assert roll.ggml_single_axis([10, 5, 4, 3], [0, 2, 0, 0]) == (12, 50, (0, 20))
    assert roll.ggml_single_axis([10, 5, 4, 3], [3, -2, 1, -1]) is None
    # A 2-D roll of the 60 x 10 flattening is not ggml's four-axis roll.
    rng = np.random.default_rng(2)
    x4 = rng.standard_normal(np_shape([10, 5, 4, 3])).astype(F32)
    flat = np.roll(x4.reshape(60, 10), (3, 3), axis=(0, 1))
    assert not np.array_equal(flat.ravel(), roll.ggml_reference(x4, shift=[3, -2, 1, -1]).ravel())


# -- SET_ROWS ------------------------------------------------------------------


def test_set_rows_batch_indices_are_local():
    # Y.ne = [1, 8, 1, 3]: three batches of 8 rows, two rows written per batch.
    n_dst, n_idx, cols, batches = 8, 2, 1, (1, 3)
    kernel = set_rows.make_kernel(n_dst, n_idx, cols, batches=batches, workers=2)
    data = set_rows.ggml_inputs(n_dst, n_idx, cols, batches)
    data["Idx"] = np.array([0, 1, 0, 1, 0, 1], np.int32)
    want = set_rows.ggml_reference(**data, n_dst=n_dst, n_idx=n_idx, batches=batches)["Y"]
    written = [r for r in range(24) if not np.array_equal(want[r], data["Y"][r])]
    assert written == [0, 1, 8, 9, 16, 17]

    def ref(**d):
        return set_rows.ggml_reference(**d, n_dst=n_dst, n_idx=n_idx, batches=batches)

    assert_clean(kernel.check(data, ref, rtol=0, atol=0))


@pytest.mark.parametrize(
    "n_dst, n_idx, cols, batches, idx_batches, out_dtype",
    [
        (8, 2, 1, (1, 3), None, F32),
        (8, 3, 33, (2, 3), None, F32),
        (8, 3, 33, (2, 3), (1, 1), F32),  # one index row for every batch
        (8, 3, 33, (4, 2), (2, 1), F32),  # broadcast along ne2
        (16, 5, 70, (3, 1), None, "float16"),  # converting rows through VTCM
    ],
)
def test_set_rows_ggml(n_dst, n_idx, cols, batches, idx_batches, out_dtype):
    kernel = set_rows.make_kernel(
        n_dst, n_idx, cols, out_dtype=out_dtype, batches=batches, idx_batches=idx_batches
    )
    data = set_rows.ggml_inputs(n_dst, n_idx, cols, batches, idx_batches)
    data["Y"] = data["Y"].astype(out_dtype)

    def ref(**d):
        return set_rows.ggml_reference(
            **d, n_dst=n_dst, n_idx=n_idx, batches=batches, idx_batches=idx_batches
        )

    assert_clean(kernel.check(data, ref, rtol=0, atol=0))


def test_set_rows_index_batches_must_broadcast():
    with pytest.raises(ValueError, match="do not broadcast"):
        set_rows.make_kernel(8, 2, 4, batches=(3, 1), idx_batches=(2, 1))
