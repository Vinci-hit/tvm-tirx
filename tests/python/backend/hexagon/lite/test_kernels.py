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
"""ggml-hexagon operators written in hexagon-lite: harness-clean and compilable."""

import functools
import re
from pathlib import Path

import pytest
import tvm_ffi

import tvm_tirx
import tvm_tirx.testing
from tvm_tirx.backend.hexagon.kernels import elementwise, matmul, norm, softmax

# Shapes include fewer blocks than workers, ragged last blocks and several vectors per row.
ROW_SHAPES = [(1, 32), (5, 64), (13, 64), (16, 128)]


def assert_clean(report):
    assert report.verdict == "clean", report.format()


@pytest.mark.parametrize("rows, cols", ROW_SHAPES)
def test_rms_norm_mul(rows, cols):
    kernel = norm.make_kernel(rows, cols)
    assert_clean(kernel.check(norm.inputs(rows, cols), norm.reference, rtol=1e-4, atol=1e-5))


@pytest.mark.parametrize("op", sorted(elementwise.UNARY))
@pytest.mark.parametrize("rows, cols", ROW_SHAPES[1:3])
def test_unary(op, rows, cols):
    kernel = elementwise.make_unary(op, rows, cols)
    data = elementwise.unary_inputs(rows, cols)
    assert_clean(kernel.check(data, elementwise.unary_reference(op), rtol=1e-5, atol=1e-6))


@pytest.mark.parametrize("op", sorted(elementwise.BINARY))
@pytest.mark.parametrize("broadcast", [False, True])
def test_binary(op, broadcast):
    rows, cols = 11, 64
    kernel = elementwise.make_binary(op, rows, cols, broadcast=broadcast)
    data = elementwise.binary_inputs(rows, cols, broadcast=broadcast)
    assert_clean(kernel.check(data, elementwise.binary_reference(op), rtol=1e-6, atol=1e-6))


@pytest.mark.parametrize("mask", [False, True])
@pytest.mark.parametrize("rows, cols", ROW_SHAPES)
def test_softmax(rows, cols, mask):
    kernel = softmax.make_kernel(rows, cols, scale=0.125, mask=mask)
    ref = functools.partial(softmax.reference, scale=0.125)
    assert_clean(kernel.check(softmax.inputs(rows, cols, mask=mask), ref, rtol=1e-4, atol=1e-6))


@pytest.mark.parametrize("m, n, k", [(1, 48, 64), (2, 16, 32), (4, 40, 96)])
def test_matmul(m, n, k):
    kernel = matmul.make_kernel(m, n, k)
    assert_clean(kernel.check(matmul.inputs(m, n, k), matmul.reference, rtol=1e-4, atol=1e-4))


# m: one partial row tile, exact tiles, a partial second tile; depth 3 and one-tile chunks.
@pytest.mark.parametrize(
    "m, n, k, nc, depth",
    [(1, 64, 64, 2, 2), (5, 128, 96, 2, 2), (32, 64, 32, 1, 2), (33, 192, 64, 1, 3)],
)
def test_matmul_hmx(m, n, k, nc, depth):
    kernel = matmul.make_hmx_kernel(m, n, k, nc=nc, depth=depth)
    data = matmul.hmx_inputs(m, n, k)
    assert_clean(kernel.check(data, matmul.hmx_reference, rtol=2e-3, atol=1e-3))


def test_matmul_hmx_needs_whole_tiles():
    with pytest.raises(ValueError, match="multiple of 32"):
        matmul.make_hmx_kernel(4, 64, 48)


# -- they compile to Hexagon code ---------------------------------------------------

needs_llvm = pytest.mark.skipif(
    tvm_ffi.get_global_func("target.build.hexagon", allow_missing=True) is None,
    reason="need TIRx built with LLVM",
)


@pytest.fixture
def fake_hexagon_linker():
    name = "tvm.contrib.hexagon.link_shared"
    original = tvm_ffi.get_global_func(name)

    def link_shared(so_name, _objs, _extra_args=None):
        Path(so_name).write_bytes(b"")
        return 0

    tvm_ffi.register_global_func(name, link_shared, override=True)
    yield
    tvm_ffi.register_global_func(name, original, override=True)


KERNELS = {
    "rms_norm_mul": lambda: norm.make_kernel(13, 64),
    "silu": lambda: elementwise.make_unary("silu", 13, 64),
    "add_broadcast": lambda: elementwise.make_binary("add", 13, 64, broadcast=True),
    "softmax_mask": lambda: softmax.make_kernel(13, 64, mask=True),
    "matmul": lambda: matmul.make_kernel(2, 16, 64),
}


@needs_llvm
@pytest.mark.usefixtures("fake_hexagon_linker")
@pytest.mark.parametrize("name", sorted(KERNELS))
def test_kernel_compiles_for_sm8750(name):
    ll = KERNELS[name]().llvm_ir()
    assert "tirx_hexagon_dma_push" in ll and "tirx_hexagon_dma_pop" in ll
    assert "TVMBackendParallelLaunch" in ll
    assert "llvm.hexagon.V6." in ll


@needs_llvm
@pytest.mark.usefixtures("fake_hexagon_linker")
def test_hmx_matmul_compiles_with_aligned_tiles():
    ll = matmul.make_hmx_kernel(5, 128, 96).llvm_ir()
    assert "tirx_hexagon_hmx_push" in ll and "tirx_hexagon_hmx_pop" in ll
    assert "llvm.hexagon.V6." in ll
    # VTCM arena offsets of the HMX operands: tiles 2048-byte, scales 256-byte aligned.
    offsets = dict(
        re.findall(r"%(act|w|out|scales) = getelementptr inbounds[^,]*, ptr %\w+, i32 (\d+)", ll)
    )
    assert set(offsets) == {"act", "w", "out", "scales"}, offsets
    assert all(int(offsets[name]) % 2048 == 0 for name in ("act", "w", "out")), offsets
    assert int(offsets["scales"]) % 256 == 0, offsets


if __name__ == "__main__":
    tvm_tirx.testing.main()
