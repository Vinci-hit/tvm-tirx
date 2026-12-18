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
"""Hexagon codegen of global.vtcm tensors (static VTCM arena) and of parallel regions."""

import re
from pathlib import Path

import pytest
import tvm_ffi

import tvm_tirx
from tvm_tirx import ir
from tvm_tirx.script import tirx as T

HEXAGON = {
    "kind": "hexagon",
    "mtriple": "hexagon",
    "mcpu": "hexagonv73",
    "mattr": ["+hvxv73", "+hvx-length128b"],
    "num-cores": 6,
    "vtcm-capacity": 8 * 2**20,
}

pytestmark = pytest.mark.skipif(
    tvm_ffi.get_global_func("target.build.hexagon", allow_missing=True) is None,
    reason="need TIRx built with LLVM",
)


@pytest.fixture(autouse=True)
def fake_hexagon_linker():
    name = "tvm.contrib.hexagon.link_shared"
    original = tvm_ffi.get_global_func(name)

    def link_shared(so_name, _objs, _extra_args=None):
        Path(so_name).write_bytes(b"")
        return 0

    tvm_ffi.register_global_func(name, link_shared, override=True)
    yield
    tvm_ffi.register_global_func(name, original, override=True)


def llvm_ir(func):
    mod = ir.IRModule({"main": func.with_attr("tirx.noalias", True)})
    target = tvm_tirx.target.Target(HEXAGON)
    built = tvm_tirx.compile(mod, target=tvm_tirx.target.Target(target, target))
    return built.mod.imports[0].inspect_source("ll")


# fmt: off
@T.function
def two_tiles(A: T.Tensor((8, 128), "float16"), B: T.Tensor((8, 100), "int8")):
    V = T.alloc_tensor(ty_args=[T.Tensor((8, 128), "float16", scope="global.vtcm")])
    W = T.alloc_tensor(ty_args=[T.Tensor((8, 100), "int8", scope="global.vtcm")])
    for i in range(8):
        for j in range(128):
            V[i, j] = A[i, j]
        for j in range(100):
            W[i, j] = B[i, j]
    for i in range(8):
        for j in range(128):
            A[i, j] = V[i, j] + T.float16(1)
        for j in range(100):
            B[i, j] = W[i, j]
# fmt: on


def test_vtcm_tensors_get_static_offsets_not_stack():
    code = llvm_ir(two_tiles)
    # V is 2048 bytes at offset 0; W (800 bytes) starts at the next 128-byte boundary.
    calls = re.findall(r"call ptr @tirx_hexagon_vtcm_acquire\(i32 (\d+)\)", code)
    assert calls and set(calls) == {str(2048 + 800)}, code
    w_offset = r"DW_OP_plus_uconst, 2048\)|getelementptr (inbounds )?i8, ptr %\S+, i32 2048"
    assert re.search(w_offset, code), code
    assert "alloca half, i64 1024" not in code and "alloca i8, i64 800" not in code


# fmt: off
@T.function
def per_worker(A: T.Tensor((6, 128), "float32")):
    S = T.alloc_tensor(ty_args=[T.Tensor((128,), "float32", scope="global.vtcm")])
    with T.parallel_launch():
        P = T.alloc_tensor(ty_args=[T.Tensor((2, 128), "float32", scope="global.vtcm")])
        for t in T.parallel(6):
            for j in range(128):
                P[0, j] = A[t, j]
        T.cpu_parallel_barrier()
        for t in T.parallel(6):
            for j in range(128):
                S[j] = P[0, j]
                A[t, j] = P[0, j] * T.float32(2)
# fmt: on


def test_parallel_region_lowers_to_runtime_and_private_vtcm():
    code = llvm_ir(per_worker)
    # Called directly, or through the context pointers the module loader fills in
    # (tirx_hexagon_llamacpp_bind sets them when there is no TVM loader).
    assert re.search(r"@(__)?TVMBackendParallelLaunch", code), code
    assert re.search(r"@(__)?TVMBackendParallelBarrier", code), code
    # The launching thread's S is 512 bytes; each worker's P (1024 bytes) follows it.
    assert re.search(r"call ptr @tirx_hexagon_vtcm_acquire\(i32 512\)", code), code
    assert re.search(
        r"call ptr @tirx_hexagon_vtcm_worker\(i32 512, i32 1024, i32 %task_id, ptr %\S+\)", code
    ), code


# fmt: off
@T.function
def two_tasks(A: T.Tensor((6, 128), "float32")):
    with T.parallel_launch(attrs={"tirx.parallel_num_task": 2}):
        for t in T.parallel(2):
            for j in range(128):
                A[t, j] = A[t, j] * T.float32(2)
# fmt: on


def launch_task_counts(code):
    """The ``num_task`` argument of each ``TVMBackendParallelLaunch`` call (direct or through
    the context pointer)."""
    return re.findall(
        r"call i32 \S+\(ptr [^,]*@__tvm_parallel_lambda[^,]*, ptr [^,]+, i32 (\d+)\)", code
    )


def test_parallel_region_starts_the_tasks_it_asks_for():
    """``tirx.parallel_num_task`` becomes the launch's task count; without it the runtime's
    pool decides (0).  A team kernel that splits its work for W workers and reserves VTCM
    for W must not get the pool's six."""
    assert launch_task_counts(llvm_ir(two_tasks)) == ["2"]
    assert launch_task_counts(llvm_ir(per_worker)) == ["0"]


def test_parallel_launch_takes_only_a_task_count():
    with pytest.raises(ValueError, match=r"takes only the attribute tirx\.parallel_num_task"):

        @T.function
        def other_attribute(A: T.Tensor((2,), "float32")):
            with T.parallel_launch(attrs={"tirx.something": 2}):
                for t in T.parallel(2):
                    A[t] = T.float32(0)

    with pytest.raises(ValueError, match="must be a task count"):

        @T.function
        def negative(A: T.Tensor((2,), "float32")):
            with T.parallel_launch(attrs={"tirx.parallel_num_task": -1}):
                for t in T.parallel(2):
                    A[t] = T.float32(0)


@pytest.mark.parametrize("workers", [2, 4, 6])
def test_lite_team_launches_exactly_its_workers(workers):
    """``hxl.device_entry(workers=W)`` starts W tasks.  It used to start the pool's six
    whatever W was: on the phone, workers=2 overran VTCM (six private slices) and workers=4
    ran two tasks with no worker id."""
    from tvm_tirx.backend.hexagon.kernels import elementwise

    kernel = elementwise.make_unary("neg", 12, 64, workers=workers)
    assert launch_task_counts(kernel.llvm_ir(tvm_tirx.target.Target(HEXAGON))) == [str(workers)]
