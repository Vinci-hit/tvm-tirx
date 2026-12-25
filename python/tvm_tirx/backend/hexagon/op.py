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
"""Hexagon-owned TIR intrinsic builders: the DMA queue, the scatter release and the HMX queue.

See :mod:`tvm_tirx.backend.hexagon.dma` for the semantics and event model of the DMA
queue.  ``scatter_release(addr)`` waits for the calling thread's outstanding HVX scatters
(``T.hvx.vscatter_*``) to VTCM, so later vector loads see their data.  ``hmx_push`` /
``hmx_push_masked`` / ``hmx_pop`` queue fp16 tile matmuls on the HMX unit; see
:mod:`tvm_tirx.backend.hexagon.hmx`.
"""

from __future__ import annotations

from tvm_tirx.ir import Op
from tvm_tirx.ir._expose_api import _make_op_api

dma_push = _make_op_api(Op.get("tirx.hexagon.dma_push"), __name__)
dma_pop = _make_op_api(Op.get("tirx.hexagon.dma_pop"), __name__)
dma_flush = _make_op_api(Op.get("tirx.hexagon.dma_flush"), __name__)
dma_wait = _make_op_api(Op.get("tirx.hexagon.dma_wait"), __name__)
scatter_release = _make_op_api(Op.get("tirx.hexagon.scatter_release"), __name__)
hmx_push = _make_op_api(Op.get("tirx.hexagon.hmx_push"), __name__)
hmx_push_masked = _make_op_api(Op.get("tirx.hexagon.hmx_push_masked"), __name__)
hmx_push_acc = _make_op_api(Op.get("tirx.hexagon.hmx_push_acc"), __name__)
hmx_push_acc_masked = _make_op_api(Op.get("tirx.hexagon.hmx_push_acc_masked"), __name__)
hmx_push_w8a8 = _make_op_api(Op.get("tirx.hexagon.hmx_push_w8a8"), __name__)
hmx_pop = _make_op_api(Op.get("tirx.hexagon.hmx_pop"), __name__)

__all__ = [
    "dma_flush",
    "dma_pop",
    "dma_push",
    "dma_wait",
    "hmx_pop",
    "hmx_push",
    "hmx_push_acc",
    "hmx_push_acc_masked",
    "hmx_push_masked",
    "hmx_push_w8a8",
    "scatter_release",
]
