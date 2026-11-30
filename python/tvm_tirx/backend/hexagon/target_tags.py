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
"""Qualcomm Hexagon target tags.

A version tag, such as ``qcom/hexagon-v75``, names a Hexagon version with
typical values. A chip tag, such as ``qcom/sm8750``, names one chip, because
the VTCM size and the number of HVX units differ between chips of the same
version. Kernels size their tiles and threads from the target, as
``target.attrs["vtcm-capacity"]`` and ``target.attrs["num-cores"]``, and a
part that differs overrides them:
``Target({"tag": "qcom/sm8750", "vtcm-capacity": 4 * 2**20})``.
"""

from tvm_tirx.target import register_tag

_ONE_MB = 2**20

_HEXAGON_VERSIONS = {
    "v65": {"vtcm": _ONE_MB // 4, "mattr": ["+hvxv65", "+hvx-length128b"]},
    "v66": {"vtcm": _ONE_MB // 4, "mattr": ["+hvxv66", "+hvx-length128b"]},
    "v68": {
        "vtcm": 4 * _ONE_MB,
        "mattr": ["+hvxv68", "+hvx-length128b", "+hvx-qfloat", "-hvx-ieee-fp"],
        "llvm-options": ["-force-hvx-float"],
    },
    "v69": {
        "vtcm": 8 * _ONE_MB,
        "mattr": ["+hvxv69", "+hvx-length128b", "+hvx-qfloat", "-hvx-ieee-fp"],
    },
    "v73": {
        "vtcm": 8 * _ONE_MB,
        "mattr": ["+hvxv73", "+hvx-length128b", "+hvx-qfloat", "-hvx-ieee-fp"],
    },
    "v75": {
        "vtcm": 8 * _ONE_MB,
        "mattr": ["+hvxv75", "+hvx-length128b", "+hvx-qfloat", "-hvx-ieee-fp"],
    },
}

#: Chips, by part number. ``hvx`` is the number of HVX units, which the target
#: calls ``num-cores``. On the device, llama.cpp reads the same two values with
#: qurt_hvx_get_units() and HAP_compute_res_query_VTCM().
_CHIPS = {
    # Snapdragon 8 Elite: Hexagon v79 with 6 HVX units, 1 HMX and 8 MiB of VTCM.
    # IEEE half and single float are on next to qfloat, because HVX code for
    # this chip uses both, as llama.cpp does.
    "sm8750": {
        "version": "v79",
        "vtcm": 8 * _ONE_MB,
        "hvx": 6,
        "mattr": ["+hvxv79", "+hvx-length128b", "+hvx-qfloat", "+hvx-ieee-fp"],
    },
}

for _ver, _info in _HEXAGON_VERSIONS.items():
    _config = {
        "kind": "hexagon",
        "mtriple": "hexagon",
        "mcpu": "hexagon" + _ver,
        "mattr": _info["mattr"],
        "num-cores": 4,
        "vtcm-capacity": _info["vtcm"],
    }
    if "llvm-options" in _info:
        _config["llvm-options"] = _info["llvm-options"]
    register_tag("qcom/hexagon-" + _ver, _config)

for _chip, _info in _CHIPS.items():
    register_tag(
        "qcom/" + _chip,
        {
            "kind": "hexagon",
            "mtriple": "hexagon",
            "mcpu": "hexagon" + _info["version"],
            "mattr": _info["mattr"],
            "num-cores": _info["hvx"],
            "vtcm-capacity": _info["vtcm"],
        },
    )
