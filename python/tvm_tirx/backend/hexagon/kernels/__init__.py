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
"""ggml-hexagon operators rewritten in hexagon-lite (:mod:`tvm_tirx.backend.hexagon.lite`).

Each module has ``make_kernel(...)`` (returns an ``hxl.Kernel``), a numpy
reference (``reference(**inputs)``, or ``reference(options)`` that returns one
for a kernel made with options) and ``inputs(...)``, so
``kernel.check(inputs(...), reference)`` runs the correctness harness on it.
"""
