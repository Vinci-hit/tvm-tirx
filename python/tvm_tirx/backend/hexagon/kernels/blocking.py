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
"""Cutting an operand into blocks that fit VTCM: the search and the block loop.

A kernel whose buffers grow with a tensor dimension keeps a block of it in
VTCM at a time and solves for the block size on the host, as llama.cpp's
``htp-kparams.cpp`` does: :func:`largest` / :func:`first_fit` find the
largest block that fits the budget, :func:`balanced` spreads the rows evenly
over the fewest blocks, and :func:`for_blocks` traces the block loop.
"""

import tvm_tirx.backend.hexagon.lite as hxl
from tvm_tirx.backend.hexagon.lite import idioms as hi


def first_fit(most: int, fits) -> int:
    """The largest ``x`` in ``most .. 1`` with ``fits(x)``, or 0."""
    for x in range(most, 0, -1):
        if fits(x):
            return x
    return 0


def largest(most: int, fits) -> int:
    """:func:`first_fit` for a ``fits`` that holds up to some ``x`` and not above it."""
    lo, hi_ = 0, most  # fits(lo) or lo == 0; nothing above hi_ is a candidate
    while lo < hi_:
        mid = (lo + hi_ + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi_ = mid - 1
    return lo


def balanced(total: int, most: int) -> int:
    """``total`` items in the fewest blocks of at most ``most``: the block size that
    spreads them evenly (llama.cpp's ``mc_tight``)."""
    blocks = -(-total // most)
    return -(-total // blocks)


def for_blocks(m, mb: int, block):
    """``block(row0, nrows, more)`` for ``m`` rows in blocks of ``mb``.

    For static ``m`` (``int``), the whole blocks are one run-time loop and a
    short last block is traced on its own with a static row count.  For a
    runtime ``m`` (``PrimExpr``), whole blocks still use static ``mb`` and a
    guarded tail block handles ``m % mb > 0`` at run time.
    """
    if isinstance(m, int):
        full, tail = divmod(m, mb)
        if full == 1:
            block(0, mb, bool(tail))
        elif full:
            with hxl.serial(full) as b:
                block(hi.let(b * mb, name="row0"), mb, True)
        if tail:
            block(full * mb, tail, False)
        return
    full = hi.let(m // mb, name="n_blocks")
    tail = hi.let(m % mb, name="tail")
    with hxl.serial(full) as b:
        block(hi.let(b * mb, name="row0"), mb, True)
    with hxl.if_(tail > 0):
        with hxl.then_():
            block(hi.let(full * mb, name="row0"), tail, False)
