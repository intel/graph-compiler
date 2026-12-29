#!/usr/bin/env python3
################################################################################
# Copyright (C) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions
# and limitations under the License.
# SPDX-License-Identifier: Apache-2.0
################################################################################
"""Kernel benchmark of the quantized SwiGLU of a MoE layer.

out = silu(x @ Wgate^T) * (x @ Wup^T) per expert group (intel-sandbox/graph-compiler#132),
with the grouped matmuls, data and routings of grouped_mm.py:
  split    two grouped matmuls (up, then gate), then silu and mul
  stacked  one grouped matmul over [Wgate; Wup] (N = 1024), then silu and mul of its
           two halves

Usage, with the graph_compiler package on PYTHONPATH:
    python swiglu.py [--layout split stacked] [--routing uniform skewed] [--check]
"""

from string import Template

import numpy as np

from common import write_summary
from e2e.reference.grouped_matmul import swiglu_reference
from grouped_mm import (
    COLUMNS,
    GATE,
    UP,
    bench_moe,
    moe_mlir,
    projection,
    projection_body,
    routing_parser,
)

# %res = silu(%gate) * %up, f16.
SWIGLU = Template(
    """
    %silu_empty = tensor.empty(%rows) : tensor<?x${n}xf16>
    %silu = linalg.generic {indexing_maps = [#identity, #identity], iterator_types = ["parallel", "parallel"]}
        ins(%gate : tensor<?x${n}xf16>) outs(%silu_empty : tensor<?x${n}xf16>) {
    ^bb0(%in: f16, %unused: f16):
      %0 = arith.negf %in : f16
      %1 = math.exp %0 : f16
      %2 = arith.addf %1, %one : f16
      %3 = arith.divf %in, %2 : f16
      linalg.yield %3 : f16
    } -> tensor<?x${n}xf16>
    %res_empty = tensor.empty(%rows) : tensor<?x${n}xf16>
    %res = linalg.elementwise <mul> ins(%silu, %up : tensor<?x${n}xf16>, tensor<?x${n}xf16>)
        outs(%res_empty : tensor<?x${n}xf16>) -> tensor<?x${n}xf16>
"""
)

# %gate and %up: the halves of %stacked.
HALVES = Template(
    """
    %gate = tensor.extract_slice %stacked[0, 0] [%rows, ${n}] [1, 1] : tensor<?x${n2}xf16> to tensor<?x${n}xf16>
    %up = tensor.extract_slice %stacked[0, ${n}] [%rows, ${n}] [1, 1] : tensor<?x${n2}xf16> to tensor<?x${n}xf16>
"""
)


def swiglu_mlir(layout):
    swiglu = SWIGLU.substitute(n=COLUMNS)
    if layout == "split":
        # Up first, as in #132.
        body = projection_body("up", COLUMNS) + projection_body("gate", COLUMNS)
        return moe_mlir([("gate", COLUMNS), ("up", COLUMNS)], body + swiglu)
    if layout == "stacked":
        halves = HALVES.substitute(n=COLUMNS, n2=2 * COLUMNS)
        body = projection_body("stacked", 2 * COLUMNS) + halves + swiglu
        return moe_mlir([("stacked", 2 * COLUMNS)], body)
    raise ValueError(f"unknown layout {layout}")


def stacked_projection():
    """The gate and up projections concatenated along N."""
    return [
        np.concatenate(parts, axis=1) for parts in zip(projection(GATE), projection(UP))
    ]


def bench_swiglu(layout, routing, opts):
    if layout == "split":
        projections = [projection(GATE), projection(UP)]
    else:
        projections = [stacked_projection()]
    return bench_moe(
        f"swiglu-{layout}",
        swiglu_mlir(layout),
        projections,
        swiglu_reference,
        routing,
        opts,
    )


def bench_swiglu_split(routing, opts):
    return bench_swiglu("split", routing, opts)


def bench_swiglu_stacked(routing, opts):
    return bench_swiglu("stacked", routing, opts)


def main():
    p = routing_parser(__doc__)
    p.add_argument(
        "--layout",
        nargs="+",
        default=["split", "stacked"],
        choices=["split", "stacked"],
    )
    opts = p.parse_args()
    results = [
        bench_swiglu(layout, routing, opts)
        for layout in opts.layout
        for routing in opts.routing
    ]
    write_summary(opts, "swiglu", results)


if __name__ == "__main__":
    main()
