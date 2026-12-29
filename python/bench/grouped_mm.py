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
"""Kernel benchmark of a grouped matmul with u4-dequantized weights.

The MoE projection of Qwen3.5-35B-A3B (intel-sandbox/graph-compiler#92): T = 4096
rows (512 tokens, top-8), E = 256 experts, N = 512, K = 2048, u4 weights with an
f16 scale and a u4 zero point per 64 along K, the input data of the #92 kernels.
The max_group_size hint is the largest group of the routing.

Routings, rows per expert:
  uniform    16 each
  skewed     top-8 experts of N(0, 1) logits + an N(0, 0.5) bias per expert,
             512 tokens, seed 95: median 11, max 127, 14 empty experts
  dirichlet  Dirichlet(0.3), seed 92 (the skewed routing of #92): median 4,
             max 335, 60 empty experts
  sigma<s>   as skewed with an N(0, s) bias, e.g. sigma0 or sigma1

Usage, with the graph_compiler package on PYTHONPATH:
    python grouped_mm.py [--routing uniform skewed] [--check] [--iters 500 --warmup 500]
"""

import argparse
import functools
import re
from string import Template

import numpy as np

from common import TensorInput, bench, parser, write_summary
from e2e.reference.grouped_matmul import quantized_grouped_matmul_reference

TOKENS, EXPERTS, TOP_K = 512, 256, 8
ROWS = TOKENS * TOP_K
COLUMNS, REDUCTION, GROUP = 512, 2048, 64
GROUPS = REDUCTION // GROUP

# The skewed routing of #92: cumulative row offsets of Dirichlet(0.3), seed 92.
DIRICHLET = [
    2, 2, 2, 2, 7, 11, 12, 17, 44, 51, 52, 101, 109, 109, 109, 202, 202, 202, 202,
    203, 203, 206, 209, 211, 229, 243, 250, 250, 251, 255, 307, 328, 401, 401, 409,
    417, 508, 508, 514, 545, 578, 580, 582, 654, 654, 655, 669, 670, 676, 678, 678,
    680, 680, 695, 724, 767, 769, 772, 827, 897, 898, 902, 907, 907, 909, 916, 996,
    1030, 1033, 1048, 1076, 1081, 1081, 1083, 1093, 1122, 1124, 1127, 1150, 1160,
    1165, 1193, 1194, 1211, 1288, 1318, 1328, 1328, 1328, 1328, 1331, 1384, 1386,
    1414, 1429, 1435, 1435, 1438, 1484, 1484, 1488, 1513, 1514, 1534, 1534, 1604,
    1604, 1607, 1607, 1942, 1955, 1956, 1980, 1981, 1981, 1984, 1984, 2010, 2011,
    2014, 2017, 2159, 2159, 2160, 2187, 2220, 2223, 2224, 2319, 2319, 2321, 2321,
    2350, 2352, 2372, 2378, 2409, 2409, 2410, 2414, 2434, 2435, 2435, 2435, 2435,
    2437, 2464, 2474, 2474, 2478, 2544, 2552, 2562, 2563, 2563, 2600, 2606, 2606,
    2683, 2755, 2759, 2762, 2762, 2764, 2764, 2765, 2784, 2903, 2903, 2909, 2913,
    2913, 2915, 2915, 2921, 2971, 3071, 3076, 3077, 3082, 3090, 3096, 3108, 3114,
    3114, 3114, 3161, 3166, 3167, 3173, 3175, 3179, 3194, 3209, 3209, 3249, 3299,
    3302, 3302, 3343, 3347, 3347, 3347, 3349, 3467, 3475, 3490, 3493, 3539, 3540,
    3554, 3561, 3562, 3563, 3566, 3568, 3602, 3602, 3602, 3603, 3631, 3631, 3632,
    3637, 3656, 3656, 3656, 3656, 3701, 3717, 3725, 3772, 3774, 3779, 3784, 3784,
    3805, 3805, 3817, 3831, 3831, 3831, 3837, 3839, 3840, 3867, 3940, 4037, 4051,
    4052, 4052, 4052, 4066, 4072, 4073, 4096,
]  # fmt: skip


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def biased_top_k(sigma, tokens=TOKENS, seed=95):
    """Rows per expert: each token picks its top-k distinct experts of the logits
    z[t, e] + b[e], z ~ N(0, 1) (vLLM's benchmark_moe.py routing) and b ~ N(0, sigma)
    a fixed popularity of each expert. sigma = 0.5, seed 95 is `skewed`."""
    rng = np.random.default_rng(seed)
    logits = rng.standard_normal((tokens, EXPERTS)) + rng.normal(0.0, sigma, EXPERTS)
    experts = np.argpartition(-logits, TOP_K - 1, axis=1)[:, :TOP_K]
    return np.bincount(experts.ravel(), minlength=EXPERTS)


def routing_offsets(routing):
    """The cumulative end row of each expert, int32."""
    if routing == "uniform":
        counts = np.full(EXPERTS, ROWS // EXPERTS)
    elif routing == "skewed":
        counts = biased_top_k(0.5)
    elif routing == "dirichlet":
        return np.array(DIRICHLET, np.int32)
    elif match := re.fullmatch(r"sigma([0-9.]+)", routing):
        counts = biased_top_k(float(match.group(1)))
    else:
        raise ValueError(f"unknown routing {routing}")
    return np.cumsum(counts).astype(np.int32)


def max_group_size(offsets):
    return int(np.diff(offsets, prepend=0).max())


# ---------------------------------------------------------------------------
# Inputs: the generator of the #92 kernels, a multiplicative hash
# h(i, salt) = ((i + salt) * 2654435761) mod 2^32 of the flat element index i.
# ---------------------------------------------------------------------------


def _hash(i, salt):
    return ((i + np.uint64(salt)) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)


def _u4(count, salt, chunk=1 << 24):
    """`count` u4 values (h(i, salt) >> 20) & 15."""
    out = np.empty(count, np.uint8)
    for start in range(0, count, chunk):
        i = np.arange(start, min(start + chunk, count), dtype=np.uint64)
        out[start : start + len(i)] = (_hash(i, salt) >> np.uint64(20)) & np.uint64(15)
    return out


@functools.lru_cache(maxsize=None)
def tokens():
    """x [T, K], f16 in [-1, 1]."""
    i = np.arange(ROWS * REDUCTION, dtype=np.uint64)
    values = ((_hash(i, 1) >> np.uint64(12)) % np.uint64(2001)).astype(np.float32)
    return ((values - 1000.0) / 1000.0).astype(np.float16).reshape(ROWS, REDUCTION)


# The salts of (weights, zero points, scales): the gate (and the single grouped
# matmul) use those of #92, up the next ones.
GATE, UP = (2, 3, 4), (5, 6, 7)


@functools.lru_cache(maxsize=None)
def projection(salts):
    """(scales [E, N, G] f16, zero points [E, N, G] u4, weights [E, N, K] u4), the
    u4 values in uint8. The scales and zero points are generated, and stored, as
    [E, G, N]."""
    s_weights, s_zeros, s_scales = salts
    weights = _u4(EXPERTS * COLUMNS * REDUCTION, s_weights)
    zeros = _u4(EXPERTS * GROUPS * COLUMNS, s_zeros)
    i = np.arange(EXPERTS * GROUPS * COLUMNS, dtype=np.uint64)
    scales = 0.002 + ((_hash(i, s_scales) >> np.uint64(16)) % np.uint64(8)) * 0.001
    by_group = (EXPERTS, GROUPS, COLUMNS)
    return (
        scales.astype(np.float16).reshape(by_group).transpose(0, 2, 1),
        zeros.reshape(by_group).transpose(0, 2, 1),
        weights.reshape(EXPERTS, COLUMNS, REDUCTION),
    )


def projection_inputs(scales, zeros, weights):
    """The kernel inputs of a projection: u4 packed two per byte, the scales and
    zero points stored as [E, G, N]."""
    return (
        TensorInput(scales, 16, (0, 2, 1)),
        TensorInput(zeros, 4, (0, 2, 1)),
        TensorInput(weights, 4),
    )


# ---------------------------------------------------------------------------
# MLIR
# ---------------------------------------------------------------------------

# Entry: offsets, x, the projections (scales, zero points, weights each), the
# output, max_group_size. ${tensors} are the tensors of the projection buffers,
# in the order of the arguments; ${body} defines %res.
MOE = Template(
    """
#weights = affine_map<(e, n, k) -> (e, n, k)>
#groups = affine_map<(e, n, k) -> (e, n, k floordiv ${group})>
#lhs = affine_map<(e, m, n, k) -> (m, k)>
#rhs = affine_map<(e, m, n, k) -> (e, n, k)>
#expert = affine_map<(e, m, n, k) -> (e)>
#result = affine_map<(e, m, n, k) -> (m, n)>
#identity = affine_map<(m, n) -> (m, n)>
module @fragment_name {
  func.func @entry(%offsets_buf: memref<${experts}xi32>, %x_buf: memref<?x${k}xf16>,
                   ${args},
                   %out_buf: memref<?x${out}xf16>, %max_group_size: index) {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.000000e+00 : f16
    %one = arith.constant 1.000000e+00 : f16
    %offsets = bufferization.to_tensor %offsets_buf restrict writable : memref<${experts}xi32> to tensor<${experts}xi32>
    %x = bufferization.to_tensor %x_buf restrict writable : memref<?x${k}xf16> to tensor<?x${k}xf16>
    %rows = tensor.dim %x, %c0 : tensor<?x${k}xf16>
${tensors}
${body}
    bufferization.materialize_in_destination %res in restrict writable %out_buf
        : (tensor<?x${out}xf16>, memref<?x${out}xf16>) -> ()
    return
  }
}
"""
)

PROJECTION_ARGS = Template(
    "%${p}_s_buf: memref<${experts}x${n}x${groups}xf16, strided<[${stride}, 1, ${n}]>>, "
    "%${p}_z_buf: memref<${experts}x${n}x${groups}xi4, strided<[${stride}, 1, ${n}]>>, "
    "%${p}_q_buf: memref<${experts}x${n}x${k}xi4>"
)

PROJECTION_TENSORS = Template(
    """
    %${p}_s = bufferization.to_tensor %${p}_s_buf restrict writable
        : memref<${experts}x${n}x${groups}xf16, strided<[${stride}, 1, ${n}]>> to tensor<${experts}x${n}x${groups}xf16>
    %${p}_z = bufferization.to_tensor %${p}_z_buf restrict writable
        : memref<${experts}x${n}x${groups}xi4, strided<[${stride}, 1, ${n}]>> to tensor<${experts}x${n}x${groups}xi4>
    %${p}_q = bufferization.to_tensor %${p}_q_buf restrict writable
        : memref<${experts}x${n}x${k}xi4> to tensor<${experts}x${n}x${k}xi4>"""
)

# %${p} = x @ ((q - z) * s)^T per expert group, f16.
PROJECTION = Template(
    """
    %${p}_w_empty = tensor.empty() : tensor<${experts}x${n}x${k}xf16>
    %${p}_w = linalg.generic {indexing_maps = [#weights, #groups, #groups, #weights],
                              iterator_types = ["parallel", "parallel", "parallel"]}
        ins(%${p}_q, %${p}_s, %${p}_z : tensor<${experts}x${n}x${k}xi4>, tensor<${experts}x${n}x${groups}xf16>, tensor<${experts}x${n}x${groups}xi4>)
        outs(%${p}_w_empty : tensor<${experts}x${n}x${k}xf16>) {
    ^bb0(%q: i4, %s: f16, %z: i4, %unused: f16):
      %0 = arith.extui %q : i4 to i32
      %1 = arith.extui %z : i4 to i32
      %2 = arith.subi %0, %1 : i32
      %3 = arith.sitofp %2 : i32 to f16
      %4 = arith.mulf %3, %s : f16
      linalg.yield %4 : f16
    } -> tensor<${experts}x${n}x${k}xf16>
    %${p}_empty = tensor.empty(%rows) : tensor<?x${n}xf16>
    %${p}_init = linalg.fill ins(%zero : f16) outs(%${p}_empty : tensor<?x${n}xf16>) -> tensor<?x${n}xf16>
    %${p} = linalgx.grouped_matmul <{indexing_maps = [#lhs, #rhs, #expert, #result]}>
        ins(%x, %${p}_w, %offsets : tensor<?x${k}xf16>, tensor<${experts}x${n}x${k}xf16>, tensor<${experts}xi32>)
        max_group_size(%max_group_size) outs(%${p}_init : tensor<?x${n}xf16>) -> tensor<?x${n}xf16>
"""
)


def _dims(n):
    return dict(experts=EXPERTS, n=n, k=REDUCTION, groups=GROUPS, stride=n * GROUPS)


def projection_body(name, columns):
    return PROJECTION.substitute(p=name, **_dims(columns))


def moe_mlir(projections, body):
    """A MoE fragment with the (name, columns) `projections` as arguments; `body`
    defines %res."""
    args = [PROJECTION_ARGS.substitute(p=p, **_dims(n)) for p, n in projections]
    tensors = [PROJECTION_TENSORS.substitute(p=p, **_dims(n)) for p, n in projections]
    return MOE.substitute(
        group=GROUP,
        experts=EXPERTS,
        k=REDUCTION,
        out=COLUMNS,
        args=",\n                   ".join(args),
        tensors="".join(tensors),
        body=body,
    )


def grouped_mm_mlir():
    return moe_mlir([("res", COLUMNS)], projection_body("res", COLUMNS))


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


def bench_moe(name, mlir, projections, reference, routing, opts):
    """Benchmark a MoE fragment of `moe_mlir` on (scales, zero points, weights)
    `projections`."""
    offsets = routing_offsets(routing)
    inputs = [offsets, tokens()]
    for scales, zeros, weights in projections:
        inputs += projection_inputs(scales, zeros, weights)
    output = np.full((ROWS, COLUMNS), np.nan, np.float16)
    return bench(
        f"{name}/{routing}",
        mlir,
        inputs,
        [output],
        reference,
        opts,
        scalars=[max_group_size(offsets)],
        rtol=1e-2,
        atol=1e-3,
    )


def bench_grouped_mm(routing, opts):
    return bench_moe(
        "grouped_mm",
        grouped_mm_mlir(),
        [projection(GATE)],
        quantized_grouped_matmul_reference,
        routing,
        opts,
    )


def routing_arg(name):
    try:
        routing_offsets(name)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e
    return name


def routing_parser(description):
    p = parser(description)
    p.add_argument(
        "--routing",
        nargs="+",
        type=routing_arg,
        default=["uniform", "skewed"],
        help="uniform, skewed, dirichlet or sigma<s> (default: uniform skewed)",
    )
    return p


def main():
    opts = routing_parser(__doc__).parse_args()
    results = [bench_grouped_mm(routing, opts) for routing in opts.routing]
    write_summary(opts, "grouped_mm", results)


if __name__ == "__main__":
    main()
