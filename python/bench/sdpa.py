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
"""Kernel benchmark of the SDPA of the SD3.5 transformer.

linalgx.attention, offloaded by the OpenVINO GPU plugin to GC: f16, dynamic batch
and sequence, softmax(Q K^T / sqrt(d)) V. Shapes, batch x heads x sequence x head size:
  sd35-512  2x24x1178x64  (512x512 image: 1024 image + 154 text tokens)
  sd35-896  1x24x3344x64  (896x896 image, 208 text tokens: 3136 + 208)
  BxHxSxD   any other shape, e.g. 1x24x4096x64

Usage, with the graph_compiler package on PYTHONPATH:
    python sdpa.py [--shape sd35-512 sd35-896] [--check]
"""

import argparse
import re
from string import Template

import numpy as np

from common import bench, parser, write_summary
from e2e.reference.sdpa import sdpa_reference

SHAPES = {
    "sd35-512": (2, 24, 1178, 64),
    "sd35-896": (1, 24, 3344, 64),
}

SDPA = Template(
    """
module @fragment_name {
  func.func @entry(%q_buf: memref<?x${heads}x?x${dim}xf16>, %k_buf: memref<?x${heads}x?x${dim}xf16>,
                   %v_buf: memref<?x${heads}x?x${dim}xf16>, %out_buf: memref<?x${heads}x?x${dim}xf16>) {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %q = bufferization.to_tensor %q_buf restrict writable : memref<?x${heads}x?x${dim}xf16> to tensor<?x${heads}x?x${dim}xf16>
    %k = bufferization.to_tensor %k_buf restrict writable : memref<?x${heads}x?x${dim}xf16> to tensor<?x${heads}x?x${dim}xf16>
    %v = bufferization.to_tensor %v_buf restrict writable : memref<?x${heads}x?x${dim}xf16> to tensor<?x${heads}x?x${dim}xf16>
    %batch = tensor.dim %q, %c0 : tensor<?x${heads}x?x${dim}xf16>
    %seq = tensor.dim %q, %c2 : tensor<?x${heads}x?x${dim}xf16>
    %scale = arith.constant ${scale} : f16
    %zero = arith.constant 0.000000e+00 : f16
    %empty = tensor.empty(%batch, %seq) : tensor<?x${heads}x?x${dim}xf16>
    %init = linalg.fill ins(%zero : f16) outs(%empty : tensor<?x${heads}x?x${dim}xf16>) -> tensor<?x${heads}x?x${dim}xf16>
    %res = linalgx.attention <indexing_maps = [
        affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3)>,
        affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d3)>,
        affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4, d5)>,
        affine_map<(d0, d1, d2, d3, d4, d5) -> ()>,
        affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d5)>]>
        ins(%q, %k, %v, %scale : tensor<?x${heads}x?x${dim}xf16>, tensor<?x${heads}x?x${dim}xf16>, tensor<?x${heads}x?x${dim}xf16>, f16)
        outs(%init : tensor<?x${heads}x?x${dim}xf16>) -> tensor<?x${heads}x?x${dim}xf16>
    bufferization.materialize_in_destination %res in restrict writable %out_buf
        : (tensor<?x${heads}x?x${dim}xf16>, memref<?x${heads}x?x${dim}xf16>) -> ()
    return
  }
}
"""
)


def parse_shape(name):
    if name in SHAPES:
        return SHAPES[name]
    if re.fullmatch(r"\d+x\d+x\d+x\d+", name):
        return tuple(int(d) for d in name.split("x"))
    raise ValueError(f"unknown shape {name}, expected one of {list(SHAPES)} or BxHxSxD")


def sdpa_mlir(heads, dim, scale):
    return SDPA.substitute(heads=heads, dim=dim, scale=f"{scale:e}")


def bench_sdpa(shape, opts):
    batch, heads, seq, dim = parse_shape(shape)
    scale = 1 / np.sqrt(dim)
    rng = np.random.default_rng(0)
    q, k, v = (
        rng.uniform(-1, 1, (batch, heads, seq, dim)).astype(np.float16)
        for _ in range(3)
    )
    output = np.full(q.shape, np.nan, np.float16)
    return bench(
        f"sdpa/{shape}",
        sdpa_mlir(heads, dim, scale),
        [q, k, v],
        [output],
        lambda q, k, v: sdpa_reference(q, k, v, scale),
        opts,
        rtol=1e-2,
        atol=5e-3,
    )


def shape_arg(name):
    try:
        parse_shape(name)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e
    return name


def main():
    p = parser(__doc__)
    p.add_argument(
        "--shape",
        nargs="+",
        type=shape_arg,
        default=list(SHAPES),
        help=f"{', '.join(SHAPES)} or BxHxSxD (default: all named)",
    )
    opts = p.parse_args()
    results = [bench_sdpa(shape, opts) for shape in opts.shape]
    write_summary(opts, "sdpa", results)


if __name__ == "__main__":
    main()
