from string import Template

import numpy as np
import pytest

from e2e.reference.grouped_matmul import grouped_matmul_reference


def grouped_matmul_mlir(experts, reduction, columns):
    return Template(
        """
#lhs = affine_map<(e, m, n, k) -> (m, k)>
#weights = affine_map<(e, m, n, k) -> (e, n, k)>
#offsets = affine_map<(e, m, n, k) -> (e)>
#result = affine_map<(e, m, n, k) -> (m, n)>
module {
  func.func @main(%tokens: tensor<?x${reduction}xf16>,
                  %weights: tensor<${experts}x${columns}x${reduction}xf16>,
                  %offsets: tensor<${experts}xi32>) -> tensor<?x${columns}xf16> {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.000000e+00 : f16
    %rows = tensor.dim %tokens, %c0 : tensor<?x${reduction}xf16>
    %empty = tensor.empty(%rows) : tensor<?x${columns}xf16>
    %init = linalg.fill ins(%zero : f16) outs(%empty : tensor<?x${columns}xf16>)
        -> tensor<?x${columns}xf16>
    %output = linalgx.grouped_matmul <{
        indexing_maps = [#lhs, #weights, #offsets, #result]
      }> ins(%tokens, %weights, %offsets : tensor<?x${reduction}xf16>,
              tensor<${experts}x${columns}x${reduction}xf16>, tensor<${experts}xi32>)
          outs(%init : tensor<?x${columns}xf16>) -> tensor<?x${columns}xf16>
    return %output : tensor<?x${columns}xf16>
  }
}
"""
    ).substitute(experts=experts, reduction=reduction, columns=columns)


@pytest.mark.gpu
@pytest.mark.parametrize("reduction,columns", [(128, 256), (256, 128)])
@pytest.mark.parametrize(
    "counts",
    [(8, 8, 8, 8), (1, 7, 17, 39), (8, 0, 8, 0), (0, 16, 0, 16), (4, 4, 0, 0)],
    ids=["balanced", "uneven", "empty-middle-last", "empty-first", "empty-tail"],
)
def test_grouped_matmul(run_e2e, counts, reduction, columns):
    rng = np.random.default_rng(0)
    tokens = (rng.standard_normal((sum(counts), reduction)) * 0.1).astype(np.float16)
    weights = (rng.standard_normal((len(counts), columns, reduction)) * 0.1).astype(
        np.float16
    )
    offsets = np.cumsum(counts, dtype=np.int32)
    run_e2e(
        grouped_matmul_mlir(len(counts), reduction, columns),
        (tokens, weights, offsets),
        grouped_matmul_reference,
        rtol=1e-2,
        atol=1e-3,
    )


@pytest.mark.gpu
def test_grouped_matmul_f32_accumulation(run_e2e):
    # Each row sums 2048 + 1 + 1 - 2048 = 2, with the terms in different K
    # tiles. An f16 accumulator rounds 2048 + 1 back to 2048 (the f16 spacing
    # at 2048 is 2), so it would end up with 0 instead.
    counts = (3, 0, 5)
    reduction, columns = 256, 128
    tokens = np.ones((sum(counts), reduction), dtype=np.float16)
    weights = np.zeros((len(counts), columns, reduction), dtype=np.float16)
    weights[:, :, [0, 64, 128, 192]] = [2048, 1, 1, -2048]
    offsets = np.cumsum(counts, dtype=np.int32)
    (output,) = run_e2e(
        grouped_matmul_mlir(len(counts), reduction, columns),
        (tokens, weights, offsets),
        grouped_matmul_reference,
        rtol=0,
        atol=0,
    )
    assert np.all(output == 2)


@pytest.mark.gpu
def test_grouped_matmul_large_reduction(run_e2e):
    # Positive inputs, so the partial sums only grow: with an f16 accumulator
    # the rounding error of every K step adds up to several f16 ulps. With an
    # f32 accumulator the result only differs from the reference by the final
    # rounding to f16.
    counts = (16, 33, 0, 47)
    reduction, columns = 4096, 256
    rng = np.random.default_rng(0)
    tokens = rng.uniform(0, 1, (sum(counts), reduction)).astype(np.float16)
    weights = rng.uniform(0, 1, (len(counts), columns, reduction)).astype(np.float16)
    offsets = np.cumsum(counts, dtype=np.int32)
    run_e2e(
        grouped_matmul_mlir(len(counts), reduction, columns),
        (tokens, weights, offsets),
        grouped_matmul_reference,
        rtol=2e-3,
        atol=0,
    )
