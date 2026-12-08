from string import Template

import numpy as np
import pytest

from e2e.reference.grouped_matmul import grouped_matmul_reference
from e2e.runner import TensorInput


def test_tensor_input_layout():
    values = np.arange(16, dtype=np.uint8).reshape(2, 4, 2)
    packed, strides = TensorInput(values, 4, (0, 2, 1)).storage()
    assert strides == (8, 1, 4)
    np.testing.assert_array_equal(
        packed, [0x20, 0x64, 0x31, 0x75, 0xA8, 0xEC, 0xB9, 0xFD]
    )
    scales, strides = TensorInput(values.astype(np.float16), 16, (0, 2, 1)).storage()
    assert strides == (8, 1, 4)
    np.testing.assert_array_equal(scales, values.transpose(0, 2, 1))
    values = np.array([3, 10, 5], dtype=np.uint8)
    odd, strides = TensorInput(values, 4).storage()
    np.testing.assert_array_equal(odd, [0xA3, 0x05])
    np.testing.assert_array_equal(values, [3, 10, 5])
    assert strides == (1,)
    readonly = scales.copy()
    readonly.setflags(write=False)
    storage, _ = TensorInput(readonly, 16).storage()
    assert storage.flags.writeable
    np.testing.assert_array_equal(storage, readonly)


@pytest.mark.parametrize(
    "values,bits,order",
    [
        (np.array([16], dtype=np.uint8), 4, None),
        (np.array([-1], dtype=np.int8), 4, None),
        (np.ones((2, 2), dtype=np.float16), 16, (0, 0)),
        (np.ones(2, dtype=np.float16), 8, None),
    ],
)
def test_tensor_input_validation(values, bits, order):
    with pytest.raises(ValueError):
        TensorInput(values, bits, order)


@pytest.mark.gpu
def test_explicit_usm_layout():
    import graph_compiler

    values = np.arange(16, dtype=np.uint8).reshape(2, 4, 2)
    tensor = TensorInput(values, 4, (0, 2, 1))
    expected, strides = tensor.storage()
    actual = np.zeros_like(expected)
    tensor.to_usm(graph_compiler).to(actual)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "shape,strides,bits",
    [
        ([2, 4], [4], 4),
        ([-1], [1], 4),
        ([16], [-1], 4),
        ([2], [1], 4),
        ([16], [1], 0),
        ([16], [1], 16),
        ([2**62], [8], 4),
    ],
)
def test_explicit_usm_invalid_layout(shape, strides, bits):
    import graph_compiler

    with pytest.raises(ValueError):
        graph_compiler.Usm(np.zeros(8, dtype=np.uint8), shape, strides, bits)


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
