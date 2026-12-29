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


def grouped_matmul_mlir(experts, reduction, columns, max_group_size=False):
    """With max_group_size, the hint is the last argument, an index."""
    return Template(
        """
#lhs = affine_map<(e, m, n, k) -> (m, k)>
#weights = affine_map<(e, m, n, k) -> (e, n, k)>
#offsets = affine_map<(e, m, n, k) -> (e)>
#result = affine_map<(e, m, n, k) -> (m, n)>
module {
  func.func @main(%tokens: tensor<?x${reduction}xf16>,
                  %weights: tensor<${experts}x${columns}x${reduction}xf16>,
                  %offsets: tensor<${experts}xi32>${hint_argument}) -> tensor<?x${columns}xf16> {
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
          ${hint} outs(%init : tensor<?x${columns}xf16>) -> tensor<?x${columns}xf16>
    return %output : tensor<?x${columns}xf16>
  }
}
"""
    ).substitute(
        experts=experts,
        reduction=reduction,
        columns=columns,
        hint_argument=", %max_group_size: index" if max_group_size else "",
        hint="max_group_size(%max_group_size)" if max_group_size else "",
    )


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
def test_grouped_matmul_accumulator_precision(run_e2e):
    tokens = np.ones((1, 192), dtype=np.float16)
    weights = np.zeros((1, 64, 192), dtype=np.float16)
    weights[:, :, [0, 64, 128]] = [2048, 1, -2048]
    offsets = np.array([1], dtype=np.int32)
    run_e2e(
        grouped_matmul_mlir(1, 192, 64),
        (tokens, weights, offsets),
        grouped_matmul_reference,
        rtol=0,
        atol=0,
    )


@pytest.mark.gpu
def test_grouped_matmul_max_group_size():
    """Pass the max_group_size hint as an index argument, i.e. a Python int.

    Rows of a group longer than the hint are not computed, so a smaller hint
    shows that the value reaches the kernel.
    """
    import graph_compiler

    counts = (1, 7, 17, 39)
    rng = np.random.default_rng(0)
    tokens = (rng.standard_normal((sum(counts), 128)) * 0.1).astype(np.float16)
    weights = (rng.standard_normal((len(counts), 256, 128)) * 0.1).astype(np.float16)
    offsets = np.cumsum(counts, dtype=np.int32)
    expected = grouped_matmul_reference(tokens, weights, offsets)
    module = graph_compiler.GpuModule(
        grouped_matmul_mlir(len(counts), 128, 256, max_group_size=True)
    )
    for hint in (max(counts), 16):
        output = np.full_like(expected, np.nan)
        module(tokens, weights, offsets, hint, output)
        computed = np.concatenate(
            [
                np.arange(end - count, end - count + min(count, hint))
                for end, count in zip(offsets, counts)
            ]
        )
        np.testing.assert_allclose(
            output[computed], expected[computed], rtol=1e-2, atol=1e-3
        )
        assert (len(computed) == len(output)) == (hint == max(counts))
        if len(computed) < len(output):
            assert not np.allclose(output, expected, rtol=1e-2, atol=1e-3)
