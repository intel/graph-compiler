"""Exercise unsigned INT4 g64 dequantization and SwiGLU on the GPU.

The split graph computes up before gate, with input conversions before
dequantization and branch-local fill constants to exercise allocation reuse.
The stacked graph computes both projections in one grouped matmul and exercises
kernel dependencies through tensor slices before activation.

Both forms cover balanced, uneven, and empty expert distributions on compact
shapes, plus balanced and empty/uneven cases with 256 experts, K=2048, and N=512.
Run the high-memory cases serially: packed weights alone take several hundred
MB. The CPU reference dequantizes one nonempty expert at a time to limit peak
memory use.

The reference dequantizes in FP16, computes each K16 product in FP64, and rounds
the accumulator to FP16 after each MMA step before FP16 SiLU and multiplication.
FP64 avoids an intermediate FP32 rounding onto an FP16 tie. The comparisons use
rtol=1e-2 and atol=1e-3 and do not cover signed INT4, g32, or per-channel groups.
"""

from string import Template

import numpy as np
import pytest

from e2e.reference.grouped_matmul import (
    dequantize_weights,
    grouped_matmul_reference,
    swiglu_reference,
)
from e2e.runner import TensorInput


def swiglu_mlir(experts, reduction, columns, layout):
    channels = columns * 2 if layout == "stacked" else columns
    dimensions = dict(
        experts=experts,
        reduction=reduction,
        channels=channels,
        groups=reduction // 64,
        metadata_stride=channels * (reduction // 64),
    )
    arguments = []
    conversions = []
    operations = []
    branches = ("stacked",) if layout == "stacked" else ("gate", "up")
    for branch in branches:
        arguments.append(
            Template(
                """
        %${branch}_scales: memref<${experts}x${channels}x${groups}xf16, strided<[${metadata_stride}, 1, ${channels}]>>,
        %${branch}_zeros: memref<${experts}x${channels}x${groups}xi4, strided<[${metadata_stride}, 1, ${channels}]>>,
        %${branch}_weights: memref<${experts}x${channels}x${reduction}xi4>"""
            ).substitute(branch=branch, **dimensions)
        )
        conversions.append(
            Template(
                """
    %${branch}_scale = bufferization.to_tensor %${branch}_scales restrict writable
        : memref<${experts}x${channels}x${groups}xf16, strided<[${metadata_stride}, 1, ${channels}]>> to tensor<${experts}x${channels}x${groups}xf16>
    %${branch}_zero = bufferization.to_tensor %${branch}_zeros restrict writable
        : memref<${experts}x${channels}x${groups}xi4, strided<[${metadata_stride}, 1, ${channels}]>> to tensor<${experts}x${channels}x${groups}xi4>
    %${branch}_weight = bufferization.to_tensor %${branch}_weights restrict writable
        : memref<${experts}x${channels}x${reduction}xi4> to tensor<${experts}x${channels}x${reduction}xi4>
"""
            ).substitute(branch=branch, **dimensions)
        )
        operations.append(
            Template(
                """
    %${branch}_empty = tensor.empty() : tensor<${experts}x${channels}x${reduction}xf16>
    %${branch}_dequant = linalg.generic {
        indexing_maps = [#identity, #metadata, #metadata, #identity],
        iterator_types = ["parallel", "parallel", "parallel"]}
        ins(%${branch}_weight, %${branch}_scale, %${branch}_zero
          : tensor<${experts}x${channels}x${reduction}xi4>, tensor<${experts}x${channels}x${groups}xf16>, tensor<${experts}x${channels}x${groups}xi4>)
        outs(%${branch}_empty : tensor<${experts}x${channels}x${reduction}xf16>) {
      ^bb0(%quantized: i4, %scale: f16, %zero_point: i4, %unused: f16):
        %weight_int = arith.extui %quantized : i4 to i32
        %zero_int = arith.extui %zero_point : i4 to i32
        %difference = arith.subi %weight_int, %zero_int : i32
        %floating = arith.sitofp %difference : i32 to f16
        %scaled = arith.mulf %floating, %scale : f16
        linalg.yield %scaled : f16
    } -> tensor<${experts}x${channels}x${reduction}xf16>
    %${branch}_output = tensor.empty(%rows) : tensor<?x${channels}xf16>
    %${branch}_fill_value = arith.constant 0.0 : f16
    %${branch}_init = linalg.fill ins(%${branch}_fill_value : f16) outs(%${branch}_output : tensor<?x${channels}xf16>) -> tensor<?x${channels}xf16>
    %${branch}_result = linalgx.grouped_matmul <indexing_maps = [#lhs, #rhs, #expert, #result]>
        ins(%tokens_tensor, %${branch}_dequant, %offsets_tensor
          : tensor<?x${reduction}xf16>, tensor<${experts}x${channels}x${reduction}xf16>, tensor<${experts}xi32>)
        outs(%${branch}_init : tensor<?x${channels}xf16>) -> tensor<?x${channels}xf16>
"""
            ).substitute(branch=branch, **dimensions)
        )
    if layout == "split":
        operations.reverse()
    if layout == "stacked":
        operations.append(
            Template(
                """
    %gate_result = tensor.extract_slice %stacked_result[0, 0] [%rows, ${columns}] [1, 1]
        : tensor<?x${channels}xf16> to tensor<?x${columns}xf16>
    %up_result = tensor.extract_slice %stacked_result[0, ${columns}] [%rows, ${columns}] [1, 1]
        : tensor<?x${channels}xf16> to tensor<?x${columns}xf16>
"""
            ).substitute(columns=columns, channels=channels)
        )
    return Template(
        """
#identity = affine_map<(e, n, k) -> (e, n, k)>
#metadata = affine_map<(e, n, k) -> (e, n, k floordiv 64)>
#lhs = affine_map<(e, m, n, k) -> (m, k)>
#rhs = affine_map<(e, m, n, k) -> (e, n, k)>
#expert = affine_map<(e, m, n, k) -> (e)>
#result = affine_map<(e, m, n, k) -> (m, n)>
#elementwise = affine_map<(m, n) -> (m, n)>
module {
  func.func @entry(%offsets: memref<${experts}xi32>, %tokens: memref<?x${reduction}xf16>,
      ${arguments}, %output: memref<?x${columns}xf16>) {
    %offsets_tensor = bufferization.to_tensor %offsets restrict writable : memref<${experts}xi32> to tensor<${experts}xi32>
    %tokens_tensor = bufferization.to_tensor %tokens restrict writable : memref<?x${reduction}xf16> to tensor<?x${reduction}xf16>
    %index_zero = arith.constant 0 : index
    %rows = tensor.dim %tokens_tensor, %index_zero : tensor<?x${reduction}xf16>
    ${conversions}
    ${operations}
    %activation_empty = tensor.empty(%rows) : tensor<?x${columns}xf16>
    %activation = linalg.generic {indexing_maps = [#elementwise, #elementwise], iterator_types = ["parallel", "parallel"]}
        ins(%gate_result : tensor<?x${columns}xf16>) outs(%activation_empty : tensor<?x${columns}xf16>) {
      ^bb0(%value: f16, %unused: f16):
        %negative = arith.negf %value : f16
        %exponential = math.exp %negative : f16
        %one = arith.constant 1.0 : f16
        %denominator = arith.addf %exponential, %one : f16
        %activated = arith.divf %value, %denominator : f16
        linalg.yield %activated : f16
    } -> tensor<?x${columns}xf16>
    %result_empty = tensor.empty(%rows) : tensor<?x${columns}xf16>
    %result = linalg.elementwise <mul> ins(%activation, %up_result : tensor<?x${columns}xf16>, tensor<?x${columns}xf16>)
        outs(%result_empty : tensor<?x${columns}xf16>) -> tensor<?x${columns}xf16>
    bufferization.materialize_in_destination %result in restrict writable %output : (tensor<?x${columns}xf16>, memref<?x${columns}xf16>) -> ()
    return
  }
}
"""
    ).substitute(
        experts=experts,
        reduction=reduction,
        columns=columns,
        arguments=", ".join(arguments),
        conversions="\n".join(conversions),
        operations="\n".join(operations),
    )


def run_quantized_swiglu(run_e2e, layout, reduction, columns, counts):
    rng = np.random.default_rng(132)
    tokens = rng.uniform(-0.1, 0.1, (sum(counts), reduction)).astype(np.float16)
    inputs = [np.cumsum(counts, dtype=np.int32), tokens]
    channels = 2 * columns if layout == "stacked" else columns
    for branch in range(1 if layout == "stacked" else 2):
        scales = rng.uniform(
            0.01, 0.1, (len(counts), channels, reduction // 64)
        ).astype(np.float16)
        zeros = rng.integers(0, 16, scales.shape, dtype=np.uint8)
        weights = rng.integers(
            0, 16, (len(counts), channels, reduction), dtype=np.uint8
        )
        inputs.extend(
            (
                TensorInput(scales, 16, (0, 2, 1)),
                TensorInput(zeros, 4, (0, 2, 1)),
                TensorInput(weights, 4),
            )
        )
    run_e2e(
        swiglu_mlir(len(counts), reduction, columns, layout),
        inputs,
        swiglu_reference,
        rtol=1e-2,
        atol=1e-3,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("layout", ["split", "stacked"])
@pytest.mark.parametrize("reduction,columns", [(128, 64), (256, 128)])
@pytest.mark.parametrize(
    "counts",
    [(8, 8, 8, 8), (1, 7, 17, 39), (8, 0, 8, 0), (0, 16, 0, 16), (4, 4, 0, 0)],
    ids=["balanced", "uneven", "empty-middle-last", "empty-first", "empty-tail"],
)
def test_quantized_swiglu(run_e2e, layout, reduction, columns, counts):
    """Compare compact split and stacked GPU graphs against the CPU reference."""
    run_quantized_swiglu(run_e2e, layout, reduction, columns, counts)


@pytest.mark.gpu
@pytest.mark.high_memory
@pytest.mark.parametrize("layout", ["split", "stacked"])
@pytest.mark.parametrize(
    "counts",
    [(1,) * 256, (0, 1, 17, 0, 33) + (0,) * 250 + (7,)],
    ids=["balanced", "empty-and-uneven"],
)
def test_quantized_swiglu_original_size(run_e2e, layout, counts):
    """Check GPU numerics at the original 256-expert workload size."""
    run_quantized_swiglu(run_e2e, layout, 2048, 512, counts)


def test_split_graph_order():
    """Preserve the operation order that exercises allocation reuse."""
    mlir = swiglu_mlir(256, 2048, 512, "split")
    assert mlir.index("%gate_scales:") < mlir.index("%up_scales:")
    assert mlir.index("%up_weight =") < mlir.index("%up_empty =")
    assert mlir.index("%up_result =") < mlir.index("%gate_empty =")
    assert mlir.index("%up_output =") < mlir.index("%up_fill_value =")
    assert mlir.index("%gate_output =") < mlir.index("%gate_fill_value =")


def test_fp16_accumulation_rounding():
    """Check that per-K16 FP16 rounding loses the 1 in 2048 + 1 - 2048."""
    tokens = np.ones((1, 48), dtype=np.float16)
    weights = np.zeros((1, 1, 48), dtype=np.float16)
    weights[0, 0, [0, 16, 32]] = [2048, 1, -2048]
    offsets = np.array([1], dtype=np.int32)
    np.testing.assert_array_equal(
        grouped_matmul_reference(tokens, weights, offsets), [[1]]
    )
    np.testing.assert_array_equal(
        grouped_matmul_reference(tokens, weights, offsets, accumulation_step=16), [[0]]
    )
    with pytest.raises(ValueError):
        grouped_matmul_reference(tokens, weights, offsets, accumulation_step=0)


def test_fp16_accumulation_avoids_double_rounding():
    """Keep a sum just above an FP16 midpoint from rounding down via FP32."""
    tokens = np.zeros((1, 16), dtype=np.float16)
    weights = np.zeros((1, 1, 16), dtype=np.float16)
    tokens[0, :3] = [1, 2**-5, 2**-12]
    weights[0, 0, :3] = [1, 2**-6, 2**-13]
    offsets = np.array([1], dtype=np.int32)
    np.testing.assert_array_equal(
        grouped_matmul_reference(tokens, weights, offsets), [[1]]
    )
    np.testing.assert_array_equal(
        grouped_matmul_reference(tokens, weights, offsets, accumulation_step=16),
        [[1 + 2**-10]],
    )


def test_swiglu_reference():
    """Check both reference layouts against an analytical result with an empty expert."""
    tokens = np.array([[1, 0], [0, 1]], dtype=np.float16)
    offsets = np.array([1, 1, 2], dtype=np.int32)
    gate = np.full((3, 2, 2), 3, dtype=np.uint8)
    up = np.full((3, 2, 2), 6, dtype=np.uint8)
    gate_scales = np.full((3, 2, 1), 0.5, dtype=np.float16)
    up_scales = np.full((3, 2, 1), 0.25, dtype=np.float16)
    zeros = np.ones((3, 2, 1), dtype=np.uint8)
    np.testing.assert_array_equal(dequantize_weights(gate, gate_scales, zeros), 1)
    expected = np.full((2, 2), (1 / (1 + np.exp(-1))) * 1.25, dtype=np.float16)
    split = swiglu_reference(
        offsets, tokens, gate_scales, zeros, gate, up_scales, zeros, up
    )
    stacked = swiglu_reference(
        offsets,
        tokens,
        np.concatenate((gate_scales, up_scales), axis=1),
        np.concatenate((zeros, zeros), axis=1),
        np.concatenate((gate, up), axis=1),
    )
    np.testing.assert_allclose(split, expected, rtol=1e-3, atol=1e-3)
    np.testing.assert_array_equal(stacked, split)


def test_dequantize_group_boundaries():
    """Apply each group's own metadata and reject incomplete weight groups."""
    weights = np.array([[[0, 15, 1, 14]]], dtype=np.uint8)
    scales = np.array([[[0.5, 0.25]]], dtype=np.float16)
    zeros = np.array([[[2, 3]]], dtype=np.uint8)
    np.testing.assert_array_equal(
        dequantize_weights(weights, scales, zeros), [[[-1, 6.5, -0.5, 2.75]]]
    )
    with pytest.raises(ValueError):
        dequantize_weights(weights[..., :3], scales, zeros)


@pytest.mark.parametrize("layout", ["split", "stacked"])
def test_swiglu_reference_per_expert(monkeypatch, layout):
    """Verify the reference dequantizes only active experts, one at a time."""
    from e2e.reference import grouped_matmul

    offsets = np.array([1, 1, 3], dtype=np.int32)
    tokens = np.ones((3, 32), dtype=np.float16)
    weights = np.arange(3, dtype=np.uint8)[:, None, None] * np.ones(
        (3, 2, 32), dtype=np.uint8
    )
    scales = np.full((3, 2, 2), 0.125, dtype=np.float16)
    zeros = np.zeros_like(scales, dtype=np.uint8)
    active_experts = []

    def dequantize_expert(weights, scales, zero_points):
        assert weights.shape[0] == 1
        active_experts.append(int(weights[0, 0, 0]))
        return dequantize_weights(weights, scales, zero_points)

    monkeypatch.setattr(grouped_matmul, "dequantize_weights", dequantize_expert)
    projections = (scales, zeros, weights) * (2 if layout == "split" else 1)
    actual = swiglu_reference(offsets, tokens, *projections)
    assert active_experts == ([0, 2] * (len(projections) // 3))
    gate = np.array([[0], [8], [8]], dtype=np.float16)
    expected = (gate / (np.float16(1) + np.exp(-gate))) * gate
    np.testing.assert_array_equal(actual, np.broadcast_to(expected, actual.shape))
