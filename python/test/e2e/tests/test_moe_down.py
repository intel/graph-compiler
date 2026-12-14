from pathlib import Path

import numpy as np
import pytest
from e2e.runner import TensorInput

MOE_DOWN = Path(__file__).resolve().parents[3] / "example" / "moe_down.mlir"


def scatter_reduce(data, routing, indices):
    result = np.zeros((len(routing), data.shape[1]), dtype=data.dtype)
    for token, routes in enumerate(indices.reshape(routing.shape)):
        for slot, row in enumerate(routes):
            if -len(data) <= row < len(data):
                result[token] += data[row] * routing[token, slot]
    return result


@pytest.mark.gpu
@pytest.mark.parametrize("width,dtype", [(2048, np.int32), (35, np.int64)])
def test_moe_scatter_reduce(run_e2e, width, dtype):
    # Supply projected rows directly to test the same combine without the GEMM.
    combine = MOE_DOWN.read_text().split("%factors =", 1)[1]
    mlir = (
        """module {
    func.func @entry(%data: memref<?x2048xf16>, %routing: memref<?x8xf16>,
                     %indices: memref<?xi32>, %output: memref<?x2048xf16>) {
        %c0 = arith.constant 0 : index
        %zero = arith.constant 0.0 : f16
        %tokens = memref.dim %routing, %c0 : memref<?x8xf16>
        %rows = memref.dim %data, %c0 : memref<?x2048xf16>
        %down = bufferization.to_tensor %data restrict : memref<?x2048xf16> to tensor<?x2048xf16>
        %factors ="""
        + combine
    )
    mlir = mlir.replace("2048", str(width)).replace("i32", f"i{np.iinfo(dtype).bits}")
    data = (np.arange(5 * width).reshape(5, width) % 17 - 8).astype(np.float16)
    routing = (np.arange(24).reshape(3, 8) % 9 - 4).astype(np.float16) / 4
    # Truncating this invalid i64 index to i32 would select valid row 1.
    large = 2**32 + 1 if dtype == np.int64 else 6
    indices = np.array(
        [0, -1, -5, 4, 1, 1, 2, 3, -6, 5, 0, large, -3, -2, 4, 2] + [5] * 8,
        dtype=dtype,
    )
    run_e2e(mlir, (data, routing, indices), scatter_reduce, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.high_memory
def test_moe_down(run_e2e):
    experts, columns, reduction = 256, 2048, 512
    counts = np.zeros(experts, dtype=np.int32)
    counts[[1, 42, 255]] = [3, 5, 8]
    ends = np.cumsum(counts, dtype=np.int32)
    rows = int(ends[-1])
    tokens = np.zeros((rows, reduction), dtype=np.float16)
    tokens[:, 0] = np.arange(rows) % 4 + 1
    tokens[:, -1] = -1
    shape = (experts, columns, reduction // 64)
    scales = np.ones(shape, dtype=np.float16)
    scales[:, :, -1] = 0.5
    zeros = np.ones(shape, dtype=np.uint8)
    zeros[:, :, -1] = 3
    weights = np.zeros((experts, columns, reduction), dtype=np.uint8)
    weights[:, :, 0] = (np.arange(experts)[:, None] + np.arange(columns)) % 15
    weights[:, :, -1] = np.arange(columns) % 8
    indices = np.array(
        [3, -1, 0, 7, 2, 12, 4, -2, 8, 1, 6, 9, -6, 5, 16, -17], np.int32
    )
    routing = (np.arange(rows).reshape(2, 8) % 7 - 3).astype(np.float16) / 4

    def reference(routing, indices, ends, tokens, scales, zeros, weights):
        expert = np.searchsorted(ends, np.arange(rows), side="right")
        projected = np.zeros((rows, columns), dtype=np.float32)
        # Only the first and last activation features are nonzero, so the
        # reference can check two quantization groups without decoding all weights.
        for feature in (0, reduction - 1):
            group = feature // 64
            quantized = weights[expert, :, feature].astype(np.float32)
            decoded = (quantized - zeros[expert, :, group]) * scales[expert, :, group]
            projected += tokens[:, feature, None] * decoded
        return scatter_reduce(projected.astype(np.float16), routing, indices)

    run_e2e(
        MOE_DOWN.read_text(),
        (
            routing,
            indices,
            ends,
            tokens,
            TensorInput(scales, 16, (0, 2, 1)),
            TensorInput(zeros, 4, (0, 2, 1)),
            TensorInput(weights, 4),
        ),
        reference,
        rtol=0,
        atol=0,
    )
