import numpy as np


def grouped_matmul_reference(tokens, weights, offsets):
    """Accumulate in FP32 across K, then cast to the output dtype."""
    result = np.empty((tokens.shape[0], weights.shape[1]), dtype=tokens.dtype)
    start = 0
    for expert, end in enumerate(offsets):
        if end != start:
            result[start:end] = (
                tokens[start:end].astype(np.float32)
                @ weights[expert].astype(np.float32).T
            ).astype(tokens.dtype)
        start = int(end)
    return result


def dequantize_weights(weights, scales, zero_points):
    if (
        scales.shape != zero_points.shape
        or scales.shape[:-1] != weights.shape[:-1]
        or not scales.shape[-1]
        or weights.shape[-1] % scales.shape[-1]
    ):
        raise ValueError("Quantization metadata must cover complete weight groups")
    group_size = weights.shape[-1] // scales.shape[-1]
    difference = weights.astype(np.int32) - np.repeat(
        zero_points.astype(np.int32), group_size, axis=-1
    )
    return (
        difference.astype(np.float16) * np.repeat(scales, group_size, axis=-1)
    ).astype(np.float16)


def quantized_grouped_matmul_reference(offsets, tokens, scales, zero_points, weights):
    """Grouped matmul with weights dequantized in FP16, one active expert at a time."""
    result = np.empty((tokens.shape[0], weights.shape[1]), dtype=tokens.dtype)
    start = 0
    for expert, end in enumerate(offsets):
        end = int(end)
        if end != start:
            expert_slice = slice(expert, expert + 1)
            result[start:end] = grouped_matmul_reference(
                tokens[start:end],
                dequantize_weights(
                    weights[expert_slice],
                    scales[expert_slice],
                    zero_points[expert_slice],
                ),
                [end - start],
            )
        start = end
    return result


def swiglu_reference(offsets, tokens, *projections):
    if len(projections) not in (3, 6):
        raise ValueError("SwiGLU requires one stacked or two split projections")
    projected = [
        quantized_grouped_matmul_reference(offsets, tokens, *projections[i : i + 3])
        for i in range(0, len(projections), 3)
    ]
    if len(projected) == 1:
        gate, up = np.split(projected[0], 2, axis=-1)
    elif len(projected) == 2:
        gate, up = projected
    activation = (gate / (np.float16(1) + np.exp(-gate))).astype(np.float16)
    return (activation * up).astype(np.float16)
