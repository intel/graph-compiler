import numpy as np


def grouped_matmul_reference(tokens, weights, offsets, *, accumulation_step=None):
    """Use FP32 by default, or model rounding after each GPU MMA K step.

    Remove the stepped reference once intel-sandbox/graph-compiler#144 is fixed.
    """
    if accumulation_step is not None and accumulation_step <= 0:
        raise ValueError("accumulation_step must be positive")
    result = np.empty((tokens.shape[0], weights.shape[1]), dtype=tokens.dtype)
    start = 0
    for expert, end in enumerate(offsets):
        if end != start:
            if accumulation_step is None:
                result[start:end] = (
                    tokens[start:end].astype(np.float32)
                    @ weights[expert].astype(np.float32).T
                ).astype(tokens.dtype)
            else:
                accumulator = np.zeros(
                    (end - start, weights.shape[1]), dtype=tokens.dtype
                )
                for reduction in range(0, tokens.shape[1], accumulation_step):
                    chunk = slice(reduction, reduction + accumulation_step)
                    product = (
                        tokens[start:end, chunk].astype(np.float64)
                        @ weights[expert, :, chunk].astype(np.float64).T
                    )
                    accumulator = (accumulator.astype(np.float64) + product).astype(
                        tokens.dtype
                    )
                result[start:end] = accumulator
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


def swiglu_reference(offsets, tokens, *projections):
    if len(projections) not in (3, 6):
        raise ValueError("SwiGLU requires one stacked or two split projections")
    projected = []
    for scales, zero_points, weights in zip(
        projections[0::3], projections[1::3], projections[2::3]
    ):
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
                    accumulation_step=16,
                )
            start = end
        projected.append(result)
    if len(projected) == 1:
        gate, up = np.split(projected[0], 2, axis=-1)
    elif len(projected) == 2:
        gate, up = projected
    activation = (gate / (np.float16(1) + np.exp(-gate))).astype(np.float16)
    return (activation * up).astype(np.float16)
