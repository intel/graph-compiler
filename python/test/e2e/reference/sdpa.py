import numpy as np


def sdpa_reference(query, key, value, scale):
    """softmax(scale * Q @ K^T) @ V over [batch, heads, sequence, head size] arrays.

    Computed in FP32 one (batch, head) at a time to bound the memory of the
    scores, then cast to the query dtype.
    """
    result = np.empty(query.shape[:-1] + value.shape[-1:], dtype=query.dtype)
    for batch in range(query.shape[0]):
        for head in range(query.shape[1]):
            q = query[batch, head].astype(np.float32)
            k = key[batch, head].astype(np.float32)
            scores = q @ k.T * np.float32(scale)
            scores -= scores.max(axis=-1, keepdims=True)
            np.exp(scores, out=scores)
            scores /= scores.sum(axis=-1, keepdims=True)
            result[batch, head] = scores @ value[batch, head].astype(np.float32)
    return result
