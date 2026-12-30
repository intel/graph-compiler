import numpy as np
import pytest


@pytest.mark.gpu
@pytest.mark.parametrize(
    "shape,strides,packed",
    [
        ([2, 4, 2], [8, 1, 4], [0x20, 0x64, 0x31, 0x75, 0xA8, 0xEC, 0xB9, 0xFD]),
        ([3], [1], [0xA3, 0x05]),
    ],
    ids=["permuted", "odd-extent"],
)
def test_explicit_usm_layout(shape, strides, packed):
    """Round-trip packed INT4 storage through the explicit-layout binding."""
    import graph_compiler

    expected = np.array(packed, dtype=np.uint8)
    actual = np.zeros_like(expected)
    graph_compiler.Usm(expected, shape, strides, 4).to(actual)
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
        ([2**62], [1], 4),
    ],
)
def test_explicit_usm_invalid_layout(shape, strides, bits):
    """Reject invalid descriptors, storage sizes, and arithmetic overflow."""
    import graph_compiler

    with pytest.raises(ValueError):
        graph_compiler.Usm(np.zeros(8, dtype=np.uint8), shape, strides, bits)
