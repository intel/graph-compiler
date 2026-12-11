from dataclasses import dataclass

import numpy as np


@dataclass
class TensorInput:
    values: np.ndarray
    element_bits: int
    order: tuple = None

    def __post_init__(self):
        self.values = np.asarray(self.values)
        if self.order is None:
            self.order = tuple(range(self.values.ndim))
        if sorted(self.order) != list(range(self.values.ndim)):
            raise ValueError("order must be a permutation of the tensor axes")
        if self.element_bits == 4:
            if self.values.dtype.kind != "u" or np.any(self.values > 15):
                raise ValueError("4-bit inputs must contain unsigned values in [0, 15]")
        elif self.element_bits != self.values.dtype.itemsize * 8:
            raise ValueError("element_bits must match the NumPy dtype or be 4")

    def storage(self):
        physical = np.ascontiguousarray(self.values.transpose(self.order))
        strides = [0] * self.values.ndim
        for position, axis in enumerate(self.order):
            strides[axis] = physical.strides[position] // physical.itemsize
        if self.element_bits == 4:
            flat = physical.ravel().astype(np.uint8, copy=False)
            packed = flat[0::2].copy()
            packed[: flat.size // 2] |= flat[1::2] << 4
            physical = packed
        elif not physical.flags.writeable:
            physical = physical.copy()
        return physical, tuple(strides)

    def to_usm(self, graph_compiler):
        physical, strides = self.storage()
        return graph_compiler.Usm(
            physical, list(self.values.shape), list(strides), self.element_bits
        )


def run_e2e(mlir, inputs, reference, *, rtol, atol, dump_input=False, dump=False):
    import graph_compiler

    if dump_input:
        print(mlir)
    inputs = tuple(
        value
        if isinstance(value, TensorInput)
        else np.array(value, copy=True, order="C")
        for value in inputs
    )
    expected = reference(
        *(value.values if isinstance(value, TensorInput) else value for value in inputs)
    )
    if isinstance(expected, np.ndarray):
        expected = (expected,)
    outputs = tuple(np.full_like(value, np.nan) for value in expected)
    module = graph_compiler.GpuModule(mlir, dump=dump)
    kernel_inputs = tuple(
        value.to_usm(graph_compiler) if isinstance(value, TensorInput) else value
        for value in inputs
    )
    module(*kernel_inputs, *outputs)
    for index, (actual, wanted) in enumerate(zip(outputs, expected)):
        np.testing.assert_allclose(
            actual, wanted, rtol=rtol, atol=atol, err_msg=f"Output {index}"
        )
    return outputs
