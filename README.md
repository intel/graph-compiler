## Build and install Python bindings

Create a virtual environment:

```bash
./scripts/create-venv.sh
. .venv/bin/activate
```

Build the project and install the Python bindings in editable mode.
`--no-build-isolation` is required to build against the nanobind version
installed by `create-venv.sh`, which matches the LLVM requirement:

```bash
pip install --no-build-isolation -v -e python/
```

## Run Python examples

```bash
python python/example/matmul.py
```

## Run Python unit tests

```bash
pytest python/test/test_torch.py -v -s
```

## Run gc-opt

```bash
./build/bin/gc-opt --gpu-dev-props='arch=bmg' --gc-gpu-pipeline='dump' linalg_on_tensors.mlir
```

## Generic SPIR-V lowering target

SPIR-V is the Standard Portable Intermediate Representation, a Khronos binary
language for GPU shader stages and compute kernels. Set
`-DGC_ENABLE_GENERIC_SPIRV=ON` to build this target. Set `-DGC_ENABLE_XEGPU=OFF`
to omit the XeGPU target. Select it with
`CompileOptions::target = CompileTarget::GenericSPIRV` or
`--gc-gpu-pipeline='target=generic-spirv'`. It supports static shapes and
requires a runtime that accepts OpenCL SPIR-V. The Level Zero runtime recognizes
SPIR-V binaries automatically.
