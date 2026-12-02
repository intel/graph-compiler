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

## Portable GPU backends

Set `-DGC_ENABLE_SPIRV=ON` to build the portable SPIR-V backend. Select it with
`CompileOptions::backend = GpuBackend::SPIRV` or
`--gc-gpu-pipeline='backend=spirv'`. This path supports static shapes and
requires a runtime that accepts OpenCL SPIR-V. The Level Zero runtime
recognizes SPIR-V binaries automatically. IGC and Level Zero default to OFF on
macOS.

`GC_ENABLE_OCL=ON` enables the optional OpenCL runtime and source backend.
Create `gc::gpu::OclRuntime` from a command queue and compile with
`GpuCompiler::compile<OclRuntime>()` and
`CompileOptions::backend = GpuBackend::OpenCL`. Wrap external OpenCL buffers in
`OclMemory` before passing them to `Program::main()`. Keep the buffers alive
until execution completes. The runtime accepts source, SPIR-V and native binaries.
Source supports dynamic shapes and macOS. Attention materializes its score
matrix. Python bindings require Level Zero.
