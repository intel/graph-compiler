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

## Profile the GPU runtime

```python
from graph_compiler.profiler import profile

@profile(iters=10, warmup=1)
def run(mod, *args):
    mod(*args)
```

The decorator reports kernel and memory events if `GC_GPURT_PROFILE=1` is set. If
the variable is unset, empty or starts with `0`, it only calls the function. The
variables below are the defaults for the decorator arguments:

- `GC_GPURT_PROFILE_FILE`: JSON file for the summary, overwritten by each call.
- `GC_GPURT_PROFILE_DIR`: directory for the summaries, one file per function.
- `GC_GPURT_PROFILE_ITERS`: number of measured runs, 1 by default.
- `GC_GPURT_PROFILE_WARMUP`: number of runs to skip before measuring, 0 by default.
- `GC_GPURT_PROFILE_FLUSH`: evict the device cache before each run, including the
  warmup, 0 by default. The decorator argument is `flush_cache`.

The summary is printed to stderr if neither a file nor a directory is set.

## Run gc-opt

```bash
./build/bin/gc-opt --gpu-dev-props='arch=bmg' --gc-gpu-pipeline='dump' linalg_on_tensors.mlir
```

## OpenCL C lowering and runtime

Set `-DGC_ENABLE_OCL=ON` to build the OpenCL C lowering target and runtime.
Select it with `CompileOptions::target = CompileTarget::OpenCL` or
`--gc-gpu-pipeline='target=opencl'`. Create an `OclRuntime` from an OpenCL
command queue and link the `GraphCompiler` target.
