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

## Compilation backends

A backend is a pipeline that lowers linalg on tensors to GPU kernels and host code:

| `GC_BACKENDS` entry | Name    | Description                           |
| ------------------- | ------- | ------------------------------------- |
| `XeGPU`             | `xegpu` | Intel GPUs, through the XeGPU dialect |

The CMake option `GC_BACKENDS` lists the backends to build, `XeGPU` by default. The
first one is the default backend:

```bash
GC_CMAKE_ARGS="-DGC_BACKENDS=XeGPU;<Name>" ./scripts/build.sh
```

Select a backend and pass its options with `backend` and `backend-opts` in `gc-opt`,
or with `CompileOptions::backend` and `CompileOptions::backendOpts` in C++:

```bash
gc-opt --gc-gpu-pipeline="backend=xegpu backend-opts={igc-cmd-options='-a -b' enable-attention-prefetch=true}" in.mlir
```

To add a backend:

1. Create `lib/gc/Backend/<Name>/` with a `CMakeLists.txt` that calls
   `gc_add_backend(<Name> SOURCES ... MLIR_LIBS ... DEPENDS ...)`.
2. Implement `mlir::gc::Backend` from `lib/gc/Backend/Backend.h`. In the namespace
   `mlir::gc`, declare and define `const Backend &get<Name>Backend()`, that returns
   the instance.
3. Add tests to `test/mlir/gc/Backend/<Name>/`, with a `lit.local.cfg` that requires
   the `backend-<Name>` feature.
4. Add `<Name>` to `GC_BACKENDS`.
