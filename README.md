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

## Compilation targets

A target is a pipeline that lowers linalg on tensors to GPU kernels and host code:

| `GC_TARGETS` entry | Name            | Description                                 |
| ------------------ | --------------- | ------------------------------------------- |
| `XeGPU`            | `xegpu`         | Intel GPUs, through the XeGPU dialect       |
| `GenericSPIRV`     | `generic-spirv` | SPIR-V kernels, compiled by the GPU driver  |

The CMake option `GC_TARGETS` lists the targets to build, `XeGPU` by default. The
first one is the default target:

```bash
GC_CMAKE_ARGS="-DGC_TARGETS=XeGPU;GenericSPIRV" ./scripts/build.sh
```

Select a target and pass its options with `target` and `target-opts` in `gc-opt`, or
with `CompileOptions::target` and `CompileOptions::targetOpts` in C++:

```bash
gc-opt --gc-gpu-pipeline="target=xegpu target-opts={igc-cmd-options='-a -b' enable-attention-prefetch=true}" in.mlir
```

To add a target:

1. Create `lib/gc/Target/<Name>/` with a `CMakeLists.txt` that calls
   `gc_add_target(<Name> SOURCES ... MLIR_LIBS ... DEPENDS ...)`.
2. Implement `mlir::gc::Target` from `lib/gc/Target/Target.h`. In the namespace
   `mlir::gc`, declare and define `const Target &get<Name>Target()`, that returns the
   instance.
3. Add tests to `test/mlir/gc/Target/<Name>/`, with a `lit.local.cfg` that requires
   the `target-<Name>` feature.
4. Add `<Name>` to `GC_TARGETS`.
