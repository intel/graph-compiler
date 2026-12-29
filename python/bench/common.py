################################################################################
# Copyright (C) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions
# and limitations under the License.
# SPDX-License-Identifier: Apache-2.0
################################################################################
"""Shared part of the kernel benchmarks (sdpa.py, grouped_mm.py, swiglu.py).

A benchmark compiles a linalg-level module with GpuModule and runs it with
graph_compiler.profiler.profile: `--warmup` + `--iters` runs on the same device
buffers, with the device cache flushed before each run. It reports the device
time per run (the sum of the KernelRun events, averaged over the runs), the
host time per run (the median span of the profiling sessions) and the kernels,
and writes the profiler report of each case to `--out`. With `--check`, the
result is compared with the NumPy reference of the e2e tests.
"""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

# The runtime reads it when it is created, i.e. at the first allocation.
os.environ.setdefault("GC_GPURT_PROFILE", "1")
# The NumPy references and TensorInput of the e2e tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))

import numpy as np  # noqa: E402

import graph_compiler as gc  # noqa: E402
from e2e.runner import TensorInput  # noqa: E402


def parser(description):
    p = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--iters", type=int, default=500, help="measured runs")
    p.add_argument("--warmup", type=int, default=500, help="runs before measuring")
    p.add_argument(
        "--no-flush",
        dest="flush",
        action="store_false",
        help="do not flush the device cache before each run",
    )
    p.add_argument(
        "--check", action="store_true", help="compare with the NumPy reference"
    )
    p.add_argument(
        "--out",
        type=Path,
        default=Path("kernel-bench"),
        help="directory of the reports (default: %(default)s)",
    )
    return p


def to_usm(value):
    if isinstance(value, TensorInput):
        return value.to_usm(gc)
    return gc.Usm(np.ascontiguousarray(value))


def error_ratio(actual, expected, rtol, atol):
    """max |actual - expected| / (atol + rtol |expected|): at most 1 within the
    tolerances, inf if the result has a value that is not finite."""
    actual = actual.astype(np.float32)
    expected = np.asarray(expected, dtype=np.float32)
    if not np.isfinite(actual).all():
        return float("inf")
    return float(np.max(np.abs(actual - expected) / (atol + rtol * np.abs(expected))))


def measure(name, module, args, opts):
    """Profile `module(*args)`: the device and host time per run, in ms, and the kernels."""
    from graph_compiler.profiler import profile

    path = opts.out / f"{name.replace('/', '-')}.json"
    path.unlink(missing_ok=True)
    profile(
        lambda: module(*args),
        name=name,
        file=path,
        iters=opts.iters,
        warmup=opts.warmup,
        flush_cache=opts.flush,
    )()
    if not path.exists():
        sys.exit(f"{name}: no profile written, is GC_GPURT_PROFILE disabled?")
    report = json.loads(path.read_text())
    iters = report["iters"]
    kernels = [e for e in report["events"] if e["kind"] == "KernelRun"]
    return {
        "device_ms": sum(e["total"] for e in kernels) / iters / 1e6,
        "host_ms": statistics.median(report["total"]) / 1e6,
        "kernels": {
            e["name"]: {
                "per_run": e["count"] / iters,
                **{key: e[key] / 1e6 for key in ("min", "avg", "max")},
            }
            for e in kernels
        },
    }


def bench(name, mlir, inputs, outputs, reference, opts, *, scalars=(), rtol, atol):
    """Compile `mlir` and profile it. The arguments of its entry function are the
    `inputs` (arrays or TensorInput), then the `outputs` (arrays, which define
    the shapes and types), then the `scalars` (ints, for index arguments).
    `reference(*inputs)` returns the expected outputs, from the logical input
    values."""
    module = gc.GpuModule(mlir)
    in_usms = [to_usm(value) for value in inputs]
    out_usms = [gc.Usm(output) for output in outputs]
    args = [*in_usms, *out_usms, *scalars]
    module(*args)  # Compiles on the first call.
    result = {"case": name}
    if opts.check:
        values = (v.values if isinstance(v, TensorInput) else v for v in inputs)
        expected = reference(*values)
        if isinstance(expected, np.ndarray):
            expected = (expected,)
        ratios = []
        for usm, output, wanted in zip(out_usms, outputs, expected):
            actual = np.empty_like(output)
            usm.to(actual)
            ratios.append(error_ratio(actual, wanted, rtol, atol))
        result["error_ratio"] = max(ratios)
    result.update(measure(name, module, args, opts))
    print_result(result)
    return result


def print_result(result):
    kernels = ", ".join(
        f"{name} x{k['per_run']:g} (avg {k['avg']:.4f}, min {k['min']:.4f})"
        for name, k in result["kernels"].items()
    )
    check = ""
    if "error_ratio" in result:
        ok = result["error_ratio"] <= 1
        check = (
            f"  check {'OK' if ok else 'FAIL'} (err/bound {result['error_ratio']:.3f})"
        )
    print(
        f"{result['case']:26s} device {result['device_ms']:8.4f} ms  "
        f"host {result['host_ms']:8.4f} ms  [{kernels}]{check}",
        flush=True,
    )


def write_summary(opts, name, results):
    opts.out.mkdir(parents=True, exist_ok=True)
    (opts.out / f"summary-{name}.json").write_text(json.dumps(results, indent=2))
