import json
import os
import subprocess
import sys

import pytest


class FakeProfiler:
    """The durations are proportional to the session number."""

    def __init__(self):
        self.active = False
        self.sessions = 0
        self.flushes = []

    def get(self):
        return self

    def flush_cache(self):
        assert not self.active
        self.flushes.append(self.sessions)

    def start(self):
        assert not self.active
        self.active = True
        self.sessions += 1
        return 1000

    def stop(self):
        assert self.active
        self.active = False
        n = self.sessions
        return 1000 + 100 * n, [
            ("KernelRun", "k0", 1000, 1000 + 10 * n),
            ("KernelRun", "k0", 1000, 1000 + 20 * n),
            ("MemoryCopy", "", 1000, 1000 + 100 * n),
        ]


@pytest.fixture
def module(monkeypatch):
    from graph_compiler import profiler

    for name in ("FILE", "DIR", "ITERS", "WARMUP", "FLUSH"):
        monkeypatch.delenv(f"GC_GPURT_PROFILE_{name}", raising=False)
    return profiler


@pytest.fixture
def fake(module, monkeypatch):
    fake = FakeProfiler()
    monkeypatch.setattr(module, "GpuRuntimeProfiler", fake)
    return fake


def test_disabled(module, fake, monkeypatch, tmp_path, capfd):
    monkeypatch.setattr(fake, "get", lambda: None)
    calls = []
    module.profile(calls.append, file=tmp_path / "out.json", iters=3)(1)
    assert calls == [1]
    assert not list(tmp_path.iterdir())
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize(
    "env,args,iters,warmup",
    [
        ({}, {}, 1, 0),
        ({"ITERS": "", "WARMUP": ""}, {}, 1, 0),
        ({"ITERS": "3", "WARMUP": "2"}, {}, 3, 2),
        ({"ITERS": "3", "WARMUP": "2"}, {"iters": 2, "warmup": 0}, 2, 0),
    ],
)
def test_iterations(module, fake, monkeypatch, tmp_path, env, args, iters, warmup):
    for name, value in env.items():
        monkeypatch.setenv(f"GC_GPURT_PROFILE_{name}", value)
    file = tmp_path / "out.json"
    calls = []

    @module.profile(file=file, **args)
    def fn(arg, *, key):
        calls.append((arg, key))
        return len(calls)

    assert fn(1, key=2) == iters + warmup
    assert calls == [(1, 2)] * (iters + warmup)
    report = json.loads(file.read_text())
    assert (report["iters"], report["warmup"]) == (iters, warmup)
    assert report["total"] == [100 * (warmup + i + 1) for i in range(iters)]


@pytest.mark.parametrize("args", [{"iters": 0}, {"warmup": -1}])
def test_invalid_iterations(module, fake, args):
    calls = []
    with pytest.raises(ValueError):
        module.profile(calls.append, **args)(1)
    assert not calls


@pytest.mark.parametrize(
    "env,args,flushes",
    [
        (None, {}, []),
        ("", {}, []),
        ("0", {}, []),
        ("1", {}, [0, 1, 2]),
        ("1", {"flush_cache": False}, []),
        (None, {"flush_cache": True}, [0, 1, 2]),
    ],
)
def test_flush_cache(module, fake, monkeypatch, env, args, flushes):
    if env is not None:
        monkeypatch.setenv("GC_GPURT_PROFILE_FLUSH", env)
    module.profile(iters=2, warmup=1, **args)(lambda: None)()
    assert fake.flushes == flushes


@pytest.mark.parametrize(
    "args,env,expected",
    [
        (("file", "dir"), ("FILE", "DIR"), "arg/file"),
        (("dir",), ("FILE", "DIR"), "arg/dir/test_profiler.test_destination.fn.json"),
        ((), ("FILE", "DIR"), "env/file"),
        ((), ("DIR",), "env/dir/test_profiler.test_destination.fn.json"),
        ((), (), None),
    ],
)
def test_destination(module, fake, monkeypatch, tmp_path, capfd, args, env, expected):
    for name in ("FILE", "DIR"):
        value = str(tmp_path / "env" / name.lower()) if name in env else ""
        monkeypatch.setenv(f"GC_GPURT_PROFILE_{name}", value)

    @module.profile(**{name: tmp_path / "arg" / name for name in args})
    def fn():
        pass

    fn()
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files == ([tmp_path / expected] if expected else [])
    err = capfd.readouterr().err
    assert ("KernelRun" in err and "MemoryCopy" in err) == (expected is None)


class Model:
    def method(self):
        return self

    def __call__(self):
        return self


def test_method_file_name(module, fake, tmp_path):
    model = Model()
    assert module.profile(Model.method, dir=tmp_path)(model) is model
    assert [p.name for p in tmp_path.iterdir()] == ["test_profiler.Model.method.json"]


def test_callable_object(module, fake, tmp_path, capfd):
    model = Model()
    assert module.profile(model)() is model
    assert capfd.readouterr().err.startswith("Model: ")
    module.profile(model, dir=tmp_path)()
    assert [p.name for p in tmp_path.iterdir()] == ["test_profiler.Model.json"]


def test_name(module, fake, tmp_path):
    module.profile(name="case[1]", dir=tmp_path)(Model())()
    (file,) = tmp_path.iterdir()
    assert file.name == "case[1].json"
    assert json.loads(file.read_text())["name"] == "case[1]"


def test_lambda_file_name(module, fake, tmp_path):
    module.profile(lambda: None, dir=tmp_path)()
    assert [p.name for p in tmp_path.iterdir()] == [
        "test_profiler.test_lambda_file_name.lambda.json"
    ]


def test_module_file_name(module, fake, tmp_path):
    for name in ("a.model", "b.model", "__main__"):

        def fn():
            pass

        fn.__module__ = name
        module.profile(fn, dir=tmp_path)()
    assert {p.name for p in tmp_path.iterdir()} == {
        f"{name}.test_module_file_name.fn.json"
        for name in ("a.model", "b.model", "test_profiler")
    }


def test_report(module, fake, tmp_path):
    file = tmp_path / "out.json"
    module.profile(Model.method, file=file, iters=2, warmup=1)(None)
    kernel = dict(count=4, min=20, avg=37, max=60, total=150)
    copy = dict(count=2, min=200, avg=250, max=300, total=500)
    assert json.loads(file.read_text()) == {
        "name": "Model.method",
        "iters": 2,
        "warmup": 1,
        "total": [200, 300],
        "events": [
            {"kind": "MemoryCopy", "name": "", **copy},
            {"kind": "KernelRun", "name": "k0", **kernel},
        ],
    }


def test_nested(module, fake, tmp_path):
    inner = module.profile(Model.method, dir=tmp_path, iters=5)

    @module.profile(dir=tmp_path, warmup=1)
    def outer():
        inner(None)

    outer()
    assert fake.sessions == 2
    assert [p.name for p in tmp_path.iterdir()] == [
        "test_profiler.test_nested.outer.json"
    ]


def test_exception(module, fake, tmp_path):
    @module.profile(dir=tmp_path)
    def fn():
        raise KeyError

    with pytest.raises(KeyError):
        fn()
    assert fake.sessions == 1
    assert not fake.active
    assert not list(tmp_path.iterdir())


ADD_MODULE = """
import graph_compiler as gc

module = gc.GpuModule('''
func.func @main(%a: tensor<64x64xf32>, %b: tensor<64x64xf32>) -> tensor<64x64xf32> {
  %empty = tensor.empty() : tensor<64x64xf32>
  %sum = linalg.generic {
      indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>,
                       affine_map<(i, j) -> (i, j)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%a, %b : tensor<64x64xf32>, tensor<64x64xf32>)
      outs(%empty : tensor<64x64xf32>) {
  ^bb0(%x: f32, %y: f32, %unused: f32):
    %z = arith.addf %x, %y : f32
    linalg.yield %z : f32
  } -> tensor<64x64xf32>
  return %sum : tensor<64x64xf32>
}
''')
"""


def run_script(script, profile):
    env = {k: v for k, v in os.environ.items() if k != "GC_GPURT_PROFILE"}
    if profile is not None:
        env["GC_GPURT_PROFILE"] = profile
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return result.stderr


@pytest.mark.parametrize("value", [None, "", "0"])
def test_env_disabled(value):
    err = run_script(
        "from graph_compiler.profiler import GpuRuntimeProfiler; "
        "assert GpuRuntimeProfiler.get() is None",
        value,
    )
    assert "L0" not in err


@pytest.mark.gpu
def test_gpu_events():
    run_script(
        ADD_MODULE
        + """
from collections import Counter

import numpy as np
import pytest
from graph_compiler.profiler import GpuRuntimeProfiler

a = np.ones((64, 64), dtype=np.float32)
out = np.zeros_like(a)
profiler = GpuRuntimeProfiler.get()

with pytest.raises(RuntimeError):
    profiler.stop()
assert not profiler.active
start = profiler.start()
assert profiler.active
with pytest.raises(RuntimeError):
    profiler.start()
for _ in range(2):
    module(a, a, out)
stop, events = profiler.stop()
assert not profiler.active

np.testing.assert_array_equal(out, a + a)
counts = Counter(kind for kind, *_ in events)
assert counts.keys() == {
    "KernelCreate", "KernelLaunch", "KernelRun",
    "MemoryAlloc", "MemoryCopy", "MemoryFree",
}, counts
assert counts["KernelRun"] == counts["KernelLaunch"], counts
tolerance = 1_000_000
for event in events:
    kind, name, begin, end = event
    assert name or not kind.startswith("Kernel"), event
    assert start - tolerance <= begin <= end <= stop + tolerance, (start, event, stop)

profiler.start()
profiler.flush_cache()
_, events = profiler.stop()
assert not events, events
""",
        "1",
    )


@pytest.mark.gpu
def test_gpu_tensors():
    """XPU tensors are accessed in place, unless misaligned or non-contiguous."""
    torch = pytest.importorskip("torch")
    if not torch.xpu.is_available():
        pytest.skip("No XPU device")
    run_script(
        ADD_MODULE
        + """
import torch
from graph_compiler.profiler import GpuRuntimeProfiler

profiler = GpuRuntimeProfiler.get()
base = torch.arange(64 * 64 + 1, dtype=torch.float32, device="xpu")
b = torch.ones(64, 64, device="xpu")
aligned = base[:-1].view(64, 64)
for a, copied in (aligned, False), (base[1:].view(64, 64), True), (aligned.T, True):
    out = torch.zeros(64, 64, device="xpu")
    profiler.start()
    module(a, b, out)
    _, events = profiler.stop()
    assert any(kind == "MemoryCopy" for kind, *_ in events) == copied, events
    assert torch.equal(out, a + b)
""",
        "1",
    )


@pytest.mark.gpu
def test_gpu_flush_cache():
    """The kernel runs longer after the flush."""
    torch = pytest.importorskip("torch")
    if not torch.xpu.is_available():
        pytest.skip("No XPU device")
    run_script(
        ADD_MODULE.replace("64x64", "1024x1024")
        + """
from statistics import median

import torch
from graph_compiler.profiler import GpuRuntimeProfiler

profiler = GpuRuntimeProfiler.get()
a, b, out = (torch.ones(1024, 1024, device="xpu") for _ in range(3))

def run(flush):
    if flush:
        profiler.flush_cache()
    profiler.start()
    module(a, b, out)
    _, events = profiler.stop()
    return sum(end - begin for kind, _, begin, end in events if kind == "KernelRun")

run(False)
warm, cold = (median(run(flush) for _ in range(20)) for flush in (False, True))
assert cold > warm, (cold, warm)
""",
        "1",
    )


@pytest.mark.gpu
def test_gpu_threads():
    run_script(
        """
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import graph_compiler as gc
import numpy as np
from graph_compiler.profiler import GpuRuntimeProfiler

barrier = Barrier(2, timeout=60)

def work(count):
    profiler = GpuRuntimeProfiler.get()
    array = np.zeros(1024, dtype=np.uint8)
    profiler.start()
    barrier.wait()
    for _ in range(count):
        gc.Usm(array)
    barrier.wait()
    _, events = profiler.stop()
    return Counter(kind for kind, *_ in events)

counts = (2, 5)
with ThreadPoolExecutor(len(counts)) as pool:
    for count, actual in zip(counts, pool.map(work, counts)):
        kinds = ("MemoryAlloc", "MemoryCopy", "MemoryFree")
        assert actual == dict.fromkeys(kinds, count), actual
""",
        "1",
    )
