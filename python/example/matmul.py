import os

import torch
import graph_compiler as gc
from graph_compiler.profiler import profile

M = 2048
K = 8192
N = 4096
# IT = "i8"
# OT = "i8"
IT = "f16"
OT = "f16"
IDT = getattr(torch, f"{'float' if IT[0] == 'f' else 'int'}{IT[1:]}")
ODT = getattr(torch, f"{'float' if OT[0] == 'f' else 'int'}{OT[1:]}")
MLIR = f"""
module {{
  func.func @main(%arg0: tensor<{M}x{K}x{IT}>, %arg1: tensor<{K}x{N}x{IT}>) -> tensor<{M}x{N}x{OT}> {{
    %cst = arith.constant {"0" if OT[0] == "i" else "0.000000e+00"} : {OT}
    %1 = tensor.empty() : tensor<{M}x{N}x{OT}>
    %2 = linalg.fill ins(%cst : {OT}) outs(%1 : tensor<{M}x{N}x{OT}>) -> tensor<{M}x{N}x{OT}>
    %3 = linalg.matmul ins(%arg0, %arg1 : tensor<{M}x{K}x{IT}>, tensor<{K}x{N}x{IT}>) outs(%2 : tensor<{M}x{N}x{OT}>) -> tensor<{M}x{N}x{OT}>
    return %3 : tensor<{M}x{N}x{OT}>
  }}
}}
"""


def test():
    dev = "xpu"
    a = torch.tensor([[3] * K] * M, dtype=IDT, device=dev)
    b = torch.tensor([[2] * N] * K, dtype=IDT, device=dev)
    c = torch.zeros(M, N, dtype=ODT, device=dev)
    mod = gc.GpuModule(MLIR, dump=True)
    mod(a, b, c)
    expect = torch.matmul(a, b).to(ODT)
    print(f"Expected:\n{expect}")
    print(f"Actual:\n{c}")
    torch.testing.assert_close(c, expect)


def bench():
    dev = "xpu"
    ta = torch.tensor([[3] * K] * M, dtype=IDT, device=dev)
    tb = torch.tensor([[2] * N] * K, dtype=IDT, device=dev)
    tc = torch.zeros(M, N, dtype=ODT, device=dev)
    ua = ta.usm()
    ub = tb.usm()
    uc = tc.usm()
    mod = gc.GpuModule(MLIR, dump=False)
    ttc = tc.to(IDT)

    @profile(iters=10, warmup=10, flush_cache=True)
    def graph_compiler():
        mod(ua, ub, uc)

    # Not executed by the GC runtime, only the total time is reported
    @profile(iters=10, warmup=10, flush_cache=True)
    def pytorch():
        torch.matmul(ta, tb, out=ttc)
        torch.xpu.synchronize()

    graph_compiler()
    pytorch()


if __name__ == "__main__":
    # Must be set before the GPU runtime is initialized
    os.environ.setdefault("GC_GPURT_PROFILE", "1")
    test()
    bench()
