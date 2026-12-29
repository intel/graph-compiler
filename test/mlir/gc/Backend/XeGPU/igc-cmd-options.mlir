// RUN: gc-opt %s --gc-gpu-pipeline="backend=xegpu dump=true backend-opts={igc-cmd-options='-cl-mad-enable -cl-no-signed-zeros' enable-attention-prefetch=true}" -o /dev/null 2>&1 | FileCheck %s

// CHECK: IR Dump KernelOutlining
// CHECK: gpu.module @entry_kernel [#xevm.target<{{.*}}"cmd-options" = ["-cl-mad-enable", "-cl-no-signed-zeros", "-ze-opt-large-register-file"]
func.func @entry(%a: tensor<64x64xf16>, %b: tensor<64x64xf16>) -> tensor<64x64xf16> {
  %e = tensor.empty() : tensor<64x64xf16>
  %r = linalg.elementwise <add> ins(%a, %b : tensor<64x64xf16>, tensor<64x64xf16>) outs(%e : tensor<64x64xf16>) -> tensor<64x64xf16>
  return %r : tensor<64x64xf16>
}
