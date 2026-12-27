// RUN: gc-opt %s --gc-gpu-pipeline=target=generic-spirv | FileCheck %s --implicit-check-not=xegpu --implicit-check-not=xevm
// RUN: gc-opt %s --gc-gpu-pipeline='target=generic-spirv dump=true' -o /dev/null 2>&1 | FileCheck %s --check-prefix=DUMP

// The binary starts with the SPIR-V magic number.
// CHECK: llvm.mlir.global internal constant @gcGpuKernel_[[KERNEL:.*]]_Bin("\03\02#\07
// CHECK: llvm.call @gcGpuCreateKernel
// CHECK: llvm.func @main
// CHECK: llvm.call @gcGpuGetKernel_[[KERNEL]]
// CHECK: llvm.call @gcGpuLaunch
// CHECK: llvm.call @gcGpuWait

// DUMP: IR Dump Initial
// DUMP: IR Dump Preprocess
// DUMP: IR Dump Bufferization
// DUMP: IR Dump KernelOutlining
// DUMP: gpu.launch_func
// DUMP: IR Dump GpuToSPIRV
// DUMP: spirv.EntryPoint "Kernel"
// DUMP: IR Dump SPIRVToBinary
// DUMP: gpu.binary
// DUMP-SAME: chars>...
// DUMP: IR Dump HostToLLVM
// DUMP: IR Dump GpuToGcGpu

#id = affine_map<(d0) -> (d0)>

func.func @main(%a: memref<4xf32>, %b: memref<4xf32>, %out: memref<4xf32>) {
  %x = bufferization.to_tensor %a restrict : memref<4xf32> to tensor<4xf32>
  %y = bufferization.to_tensor %b restrict : memref<4xf32> to tensor<4xf32>
  %empty = tensor.empty() : tensor<4xf32>
  %sum = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]}
      ins(%x, %y : tensor<4xf32>, tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%u: f32, %v: f32, %unused: f32):
    %add = arith.addf %u, %v : f32
    linalg.yield %add : f32
  } -> tensor<4xf32>
  bufferization.materialize_in_destination %sum in restrict writable %out : (tensor<4xf32>, memref<4xf32>) -> ()
  return
}
