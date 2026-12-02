// RUN: gc-opt %s --set-kernel-depends | FileCheck %s

// CHECK: consumer_a = {depends = ["producer"]}
// CHECK-SAME: consumer_b = {depends = ["producer"]}
module {
  func.func @sliced_consumers(%input: tensor<8x16xf32>, %output: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
    %produced = scf.forall (%row) in (8) shared_outs(%dest = %input) -> tensor<8x16xf32> {
      %tile = tensor.extract_slice %input[%row, 0] [1, 16] [1, 1] : tensor<8x16xf32> to tensor<1x16xf32>
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %tile into %dest[%row, 0] [1, 16] [1, 1] : tensor<1x16xf32> into tensor<8x16xf32>
      }
    } {gc.kernel_name = "producer"}
    %slice = tensor.extract_slice %produced[0, 0] [8, 8] [1, 1] : tensor<8x16xf32> to tensor<8x8xf32>
    %first = scf.forall (%row) in (8) shared_outs(%dest = %output) -> tensor<8x8xf32> {
      %tile = tensor.extract_slice %slice[%row, 0] [1, 8] [1, 1] : tensor<8x8xf32> to tensor<1x8xf32>
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %tile into %dest[%row, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<8x8xf32>
      }
    } {gc.kernel_name = "consumer_a"}
    %second = scf.forall (%row) in (8) shared_outs(%dest = %output) -> tensor<8x8xf32> {
      %tile = tensor.extract_slice %slice[%row, 0] [1, 8] [1, 1] : tensor<8x8xf32> to tensor<1x8xf32>
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %tile into %dest[%row, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<8x8xf32>
      }
    } {gc.kernel_name = "consumer_b"}
    return %first, %second : tensor<8x8xf32>, tensor<8x8xf32>
  }
}