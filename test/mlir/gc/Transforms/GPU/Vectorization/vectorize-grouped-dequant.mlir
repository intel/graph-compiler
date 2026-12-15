// RUN: gc-opt %s --simplify-indexing-maps --vectorize | FileCheck %s

// Vectorization reads one column per group without materializing the broadcasts.
// CHECK-LABEL: func.func @two_groups
// CHECK-NOT: tensor.empty
// CHECK-NOT: tensor.collapse_shape
// CHECK-COUNT-2: vector.transfer_read {{.*}} : tensor<32x2xf16>, vector<32x1xf16>
// CHECK: %[[SC:.+]] = arith.select {{.*}} : vector<32x64xi1>, vector<32x64xf16>
// CHECK-COUNT-2: vector.transfer_read {{.*}} : tensor<32x2xi4>, vector<32x1xi4>
// CHECK: %[[ZC:.+]] = arith.select {{.*}} : vector<32x64xi1>, vector<32x64xi4>
// CHECK: %[[W:.+]] = vector.transfer_read %{{.*}} : tensor<32x64xi4>, vector<32x64xi4>
// CHECK-DAG: arith.extui %[[W]] : vector<32x64xi4> to vector<32x64xi32>
// CHECK-DAG: arith.extui %[[ZC]] : vector<32x64xi4> to vector<32x64xi32>
// CHECK: arith.mulf %{{.*}}, %[[SC]] : vector<32x64xf16>
// CHECK-NOT: tensor.collapse_shape
func.func @two_groups(%w: tensor<32x64xi4>, %s: tensor<32x2xf16>,
                      %z: tensor<32x2xi4>, %o: tensor<32x64xf16>) -> tensor<32x64xf16> {
  %r = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1 floordiv 32)>,
                     affine_map<(d0, d1) -> (d0, d1 floordiv 32)>,
                     affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]}
    ins(%w, %s, %z : tensor<32x64xi4>, tensor<32x2xf16>, tensor<32x2xi4>) outs(%o : tensor<32x64xf16>) {
  ^bb0(%in: i4, %in_s: f16, %in_z: i4, %out: f16):
    %0 = arith.extui %in : i4 to i32
    %1 = arith.extui %in_z : i4 to i32
    %2 = arith.subi %0, %1 : i32
    %3 = arith.sitofp %2 : i32 to f16
    %4 = arith.mulf %3, %in_s : f16
    linalg.yield %4 : f16
  } -> tensor<32x64xf16>
  return %r : tensor<32x64xf16>
}
