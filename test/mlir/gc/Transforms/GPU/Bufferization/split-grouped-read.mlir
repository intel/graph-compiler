// RUN: gc-opt %s --drop-unit-dims | FileCheck %s

// CHECK-LABEL: func.func @three_groups(
// CHECK-SAME: %[[SRC:[^:]+]]: memref<{{[^>]+}}>>, %[[BASE:[^:]+]]: index
// CHECK-DAG: %[[FIRST_TWO:.*]] = arith.constant dense<[true, true, true, true, false, false]>
// CHECK-DAG: %[[FIRST:.*]] = arith.constant dense<[true, true, false, false, false, false]>
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : index
// CHECK: vector.transfer_read %[[SRC]][%{{[^,]+}}, %[[BASE]]]{{.*}}vector<16x1xf16>
// CHECK: %[[COL0:.*]] = vector.shape_cast
// CHECK: %[[NEXT:.*]] = arith.addi %[[BASE]], %[[ONE]]
// CHECK: vector.transfer_read %[[SRC]][%{{[^,]+}}, %[[NEXT]]]{{.*}}vector<16x1xf16>
// CHECK: %[[COL1:.*]] = vector.shape_cast
// CHECK: %[[MASK0:.*]] = vector.broadcast %[[FIRST]] :
// CHECK: %[[PAIR:.*]] = arith.select %[[MASK0]], %[[COL0]], %[[COL1]]
// CHECK: %[[LAST:.*]] = arith.addi %[[NEXT]], %[[ONE]]
// CHECK: vector.transfer_read %[[SRC]][%{{[^,]+}}, %[[LAST]]]{{.*}}vector<16x1xf16>
// CHECK: %[[COL2:.*]] = vector.shape_cast
// CHECK: %[[MASK1:.*]] = vector.broadcast %[[FIRST_TWO]] :
// CHECK: %[[ALL:.*]] = arith.select %[[MASK1]], %[[PAIR]], %[[COL2]]
// CHECK: memref.store
// CHECK: return %[[ALL]]
func.func @three_groups(%src: memref<16x8xf16, strided<[1, 16]>>, %base: index, %value: f16) -> vector<16x6xf16> {
  %c0 = arith.constant 0 : index
  %tile = vector.transfer_read %src[%c0, %base], %value {in_bounds = [true, true]} : memref<16x8xf16, strided<[1, 16]>>, vector<16x3xf16>
  memref.store %value, %src[%c0, %base] : memref<16x8xf16, strided<[1, 16]>>
  %expanded = vector.broadcast %tile : vector<16x3xf16> to vector<2x16x3xf16>
  %rotated = vector.transpose %expanded, [1, 2, 0] : vector<2x16x3xf16> to vector<16x3x2xf16>
  %result = vector.shape_cast %rotated : vector<16x3x2xf16> to vector<16x6xf16>
  return %result : vector<16x6xf16>
}