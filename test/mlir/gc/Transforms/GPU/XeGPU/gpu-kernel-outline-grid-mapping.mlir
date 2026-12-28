// RUN: gc-opt %s --gpu-dev-props=arch=bmg --gpu-kernel-outline | FileCheck %s

// The outlined launch maps the forall dimensions to the grid outermost-first:
// the first dimension goes to block x, the second to y and the third to z.
// The tilings rely on this to place loops on the grid (e.g. TileGroupedMatmul
// orders its loop as (n, m, expert) to put the column tiles on block x).
// The tiling tests only check the forall order, so a change in this mapping
// would not be caught there.

// CHECK-DAG: %[[COLUMN_UB:.*]] = arith.constant 64 : index
// CHECK-DAG: %[[ROW_UB:.*]] = arith.constant 32 : index
// CHECK-DAG: %[[EXPERT_UB:.*]] = arith.constant 8 : index
// CHECK-DAG: %[[COLUMNS:.*]] = affine.apply {{#[^(]+}}(%[[COLUMN_UB]])
// CHECK-DAG: %[[ROWS:.*]] = affine.apply {{#[^(]+}}(%[[ROW_UB]])
// CHECK-DAG: %[[EXPERTS:.*]] = affine.apply {{#[^(]+}}(%[[EXPERT_UB]])
// CHECK: gpu.launch_func @kernel::@kernel blocks in (%[[COLUMNS]], %[[ROWS]], %[[EXPERTS]])
module attributes {gc.module = {kernels = {kernel = {threads = [16, 1, 1]}}}} {
  func.func @entry(%output: memref<64x32x8xf16>) {
    %zero = arith.constant 0.0 : f16
    scf.forall (%column, %row, %expert) = (0, 0, 0)
        to (64, 32, 8) step (16, 16, 1) {
      memref.store %zero, %output[%column, %row, %expert] : memref<64x32x8xf16>
    } {gc.kernel_name = "kernel"}
    return
  }
}
