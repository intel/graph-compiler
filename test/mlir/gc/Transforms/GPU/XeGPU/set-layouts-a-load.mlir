// RUN: gc-opt %s --set-layouts --split-input-file | FileCheck %s

// With `a_load_width`, the load of the dpas A operand gets [rows, 32]
// instruction blocks, in the subgroup layout of the dpas A operand. Each
// subgroup takes all 16 rows (sg_layout = [1, 2], split along N only).

// CHECK-LABEL: gpu.func @a_load_width
// CHECK:         %[[A:.+]] = xegpu.load_nd {{.*}} <{layout = #xegpu.layout<sg_layout = [1, 2], sg_data = [16, 64], inst_data = [16, 32]>}> : !xegpu.tensor_desc<16x64xf16> -> vector<16x64xf16>
// CHECK:         xegpu.load_nd {{.*}} : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
// CHECK:         xegpu.dpas %[[A]], {{.*}}layout_a = #xegpu.layout<sg_layout = [1, 2], sg_data = [16, 64]>
module attributes {gc.module = {kernels = {a_load_width = {a_load_width = 32 : i64, sg_layout = [1, 2]}}}, gpu.container_module} {
  gpu.module @a_load_width {
    gpu.func @a_load_width(%x: memref<16x64xf16>, %w: memref<64x64xf16>, %out: memref<16x64xf32>) kernel {
      %zero = arith.constant dense<0.000000e+00> : vector<16x64xf32>
      %xt = xegpu.create_nd_tdesc %x : memref<16x64xf16> -> !xegpu.tensor_desc<16x64xf16>
      %a = xegpu.load_nd %xt[0, 0] : !xegpu.tensor_desc<16x64xf16> -> vector<16x64xf16>
      %wt = xegpu.create_nd_tdesc %w : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
      %b = xegpu.load_nd %wt[0, 0] : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
      %c = xegpu.dpas %a, %b, %zero : vector<16x64xf16>, vector<64x64xf16>, vector<16x64xf32> -> vector<16x64xf32>
      %ot = xegpu.create_nd_tdesc %out : memref<16x64xf32> -> !xegpu.tensor_desc<16x64xf32>
      xegpu.store_nd %c, %ot[0, 0] : vector<16x64xf32>, !xegpu.tensor_desc<16x64xf32>
      gpu.return
    }
  }
}

// -----

// Two dpas ops with the same A layout share the load, e.g. the start-value
// and the main contraction of a folded zero point.

// CHECK-LABEL: gpu.func @shared_load
// CHECK:         %[[A:.+]] = xegpu.load_nd {{.*}}inst_data = [16, 32]>}> : !xegpu.tensor_desc<16x64xf16>
// CHECK:         %[[S:.+]] = xegpu.dpas %[[A]]
// CHECK:         xegpu.dpas %[[A]], %{{.+}}, %[[S]]
module attributes {gc.module = {kernels = {shared_load = {a_load_width = 32 : i64, sg_layout = [1, 2]}}}, gpu.container_module} {
  gpu.module @shared_load {
    gpu.func @shared_load(%x: memref<16x64xf16>, %w: memref<64x64xf16>, %z: memref<64x64xf16>, %out: memref<16x64xf32>) kernel {
      %zero = arith.constant dense<0.000000e+00> : vector<16x64xf32>
      %xt = xegpu.create_nd_tdesc %x : memref<16x64xf16> -> !xegpu.tensor_desc<16x64xf16>
      %a = xegpu.load_nd %xt[0, 0] : !xegpu.tensor_desc<16x64xf16> -> vector<16x64xf16>
      %zt = xegpu.create_nd_tdesc %z : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
      %bz = xegpu.load_nd %zt[0, 0] : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
      %s = xegpu.dpas %a, %bz, %zero : vector<16x64xf16>, vector<64x64xf16>, vector<16x64xf32> -> vector<16x64xf32>
      %wt = xegpu.create_nd_tdesc %w : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
      %b = xegpu.load_nd %wt[0, 0] : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
      %c = xegpu.dpas %a, %b, %s : vector<16x64xf16>, vector<64x64xf16>, vector<16x64xf32> -> vector<16x64xf32>
      %ot = xegpu.create_nd_tdesc %out : memref<16x64xf32> -> !xegpu.tensor_desc<16x64xf32>
      xegpu.store_nd %c, %ot[0, 0] : vector<16x64xf32>, !xegpu.tensor_desc<16x64xf32>
      gpu.return
    }
  }
}

// -----

// Not applied: without `a_load_width`, when the subgroups split the rows of
// the load (sg_layout = [2, 1]), or when the load has a user other than dpas.

// CHECK-LABEL: gpu.func @no_attribute
// CHECK:         xegpu.load_nd {{.*}} : !xegpu.tensor_desc<16x64xf16> -> vector<16x64xf16>
// CHECK-LABEL: gpu.func @rows_split
// CHECK:         xegpu.load_nd {{.*}} : !xegpu.tensor_desc<16x64xf16> -> vector<16x64xf16>
// CHECK-LABEL: gpu.func @other_user
// CHECK:         xegpu.load_nd {{.*}} : !xegpu.tensor_desc<16x64xf16> -> vector<16x64xf16>
module attributes {gc.module = {kernels = {no_attribute = {sg_layout = [1, 2]}, rows_split = {a_load_width = 32 : i64, sg_layout = [2, 1]}, other_user = {a_load_width = 32 : i64, sg_layout = [1, 2]}}}, gpu.container_module} {
  gpu.module @no_attribute {
    gpu.func @no_attribute(%x: memref<16x64xf16>, %w: memref<64x64xf16>, %out: memref<16x64xf32>) kernel {
      %zero = arith.constant dense<0.000000e+00> : vector<16x64xf32>
      %xt = xegpu.create_nd_tdesc %x : memref<16x64xf16> -> !xegpu.tensor_desc<16x64xf16>
      %a = xegpu.load_nd %xt[0, 0] : !xegpu.tensor_desc<16x64xf16> -> vector<16x64xf16>
      %wt = xegpu.create_nd_tdesc %w : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
      %b = xegpu.load_nd %wt[0, 0] : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
      %c = xegpu.dpas %a, %b, %zero : vector<16x64xf16>, vector<64x64xf16>, vector<16x64xf32> -> vector<16x64xf32>
      %ot = xegpu.create_nd_tdesc %out : memref<16x64xf32> -> !xegpu.tensor_desc<16x64xf32>
      xegpu.store_nd %c, %ot[0, 0] : vector<16x64xf32>, !xegpu.tensor_desc<16x64xf32>
      gpu.return
    }
  }
  gpu.module @rows_split {
    gpu.func @rows_split(%x: memref<16x64xf16>, %w: memref<64x64xf16>, %out: memref<16x64xf32>) kernel {
      %zero = arith.constant dense<0.000000e+00> : vector<16x64xf32>
      %xt = xegpu.create_nd_tdesc %x : memref<16x64xf16> -> !xegpu.tensor_desc<16x64xf16>
      %a = xegpu.load_nd %xt[0, 0] : !xegpu.tensor_desc<16x64xf16> -> vector<16x64xf16>
      %wt = xegpu.create_nd_tdesc %w : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
      %b = xegpu.load_nd %wt[0, 0] : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
      %c = xegpu.dpas %a, %b, %zero : vector<16x64xf16>, vector<64x64xf16>, vector<16x64xf32> -> vector<16x64xf32>
      %ot = xegpu.create_nd_tdesc %out : memref<16x64xf32> -> !xegpu.tensor_desc<16x64xf32>
      xegpu.store_nd %c, %ot[0, 0] : vector<16x64xf32>, !xegpu.tensor_desc<16x64xf32>
      gpu.return
    }
  }
  gpu.module @other_user {
    gpu.func @other_user(%x: memref<16x64xf16>, %w: memref<64x64xf16>, %out: memref<16x64xf32>, %out2: memref<16x64xf16>) kernel {
      %zero = arith.constant dense<0.000000e+00> : vector<16x64xf32>
      %xt = xegpu.create_nd_tdesc %x : memref<16x64xf16> -> !xegpu.tensor_desc<16x64xf16>
      %a = xegpu.load_nd %xt[0, 0] : !xegpu.tensor_desc<16x64xf16> -> vector<16x64xf16>
      %wt = xegpu.create_nd_tdesc %w : memref<64x64xf16> -> !xegpu.tensor_desc<64x64xf16>
      %b = xegpu.load_nd %wt[0, 0] : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
      %c = xegpu.dpas %a, %b, %zero : vector<16x64xf16>, vector<64x64xf16>, vector<16x64xf32> -> vector<16x64xf32>
      %ot = xegpu.create_nd_tdesc %out : memref<16x64xf32> -> !xegpu.tensor_desc<16x64xf32>
      xegpu.store_nd %c, %ot[0, 0] : vector<16x64xf32>, !xegpu.tensor_desc<16x64xf32>
      %ot2 = xegpu.create_nd_tdesc %out2 : memref<16x64xf16> -> !xegpu.tensor_desc<16x64xf16>
      xegpu.store_nd %a, %ot2[0, 0] : vector<16x64xf16>, !xegpu.tensor_desc<16x64xf16>
      gpu.return
    }
  }
}

// -----

// The A load and its descriptor are issued first in the loop body, before the
// weight computation, right after the subview they depend on.

// CHECK-LABEL: gpu.func @hoist_a_load
// CHECK:         scf.for %[[K:[a-zA-Z0-9_]+]] =
// CHECK-NEXT:      %[[SV:[a-zA-Z0-9_]+]] = memref.subview %{{.+}}[0, %[[K]]]
// CHECK-NEXT:      %[[TD:[0-9]+]] = xegpu.create_nd_tdesc %[[SV]]
// CHECK-NEXT:      %[[A:[0-9]+]] = xegpu.load_nd %[[TD]]{{.*}}inst_data = [16, 32]
// CHECK:           arith.addf
// CHECK:           xegpu.dpas %[[A]]
module attributes {gc.module = {kernels = {hoist_a_load = {a_load_width = 32 : i64, sg_layout = [1, 2]}}}, gpu.container_module} {
  gpu.module @hoist_a_load {
    gpu.func @hoist_a_load(%x: memref<16x256xf16>, %w: memref<256x64xf16>, %out: memref<16x64xf32>) kernel {
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %c256 = arith.constant 256 : index
      %zero = arith.constant dense<0.000000e+00> : vector<16x64xf32>
      %wt = xegpu.create_nd_tdesc %w : memref<256x64xf16> -> !xegpu.tensor_desc<64x64xf16>
      %r = scf.for %k = %c0 to %c256 step %c64 iter_args(%acc = %zero) -> (vector<16x64xf32>) {
        %sv = memref.subview %x[0, %k] [16, 64] [1, 1] : memref<16x256xf16> to memref<16x64xf16, strided<[256, 1], offset: ?>>
        %b0 = xegpu.load_nd %wt[%k, 0] : !xegpu.tensor_desc<64x64xf16> -> vector<64x64xf16>
        %b = arith.addf %b0, %b0 : vector<64x64xf16>
        %xt = xegpu.create_nd_tdesc %sv : memref<16x64xf16, strided<[256, 1], offset: ?>> -> !xegpu.tensor_desc<16x64xf16>
        %a = xegpu.load_nd %xt[0, 0] : !xegpu.tensor_desc<16x64xf16> -> vector<16x64xf16>
        %c = xegpu.dpas %a, %b, %acc : vector<16x64xf16>, vector<64x64xf16>, vector<16x64xf32> -> vector<16x64xf32>
        scf.yield %c : vector<16x64xf32>
      }
      %ot = xegpu.create_nd_tdesc %out : memref<16x64xf32> -> !xegpu.tensor_desc<16x64xf32>
      xegpu.store_nd %r, %ot[0, 0] : vector<16x64xf32>, !xegpu.tensor_desc<16x64xf32>
      gpu.return
    }
  }
}
