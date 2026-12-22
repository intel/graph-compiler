// RUN: gc-opt %s --split-input-file --set-attention-prefetch | FileCheck %s
// RUN: gc-opt %s --split-input-file --set-attention-prefetch --set-attention-layouts | FileCheck %s --check-prefix=LAYOUT

// The K and V tiles are prefetched one iteration ahead. The load descriptors
// have no boundary check, so a prefetch must only touch tiles that the loop
// itself loads (a tile past the end of K/V faults the device):
//  - the pre-loop prefetch of the first tile runs only if the loop runs;
//  - the in-loop prefetch is min(iv + step, <last iv>).

// Dynamic trip count.
// CHECK-LABEL: gpu.func @dyn
// CHECK-SAME:    %[[K:[^:]*]]: memref<?x64xf16>, %[[V:[^:]*]]: memref<?x64xf16>, %{{.*}}: memref<128x64xf16>, %[[UB:[^:]*]]: index
// CHECK:         %[[RUNS:.*]] = arith.cmpi {{.*}}%[[UB]]
// CHECK:         scf.if %[[RUNS]] {
// CHECK:           memref.subview %[[K]][%[[LB:.*]], 0] [64, 64] [1, 1]
// CHECK:           xegpu.prefetch_nd
// CHECK:           memref.subview %[[V]][%[[LB]], 0] [64, 64] [1, 1]
// CHECK:           xegpu.prefetch_nd
// CHECK:         }
// CHECK:         scf.for %[[IV:.*]] = %[[LB]] to %[[UB]] step %[[STEP:[^ ]*]]
// CHECK:           %[[NEXT:.*]] = arith.addi %[[IV]], %[[STEP]] : index
// CHECK:           %[[PF:.*]] = arith.minui %[[NEXT]], %{{.*}} : index
// CHECK:           memref.subview %[[K]][%[[PF]], 0] [64, 64] [1, 1]
// CHECK:           xegpu.prefetch_nd
// CHECK:           memref.subview %[[V]][%[[PF]], 0] [64, 64] [1, 1]
// CHECK:           xegpu.prefetch_nd

// The prefetches split the tile by rows across the 8 subgroups, in blocks of
// 32 f16 (64 bytes) per row.
// LAYOUT-LABEL: gpu.func @dyn
// LAYOUT-COUNT-4: xegpu.prefetch_nd {{.*}}layout = #xegpu.layout<sg_layout = [8, 1], sg_data = [8, 64], inst_data = [8, 32]>

module attributes {gpu.container_module} {
  gpu.module @dyn {
    gpu.func @dyn(%q: memref<128x64xf16>, %k: memref<?x64xf16>, %v: memref<?x64xf16>, %out: memref<128x64xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %zero = arith.constant dense<0.000000e+00> : vector<128x64xf32>
      %q_td = xegpu.create_nd_tdesc %q : memref<128x64xf16> -> !xegpu.tensor_desc<128x64xf16>
      %q_val = xegpu.load_nd %q_td[0, 0] : !xegpu.tensor_desc<128x64xf16> -> vector<128x64xf16>
      %loop = scf.for %iv = %c0 to %ub step %c64 iter_args(%acc = %zero) -> (vector<128x64xf32>) {
        %k_tile = memref.subview %k[%iv, 0] [64, 64] [1, 1] : memref<?x64xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
        %k_td = xegpu.create_nd_tdesc %k_tile : memref<64x64xf16, strided<[64, 1], offset: ?>> -> !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
        %k_val = xegpu.load_nd %k_td[0, 0] : !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<64x64xf16>
        %k_t = vector.transpose %k_val, [1, 0] : vector<64x64xf16> to vector<64x64xf16>
        %s = xegpu.dpas %q_val, %k_t, %zero : vector<128x64xf16>, vector<64x64xf16>, vector<128x64xf32> -> vector<128x64xf32>
        %p = arith.truncf %s : vector<128x64xf32> to vector<128x64xf16>
        %v_tile = memref.subview %v[%iv, 0] [64, 64] [1, 1] : memref<?x64xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
        %v_td = xegpu.create_nd_tdesc %v_tile : memref<64x64xf16, strided<[64, 1], offset: ?>> -> !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
        %v_val = xegpu.load_nd %v_td[0, 0] : !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<64x64xf16>
        %o = xegpu.dpas %p, %v_val, %acc : vector<128x64xf16>, vector<64x64xf16>, vector<128x64xf32> -> vector<128x64xf32>
        scf.yield %o : vector<128x64xf32>
      }
      %res = arith.truncf %loop : vector<128x64xf32> to vector<128x64xf16>
      %out_td = xegpu.create_nd_tdesc %out : memref<128x64xf16> -> !xegpu.tensor_desc<128x64xf16>
      xegpu.store_nd %res, %out_td[0, 0] : vector<128x64xf16>, !xegpu.tensor_desc<128x64xf16>
      gpu.return
    }
  }
}

// -----

// ub = 192, a multiple of the step: iterations 0, 64, 128. The last
// iteration must not prefetch the tile at 192.
// CHECK-LABEL: gpu.func @ub192
// CHECK-DAG:     %[[LAST:.*]] = arith.constant 128 : index
// CHECK:         scf.for %[[IV:.*]] = %{{.*}} to %{{.*}} step %[[STEP:[^ ]*]]
// CHECK:           %[[NEXT:.*]] = arith.addi %[[IV]], %[[STEP]] : index
// CHECK:           arith.minui %[[NEXT]], %[[LAST]] : index

module attributes {gpu.container_module} {
  gpu.module @ub192 {
    gpu.func @ub192(%q: memref<128x64xf16>, %k: memref<?x64xf16>, %v: memref<?x64xf16>, %out: memref<128x64xf16>) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %ub = arith.constant 192 : index
      %zero = arith.constant dense<0.000000e+00> : vector<128x64xf32>
      %q_td = xegpu.create_nd_tdesc %q : memref<128x64xf16> -> !xegpu.tensor_desc<128x64xf16>
      %q_val = xegpu.load_nd %q_td[0, 0] : !xegpu.tensor_desc<128x64xf16> -> vector<128x64xf16>
      %loop = scf.for %iv = %c0 to %ub step %c64 iter_args(%acc = %zero) -> (vector<128x64xf32>) {
        %k_tile = memref.subview %k[%iv, 0] [64, 64] [1, 1] : memref<?x64xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
        %k_td = xegpu.create_nd_tdesc %k_tile : memref<64x64xf16, strided<[64, 1], offset: ?>> -> !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
        %k_val = xegpu.load_nd %k_td[0, 0] : !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<64x64xf16>
        %k_t = vector.transpose %k_val, [1, 0] : vector<64x64xf16> to vector<64x64xf16>
        %s = xegpu.dpas %q_val, %k_t, %zero : vector<128x64xf16>, vector<64x64xf16>, vector<128x64xf32> -> vector<128x64xf32>
        %p = arith.truncf %s : vector<128x64xf32> to vector<128x64xf16>
        %v_tile = memref.subview %v[%iv, 0] [64, 64] [1, 1] : memref<?x64xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
        %v_td = xegpu.create_nd_tdesc %v_tile : memref<64x64xf16, strided<[64, 1], offset: ?>> -> !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
        %v_val = xegpu.load_nd %v_td[0, 0] : !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<64x64xf16>
        %o = xegpu.dpas %p, %v_val, %acc : vector<128x64xf16>, vector<64x64xf16>, vector<128x64xf32> -> vector<128x64xf32>
        scf.yield %o : vector<128x64xf32>
      }
      %res = arith.truncf %loop : vector<128x64xf32> to vector<128x64xf16>
      %out_td = xegpu.create_nd_tdesc %out : memref<128x64xf16> -> !xegpu.tensor_desc<128x64xf16>
      xegpu.store_nd %res, %out_td[0, 0] : vector<128x64xf16>, !xegpu.tensor_desc<128x64xf16>
      gpu.return
    }
  }
}

// -----

// ub = 200: iterations 0, 64, 128, 192, the last prefetch is clamped to 192.
// CHECK-LABEL: gpu.func @ub200
// CHECK-DAG:     %[[LAST:.*]] = arith.constant 192 : index
// CHECK:         scf.for %[[IV:.*]] = %{{.*}} to %{{.*}} step %[[STEP:[^ ]*]]
// CHECK:           %[[NEXT:.*]] = arith.addi %[[IV]], %[[STEP]] : index
// CHECK:           arith.minui %[[NEXT]], %[[LAST]] : index

module attributes {gpu.container_module} {
  gpu.module @ub200 {
    gpu.func @ub200(%q: memref<128x64xf16>, %k: memref<?x64xf16>, %v: memref<?x64xf16>, %out: memref<128x64xf16>) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %ub = arith.constant 200 : index
      %zero = arith.constant dense<0.000000e+00> : vector<128x64xf32>
      %q_td = xegpu.create_nd_tdesc %q : memref<128x64xf16> -> !xegpu.tensor_desc<128x64xf16>
      %q_val = xegpu.load_nd %q_td[0, 0] : !xegpu.tensor_desc<128x64xf16> -> vector<128x64xf16>
      %loop = scf.for %iv = %c0 to %ub step %c64 iter_args(%acc = %zero) -> (vector<128x64xf32>) {
        %k_tile = memref.subview %k[%iv, 0] [64, 64] [1, 1] : memref<?x64xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
        %k_td = xegpu.create_nd_tdesc %k_tile : memref<64x64xf16, strided<[64, 1], offset: ?>> -> !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
        %k_val = xegpu.load_nd %k_td[0, 0] : !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<64x64xf16>
        %k_t = vector.transpose %k_val, [1, 0] : vector<64x64xf16> to vector<64x64xf16>
        %s = xegpu.dpas %q_val, %k_t, %zero : vector<128x64xf16>, vector<64x64xf16>, vector<128x64xf32> -> vector<128x64xf32>
        %p = arith.truncf %s : vector<128x64xf32> to vector<128x64xf16>
        %v_tile = memref.subview %v[%iv, 0] [64, 64] [1, 1] : memref<?x64xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
        %v_td = xegpu.create_nd_tdesc %v_tile : memref<64x64xf16, strided<[64, 1], offset: ?>> -> !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
        %v_val = xegpu.load_nd %v_td[0, 0] : !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<64x64xf16>
        %o = xegpu.dpas %p, %v_val, %acc : vector<128x64xf16>, vector<64x64xf16>, vector<128x64xf32> -> vector<128x64xf32>
        scf.yield %o : vector<128x64xf32>
      }
      %res = arith.truncf %loop : vector<128x64xf32> to vector<128x64xf16>
      %out_td = xegpu.create_nd_tdesc %out : memref<128x64xf16> -> !xegpu.tensor_desc<128x64xf16>
      xegpu.store_nd %res, %out_td[0, 0] : vector<128x64xf16>, !xegpu.tensor_desc<128x64xf16>
      gpu.return
    }
  }
}

// -----

// ub = 0: the loop does not run, so the first tile is not prefetched.
// CHECK-LABEL: gpu.func @ub0
// CHECK:         %[[RUNS:.*]] = arith.constant false
// CHECK:         scf.if %[[RUNS]] {
// CHECK:           xegpu.prefetch_nd

module attributes {gpu.container_module} {
  gpu.module @ub0 {
    gpu.func @ub0(%q: memref<128x64xf16>, %k: memref<?x64xf16>, %v: memref<?x64xf16>, %out: memref<128x64xf16>) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      %ub = arith.constant 0 : index
      %zero = arith.constant dense<0.000000e+00> : vector<128x64xf32>
      %q_td = xegpu.create_nd_tdesc %q : memref<128x64xf16> -> !xegpu.tensor_desc<128x64xf16>
      %q_val = xegpu.load_nd %q_td[0, 0] : !xegpu.tensor_desc<128x64xf16> -> vector<128x64xf16>
      %loop = scf.for %iv = %c0 to %ub step %c64 iter_args(%acc = %zero) -> (vector<128x64xf32>) {
        %k_tile = memref.subview %k[%iv, 0] [64, 64] [1, 1] : memref<?x64xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
        %k_td = xegpu.create_nd_tdesc %k_tile : memref<64x64xf16, strided<[64, 1], offset: ?>> -> !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
        %k_val = xegpu.load_nd %k_td[0, 0] : !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<64x64xf16>
        %k_t = vector.transpose %k_val, [1, 0] : vector<64x64xf16> to vector<64x64xf16>
        %s = xegpu.dpas %q_val, %k_t, %zero : vector<128x64xf16>, vector<64x64xf16>, vector<128x64xf32> -> vector<128x64xf32>
        %p = arith.truncf %s : vector<128x64xf32> to vector<128x64xf16>
        %v_tile = memref.subview %v[%iv, 0] [64, 64] [1, 1] : memref<?x64xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
        %v_td = xegpu.create_nd_tdesc %v_tile : memref<64x64xf16, strided<[64, 1], offset: ?>> -> !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>>
        %v_val = xegpu.load_nd %v_td[0, 0] : !xegpu.tensor_desc<64x64xf16, #xegpu.block_tdesc_attr<boundary_check = false>> -> vector<64x64xf16>
        %o = xegpu.dpas %p, %v_val, %acc : vector<128x64xf16>, vector<64x64xf16>, vector<128x64xf32> -> vector<128x64xf32>
        scf.yield %o : vector<128x64xf32>
      }
      %res = arith.truncf %loop : vector<128x64xf32> to vector<128x64xf16>
      %out_td = xegpu.create_nd_tdesc %out : memref<128x64xf16> -> !xegpu.tensor_desc<128x64xf16>
      xegpu.store_nd %res, %out_td[0, 0] : vector<128x64xf16>, !xegpu.tensor_desc<128x64xf16>
      gpu.return
    }
  }
}
