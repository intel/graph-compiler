// RUN: gc-opt %s --set-attention-prefetch | FileCheck %s
// RUN: gc-opt %s --set-attention-prefetch --set-attention-layouts | FileCheck %s --check-prefix=LAYOUT

// The K and V tiles are prefetched one iteration ahead through the
// descriptors of their loads. The descriptors have a static shape and no
// boundary check, so only tiles that the loop itself loads are prefetched:
// the first tile only if the loop runs, and in the loop the tile of
// min(iv + step, last iv). Prefetching past the end of K/V faults the device.

// CHECK-LABEL: gpu.func @sdpa_kernel
// CHECK-SAME:    (%{{.*}}: memref<128x64xf16>, %[[K:.*]]: memref<?x64xf16>, %[[V:.*]]: memref<?x64xf16>, %{{.*}}: memref<128x64xf16>, %[[UB:.*]]: index)
// CHECK:         %[[C0:.*]] = arith.constant 0 : index
// CHECK:         %[[RUNS:.*]] = arith.cmpi slt, %[[C0]], %[[UB]] : index
// CHECK:         scf.if %[[RUNS]] {
// CHECK:           %[[K0:.*]] = memref.subview %[[K]][%[[C0]], 0] [64, 64] [1, 1]
// CHECK:           %[[K0D:.*]] = xegpu.create_nd_tdesc %[[K0]]
// CHECK:           xegpu.prefetch_nd %[[K0D]][0, 0]
// CHECK:           %[[V0:.*]] = memref.subview %[[V]][%[[C0]], 0] [64, 64] [1, 1]
// CHECK:           %[[V0D:.*]] = xegpu.create_nd_tdesc %[[V0]]
// CHECK:           xegpu.prefetch_nd %[[V0D]][0, 0]
// CHECK:         }
// CHECK:         scf.for %[[IV:.*]] = %[[C0]] to %[[UB]] step %[[STEP:[^ ]*]]
// CHECK:           %[[SPAN:.*]] = arith.subi %[[UB]], %[[C0]] : index
// CHECK:           %[[SPAN1:.*]] = arith.subi %[[SPAN]], %{{.*}} : index
// CHECK:           %[[N:.*]] = arith.divui %[[SPAN1]], %[[STEP]] : index
// CHECK:           %[[NS:.*]] = arith.muli %[[N]], %[[STEP]] : index
// CHECK:           %[[LAST:.*]] = arith.addi %[[NS]], %[[C0]] : index
// CHECK:           %[[NEXT:.*]] = arith.addi %[[IV]], %[[STEP]] : index
// CHECK:           %[[PF:.*]] = arith.minui %[[NEXT]], %[[LAST]] : index
// CHECK:           memref.subview %[[K]][%[[PF]], 0] [64, 64] [1, 1]
// CHECK:           xegpu.prefetch_nd
// CHECK:           memref.subview %[[V]][%[[PF]], 0] [64, 64] [1, 1]
// CHECK:           xegpu.prefetch_nd
// CHECK:           xegpu.load_nd
// CHECK:           xegpu.dpas
// CHECK:           xegpu.load_nd
// CHECK:           xegpu.dpas

// The prefetches split the tile by rows across the 8 subgroups, in blocks of
// 32 f16 (64 bytes) per row.
// LAYOUT-LABEL: gpu.func @sdpa_kernel
// LAYOUT-COUNT-4: xegpu.prefetch_nd {{.*}}layout = #xegpu.layout<sg_layout = [8, 1], sg_data = [8, 64], inst_data = [8, 32]>

module attributes {gpu.container_module} {
  gpu.module @sdpa_kernel {
    gpu.func @sdpa_kernel(%q: memref<128x64xf16>, %k: memref<?x64xf16>, %v: memref<?x64xf16>, %out: memref<128x64xf16>, %ub: index) kernel attributes {known_block_size = array<i32: 128, 1, 1>} {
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
