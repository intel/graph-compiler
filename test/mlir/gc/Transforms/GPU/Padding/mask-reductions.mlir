// RUN: gc-opt %s --apply-padding-level --split-input-file | FileCheck %s

// A reduction dim that is padded up to the tile size gets a select in front of
// the combiner. @row_max (maxnumf, idempotent): the padded lanes take the init,
// read as one more input. @row_sum (addf): they take the neutral element, 0.
// @widened_max (a chain that matchReduction rejects): they keep the neutral
// element.

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>

// CHECK-LABEL: func.func @row_max
// CHECK:         linalg.generic
// CHECK-SAME:      ins(%{{[^,]+}}, %[[INIT:[^ ]+]] : tensor<128x64xf32>, tensor<128xf32>)
// CHECK-SAME:      outs(%[[INIT]] : tensor<128xf32>)
// CHECK-NEXT:    ^bb0(%[[IN:[^:]+]]: f32, %[[START:[^:]+]]: f32, %[[ACC:[^:]+]]: f32):
// CHECK:           %[[SEL:.+]] = arith.select %{{.+}}, %[[IN]], %[[START]] : f32
// CHECK:           arith.maxnumf %[[SEL]], %[[ACC]] : f32
func.func @row_max(%x: tensor<128x?xf32>, %init: tensor<128xf32>) -> tensor<128xf32> {
  %r = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<128x?xf32>) outs(%init : tensor<128xf32>)
       attrs = {gc.tiling.wg_tile_sizes = array<i64: 128, 64>} {
  ^bb0(%in: f32, %acc: f32):
    %m = arith.maxnumf %in, %acc : f32
    linalg.yield %m : f32
  } -> tensor<128xf32>
  return %r : tensor<128xf32>
}

// -----

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>

// CHECK-LABEL: func.func @row_sum
// CHECK:         linalg.generic
// CHECK-SAME:      ins(%{{[^ ]+}} : tensor<128x64xf32>)
// CHECK-NEXT:    ^bb0(%[[IN:[^:]+]]: f32, %[[ACC:[^:]+]]: f32):
// CHECK:           %[[ZERO:.+]] = arith.constant 0.000000e+00 : f32
// CHECK:           %[[SEL:.+]] = arith.select %{{.+}}, %[[IN]], %[[ZERO]] : f32
// CHECK:           arith.addf %[[SEL]], %[[ACC]] : f32
func.func @row_sum(%x: tensor<128x?xf32>, %init: tensor<128xf32>) -> tensor<128xf32> {
  %r = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<128x?xf32>) outs(%init : tensor<128xf32>)
       attrs = {gc.tiling.wg_tile_sizes = array<i64: 128, 64>} {
  ^bb0(%in: f32, %acc: f32):
    %s = arith.addf %in, %acc : f32
    linalg.yield %s : f32
  } -> tensor<128xf32>
  return %r : tensor<128xf32>
}

// -----

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>

// CHECK-LABEL: func.func @widened_max
// CHECK:         linalg.generic
// CHECK-SAME:      ins(%{{[^ ]+}} : tensor<128x64xf16>)
// CHECK-NEXT:    ^bb0(%[[IN:[^:]+]]: f16, %[[ACC:[^:]+]]: f16):
// CHECK:           %[[NAN:.+]] = arith.constant 0xFE00 : f16
// CHECK:           arith.select %{{.+}}, %[[IN]], %[[NAN]] : f16
func.func @widened_max(%x: tensor<128x?xf16>, %init: tensor<128xf16>) -> tensor<128xf16> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %r = linalg.generic {indexing_maps = [#id, #row], iterator_types = ["parallel", "reduction"]}
       ins(%x : tensor<128x?xf16>) outs(%init : tensor<128xf16>)
       attrs = {gc.tiling.wg_tile_sizes = array<i64: 128, 64>} {
  ^bb0(%in: f16, %acc: f16):
    %m = arith.maxnumf %in, %acc : f16
    %w = arith.extf %m : f16 to f32
    %wm = arith.maxnumf %w, %neg_inf : f32
    %t = arith.truncf %wm : f32 to f16
    linalg.yield %t : f16
  } -> tensor<128xf16>
  return %r : tensor<128xf16>
}
