// RUN: gc-opt %s --simplify-indexing-maps --split-input-file | FileCheck %s

// CHECK-DAG: #[[IDENTITY:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-LABEL: func.func @per_channel
// CHECK: linalg.broadcast {{.*}} dimensions = [2]
// CHECK: tensor.collapse_shape {{.*}} into tensor<32x64xf16>
// CHECK: linalg.generic {indexing_maps = [#[[IDENTITY]], #[[IDENTITY]]]
func.func @per_channel(%s: tensor<32x1xf16>, %o: tensor<32x64xf16>) -> tensor<32x64xf16> {
  %r = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, 0)>,
                     affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]}
    ins(%s : tensor<32x1xf16>) outs(%o : tensor<32x64xf16>) {
  ^bb0(%scale: f16, %out: f16):
    linalg.yield %scale : f16
  } -> tensor<32x64xf16>
  return %r : tensor<32x64xf16>
}

// -----

// A single indexed value is broadcast across d1 in [0, 64), allowing the
// floordiv map to become an identity map.
// CHECK-DAG: #[[ID:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-LABEL: func.func @one_group_per_tile
// CHECK-SAME: %[[W:[^:]+]]: tensor<32x64xi4>, %[[S:[^:]+]]: tensor<32x1xf16>, %[[Z:[^:]+]]: tensor<32x1xi4>
// CHECK-DAG: %[[SB:.+]] = linalg.broadcast ins(%[[S]] : tensor<32x1xf16>) outs(%{{.*}} : tensor<32x1x64xf16>) dimensions = [2]
// CHECK-DAG: %[[SC:.+]] = tensor.collapse_shape %[[SB]] {{\[}}[0], [1, 2]] : tensor<32x1x64xf16> into tensor<32x64xf16>
// CHECK-DAG: %[[ZB:.+]] = linalg.broadcast ins(%[[Z]] : tensor<32x1xi4>) outs(%{{.*}} : tensor<32x1x64xi4>) dimensions = [2]
// CHECK-DAG: %[[ZC:.+]] = tensor.collapse_shape %[[ZB]] {{\[}}[0], [1, 2]] : tensor<32x1x64xi4> into tensor<32x64xi4>
// CHECK: linalg.generic {indexing_maps = [#[[ID]], #[[ID]], #[[ID]], #[[ID]]]
// CHECK-SAME: ins(%[[W]], %[[SC]], %[[ZC]] :
func.func @one_group_per_tile(%w: tensor<32x64xi4>, %s: tensor<32x1xf16>,
                              %z: tensor<32x1xi4>, %o: tensor<32x64xf16>) -> tensor<32x64xf16> {
  %r = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1 floordiv 64)>,
                     affine_map<(d0, d1) -> (d0, d1 floordiv 64)>,
                     affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]}
    ins(%w, %s, %z : tensor<32x64xi4>, tensor<32x1xf16>, tensor<32x1xi4>) outs(%o : tensor<32x64xf16>) {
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

// -----

// Trip count 32 <= divisor 64 but the operand dim is 4, not 1 (one value per
// group): the operand does not match the tile, the map must stay untouched.
// CHECK-DAG: #[[ID:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[GRP:.+]] = affine_map<(d0, d1) -> (d0, d1 floordiv 64)>
// CHECK-LABEL: func.func @small_trip_count
// CHECK-NOT: linalg.broadcast
// CHECK: linalg.generic {indexing_maps = [#[[ID]], #[[GRP]], #[[ID]]]
func.func @small_trip_count(%w: tensor<32x32xf16>, %s: tensor<32x4xf16>,
                            %o: tensor<32x32xf16>) -> tensor<32x32xf16> {
  %r = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1 floordiv 64)>,
                     affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]}
    ins(%w, %s : tensor<32x32xf16>, tensor<32x4xf16>) outs(%o : tensor<32x32xf16>) {
  ^bb0(%in: f16, %in_s: f16, %out: f16):
    %0 = arith.mulf %in, %in_s : f16
    linalg.yield %0 : f16
  } -> tensor<32x32xf16>
  return %r : tensor<32x32xf16>
}

// -----

// Each metadata column keeps its unit group axis until it is broadcast.
// CHECK-DAG: #[[ID:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-LABEL: func.func @two_groups_per_tile
// CHECK-SAME: %[[W:[^:]+]]: tensor<32x64xf16>, %[[S:[^:]+]]: tensor<32x2xf16>
// CHECK: %[[LEFT:.+]] = tensor.extract_slice %[[S]][0, 0] [32, 1] [1, 1]
// CHECK: linalg.broadcast ins(%[[LEFT]] : tensor<32x1xf16>)
// CHECK: %[[RIGHT:.+]] = tensor.extract_slice %[[S]][0, 1] [32, 1] [1, 1]
// CHECK: linalg.broadcast ins(%[[RIGHT]] : tensor<32x1xf16>)
// CHECK: %[[C:.+]] = linalg.generic
// CHECK: %[[K:.+]] = linalg.index 1
// CHECK: arith.cmpi ult, %[[K]], %{{.*}}
// CHECK: arith.select
// CHECK: linalg.generic {indexing_maps = [#[[ID]], #[[ID]], #[[ID]]]
// CHECK-SAME: ins(%[[W]], %[[C]] : tensor<32x64xf16>, tensor<32x64xf16>)
func.func @two_groups_per_tile(%w: tensor<32x64xf16>, %s: tensor<32x2xf16>,
                               %o: tensor<32x64xf16>) -> tensor<32x64xf16> {
  %r = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1 floordiv 32)>,
                     affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]}
    ins(%w, %s : tensor<32x64xf16>, tensor<32x2xf16>) outs(%o : tensor<32x64xf16>) {
  ^bb0(%in: f16, %in_s: f16, %out: f16):
    %0 = arith.mulf %in, %in_s : f16
    linalg.yield %0 : f16
  } -> tensor<32x64xf16>
  return %r : tensor<32x64xf16>
}

// -----

// Dynamic trip count: nothing is known, the map must stay untouched.
// CHECK-DAG: #[[ID:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[GRP:.+]] = affine_map<(d0, d1) -> (d0, d1 floordiv 64)>
// CHECK-LABEL: func.func @dynamic_trip_count
// CHECK: linalg.generic {indexing_maps = [#[[ID]], #[[GRP]], #[[ID]]]
func.func @dynamic_trip_count(%w: tensor<32x?xf16>, %s: tensor<32x?xf16>,
                              %o: tensor<32x?xf16>) -> tensor<32x?xf16> {
  %r = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1 floordiv 64)>,
                     affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]}
    ins(%w, %s : tensor<32x?xf16>, tensor<32x?xf16>) outs(%o : tensor<32x?xf16>) {
  ^bb0(%in: f16, %in_s: f16, %out: f16):
    %0 = arith.mulf %in, %in_s : f16
    linalg.yield %0 : f16
  } -> tensor<32x?xf16>
  return %r : tensor<32x?xf16>
}

// -----

// The grouped axis need not be last. Three groups require two boundaries.
// CHECK-DAG: #[[ID:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-LABEL: func.func @middle_group_dim
// CHECK-DAG: %[[B1:.+]] = arith.constant 16 : index
// CHECK-DAG: %[[B2:.+]] = arith.constant 32 : index
// CHECK: tensor.extract_slice %{{.*}}[0, 0, 0] [2, 1, 8]
// CHECK: tensor.extract_slice %{{.*}}[0, 1, 0] [2, 1, 8]
// CHECK: tensor.extract_slice %{{.*}}[0, 2, 0] [2, 1, 8]
// CHECK: ^bb0(%[[A:[^:]+]]: f16, %[[B:[^:]+]]: f16, %[[C:[^:]+]]: f16,
// CHECK: %[[POS:.+]] = linalg.index 1
// CHECK: %[[M1:.+]] = arith.cmpi ult, %[[POS]], %[[B1]]
// CHECK: %[[PAIR:.+]] = arith.select %[[M1]], %[[A]], %[[B]]
// CHECK: %[[M2:.+]] = arith.cmpi ult, %[[POS]], %[[B2]]
// CHECK: %[[FULL:.+]] = arith.select %[[M2]], %[[PAIR]], %[[C]]
// CHECK: linalg.yield %[[FULL]]
// CHECK: linalg.generic {indexing_maps = [#[[ID]], #[[ID]], #[[ID]]]
func.func @middle_group_dim(%w: tensor<2x48x8xf16>, %s: tensor<2x3x8xf16>,
                            %o: tensor<2x48x8xf16>) -> tensor<2x48x8xf16> {
  %r = linalg.generic {
    indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                     affine_map<(d0, d1, d2) -> (d0, d1 floordiv 16, d2)>,
                     affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
    iterator_types = ["parallel", "parallel", "parallel"]}
    ins(%w, %s : tensor<2x48x8xf16>, tensor<2x3x8xf16>) outs(%o : tensor<2x48x8xf16>) {
  ^bb0(%in: f16, %in_s: f16, %out: f16):
    %0 = arith.mulf %in, %in_s : f16
    linalg.yield %0 : f16
  } -> tensor<2x48x8xf16>
  return %r : tensor<2x48x8xf16>
}

// -----

// Trip count 48 is not divisible by 32, so uniform broadcast expansion
// cannot represent the final partial group. The map must stay untouched.
// CHECK-DAG: #[[ID:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[GRP:.+]] = affine_map<(d0, d1) -> (d0, d1 floordiv 32)>
// CHECK-LABEL: func.func @partial_group
// CHECK-NOT: linalg.broadcast
// CHECK: linalg.generic {indexing_maps = [#[[ID]], #[[GRP]], #[[ID]]]
func.func @partial_group(%w: tensor<32x48xf16>, %s: tensor<32x2xf16>,
                         %o: tensor<32x48xf16>) -> tensor<32x48xf16> {
  %r = linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                     affine_map<(d0, d1) -> (d0, d1 floordiv 32)>,
                     affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]}
    ins(%w, %s : tensor<32x48xf16>, tensor<32x2xf16>) outs(%o : tensor<32x48xf16>) {
  ^bb0(%in: f16, %in_s: f16, %out: f16):
    %0 = arith.mulf %in, %in_s : f16
    linalg.yield %0 : f16
  } -> tensor<32x48xf16>
  return %r : tensor<32x48xf16>
}
