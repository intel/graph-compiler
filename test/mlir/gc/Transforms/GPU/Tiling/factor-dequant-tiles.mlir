// RUN: gc-opt %s --split-input-file --factor-dequant-tiles=fold-zero-point=false | FileCheck %s
// RUN: gc-opt %s --split-input-file --factor-dequant-tiles | FileCheck %s --check-prefix=FOLD

// The K loop of a grouped matmul tile with u4 weights, one quantization group
// (64) per K step: the scale of the step only depends on n.
// The f16 output is accumulated in f32, as tile-grouped-matmul produces it.

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#grp = affine_map<(d0, d1, d2) -> (d0, d1, d2 floordiv 64)>
#lhs = affine_map<(d0, d1, d2) -> (d0, d2)>
#rhs = affine_map<(d0, d1, d2) -> (d1, d2)>
#out = affine_map<(d0, d1, d2) -> (d0, d1)>
#id2 = affine_map<(d0, d1) -> (d0, d1)>

// CHECK-DAG:   #[[ID3:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG:   #[[ID2:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG:   #[[COL:.+]] = affine_map<(d0, d1) -> (d1)>
// CHECK-LABEL: func.func @dequant_k_loop
// CHECK-SAME:    (%[[X:.+]]: tensor<?x2048xf16>, %[[W:.+]]: tensor<256x512x2048xi4>, %[[S:.+]]: tensor<256x512x32xf16>, %[[Z:.+]]: tensor<256x512x32xi4>, %[[OUT:[^:]+]]: tensor<?x64xf16>, %[[ROWS:[^:]+]]: index
//                The ops around the loop are left alone.
// CHECK:         %[[INIT:.+]] = linalg.generic {{.*}} outs(%{{.+}} : tensor<?x64xf32>)
// CHECK-NEXT:    ^bb0
// CHECK-NEXT:      arith.extf
// CHECK:         %[[LOOP:.+]] = scf.for %[[K:.+]] = %{{.+}} to %{{.+}} step %{{.+}} iter_args(%[[ACC:.+]] = %[[INIT]]) -> (tensor<?x64xf32>) {
// CHECK:           %[[XS:.+]] = tensor.extract_slice %[[X]]
// CHECK:           %[[WS:.+]] = tensor.extract_slice %[[W]]
// CHECK:           %[[SS:.+]] = tensor.extract_slice %[[S]]{{.*}} to tensor<1x64x1xf16>
// CHECK:           %[[ZS:.+]] = tensor.extract_slice %[[Z]]{{.*}} to tensor<1x64x1xi4>
//                  The scale, in the shape of its operand tile, then 1-D.
// CHECK:           %[[S32:.+]] = linalg.generic {indexing_maps = [#[[ID3]], #[[ID3]]], {{.*}}} ins(%[[SS]] : tensor<1x64x1xf16>) outs(%{{.+}} : tensor<1x64x1xf32>) attrs = {gc.tiling.wg_tile_sizes = array<i64: 1, 64, 1>}
// CHECK:             arith.extf
// CHECK:           %[[SROW:.+]] = tensor.collapse_shape %[[S32]] {{\[}}[0, 1, 2]] : tensor<1x64x1xf32> into tensor<64xf32>
//                  The weights w - z, without the scale.
// CHECK:           %[[Q:.+]] = linalg.generic {{.*}} ins(%[[WS]], %[[SS]], %[[ZS]] : {{.*}}) outs(%{{.+}} : tensor<1x64x64xf16>) attrs = {gc.tiling.wg_tile_sizes = array<i64: 1, 64, 64>}
// CHECK:             arith.subi
// CHECK:             %[[QV:.+]] = arith.sitofp
// CHECK-NEXT:        linalg.yield %[[QV]] : f16
// CHECK:           %[[RHS:.+]] = tensor.extract_slice %[[Q]][0, 0, 0] [1, 64, 64] [1, 1, 1] : tensor<1x64x64xf16> to tensor<64x64xf16>
// CHECK:           %[[ACCS:.+]] = tensor.extract_slice %[[ACC]][0, 0] [%[[ROWS]], 64] [1, 1] : tensor<?x64xf32> to tensor<?x64xf32>
// CHECK:           %[[ZERO:.+]] = linalg.fill {gc.tiling.wg_tile_sizes = array<i64: 32, 64>} ins(%{{.+}} : f32) outs(%{{.+}} : tensor<?x64xf32>)
// CHECK-NEXT:      %[[P:.+]] = linalg.matmul {{.*}}gc.tiling.wg_tile_sizes = array<i64: 32, 64, 64>{{.*}} ins(%[[XS]], %[[RHS]] : tensor<?x64xf16>, tensor<64x64xf16>) outs(%[[ZERO]] : tensor<?x64xf32>)
// CHECK-NEXT:      %[[NEW:.+]] = linalg.generic {indexing_maps = [#[[ID2]], #[[COL]], #[[ID2]]], {{.*}}} ins(%[[P]], %[[SROW]] : tensor<?x64xf32>, tensor<64xf32>) outs(%[[ACCS]] : tensor<?x64xf32>) attrs = {gc.tiling.wg_tile_sizes = array<i64: 32, 64>}
// CHECK:             math.fma
// CHECK:           %[[INS:.+]] = tensor.insert_slice %[[NEW]] into %[[ACC]]
// CHECK:           scf.yield %[[INS]] : tensor<?x64xf32>
// CHECK:         }
// CHECK:         %[[RES:.+]] = linalg.generic {{.*}} ins(%[[LOOP]] : tensor<?x64xf32>) outs(%{{.+}} : tensor<?x64xf16>)
// CHECK:           arith.truncf
// CHECK:         return %[[RES]]
// With fold-zero-point, the weights are 1536 + w (an integer or with 0x6600),
// and the contraction starts at x * -(1536 + z), z broadcast along k.
// FOLD-LABEL: func.func @dequant_k_loop
// FOLD:         scf.for
// FOLD:           %[[ZS:.+]] = tensor.extract_slice %{{.+}} to tensor<1x64x1xi4>
// FOLD:           %[[Q:.+]] = linalg.generic {{.*}} outs(%{{.+}} : tensor<1x64x64xf16>)
// FOLD:             %[[WI:.+]] = arith.extui %{{.+}} : i4 to i16
// FOLD:             %[[B1:.+]] = arith.constant 26112 : i16
// FOLD:             %[[WB:.+]] = arith.ori %[[WI]], %[[B1]] : i16
// FOLD:             %[[WF:.+]] = arith.bitcast %[[WB]] : i16 to f16
// FOLD-NEXT:        linalg.yield %[[WF]] : f16
// FOLD:           %[[ZN:.+]] = linalg.generic {{.*}} ins(%[[ZS]] : tensor<1x64x1xi4>) outs(%{{.+}} : tensor<1x64x1xf16>)
// FOLD:             arith.ori
// FOLD:             arith.bitcast
// FOLD:             arith.negf
// FOLD:           %[[ZROW:.+]] = tensor.collapse_shape %[[ZN]] {{\[}}[0, 1, 2]] : tensor<1x64x1xf16> into tensor<64xf16>
// FOLD:           %[[ZB:.+]] = linalg.generic {{.*}} ins(%[[ZROW]] : tensor<64xf16>) outs(%{{.+}} : tensor<1x64x64xf16>)
// FOLD:           %[[ZERO:.+]] = linalg.fill {{.*}} outs(%{{.+}} : tensor<?x64xf32>)
// FOLD:           %[[ZRHS:.+]] = tensor.extract_slice %[[ZB]][0, 0, 0] [1, 64, 64] [1, 1, 1]
// FOLD:           %[[START:.+]] = linalg.matmul {{.*}} ins(%{{.+}}, %[[ZRHS]] : {{.*}}) outs(%[[ZERO]] : tensor<?x64xf32>)
// FOLD:           %[[P:.+]] = linalg.matmul {{.*}} outs(%[[START]] : tensor<?x64xf32>)
// FOLD:           math.fma
func.func @dequant_k_loop(%x: tensor<?x2048xf16>, %w: tensor<256x512x2048xi4>,
                          %s: tensor<256x512x32xf16>, %z: tensor<256x512x32xi4>,
                          %out: tensor<?x64xf16>, %rows: index, %row0: index,
                          %e: index, %n0: index) -> tensor<?x64xf16> {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c2048 = arith.constant 2048 : index
  %cst = arith.constant 0.000000e+00 : f16
  %fill = linalg.fill {gc.tiling.wg_tile_sizes = array<i64: 32, 64>} ins(%cst : f16) outs(%out : tensor<?x64xf16>) -> tensor<?x64xf16>
  %e32 = tensor.empty(%rows) : tensor<?x64xf32>
  %init = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%fill : tensor<?x64xf16>) outs(%e32 : tensor<?x64xf32>) attrs = {gc.tiling.wg_tile_sizes = array<i64: 32, 64>} {
  ^bb0(%i: f16, %o: f32):
    %v = arith.extf %i : f16 to f32
    linalg.yield %v : f32
  } -> tensor<?x64xf32>
  %loop = scf.for %k = %c0 to %c2048 step %c64 iter_args(%acc = %init) -> (tensor<?x64xf32>) {
    %xs = tensor.extract_slice %x[%row0, %k] [%rows, 64] [1, 1] : tensor<?x2048xf16> to tensor<?x64xf16>
    %ws = tensor.extract_slice %w[%e, %n0, %k] [1, 64, 64] [1, 1, 1] : tensor<256x512x2048xi4> to tensor<1x64x64xi4>
    %g = affine.apply affine_map<(d0) -> (d0 floordiv 64)>(%k)
    %ss = tensor.extract_slice %s[%e, %n0, %g] [1, 64, 1] [1, 1, 1] : tensor<256x512x32xf16> to tensor<1x64x1xf16>
    %zs = tensor.extract_slice %z[%e, %n0, %g] [1, 64, 1] [1, 1, 1] : tensor<256x512x32xi4> to tensor<1x64x1xi4>
    %empty = tensor.empty() : tensor<1x64x64xf16>
    %deq = linalg.generic {indexing_maps = [#id3, #grp, #grp, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
        ins(%ws, %ss, %zs : tensor<1x64x64xi4>, tensor<1x64x1xf16>, tensor<1x64x1xi4>) outs(%empty : tensor<1x64x64xf16>)
        attrs = {gc.tiling.wg_tile_sizes = array<i64: 1, 64, 64>} {
    ^bb0(%in: i4, %sc: f16, %zp: i4, %o: f16):
      %0 = arith.extui %in : i4 to i32
      %1 = arith.extui %zp : i4 to i32
      %2 = arith.subi %0, %1 : i32
      %3 = arith.sitofp %2 : i32 to f16
      %4 = arith.mulf %3, %sc : f16
      linalg.yield %4 : f16
    } -> tensor<1x64x64xf16>
    %b = tensor.extract_slice %deq[0, 0, 0] [1, 64, 64] [1, 1, 1] : tensor<1x64x64xf16> to tensor<64x64xf16>
    %accs = tensor.extract_slice %acc[0, 0] [%rows, 64] [1, 1] : tensor<?x64xf32> to tensor<?x64xf32>
    %mm = linalg.matmul indexing_maps = [#lhs, #rhs, #out] {gc.tiling.level = 1 : i8, gc.tiling.wg_tile_sizes = array<i64: 32, 64, 64>}
        ins(%xs, %b : tensor<?x64xf16>, tensor<64x64xf16>) outs(%accs : tensor<?x64xf32>) -> tensor<?x64xf32>
    %ins = tensor.insert_slice %mm into %acc[0, 0] [%rows, 64] [1, 1] : tensor<?x64xf32> into tensor<?x64xf32>
    scf.yield %ins : tensor<?x64xf32>
  } {gc.tiling.level = 1 : i8}
  %res = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%loop : tensor<?x64xf32>) outs(%fill : tensor<?x64xf16>) attrs = {gc.tiling.wg_tile_sizes = array<i64: 32, 64>} {
  ^bb0(%i: f32, %o: f16):
    %v = arith.truncf %i : f32 to f16
    linalg.yield %v : f16
  } -> tensor<?x64xf16>

  return %res : tensor<?x64xf16>
}

// -----

// A K step of 128 covers two quantization groups: the scale changes along k
// inside the step, so the loop is left alone.

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#grp = affine_map<(d0, d1, d2) -> (d0, d1, d2 floordiv 64)>
#lhs = affine_map<(d0, d1, d2) -> (d0, d2)>
#rhs = affine_map<(d0, d1, d2) -> (d1, d2)>
#out = affine_map<(d0, d1, d2) -> (d0, d1)>

// CHECK-LABEL: func.func @two_groups_per_step
// CHECK:         scf.for {{.*}} -> (tensor<32x64xf32>)
// CHECK:           arith.mulf
// CHECK:           linalg.matmul
// CHECK-NOT:       math.fma
func.func @two_groups_per_step(%x: tensor<32x2048xf16>, %w: tensor<512x2048xi4>,
                               %s: tensor<512x32xf16>, %init: tensor<32x64xf32>,
                               %n0: index) -> tensor<32x64xf32> {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c2048 = arith.constant 2048 : index
  %res = scf.for %k = %c0 to %c2048 step %c128 iter_args(%acc = %init) -> (tensor<32x64xf32>) {
    %xs = tensor.extract_slice %x[0, %k] [32, 128] [1, 1] : tensor<32x2048xf16> to tensor<32x128xf16>
    %ws = tensor.extract_slice %w[%n0, %k] [64, 128] [1, 1] : tensor<512x2048xi4> to tensor<64x128xi4>
    %g = affine.apply affine_map<(d0) -> (d0 floordiv 64)>(%k)
    %ss = tensor.extract_slice %s[%n0, %g] [64, 2] [1, 1] : tensor<512x32xf16> to tensor<64x2xf16>
    %empty = tensor.empty() : tensor<64x128xf16>
    %deq = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1 floordiv 64)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
        ins(%ws, %ss : tensor<64x128xi4>, tensor<64x2xf16>) outs(%empty : tensor<64x128xf16>) {
    ^bb0(%in: i4, %sc: f16, %o: f16):
      %0 = arith.extui %in : i4 to i32
      %1 = arith.uitofp %0 : i32 to f16
      %2 = arith.mulf %1, %sc : f16
      linalg.yield %2 : f16
    } -> tensor<64x128xf16>
    %mm = linalg.matmul indexing_maps = [#lhs, #rhs, #out]
        ins(%xs, %deq : tensor<32x128xf16>, tensor<64x128xf16>) outs(%acc : tensor<32x64xf32>) -> tensor<32x64xf32>
    scf.yield %mm : tensor<32x64xf32>
  }
  return %res : tensor<32x64xf32>
}

// -----

// Two-dimensional weights without a zero point, accumulated directly into the
// iter_arg: the scale is applied after the matmul.

#lhs = affine_map<(d0, d1, d2) -> (d0, d2)>
#rhs = affine_map<(d0, d1, d2) -> (d1, d2)>
#out = affine_map<(d0, d1, d2) -> (d0, d1)>

// FOLD-LABEL: func.func @no_zero_point
// FOLD-NOT:     arith.ori
// CHECK-LABEL: func.func @no_zero_point
// CHECK-SAME:    %[[INIT:[^:]+]]: tensor<32x64xf32>
// CHECK-NOT:     arith.extf
// CHECK:         %[[LOOP:.+]] = scf.for {{.*}} iter_args(%[[ACC:.+]] = %[[INIT]]) -> (tensor<32x64xf32>)
// CHECK:           %[[SROW:.+]] = tensor.collapse_shape %{{.+}} {{\[}}[0, 1]] : tensor<64x1xf32> into tensor<64xf32>
// CHECK:           %[[P:.+]] = linalg.matmul {{.*}} outs(%{{.+}} : tensor<32x64xf32>)
// CHECK:           %[[NEW:.+]] = linalg.generic {{.*}} ins(%[[P]], %[[SROW]] : tensor<32x64xf32>, tensor<64xf32>) outs(%[[ACC]] : tensor<32x64xf32>)
// CHECK:             math.fma
// CHECK:           scf.yield %[[NEW]] : tensor<32x64xf32>
// CHECK-NOT:     arith.truncf
// CHECK:         return %[[LOOP]]
func.func @no_zero_point(%x: tensor<32x2048xf16>, %w: tensor<512x2048xi4>,
                           %s: tensor<512x32xf16>, %init: tensor<32x64xf32>,
                           %n0: index) -> tensor<32x64xf32> {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c2048 = arith.constant 2048 : index
  %res = scf.for %k = %c0 to %c2048 step %c64 iter_args(%acc = %init) -> (tensor<32x64xf32>) {
    %xs = tensor.extract_slice %x[0, %k] [32, 64] [1, 1] : tensor<32x2048xf16> to tensor<32x64xf16>
    %ws = tensor.extract_slice %w[%n0, %k] [64, 64] [1, 1] : tensor<512x2048xi4> to tensor<64x64xi4>
    %g = affine.apply affine_map<(d0) -> (d0 floordiv 64)>(%k)
    %ss = tensor.extract_slice %s[%n0, %g] [64, 1] [1, 1] : tensor<512x32xf16> to tensor<64x1xf16>
    %empty = tensor.empty() : tensor<64x64xf16>
    %deq = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1 floordiv 64)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
        ins(%ws, %ss : tensor<64x64xi4>, tensor<64x1xf16>) outs(%empty : tensor<64x64xf16>) {
    ^bb0(%in: i4, %sc: f16, %o: f16):
      %0 = arith.extui %in : i4 to i32
      %1 = arith.uitofp %0 : i32 to f16
      %2 = arith.mulf %1, %sc : f16
      linalg.yield %2 : f16
    } -> tensor<64x64xf16>
    %mm = linalg.matmul indexing_maps = [#lhs, #rhs, #out]
        ins(%xs, %deq : tensor<32x64xf16>, tensor<64x64xf16>) outs(%acc : tensor<32x64xf32>) -> tensor<32x64xf32>
    scf.yield %mm : tensor<32x64xf32>
  }
  return %res : tensor<32x64xf32>
}

// -----

// An f16 accumulator: the partial sums would be rounded to f16 before they
// are scaled, so the loop is left alone.

#lhs = affine_map<(d0, d1, d2) -> (d0, d2)>
#rhs = affine_map<(d0, d1, d2) -> (d1, d2)>
#out = affine_map<(d0, d1, d2) -> (d0, d1)>

// FOLD-LABEL: func.func @f16_accumulator
// CHECK-LABEL: func.func @f16_accumulator
// CHECK:         scf.for {{.*}} -> (tensor<32x64xf16>)
// CHECK:           arith.mulf
// CHECK:           linalg.matmul
// CHECK-NOT:       math.fma
func.func @f16_accumulator(%x: tensor<32x2048xf16>, %w: tensor<512x2048xi4>,
                           %s: tensor<512x32xf16>, %init: tensor<32x64xf16>,
                           %n0: index) -> tensor<32x64xf16> {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c2048 = arith.constant 2048 : index
  %res = scf.for %k = %c0 to %c2048 step %c64 iter_args(%acc = %init) -> (tensor<32x64xf16>) {
    %xs = tensor.extract_slice %x[0, %k] [32, 64] [1, 1] : tensor<32x2048xf16> to tensor<32x64xf16>
    %ws = tensor.extract_slice %w[%n0, %k] [64, 64] [1, 1] : tensor<512x2048xi4> to tensor<64x64xi4>
    %g = affine.apply affine_map<(d0) -> (d0 floordiv 64)>(%k)
    %ss = tensor.extract_slice %s[%n0, %g] [64, 1] [1, 1] : tensor<512x32xf16> to tensor<64x1xf16>
    %empty = tensor.empty() : tensor<64x64xf16>
    %deq = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1 floordiv 64)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
        ins(%ws, %ss : tensor<64x64xi4>, tensor<64x1xf16>) outs(%empty : tensor<64x64xf16>) {
    ^bb0(%in: i4, %sc: f16, %o: f16):
      %0 = arith.extui %in : i4 to i32
      %1 = arith.uitofp %0 : i32 to f16
      %2 = arith.mulf %1, %sc : f16
      linalg.yield %2 : f16
    } -> tensor<64x64xf16>
    %mm = linalg.matmul indexing_maps = [#lhs, #rhs, #out]
        ins(%xs, %deq : tensor<32x64xf16>, tensor<64x64xf16>) outs(%acc : tensor<32x64xf16>) -> tensor<32x64xf16>
    scf.yield %mm : tensor<32x64xf16>
  }
  return %res : tensor<32x64xf16>
}

// -----

// The rewrite does not need a K loop: a single step into any f32 init is
// rewritten as well.

#lhs = affine_map<(d0, d1, d2) -> (d0, d2)>
#rhs = affine_map<(d0, d1, d2) -> (d1, d2)>
#out = affine_map<(d0, d1, d2) -> (d0, d1)>

// CHECK-LABEL: func.func @no_loop
// CHECK-SAME:    %[[INIT:[^:]+]]: tensor<32x64xf32>
// CHECK:         %[[SROW:.+]] = tensor.collapse_shape %{{.+}} {{\[}}[0, 1]] : tensor<64x1xf32> into tensor<64xf32>
// CHECK:         %[[P:.+]] = linalg.matmul
// CHECK:         %[[NEW:.+]] = linalg.generic {{.*}} ins(%[[P]], %[[SROW]] : tensor<32x64xf32>, tensor<64xf32>) outs(%[[INIT]] : tensor<32x64xf32>)
// CHECK:           math.fma
// CHECK:         return %[[NEW]]
func.func @no_loop(%x: tensor<32x64xf16>, %w: tensor<64x64xi4>,
                   %s: tensor<64x1xf16>, %init: tensor<32x64xf32>) -> tensor<32x64xf32> {
  %empty = tensor.empty() : tensor<64x64xf16>
  %deq = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, 0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
      ins(%w, %s : tensor<64x64xi4>, tensor<64x1xf16>) outs(%empty : tensor<64x64xf16>) {
  ^bb0(%in: i4, %sc: f16, %o: f16):
    %0 = arith.extui %in : i4 to i32
    %1 = arith.uitofp %0 : i32 to f16
    %2 = arith.mulf %1, %sc : f16
    linalg.yield %2 : f16
  } -> tensor<64x64xf16>
  %mm = linalg.matmul indexing_maps = [#lhs, #rhs, #out]
      ins(%x, %deq : tensor<32x64xf16>, tensor<64x64xf16>) outs(%init : tensor<32x64xf32>) -> tensor<32x64xf32>
  return %mm : tensor<32x64xf32>
}
