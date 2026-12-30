// RUN: gc-opt %s --apply-padding-level --split-input-file | FileCheck %s

// An init that the payload never reads is padded to a `tensor.empty` of the
// padded shape, not to a `tensor.pad` of the destination slice. An init that
// the payload reads keeps its `tensor.pad`.

// `linalg.fill` never reads its init.

// CHECK-LABEL: func.func @fill
// CHECK-NOT:     tensor.pad
// CHECK:         %[[EMPTY:.+]] = tensor.empty() : tensor<32x64xf16>
// CHECK-NOT:     tensor.pad
// CHECK:         %[[FILL:.+]] = linalg.fill {{.*}}ins(%{{.+}} : f16) outs(%[[EMPTY]] : tensor<32x64xf16>) -> tensor<32x64xf16>
// CHECK:         tensor.extract_slice %[[FILL]][0, 0] [%{{.+}}, 64] [1, 1] : tensor<32x64xf16> to tensor<?x64xf16>
func.func @fill(%out: tensor<?x64xf16>) -> tensor<?x64xf16> {
  %cst = arith.constant 0.000000e+00 : f16
  %r = linalg.fill {gc.tiling.wg_tile_sizes = array<i64: 32, 64>}
       ins(%cst : f16) outs(%out : tensor<?x64xf16>) -> tensor<?x64xf16>
  return %r : tensor<?x64xf16>
}

// -----

// A full tile needs no padding: the init keeps its no-op pad, which folds back
// to the destination itself, so the result can still be written in place.

// CHECK-LABEL: func.func @fill_full_tile
// CHECK-SAME:    %[[OUT:[^:]+]]: tensor<32x64xf16>
// CHECK-NOT:     tensor.empty
// CHECK:         %[[P:.+]] = tensor.pad %[[OUT]] low[0, 0] high[0, 0]
// CHECK-NOT:     tensor.empty
// CHECK:         linalg.fill {{.*}}ins(%{{.+}} : f16) outs(%[[P]] : tensor<32x64xf16>)
func.func @fill_full_tile(%out: tensor<32x64xf16>) -> tensor<32x64xf16> {
  %cst = arith.constant 0.000000e+00 : f16
  %r = linalg.fill {gc.tiling.wg_tile_sizes = array<i64: 32, 64>}
       ins(%cst : f16) outs(%out : tensor<32x64xf16>) -> tensor<32x64xf16>
  return %r : tensor<32x64xf16>
}

// -----

// An elementwise generic that ignores its init: the inputs are still padded,
// the init becomes an empty tensor.

#id = affine_map<(d0, d1) -> (d0, d1)>

// CHECK-LABEL: func.func @generic_unread_init
// CHECK-SAME:    %[[A:[^:]+]]: tensor<?x64xf16>, %[[B:[^:]+]]: tensor<?x64xf16>
// CHECK-DAG:     %[[PA:.+]] = tensor.pad %[[A]] low[0, 0] high[%{{.+}}, 0]
// CHECK-DAG:     %[[PB:.+]] = tensor.pad %[[B]] low[0, 0] high[%{{.+}}, 0]
// CHECK-DAG:     %[[EMPTY:.+]] = tensor.empty() : tensor<32x64xf16>
// CHECK:         linalg.generic
// CHECK-SAME:      ins(%[[PA]], %[[PB]] : tensor<32x64xf16>, tensor<32x64xf16>)
// CHECK-SAME:      outs(%[[EMPTY]] : tensor<32x64xf16>)
func.func @generic_unread_init(%a: tensor<?x64xf16>, %b: tensor<?x64xf16>,
                               %out: tensor<?x64xf16>) -> tensor<?x64xf16> {
  %r = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]}
       ins(%a, %b : tensor<?x64xf16>, tensor<?x64xf16>) outs(%out : tensor<?x64xf16>)
       attrs = {gc.tiling.wg_tile_sizes = array<i64: 32, 64>} {
  ^bb0(%x: f16, %y: f16, %acc: f16):
    %s = arith.addf %x, %y : f16
    linalg.yield %s : f16
  } -> tensor<?x64xf16>
  return %r : tensor<?x64xf16>
}

// -----

// An elementwise generic that reads its init keeps the init pad.

#id = affine_map<(d0, d1) -> (d0, d1)>

// CHECK-LABEL: func.func @generic_read_init
// CHECK-SAME:    %[[A:[^:]+]]: tensor<?x64xf16>, %[[OUT:[^:]+]]: tensor<?x64xf16>
// CHECK-NOT:     tensor.empty
// CHECK-DAG:     %[[PA:.+]] = tensor.pad %[[A]] low[0, 0] high[%{{.+}}, 0]
// CHECK-DAG:     %[[POUT:.+]] = tensor.pad %[[OUT]] low[0, 0] high[%{{.+}}, 0]
// CHECK:         linalg.generic
// CHECK-SAME:      ins(%[[PA]] : tensor<32x64xf16>)
// CHECK-SAME:      outs(%[[POUT]] : tensor<32x64xf16>)
func.func @generic_read_init(%a: tensor<?x64xf16>, %out: tensor<?x64xf16>) -> tensor<?x64xf16> {
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
       ins(%a : tensor<?x64xf16>) outs(%out : tensor<?x64xf16>)
       attrs = {gc.tiling.wg_tile_sizes = array<i64: 32, 64>} {
  ^bb0(%x: f16, %acc: f16):
    %s = arith.addf %x, %acc : f16
    linalg.yield %s : f16
  } -> tensor<?x64xf16>
  return %r : tensor<?x64xf16>
}

// -----

// A matmul accumulates into its init, so the init pad is kept.

// CHECK-LABEL: func.func @matmul
// CHECK-SAME:    %[[A:[^:]+]]: tensor<?x64xf16>, %[[B:[^:]+]]: tensor<64x64xf16>, %[[C:[^:]+]]: tensor<?x64xf16>
// CHECK-NOT:     tensor.empty
// CHECK-DAG:     %[[PA:.+]] = tensor.pad %[[A]] low[0, 0] high[%{{.+}}, 0]
// CHECK-DAG:     %[[PC:.+]] = tensor.pad %[[C]] low[0, 0] high[%{{.+}}, 0]
// CHECK:         linalg.matmul
// CHECK-SAME:      ins(%[[PA]], %{{.+}} : tensor<32x64xf16>, tensor<64x64xf16>)
// CHECK-SAME:      outs(%[[PC]] : tensor<32x64xf16>)
func.func @matmul(%a: tensor<?x64xf16>, %b: tensor<64x64xf16>,
                  %c: tensor<?x64xf16>) -> tensor<?x64xf16> {
  %r = linalg.matmul {gc.tiling.wg_tile_sizes = array<i64: 32, 64, 64>}
       ins(%a, %b : tensor<?x64xf16>, tensor<64x64xf16>)
       outs(%c : tensor<?x64xf16>) -> tensor<?x64xf16>
  return %r : tensor<?x64xf16>
}
