// RUN: gc-opt %s --gpu-dev-props --tile-contract --tile-grouped-matmul --split-input-file | FileCheck %s

// Without 'max_group_size' the row loop runs over all rows of 'lhs'. Every
// tile covers one expert: its rows are clamped to the expert's group, which is
// read from 'offsets', and the tile itself is a plain linalg.matmul with the
// expert's weight matrix.

#mapL = affine_map<(e, m, n, k) -> (m, k)>
#mapW = affine_map<(e, m, n, k) -> (e, n, k)>
#mapO = affine_map<(e, m, n, k) -> (e)>
#mapR = affine_map<(e, m, n, k) -> (m, n)>

//                Maps of the plain matmul: out[m, n] += lhs[m, k] * wei[n, k].
// CHECK-DAG:   #[[MAP_A:.+]] = affine_map<(d0, d1, d2) -> (d0, d2)>
// CHECK-DAG:   #[[MAP_B:.+]] = affine_map<(d0, d1, d2) -> (d1, d2)>
// CHECK-DAG:   #[[MAP_C:.+]] = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-LABEL: func.func @grouped_matmul
// CHECK-SAME:    %[[LHS:[^:]+]]: tensor<?x256xf16>, %[[WEI:[^:]+]]: tensor<8x512x256xf16>, %[[OFFS:[^:]+]]: tensor<8xi32>
//                The work-group loop is ordered (n, m, expert): the column tiles
//                go to block x.
// CHECK:         scf.forall (%[[N:[^,]+]], %[[M:[^,]+]], %[[E:[^)]+]]) = (0, 0, 0) to (512, %[[TOTAL:[^,]+]], 8) step ([[#TN:]], [[#TM:]], 1)
// CHECK-SAME:      shared_outs(%[[OUT:[^ ]+]] = %{{[^)]+}})
//                  The tile's rows, clamped to the bounds of the row loop.
// CHECK:           %[[TILE:.+]] = affine.min {{.*}}(%[[M]])[%[[TOTAL]]]
//                  Group range: start = e == 0 ? 0 : offsets[e - 1], end = offsets[e].
// CHECK:           %[[FIRST:.+]] = arith.cmpi eq, %[[E]], %{{.+}}
// CHECK:           %[[PREV_IDX:.+]] = arith.select %[[FIRST]], %{{.+}}, %{{.+}}
// CHECK:           %[[PREV_I32:.+]] = tensor.extract %[[OFFS]][%[[PREV_IDX]]]
// CHECK:           %[[PREV:.+]] = arith.index_cast %[[PREV_I32]]
// CHECK:           %[[START:.+]] = arith.select %[[FIRST]], %{{.+}}, %[[PREV]]
// CHECK:           %[[END_I32:.+]] = tensor.extract %[[OFFS]][%[[E]]]
// CHECK:           %[[END:.+]] = arith.index_cast %[[END_I32]]
//                  row0 = min(start + m, end), size = clamp(tile, 0, end - row0).
// CHECK:           %[[ABS:.+]] = arith.addi %[[START]], %[[M]]
// CHECK:           %[[ROW0:.+]] = arith.minsi %[[ABS]], %[[END]]
// CHECK:           %[[AVAIL:.+]] = arith.subi %[[END]], %[[ROW0]]
// CHECK:           %[[CLAMPED:.+]] = arith.minsi %[[TILE]], %[[AVAIL]]
// CHECK:           %[[SIZE:.+]] = arith.maxsi {{.*}}%[[CLAMPED]]
// CHECK:           %[[OUT_T:.+]] = tensor.extract_slice %[[OUT]][%[[ROW0]], %[[N]]] [%[[SIZE]], [[#TN]]] [1, 1]
// CHECK:           %[[INIT16:.+]] = linalg.fill {{.*}} outs(%[[OUT_T]]
// CHECK:           %[[INIT:.+]] = linalg.generic {{.*}} ins(%[[INIT16]] : tensor<?x[[#TN]]xf16>) outs(%{{.+}} : tensor<?x[[#TN]]xf32>)
// CHECK:             arith.extf {{.*}} : f16 to f32
//                  The K loop of the plain matmul.
// CHECK:           %[[ACC:.+]] = scf.for %[[K:[^ ]+]] = %{{.+}} to %{{.+}} step %{{.+}} iter_args(%{{[^ ]+}} = %[[INIT]]) -> (tensor<?x[[#TN]]xf32>)
//                  Consecutive WG/SG slices are merged; the expert dim is dropped.
// CHECK:             tensor.extract_slice %[[LHS]][%[[ROW0]], %[[K]]] [%[[SIZE]], 64] [1, 1]
// CHECK:             tensor.extract_slice %[[WEI]][%[[E]], %[[N]], %[[K]]] [1, [[#TN]], 64] [1, 1, 1]
// CHECK-SAME:          : tensor<8x512x256xf16> to tensor<[[#TN]]x64xf16>
// CHECK:             linalg.matmul indexing_maps = [#[[MAP_A]], #[[MAP_B]], #[[MAP_C]]]
// CHECK-SAME:          gc.tiling.level = 1
// CHECK-SAME:          gc.tiling.wg_tile_sizes = array<i64: [[#TM]], [[#TN]], 64>
// CHECK-SAME:          -> tensor<?x[[#TN]]xf32>
// CHECK-NOT:       arith.truncf
// CHECK:           } {gc.tiling.level = 1 : i8}
// CHECK:           %[[RES:.+]] = linalg.generic {{.*}} ins(%[[ACC]] : tensor<?x[[#TN]]xf32>)
// CHECK:             arith.truncf {{.*}} : f32 to f16
// CHECK:           scf.forall.in_parallel
// CHECK:             tensor.parallel_insert_slice %[[RES]] into %[[OUT]][%{{.+}}, %[[N]]] [%{{.+}}, [[#TN]]] [1, 1]
// CHECK-NOT:     linalgx.grouped_matmul
func.func @grouped_matmul(%lhs: tensor<?x256xf16>, %wei: tensor<8x512x256xf16>, %offs: tensor<8xi32>) -> tensor<?x512xf16> {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.000000e+00 : f16
  %total = tensor.dim %lhs, %c0 : tensor<?x256xf16>
  %0 = tensor.empty(%total) : tensor<?x512xf16>
  %1 = linalg.fill ins(%cst : f16) outs(%0 : tensor<?x512xf16>) -> tensor<?x512xf16>
  %2 = linalgx.grouped_matmul <{indexing_maps = [#mapL, #mapW, #mapO, #mapR]}>
       ins(%lhs, %wei, %offs : tensor<?x256xf16>, tensor<8x512x256xf16>, tensor<8xi32>)
       outs(%1 : tensor<?x512xf16>) -> tensor<?x512xf16>
  return %2 : tensor<?x512xf16>
}

// -----

// With 'max_group_size' the row loop only runs up to the hint.

#mapL = affine_map<(e, m, n, k) -> (m, k)>
#mapW = affine_map<(e, m, n, k) -> (e, n, k)>
#mapO = affine_map<(e, m, n, k) -> (e)>
#mapR = affine_map<(e, m, n, k) -> (m, n)>

// CHECK-LABEL: func.func @grouped_matmul_max_group_size
// CHECK-SAME:    %{{[^:]+}}: tensor<?x256xf16>, %{{[^:]+}}: tensor<8x512x256xf16>, %{{[^:]+}}: tensor<8xi32>, %[[MAX:[^:]+]]: index
// CHECK:         scf.forall (%{{[^,]+}}, %[[M:[^,]+]], %{{[^)]+}}) = (0, 0, 0) to (512, %[[MAX]], 8) step ({{[0-9]+}}, {{[0-9]+}}, 1)
// CHECK:           affine.min {{.*}}(%[[M]])[%[[MAX]]]
// CHECK:           linalg.matmul
// CHECK-NOT:     linalgx.grouped_matmul
func.func @grouped_matmul_max_group_size(%lhs: tensor<?x256xf16>, %wei: tensor<8x512x256xf16>, %offs: tensor<8xi32>, %max: index) -> tensor<?x512xf16> {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.000000e+00 : f16
  %total = tensor.dim %lhs, %c0 : tensor<?x256xf16>
  %0 = tensor.empty(%total) : tensor<?x512xf16>
  %1 = linalg.fill ins(%cst : f16) outs(%0 : tensor<?x512xf16>) -> tensor<?x512xf16>
  %2 = linalgx.grouped_matmul <{indexing_maps = [#mapL, #mapW, #mapO, #mapR]}>
       ins(%lhs, %wei, %offs : tensor<?x256xf16>, tensor<8x512x256xf16>, tensor<8xi32>)
       max_group_size(%max)
       outs(%1 : tensor<?x512xf16>) -> tensor<?x512xf16>
  return %2 : tensor<?x512xf16>
}

// -----

// Two grouped matmuls use the same row boundaries and tokens, but different
// weights.
// Their workgroup and K loops can share a single iteration space.
#mapL = affine_map<(e, m, n, k) -> (m, k)>
#mapW = affine_map<(e, m, n, k) -> (e, n, k)>
#mapO = affine_map<(e, m, n, k) -> (e)>
#mapR = affine_map<(e, m, n, k) -> (m, n)>

// CHECK-LABEL: func.func @sibling_grouped_matmul(
// CHECK-SAME: attributes {gc.num_kernels = 1 : i32}
// CHECK: = scf.forall (
// CHECK: = scf.for
// CHECK: linalg.matmul
// CHECK: linalg.matmul
// CHECK: scf.yield
// CHECK-NOT: = scf.for
// CHECK: scf.forall.in_parallel
// CHECK-NOT: = scf.forall (
// CHECK: return
func.func @sibling_grouped_matmul(
    %lhs: tensor<?x256xf16>, %w0: tensor<8x512x256xf16>,
    %w1: tensor<8x512x256xf16>, %offs: tensor<8xi32>)
    -> (tensor<?x512xf16>, tensor<?x512xf16>) {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.000000e+00 : f16
  %total = tensor.dim %lhs, %c0 : tensor<?x256xf16>
  %dst0 = tensor.empty(%total) : tensor<?x512xf16>
  %dst1 = tensor.empty(%total) : tensor<?x512xf16>
  %init0 = linalg.fill ins(%zero : f16) outs(%dst0 : tensor<?x512xf16>) -> tensor<?x512xf16>
  %init1 = linalg.fill ins(%zero : f16) outs(%dst1 : tensor<?x512xf16>) -> tensor<?x512xf16>
  %a = linalgx.grouped_matmul <{indexing_maps = [#mapL, #mapW, #mapO, #mapR]}>
       ins(%lhs, %w0, %offs : tensor<?x256xf16>, tensor<8x512x256xf16>, tensor<8xi32>)
       outs(%init0 : tensor<?x512xf16>) -> tensor<?x512xf16>
  %b = linalgx.grouped_matmul <{indexing_maps = [#mapL, #mapW, #mapO, #mapR]}>
       ins(%lhs, %w1, %offs : tensor<?x256xf16>, tensor<8x512x256xf16>, tensor<8xi32>)
       outs(%init1 : tensor<?x512xf16>) -> tensor<?x512xf16>
  return %a, %b : tensor<?x512xf16>, tensor<?x512xf16>
}

// -----

// Sharing weights is sufficient when both ops use the same offsets.
#mapL = affine_map<(e, m, n, k) -> (m, k)>
#mapW = affine_map<(e, m, n, k) -> (e, n, k)>
#mapO = affine_map<(e, m, n, k) -> (e)>
#mapR = affine_map<(e, m, n, k) -> (m, n)>

// CHECK-LABEL: func.func @sibling_shared_weights(
// CHECK-SAME: attributes {gc.num_kernels = 1 : i32}
// CHECK: = scf.forall (
// CHECK: = scf.for
// CHECK: linalg.matmul
// CHECK: linalg.matmul
// CHECK-NOT: = scf.for
// CHECK: scf.forall.in_parallel
// CHECK-NOT: = scf.forall (
// CHECK: return
func.func @sibling_shared_weights(
    %lhs0: tensor<?x256xf16>, %lhs1: tensor<?x256xf16>,
    %wei: tensor<8x512x256xf16>, %offs: tensor<8xi32>, %max: index)
    -> (tensor<?x512xf16>, tensor<?x512xf16>) {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.000000e+00 : f16
  %total = tensor.dim %lhs0, %c0 : tensor<?x256xf16>
  %dst0 = tensor.empty(%total) : tensor<?x512xf16>
  %dst1 = tensor.empty(%total) : tensor<?x512xf16>
  %init0 = linalg.fill ins(%zero : f16) outs(%dst0 : tensor<?x512xf16>) -> tensor<?x512xf16>
  %init1 = linalg.fill ins(%zero : f16) outs(%dst1 : tensor<?x512xf16>) -> tensor<?x512xf16>
  %a = linalgx.grouped_matmul <{indexing_maps = [#mapL, #mapW, #mapO, #mapR]}>
       ins(%lhs0, %wei, %offs : tensor<?x256xf16>, tensor<8x512x256xf16>, tensor<8xi32>)
       max_group_size(%max)
       outs(%init0 : tensor<?x512xf16>) -> tensor<?x512xf16>
  %b = linalgx.grouped_matmul <{indexing_maps = [#mapL, #mapW, #mapO, #mapR]}>
       ins(%lhs1, %wei, %offs : tensor<?x256xf16>, tensor<8x512x256xf16>, tensor<8xi32>)
       max_group_size(%max)
       outs(%init1 : tensor<?x512xf16>) -> tensor<?x512xf16>
  return %a, %b : tensor<?x512xf16>, tensor<?x512xf16>
}

// -----

// Sharing tokens is insufficient when group boundaries are different.
#mapL = affine_map<(e, m, n, k) -> (m, k)>
#mapW = affine_map<(e, m, n, k) -> (e, n, k)>
#mapO = affine_map<(e, m, n, k) -> (e)>
#mapR = affine_map<(e, m, n, k) -> (m, n)>

// CHECK-LABEL: func.func @different_offsets(
// CHECK-SAME: attributes {gc.num_kernels = 2 : i32}
// CHECK: = scf.forall (
// CHECK: = scf.forall (
// CHECK-NOT: = scf.forall (
// CHECK: return
func.func @different_offsets(
    %lhs: tensor<64x256xf16>, %w0: tensor<8x512x256xf16>,
    %w1: tensor<8x512x256xf16>, %offs0: tensor<8xi32>,
    %offs1: tensor<8xi32>) -> (tensor<64x512xf16>, tensor<64x512xf16>) {
  %zero = arith.constant 0.000000e+00 : f16
  %dst0 = tensor.empty() : tensor<64x512xf16>
  %dst1 = tensor.empty() : tensor<64x512xf16>
  %init0 = linalg.fill ins(%zero : f16) outs(%dst0 : tensor<64x512xf16>) -> tensor<64x512xf16>
  %init1 = linalg.fill ins(%zero : f16) outs(%dst1 : tensor<64x512xf16>) -> tensor<64x512xf16>
  %a = linalgx.grouped_matmul <{indexing_maps = [#mapL, #mapW, #mapO, #mapR]}>
       ins(%lhs, %w0, %offs0 : tensor<64x256xf16>, tensor<8x512x256xf16>, tensor<8xi32>)
       outs(%init0 : tensor<64x512xf16>) -> tensor<64x512xf16>
  %b = linalgx.grouped_matmul <{indexing_maps = [#mapL, #mapW, #mapO, #mapR]}>
       ins(%lhs, %w1, %offs1 : tensor<64x256xf16>, tensor<8x512x256xf16>, tensor<8xi32>)
       outs(%init1 : tensor<64x512xf16>) -> tensor<64x512xf16>
  return %a, %b : tensor<64x512xf16>, tensor<64x512xf16>
}

// -----

// Sharing only offsets does not qualify the grouped matmuls for fusion.
#mapL = affine_map<(e, m, n, k) -> (m, k)>
#mapW = affine_map<(e, m, n, k) -> (e, n, k)>
#mapO = affine_map<(e, m, n, k) -> (e)>
#mapR = affine_map<(e, m, n, k) -> (m, n)>

// CHECK-LABEL: func.func @offsets_only(
// CHECK-SAME: attributes {gc.num_kernels = 2 : i32}
// CHECK: = scf.forall (
// CHECK: = scf.forall (
// CHECK-NOT: = scf.forall (
// CHECK: return
func.func @offsets_only(
    %lhs0: tensor<64x256xf16>, %lhs1: tensor<64x256xf16>,
    %w0: tensor<8x512x256xf16>, %w1: tensor<8x512x256xf16>,
    %offs: tensor<8xi32>) -> (tensor<64x512xf16>, tensor<64x512xf16>) {
  %zero = arith.constant 0.000000e+00 : f16
  %dst0 = tensor.empty() : tensor<64x512xf16>
  %dst1 = tensor.empty() : tensor<64x512xf16>
  %init0 = linalg.fill ins(%zero : f16) outs(%dst0 : tensor<64x512xf16>) -> tensor<64x512xf16>
  %init1 = linalg.fill ins(%zero : f16) outs(%dst1 : tensor<64x512xf16>) -> tensor<64x512xf16>
  %a = linalgx.grouped_matmul <{indexing_maps = [#mapL, #mapW, #mapO, #mapR]}>
       ins(%lhs0, %w0, %offs : tensor<64x256xf16>, tensor<8x512x256xf16>, tensor<8xi32>)
       outs(%init0 : tensor<64x512xf16>) -> tensor<64x512xf16>
  %b = linalgx.grouped_matmul <{indexing_maps = [#mapL, #mapW, #mapO, #mapR]}>
       ins(%lhs1, %w1, %offs : tensor<64x256xf16>, tensor<8x512x256xf16>, tensor<8xi32>)
       outs(%init1 : tensor<64x512xf16>) -> tensor<64x512xf16>
  return %a, %b : tensor<64x512xf16>, tensor<64x512xf16>
}
