// RUN: gc-opt %S/../../../../../../python/example/moe_down.mlir --gpu-dev-props=arch=bmg --fuse-routed-reduction | FileCheck %s --check-prefix=DIRECT
// RUN: sed 's/arith.addf %acc, %weighted/arith.subf %acc, %weighted/' %S/../../../../../../python/example/moe_down.mlir | gc-opt --gpu-dev-props=arch=bmg --fuse-routed-reduction | FileCheck %s --check-prefix=OTHER

// DIRECT-LABEL: func.func @entry
// DIRECT: %[[DATA:.*]] = linalgx.grouped_matmul
// DIRECT: %[[WEIGHTS:.*]] = bufferization.to_tensor
// DIRECT: %[[LUT:.*]] = bufferization.to_tensor
// DIRECT-NOT: linalg.generic
// DIRECT: scf.forall (%[[TOKEN:.*]], %{{.*}}) =
// DIRECT: gpu.thread_id x
// DIRECT: %[[BASE:.*]] = arith.muli %[[TOKEN]],
// DIRECT: scf.for %[[SLOT:.*]] = {{.*}} iter_args(%[[ACC:.*]] =
// DIRECT: %[[OFFSET:.*]] = arith.addi %[[BASE]], %[[SLOT]]
// DIRECT: tensor.extract %[[LUT]][%[[OFFSET]]]
// DIRECT: tensor.extract %[[WEIGHTS]][%[[TOKEN]], %[[SLOT]]]
// DIRECT: %[[ROW:.*]] = arith.select
// DIRECT: %[[VALID:.*]] = arith.cmpi ult, %[[ROW]],
// DIRECT: scf.if %[[VALID]]
// DIRECT: tensor.extract %[[DATA]][%[[ROW]],
// DIRECT: arith.mulf
// DIRECT: arith.addf %[[ACC]],
// DIRECT: } else {
// DIRECT: scf.yield %[[ACC]]
// DIRECT: memref.store
// DIRECT: gc.kernel_name = "entry_combine"
// DIRECT: return

// OTHER-LABEL: func.func @entry
// OTHER: linalgx.grouped_matmul
// OTHER-NOT: scf.forall
// OTHER: linalg.generic
// OTHER: arith.subf
// OTHER: bufferization.materialize_in_destination