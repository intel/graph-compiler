// RUN: gc-opt %s --gpu-dev-props=arch=bmg --fuse-routed-reduction | FileCheck %s

#route = affine_map<(t, h, k) -> (t, k)>
#output = affine_map<(t, h, k) -> (t, h)>

// CHECK-LABEL: func.func @weighted_sum(
// CHECK-SAME: %[[DATA:[^:]+]]: tensor<4x16xf16>, %[[WEIGHTS:[^:]+]]: tensor<2x2xf16>, %[[LUT:[^:]+]]: tensor<4xi32>
// CHECK-NOT: linalg.generic
// CHECK: scf.forall (%[[TOKEN:.*]], %{{.*}}) =
// CHECK: gpu.thread_id x
// CHECK: %[[BASE:.*]] = arith.muli %[[TOKEN]],
// CHECK: scf.for %[[SLOT:.*]] = {{.*}} iter_args(%[[ACC:.*]] =
// CHECK: %[[OFFSET:.*]] = arith.addi %[[BASE]], %[[SLOT]]
// CHECK: tensor.extract %[[LUT]][%[[OFFSET]]]
// CHECK: tensor.extract %[[WEIGHTS]][%[[TOKEN]], %[[SLOT]]]
// CHECK: %[[ROW:.*]] = arith.select
// CHECK: %[[VALID:.*]] = arith.cmpi ult, %[[ROW]],
// CHECK: scf.if %[[VALID]]
// CHECK: tensor.extract %[[DATA]][%[[ROW]],
// CHECK: arith.mulf
// CHECK: arith.addf %[[ACC]],
// CHECK: } else {
// CHECK: scf.yield %[[ACC]]
// CHECK: memref.store
// CHECK: gc.kernel_name = "weighted_sum_combine"
// CHECK: return
func.func @weighted_sum(%data: tensor<4x16xf16>, %weights: tensor<2x2xf16>,
												%lut: tensor<4xi32>, %dest: memref<2x16xf16>) {
	%c0 = arith.constant 0 : index
	%rows = arith.constant 4 : index
	%zero = arith.constant 0.0 : f16
	%routes = tensor.expand_shape %lut [[0, 1]] output_shape [2, 2] : tensor<4xi32> into tensor<2x2xi32>
	%empty = tensor.empty() : tensor<2x16xf16>
	%init = linalg.fill ins(%zero : f16) outs(%empty : tensor<2x16xf16>) -> tensor<2x16xf16>
	%result = linalg.generic {indexing_maps = [#route, #route, #output],
			iterator_types = ["parallel", "parallel", "reduction"]}
			ins(%routes, %weights : tensor<2x2xi32>, tensor<2x2xf16>) outs(%init : tensor<2x16xf16>) {
	^bb0(%idx: i32, %weight: f16, %acc: f16):
		%index = arith.index_cast %idx : i32 to index
		%negative = arith.cmpi slt, %index, %c0 : index
		%wrapped = arith.addi %index, %rows : index
		%row = arith.select %negative, %wrapped, %index : index
		%valid = arith.cmpi ult, %row, %rows : index
		%column = linalg.index 1 : index
		%next = scf.if %valid -> (f16) {
			%value = tensor.extract %data[%row, %column] : tensor<4x16xf16>
			%weighted = arith.mulf %value, %weight : f16
			%sum = arith.addf %acc, %weighted : f16
			scf.yield %sum : f16
		} else {
			scf.yield %acc : f16
		}
		linalg.yield %next : f16
	} -> tensor<2x16xf16>
	bufferization.materialize_in_destination %result in restrict writable %dest : (tensor<2x16xf16>, memref<2x16xf16>) -> ()
	return
}

// CHECK-LABEL: func.func @weighted_subtract(
// CHECK-NOT: scf.forall
// CHECK: linalg.generic
// CHECK: arith.subf
// CHECK: bufferization.materialize_in_destination
func.func @weighted_subtract(%data: tensor<4x16xf16>, %weights: tensor<2x2xf16>,
														 %lut: tensor<4xi32>, %dest: memref<2x16xf16>) {
	%c0 = arith.constant 0 : index
	%rows = arith.constant 4 : index
	%zero = arith.constant 0.0 : f16
	%routes = tensor.expand_shape %lut [[0, 1]] output_shape [2, 2] : tensor<4xi32> into tensor<2x2xi32>
	%empty = tensor.empty() : tensor<2x16xf16>
	%init = linalg.fill ins(%zero : f16) outs(%empty : tensor<2x16xf16>) -> tensor<2x16xf16>
	%result = linalg.generic {indexing_maps = [#route, #route, #output],
			iterator_types = ["parallel", "parallel", "reduction"]}
			ins(%routes, %weights : tensor<2x2xi32>, tensor<2x2xf16>) outs(%init : tensor<2x16xf16>) {
	^bb0(%idx: i32, %weight: f16, %acc: f16):
		%index = arith.index_cast %idx : i32 to index
		%negative = arith.cmpi slt, %index, %c0 : index
		%wrapped = arith.addi %index, %rows : index
		%row = arith.select %negative, %wrapped, %index : index
		%valid = arith.cmpi ult, %row, %rows : index
		%column = linalg.index 1 : index
		%next = scf.if %valid -> (f16) {
			%value = tensor.extract %data[%row, %column] : tensor<4x16xf16>
			%weighted = arith.mulf %value, %weight : f16
			%diff = arith.subf %acc, %weighted : f16
			scf.yield %diff : f16
		} else {
			scf.yield %acc : f16
		}
		linalg.yield %next : f16
	} -> tensor<2x16xf16>
	bufferization.materialize_in_destination %result in restrict writable %dest : (tensor<2x16xf16>, memref<2x16xf16>) -> ()
	return
}