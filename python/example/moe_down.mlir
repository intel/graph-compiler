#lhs = affine_map<(e, m, n, k) -> (m, k)>
#rhs = affine_map<(e, m, n, k) -> (e, n, k)>
#expert = affine_map<(e, m, n, k) -> (e)>
#result = affine_map<(e, m, n, k) -> (m, n)>
#weight = affine_map<(e, n, k) -> (e, n, k)>
#group = affine_map<(e, n, k) -> (e, n, k floordiv 64)>
module {
  func.func @entry(%routing: memref<?x8xf16>, %indices: memref<?xi32>,
                   %ends: memref<256xi32>, %activations: memref<?x512xf16>,
                   %scales: memref<256x2048x8xf16, strided<[16384, 1, 2048]>>,
                   %zeros: memref<256x2048x8xi4, strided<[16384, 1, 2048]>>,
                   %weights: memref<256x2048x512xi4>, %output: memref<?x2048xf16>) {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.0 : f16
    %tokens = memref.dim %routing, %c0 : memref<?x8xf16>
    %rows = memref.dim %activations, %c0 : memref<?x512xf16>
    %a = bufferization.to_tensor %activations restrict : memref<?x512xf16> to tensor<?x512xf16>
    %e = bufferization.to_tensor %ends restrict : memref<256xi32> to tensor<256xi32>
    %w = bufferization.to_tensor %weights restrict : memref<256x2048x512xi4> to tensor<256x2048x512xi4>
    %s = bufferization.to_tensor %scales restrict : memref<256x2048x8xf16, strided<[16384, 1, 2048]>> to tensor<256x2048x8xf16>
    %z = bufferization.to_tensor %zeros restrict : memref<256x2048x8xi4, strided<[16384, 1, 2048]>> to tensor<256x2048x8xi4>
    %empty = tensor.empty() : tensor<256x2048x512xf16>
    %decoded = linalg.generic {indexing_maps = [#weight, #group, #group, #weight], iterator_types = ["parallel", "parallel", "parallel"]}
        ins(%w, %s, %z : tensor<256x2048x512xi4>, tensor<256x2048x8xf16>, tensor<256x2048x8xi4>) outs(%empty : tensor<256x2048x512xf16>) {
    ^bb0(%q: i4, %scale: f16, %zp: i4, %unused: f16):
      %wide = arith.extui %q : i4 to i32
      %bias = arith.extui %zp : i4 to i32
      %diff = arith.subi %wide, %bias : i32
      %fp = arith.sitofp %diff : i32 to f16
      %value = arith.mulf %fp, %scale : f16
      linalg.yield %value : f16
    } -> tensor<256x2048x512xf16>
    %tile = tensor.empty(%rows) : tensor<?x2048xf16>
    %init = linalg.fill ins(%zero : f16) outs(%tile : tensor<?x2048xf16>) -> tensor<?x2048xf16>
    %down = linalgx.grouped_matmul <indexing_maps = [#lhs, #rhs, #expert, #result]>
        ins(%a, %decoded, %e : tensor<?x512xf16>, tensor<256x2048x512xf16>, tensor<256xi32>) outs(%init : tensor<?x2048xf16>) -> tensor<?x2048xf16>
    // Each (token, slot) selects a row of the expert-ordered projection.
    %factors = bufferization.to_tensor %routing restrict : memref<?x8xf16> to tensor<?x8xf16>
    %lut = bufferization.to_tensor %indices restrict : memref<?xi32> to tensor<?xi32>
    %routes = tensor.expand_shape %lut [[0, 1]] output_shape [%tokens, 8] : tensor<?xi32> into tensor<?x8xi32>
    %empty_output = tensor.empty(%tokens) : tensor<?x2048xf16>
    %initial = linalg.fill ins(%zero : f16) outs(%empty_output : tensor<?x2048xf16>) -> tensor<?x2048xf16>
    %combined = linalg.generic {
        indexing_maps = [affine_map<(t, h, k) -> (t, k)>, affine_map<(t, h, k) -> (t, k)>, affine_map<(t, h, k) -> (t, h)>],
        iterator_types = ["parallel", "parallel", "reduction"]}
        ins(%routes, %factors : tensor<?x8xi32>, tensor<?x8xf16>) outs(%initial : tensor<?x2048xf16>) {
    ^bb0(%idx: i32, %weight: f16, %acc: f16):
      %signed = arith.index_cast %idx : i32 to index
      %negative = arith.cmpi slt, %signed, %c0 : index
      %wrapped = arith.addi %signed, %rows : index
      %row = arith.select %negative, %wrapped, %signed : index
      // After wrapping once, unsigned comparison also rejects still-negative rows.
      %valid = arith.cmpi ult, %row, %rows : index
      %column = linalg.index 1 : index
      %next = scf.if %valid -> (f16) {
        %value = tensor.extract %down[%row, %column] : tensor<?x2048xf16>
        %weighted = arith.mulf %value, %weight : f16
        %sum = arith.addf %acc, %weighted : f16
        scf.yield %sum : f16
      } else {
        scf.yield %acc : f16
      }
      linalg.yield %next : f16
    } -> tensor<?x2048xf16>
    bufferization.materialize_in_destination %combined in restrict writable %output : (tensor<?x2048xf16>, memref<?x2048xf16>) -> ()
    return
  }
}