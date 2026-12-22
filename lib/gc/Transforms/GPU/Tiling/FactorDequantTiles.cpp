//===- FactorDequantTiles.cpp - Apply dequant scales per output tile ------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The factor-dequant-tiles pass (see Passes.td). After tiling, a K loop
// step of a dequantized matmul is
//
//   %b   = linalg.generic ins(%w, %s, %z) { yield sitofp(extui w - z) * s }
//   %acc = linalg.matmul ins(%x, %b) outs(%acc)
//
// When the operand of s has extent 1 along every dimension that k indexes,
// s only depends on n inside the tile, and
//
//   sum_k x[m,k] * q[n,k] * s[n] = s[n] * sum_k x[m,k] * q[n,k]
//
// (here q = w - z), so the step becomes
//
//   %srow = collapse(linalg.generic ins(%s) { extf s })        // tensor<N>
//   %q    = linalg.generic ins(%w, %z) { sitofp(extui w - z) }
//   %p    = linalg.matmul ins(%x, %q) outs(fill 0.0 : f32)
//   %acc  = linalg.generic ins(%p, %srow) outs(%acc) { fma(s, p, acc) }
//
// The accumulator must be f32 already (the tiling of grouped matmuls
// accumulates f16 outputs in f32).
//
// The output form is chosen for what the rest of the GPU pipeline lowers well:
//  - The scale is computed in the shape of its operand tile (e.g. 1x64x1, the
//    same access as before) and only the result is collapsed to 1-D. A
//    collapsed operand tile would be loaded element by element (a gather)
//    instead of with a block load.
//  - The 1-D scale is used through a projected-permutation map; maps with
//    constant results are not vectorized.
//  - The scale is computed before the weights, so its load is issued at the
//    start of the loop body, as before the rewrite.
//
//===----------------------------------------------------------------------===//

#include "gc/IR/Attributes.h"
#include "gc/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "factor-dequant-tiles"

namespace mlir::gc {
#define GEN_PASS_DEF_FACTORDEQUANTTILES
#include "gc/Transforms/Passes.h.inc"
} // namespace mlir::gc

using namespace mlir;

namespace {

// Looks through `v` if it is an extract_slice that takes its whole static
// source and only drops unit dims (offsets 0, strides 1, sizes equal to the
// source shape), e.g.
//
//   %v = tensor.extract_slice %src[0, 0, 0] [1, 64, 64] [1, 1, 1]
//       : tensor<1x64x64xf16> to tensor<64x64xf16>
//
// Then returns its source, sets `slice` and sets `kept` to the source dim of
// each dim of `v`. Otherwise returns `v` itself with all of its dims kept.
Value skipUnitDimSlice(Value v, tensor::ExtractSliceOp &slice,
                       SmallVectorImpl<int64_t> &kept) {
  kept.clear();
  auto op = v.getDefiningOp<tensor::ExtractSliceOp>();
  if (op) {
    RankedTensorType srcTy = op.getSourceType();
    bool wholeSource =
        srcTy.hasStaticShape() &&
        llvm::all_of(op.getMixedOffsets(), isZeroInteger) &&
        llvm::all_of(op.getMixedStrides(), isOneInteger) &&
        isEqualConstantIntOrValueArray(
            op.getMixedSizes(),
            getAsIndexOpFoldResult(op.getContext(), srcTy.getShape()));
    if (wholeSource) {
      llvm::SmallBitVector dropped = op.getDroppedDims();
      for (int64_t d = 0; d < srcTy.getRank(); ++d)
        if (!dropped.test(d)) kept.push_back(d);
      slice = op;
      return op.getSource();
    }
  }
  for (int64_t d = 0; d < cast<ShapedType>(v.getType()).getRank(); ++d)
    kept.push_back(d);
  return v;
}

// A matmul with dequantized weights; see match().
struct Match {
  linalg::MatmulOp mm;
  linalg::GenericOp deq;
  tensor::ExtractSliceOp rhsSlice; // deq result -> matmul rhs; may be null.
  unsigned nAcc;                   // n in the matmul init.
  unsigned nG;                     // n in the loops of deq.
  // In the body of deq: yield q * s.
  Value q, s;
  SmallVector<OpOperand *> sInputs; // The deq inputs that s reads.
  // Set when q = sitofp(extui(w) - extui(z)) with w and z of at most 9 bits
  // and z only depending on n (see matchZeroPoint()): the narrow w and z
  // values of the body, and the deq inputs that z reads.
  Value w, z;
  SmallVector<OpOperand *> zInputs;
};

// Collects the ops of the body of `deq` that `v` depends on into `ops` (in
// body order), and the input operands whose block arguments they read into
// `inputs`. Fails if `v` depends on the output, on linalg.index or on an op
// that is not pure.
LogicalResult backwardSlice(linalg::GenericOp deq, Value v,
                            SmallVectorImpl<Operation *> &ops,
                            SmallVectorImpl<OpOperand *> &inputs) {
  Block *body = deq.getBody();
  llvm::SetVector<Operation *> seen;
  llvm::SetVector<OpOperand *> args;
  SmallVector<Value> worklist{v};
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (auto arg = dyn_cast<BlockArgument>(cur)) {
      if (arg.getOwner() != body) continue; // Defined above the generic.
      OpOperand *opnd = deq.getMatchingOpOperand(arg);
      if (!deq.isDpsInput(opnd)) return failure(); // Reads the output.
      args.insert(opnd);
      continue;
    }
    Operation *def = cur.getDefiningOp();
    if (def->getBlock() != body) continue; // Defined above the generic.
    if (def->getNumRegions() || !isPure(def) || isa<linalg::IndexOp>(def))
      return failure();
    if (seen.insert(def)) llvm::append_range(worklist, def->getOperands());
  }
  for (Operation &op : *body)
    if (seen.contains(&op)) ops.push_back(&op);
  inputs.assign(args.begin(), args.end());
  return success();
}

// Checks that `opnd` only depends on loop `nG` of `deq` inside the tile:
// exactly one of its dims is indexed by plain `nG`, and every other dim has
// extent 1 (in particular the dims that k indexes).
bool isRowOperand(linalg::GenericOp deq, OpOperand *opnd, unsigned nG) {
  auto ty = dyn_cast<RankedTensorType>(opnd->get().getType());
  if (!ty || !ty.hasStaticShape()) return false;
  AffineMap map = deq.getMatchingIndexingMap(opnd);
  int nDims = 0;
  for (auto [expr, size] : llvm::zip(map.getResults(), ty.getShape())) {
    auto dim = dyn_cast<AffineDimExpr>(expr);
    if (dim && dim.getPosition() == nG) {
      ++nDims;
      continue;
    }
    if (size != 1) return false;
  }
  return nDims == 1;
}

// Checks that `v`, a value of the body of `deq`, only depends on n: all the
// inputs it reads (collected into `inputs`) are row operands with the same
// type and indexing map.
LogicalResult matchRowValue(linalg::GenericOp deq, Value v, unsigned nG,
                            SmallVectorImpl<OpOperand *> &inputs) {
  SmallVector<Operation *> ops;
  if (failed(backwardSlice(deq, v, ops, inputs)) || inputs.empty())
    return failure();
  for (OpOperand *opnd : inputs) {
    if (!isRowOperand(deq, opnd, nG) ||
        opnd->get().getType() != inputs[0]->get().getType() ||
        deq.getMatchingIndexingMap(opnd) !=
            deq.getMatchingIndexingMap(inputs[0]))
      return failure();
  }
  return success();
}

// Matches a matmul whose rhs is an elementwise generic yielding q * s, where
// the scale s does not change along k:
//
//   %b = linalg.generic ins(%w, %s : tensor<64x64xi4>, tensor<64x1xf16>) {
//   ^bb0(%wi: i4, %si: f16, %o: f16):
//     %q = arith.uitofp %wi : i4 to f16
//     %r = arith.mulf %q, %si : f16
//     linalg.yield %r : f16
//   } -> tensor<64x64xf16>
//   %mm = linalg.matmul ins(%x, %b) outs(%acc : tensor<32x64xf32>)
//
// s = %si comes from %s, which has extent 1 along k (one quantization group
// per K step), so mm(x, q * s, acc) = acc + s * mm(x, q, 0). s may also be
// computed from such inputs (e.g. extf %si); q can be anything. The rhs may
// come through a slice that drops unit dims of %b (1x64x64 -> 64x64).
//
// Returns a 'Match' structure containing what 'rewrite()' needs:
//  - the matmul
//  - the generic and the slice (to clone the generic yielding q and feed it to
//  the matmul)
//  - q, s and the inputs s reads (to compute s once per n)
//  - the position of n in the accumulator (to apply s per column).
FailureOr<Match> match(linalg::MatmulOp mm) {
  auto fail = [&](const char *why) {
    LLVM_DEBUG(llvm::dbgs()
               << DEBUG_TYPE ": " << mm.getLoc() << ": " << why << "\n");
    return failure();
  };
  Match m;
  m.mm = mm;
  MLIRContext *ctx = mm.getContext();

  // Check that the matmul has one m, one n and one k, and no batch dims.
  if (!mm.hasPureTensorSemantics()) return fail("not on tensors");
  FailureOr<linalg::ContractionDimensions> dims =
      linalg::inferContractionDims(mm);
  if (failed(dims) || !dims->batch.empty() || dims->m.size() != 1 ||
      dims->n.size() != 1 || dims->k.size() != 1)
    return fail("not one m, n and k");

  // Get which dims of the rhs are k and n, and which dim of the accumulator is
  // n. E.g. for rhs (m, n, k) -> (n, k): nPos = 0, kPos = 1.
  AffineExpr k = getAffineDimExpr(dims->k[0], ctx);
  AffineExpr n = getAffineDimExpr(dims->n[0], ctx);
  AffineMap rhsMap = mm.getMatchingIndexingMap(mm.getDpsInputOperand(1));
  AffineMap accMap = mm.getMatchingIndexingMap(mm.getDpsInitOperand(0));
  std::optional<unsigned> kPos = rhsMap.getResultPosition(k);
  std::optional<unsigned> nPos = rhsMap.getResultPosition(n);
  std::optional<unsigned> nAcc = accMap.getResultPosition(n);
  if (rhsMap.getNumResults() != 2 || !kPos || !nPos || !nAcc ||
      !accMap.isProjectedPermutation())
    return fail("unsupported indexing maps");
  m.nAcc = *nAcc;

  // Check the element types: f16/bf16 x and an f32 accumulator. The partial
  // sums are added to the accumulator after scaling, so they must not be
  // rounded to f16.
  Type xTy = getElementTypeOrSelf(mm.getDpsInputs()[0]);
  if (!(xTy.isF16() || xTy.isBF16()) ||
      !getElementTypeOrSelf(mm.getDpsInits()[0]).isF32())
    return fail("not f16/bf16 x with an f32 accumulator");

  // Find deq, the generic that produces the rhs, possibly through rhsSlice.
  SmallVector<int64_t> rhsToDeq; // rhs dim -> deq result dim.
  Value deqResult =
      skipUnitDimSlice(mm.getDpsInputs()[1], m.rhsSlice, rhsToDeq);
  m.deq = deqResult.getDefiningOp<linalg::GenericOp>();
  linalg::GenericOp deq = m.deq;
  if (!deq) return fail("rhs is not produced by a linalg.generic");
  // Check that deq is elementwise (all loops parallel) with one result, which
  // only feeds the matmul: otherwise q * s would still be computed.
  if (!deq.hasPureTensorSemantics() || deq.getNumDpsInits() != 1 ||
      deq.getNumParallelLoops() != deq.getNumLoops())
    return fail("rhs generic is not elementwise");
  if (!deqResult.hasOneUse() || (m.rhsSlice && !m.rhsSlice->hasOneUse()))
    return fail("rhs has other users");

  // Find the loops of deq that k and n of the matmul map to (kG, nG). Check
  // that the other loops have extent 1 (e.g. the expert dim of a 1x64x64
  // tile), and that nG is static: the scale becomes a tensor<N>.
  AffineMap outMap =
      deq.getIndexingMapMatchingResult(cast<OpResult>(deqResult));
  if (!outMap.isPermutation()) return fail("rhs generic output map");
  unsigned kG = outMap.getDimPosition(rhsToDeq[*kPos]);
  unsigned nG = outMap.getDimPosition(rhsToDeq[*nPos]);
  SmallVector<int64_t> ranges = deq.getStaticLoopRanges();
  for (auto [d, r] : llvm::enumerate(ranges))
    if (d != kG && d != nG && r != 1)
      return fail("rhs generic has a non-unit loop besides k and n");
  if (ShapedType::isDynamic(ranges[nG])) return fail("dynamic n");
  m.nG = nG;

  // Check that deq yields a mulf.
  Value result = deq.getBody()->getTerminator()->getOperand(0);
  auto mul = result.getDefiningOp<arith::MulFOp>();
  if (!mul || mul->getBlock() != deq.getBody())
    return fail("rhs generic does not yield a mulf");
  // Iterate through both mulf operands to find s: the first one that only
  // depends on n. The other one is q.
  for (int i : {0, 1}) {
    SmallVector<OpOperand *> inputs;
    if (succeeded(matchRowValue(deq, mul->getOperand(i), nG, inputs))) {
      m.s = mul->getOperand(i);
      m.q = mul->getOperand(1 - i);
      m.sInputs = std::move(inputs);
      break;
    }
  }
  if (!m.s) return fail("no mulf operand only depends on n");
  // Check that q has the type of q * s: it replaces it as the matmul rhs.
  if (m.q.getType() != result.getType()) return fail("q has another type");
  return m;
}

// Matches q = sitofp(extui(w) - extui(z)) : f16 in the body of m.deq, with w
// and z of at most 9 bits and z only depending on n, for f16 x. Sets m.w,
// m.z and m.zInputs on success. Then the zero point can be folded:
//
//   1536 + w = bitcast(extui(w) : i16 | 0x6600) : f16     (exact, w < 512)
//   x * (w - z) = x * (1536 + w) + x * (-(1536 + z))
//
// so the weights are built with one integer `or` (no int-to-float
// conversion and no subtraction per weight), and the zero point becomes the
// start value of the contraction: a contraction of x with -(1536 + z)
// broadcast along k.
bool matchZeroPoint(Match &m, unsigned nG) {
  linalg::GenericOp deq = m.deq;
  if (!getElementTypeOrSelf(m.mm.getDpsInputs()[0]).isF16()) return false;
  auto toFp = m.q.getDefiningOp<arith::SIToFPOp>();
  if (!toFp || toFp->getBlock() != deq.getBody() || !toFp.getType().isF16())
    return false;
  auto sub = toFp.getIn().getDefiningOp<arith::SubIOp>();
  if (!sub) return false;
  auto wExt = sub.getLhs().getDefiningOp<arith::ExtUIOp>();
  auto zExt = sub.getRhs().getDefiningOp<arith::ExtUIOp>();
  auto narrow = [](Value v) {
    auto ty = dyn_cast<IntegerType>(v.getType());
    return ty && ty.getWidth() <= 9;
  };
  // The difference must not wrap: the subtraction is wider than its inputs.
  auto subTy = dyn_cast<IntegerType>(sub.getType());
  if (!wExt || !zExt || !narrow(wExt.getIn()) || !narrow(zExt.getIn()) ||
      !subTy || subTy.getWidth() <= 9)
    return false;
  SmallVector<OpOperand *> zInputs;
  if (failed(matchRowValue(deq, zExt.getIn(), nG, zInputs))) return false;
  m.w = wExt.getIn();
  m.z = zExt.getIn();
  m.zInputs = std::move(zInputs);
  return true;
}

// Returns bitcast(extui(v) : i16 | 0x6600) : f16, i.e. 1536 + v for v < 512.
Value biasedF16(OpBuilder &b, Location loc, Value v) {
  Type i16 = b.getI16Type();
  Value v16 = arith::ExtUIOp::create(b, loc, i16, v);
  Value bias =
      arith::ConstantOp::create(b, loc, b.getIntegerAttr(i16, 0x6600));
  Value bits = arith::OrIOp::create(b, loc, v16, bias);
  return arith::BitcastOp::create(b, loc, b.getF16Type(), bits);
}

// Gets the wg tile sizes of `mm` for the dims of its init (e.g. [m, n] of
// [m, n, k]), or nullopt if `mm` has no wg tile sizes.
std::optional<SmallVector<int64_t>> accTiles(linalg::MatmulOp mm) {
  auto attr = mm->getAttrOfType<DenseI64ArrayAttr>(gc::GC_ATTR_WG_TILE_SIZES);
  if (!attr) return std::nullopt;
  AffineMap accMap = mm.getMatchingIndexingMap(mm.getDpsInitOperand(0));
  SmallVector<int64_t> tiles;
  for (AffineExpr e : accMap.getResults())
    tiles.push_back(attr.asArrayRef()[cast<AffineDimExpr>(e).getPosition()]);
  return tiles;
}

// Sets the wg tile sizes `tiles` on `op`, if there are any.
void setTiles(Operation *op, std::optional<ArrayRef<int64_t>> tiles) {
  if (tiles)
    op->setAttr(gc::GC_ATTR_WG_TILE_SIZES,
                DenseI64ArrayAttr::get(op->getContext(), *tiles));
}

// Builds fn(v), where `v` is a value of the body of `deq`, as a 1-D
// tensor<N x elemTy>: computes it with a generic over the shape of its row
// operands `inputs`, then collapses the result.
// Collapsing the result rather than the operands keeps the loads of the
// operands as they were (see the file comment).
Value buildRow(OpBuilder &b, linalg::GenericOp deq, Value v,
               ArrayRef<OpOperand *> inputs, Type elemTy,
               function_ref<Value(OpBuilder &, Location, Value)> fn) {
  Location loc = deq.getLoc();
  auto ty = cast<RankedTensorType>(inputs[0]->get().getType());
  SmallVector<Operation *> ops;
  SmallVector<OpOperand *> used;
  (void)backwardSlice(deq, v, ops, used);
  Value empty = tensor::EmptyOp::create(b, loc, ty.getShape(), elemTy);
  SmallVector<Value> ins =
      llvm::map_to_vector(inputs, [](OpOperand *o) { return o->get(); });
  SmallVector<AffineMap> maps(inputs.size() + 1,
                              b.getMultiDimIdentityMap(ty.getRank()));
  SmallVector<utils::IteratorType> iters(ty.getRank(),
                                         utils::IteratorType::parallel);
  auto row = linalg::GenericOp::create(
      b, loc, empty.getType(), ins, empty, maps, iters,
      [&](OpBuilder &bb, Location l, ValueRange args) {
        IRMapping mapping;
        for (auto [opnd, arg] : llvm::zip(inputs, args))
          mapping.map(deq.getMatchingBlockArgument(opnd), arg);
        for (Operation *op : ops) bb.clone(*op, mapping);
        linalg::YieldOp::create(bb, l, fn(bb, l, mapping.lookupOrDefault(v)));
      });
  setTiles(row, ty.getShape());
  SmallVector<ReassociationIndices> all(1);
  for (int64_t d = 0; d < ty.getRank(); ++d) all[0].push_back(d);
  return tensor::CollapseShapeOp::create(b, loc, row.getResult(0), all);
}

// Rewrites a match (see match()) so that s is applied after the matmul. For
// the example of match():
//
//   %s32 = linalg.generic ins(%s : tensor<64x1xf16>) { extf }
//   %srow = tensor.collapse_shape %s32 : tensor<64x1xf32> into tensor<64xf32>
//   %q = linalg.generic ins(%w, %s : ...) { yield uitofp(%wi) }
//   %zero = linalg.fill ins(0.0 : f32) outs(... : tensor<32x64xf32>)
//   %p = linalg.matmul ins(%x, %q) outs(%zero)
//   %new = linalg.generic ins(%p, %srow) outs(%acc) { fma(s, p, acc) }
//
// %new replaces %mm, and the old generic is erased. s is computed in the
// shape of its input tile and only then collapsed, at the start of the step,
// so that it is read as before. The new ops get the wg tile sizes of the
// matmul for padding and vectorization.
void rewrite(RewriterBase &rewriter, Match &m) {
  linalg::MatmulOp mm = m.mm;
  linalg::GenericOp deq = m.deq;
  Location loc = mm.getLoc();
  Type f32 = rewriter.getF32Type();
  std::optional<SmallVector<int64_t>> tiles = accTiles(mm);
  auto tilesRef = [&]() -> std::optional<ArrayRef<int64_t>> {
    if (tiles) return ArrayRef<int64_t>(*tiles);
    return std::nullopt;
  };

  // 1. Build the scale, then the weights, at the generic.
  rewriter.setInsertionPoint(deq);
  // Extend the scale to f32 here, at the start of the step: with the
  // extension in the epilogue, a scale that is a plain operand would be read
  // there, after the contractions, which is slower.
  Value sRow =
      buildRow(rewriter, deq, m.s, m.sInputs, f32,
               [&](OpBuilder &b, Location l, Value s) -> Value {
                 if (s.getType().isF32()) return s;
                 return arith::ExtFOp::create(b, l, b.getF32Type(), s,
                                              arith::FastMathFlagsAttr{});
               });
  // Clone the generic, yielding q instead of q * s (or 1536 + w when the
  // zero point is folded).
  IRMapping mapping;
  auto qGen = cast<linalg::GenericOp>(rewriter.clone(*deq, mapping));
  Operation *yield = qGen.getBody()->getTerminator();
  Value newQ = mapping.lookup(m.q);
  if (m.w) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(yield);
    newQ = biasedF16(rewriter, loc, mapping.lookup(m.w));
  }
  rewriter.modifyOpInPlace(yield, [&] { yield->setOperand(0, newQ); });
  for (Operation &op :
       llvm::make_early_inc_range(llvm::reverse(*qGen.getBody())))
    if (isOpTriviallyDead(&op)) rewriter.eraseOp(&op);
  Value weights = qGen.getResult(0);

  // With a folded zero point: -(1536 + z) per column, computed in the shape
  // of its operand tile like the scale, then broadcast along k into the shape
  // of the weights.
  Value zWeights;
  if (m.z) {
    Value zRow = buildRow(rewriter, deq, m.z, m.zInputs, rewriter.getF16Type(),
                          [&](OpBuilder &b, Location l, Value z) -> Value {
                            return arith::NegFOp::create(b, l,
                                                         biasedF16(b, l, z));
                          });
    auto wTy = cast<RankedTensorType>(weights.getType());
    AffineMap outMap = qGen.getIndexingMapMatchingResult(qGen->getResult(0));
    AffineMap rowMap = AffineMap::get(qGen.getNumLoops(), 0,
                                      rewriter.getAffineDimExpr(m.nG));
    Value empty = tensor::EmptyOp::create(rewriter, loc, wTy.getShape(),
                                          wTy.getElementType());
    auto bcast = linalg::GenericOp::create(
        rewriter, loc, wTy, ValueRange{zRow}, ValueRange{empty},
        SmallVector<AffineMap>{rowMap, outMap}, qGen.getIteratorTypesArray(),
        [&](OpBuilder &b, Location l, ValueRange args) {
          linalg::YieldOp::create(b, l, args[0]);
        });
    bcast->setDiscardableAttrs(deq->getDiscardableAttrDictionary());
    zWeights = bcast.getResult(0);
  }

  // 2. Build the contraction x * q into a zero f32 tile, at the matmul.
  rewriter.setInsertionPoint(mm);
  Value rhs = weights;
  if (m.rhsSlice) {
    rewriter.modifyOpInPlace(
        m.rhsSlice, [&] { m.rhsSlice.getSourceMutable().assign(weights); });
    rhs = m.rhsSlice.getResult();
  }
  Value accIn = mm.getDpsInits()[0];
  auto accTy = cast<RankedTensorType>(accIn.getType());
  Value zeroEmpty = tensor::EmptyOp::create(
      rewriter, loc, tensor::getMixedSizes(rewriter, loc, accIn), f32);
  Value zero =
      arith::ConstantOp::create(rewriter, loc, rewriter.getF32FloatAttr(0));
  auto zeroFill = linalg::FillOp::create(rewriter, loc, zero, zeroEmpty);
  setTiles(zeroFill, tilesRef());
  Value start = zeroFill.getResult(0);
  if (zWeights) {
    // start = x * -(1536 + z): the same rhs shape as the weights.
    Value zRhs = zWeights;
    if (m.rhsSlice) {
      auto slice = cast<tensor::ExtractSliceOp>(rewriter.clone(*m.rhsSlice));
      rewriter.modifyOpInPlace(
          slice, [&] { slice.getSourceMutable().assign(zWeights); });
      zRhs = slice.getResult();
    }
    start = linalg::MatmulOp::create(rewriter, loc, TypeRange{accTy},
                                     ValueRange{mm.getDpsInputs()[0], zRhs},
                                     ValueRange{start}, mm->getAttrs())
                .getResult(0);
  }
  Value p = linalg::MatmulOp::create(rewriter, loc, TypeRange{accTy},
                                     ValueRange{mm.getDpsInputs()[0], rhs},
                                     ValueRange{start}, mm->getAttrs())
                .getResult(0);

  // 3. Build the epilogue acc + s * p (an fma), with s indexed by n.
  int64_t rank = accTy.getRank();
  AffineMap id = rewriter.getMultiDimIdentityMap(rank);
  AffineMap nMap = AffineMap::get(rank, 0, rewriter.getAffineDimExpr(m.nAcc));
  auto epilogue = linalg::GenericOp::create(
      rewriter, loc, accTy, ValueRange{p, sRow}, ValueRange{accIn},
      SmallVector<AffineMap>{id, nMap, id},
      SmallVector<utils::IteratorType>(rank, utils::IteratorType::parallel),
      [&](OpBuilder &b, Location l, ValueRange args) {
        linalg::YieldOp::create(
            b, l,
            math::FmaOp::create(b, l, args[1], args[0], args[2]).getResult());
      });
  setTiles(epilogue, tilesRef());

  // 4. Replace the matmul, then erase the old weights.
  rewriter.replaceOp(mm, epilogue.getResult(0));
  rewriter.eraseOp(deq);
}

struct FactorDequantTiles final
    : ::mlir::gc::impl::FactorDequantTilesBase<FactorDequantTiles> {
  using Base::Base;

  void runOnOperation() override {
    SmallVector<linalg::MatmulOp> matmuls;
    getOperation()->walk([&](linalg::MatmulOp op) { matmuls.push_back(op); });
    IRRewriter rewriter(&getContext());
    for (linalg::MatmulOp mm : matmuls) {
      FailureOr<Match> m = match(mm);
      if (failed(m)) continue;
      if (foldZeroPoint) (void)matchZeroPoint(*m, m->nG);
      rewrite(rewriter, *m);
    }
  }
};

} // namespace
