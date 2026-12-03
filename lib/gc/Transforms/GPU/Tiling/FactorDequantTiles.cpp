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
// When the operands of s and z have extent 1 along every dimension that k
// indexes, s and z only depend on n inside the tile, and
//
//   sum_k x[m,k] * (w[n,k] - z[n]) * s[n]
//     = s[n] * sum_k x[m,k] * (w[n,k] - z[n])
//
// so the step becomes
//
//   %srow = collapse(linalg.generic ins(%s) { extf s })        // tensor<N>
//   %q    = linalg.generic ins(%w, %z) { sitofp(extui w - z) }
//   %p    = linalg.matmul ins(%x, %q) outs(fill 0.0 : f32)
//   %acc  = linalg.generic ins(%p, %srow) outs(%acc) { fma(s, p, acc) }
//
// The accumulator must be f32 already (the tiling of grouped matmuls
// accumulates f16 outputs in f32). With the zero-point fold, the weights
// are the f16 values with the bits `w | 0x6600`, i.e. 1536 + w, and %p starts
// at x * broadcast(-(1536 + z)) instead of zero.
//
// The output form is chosen for what the rest of the GPU pipeline lowers well:
//  - Values that only depend on n are computed in the shape of their operand
//    tile (e.g. 1x64x1, the same access as before) and only the result is
//    collapsed to 1-D. A collapsed operand tile would be read with a gather,
//    and an i4 one cannot be read at all.
//  - The 1-D values are used through projected-permutation maps or
//    linalg.broadcast; maps with constant results are not vectorized.
//  - The scale and the zero point are computed before the weights, so their
//    loads are issued at the start of the loop body, as before the rewrite.
//
//===----------------------------------------------------------------------===//

#include "gc/IR/Attributes.h"
#include "gc/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::gc {
#define GEN_PASS_DEF_FACTORDEQUANTTILES
#include "gc/Transforms/Passes.h.inc"
} // namespace mlir::gc

using namespace mlir;

namespace {

unsigned bitWidth(Type t) {
  return getElementTypeOrSelf(t).getIntOrFloatBitWidth();
}

bool isZeroSlice(OffsetSizeAndStrideOpInterface op) {
  return llvm::all_of(op.getMixedOffsets(), isZeroInteger) &&
         llvm::all_of(op.getMixedStrides(), isOneInteger);
}

bool sameSlice(OffsetSizeAndStrideOpInterface a,
               OffsetSizeAndStrideOpInterface b) {
  return isEqualConstantIntOrValueArray(a.getMixedOffsets(),
                                        b.getMixedOffsets()) &&
         isEqualConstantIntOrValueArray(a.getMixedSizes(), b.getMixedSizes()) &&
         isEqualConstantIntOrValueArray(a.getMixedStrides(),
                                        b.getMixedStrides());
}

// A dequantization step found in a K loop; see the file comment.
struct Match {
  scf::ForOp loop;
  unsigned iterIdx; // Index of the accumulator among the loop iter_args.
  linalg::MatmulOp mm;
  linalg::GenericOp deq;
  tensor::ExtractSliceOp rhsSlice; // deq result -> matmul rhs; may be null.
  tensor::ExtractSliceOp accSlice; // iter_arg -> matmul init; may be null.
  tensor::InsertSliceOp accInsert; // matmul result -> iter_arg; may be null.
  unsigned kPos, nPos;             // k and n in the matmul rhs.
  unsigned nAcc;                   // n in the matmul init.
  // In the body of deq: yield q * s.
  Value q, s;
  SmallVector<OpOperand *> sInputs;
  // For the zero-point fold: q = sitofp(extui(w) - z).
  BlockArgument w;
  Value z;
  SmallVector<OpOperand *> zInputs;
};

// The ops of the body of `deq` that `v` depends on, in body order, and the
// input operands whose block arguments it reads.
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

// True when `opnd` only depends on loop dimension `nG` of `deq` inside the
// tile: exactly one of its dims is indexed by plain `nG`, and every other dim
// has extent 1 (in particular the dims that k indexes).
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

// `v` is a value of the body of `deq` that only depends on n: the inputs it
// reads are row operands with the same type and indexing map.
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

// The `arith.extui` that `v` comes from in the body. Null if there is none.
arith::ExtUIOp extensionOf(Value v) {
  return v.getDefiningOp<arith::ExtUIOp>();
}

FailureOr<Match> match(linalg::MatmulOp mm, bool foldZeroPoint) {
  Match m;
  m.mm = mm;
  if (!mm.hasPureTensorSemantics() || mm.getNumDpsInputs() != 2 ||
      mm.getNumDpsInits() != 1 || !mm->hasOneUse())
    return failure();
  FailureOr<linalg::ContractionDimensions> dims =
      linalg::inferContractionDims(mm);
  if (failed(dims) || !dims->batch.empty() || dims->m.size() != 1 ||
      dims->n.size() != 1 || dims->k.size() != 1)
    return failure();
  MLIRContext *ctx = mm.getContext();
  AffineMap rhsMap = mm.getMatchingIndexingMap(mm.getDpsInputOperand(1));
  AffineMap accMap = mm.getMatchingIndexingMap(mm.getDpsInitOperand(0));
  auto kPos = rhsMap.getResultPosition(getAffineDimExpr(dims->k[0], ctx));
  auto nPos = rhsMap.getResultPosition(getAffineDimExpr(dims->n[0], ctx));
  auto nAcc = accMap.getResultPosition(getAffineDimExpr(dims->n[0], ctx));
  if (rhsMap.getNumResults() != 2 || !kPos || !nPos || !nAcc ||
      !accMap.isProjectedPermutation())
    return failure();
  m.kPos = *kPos;
  m.nPos = *nPos;
  m.nAcc = *nAcc;

  // Element types: f16/bf16 operands and an f32 accumulator, as the tiling
  // of grouped matmuls produces for f16 outputs. The partial sums are added
  // to the accumulator after scaling, so they must not be rounded to f16.
  Type xTy = getElementTypeOrSelf(mm.getDpsInputs()[0]);
  if (!(xTy.isF16() || xTy.isBF16()) ||
      !getElementTypeOrSelf(mm.getDpsInits()[0]).isF32())
    return failure();

  // The accumulator: an iter_arg of the enclosing loop, possibly through a
  // slice that is inserted back, and yielded.
  m.loop = dyn_cast<scf::ForOp>(mm->getParentOp());
  if (!m.loop) return failure();
  Value init = mm.getDpsInits()[0];
  m.accSlice = init.getDefiningOp<tensor::ExtractSliceOp>();
  if (m.accSlice) {
    if (!isZeroSlice(m.accSlice) ||
        m.accSlice.getSourceType().getRank() != m.accSlice.getType().getRank())
      return failure();
    init = m.accSlice.getSource();
    m.accInsert = dyn_cast<tensor::InsertSliceOp>(*mm->getUsers().begin());
    if (!m.accInsert || m.accInsert.getDest() != init ||
        !sameSlice(m.accSlice, m.accInsert) || !m.accInsert->hasOneUse())
      return failure();
  }
  auto arg = dyn_cast<BlockArgument>(init);
  if (!arg || arg.getOwner() != m.loop.getBody() ||
      arg.getArgNumber() < m.loop.getNumInductionVars())
    return failure();
  m.iterIdx = arg.getArgNumber() - m.loop.getNumInductionVars();
  Value yielded = mm->getResult(0);
  if (m.accInsert) yielded = m.accInsert.getResult();
  if (m.loop.getYieldedValues()[m.iterIdx] != yielded || !yielded.hasOneUse())
    return failure();
  // The iter_arg only feeds this step.
  for (Operation *user : arg.getUsers())
    if (user != m.accSlice && user != m.accInsert && user != mm)
      return failure();

  // The weights: the result of an elementwise generic, possibly through a
  // slice that drops unit dims.
  Value rhs = mm.getDpsInputs()[1];
  SmallVector<int64_t> rhsToDeq; // rhs dim -> deq result dim.
  if ((m.rhsSlice = rhs.getDefiningOp<tensor::ExtractSliceOp>())) {
    RankedTensorType srcTy = m.rhsSlice.getSourceType();
    if (!isZeroSlice(m.rhsSlice) || !srcTy.hasStaticShape() ||
        !m.rhsSlice.getType().hasStaticShape() ||
        !isEqualConstantIntOrValueArray(
            m.rhsSlice.getMixedSizes(),
            getAsIndexOpFoldResult(ctx, srcTy.getShape())))
      return failure();
    llvm::SmallBitVector dropped = m.rhsSlice.getDroppedDims();
    for (int64_t d = 0; d < srcTy.getRank(); ++d)
      if (!dropped.test(d)) rhsToDeq.push_back(d);
    rhs = m.rhsSlice.getSource();
  } else {
    rhsToDeq = {0, 1};
  }
  m.deq = rhs.getDefiningOp<linalg::GenericOp>();
  linalg::GenericOp deq = m.deq;
  if (!deq || !deq.hasPureTensorSemantics() || deq.getNumDpsInits() != 1 ||
      deq.getNumParallelLoops() != deq.getNumLoops() ||
      !(m.rhsSlice ? m.rhsSlice->hasOneUse() : rhs.hasOneUse()))
    return failure();
  AffineMap outMap = deq.getIndexingMapMatchingResult(cast<OpResult>(rhs));
  if (!outMap.isPermutation()) return failure();
  unsigned kG = outMap.getDimPosition(rhsToDeq[m.kPos]);
  unsigned nG = outMap.getDimPosition(rhsToDeq[m.nPos]);
  SmallVector<int64_t> ranges = deq.getStaticLoopRanges();
  for (auto [d, r] : llvm::enumerate(ranges))
    if (d != kG && d != nG && r != 1) return failure();
  if (ShapedType::isDynamic(ranges[nG])) return failure();

  // yield q * s, with s only depending on n.
  Value result = deq.getBody()->getTerminator()->getOperand(0);
  auto mul = result.getDefiningOp<arith::MulFOp>();
  if (!mul || mul->getBlock() != deq.getBody()) return failure();
  for (int i : {0, 1}) {
    SmallVector<OpOperand *> inputs;
    if (succeeded(matchRowValue(deq, mul->getOperand(i), nG, inputs))) {
      m.s = mul->getOperand(i);
      m.q = mul->getOperand(1 - i);
      m.sInputs = std::move(inputs);
      break;
    }
  }
  if (!m.s || m.q.getType() != result.getType()) return failure();

  // The zero-point fold: q = sitofp(extui(w) - z), with z = extui(...) only
  // depending on n, f16 operands and at most 9-bit weights and zero points.
  if (!foldZeroPoint) return m;
  auto cvt = m.q.getDefiningOp<arith::SIToFPOp>();
  auto sub = cvt ? cvt.getIn().getDefiningOp<arith::SubIOp>() : nullptr;
  auto wExt = sub ? extensionOf(sub.getLhs()) : nullptr;
  auto zExt = sub ? extensionOf(sub.getRhs()) : nullptr;
  if (!wExt || !zExt || !m.q.getType().isF16() || !xTy.isF16() ||
      bitWidth(wExt.getIn().getType()) > 9 ||
      bitWidth(zExt.getIn().getType()) > 9)
    return m;
  auto wArg = dyn_cast<BlockArgument>(wExt.getIn());
  SmallVector<OpOperand *> zInputs;
  if (!wArg || wArg.getOwner() != deq.getBody() ||
      !deq.isDpsInput(deq.getMatchingOpOperand(wArg)) ||
      failed(matchRowValue(deq, sub.getRhs(), nG, zInputs)))
    return m;
  m.w = wArg;
  m.z = sub.getRhs();
  m.zInputs = std::move(zInputs);
  return m;
}

// The wg tile sizes of `mm` for the dims of its init, if it has them.
std::optional<SmallVector<int64_t>> accTiles(linalg::MatmulOp mm) {
  auto attr = mm->getAttrOfType<DenseI64ArrayAttr>(gc::GC_ATTR_WG_TILE_SIZES);
  if (!attr) return std::nullopt;
  AffineMap accMap = mm.getMatchingIndexingMap(mm.getDpsInitOperand(0));
  SmallVector<int64_t> tiles;
  for (AffineExpr e : accMap.getResults())
    tiles.push_back(attr.asArrayRef()[cast<AffineDimExpr>(e).getPosition()]);
  return tiles;
}

void setTiles(Operation *op, std::optional<ArrayRef<int64_t>> tiles) {
  if (tiles)
    op->setAttr(gc::GC_ATTR_WG_TILE_SIZES,
                DenseI64ArrayAttr::get(op->getContext(), *tiles));
}

// The value `v` of the body of `deq`, followed by `fn`, computed over the
// shape of its row operands `inputs` and collapsed to 1-D: tensor<N x elemTy>.
// The operand tiles are read as before; a collapsed operand tile would be
// read with a gather, and a copy generic would fold away.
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

void rewrite(RewriterBase &rewriter, Match &m) {
  linalg::MatmulOp mm = m.mm;
  linalg::GenericOp deq = m.deq;
  Location loc = mm.getLoc();
  Type f16 = rewriter.getF16Type(), f32 = rewriter.getF32Type();
  std::optional<SmallVector<int64_t>> tiles = accTiles(mm);
  auto tilesRef = [&]() -> std::optional<ArrayRef<int64_t>> {
    if (tiles) return ArrayRef<int64_t>(*tiles);
    return std::nullopt;
  };

  scf::ForOp loop = m.loop;
  Value acc = loop.getRegionIterArg(m.iterIdx);

  // 1. The values that only depend on n, then the weights, at the generic.
  rewriter.setInsertionPoint(deq);
  // The scale is extended to f32 here, at the start of the step: with the
  // extension in the epilogue, a scale that is a plain operand would be read
  // there, after the contractions, which is slower.
  Value sRow =
      buildRow(rewriter, deq, m.s, m.sInputs, f32,
               [&](OpBuilder &b, Location l, Value s) -> Value {
                 if (s.getType().isF32()) return s;
                 return arith::ExtFOp::create(b, l, b.getF32Type(), s,
                                              arith::FastMathFlagsAttr{});
               });
  Value zRow;
  if (m.w)
    zRow = buildRow(rewriter, deq, m.z, m.zInputs, f16,
                    [&](OpBuilder &b, Location l, Value z) -> Value {
                      Value zf =
                          arith::UIToFPOp::create(b, l, b.getF16Type(), z);
                      Value off = arith::ConstantOp::create(
                          b, l, b.getFloatAttr(b.getF16Type(), 1536.0));
                      return arith::NegFOp::create(
                          b, l, arith::AddFOp::create(b, l, zf, off));
                    });
  Value weights;
  if (m.w) {
    // bits(1536 + w) = w | 0x6600.
    OpOperand *wOpnd = deq.getMatchingOpOperand(m.w);
    auto resTy = cast<RankedTensorType>(deq.getResult(0).getType());
    Value empty = tensor::EmptyOp::create(rewriter, loc, resTy.getShape(), f16);
    SmallVector<AffineMap> maps{
        deq.getMatchingIndexingMap(wOpnd),
        deq.getIndexingMapMatchingResult(cast<OpResult>(deq.getResult(0)))};
    auto op = linalg::GenericOp::create(
        rewriter, deq.getLoc(), empty.getType(), wOpnd->get(), empty, maps,
        deq.getIteratorTypesArray(),
        [&](OpBuilder &b, Location l, ValueRange args) {
          Type i16 = b.getI16Type();
          Value w16 = arith::ExtUIOp::create(b, l, i16, args[0]);
          Value bias =
              arith::ConstantOp::create(b, l, b.getIntegerAttr(i16, 0x6600));
          Value bits = arith::OrIOp::create(b, l, w16, bias);
          linalg::YieldOp::create(
              b, l, arith::BitcastOp::create(b, l, f16, bits).getResult());
        });
    op->setDiscardableAttrs(deq->getDiscardableAttrDictionary());
    weights = op.getResult(0);
  } else {
    // The same generic, yielding q instead of q * s.
    IRMapping mapping;
    auto op = cast<linalg::GenericOp>(rewriter.clone(*deq, mapping));
    Operation *yield = op.getBody()->getTerminator();
    rewriter.modifyOpInPlace(
        yield, [&] { yield->setOperand(0, mapping.lookup(m.q)); });
    for (Operation &op :
         llvm::make_early_inc_range(llvm::reverse(*op.getBody())))
      if (isOpTriviallyDead(&op)) rewriter.eraseOp(&op);
    weights = op.getResult(0);
  }

  // 2. The contractions and the scaled accumulation, at the matmul.
  rewriter.setInsertionPoint(mm);
  Value rhs = weights;
  if (m.rhsSlice)
    rhs = tensor::ExtractSliceOp::create(
        rewriter, m.rhsSlice.getLoc(), m.rhsSlice.getType(), weights,
        m.rhsSlice.getMixedOffsets(), m.rhsSlice.getMixedSizes(),
        m.rhsSlice.getMixedStrides());
  Value accIn = acc;
  if (m.accSlice)
    accIn = tensor::ExtractSliceOp::create(
        rewriter, m.accSlice.getLoc(), acc, m.accSlice.getMixedOffsets(),
        m.accSlice.getMixedSizes(), m.accSlice.getMixedStrides());
  auto accTy = cast<RankedTensorType>(accIn.getType());
  auto rhsTy = cast<RankedTensorType>(rhs.getType());
  Value x = mm.getDpsInputs()[0];
  auto matmul = [&](Value b, Value start) -> Value {
    return linalg::MatmulOp::create(rewriter, loc, TypeRange{accTy},
                                    ValueRange{x, b}, ValueRange{start},
                                    mm->getAttrs())
        .getResult(0);
  };
  Value bz;
  if (zRow) {
    Value empty = tensor::EmptyOp::create(rewriter, loc, rhsTy.getShape(), f16);
    auto bcast = linalg::BroadcastOp::create(
        rewriter, loc, zRow, empty, ArrayRef<int64_t>{(int64_t)m.kPos});
    setTiles(bcast, rhsTy.getShape());
    bz = bcast.getResult()[0];
  }
  Value zeroEmpty = tensor::EmptyOp::create(
      rewriter, loc, tensor::getMixedSizes(rewriter, loc, accIn), f32);
  Value zero =
      arith::ConstantOp::create(rewriter, loc, rewriter.getF32FloatAttr(0));
  auto zeroFill = linalg::FillOp::create(rewriter, loc, zero, zeroEmpty);
  setTiles(zeroFill, tilesRef());
  Value start = zeroFill.getResult(0);
  if (bz) start = matmul(bz, start);
  Value p = matmul(rhs, start);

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
  Value out = epilogue.getResult(0);
  if (m.accInsert)
    out = tensor::InsertSliceOp::create(
        rewriter, m.accInsert.getLoc(), out, acc, m.accInsert.getMixedOffsets(),
        m.accInsert.getMixedSizes(), m.accInsert.getMixedStrides());

  // 3. Yield the new value and erase the old step.
  Operation *step =
      m.accInsert ? m.accInsert.getOperation() : mm.getOperation();
  rewriter.replaceOp(step, out);
  for (Operation &op :
       llvm::make_early_inc_range(llvm::reverse(*loop.getBody())))
    if (isOpTriviallyDead(&op)) rewriter.eraseOp(&op);
}

struct FactorDequantTiles final
    : ::mlir::gc::impl::FactorDequantTilesBase<FactorDequantTiles> {
  using Base::Base;

  void runOnOperation() override {
    SmallVector<linalg::MatmulOp> matmuls;
    getOperation()->walk([&](linalg::MatmulOp op) { matmuls.push_back(op); });
    IRRewriter rewriter(&getContext());
    for (linalg::MatmulOp mm : matmuls) {
      FailureOr<Match> m = match(mm, foldZeroPoint);
      if (succeeded(m)) rewrite(rewriter, *m);
    }
  }
};

} // namespace
