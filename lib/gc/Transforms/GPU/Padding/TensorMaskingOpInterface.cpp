//===-- TensorMaskingOpInterface.cpp -----------------------------*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "gc/Transforms/TensorMaskingOpInterface.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::gc {

#include "gc/Transforms/TensorMaskingOpInterface.cpp.inc" // IWYU pragma: keep

namespace {

static bool isPaddingNeeded(OpBuilder &b, TilingInterface op,
                            ArrayRef<OpFoldResult> padMultiples) {
  SmallVector<Range> iterationDomain = op.getIterationDomain(b);
  assert(iterationDomain.size() == padMultiples.size() &&
         "expected padMultiples to match the number of iteration dimensions");

  for (auto [range, padMultiple] :
       llvm::zip_equal(iterationDomain, padMultiples)) {
    std::optional<int64_t> padSize = getConstantIntValue(padMultiple);
    if (!padSize || *padSize == 0) continue;
    std::optional<int64_t> dimSize = getConstantIntValue(range.size);
    if (!dimSize) return true;
    if (*dimSize % *padSize != 0) return true;
  }
  return false;
}

static FailureOr<Attribute> getZeroPadAttr(OpBuilder &b, Type operandType) {
  Type elemTy = getElementTypeOrSelf(operandType);
  if (auto floatTy = dyn_cast<FloatType>(elemTy))
    return b.getFloatAttr(floatTy, 0.0);
  if (auto intTy = dyn_cast<IntegerType>(elemTy))
    return b.getIntegerAttr(intTy, 0);
  return failure();
}

struct LinalgGenericOpMaskingInterface final
    : TensorMaskingOpInterface::ExternalModel<LinalgGenericOpMaskingInterface,
                                              linalg::GenericOp> {

  FailureOr<SmallVector<Value>>
  getMaskedImplementation(Operation *op, OpBuilder &builder,
                          ArrayRef<OpFoldResult> padMultiples) const {
    auto genericOp = cast<linalg::GenericOp>(op);
    auto tilingOp = cast<TilingInterface>(op);

    if (!isPaddingNeeded(builder, tilingOp, padMultiples)) return failure();

    SmallVector<Attribute> padValues;
    for (Value operand : op->getOperands()) {
      auto attr = getZeroPadAttr(builder, operand.getType());
      if (failed(attr))
        return op->emitError(
            "linalg.generic masking: unsupported element type");
      padValues.push_back(*attr);
    }

    linalg::PadTilingInterfaceOptions options =
        linalg::PadTilingInterfaceOptions()
            .setPaddingSizes(padMultiples)
            .setPaddingValues(padValues)
            .setPadToMultipleOf(false);

    OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointAfter(op);
    FailureOr<linalg::PadTilingInterfaceResult> result =
        linalg::rewriteAsPaddedOp(builder, tilingOp, options);
    if (failed(result)) return failure();

    auto paddedGeneric = cast<linalg::GenericOp>(result->paddedOp);

    if (failed(maskReductions(builder, genericOp, paddedGeneric)))
      return failure();

    IRRewriter rewriter(builder);
    replaceUnreadInitPadsWithEmpty(rewriter, *result);

    return result->replacements;
  }

private:
  /// True if the combiner is associative, commutative and idempotent
  /// (combine(a, a) == a).
  static bool isIdempotentCombiner(Operation *op) {
    return isa<arith::MaxNumFOp, arith::MinNumFOp, arith::MaximumFOp,
               arith::MinimumFOp, arith::MaxSIOp, arith::MinSIOp,
               arith::MaxUIOp, arith::MinUIOp, arith::AndIOp, arith::OrIOp>(op);
  }

  /// Masks the padded part of each reduction dim: in front of each combiner,
  /// an out-of-bounds input is replaced by a fallback value. For a matched
  /// reduction with an associative, commutative and idempotent combiner (max,
  /// min, and, or), that value is the reduction's own start value: its init,
  /// read as one more input. The reduction already combines that value once,
  /// so combining it again does not change the result, NaN included. Only a
  /// -0/+0 tie may pick the other zero, which maxnumf and minnumf allow. Other
  /// combiners, and chains that matchReduction rejects, use their neutral
  /// element.
  static LogicalResult maskReductions(OpBuilder &builder,
                                      linalg::GenericOp origOp,
                                      linalg::GenericOp paddedOp) {
    OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPoint(origOp);
    SmallVector<Range> origDomain = cast<TilingInterface>(origOp.getOperation())
                                        .getIterationDomain(builder);
    builder.setInsertionPoint(paddedOp);
    SmallVector<Range> paddedDomain =
        cast<TilingInterface>(paddedOp.getOperation())
            .getIterationDomain(builder);

    SmallVector<OpFoldResult> guardBounds;
    for (auto [origR, paddedR, iterTy] : llvm::zip_equal(
             origDomain, paddedDomain, origOp.getIteratorTypesArray())) {
      if (iterTy == utils::IteratorType::reduction &&
          origR.size != paddedR.size)
        guardBounds.push_back(origR.size);
      else guardBounds.push_back(OpFoldResult{});
    }

    bool anyGuard =
        llvm::any_of(guardBounds, [](OpFoldResult ofr) { return bool(ofr); });
    if (!anyGuard) return success();

    Location loc = paddedOp.getLoc();
    Block &body = paddedOp.getRegion().front();
    builder.setInsertionPointToStart(&body);

    OpFoldResult isInBounds = builder.getBoolAttr(true);
    for (auto [idx, bound] : llvm::enumerate(guardBounds)) {
      if (!bound) continue;
      Value loopIdx = linalg::IndexOp::create(builder, loc, idx);
      Value cmp = arith::CmpIOp::create(
          builder, loc, arith::CmpIPredicate::ult, loopIdx,
          getValueOrCreateConstantIndexOp(builder, loc, bound));
      isInBounds = builder.createOrFold<arith::AndIOp>(
          loc, getValueOrCreateConstantIntOp(builder, loc, isInBounds), cmp);
    }

    // Collect the combiners first: adding an input below changes the operand
    // and block argument lists.
    // matchReduction may also return the ops of a chain it rejects; those
    // keep the neutral element.
    SmallVector<std::tuple<unsigned, Operation *, bool>> combiners;
    for (unsigned initIdx = 0, e = paddedOp.getNumDpsInits(); initIdx < e;
         ++initIdx) {
      SmallVector<Operation *> combinerOps;
      bool matched = static_cast<bool>(
          matchReduction(paddedOp.getRegionOutputArgs(), initIdx, combinerOps));
      for (Operation *combiner : combinerOps)
        combiners.emplace_back(initIdx, combiner, matched);
    }

    // Adds the init of result `initIdx` as one more input, with the same
    // indexing map, and returns its block argument.
    DenseMap<unsigned, Value> initArgs;
    auto getInitArg = [&](unsigned initIdx) -> Value {
      if (Value arg = initArgs.lookup(initIdx)) return arg;
      OpOperand *init = paddedOp.getDpsInitOperand(initIdx);
      Value initVal = init->get();
      unsigned pos = paddedOp.getNumDpsInputs();
      SmallVector<AffineMap> maps = paddedOp.getIndexingMapsArray();
      maps.insert(maps.begin() + pos, paddedOp.getMatchingIndexingMap(init));
      paddedOp.getInputsMutable().append(initVal);
      paddedOp.setIndexingMapsAttr(builder.getAffineMapArrayAttr(maps));
      Value arg = body.insertArgument(
          pos, getElementTypeOrSelf(initVal.getType()), loc);
      initArgs[initIdx] = arg;
      return arg;
    };

    for (auto [initIdx, combiner, matched] : combiners) {
      Value fallback;
      // A matched reduction has one combiner. Its result is the yielded value,
      // so it and its operands have the init's element type.
      if (matched && isIdempotentCombiner(combiner)) {
        fallback = getInitArg(initIdx);
      } else {
        std::optional<TypedAttr> neutral = arith::getNeutralElement(combiner);
        if (!neutral) continue;
        builder.setInsertionPoint(combiner);
        fallback = arith::ConstantOp::create(builder, loc, *neutral);
      }
      builder.setInsertionPoint(combiner);
      for (OpOperand &opOperand : combiner->getOpOperands()) {
        auto bbArg = dyn_cast<BlockArgument>(opOperand.get());
        if (bbArg && paddedOp.isDpsInit(paddedOp.getMatchingOpOperand(bbArg)))
          continue;
        Value masked = builder.createOrFold<arith::SelectOp>(
            loc, getValueOrCreateConstantIntOp(builder, loc, isInBounds),
            opOperand.get(), fallback);
        opOperand.set(masked);
      }
    }
    return success();
  }
};

} // namespace

/// Drops the pad of an init whose padded contents are never read.
///
///   %slice = tensor.extract_slice %out[%off, 0] [%n, 64] [1, 1]
///       : tensor<?x128xf16> to tensor<?x64xf16>
///   %padded = tensor.pad %slice low[0, 0] high[%h, 0] { ... }
///       : tensor<?x64xf16> to tensor<32x64xf16>
///   %r = linalg.fill ins(%cst : f16) outs(%padded : tensor<32x64xf16>)
///
/// becomes
///
///   %empty = tensor.empty() : tensor<32x64xf16>
///   %r = linalg.fill ins(%cst : f16) outs(%empty : tensor<32x64xf16>)
void replaceUnreadInitPadsWithEmpty(RewriterBase &rewriter,
                                    linalg::PadTilingInterfaceResult &result) {
  auto linalgOp = dyn_cast<linalg::LinalgOp>(result.paddedOp.getOperation());
  if (!linalgOp) return;

  for (OpOperand &init : linalgOp.getDpsInitsMutable()) {
    // The init comes from a pad that `rewriteAsPaddedOp` just created.
    auto padOp = init.get().getDefiningOp<tensor::PadOp>();
    if (!padOp || !llvm::is_contained(result.padOps, padOp)) continue;
    RankedTensorType padType = padOp.getResultType();
    if (!padType.hasStaticShape()) continue;
    // Full tile: the pad adds nothing (`high[0, 0]`) and folds back to the
    // destination slice; keep it so the result is written in place.
    if (padOp.getSourceType() == padType) continue;
    // The payload reads the init (e.g. matmul accumulator): keep its contents.
    if (linalgOp.payloadUsesValueFromOperand(&init)) continue;

    // In other cases the padding is not needed. We can safely replace it
    // with a 'tensor.empty()' and erase the pad op.
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPoint(padOp);
    Value empty = tensor::EmptyOp::create(
        rewriter, padOp.getLoc(), padType.getShape(), padType.getElementType());
    rewriter.modifyOpInPlace(linalgOp, [&] { init.set(empty); });
    if (padOp->use_empty()) {
      llvm::erase(result.padOps, padOp);
      rewriter.eraseOp(padOp);
    }
  }
}

void registerTensorMaskingOpInterfaceForLinalg(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, linalg::LinalgDialect *dialect) {
    linalg::GenericOp::attachInterface<LinalgGenericOpMaskingInterface>(*ctx);
  });
}

} // namespace mlir::gc
