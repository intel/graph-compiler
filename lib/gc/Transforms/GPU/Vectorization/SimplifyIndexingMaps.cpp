//===-- SimplifyIndexingMaps.cpp ---------------------------------*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "gc/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace mlir::gc {
#define GEN_PASS_DECL_SIMPLIFYINDEXINGMAPS
#define GEN_PASS_DEF_SIMPLIFYINDEXINGMAPS
#include "gc/Transforms/Passes.h.inc"
} // namespace mlir::gc

namespace {

/// Matches `expr` against `d floordiv c`. For the static range R of `d`,
/// returns the number of distinct index values (1 if R <= c, R / c if c
/// divides R) and sets groupSize to the number of iterations per value.
static std::optional<int64_t> getGroupCount(linalg::GenericOp op,
                                            AffineExpr expr, int64_t &groupSize,
                                            unsigned &dimPos) {
  auto bin = dyn_cast<AffineBinaryOpExpr>(expr);
  if (!bin || bin.getKind() != AffineExprKind::FloorDiv) return std::nullopt;
  auto dim = dyn_cast<AffineDimExpr>(bin.getLHS());
  auto cst = dyn_cast<AffineConstantExpr>(bin.getRHS());
  if (!dim || !cst || cst.getValue() <= 0) return std::nullopt;
  SmallVector<int64_t> ranges = op.getStaticLoopRanges();
  int64_t range = ranges[dim.getPosition()];
  if (ShapedType::isDynamic(range)) return std::nullopt;
  dimPos = dim.getPosition();
  if (range <= cst.getValue()) {
    groupSize = range;
    return 1;
  }
  if (range % cst.getValue() != 0) return std::nullopt;
  groupSize = cst.getValue();
  return range / groupSize;
}

static Value broadcastColumn(OpBuilder &builder, Location loc, Value column,
                             int64_t axis, int64_t width) {
  auto type = cast<RankedTensorType>(column.getType());
  SmallVector<int64_t> shape(type.getShape());
  shape.insert(shape.begin() + axis + 1, width);
  Value empty =
      tensor::EmptyOp::create(builder, loc, shape, type.getElementType());
  Value broadcast = linalg::BroadcastOp::create(builder, loc, column, empty,
                                                ArrayRef<int64_t>{axis + 1})
                        .getResult()
                        .front();
  SmallVector<ReassociationIndices> reassociation;
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    if (dim == axis) reassociation.push_back({dim, dim + 1});
    else reassociation.push_back({dim < axis ? dim : dim + 1});
  }
  return tensor::CollapseShapeOp::create(builder, loc, broadcast,
                                         reassociation);
}

static Value expandGroups(OpBuilder &builder, Location loc, Value input,
                          int64_t axis, int64_t groupSize) {
  auto type = cast<RankedTensorType>(input.getType());
  int64_t numGroups = type.getDimSize(axis);
  if (numGroups == 1)
    return broadcastColumn(builder, loc, input, axis, groupSize);

  int64_t width = numGroups * groupSize;
  SmallVector<OpFoldResult> offsets(type.getRank(), builder.getIndexAttr(0));
  SmallVector<OpFoldResult> strides(type.getRank(), builder.getIndexAttr(1));
  auto sizes = getAsOpFoldResult(builder.getI64ArrayAttr(type.getShape()));
  sizes[axis] = builder.getIndexAttr(1);
  SmallVector<Value> columns;
  for (int64_t group = 0; group < numGroups; ++group) {
    offsets[axis] = builder.getIndexAttr(group);
    Value column = tensor::ExtractSliceOp::create(builder, loc, input, offsets,
                                                  sizes, strides);
    columns.push_back(broadcastColumn(builder, loc, column, axis, width));
  }

  auto outputType = cast<RankedTensorType>(columns.front().getType());
  Value output = tensor::EmptyOp::create(builder, loc, outputType.getShape(),
                                         type.getElementType());
  SmallVector<AffineMap> maps(numGroups + 1,
                              builder.getMultiDimIdentityMap(type.getRank()));
  SmallVector<utils::IteratorType> iterators(type.getRank(),
                                             utils::IteratorType::parallel);
  return linalg::GenericOp::create(
             builder, loc, TypeRange{outputType}, columns, ValueRange{output},
             maps, iterators,
             [&](OpBuilder &nested, Location bodyLoc, ValueRange args) {
               Value index = linalg::IndexOp::create(nested, bodyLoc, axis);
               Value value = args.front();
               for (int64_t group = 1; group < numGroups; ++group) {
                 Value boundary = arith::ConstantIndexOp::create(
                     nested, bodyLoc, group * groupSize);
                 Value before = arith::CmpIOp::create(nested, bodyLoc,
                                                      arith::CmpIPredicate::ult,
                                                      index, boundary);
                 value = arith::SelectOp::create(nested, bodyLoc, before, value,
                                                 args[group]);
               }
               linalg::YieldOp::create(nested, bodyLoc, value);
             })
      .getResult(0);
}

/// Expand each grouped input so `d floordiv c` can be indexed directly by `d`.
struct ExpandGroupedOperands final
    : public OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) return failure();
    MLIRContext *ctx = op.getContext();
    SmallVector<AffineMap> maps = op.getIndexingMapsArray();

    for (OpOperand *operand : op.getDpsInputOperands()) {
      auto srcTy = dyn_cast<RankedTensorType>(operand->get().getType());
      if (!srcTy || !srcTy.hasStaticShape()) continue;
      AffineMap map = maps[operand->getOperandNumber()];
      for (auto [idx, expr] : llvm::enumerate(map.getResults())) {
        int64_t groupSize = 0;
        unsigned dimPos = 0;
        std::optional<int64_t> groups =
            getGroupCount(op, expr, groupSize, dimPos);
        if (!groups && expr == getAffineConstantExpr(0, ctx) &&
            map.getNumDims() == map.getNumResults() &&
            !map.isFunctionOfDim(idx) && srcTy.getDimSize(idx) == 1) {
          dimPos = idx;
          groupSize = op.getStaticLoopRanges()[dimPos];
          if (groupSize > 1) groups = 1;
        }
        // The operand must hold exactly one value per group.
        if (!groups || srcTy.getDimSize(idx) != *groups) continue;

        Location loc = op.getLoc();
        rewriter.setInsertionPoint(op);
        Value expanded =
            expandGroups(rewriter, loc, operand->get(), idx, groupSize);

        SmallVector<AffineExpr> results(map.getResults());
        results[idx] = getAffineDimExpr(dimPos, ctx);
        maps[operand->getOperandNumber()] =
            AffineMap::get(map.getNumDims(), map.getNumSymbols(), results, ctx);
        rewriter.modifyOpInPlace(op, [&] {
          op->setOperand(operand->getOperandNumber(), expanded);
          op.setIndexingMapsAttr(rewriter.getAffineMapArrayAttr(maps));
        });
        return success();
      }
    }
    return failure();
  }
};

struct SimplifyIndexingMaps final
    : gc::impl::SimplifyIndexingMapsBase<SimplifyIndexingMaps> {

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    RewritePatternSet patterns(ctx);
    patterns.add<ExpandGroupedOperands>(ctx);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
