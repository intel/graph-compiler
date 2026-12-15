//===- DropUnitDims.cpp - Drop unit dims ------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace mlir::gc {
#define GEN_PASS_DECL_DROPUNITDIMS
#define GEN_PASS_DEF_DROPUNITDIMS
#include "gc/Transforms/Passes.h.inc"
} // namespace mlir::gc

namespace {
// Match transfer_read -> broadcast -> transpose -> shape_cast, where the last
// tile axis contains multiple quantization groups. Read the groups separately
// along the contiguous channel axis and select each group's consecutive range.
struct SplitGroupedRead : OpRewritePattern<vector::ShapeCastOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::ShapeCastOp cast,
                                PatternRewriter &rewriter) const override {
    auto transpose = cast.getSource().getDefiningOp<vector::TransposeOp>();
    if (!transpose) return failure();
    auto broadcast = transpose.getVector().getDefiningOp<vector::BroadcastOp>();
    if (!broadcast) return failure();
    auto read = broadcast.getSource().getDefiningOp<vector::TransferReadOp>();
    if (!read || read.getMask() || read->getParentOfType<vector::MaskOp>() ||
        read.hasOutOfBoundsDim() || !read.getPermutationMap().isMinorIdentity())
      return failure();

    auto src = dyn_cast<MemRefType>(read.getBase().getType());
    auto tile = read.getVectorType();
    auto result = cast.getResultVectorType();
    auto expanded = broadcast.getResultVectorType();
    int64_t rank = tile.getRank();
    if (!src || rank < 2 || src.getRank() < rank ||
        src.getElementType() != tile.getElementType())
      return failure();
    if (tile.isScalable() || expanded.isScalable() || result.isScalable())
      return failure();

    int64_t numGroups = tile.getShape().back();
    if (numGroups < 2 || result.getRank() != rank ||
        expanded.getRank() != rank + 1 ||
        expanded.getShape().drop_front() != tile.getShape() ||
        tile.getShape().drop_back() != result.getShape().drop_back())
      return failure();

    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(src.getStridesAndOffset(strides, offset)) ||
        strides[strides.size() - 2] != 1 || strides.back() == 1)
      return failure();

    // Move the broadcast axis after the group axis so the shape cast flattens
    // the repeats of each group consecutively, rather than interleaving them.
    for (auto [axis, dim] : llvm::enumerate(transpose.getPermutation()))
      if (dim != (static_cast<int64_t>(axis) + 1) % (rank + 1))
        return failure();

    auto shape = llvm::to_vector(tile.getShape());
    shape.back() = 1;
    auto column = VectorType::get(shape, tile.getElementType());
    auto width = result.getShape().back();
    shape.insert(shape.begin(), width);
    auto repeated = VectorType::get(shape, tile.getElementType());
    auto loc = read.getLoc();
    SmallVector<Value> indices(read.getIndices());
    auto maskType = VectorType::get({width}, rewriter.getI1Type());
    int64_t groupWidth = expanded.getShape().front();
    Value merged;
    rewriter.setInsertionPoint(read);
    for (int64_t group = 0; group < numGroups; ++group) {
      if (group) {
        Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
        indices.back() =
            arith::AddIOp::create(rewriter, loc, indices.back(), one);
      }
      Value value = vector::TransferReadOp::create(
          rewriter, loc, column, read.getBase(), indices,
          read.getPermutationMapAttr(), read.getPadding(), Value{},
          read.getInBoundsAttr());
      value = vector::BroadcastOp::create(rewriter, loc, repeated, value);
      value = vector::TransposeOp::create(rewriter, loc, value,
                                          transpose.getPermutation());
      value = vector::ShapeCastOp::create(rewriter, loc, result, value);
      if (!merged) {
        merged = value;
        continue;
      }
      SmallVector<bool> mask(width);
      std::fill_n(mask.begin(), group * groupWidth, true);
      Value select = arith::ConstantOp::create(
          rewriter, loc,
          DenseElementsAttr::get(maskType, ArrayRef<bool>(mask)));
      select = vector::BroadcastOp::create(
          rewriter, loc, result.clone(rewriter.getI1Type()), select);
      merged = arith::SelectOp::create(rewriter, loc, select, merged, value);
    }
    rewriter.replaceOp(cast, merged);
    return success();
  }
};

struct DropUnitDims final : gc::impl::DropUnitDimsBase<DropUnitDims> {

  void runOnOperation() override {
    auto fn = getOperation();
    // Drop the inner most unit dims from vector transfers
    RewritePatternSet patterns(&getContext());
    patterns.add<SplitGroupedRead>(&getContext());
    vector::populateDropInnerMostUnitDimsXferOpPatterns(patterns);
    vector::ShapeCastOp::getCanonicalizationPatterns(patterns, &getContext());
    if (failed(applyPatternsGreedily(fn, std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace
