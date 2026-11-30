//===- SetLayouts.cpp - Set XeGPU layouts on DPAS ops --------------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "mlir/Dialect/XeGPU/uArch/IntelGpuXe2.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "gc/IR/Attributes.h"
#include <optional>
#include <utility>

using namespace mlir;

namespace mlir::gc {
#define GEN_PASS_DECL_SETLAYOUTS
#define GEN_PASS_DEF_SETLAYOUTS
#include "gc/Transforms/Passes.h.inc"
} // namespace mlir::gc

namespace {

using namespace mlir::gc;

xegpu::LayoutAttr makeLayout(MLIRContext *ctx, ArrayRef<int32_t> sgLayout,
                             ArrayRef<int32_t> sgData) {
  return xegpu::LayoutAttr::get(
      ctx, /*sg_layout=*/DenseI32ArrayAttr::get(ctx, sgLayout),
      /*sg_data=*/DenseI32ArrayAttr::get(ctx, sgData),
      /*inst_data=*/nullptr,
      /*lane_layout=*/nullptr,
      /*lane_data=*/nullptr, /*order=*/nullptr);
}

std::optional<SmallVector<int32_t>> adjustLayout(Operation *op,
                                                 SmallVector<int32_t> &shape) {
  auto fn = op->getParentOfType<gpu::GPUFuncOp>();
  if (!fn) return std::nullopt;
  auto rank = shape.size();
  if (rank < 2) return std::nullopt;
  auto sgLayout = KernelAttrs(op, fn.getName().str()).getSgLayout();
  if (!sgLayout) return std::nullopt;

  // Only the innermost 2 dims are tiled, the leading ones are always 1.
  auto s = sgLayout->size();
  int32_t n = s ? static_cast<int32_t>((*sgLayout)[s - 1]) : 1;
  int32_t m = s > 1 ? static_cast<int32_t>((*sgLayout)[s - 2]) : 1;
  if (shape[rank - 2] % m || shape[rank - 1] % n) return std::nullopt;
  SmallVector<int32_t> layout(rank, 1);
  layout[rank - 2] = m;
  layout[rank - 1] = n;
  shape[rank - 2] /= m;
  shape[rank - 1] /= n;
  return layout;
}

struct DpasPattern : OpRewritePattern<xegpu::DpasOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(xegpu::DpasOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getLayoutA()) return failure();
    SmallVector<int32_t> dataC(
        cast<VectorType>(op.getAcc().getType()).getShape());
    auto layoutC = adjustLayout(op, dataC);
    if (!layoutC) return failure();
    SmallVector<int32_t> layoutA(*layoutC);
    SmallVector<int32_t> layoutB(*layoutC);
    SmallVector<int32_t> dataA(
        cast<VectorType>(op.getLhs().getType()).getShape());
    SmallVector<int32_t> dataB(
        cast<VectorType>(op.getRhs().getType()).getShape());
    dataA[dataA.size() - 2] /= layoutA[dataA.size() - 2];
    dataB[dataB.size() - 1] /= layoutB[dataB.size() - 1];
    auto ctx = op.getContext();
    op.setLayoutAAttr(makeLayout(ctx, layoutA, dataA));
    op.setLayoutBAttr(makeLayout(ctx, layoutB, dataB));
    op.setLayoutCdAttr(makeLayout(ctx, *layoutC, dataC));
    return success();
  }
};

template <typename OpTy> struct StorePattern : OpRewritePattern<OpTy> {
  using OpRewritePattern<OpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    if (op.getLayout()) return failure();
    auto shape = op.getValueType().getShape();
    if (shape.size() < 2) return failure();
    SmallVector<int32_t> data(shape.begin(), shape.end());
    auto layout = adjustLayout(op, data);
    if (!layout) return failure();
    op.setLayoutAttr(makeLayout(op.getContext(), *layout, data));
    return success();
  }
};

// A transpose that only moves unit dimensions does not move any element, so it
// is a shape_cast. Layout propagation handles a shape_cast of a row loaded with
// a sub-byte element type, but not a transpose of it.
struct UnitDimTransposePattern : OpRewritePattern<vector::TransposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::TransposeOp op,
                                PatternRewriter &rewriter) const override {
    VectorType srcTy = op.getSourceVectorType();
    if (srcTy.isScalable()) return failure();
    int64_t last = -1;
    for (int64_t d : op.getPermutation()) {
      if (srcTy.getDimSize(d) == 1) continue;
      if (d < last) return failure();
      last = d;
    }
    rewriter.replaceOpWithNewOp<vector::ShapeCastOp>(op, op.getResultVectorType(),
                                                     op.getVector());
    return success();
  }
};

// For kernels with the `a_load_width` attribute (W, e.g. 32), loads the dpas A
// operand, an [R, K] f16 tile with R <= 32, in [R, W] blocks instead of the
// [8, 16] blocks of the dpas, and issues the load first in the loop body:

// For kernels with the `a_load_width` attribute W, gives the loads of the
// dpas A operand an [R, W] instruction block instead of the [8, 16] block of
// the dpas:
//
//   %a = xegpu.load_nd %t <{layout = <sg_layout, sg_data, inst_data = [R, W]>}>
//   xegpu.dpas %a, ... <{layout_a = <sg_layout, sg_data>, ...}>
//
// Each subgroup then loads its [R, K] tile of A in K / W 2D block loads
// instead of R / 8 * K / 16 ones. Layout propagation keeps the layout of the
// load and resolves the conflict with the dpas layout; the two layouts only
// differ in their instruction blocks, so the conversion stays in registers.
//
// Applies to a 16-bit load of R <= 32 rows (the 2D block height limit), R a
// multiple of 8, used only as the A operand of dpas ops that share one layout
// in which each subgroup takes all R rows.
static void setALoadLayouts(Operation *root) {
  root->walk([](xegpu::LoadNdOp load) {
    if (load.getLayoutAttr()) return;
    auto fn = load->getParentOfType<gpu::GPUFuncOp>();
    if (!fn) return;
    std::optional<size_t> width =
        KernelAttrs(load, fn.getName().str()).getALoadWidth();
    if (!width) return;
    auto ty = dyn_cast<VectorType>(load.getType());
    if (!ty || ty.getRank() != 2 ||
        !(ty.getElementType().isF16() || ty.getElementType().isBF16()))
      return;
    int64_t rows = ty.getDimSize(0), cols = ty.getDimSize(1);
    auto w = static_cast<int64_t>(*width);
    if (w % 16 || w > 32 || rows > 32 || rows % 8 || cols % w) return;

    xegpu::LayoutAttr layoutA;
    for (Operation *user : load->getUsers()) {
      auto dpas = dyn_cast<xegpu::DpasOp>(user);
      if (!dpas || dpas.getLhs() != load.getResult()) return;
      auto la = dyn_cast_or_null<xegpu::LayoutAttr>(dpas.getLayoutAAttr());
      if (!la || la.getInstData() || (layoutA && la != layoutA)) return;
      layoutA = la;
    }
    if (!layoutA) return;
    auto sgData = layoutA.getSgData();
    if (!sgData || sgData.size() != 2 || sgData[0] != rows || sgData[1] % w)
      return;

    MLIRContext *ctx = load.getContext();
    SmallVector<int32_t> instData{static_cast<int32_t>(rows),
                                  static_cast<int32_t>(w)};
    load.setLayoutAttr(xegpu::LayoutAttr::get(
        ctx, layoutA.getSgLayout(), sgData,
        DenseI32ArrayAttr::get(ctx, instData), /*lane_layout=*/nullptr,
        /*lane_data=*/nullptr, /*order=*/nullptr));
  });
}

// For kernels with the `a_load_width` attribute, issues the loads of the dpas
// A operand first in their block: moves each one, with its descriptor, right
// after the last op it depends on. In the K loop of a dequantized grouped
// matmul this puts the x load before the dequantization of the weights, so
// that its latency is hidden behind the ALU work; IGC does not move it there
// itself.
static void hoistALoads(Operation *root) {
  SmallVector<xegpu::LoadNdOp> loads;
  root->walk([&](xegpu::LoadNdOp load) {
    auto fn = load->getParentOfType<gpu::GPUFuncOp>();
    if (!fn || !KernelAttrs(load, fn.getName().str()).getALoadWidth()) return;
    if (load->use_empty() ||
        !llvm::all_of(load->getUsers(), [&](Operation *user) {
          auto dpas = dyn_cast<xegpu::DpasOp>(user);
          return dpas && dpas.getLhs() == load.getResult();
        }))
      return;
    loads.push_back(load);
  });
  for (xegpu::LoadNdOp load : loads) {
    Block *block = load->getBlock();
    auto tdesc = load.getTensorDesc().getDefiningOp<xegpu::CreateNdDescOp>();
    if (!tdesc || tdesc->getBlock() != block) continue;
    // The last op of the block that the descriptor or the load depends on.
    Operation *anchor = nullptr;
    auto update = [&](Value v) {
      Operation *def = v.getDefiningOp();
      if (def && def != tdesc && def->getBlock() == block &&
          (!anchor || anchor->isBeforeInBlock(def)))
        anchor = def;
    };
    for (Value v : tdesc->getOperands()) update(v);
    for (Value v : load->getOperands()) update(v);
    if (anchor) {
      tdesc->moveAfter(anchor);
    } else {
      tdesc->moveBefore(block, block->begin());
    }
    load->moveAfter(tdesc);
  }
}

struct SetLayouts final : ::mlir::gc::impl::SetLayoutsBase<SetLayouts> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<DpasPattern>(&getContext());
    patterns.add<StorePattern<xegpu::StoreNdOp>>(&getContext());
    patterns.add<StorePattern<xegpu::StoreScatterOp>>(&getContext());
    patterns.add<UnitDimTransposePattern>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
    // After DpasPattern: uses the layouts of the dpas ops.
    setALoadLayouts(getOperation());
    hoistALoads(getOperation());
  }
};

} // namespace
