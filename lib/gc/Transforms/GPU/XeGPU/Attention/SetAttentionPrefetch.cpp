//===--- SetAttentionPrefetch.cpp - Insert prefetches for attention -------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AttentionUtils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace mlir::gc {
#define GEN_PASS_DECL_SETATTENTIONPREFETCH
#define GEN_PASS_DEF_SETATTENTIONPREFETCH
#include "gc/Transforms/Passes.h.inc"
} // namespace mlir::gc

namespace {

/// Collect the full transitive dependency chain inside the loop body for a
/// create_nd_tdesc op. Returns ops in topological order.
static SmallVector<Operation *> collectDescDeps(xegpu::CreateNdDescOp descOp,
                                                Region *loopBodyRegion) {
  SmallVector<Operation *> deps;
  DenseSet<Operation *> visited;
  gc::attention::collectDepsInRegion(descOp.getResult(), loopBodyRegion, deps,
                                     visited);
  return deps;
}

/// Clone the full dependency chain, remapping `origIV` -> `newIV`.
/// Returns the cloned create_nd_tdesc result (last op in deps).
static Value cloneDepsWithNewIV(OpBuilder &builder,
                                const SmallVectorImpl<Operation *> &deps,
                                Value origIV, Value newIV) {
  IRMapping mapping;
  mapping.map(origIV, newIV);
  for (Operation *op : deps) builder.clone(*op, mapping);
  return mapping.lookup(deps.back()->getResult(0));
}

/// Create a prefetch_nd op for the given tensor descriptor.
static void emitPrefetch(OpBuilder &builder, Location loc, Value tdesc) {
  auto ctx = builder.getContext();
  auto cachedHint =
      xegpu::CachePolicyAttr::get(ctx, xegpu::CachePolicy::CACHED);

  SmallVector<OpFoldResult> offsets = {builder.getIndexAttr(0),
                                       builder.getIndexAttr(0)};
  xegpu::PrefetchNdOp::create(builder, loc, tdesc, offsets, cachedHint,
                              cachedHint, cachedHint, /*layout=*/nullptr);
}

struct LoadInfo {
  xegpu::LoadNdOp loadOp;
  xegpu::CreateNdDescOp descOp;
  SmallVector<Operation *> deps; // topologically ordered deps inside loop
};

static SmallVector<LoadInfo> collectLoads(scf::ForOp forOp) {
  SmallVector<LoadInfo> loads;
  Region *body = &forOp.getRegion();
  forOp.getBody()->walk([&](xegpu::LoadNdOp loadOp) {
    auto descOp = dyn_cast_or_null<xegpu::CreateNdDescOp>(
        loadOp.getTensorDesc().getDefiningOp());
    if (!descOp) return;
    LoadInfo info;
    info.loadOp = loadOp;
    info.descOp = descOp;
    info.deps = collectDescDeps(descOp, body);
    if (!info.deps.empty()) loads.push_back(std::move(info));
  });
  return loads;
}

struct SetAttentionPrefetch final
    : gc::impl::SetAttentionPrefetchBase<SetAttentionPrefetch> {

  void runOnOperation() override {
    auto moduleOp = getOperation();
    bool changed = false;

    moduleOp->walk([&](scf::ForOp forOp) {
      auto dpasOps = gc::attention::collectDpasOps(forOp);

      if (dpasOps.size() < 2) return;

      auto loads = collectLoads(forOp);
      if (loads.empty()) return;

      Value loopIV = forOp.getInductionVar();
      Value loopStep = forOp.getStep();
      Value loopLB = forOp.getLowerBound();
      Location loc = forOp.getLoc();

      // Only prefetch loads whose address depends on the loop IV.
      SmallVector<LoadInfo *> ivLoads;
      for (auto &info : loads) {
        if (gc::attention::usesValue(info.deps, loopIV))
          ivLoads.push_back(&info);
      }
      if (ivLoads.empty()) return;

      OpBuilder builder(forOp.getContext());

      // Prefetches must not go past the end of K/V (no boundary check, the
      // device faults). So:
      //  1. compute lastIV, the IV of the last iteration: the in-loop
      //     prefetch uses min(iv + step, lastIV);
      //  2. guard the pre-loop prefetch with `lb < ub`.

      builder.setInsertionPoint(forOp);
      Value loopUB = forOp.getUpperBound();

      // IV of the last loop iteration, used to clamp the in-loop prefetch:
      //   lastIV = lb + ((ub - lb - 1) / step) * step
      // e.g. lb = 0, ub = 200, step = 64: iterations 0, 64, 128, 192 ->
      // lastIV = 192. Computed once here;
      Value one = arith::ConstantIndexOp::create(builder, loc, 1);
      Value span = builder.createOrFold<arith::SubIOp>(loc, loopUB, loopLB);
      span = builder.createOrFold<arith::SubIOp>(loc, span, one);
      Value lastIV = builder.createOrFold<arith::DivUIOp>(loc, span, loopStep);
      lastIV = builder.createOrFold<arith::MulIOp>(loc, lastIV, loopStep);
      lastIV = builder.createOrFold<arith::AddIOp>(loc, lastIV, loopLB);

      // === Pre-loop prefetch of the first tile (iv = lb) ===
      // Guarded by `lb < ub`: if the loop has no iterations (e.g. an empty
      // K/V), the tile at `lb` does not exist, so nothing is prefetched.
      Value runs = builder.createOrFold<arith::CmpIOp>(
          loc, arith::CmpIPredicate::slt, loopLB, loopUB);
      auto ifOp = scf::IfOp::create(builder, loc, runs, /*withElse=*/false);
      builder.setInsertionPointToStart(ifOp.thenBlock());
      for (auto *info : ivLoads) {
        Value prefetchDesc =
            cloneDepsWithNewIV(builder, info->deps, loopIV, loopLB);
        emitPrefetch(builder, loc, prefetchDesc);
      }

      // === In-loop prefetch of the next tile: min(iv + step, lastIV) ===
      // On the last iteration `iv + step` is past the end of K/V, so the
      // last iteration prefetches its own tile again instead (a harmless
      // no-op, cheaper than an scf.if on every iteration).
      // e.g. iterations 0, 64, 128, 192 prefetch 64, 128, 192, 192.
      builder.setInsertionPointToStart(forOp.getBody());

      Value nextIV = arith::AddIOp::create(builder, loc, loopIV, loopStep);
      nextIV = arith::MinUIOp::create(builder, loc, nextIV, lastIV);

      for (auto *info : ivLoads) {
        Value prefetchDesc =
            cloneDepsWithNewIV(builder, info->deps, loopIV, nextIV);
        emitPrefetch(builder, loc, prefetchDesc);
      }

      changed = true;
    });

    if (!changed) markAllAnalysesPreserved();
  }
};

} // namespace
