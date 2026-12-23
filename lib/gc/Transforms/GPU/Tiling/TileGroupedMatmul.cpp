#include "TilingUtils.h"
#include "gc/Dialect/Linalgx/LinalgxDialect.h"
#include "gc/Dialect/Linalgx/LinalgxOps.h"

namespace mlir::gc {
#define GEN_PASS_DECL_TILEGROUPEDMATMUL
#define GEN_PASS_DEF_TILEGROUPEDMATMUL
#include "gc/Transforms/Passes.h.inc"
} // namespace mlir::gc

namespace {

// Tiles 'linalgx.grouped_matmul' at the work-group level and the contraction it
// decomposes into at the sub-group level.
//
// The pass must run *after* TileContraction: by then every plain contraction is
// already marked with 'gc.tiling.level', so the WG search only picks up
// grouped_matmul ops, while the sub-group search still finds the contraction
// this op's getTiledImplementation() emits inside the freshly created WG loop.
struct TileGroupedMatmul final
    : TilingPass<::mlir::gc::impl::TileGroupedMatmulBase<TileGroupedMatmul>> {
  // Size of the K loop of the contraction emitted by getTiledImplementation().
  static constexpr size_t kReductionTile = 64;
  // Row tile of a grouped matmul with dequantized weights
  static constexpr size_t kDequantRowTile = 16;
  // Block width of the x loads of a grouped matmul with dequantized weights:
  // 32 f16 elements, the widest 2D block load.
  static constexpr size_t kALoadWidth = 32;

  bool isSupportedOp(TilingInterface ti) override {
    return isa<linalgx::GroupedMatmulOp>(ti) || isMatmulOp(ti);
  }

  bool isHorizontallyFusible(TilingInterface ti) override {
    return isa<linalgx::GroupedMatmulOp>(ti);
  }

  // Both ops must use the same expert boundaries and read the same token or
  // weight tensor over the same iteration dimensions.
  bool isCompatibleForHorizontalFusion(TilingInterface lhs,
                                       TilingInterface rhs) override {
    auto a = cast<linalgx::GroupedMatmulOp>(lhs.getOperation());
    auto b = cast<linalgx::GroupedMatmulOp>(rhs.getOperation());
    if (a.getOffsets() != b.getOffsets()) return false;
    return (a.getLhs() == b.getLhs() && a.getLhsMap() == b.getLhsMap()) ||
           (a.getWeights() == b.getWeights() &&
            a.getWeightsMap() == b.getWeightsMap());
  }

  void computeWgTiles(Target &tg) override {
    // The generic search handles the (expert, m, n) parallel domain as-is: it
    // sets the leading dims to 1 and picks the M/N tiles from the target's
    // block sizes, so the 2-D matmul emitted by getTiledImplementation() gets a
    // real 2-D sub-group layout. Unlike a block-aligned formulation, the M tile
    // is free here - getTiledImplementation() clamps each tile to the group's
    // real length, so no tile can cross a group boundary.
    TilingPass::computeWgTiles(tg);
    if (!isa<linalgx::GroupedMatmulOp>(tg.op.getOperation())) return;
    // One expert per tile; the search does this already, enforce it anyway
    // because getTiledImplementation() rejects anything else.
    using GMM = linalgx::GroupedMatmulOp;
    tg.tiles[GMM::kExpertDim] = 1;
    tg.sgTiles[GMM::kExpertDim] = 1;
    // Order the work-group loop as (n, m, expert)
    tg.interchange = {GMM::kNDim, GMM::kMDim, GMM::kExpertDim, GMM::kKDim};
    // Do not split along M when only the weights are computed (e.g.
    // dequantized): subgroups along M would dequantize the same columns.
    // sg_layout = tiles / sgTiles, so sgTiles[M] = tiles[M] gives
    // sg_layout = [1, 1, tiles[N] / sgTiles[N]], e.g. [1, 1, 2].
    auto gmm = cast<GMM>(tg.op.getOperation());
    bool dequantized = tg.tiles[GMM::kMDim] && isComputed(gmm.getWeights()) &&
                       !isComputed(gmm.getLhs());
    // A tile is clamped to the rows of its expert. MoE groups are small
    // (e.g. 16 rows per expert for 4096 tokens over 256 experts), so a 32-row
    // tile is often half padding. Use 16-row tiles for dequantized weights.
    // FIXME: we should select the row-tile size in runtime based on the expert size
    if (dequantized && tg.tiles[GMM::kMDim] > kDequantRowTile)
      tg.tiles[GMM::kMDim] = kDequantRowTile;
    if (!dequantized) return;
    tg.sgTiles[GMM::kMDim] = tg.tiles[GMM::kMDim];
    // Each subgroup then loads the x tile of all the rows: let it load x in
    // [rows, 32] blocks, see SetLayouts.
    tg.kernelAttrs.setALoadWidth(kALoadWidth);
  }

  // The value is computed by a parallel linalg.generic, e.g. a dequantization
  // `(w - zp) * scale`. A generic that only yields its inputs (a copy or a
  // broadcast) does not count: there is nothing to recompute.
  static bool isComputed(Value v) {
    auto generic = v.getDefiningOp<linalg::GenericOp>();
    return generic && isParallel(generic) &&
           !isa<linalg::YieldOp>(generic.getBody()->front());
  }

  void computeSgTiles(Target &tg) override {
    if (isa<linalgx::GroupedMatmulOp>(tg.op.getOperation())) {
      // Nothing to do: the reduction loop is created when the contraction
      // emitted by getTiledImplementation() is tiled.
      std::fill(tg.tiles.begin(), tg.tiles.end(), 0);
      return;
    }
    TilingPass::computeSgTiles(tg);
    for (auto [i, r] : llvm::enumerate(tg.reductions)) {
      if (r) {
        tg.tiles[i] = kReductionTile;
        tg.sgTiles[i] = kReductionTile;
      }
    }
  }

  LoopLikeOpInterface apply(Target &tg, bool fuseWgOps = true,
                            bool simplify = true) override {
    bool grouped = isa<linalgx::GroupedMatmulOp>(tg.op.getOperation());
    if (!grouped) return TilingPass::apply(tg, fuseWgOps, simplify);

    using GMM = linalgx::GroupedMatmulOp;
    int64_t outputTiles[] = {static_cast<int64_t>(tg.tiles[GMM::kMDim]),
                             static_cast<int64_t>(tg.tiles[GMM::kNDim])};
    auto loop = TilingPass::apply(tg, fuseWgOps, simplify);
    if (!loop) return loop;

    auto tagConversion = [&](Operation *op) {
      auto generic = dyn_cast_or_null<linalg::GenericOp>(op);
      if (generic &&
          isa<arith::ExtFOp, arith::TruncFOp>(generic.getBody()->front()))
        mergeWgTileSizesAttr(generic, outputTiles);
    };
    loop->walk([&](linalg::MatmulOp matmul) {
      tagConversion(matmul.getDpsInits().front().getDefiningOp());
      for (Operation *user : matmul.getResult(0).getUsers())
        tagConversion(user);
    });
    return loop;
  }
};

} // namespace
