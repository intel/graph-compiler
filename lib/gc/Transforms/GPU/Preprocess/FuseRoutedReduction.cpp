#include "gc/IR/Attributes.h"
#include "gc/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"

using namespace mlir;
using namespace mlir::gc;

namespace mlir::gc {
#define GEN_PASS_DEF_FUSEROUTEDREDUCTION
#include "gc/Transforms/Passes.h.inc"
} // namespace mlir::gc

namespace {

using Store = bufferization::MaterializeInDestinationOp;

static void emitCombine(Store store, linalg::GenericOp op, Value lut,
                        Value initial, int64_t slots, int64_t width,
                        size_t lanes);

// Match a weighted sum over routing slots. The lookup table and weights share
// (token, slot) indexing; the projected row is read indirectly inside the body.
static void fuse(Store store, size_t lanes) {
  auto dest = dyn_cast<MemRefType>(store.getDest().getType());
  if (!dest || dest.getRank() != 2 || !store.getRestrict() ||
      !store.getWritable() || !isa<func::FuncOp>(store->getParentOp()))
    return;
  auto op = store.getSource().getDefiningOp<linalg::GenericOp>();
  if (!op || !op->hasOneUse() || op.getNumDpsInputs() != 2 ||
      op.getNumDpsInits() != 1 || op.getNumLoops() != 3 ||
      op.getNumParallelLoops() != 2 ||
      op.getIteratorTypesArray().back() != utils::IteratorType::reduction)
    return;
  auto fill = op.getOutputs()[0].getDefiningOp<linalg::FillOp>();
  auto routes = op.getInputs()[0].getDefiningOp<tensor::ExpandShapeOp>();
  if (!routes || routes.getSrcType().getRank() != 1) return;
  auto lut = routes.getResultType();
  auto result = dyn_cast<RankedTensorType>(op.getResult(0).getType());
  if (!fill || !result || result.getRank() != 2 || lut.getRank() != 2 ||
      lut.getDimSize(1) <= 0 || result.getDimSize(1) <= 0 ||
      !isa<FloatType>(result.getElementType()) ||
      !(lut.getElementType().isInteger(32) ||
        lut.getElementType().isInteger(64)))
    return;
  auto *ctx = op.getContext();
  auto token = getAffineDimExpr(0, ctx), column = getAffineDimExpr(1, ctx),
       slot = getAffineDimExpr(2, ctx);
  auto routeMap = AffineMap::get(3, 0, {token, slot}, ctx);
  auto maps = op.getIndexingMapsArray();
  if (maps[0] != routeMap || maps[1] != routeMap ||
      maps[2] != AffineMap::get(3, 0, {token, column}, ctx))
    return;
  Block *body = op.getBody();
  auto guard = body->back().getOperand(0).getDefiningOp<scf::IfOp>();
  if (!guard || guard->getBlock() != body || guard.getNumResults() != 1 ||
      guard.elseYield().getOperand(0) != body->getArgument(2))
    return;
  auto sum = guard.thenYield().getOperand(0).getDefiningOp<arith::AddFOp>();
  if (!sum || sum.getLhs() != body->getArgument(2)) return;
  auto mul = sum.getRhs().getDefiningOp<arith::MulFOp>();
  if (!mul || mul.getRhs() != body->getArgument(1)) return;
  auto read = mul.getLhs().getDefiningOp<tensor::ExtractOp>();
  if (!read || read.getIndices().size() != 2 ||
      read->getBlock() != guard.thenBlock())
    return;
  auto col = read.getIndices()[1].getDefiningOp<linalg::IndexOp>();
  if (!col || col.getDim() != 1 || col->getBlock() != body) return;
  // Only top-level linalg.index ops are remapped to loop indices. Nested
  // regions are cloned as a whole and cannot retain a linalg.index.
  if (body->walk([&](Operation *nested) {
            if (isa<linalg::IndexOp>(nested) && nested->getBlock() != body)
              return WalkResult::interrupt();
            return isa<linalg::IndexOp, linalg::YieldOp, arith::IndexCastOp,
                       arith::CmpIOp, arith::SelectOp, arith::AddIOp,
                       arith::ConstantOp, arith::MulFOp, arith::AddFOp,
                       scf::IfOp, scf::YieldOp, tensor::ExtractOp>(nested)
                       ? WalkResult::advance()
                       : WalkResult::interrupt();
          })
          .wasInterrupted())
    return;
  emitCombine(store, op, routes.getSrc(), fill.getInputs().front(),
              lut.getDimSize(1), result.getDimSize(1), lanes);
  store.erase();
  op.erase();
}

static void emitCombine(Store store, linalg::GenericOp op, Value lut,
                        Value initial, int64_t slots, int64_t width,
                        size_t lanes) {
  Block *body = op.getBody();
  Value weights = op.getInputs()[1];
  OpBuilder builder(store);
  Location loc = store.getLoc();
  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  Value one = arith::ConstantIndexOp::create(builder, loc, 1);
  Value count = arith::ConstantIndexOp::create(builder, loc, slots);
  Value tokens = memref::DimOp::create(builder, loc, store.getDest(), zero);
  auto idx = [&](int64_t value) -> OpFoldResult {
    return builder.getIndexAttr(value);
  };
  // One subgroup covers adjacent columns of a token. Each lane reduces all
  // slots for its own output element, so no atomic updates are needed.
  auto kernel = scf::ForallOp::create(
      builder, loc, SmallVector<OpFoldResult>{idx(0), idx(0)},
      SmallVector<OpFoldResult>{tokens, idx(width)},
      SmallVector<OpFoldResult>{idx(1), idx(lanes)}, ValueRange{},
      std::nullopt);
  auto func = store->getParentOfType<func::FuncOp>();
  std::string base = (func.getSymName() + "_combine").str(), name = base;
  auto module = func->getParentOfType<ModuleOp>();
  for (unsigned suffix = 1;
       KernelAttrs(module, name).exists() || module.lookupSymbol(name);
       ++suffix)
    name = base + std::to_string(suffix);
  kernel->setAttr(GC_ATTR_KERNEL_NAME, builder.getStringAttr(name));
  KernelAttrs attrs(module, name);
  attrs.setThreads({lanes, 1, 1});
  attrs.setSgSize(static_cast<uint32_t>(lanes));
  attrs.save();
  builder.setInsertionPointToStart(kernel.getBody());
  Value token = kernel.getInductionVars()[0];
  Value lane = gpu::ThreadIdOp::create(builder, loc, gpu::Dimension::x);
  Value column =
      arith::AddIOp::create(builder, loc, kernel.getInductionVars()[1], lane);
  if (width % lanes) {
    Value limit = arith::ConstantIndexOp::create(builder, loc, width);
    Value active = arith::CmpIOp::create(
        builder, loc, arith::CmpIPredicate::ult, column, limit);
    auto guard = scf::IfOp::create(builder, loc, active, false);
    builder.setInsertionPointToStart(guard.thenBlock());
  }
  Value start = arith::MulIOp::create(builder, loc, token, count);
  auto sum = scf::ForOp::create(
      builder, loc, zero, count, one, ValueRange{initial},
      [&](OpBuilder &nested, Location bodyLoc, Value slot, ValueRange acc) {
        Value offset = arith::AddIOp::create(nested, bodyLoc, start, slot);
        Value index =
            tensor::ExtractOp::create(nested, bodyLoc, lut, ValueRange{offset});
        Value weight = tensor::ExtractOp::create(nested, bodyLoc, weights,
                                                 ValueRange{token, slot});
        // Preserve the original row calculation and keep the indirect load
        // inside its guard so invalid routes never access the projection.
        IRMapping mapping;
        mapping.map(body->getArgument(0), index);
        mapping.map(body->getArgument(1), weight);
        mapping.map(body->getArgument(2), acc.front());
        Value indices[] = {token, column, slot};
        for (Operation &scalar : body->without_terminator()) {
          if (auto dim = dyn_cast<linalg::IndexOp>(scalar))
            mapping.map(dim.getResult(), indices[dim.getDim()]);
          else nested.clone(scalar, mapping);
        }
        Value next = mapping.lookup(body->back().getOperand(0));
        scf::YieldOp::create(nested, bodyLoc, next);
      });
  memref::StoreOp::create(builder, loc, sum.getResult(0), store.getDest(),
                          ValueRange{token, column});
}

struct FuseRoutedReduction
    : mlir::gc::impl::FuseRoutedReductionBase<FuseRoutedReduction> {
  void runOnOperation() override {
    auto sizes = DevAttrs(getOperation()).getSgSizes();
    if (sizes && !sizes->empty() && sizes->front())
      getOperation().walk([&](Store store) { fuse(store, sizes->front()); });
  }
};
} // namespace