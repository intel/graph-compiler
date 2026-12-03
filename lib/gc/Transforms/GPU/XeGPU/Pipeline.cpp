//===- Pipeline.cpp - Graph Compiler GPU pipeline ---------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "gc/Transforms/GPU/Pipeline.h"
#include "gc/Transforms/Passes.h"
#include "gc/Transforms/TensorMaskingOpInterface.h"
#include "gc/Utils/Misc.h"
#include "mlir/Conversion/VectorToXeGPU/VectorToXeGPU.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/Pipelines/Passes.h"
#include "mlir/Dialect/LLVMIR/XeVMDialect.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemorySlotInterfacesImpl.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/Transforms/Passes.h"
#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVM/XeVM/Target.h"
#include "mlir/Target/LLVMIR/Dialect/XeVM/XeVMToLLVMIRTranslation.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/Debug.h"

namespace mlir::gc {

namespace {
struct TruncatingPrintIRPass
    : PassWrapper<TruncatingPrintIRPass, OperationPass<>> {
  std::string label;
  llvm::raw_ostream &stream;
  bool truncate;
  TruncatingPrintIRPass(StringRef label, llvm::raw_ostream &stream,
                        bool truncate)
      : label(label.str()), stream(stream), truncate(truncate) {}
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TruncatingPrintIRPass)

  void runOnOperation() override {
    stream << "// -----// IR Dump " << label << " //----- //\n";

    if (truncate) {
      std::string buf;
      llvm::raw_string_ostream os(buf);
      getOperation()->print(os);

      constexpr size_t kKeep = 32;
      auto tr = [&](StringRef marker, bool closeParen) {
        std::string result;
        size_t pos = 0;
        while (pos < buf.size()) {
          size_t found = buf.find(marker, pos);
          if (found == std::string::npos) {
            result += buf.substr(pos);
            buf = result;
            return;
          }
          result += buf.substr(pos, found - pos);
          size_t start = found + marker.size();
          size_t end = buf.find('"', start);
          size_t len = end - start;
          result += marker;
          result += buf.substr(start, std::min(len, kKeep));
          if (len > kKeep)
            result += "...<" + std::to_string(len) + " chars>...";
          result += '"';
          if (closeParen) result += ')';
          pos = end + (closeParen ? 2 : 1); // skip closing `"` [and `)`]
        }
        buf = result;
      };
      tr("bin = \"", false);
      tr("_SPIRV(\"", true);
      tr("_Bin(\"", true);
      stream << buf << "\n";
    } else {
      getOperation()->print(stream);
    }

    markAllAnalysesPreserved();
  }
};
} // namespace

void registerXeGPUDialects(DialectRegistry &registry) {
  registerGraphCompilerPasses();
  registry.insert<xegpu::XeGPUDialect, xevm::XeVMDialect>();
  memref::registerDestructurableTypeInterfaceExternalModels(registry);
  xevm::registerXeVMTargetInterfaceExternalModels(registry);
  registerTensorMaskingOpInterfaceForLinalg(registry);
  registerXeVMDialectTranslation(registry);
}

static void
addAttentionOptimizationPasses(OpPassManager &pm,
                               const GPUPipelineOptions &pipelineOpts) {
  pm.addPass(createHoistAttentionVLoad());
  if (pipelineOpts.enableAttentionPrefetch)
    pm.addPass(createSetAttentionPrefetch());
  pm.addPass(createSetAttentionLayouts());
}

void populateXeGPUPipeline(OpPassManager &pm,
                           const GPUPipelineOptions &pipelineOpts) {
  static bool dumpIr = gcGetEnv("GC_DUMP_IR", false);
  llvm::raw_ostream &dumpStream =
      pipelineOpts.dumpStream ? *pipelineOpts.dumpStream : llvm::dbgs();
  bool dump = pipelineOpts.dump || dumpIr;
  bool truncate = false;
  auto createPrintPass = [&](const char *name) {
    return std::make_unique<TruncatingPrintIRPass>(name, dumpStream, truncate);
  };
  auto phase = [&](const char *name, std::function<void()> func) {
    func();
    pm.addPass(createCSEPass());
    pm.addPass(createCanonicalizerPass());
    if (!dump) return;
    pm.addPass(createPrintPass(name));
  };

  GpuDevicePropsOptions deviceProps;
  if (pipelineOpts.deviceProps) {
    deviceProps = *pipelineOpts.deviceProps;
  }
  // Command line options for the IGC compiler. They are stored in the xevm
  // target attached to the kernels and passed to the gpu-module-to-binary pass.
  std::string igcCmdOptions =
      pipelineOpts.igcCmdOptions + " -ze-opt-large-register-file";

  pm.addPass(createCanonicalizerPass());
  if (dump) pm.addPass(createPrintPass("Initial"));

  phase("Preprocess", [&]() {
    pm.addPass(createGpuDeviceProps(deviceProps));
    pm.addNestedPass<func::FuncOp>(createTensorConcatToLinalg());
    pm.addNestedPass<func::FuncOp>(createTensorReshapeToLinalg());
  });

  phase("Tiling", [&]() {
    pm.addNestedPass<func::FuncOp>(createTileContraction());
    pm.addNestedPass<func::FuncOp>(createTileGroupedMatmul());
    pm.addNestedPass<func::FuncOp>(createTileAttention());
    pm.addNestedPass<func::FuncOp>(createTileParallel());
    pm.addNestedPass<func::FuncOp>(createGuardEmptyTiles());
    pm.addNestedPass<func::FuncOp>(createSetKernelDepends());
  });

  phase("Decomposition", [&]() {
    pm.addNestedPass<func::FuncOp>(createDecomposition());
    pm.addPass(createSCFForLoopPeeling());
    pm.addPass(createCanonicalizerPass());
  });

  phase("Padding", [&]() {
    pm.addNestedPass<func::FuncOp>(createApplyPaddingLevel());
    pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
    pm.addNestedPass<func::FuncOp>(createCSEPass());
    pm.addNestedPass<func::FuncOp>(createLinalgGeneralizeNamedOpsPass());
    pm.addNestedPass<func::FuncOp>(createApplyPaddingLevel());
    pm.addNestedPass<func::FuncOp>(createLinalgSpecializeGenericOpsPass());
    pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
    pm.addNestedPass<func::FuncOp>(createCSEPass());
    pm.addNestedPass<func::FuncOp>(createHoistStaticForInit());
    pm.addNestedPass<func::FuncOp>(createFoldPadRoundtrip());
  });

  phase("Vectorization", [&]() {
    pm.addNestedPass<func::FuncOp>(createSimplifyIndexingMaps());
    pm.addNestedPass<func::FuncOp>(createVectorize());
    pm.addNestedPass<func::FuncOp>(createHoistForLoopTransferRead());
    pm.addNestedPass<func::FuncOp>(createPeeledForToIf());
  });

  // Bufferization
  phase("Bufferization", [&]() {
    bufferization::OneShotBufferizePassOptions opts;
    opts.allowReturnAllocsFromLoops = true;
    opts.bufferizeFunctionBoundaries = true;
    opts.functionBoundaryTypeConversion =
        bufferization::LayoutMapOption::IdentityLayoutMap;
    pm.addPass(bufferization::createOneShotBufferizePass(opts));
    opts.allowReturnAllocsFromLoops = false;
    pm.addPass(bufferization::createOneShotBufferizePass(opts));

    pm.addPass(bufferization::createEmptyTensorEliminationPass());
    pm.addPass(bufferization::createEmptyTensorToAllocTensorPass());
    pm.addPass(bufferization::createDropEquivalentBufferResultsPass());
    pm.addPass(bufferization::createBufferResultsToOutParamsPass(
        {true, true, true, true}));
    pm.addPass(memref::createFoldMemRefAliasOpsPass());
    pm.addNestedPass<func::FuncOp>(createCSEPass());
    pm.addNestedPass<func::FuncOp>(createCanonicalizerPass());
    pm.addNestedPass<func::FuncOp>(createRemoveAllocs());
    pm.addNestedPass<func::FuncOp>(createDropUnitDims());
    pm.addNestedPass<func::FuncOp>(createNormalizeMemrefLayouts());
  });

  phase("KernelOutlining", [&]() {
    GpuKernelOutlineOptions opts;
    opts.cmdOptions = igcCmdOptions;
    pm.addPass(createGpuKernelOutline(std::move(opts)));
  });

  phase("VectorToXegpu", [&]() {
    pm.addPass(createConvertVectorToXeGPU());
    pm.addPass(createSetGpuFastMath());
    pm.addPass(memref::createExpandStridedMetadataPass());
    addAttentionOptimizationPasses(pm, pipelineOpts);
    pm.addPass(createLoopInvariantCodeMotionPass());
    pm.addPass(createLoopInvariantSubsetHoistingPass());
    pm.addPass(createMemrefCopyToGpu());
    pm.addPass(createSetLayouts());
  });

  truncate = pipelineOpts.truncate;
  phase("XeGpu", [&]() {
    static auto binFormat = []() {
      if (!getGpuCompilerInfo().empty()) return "binary";
      gcLogE("GPU kernels are lowered to SPIR-V and will be compiled by the "
             "driver!");
      return "isa";
    }();
    gpu::GPUToXeVMPipelineOptions opts;
    opts.use64bitIndex = true;
    opts.binaryFormat = binFormat;
    opts.cmdOptions = igcCmdOptions;
    // The xevm target is attached by the GpuKernelOutline pass, with the chip
    // taken from the device attributes. The upstream pipeline would attach
    // another target with a statically configured chip and, since the two are
    // not identical, each kernel would be compiled once per target. Disable
    // the upstream attach by matching no module name.
    opts.xevmModuleMatcher = "^$";
    gpu::buildLowerToXeVMPassPipeline(pm, opts);
  });

  phase("GpuToGcGpu",
        [&]() { pm.addPass(createGpuToGcGpu({pipelineOpts.wait})); });
}

} // namespace mlir::gc
