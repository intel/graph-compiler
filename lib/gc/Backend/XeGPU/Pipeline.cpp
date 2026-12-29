//===- Pipeline.cpp - XeGPU backend ---------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <optional>
#include <string>

#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/Pipelines/Passes.h"
#include "mlir/Dialect/LLVMIR/XeVMDialect.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/Transforms/Passes.h"
#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "mlir/Target/LLVM/XeVM/Target.h"
#include "mlir/Target/LLVM/XeVM/Utils.h"
#include "mlir/Target/LLVMIR/Dialect/XeVM/XeVMToLLVMIRTranslation.h"
#include "mlir/Transforms/Passes.h"

#include "gc/Backend/Backend.h"
#include "gc/Backend/PipelineBuilder.h"
#include "gc/Backend/XeGPU/Passes.h"
#include "gc/Transforms/Passes.h"
#include "gc/Utils/Log.h"

namespace mlir::gc {
namespace {
struct XeGPUOptions : PassPipelineOptions<XeGPUOptions> {
  Option<bool> enableAttentionPrefetch{
      *this, "enable-attention-prefetch",
      llvm::cl::desc("Enable the SetAttentionPrefetch pass."),
      llvm::cl::init(false)};
  Option<std::string> igcCmdOptions{
      *this, "igc-cmd-options",
      llvm::cl::desc("Commandline options to pass to IGC compiler."),
      llvm::cl::init("")};
};

struct XeGPUBackend final : Backend {
  StringRef getName() const override { return "xegpu"; }

  void registerDialects(DialectRegistry &registry) const override {
    registry.insert<xegpu::XeGPUDialect, xevm::XeVMDialect>();
    xevm::registerXeVMTargetInterfaceExternalModels(registry);
    registerXeVMDialectTranslation(registry);
  }

  void registerPasses() const override { registerGcXeGPUPasses(); }

  LogicalResult buildPipeline(PipelineBuilder &pb,
                              const GPUPipelineOptions &opts) const override;

  std::optional<StringRef> getCompilerInfo() const override {
    static const std::string info = []() {
      auto i = xevm::SerializeGPUModuleBase::getCompilerInfo();
      if (i.empty()) gcLogE("Unknown GPU compiler version!");
      else gcLogD("GPU compiler: ", i);
      return i;
    }();
    if (info.empty()) return std::nullopt;
    return info;
  }
};

void addAttentionOptimizationPasses(OpPassManager &pm,
                                    const XeGPUOptions &opts) {
  pm.addPass(createHoistAttentionVLoad());
  if (opts.enableAttentionPrefetch) pm.addPass(createSetAttentionPrefetch());
  pm.addPass(createSetAttentionLayouts());
}

LogicalResult
XeGPUBackend::buildPipeline(PipelineBuilder &pb,
                            const GPUPipelineOptions &pipelineOpts) const {
  XeGPUOptions backendOpts;
  if (failed(backendOpts.parseFromString(pipelineOpts.backendOpts)))
    return failure();

  // Command line options for the IGC compiler. They are stored in the xevm
  // target attached to the kernels and passed to the gpu-module-to-binary pass.
  std::string igcCmdOptions =
      backendOpts.igcCmdOptions + " -ze-opt-large-register-file";
  OpPassManager &pm = pb.pm;

  pb.phase("Preprocess", [&]() {
    GpuDevicePropsOptions devProps;
    if (!pipelineOpts.arch.empty()) devProps.arch = pipelineOpts.arch;
    pm.addPass(createGpuDeviceProps(devProps));
    pm.addNestedPass<func::FuncOp>(createTensorConcatToLinalg());
    pm.addNestedPass<func::FuncOp>(createTensorReshapeToLinalg());
  });

  pb.phase("Tiling", [&]() {
    pm.addNestedPass<func::FuncOp>(createTileContraction());
    pm.addNestedPass<func::FuncOp>(createTileGroupedMatmul());
    pm.addNestedPass<func::FuncOp>(createTileAttention());
    pm.addNestedPass<func::FuncOp>(createTileParallel());
    pm.addNestedPass<func::FuncOp>(createGuardEmptyTiles());
    pm.addNestedPass<func::FuncOp>(createSetKernelDepends());
  });

  pb.phase("Decomposition", [&]() {
    pm.addNestedPass<func::FuncOp>(createDecomposition());
    pm.addPass(createSCFForLoopPeeling());
    pm.addPass(createCanonicalizerPass());
  });

  pb.phase("Padding", [&]() {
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

  pb.phase("Vectorization", [&]() {
    pm.addNestedPass<func::FuncOp>(createSimplifyIndexingMaps());
    pm.addNestedPass<func::FuncOp>(createVectorize());
    pm.addNestedPass<func::FuncOp>(createHoistForLoopTransferRead());
    pm.addNestedPass<func::FuncOp>(createPeeledForToIf());
  });

  // Bufferization
  pb.phase("Bufferization", [&]() {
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

  pb.phase("KernelOutlining", [&]() {
    GpuKernelOutlineOptions opts;
    opts.cmdOptions = igcCmdOptions;
    pm.addPass(createGpuKernelOutline(std::move(opts)));
  });

  pb.phase("VectorToXegpu", [&]() {
    pm.addPass(createConvertVectorToXeGPU());
    pm.addPass(createSetGpuFastMath());
    pm.addPass(memref::createExpandStridedMetadataPass());
    addAttentionOptimizationPasses(pm, backendOpts);
    pm.addPass(createLoopInvariantCodeMotionPass());
    pm.addPass(createLoopInvariantSubsetHoistingPass());
    pm.addPass(createMemrefCopyToGpu());
    pm.addPass(createSetLayouts());
  });

  pb.truncate = pipelineOpts.truncate;
  pb.phase("XeGpu", [&]() {
    static auto binFormat = [this]() {
      if (getCompilerInfo()) return "binary";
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
  return success();
}
} // namespace

const Backend &getXeGPUBackend(); // -Wmissing-declarations
const Backend &getXeGPUBackend() {
  static const XeGPUBackend backend;
  return backend;
}
} // namespace mlir::gc
