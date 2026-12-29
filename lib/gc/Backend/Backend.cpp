//===- Backend.cpp - Compilation backends and GPU pipeline ------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/TargetSelect.h"

#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ComplexToLLVM/ComplexToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/GPUCommon/GPUToLLVM.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/Transforms/BufferDeallocationOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Extensions/AllExtensions.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/ControlFlow/Transforms/BufferDeallocationOpInterfaceImpl.h"
#include "mlir/Dialect/ControlFlow/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/Extensions/AllExtensions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/GPU/Transforms/BufferDeallocationOpInterfaceImpl.h"
#include "mlir/Dialect/GPU/Transforms/IndexedAccessOpInterfaceImpl.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/AllInterfaces.h"
#include "mlir/Dialect/Linalg/Transforms/RuntimeVerifiableOpInterfaceImpl.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/IR/MemorySlotInterfacesImpl.h"
#include "mlir/Dialect/MemRef/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/Transforms/AllocationOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/Transforms/RuntimeVerifiableOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/Transforms/BufferDeallocationOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Extensions/AllExtensions.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/IR/TensorInferTypeOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/TensorTilingInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/RuntimeVerifiableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/SubsetOpInterfaceImpl.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Vector/Transforms/IndexedAccessOpInterfaceImpl.h"
#include "mlir/Dialect/Vector/Transforms/SubsetOpInterfaceImpl.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/GPU/GPUToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Transforms/Passes.h"

#include "gc/Backend/Backend.h"
#include "gc/Backend/PipelineBuilder.h"
#include "gc/Dialect/Linalgx/LinalgxDialect.h"
#include "gc/Transforms/Passes.h"
#include "gc/Transforms/TensorMaskingOpInterface.h"
#include "gc/Utils/Log.h"

namespace mlir::gc {

#define GC_BACKEND(name) const Backend &get##name##Backend();
#include "gc/Backend/Backends.def"

llvm::ArrayRef<const Backend *> Backend::all() {
  static const Backend *const backends[] = {
#define GC_BACKEND(name) &get##name##Backend(),
#include "gc/Backend/Backends.def"
  };
  return backends;
}

const Backend *Backend::find(llvm::StringRef name) {
  for (auto *backend : all())
    if (name.empty() || backend->getName() == name) return backend;

  auto names =
      llvm::map_range(all(), [](auto *backend) { return backend->getName(); });
  gcLogE("Unknown backend '", name,
         "'. Available backends: ", llvm::join(names, ", "));
  return nullptr;
}

DialectRegistry &getDialectRegistry() {
  static mlir::DialectRegistry registry = []() {
    mlir::gc::registerGraphCompilerPasses();
    mlir::DialectRegistry registry;
    registry.insert<mlir::affine::AffineDialect, mlir::arith::ArithDialect,
                    mlir::bufferization::BufferizationDialect,
                    mlir::cf::ControlFlowDialect, mlir::DLTIDialect,
                    mlir::func::FuncDialect, mlir::gpu::GPUDialect,
                    mlir::index::IndexDialect, mlir::linalg::LinalgDialect,
                    mlir::linalgx::LinalgxDialect, mlir::LLVM::LLVMDialect,
                    mlir::math::MathDialect, mlir::memref::MemRefDialect,
                    mlir::scf::SCFDialect, mlir::tensor::TensorDialect,
                    mlir::ub::UBDialect, mlir::vector::VectorDialect>();
    mlir::LLVM::registerInlinerInterface(registry);
    mlir::affine::registerValueBoundsOpInterfaceExternalModels(registry);
    mlir::arith::registerValueBoundsOpInterfaceExternalModels(registry);
    mlir::arith::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::arith::registerBufferDeallocationOpInterfaceExternalModels(registry);
    mlir::bufferization::registerAllExtensions(registry);
    mlir::bufferization::registerBufferizableOpInterfaceExternalModels(
        registry);
    mlir::bufferization::func_ext::
        registerBufferizableOpInterfaceExternalModels(registry);
    mlir::func::registerAllExtensions(registry);
    mlir::tensor::registerAllExtensions(registry);
    mlir::arith::registerConvertArithToLLVMInterface(registry);
    mlir::registerConvertComplexToLLVMInterface(registry);
    mlir::cf::registerConvertControlFlowToLLVMInterface(registry);
    mlir::registerConvertFuncToLLVMInterface(registry);
    mlir::gpu::registerConvertGpuToLLVMInterface(registry);
    mlir::index::registerConvertIndexToLLVMInterface(registry);
    mlir::registerConvertMathToLLVMInterface(registry);
    mlir::registerConvertMemRefToLLVMInterface(registry);
    mlir::ub::registerConvertUBToLLVMInterface(registry);
    mlir::vector::registerConvertVectorToLLVMInterface(registry);

    mlir::cf::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::cf::registerBufferDeallocationOpInterfaceExternalModels(registry);
    mlir::gpu::registerBufferDeallocationOpInterfaceExternalModels(registry);
    mlir::gpu::registerIndexedAccessOpInterfaceExternalModels(registry);
    mlir::gpu::registerValueBoundsOpInterfaceExternalModels(registry);
    mlir::linalg::registerAllDialectInterfaceImplementations(registry);
    mlir::linalg::registerRuntimeVerifiableOpInterfaceExternalModels(registry);
    mlir::memref::registerAllocationOpInterfaceExternalModels(registry);
    mlir::memref::registerRuntimeVerifiableOpInterfaceExternalModels(registry);
    mlir::memref::registerValueBoundsOpInterfaceExternalModels(registry);
    mlir::memref::registerDestructurableTypeInterfaceExternalModels(registry);
    mlir::scf::registerBufferDeallocationOpInterfaceExternalModels(registry);
    mlir::scf::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::scf::registerValueBoundsOpInterfaceExternalModels(registry);
    mlir::tensor::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::tensor::registerInferTypeOpInterfaceExternalModels(registry);
    mlir::tensor::registerRuntimeVerifiableOpInterfaceExternalModels(registry);
    mlir::tensor::registerSubsetOpInterfaceExternalModels(registry);
    mlir::tensor::registerTilingInterfaceExternalModels(registry);
    mlir::tensor::registerValueBoundsOpInterfaceExternalModels(registry);
    mlir::vector::registerBufferizableOpInterfaceExternalModels(registry);
    mlir::vector::registerIndexedAccessOpInterfaceExternalModels(registry);
    mlir::vector::registerSubsetOpInterfaceExternalModels(registry);
    mlir::vector::registerValueBoundsOpInterfaceExternalModels(registry);
    mlir::registerBuiltinDialectTranslation(registry);
    mlir::registerLLVMDialectTranslation(registry);
    mlir::registerGPUDialectTranslation(registry);

    mlir::gc::registerTensorMaskingOpInterfaceForLinalg(registry);
    mlir::gpu::registerOffloadingLLVMTranslationInterfaceExternalModels(
        registry);

    for (auto *backend : Backend::all()) {
      backend->registerPasses();
      backend->registerDialects(registry);

      // Collect every dialect declared by the pipeline's passes before any
      // asynchronous compilation can start. The context loads this registry
      // synchronously during construction.
      mlir::OpPassManager pm;
      GPUPipelineOptions pipelineOpts;
      pipelineOpts.backend = backend->getName().str();
      if (succeeded(populateGPUPipeline(pm, pipelineOpts)))
        pm.getDependentDialects(registry);
    }

    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    return registry;
  }();
  return registry;
}

LogicalResult populateGPUPipeline(OpPassManager &pm,
                                  const GPUPipelineOptions &opts) {
  auto *backend = Backend::find(opts.backend);
  if (!backend) return failure();

  PipelineBuilder pb(pm, opts);
  pm.addPass(createCanonicalizerPass());
  pb.dump("Initial");
  if (failed(backend->buildPipeline(pb, opts))) return failure();
  pb.truncate = opts.truncate;
  pb.phase("GpuToGcGpu", [&]() { pm.addPass(createGpuToGcGpu({opts.wait})); });
  return success();
}

void registerGPUPipeline() {
  registerPassPipeline(
      "gc-gpu-pipeline", "Graph Compiler GPU pipeline",
      [](OpPassManager &pm, StringRef str,
         function_ref<LogicalResult(const Twine &)>) -> LogicalResult {
        GPUPipelineOptions opts;
        if (failed(opts.parseFromString(str))) return failure();
        return populateGPUPipeline(pm, opts);
      },
      [](function_ref<void(const mlir::detail::PassOptions &)> handler) {
        handler(GPUPipelineOptions());
      });
}

} // namespace mlir::gc
