//===- Passes.h - Graph Compiler passes ----------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef GC_PASSES_H
#define GC_PASSES_H

#include "gc/CompileTarget.h"
#include <mlir/Pass/Pass.h>
#include <mlir/Pass/PassOptions.h>

namespace mlir {
class OpBuilder;
class ModuleOp;

namespace func {
class FuncOp;
}

class OpPassManager;

namespace gc {
struct GpuDevicePropsOptions;
struct GPUPipelineOptions : PassPipelineOptions<GPUPipelineOptions> {
#if GC_ENABLE_GENERIC_SPIRV
  Option<CompileTarget> target{
      *this, "target", llvm::cl::desc("GPU lowering target."),
      llvm::cl::values(
          clEnumValN(CompileTarget::Default, "default", "Default target"),
          clEnumValN(CompileTarget::XeGPU, "xegpu", "Intel XeGPU"),
          clEnumValN(CompileTarget::GenericSPIRV, "generic-spirv",
                     "Generic SPIR-V")),
      llvm::cl::init(CompileTarget::Default)};
#endif
  Option<std::string> arch{*this, "arch",
                           llvm::cl::desc("GPU architecture name."),
                           llvm::cl::init("")};
  Option<bool> enableAttentionPrefetch{
      *this, "enable-attention-prefetch",
      llvm::cl::desc("Enable the SetAttentionPrefetch pass."),
      llvm::cl::init(false)};
  Option<std::string> igcCmdOptions{
      *this, "igc-cmd-options",
      llvm::cl::desc("Commandline options to pass to IGC compiler."),
      llvm::cl::init("")};
  Option<bool> wait{
      *this, "wait",
      llvm::cl::desc("Wait for all the GPU events at the end of the main "
                     "function instead of returning them to the caller."),
      llvm::cl::init(true)};

  // Add options that affect the compilation result. They are used as a salt for
  // the file cache key calculations.
  // IMPORTANT: All new options must be added here!
  void addCacheKeyOpts(llvm::SmallVectorImpl<llvm::StringRef> &opts) const {
#if GC_ENABLE_GENERIC_SPIRV
    llvm::StringRef targetName = target == CompileTarget::XeGPU ? "xegpu"
                                 : target == CompileTarget::GenericSPIRV
                                     ? "generic-spirv"
                                     : "default";
    opts.append({arch, igcCmdOptions, targetName,
                 enableAttentionPrefetch ? "1" : "0", wait ? "1" : "0"});
#else
    opts.append({arch, igcCmdOptions, enableAttentionPrefetch ? "1" : "0",
                 wait ? "1" : "0"});
#endif
  }

  // The following options do not impact the compilation result
  Option<bool> dump{*this, "dump",
                    llvm::cl::desc("Dump the IR after each phase."),
                    llvm::cl::init(false)};
  Option<bool> truncate{
      *this, "truncate-bin",
      llvm::cl::desc("Truncate large binary blobs in the dumps."),
      llvm::cl::init(true)};
  llvm::raw_ostream *dumpStream = nullptr;
};

DialectRegistry &getDialectRegistry();

LogicalResult populateGPUPipeline(mlir::OpPassManager &,
                                  const GPUPipelineOptions &);

void registerGPUPipeline();

#define GEN_PASS_DECL
#include "gc/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "gc/Transforms/Passes.h.inc"
} // namespace gc
} // namespace mlir

#endif // GC_PASSES_H
