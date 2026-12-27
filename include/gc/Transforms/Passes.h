//===- Passes.h - Graph Compiler passes ----------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef GC_PASSES_H
#define GC_PASSES_H

#include <cassert>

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
struct GPUPipelineOptions : PassPipelineOptions<GPUPipelineOptions> {
  Option<std::string> arch{*this, "arch",
                           llvm::cl::desc("GPU architecture name."),
                           llvm::cl::init("")};
  Option<std::string> target{
      *this, "target",
      llvm::cl::desc("Compilation target. If empty, the default one is used."),
      llvm::cl::init("")};
  Option<std::string> targetOpts{
      *this, "target-opts",
      llvm::cl::desc("Target-specific options: {key1=value1 key2=value2}."),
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
    assert(!target.empty() && "the target name must be resolved");
    opts.append({arch, target, targetOpts, wait ? "1" : "0"});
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

// Fails if the target is not built or the target options are invalid.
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
