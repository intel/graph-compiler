//===- Passes.h - Graph Compiler passes ----------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef GC_PASSES_H
#define GC_PASSES_H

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
  Option<bool> factorDequant{
      *this, "factor-dequant",
      llvm::cl::desc("Apply dequantization scales and zero points per output "
                     "(the factor-dequant-tiles pass). Changes the rounding."),
      llvm::cl::init(true)};
  // Off by default: the fold reads the zero points as one row of i4 values,
  // and SetLayouts leaves an xegpu.convert_layout of that row that does not
  // legalize. With that worked around, the fold was not faster.
  Option<bool> factorDequantFoldZeroPoint{
      *this, "factor-dequant-fold-zero-point",
      llvm::cl::desc("In factor-dequant-tiles, fold the zero point into the "
                     "contraction start value (f16 magic number)."),
      llvm::cl::init(false)};

  // Add options that affect the compilation result. They are used as a salt for
  // the file cache key calculations.
  // IMPORTANT: All new options must be added here!
  void addCacheKeyOpts(llvm::SmallVectorImpl<llvm::StringRef> &opts) const {
    opts.append({arch, igcCmdOptions, enableAttentionPrefetch ? "1" : "0",
                 wait ? "1" : "0", factorDequant ? "1" : "0",
                 factorDequantFoldZeroPoint ? "1" : "0"});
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

void populateGPUPipeline(mlir::OpPassManager &, const GPUPipelineOptions &);

void registerGPUPipeline();

#define GEN_PASS_DECL
#include "gc/Transforms/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "gc/Transforms/Passes.h.inc"
} // namespace gc
} // namespace mlir

#endif // GC_PASSES_H
