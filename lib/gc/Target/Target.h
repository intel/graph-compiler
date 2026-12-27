//===- Target.h - Compilation target interface ---------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef GC_TARGET_TARGET_H
#define GC_TARGET_TARGET_H

#include <optional>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Support/LLVM.h"

namespace mlir::gc {
struct GPUPipelineOptions;
struct PipelineBuilder;

// A compilation target. The instances are shared by the compilation threads, so
// the methods are const and must be thread-safe.
struct Target {
  virtual ~Target() = default;

  virtual llvm::StringRef getName() const = 0; // "xegpu", "generic-spirv"
  // Registers the dialects, interfaces and translations of the target.
  virtual void registerDialects(DialectRegistry &) const = 0;
  // Registers the target's own passes for gc-opt.
  virtual void registerPasses() const {}
  virtual LogicalResult buildPipeline(PipelineBuilder &,
                                      const GPUPipelineOptions &) const = 0;
  // Version of the external kernel compiler, a part of the cache key. Empty if
  // the target does not use one. If the version is unknown, returns nullopt and
  // the programs are not saved to the file cache.
  virtual std::optional<llvm::StringRef> getCompilerInfo() const { return ""; }

  // The targets listed in GC_TARGETS, in the same order.
  static llvm::ArrayRef<const Target *> all();
  // An empty name selects the first target. Returns null if the target is not
  // built.
  static const Target *find(llvm::StringRef name);
};
} // namespace mlir::gc

#endif // GC_TARGET_TARGET_H
