//===- Backend.h - Compilation backend interface -------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef GC_BACKEND_BACKEND_H
#define GC_BACKEND_BACKEND_H

#include <optional>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Support/LLVM.h"

namespace mlir::gc {
struct GPUPipelineOptions;
struct PipelineBuilder;

// A compilation path from the input IR to a GPU binary. Independent of the
// device and of the runtime (Level Zero, OpenCL) that executes the result.
// The instances are shared by the compilation threads, so the methods are const
// and must be thread-safe.
struct Backend {
  virtual ~Backend() = default;

  virtual llvm::StringRef getName() const = 0; // "xegpu"
  // Registers the dialects, interfaces and translations of the backend.
  virtual void registerDialects(DialectRegistry &) const = 0;
  // Registers the backend's own passes for gc-opt.
  virtual void registerPasses() const {}
  virtual LogicalResult buildPipeline(PipelineBuilder &,
                                      const GPUPipelineOptions &) const = 0;
  // Version of the external kernel compiler, a part of the cache key. Empty if
  // the backend does not use one. If the version is unknown, returns nullopt
  // and the programs are not saved to the file cache.
  virtual std::optional<llvm::StringRef> getCompilerInfo() const { return ""; }

  // The backends listed in GC_BACKENDS, in the same order.
  static llvm::ArrayRef<const Backend *> all();
  // An empty name selects the first backend. Returns null if the backend is not
  // built.
  static const Backend *find(llvm::StringRef name);
};
} // namespace mlir::gc

#endif // GC_BACKEND_BACKEND_H
