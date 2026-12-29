//===- Passes.h - XeGPU backend passes -----------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef GC_BACKEND_XEGPU_PASSES_H
#define GC_BACKEND_XEGPU_PASSES_H

#include "mlir/Pass/Pass.h"

namespace mlir::gc {
#define GEN_PASS_DECL
#include "gc/Backend/XeGPU/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "gc/Backend/XeGPU/Passes.h.inc"
} // namespace mlir::gc

#endif // GC_BACKEND_XEGPU_PASSES_H
