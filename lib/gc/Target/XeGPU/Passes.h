//===- Passes.h - XeGPU target passes ------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef GC_TARGET_XEGPU_PASSES_H
#define GC_TARGET_XEGPU_PASSES_H

#include "mlir/Pass/Pass.h"

namespace mlir::gc {
#define GEN_PASS_DECL
#include "gc/Target/XeGPU/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "gc/Target/XeGPU/Passes.h.inc"
} // namespace mlir::gc

#endif // GC_TARGET_XEGPU_PASSES_H
