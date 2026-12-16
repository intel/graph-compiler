//===- TensorMaskingOpInterface.h --------------------------------*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef GC_TRANSFORMS_TENSOR_MASKING_OP_INTERFACE_H
#define GC_TRANSFORMS_TENSOR_MASKING_OP_INTERFACE_H

#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"

// clang-format off
#include "gc/Transforms/TensorMaskingOpInterface.h.inc"
// clang-format on

namespace mlir::linalg {
struct PadTilingInterfaceResult;
} // namespace mlir::linalg

namespace mlir::gc {

void registerTensorMaskingOpInterfaceForLinalg(DialectRegistry &registry);

/// `linalg::rewriteAsPaddedOp` pads every tensor operand, including inits that
/// the payload never reads (e.g. the `outs` of `linalg.fill`). Such an init
/// only has to provide the padded shape, not padded contents. Replaces the
/// pads of these inits with a `tensor.empty` of the padded type, so the
/// destination is not read for nothing.
void replaceUnreadInitPadsWithEmpty(RewriterBase &rewriter,
                                    linalg::PadTilingInterfaceResult &result);

} // namespace mlir::gc

#endif // GC_TRANSFORMS_TENSOR_MASKING_OP_INTERFACE_H
