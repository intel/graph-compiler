//===- Preprocessing.h - Generic SPIR-V preprocessing --------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef GC_TARGET_GENERICSPIRV_PREPROCESSING_H
#define GC_TARGET_GENERICSPIRV_PREPROCESSING_H

namespace mlir::gc {
struct PipelineBuilder;

// Decomposes the linalgx operations to linalg, fuses and bufferizes them.
void populatePortablePreprocessingPipeline(PipelineBuilder &pb);
} // namespace mlir::gc

#endif // GC_TARGET_GENERICSPIRV_PREPROCESSING_H
