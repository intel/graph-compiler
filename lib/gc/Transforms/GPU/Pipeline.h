// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

namespace mlir {
class OpPassManager;

namespace gc {
struct GPUPipelineOptions;

void populateOpenCLPipeline(OpPassManager &, const GPUPipelineOptions &);
void populatePortablePreprocessingPipeline(OpPassManager &);
} // namespace gc
} // namespace mlir
