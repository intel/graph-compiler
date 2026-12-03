// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

namespace mlir {
class DialectRegistry;
class OpPassManager;

namespace gc {
struct GPUPipelineOptions;

void registerXeGPUDialects(DialectRegistry &);
void registerSPIRVDialects(DialectRegistry &);
void populateXeGPUPipeline(OpPassManager &, const GPUPipelineOptions &);
void populateSPIRVPipeline(OpPassManager &, const GPUPipelineOptions &);
void populateOpenCLPipeline(OpPassManager &, const GPUPipelineOptions &);
void populatePortablePreprocessingPipeline(OpPassManager &);
} // namespace gc
} // namespace mlir
