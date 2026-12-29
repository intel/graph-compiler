set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name GcXeGPU)
add_public_tablegen_target(GcXeGPUPassIncGen)

gc_add_backend(
  XeGPU
  SOURCES
  Pipeline.cpp
  GpuDeviceProps.cpp
  Tiling/TileContraction.cpp
  Tiling/TileGroupedMatmul.cpp
  Tiling/TileAttention.cpp
  Tiling/TileParallel.cpp
  GpuKernelOutline.cpp
  SetGpuFastMath.cpp
  SetLayouts.cpp
  Attention/AttentionUtils.cpp
  Attention/HoistAttentionVLoad.cpp
  Attention/SetAttentionPrefetch.cpp
  Attention/SetAttentionLayouts.cpp
  MLIR_LIBS
  MLIRGPUPipelines
  MLIRGPUXeVMTransforms
  MLIRVectorToXeGPU
  MLIRXeGPUDialect
  MLIRXeGPUTransforms
  MLIRXeGPUUtils
  MLIRXeVMDialect
  MLIRXeVMTarget
  MLIRXeVMToLLVMIRTranslation
  LLVMSPIRVCodeGen
  DEPENDS
  GcXeGPUPassIncGen
  MLIRLinalgxOpsIncGen)
