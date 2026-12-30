gc_add_mlir_library(
  GcGpuCommonPasses
  PARTIAL_SOURCES_INTENDED
  Host/GpuToGcGpu.cpp
  Host/MemrefCopyToGpuMemcpy.cpp
  Preprocess/Decomposition.cpp
  Preprocess/TensorConcatToLinalg.cpp
  DEPENDS
  GraphCompilerPassIncGen
  MLIRLinalgxOpsIncGen
  LINK_LIBS
  PUBLIC
  GcIR
  GcInterface)

gc_add_mlir_library(
  GcGpuPipeline
  PARTIAL_SOURCES_INTENDED
  Pipeline.cpp
  DEPENDS
  GraphCompilerPassIncGen
  LINK_LIBS
  PUBLIC
  GcGpuCommonPasses
  GcInterface)

if(GC_ENABLE_GENERIC_SPIRV)
  add_subdirectory(Portable)
  target_link_libraries(GcGpuPipeline PUBLIC GcGpuPortablePasses)
endif()

if(NOT GC_ENABLE_XEGPU)
  return()
endif()

add_dependencies(obj.GcGpuCommonPasses GcTensorMaskingOpInterfaceIncGen)

gc_add_mlir_library(
  GcGpuPasses
  PARTIAL_SOURCES_INTENDED
  Preprocess/GpuDeviceProps.cpp
  Preprocess/TensorReshapeToLinalg.cpp
  Tiling/TileContraction.cpp
  Tiling/TileGroupedMatmul.cpp
  Tiling/TileAttention.cpp
  Tiling/TileParallel.cpp
  Tiling/GuardEmptyTiles.cpp
  Tiling/SetKernelDepends.cpp
  Padding/ApplyPaddingLevel.cpp
  Padding/TensorMaskingOpInterface.cpp
  Padding/HoistStaticForInit.cpp
  Padding/FoldPadRoundtrip.cpp
  Vectorization/SimplifyIndexingMaps.cpp
  Vectorization/Vectorize.cpp
  Vectorization/HoistForLoopTransferRead.cpp
  Vectorization/PeeledForToIf.cpp
  Bufferization/RemoveAllocs.cpp
  Bufferization/DropUnitDims.cpp
  Bufferization/NormalizeMemrefLayouts.cpp
  XeGPU/Pipeline.cpp
  XeGPU/GpuKernelOutline.cpp
  XeGPU/SetGpuFastMath.cpp
  XeGPU/SetLayouts.cpp
  XeGPU/Attention/AttentionUtils.cpp
  XeGPU/Attention/HoistAttentionVLoad.cpp
  XeGPU/Attention/SetAttentionPrefetch.cpp
  XeGPU/Attention/SetAttentionLayouts.cpp
  DEPENDS
  GraphCompilerPassIncGen
  GcTensorMaskingOpInterfaceIncGen
  LINK_LIBS
  PUBLIC
  GcGpuCommonPasses
  GcIR
  GcInterface)
target_link_libraries(GcGpuPipeline PUBLIC GcGpuPasses)
