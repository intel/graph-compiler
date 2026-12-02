gc_add_mlir_library(
  GcGpuCommonPasses
  PARTIAL_SOURCES_INTENDED
  Pipeline.cpp
  SPIRVPipeline.cpp
  Host/GpuToGcGpu.cpp
  Host/MemrefCopyToGpuMemcpy.cpp
  SourcePipeline.cpp
  Preprocess/Decomposition.cpp
  Preprocess/TensorConcatToLinalg.cpp
  DEPENDS
  GraphCompilerPassIncGen
  MLIRLinalgxOpsIncGen
  LINK_LIBS
  PUBLIC
  GcInterface)

if(GC_ENABLE_OCL)
  target_sources(obj.GcGpuCommonPasses PRIVATE OclSource.cpp)
endif()

if(NOT GC_ENABLE_IGC)
  return()
endif()

add_dependencies(obj.GcGpuCommonPasses GcTensorMaskingOpInterfaceIncGen)

get_property(GC_PASS_LIBS GLOBAL PROPERTY GC_PASS_LIBS)
get_property(GC_DIALECT_LIBS GLOBAL PROPERTY GC_DIALECT_LIBS)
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
