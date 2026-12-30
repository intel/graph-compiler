set(portable_sources Preprocessing.cpp)
list(APPEND portable_sources SPIRVPipeline.cpp)
list(
  APPEND
  portable_libs
  MLIRBufferizationPipelines
  MLIRGPUToSPIRV
  MLIRMathToSPIRV
  MLIRReconcileUnrealizedCasts
  MLIRSCFToControlFlow
  MLIRSPIRVTarget
  MLIRSPIRVTransforms)

gc_set_mlir_link_components(portable_mlir_libs ${portable_libs})
if(NOT GC_DYLINK OR NOT GC_ENABLE_XEGPU)
  gc_remove_dylib_aggregate_deps(${portable_libs})
endif()
gc_add_mlir_library(
  GcGpuPortablePasses
  PARTIAL_SOURCES_INTENDED
  ${portable_sources}
  DEPENDS
  GraphCompilerPassIncGen
  MLIRLinalgxOpsIncGen
  LINK_LIBS
  PUBLIC
  GcGpuCommonPasses
  GcInterface
  ${portable_mlir_libs})
