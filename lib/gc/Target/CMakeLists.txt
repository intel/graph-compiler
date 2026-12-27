file(
  GLOB available
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
  */CMakeLists.txt)
list(TRANSFORM available REPLACE "/.*" "")

if(NOT GC_TARGETS)
  message(FATAL_ERROR "GC_TARGETS is empty. Available targets: ${available}")
endif()

set(libs)
set(defs)
foreach(name IN LISTS GC_TARGETS)
  if(NOT name IN_LIST available)
    message(FATAL_ERROR "Unknown target '${name}' in GC_TARGETS. "
                        "Available targets: ${available}")
  endif()
  add_subdirectory(${name})
  list(APPEND libs GcTarget${name})
  string(APPEND defs "GC_TARGET(${name})\n")
endforeach()

# Does not touch the file if the content is the same.
file(CONFIGURE OUTPUT Targets.def CONTENT "${defs}#undef GC_TARGET\n" @ONLY)

gc_add_mlir_library(
  GcTargets
  Target.cpp
  DEPENDS
  GraphCompilerPassIncGen
  GcTensorMaskingOpInterfaceIncGen
  MLIRLinalgxOpsIncGen
  LINK_LIBS
  PUBLIC
  GcInterface
  GcGpuPasses
  ${libs})
target_include_directories(obj.GcTargets PRIVATE "${PROJECT_BINARY_DIR}/lib")
