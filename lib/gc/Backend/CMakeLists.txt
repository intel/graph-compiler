file(
  GLOB available
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
  */CMakeLists.txt)
list(TRANSFORM available REPLACE "/.*" "")

if(NOT GC_BACKENDS)
  message(FATAL_ERROR "GC_BACKENDS is empty. Available backends: ${available}")
endif()

set(libs)
set(defs)
foreach(name IN LISTS GC_BACKENDS)
  if(NOT name IN_LIST available)
    message(FATAL_ERROR "Unknown backend '${name}' in GC_BACKENDS. "
                        "Available backends: ${available}")
  endif()
  add_subdirectory(${name})
  list(APPEND libs GcBackend${name})
  string(APPEND defs "GC_BACKEND(${name})\n")
endforeach()

# Does not touch the file if the content is the same.
file(CONFIGURE OUTPUT Backends.def CONTENT "${defs}#undef GC_BACKEND\n" @ONLY)

gc_add_mlir_library(
  GcBackends
  Backend.cpp
  DEPENDS
  GraphCompilerPassIncGen
  GcTensorMaskingOpInterfaceIncGen
  MLIRLinalgxOpsIncGen
  LINK_LIBS
  PUBLIC
  GcInterface
  GcGpuPasses
  ${libs})
target_include_directories(obj.GcBackends PRIVATE "${PROJECT_BINARY_DIR}/lib")
