if(NOT GC_ENABLE_TEST)
  message(STATUS "Tests are disabled")
  return()
endif()

add_subdirectory(mlir)
if(GenericSPIRV IN_LIST GC_TARGETS)
  add_subdirectory(runtime)
endif()
