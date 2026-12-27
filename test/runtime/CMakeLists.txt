set(libs GraphCompiler)
if(NOT GC_DYLINK)
  gc_remove_dylib_aggregate_deps(MLIRSPIRVDeserialization)
  list(APPEND libs MLIRSPIRVDeserialization)
endif()

add_executable(gc-spirv-test Spirv.cpp)
target_link_libraries(gc-spirv-test PRIVATE ${libs})
add_test(NAME gc-spirv COMMAND gc-spirv-test ${GC_TARGETS})
