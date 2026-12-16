add_executable(gc-spirv-test Spirv.cpp)
target_link_libraries(gc-spirv-test PRIVATE GraphCompiler
                                            MLIRSPIRVDeserialization)
add_test(NAME gc-spirv COMMAND gc-spirv-test)
