if(NOT GC_ENABLE_PYTHON_BINDINGS)
  message(STATUS "Python bindings are disabled")
  return()
endif()

find_package(
  Python 3.9
  COMPONENTS Interpreter Development.Module
  REQUIRED)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

if(MSVC)
  # HandleLLVMOptions removes the default /EHsc. Without it, destructors do not
  # run on throw, e.g. gil_scoped_release does not reacquire the GIL.
  add_compile_options(/EHsc)
else()
  add_compile_options(-Wno-error=cast-qual -Wno-error=missing-declarations
                      -Wno-switch-default)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT MSVC)
  add_compile_options(-Wno-error=unused-template -Wno-covered-switch-default)
endif()
nanobind_add_module(graph_compiler Nanobind.cpp)
target_link_libraries(graph_compiler PRIVATE ${PROJECT_NAME})

set(GC_PYTHON_OUTPUT_DIR
    "${PROJECT_SOURCE_DIR}/python/src"
    CACHE PATH "Output directory of the graph_compiler Python module")
set_target_properties(graph_compiler PROPERTIES LIBRARY_OUTPUT_DIRECTORY
                                                ${GC_PYTHON_OUTPUT_DIR})
if(NOT GC_PYTHON_OUTPUT_DIR STREQUAL "${PROJECT_SOURCE_DIR}/python/src")
  foreach(file __init__.py profiler.py)
    configure_file(${PROJECT_SOURCE_DIR}/python/src/${file}
                   ${GC_PYTHON_OUTPUT_DIR}/${file} COPYONLY)
  endforeach()
endif()
