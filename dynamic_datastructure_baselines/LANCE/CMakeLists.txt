cmake_minimum_required(VERSION 3.24)

project(dygraph
        VERSION 0.1.0
        LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Default to the architecture of the GPU in this machine; override with
# -DCMAKE_CUDA_ARCHITECTURES=... for portable builds.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(DYGRAPH_BUILD_TESTS "Build unit tests" ON)
option(DYGRAPH_BUILD_BENCHMARKS "Build benchmarks" ON)

add_library(dygraph INTERFACE)
add_library(dygraph::dygraph ALIAS dygraph)

target_include_directories(dygraph INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

target_compile_features(dygraph INTERFACE cxx_std_20 cuda_std_20)

target_compile_options(dygraph INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

add_subdirectory(src)

if(DYGRAPH_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(DYGRAPH_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
