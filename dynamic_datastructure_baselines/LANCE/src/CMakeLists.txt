add_library(cugraph_impl STATIC
  structure/renumber_edgelist_sg_v32_e32.cu
  structure/renumber_edgelist_sg_v32_e64.cu
  structure/renumber_edgelist_sg_v64_e64.cu
  structure/create_graph_from_edgelist_sg_v32_e32.cu
  structure/create_graph_from_edgelist_sg_v32_e64.cu
  structure/create_graph_from_edgelist_sg_v64_e64.cu)

add_library(cugraph::impl ALIAS cugraph_impl)

target_link_libraries(cugraph_impl PUBLIC cugraph::cugraph)

# The impl headers are private: callers include <cugraph/...> only.
target_include_directories(cugraph_impl PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

set_target_properties(cugraph_impl PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  POSITION_INDEPENDENT_CODE ON)
