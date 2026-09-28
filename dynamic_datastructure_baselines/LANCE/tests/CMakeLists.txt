add_library(cugraph_test_main STATIC test_main.cpp)
target_link_libraries(cugraph_test_main PUBLIC cugraph::cugraph)

function(cugraph_add_test name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE cugraph::cugraph cugraph::impl cugraph_test_main)
  set_target_properties(${name} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

cugraph_add_test(test_scaffold test_scaffold.cu)
cugraph_add_test(test_create_graph test_create_graph.cu)
