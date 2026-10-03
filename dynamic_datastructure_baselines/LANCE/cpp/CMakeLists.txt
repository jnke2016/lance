#=============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
#=============================================================================

cmake_minimum_required(VERSION 3.30.4 FATAL_ERROR)

include(../cmake/rapids_config.cmake)
include(rapids-cmake)
include(rapids-cpm)
include(rapids-cuda)
include(rapids-export)
include(rapids-find)
include(CMakeDependentOption)

rapids_cuda_init_architectures(CUGRAPH)

project(CUGRAPH VERSION "${RAPIDS_VERSION}" LANGUAGES C CXX CUDA)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
   CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.3)
    message(FATAL_ERROR "GCC compiler must be at least 9.3")
endif()

# Write the version header
rapids_cmake_write_version_file(include/cugraph/version_config.hpp)

################################################################################
# - build type -----------------------------------------------------------------

# Set a default build type if none was specified
rapids_cmake_build_type(Release)

################################################################################
# - User Options  --------------------------------------------------------------

option(BUILD_SHARED_LIBS "Build cuGraph shared libraries" ON)
option(BUILD_CUGRAPH_MG_TESTS "Build cuGraph multigpu algorithm tests" OFF)
option(CMAKE_CUDA_LINEINFO "Enable the -lineinfo option for nvcc (useful for cuda-memcheck / profiler" OFF)
option(BUILD_TESTS "Configure CMake to build tests" ON)
option(USE_RAFT_STATIC "Build raft as a static library" OFF)
option(CUGRAPH_COMPILE_RAFT_LIB "Compile the raft library instead of using it header-only" ON)
option(CUGRAPH_COMPILE_CUVS "Always compile cuVS from source" OFF)
cmake_dependent_option(CUGRAPH_USE_CUVS_STATIC
  "Build and statically link the cuVS library" ON
  "CUGRAPH_COMPILE_CUVS" OFF)

# MOLT: a fourth leaf size class of 16 B below the 32/64/128 B ladder, so a
# vertex just past the inline cap takes a 16 B block instead of a 32 B one.
#
# COMPILE TIME AND NOT RUNTIME, deliberately. The ladder feeds array bounds,
# shift math and static_asserts inside molt_geometry_t, so a runtime bool would
# mean de-constexpr-ing the geometry and paying for it in every kernel. With the
# option OFF the preprocessed source is the one that shipped, so OFF is
# bit-identical by construction rather than by inspection.
option(CUGRAPH_MOLT_16B_LEAF "MOLT: add a 16 B leaf size class below the 32 B one" ON)
message(VERBOSE "CUGRAPH: CUGRAPH_MOLT_16B_LEAF=${CUGRAPH_MOLT_16B_LEAF}")

message(VERBOSE "CUGRAPH: CUGRAPH_COMPILE_CUVS=${CUGRAPH_COMPILE_CUVS}")
message(VERBOSE "CUGRAPH: CUGRAPH_USE_CUVS_STATIC=${CUGRAPH_USE_CUVS_STATIC}")

################################################################################
# - compiler options -----------------------------------------------------------

# For now, disable CMake's automatic module scanning for C++ files. There is an sccache bug in the
# version RAPIDS uses in CI that causes it to handle the resulting -M* flags incorrectly with
# gcc>=14. We can remove this once we upgrade to a newer sccache version.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# CUDA runtime
rapids_cuda_init_runtime(USE_STATIC ON)

rapids_find_package(CUDAToolkit REQUIRED
    BUILD_EXPORT_SET    cugraph-exports
    INSTALL_EXPORT_SET  cugraph-exports
    )

set(CUGRAPH_C_FLAGS "")
set(CUGRAPH_CXX_FLAGS "")
set(CUGRAPH_CUDA_FLAGS "")

if(CMAKE_COMPILER_IS_GNUCXX)
    list(APPEND CUGRAPH_CXX_FLAGS -Werror -Wno-error=deprecated-declarations -Wno-deprecated-declarations -DRAFT_HIDE_DEPRECATION_WARNINGS)
endif(CMAKE_COMPILER_IS_GNUCXX)


message("-- Building for GPU_ARCHS = ${CMAKE_CUDA_ARCHITECTURES}")

list(APPEND CUGRAPH_CUDA_FLAGS --expt-extended-lambda --expt-relaxed-constexpr)
list(APPEND CUGRAPH_CUDA_FLAGS -Werror=cross-execution-space-call -Wno-deprecated-declarations -DRAFT_HIDE_DEPRECATION_WARNINGS -Xptxas=--disable-warnings)
list(APPEND CUGRAPH_CUDA_FLAGS -Xcompiler=-Wall,-Wno-error=sign-compare,-Wno-error=unused-but-set-variable)
include(${rapids-cmake-dir}/cuda/enable_fatbin_compression.cmake)
rapids_cuda_enable_fatbin_compression(VARIABLE CUGRAPH_CUDA_FLAGS TUNE_FOR rapids)

# Option to enable line info in CUDA device compilation to allow introspection when profiling /
# memchecking
if (CMAKE_CUDA_LINEINFO)
    list(APPEND CUGRAPH_CUDA_FLAGS -lineinfo)
endif()

# Debug options
if(CMAKE_BUILD_TYPE MATCHES Debug)
    message(STATUS "Building with debugging flags")
    list(APPEND CUGRAPH_CUDA_FLAGS -G -Xcompiler=-rdynamic)
endif()

###################################################################################################
# - find CPM based dependencies  ------------------------------------------------------------------

rapids_cpm_init()

###
# Linking to the `raft::raft` target implicitly links cugraph targets to the
# following public header-only  raft dependencies:
# * CCCL
# * RMM
# * GTest/GMock
#
# The CMakeLists.txt for each of these projects are properly configured
# to generate a build and install export-set, so reimplementing finding or
# fetching those targets in cuGraph is redundant (at best), and potentially
# error-prone if something about those targets change and our implementation
# lags behind.
###

# Need CCCL, then rmm, then cuCollections, then RAFT.
# This ensures that libraries can be overridden for testing.
include(cmake/thirdparty/get_cccl.cmake)
include(${rapids-cmake-dir}/cpm/rmm.cmake)
rapids_cpm_rmm(BUILD_EXPORT_SET cugraph-exports)
include(${rapids-cmake-dir}/cpm/cuco.cmake)
rapids_cpm_cuco(BUILD_EXPORT_SET cugraph-exports)
include(cmake/thirdparty/get_raft.cmake)

# Always include cuVS for spectral clustering enhancements
include(cmake/thirdparty/get_cuvs.cmake)

if(BUILD_TESTS)
  include(${rapids-cmake-dir}/cpm/gtest.cmake)
  rapids_cpm_gtest(BUILD_STATIC)
endif()

################################################################################
# - libcugraph library target --------------------------------------------------

# NOTE: The most expensive compilations are listed first
#       since ninja will run them in parallel in this order,
#       which should give us a better parallel schedule.

# MOLT supports MATCHED types only: (int32,int32) and (int64,int64). The mixed
# (int32 vertex_t, int64 edge_t) instantiation is commented out below rather than
# deleted, because it is upstream's to remove, not ours.
#
# The reason is the internal node. An entry is one key plus one unit index, so
# with matched types it is 2*W bytes and divides 128 exactly — fanout 64/W, 16 or
# 8, no padding. Mixed types make the entry 4+8 = 12 B, which divides 128 ten
# times with 8 B left over; a fanout must be a power of two, so it would drop to
# 8 and waste 32 B in EVERY internal node. Supporting the mixed case would tax
# the two cases that matter to serve one that no longer exists.
set(CUGRAPH_SOURCES
    src/utilities/validation_checks.cu
    src/detail/permute_range_v32.cu
    src/detail/permute_range_v64.cu
    src/detail/utility_wrappers_32.cu
    src/detail/utility_wrappers_64.cu
    src/detail/collect_comm_wrapper_mg_v32_e32.cu
    src/detail/collect_comm_wrapper_mg_v64_e64.cu
    src/detail/collect_local_vertex_values_sg_v32_e32.cu
    # src/detail/collect_local_vertex_values_sg_v32_e64.cu   # mixed types, dropped
    src/detail/collect_local_vertex_values_sg_v64_e64.cu
    src/generators/generate_rmat_edgelist_sg_v32_e32.cu
    src/generators/generate_rmat_edgelist_sg_v64_e64.cu
    src/generators/generator_tools_sg_v32_e32.cu
    src/generators/generator_tools_sg_v64_e64.cu
    src/structure/graph_sg_v32_e32.cu
    # src/structure/graph_sg_v32_e64.cu                      # mixed types, dropped
    src/structure/graph_sg_v64_e64.cu
    src/structure/graph_view_sg_v32_e32.cu
    # src/structure/graph_view_sg_v32_e64.cu                 # mixed types, dropped
    src/structure/graph_view_sg_v64_e64.cu
    src/structure/renumber_utils_sg_v32_e32.cu
    # src/structure/renumber_utils_sg_v32_e64.cu             # mixed types, dropped
    src/structure/renumber_utils_sg_v64_e64.cu
    src/structure/symmetrize_edgelist_sg_v32_e32.cu
    # src/structure/symmetrize_edgelist_sg_v32_e64.cu        # mixed types, dropped
    src/structure/symmetrize_edgelist_sg_v64_e64.cu
    src/structure/renumber_edgelist_sg_v32_e32.cu
    # src/structure/renumber_edgelist_sg_v32_e64.cu          # mixed types, dropped
    src/structure/renumber_edgelist_sg_v64_e64.cu
    src/structure/create_graph_from_edgelist_sg_v32_e32.cu
    # src/structure/create_graph_from_edgelist_sg_v32_e64.cu # mixed types, dropped
    src/structure/create_graph_from_edgelist_sg_v64_e64.cu
    src/structure/wt_csr_graph_sg_v32_e32.cu
    # src/structure/wt_csr_graph_sg_v32_e64.cu               # mixed types, dropped
    src/structure/wt_csr_graph_sg_v64_e64.cu
    src/structure/create_wt_csr_graph_from_edgelist_sg_v32_e32.cu
    # src/structure/create_wt_csr_graph_from_edgelist_sg_v32_e64.cu  # mixed, dropped
    src/structure/create_wt_csr_graph_from_edgelist_sg_v64_e64.cu
    # MOLT. Matched types only: molt_geometry_t static_asserts
    # sizeof(edge_t) == sizeof(vertex_t), so there is no v32_e64 to drop.
    src/structure/molt_graph_sg_v32_e32.cu
    src/structure/molt_graph_sg_v64_e64.cu
    src/structure/create_molt_graph_from_edgelist_sg_v32_e32.cu
    src/structure/create_molt_graph_from_edgelist_sg_v64_e64.cu
    src/structure/molt_insert_sg_v32_e32.cu
    src/structure/molt_insert_sg_v64_e64.cu
)

add_library(cugraph ${CUGRAPH_SOURCES})

set_target_properties(cugraph
    PROPERTIES BUILD_RPATH                         "\$ORIGIN"
               INSTALL_RPATH                       "\$ORIGIN"
               # set target compile options
               CXX_STANDARD                        20
               CXX_STANDARD_REQUIRED               ON
               CUDA_STANDARD                       20
               CUDA_STANDARD_REQUIRED              ON
               POSITION_INDEPENDENT_CODE           ON
               INTERFACE_POSITION_INDEPENDENT_CODE ON
)

target_compile_options(cugraph
            PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUGRAPH_CXX_FLAGS}>"
                    "$<$<COMPILE_LANGUAGE:CUDA>:${CUGRAPH_CUDA_FLAGS}>"
)

# Per-thread default stream option see https://docs.nvidia.com/cuda/cuda-runtime-api/stream-sync-behavior.html
# The per-thread default stream does not synchronize with other streams
target_compile_definitions(cugraph PUBLIC CUDA_API_PER_THREAD_DEFAULT_STREAM)

# PUBLIC because molt_graph.hpp is a public header and every test and benchmark
# includes it directly. A definition the library saw but its callers did not
# would give them a different molt_num_size_classes and a different descriptor
# layout from the one the .so was compiled with.
if(CUGRAPH_MOLT_16B_LEAF)
    target_compile_definitions(cugraph PUBLIC MOLT_16B_LEAF)
endif()

file(WRITE "${CUGRAPH_BINARY_DIR}/fatbin.ld"
[=[
SECTIONS
{
  .nvFatBinSegment : { *(.nvFatBinSegment) }
  .nv_fatbin : { *(.nv_fatbin) }
}
]=])
target_link_options(cugraph PRIVATE "${CUGRAPH_BINARY_DIR}/fatbin.ld")

add_library(cugraph::cugraph ALIAS cugraph)

################################################################################
# - include paths --------------------------------------------------------------

target_include_directories(cugraph
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:include>"
)

set(COMPILED_RAFT_LIB )
if(CUGRAPH_COMPILE_RAFT_LIB)
  set(COMPILED_RAFT_LIB raft::compiled)
  if(USE_RAFT_STATIC)
    set(COMPILED_RAFT_LIB raft::compiled_static)
  endif()
endif()

set(CUVS_LIB cuvs::cuvs)
if(CUGRAPH_USE_CUVS_STATIC)
  set(CUVS_LIB cuvs::cuvs_static)
endif()

################################################################################
# - link libraries -------------------------------------------------------------
target_link_libraries(cugraph
    PUBLIC
        rmm::rmm
        raft::raft
        $<BUILD_LOCAL_INTERFACE:CUDA::toolkit>
    PRIVATE
        ${COMPILED_RAFT_LIB}
        ${CUVS_LIB}
        cuco::cuco
    )

################################################################################
# - generate tests -------------------------------------------------------------

# Only the single-GPU graph creation path is ported, so there is no gtest suite
# here; the WT-CSR and MOLT work carries its own self-checking binaries.
if(BUILD_TESTS)
    include(CTest)
    include(${rapids-cmake-dir}/cpm/gtest.cmake)
    rapids_cpm_gtest(BUILD_STATIC)

    function(add_selfcheck_test target_name source_file)
        add_executable(${target_name} ${source_file})
        # $ORIGIN first: the conda environment may carry an unrelated
        # libcugraph.so with the same soname, which would otherwise win
        set_target_properties(${target_name}
            PROPERTIES BUILD_RPATH             "\$ORIGIN"
                       CXX_STANDARD            20
                       CXX_STANDARD_REQUIRED   ON
                       CUDA_STANDARD           20
                       CUDA_STANDARD_REQUIRED  ON
        )
        target_compile_options(${target_name}
            PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUGRAPH_CXX_FLAGS}>"
                    "$<$<COMPILE_LANGUAGE:CUDA>:${CUGRAPH_CUDA_FLAGS}>"
        )
        target_include_directories(${target_name}
            PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
                    "${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty"
        )
        target_link_libraries(${target_name} PRIVATE cugraph cuco::cuco)
    endfunction()

    add_selfcheck_test(BUILD_LEAVES_TEST tests/structure/build_leaves_test.cu)
    add_selfcheck_test(WT_CSR_GRAPH_TEST tests/structure/wt_csr_graph_test.cu)

    # MOLT. molt_layout_test is pure host arithmetic over molt_graph.hpp and
    # needs neither a GPU nor libcugraph, but it links anyway to keep one recipe.
    add_selfcheck_test(MOLT_LAYOUT_TEST tests/structure/molt_layout_test.cu)
    add_selfcheck_test(MOLT_BUILD_TEST tests/structure/molt_build_test.cu)
    add_selfcheck_test(MOLT_PROBE_TEST tests/structure/molt_probe_test.cu)
    add_selfcheck_test(MOLT_INSERT_TEST tests/structure/molt_insert_test.cu)
    add_selfcheck_test(MOLT_PAGERANK_TEST tests/link_analysis/molt_pagerank_test.cu)

    # --rmat_scale / --rmat_edge_factor and --gtest_filter come from
    # tests/utilities/base_fixture.hpp.
    function(ConfigureTest target_name source_file)
        add_selfcheck_test(${target_name} ${source_file})
        target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        target_link_libraries(${target_name} PRIVATE GTest::gtest)
    endfunction()

    ConfigureTest(MOLT_BENCH tests/structure/molt_bench.cu)
    ConfigureTest(MOLT_INSERT_BENCH tests/structure/molt_insert_bench.cu)

    ############################################################################
    # - IPDPS baseline harness -------------------------------------------------
    # One binary per baseline per question, NOT one binary that does everything.
    # The baselines cannot share a translation unit (cuStinger is C++11 with its
    # own cub, faimGraph wants its CUDA 7.0 async build, GPMA needs relocatable
    # device code, SlabHash fixes KEY_TYPE globally), and packing the questions
    # together is what made the previous harness impossible to extend. Footprint
    # is first; insertion, lookup and scan each get their own set later.
    #
    # ipdps_graph_source is the shared piece: it generates the R-MAT graph with
    # cuGraph or parses a real-world file, canonicalizes it, and hands out plain
    # pointers. Baseline binaries link it and include tests/utilities/graph_source.h
    # only, so none of them ever sees a cuGraph header.
    add_library(ipdps_graph_source STATIC tests/utilities/graph_source.cu)
    set_target_properties(ipdps_graph_source
        PROPERTIES CXX_STANDARD                     20
                   CXX_STANDARD_REQUIRED            ON
                   CUDA_STANDARD                    20
                   CUDA_STANDARD_REQUIRED           ON
                   POSITION_INDEPENDENT_CODE        ON
                   CUDA_SEPARABLE_COMPILATION       ON
    )
    target_compile_options(ipdps_graph_source
        PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUGRAPH_CXX_FLAGS}>"
                "$<$<COMPILE_LANGUAGE:CUDA>:${CUGRAPH_CUDA_FLAGS}>"
    )
    target_include_directories(ipdps_graph_source
        PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}/tests"
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
                "${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty"
    )
    target_link_libraries(ipdps_graph_source PRIVATE cugraph cuco::cuco)

    function(ConfigureBaselineBench target_name source_file)
        add_selfcheck_test(${target_name} ${source_file})
        target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        target_link_libraries(${target_name} PRIVATE ipdps_graph_source)
    endfunction()

    ConfigureBaselineBench(MOLT_FOOTPRINT_BENCH tests/benchmarks/molt_footprint_bench.cu)
    ConfigureBaselineBench(MOLT_INSERTION_BENCH tests/benchmarks/molt_insert_bench.cu)
    ConfigureBaselineBench(MOLT_SCAN_BENCH tests/benchmarks/molt_scan_bench.cu)
    ConfigureBaselineBench(MOLT_LOOKUP_BENCH tests/benchmarks/molt_lookup_bench.cu)
    ConfigureBaselineBench(MOLT_DELETION_BENCH tests/benchmarks/molt_deletion_bench.cu)
    # NOTE: added for the sliding-window update study, which fuses the
    # insertion and the expiry into one slide. It is a separate target from
    # the deletion one because the protocol is not the same experiment: the
    # live edge count is held constant instead of growing.
    ConfigureBaselineBench(MOLT_UPDATE_BENCH tests/benchmarks/molt_update_bench.cu)
    ConfigureBaselineBench(MOLT_PAGERANK_BENCH tests/benchmarks/molt_pagerank_bench.cu)
    ConfigureBaselineBench(MOLT_TC_BENCH tests/benchmarks/molt_tc_bench.cu)

    # Diagnostic: reports which vertices an insertion batch actually touches.
    ConfigureBaselineBench(BATCH_PROFILE tests/benchmarks/batch_profile.cu)

    # Diagnostic: what one vertex starts with and ends with after the batch.
    ConfigureBaselineBench(HUB_PROFILE tests/benchmarks/hub_profile.cu)

    # The six external baselines keep their own sources and their own headers;
    # only their graph loading is redirected through ipdps_graph_source, exactly
    # as the PPoPP harness redirected TRUST's. Each slot is guarded so that a
    # baseline which has not been ported yet simply produces no target instead
    # of failing the configure.
    set(IPDPS_BASELINE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH
        "dynamic_datastructure_baselines, holding hornet/cuStinger/faimGraph/gpma_demo/LPMA/SlabHash")
    # Each baseline's own header roots, in the order its own build system uses
    # them. They are PRIVATE to that one target so that, for instance,
    # cuStinger's vendored cub 1.8 never reaches a translation unit that also
    # sees the CCCL the rest of this build compiles against.
    set(IPDPS_INC_hornet
        "${IPDPS_BASELINE_ROOT}/hornet/hornet/include"
        "${IPDPS_BASELINE_ROOT}/hornet/xlib/include"
        # hornetsnest and its primitives, which hold forAllEdges and the
        # BinarySearch load balancer the scan benchmark times.
        "${IPDPS_BASELINE_ROOT}/hornet/hornetsnest/include"
        "${IPDPS_BASELINE_ROOT}/hornet/primitives"
        # PageRankOperators.cuh, which sits beside its .cu in src/ rather than
        # in include/. The PageRank benchmark includes that file unmodified;
        # see hornet_pagerank_bench.cu for why it cannot include PageRank.cuh
        # itself. Nothing else in the tree reads from this directory.
        "${IPDPS_BASELINE_ROOT}/hornet/hornetsnest/src/Static/PageRank")
    set(IPDPS_INC_custinger
        "${IPDPS_BASELINE_ROOT}/cuStinger/include"
        "${IPDPS_BASELINE_ROOT}/cuStinger/externals/stx-btree/include"
        "${IPDPS_BASELINE_ROOT}/cuStinger/externals/moderngpu/src/moderngpu")
    set(IPDPS_INC_faimgraph
        "${IPDPS_BASELINE_ROOT}/faimGraph/include"
        "${IPDPS_BASELINE_ROOT}/faimGraph/include/algorithms")
    set(IPDPS_INC_gpma "${IPDPS_BASELINE_ROOT}/gpma_demo")
    set(IPDPS_INC_lpma "${IPDPS_BASELINE_ROOT}/LPMA")
    # SlabHash has no slot of its own: it is a hash table, not a graph.
    # Gunrock is the system that builds a graph out of it, one table per
    # vertex, and Gunrock is what the VLDB survey evaluates.
    set(IPDPS_INC_gunrock
        "${IPDPS_BASELINE_ROOT}/gunrock"
        "${IPDPS_BASELINE_ROOT}/gunrock/externals/moderngpu/src"
        "${IPDPS_BASELINE_ROOT}/gunrock/externals/SlabHash/src"
        "${IPDPS_BASELINE_ROOT}/gunrock/externals/SlabHash/SlabAlloc/src")
    # Its dynamic graph spans translation units through headers and its own
    # CMake sets these; -Wno-error for the same reason as faimGraph.
    set(IPDPS_RDC_gunrock ON)
    set(IPDPS_COPT_gunrock -Wno-error)

    # CUB_WRAPPER is what makes Hornet's BatchUpdate parse; see
    # tests/benchmarks/hornet_compat.h for why it is free here.
    set(IPDPS_DEF_hornet CUB_WRAPPER)

    # Hornet's batch insertion reaches xlib's compile-time device property
    # table, which we extended for compute capability 120 only, having
    # measured that architecture and no other. See DeviceProperties.i.cuh.
    set(IPDPS_ARCH_hornet "120")

    # Insertion also instantiates xlib's CUB wrappers and its runtime device
    # query, neither of which the footprint path reaches. Their definitions
    # live in these two files; the bundled CUB 1.8 is deliberately NOT put on
    # the include path, so they compile against the CCCL this build already
    # uses and only the stable CUB entry points they call have to agree.
    set(IPDPS_SRC_hornet
        "${IPDPS_BASELINE_ROOT}/hornet/xlib/src/Device/Primitives/CubWrapper.cu"
        "${IPDPS_BASELINE_ROOT}/hornet/xlib/src/Device/Util/DeviceProperties.cpp")
    # xlib's headers name uint8_t and uint64_t without including <cstdint>;
    # our own translation units get it through a compat header, but these two
    # baseline sources are compiled directly, so it is pre-included. NVOPT is
    # passed to nvcc itself rather than forwarded through -Xcompiler, because
    # the names are needed by nvcc's own front end and not only by the host
    # compiler.
    set(IPDPS_NVOPT_hornet -include cstdint)
    set(IPDPS_COPT_hornet -include cstdint -Wno-error)

    # cuStinger is the only baseline that is a compiled library rather than
    # headers; its own CMake builds these plus a driver this harness replaces.
    file(GLOB IPDPS_SRC_custinger
        "${IPDPS_BASELINE_ROOT}/cuStinger/src/*.cpp"
        "${IPDPS_BASELINE_ROOT}/cuStinger/src/*.cu")
    # main.cpp is the driver this harness replaces. update.cu is kept: its only
    # live moderngpu call was a dead test function, commented out in place, so
    # the batch sort insertion depends on now builds. See update.cu.
    list(FILTER IPDPS_SRC_custinger EXCLUDE REGEX "/main\\.cpp$")

    # memoryManager.cpp calls ceil without including <cmath>. HOST ONLY:
    # forwarding a pre-include into a .cu through -Xcompiler duplicates every
    # definition cmath pulls in and the translation unit stops compiling.
    set(IPDPS_COPT_custinger -include cmath)

    # cuGraph builds itself with -Werror. A baseline is not cuGraph's code and
    # is not going to be made warning clean, so the promotion is turned off
    # for its translation units only; the warnings still print.
    set(IPDPS_COPT_faimgraph -Wno-error)
    set(IPDPS_CUOPT_faimgraph -Wno-error)
    set(IPDPS_CUOPT_gunrock -Wno-error)

    # faimGraph's own library target, minus main.cpp and minus the algorithm
    # sources, which are not on the build path and drag in a bundled CUB.
    set(IPDPS_SRC_faimgraph
        "${IPDPS_BASELINE_ROOT}/faimGraph/src/COO.cpp"
        "${IPDPS_BASELINE_ROOT}/faimGraph/src/CSR.cpp"
        "${IPDPS_BASELINE_ROOT}/faimGraph/src/dCSR.cpp"
        "${IPDPS_BASELINE_ROOT}/faimGraph/src/ConfigurationParser.cpp"
        "${IPDPS_BASELINE_ROOT}/faimGraph/src/CSVWriter.cpp"
        "${IPDPS_BASELINE_ROOT}/faimGraph/src/MemoryManager.cpp"
        "${IPDPS_BASELINE_ROOT}/faimGraph/src/GraphParser.cpp"
        "${IPDPS_BASELINE_ROOT}/faimGraph/src/Utility.cpp"
        "${IPDPS_BASELINE_ROOT}/faimGraph/src/faimGraph.cpp"
        "${IPDPS_BASELINE_ROOT}/faimGraph/src/EdgeUpdate.cpp"
        "${IPDPS_BASELINE_ROOT}/faimGraph/src/VertexUpdate.cpp"
        "${IPDPS_BASELINE_ROOT}/faimGraph/src/SpMV.cu"
        "${IPDPS_BASELINE_ROOT}/faimGraph/src/SpMM.cu"
        "${IPDPS_BASELINE_ROOT}/faimGraph/src/Instantiations.cu")

    # GPMA and LPMA rebalance by launching and allocating from device code, so
    # they do not link without relocatable device code and the device runtime.
    set(IPDPS_RDC_gpma ON)
    set(IPDPS_RDC_lpma ON)

    # cuStinger indexes its memory manager with stx-btree, which is 2013 code
    # and reaches for std::allocator::rebind. That was deprecated in C++17 and
    # removed in C++20, so this one target is built at 17. It is a language
    # level, not a patch: the baseline source is untouched.
    set(IPDPS_STD_custinger 17)


    # One target per (baseline, experiment). Every per-baseline setting below
    # is shared across experiments, so adding an experiment is adding a source
    # file and nothing else.
    function(ConfigureBaselineExperiment _bl _BL _target _src)
        ConfigureBaselineBench(${_target} ${_src})
        target_sources(${_target} PRIVATE ${IPDPS_SRC_${_bl}})
        target_include_directories(${_target}
            PRIVATE ${IPDPS_INC_${_bl}} "${IPDPS_BASELINE_ROOT}")
        target_compile_definitions(${_target} PRIVATE ${IPDPS_DEF_${_bl}})
        # Host and device options are kept separate on purpose: not every
        # host flag survives being forwarded into a .cu through -Xcompiler.
        if(IPDPS_COPT_${_bl})
            target_compile_options(${_target} PRIVATE
                "$<$<COMPILE_LANGUAGE:CXX>:${IPDPS_COPT_${_bl}}>")
        endif()
        if(IPDPS_CUOPT_${_bl})
            string(REPLACE ";" "," _cuopt "${IPDPS_CUOPT_${_bl}}")
            target_compile_options(${_target} PRIVATE
                "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${_cuopt}>")
        endif()
        # Raw nvcc options, not forwarded to the host compiler.
        if(IPDPS_NVOPT_${_bl})
            target_compile_options(${_target} PRIVATE
                "$<$<COMPILE_LANGUAGE:CUDA>:${IPDPS_NVOPT_${_bl}}>")
        endif()
        if(IPDPS_STD_${_bl})
            set_target_properties(${_target}
                PROPERTIES CXX_STANDARD  ${IPDPS_STD_${_bl}}
                           CUDA_STANDARD ${IPDPS_STD_${_bl}})
        endif()
        if(IPDPS_RDC_${_bl})
            set_target_properties(${_target}
                PROPERTIES CUDA_SEPARABLE_COMPILATION ON
                           CUDA_RESOLVE_DEVICE_SYMBOLS ON)
        endif()
    endfunction()

    foreach(_bl hornet custinger faimgraph gunrock gpma lpma)
        string(TOUPPER ${_bl} _BL)
        set(_fp "tests/benchmarks/${_bl}_footprint_bench.cu")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_fp}")
            ConfigureBaselineExperiment(${_bl} ${_BL} ${_BL}_FOOTPRINT_BENCH ${_fp})
        endif()
        set(_scan "tests/benchmarks/${_bl}_scan_bench.cu")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_scan}")
            ConfigureBaselineExperiment(${_bl} ${_BL} ${_BL}_SCAN_BENCH ${_scan})
            if(IPDPS_ARCH_${_bl})
                set_target_properties(${_BL}_SCAN_BENCH
                    PROPERTIES CUDA_ARCHITECTURES "${IPDPS_ARCH_${_bl}}")
            endif()
        endif()
        set(_lk "tests/benchmarks/${_bl}_lookup_bench.cu")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_lk}")
            ConfigureBaselineExperiment(${_bl} ${_BL} ${_BL}_LOOKUP_BENCH ${_lk})
            if(IPDPS_ARCH_${_bl})
                set_target_properties(${_BL}_LOOKUP_BENCH
                    PROPERTIES CUDA_ARCHITECTURES "${IPDPS_ARCH_${_bl}}")
            endif()
        endif()
        set(_del "tests/benchmarks/${_bl}_deletion_bench.cu")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_del}")
            ConfigureBaselineExperiment(${_bl} ${_BL} ${_BL}_DELETION_BENCH ${_del})
            if(IPDPS_ARCH_${_bl})
                set_target_properties(${_BL}_DELETION_BENCH
                    PROPERTIES CUDA_ARCHITECTURES "${IPDPS_ARCH_${_bl}}")
            endif()
        endif()
        # NOTE: added for the sliding-window update study. Same guard as the
        # others, so a baseline without the source produces no target.
        set(_upd "tests/benchmarks/${_bl}_update_bench.cu")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_upd}")
            ConfigureBaselineExperiment(${_bl} ${_BL} ${_BL}_UPDATE_BENCH ${_upd})
            if(IPDPS_ARCH_${_bl})
                set_target_properties(${_BL}_UPDATE_BENCH
                    PROPERTIES CUDA_ARCHITECTURES "${IPDPS_ARCH_${_bl}}")
            endif()
        endif()
        set(_pr "tests/benchmarks/${_bl}_pagerank_bench.cu")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_pr}")
            ConfigureBaselineExperiment(${_bl} ${_BL} ${_BL}_PAGERANK_BENCH ${_pr})
            if(IPDPS_ARCH_${_bl})
                set_target_properties(${_BL}_PAGERANK_BENCH
                    PROPERTIES CUDA_ARCHITECTURES "${IPDPS_ARCH_${_bl}}")
            endif()
        endif()
        set(_tc "tests/benchmarks/${_bl}_tc_bench.cu")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_tc}")
            ConfigureBaselineExperiment(${_bl} ${_BL} ${_BL}_TC_BENCH ${_tc})
            if(IPDPS_ARCH_${_bl})
                set_target_properties(${_BL}_TC_BENCH
                    PROPERTIES CUDA_ARCHITECTURES "${IPDPS_ARCH_${_bl}}")
            endif()
        endif()
        set(_ins "tests/benchmarks/${_bl}_insert_bench.cu")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_ins}")
            ConfigureBaselineExperiment(${_bl} ${_BL} ${_BL}_INSERTION_BENCH ${_ins})
            if(IPDPS_ARCH_${_bl})
                set_target_properties(${_BL}_INSERTION_BENCH
                    PROPERTIES CUDA_ARCHITECTURES "${IPDPS_ARCH_${_bl}}")
            endif()
        endif()
    endforeach()

    # THE cuSTINGER PAGERANK TARGET NEEDS A SECOND REPOSITORY, and only that
    # target does, so it is wired here rather than into IPDPS_INC_custinger.
    #
    # cuStinger's algorithms are not in the cuStinger checkout. They are in the
    # companion repo cuStinger/cuStingerAlg, which clone.log never fetched; see
    # custinger_pagerank_bench.cu. Two things come from it: the headers, which
    # carry pageRankData, the operators and the load balancer, and
    # src/load_balance.cu, which holds the three balancer members the header
    # only declares.
    #
    # BEFORE, AND THIS IS THE WHOLE POINT OF THE KEYWORD. cuStingerAlg reaches
    # moderngpu for its prefix sum and its partition search, and cuStinger's
    # own vendored copy still calls __shfl_down, removed in CUDA 9. Gunrock's
    # vendored copy is the same moderngpu 2.x with that call patched to
    # __shfl_down_sync. IPDPS_INC_custinger already names cuStinger's copy, so
    # appending Gunrock's would leave the unpatched headers winning; prepending
    # puts the patched ones first. Neither copy is edited.
    if(TARGET CUSTINGER_PAGERANK_BENCH)
        target_sources(CUSTINGER_PAGERANK_BENCH PRIVATE
            "${IPDPS_BASELINE_ROOT}/cuStingerAlg/src/load_balance.cu")
        target_include_directories(CUSTINGER_PAGERANK_BENCH BEFORE PRIVATE
            "${IPDPS_BASELINE_ROOT}/gunrock/externals/moderngpu/src/moderngpu"
            "${IPDPS_BASELINE_ROOT}/cuStingerAlg/include")
    endif()

    # The cuStinger TRIANGLE COUNT target, from the same second repository and
    # for the same reason, but it needs a different piece of it.
    #
    # static_triangle_counting/cct.cu is what comes from cuStingerAlg here, and
    # load_balance.cu is deliberately NOT: the triangle count reaches straight
    # into the adjacency rather than going through a balanced operator, so the
    # PageRank target's extra source is dead weight for this one. The include
    # setup is identical and identical for the identical reason -- BEFORE, so
    # Gunrock's patched moderngpu shadows cuStinger's copy, whose __shfl_down
    # was removed in CUDA 9. See custinger_tc_bench.cu, which also says why the
    # STATIC count is the one wired up and not the streaming one that
    # src/streaming_triangle_counting/ also offers.
    if(TARGET CUSTINGER_TC_BENCH)
        target_sources(CUSTINGER_TC_BENCH PRIVATE
            "${IPDPS_BASELINE_ROOT}/cuStingerAlg/src/static_triangle_counting/cct.cu")
        target_include_directories(CUSTINGER_TC_BENCH BEFORE PRIVATE
            "${IPDPS_BASELINE_ROOT}/gunrock/externals/moderngpu/src/moderngpu"
            "${IPDPS_BASELINE_ROOT}/cuStingerAlg/include")
    endif()

    # A second Gunrock insertion binary, identical but for the size of its
    # slab pool. SlabHash fixes that pool at compile time as a template
    # argument, so it cannot be a runtime flag the way GUNROCK_LOAD_FACTOR
    # is, and a larger pool needs its own binary.
    #
    # The shipped pool is 1.00 GiB and Gunrock hangs rather than failing once
    # a batch needs more overflow slabs than it holds. Raising
    # log_num_mem_blocks from 8 to 10 gives 4 GiB. It is a separate target
    # rather than a replacement because the allocation is eager, so the whole
    # increase would land in Gunrock's build footprint: the cells Gunrock
    # already completes keep the shipped pool and only the cells that exhaust
    # it use this one.
    set(_gins "tests/benchmarks/gunrock_insert_bench.cu")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_gins}")
        # The pool doubles per increment, so there is nothing between these:
        # 8 is 1 GiB, 9 is 2, 10 is 4, 11 is 8.
        #
        # 11, chosen as one size that covers every cell rather than a
        # different binary per scale, so Gunrock's rows all come from the same
        # build. Measured on the scan study, where a pool that is too small
        # does not slow down but stops: the cell's window never completes and
        # no further line is emitted.
        #
        #   scale 25:  1 GiB stalls from 10% up. 2 GiB clears 10% and 20% and
        #              stalls at 40%. 4 GiB clears 40% and reaches window 9 of
        #              80%.
        #   scale 26:  8 GiB completes windows steadily at 80%, the worst cell,
        #              at about 23 s each, which is inside the sweep's cap.
        #
        # The allocation is eager, so all 8 GiB lands in Gunrock's footprint on
        # every cell. That is accepted here because this study measures scan
        # time; see the footprint study for Gunrock's memory.
        #
        # The insertion study's GUNROCK_BIGPOOL rows were taken at 9 and would
        # need re-running to sit beside numbers from this default.
        #
        # A -D override is CACHED and therefore beats this default on every
        # later configure of the same build directory, including the plain
        # `cmake ..` that run_scan.sh issues. After experimenting with a size,
        # pass the intended one explicitly or delete the cache entry; do not
        # assume a bare reconfigure returns to the default.
        if(NOT IPDPS_GUNROCK_LOG_MEM_BLOCKS)
          set(IPDPS_GUNROCK_LOG_MEM_BLOCKS 11)
        endif()
        set(IPDPS_DEF_gunrock_bigpool ${IPDPS_DEF_gunrock}
            SLABHASH_LOG_NUM_MEM_BLOCKS=${IPDPS_GUNROCK_LOG_MEM_BLOCKS})
        foreach(_v INC SRC COPT CUOPT NVOPT STD RDC ARCH)
            set(IPDPS_${_v}_gunrock_bigpool "${IPDPS_${_v}_gunrock}")
        endforeach()
        ConfigureBaselineExperiment(gunrock_bigpool GUNROCK_BIGPOOL
                                    GUNROCK_BIGPOOL_INSERTION_BENCH ${_gins})
        if(IPDPS_ARCH_gunrock)
            set_target_properties(GUNROCK_BIGPOOL_INSERTION_BENCH
                PROPERTIES CUDA_ARCHITECTURES "${IPDPS_ARCH_gunrock}")
        endif()

        # The same second binary for the scan study, for the same reason. The
        # scan pipeline inserts a window before every scan, so it meets the
        # pool exactly where the insertion study does: plain GUNROCK completes
        # scale 25 at 0.1% and 1% and hangs from 10% upward, while the larger
        # pool clears 10% and 20%.
        set(_gscan "tests/benchmarks/gunrock_scan_bench.cu")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_gscan}")
            ConfigureBaselineExperiment(gunrock_bigpool GUNROCK_BIGPOOL
                                        GUNROCK_BIGPOOL_SCAN_BENCH ${_gscan})
            if(IPDPS_ARCH_gunrock)
                set_target_properties(GUNROCK_BIGPOOL_SCAN_BENCH
                    PROPERTIES CUDA_ARCHITECTURES "${IPDPS_ARCH_gunrock}")
            endif()
        endif()

        # And the same for the PageRank study, which drives that same pipeline
        # with PageRank in place of the scan.
        set(_gpr "tests/benchmarks/gunrock_pagerank_bench.cu")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_gpr}")
            ConfigureBaselineExperiment(gunrock_bigpool GUNROCK_BIGPOOL
                                        GUNROCK_BIGPOOL_PAGERANK_BENCH ${_gpr})
            if(IPDPS_ARCH_gunrock)
                set_target_properties(GUNROCK_BIGPOOL_PAGERANK_BENCH
                    PROPERTIES CUDA_ARCHITECTURES "${IPDPS_ARCH_gunrock}")
            endif()
        endif()

        # And the same for the lookup study. It drives the identical insertion
        # pipeline, a window before every query batch, so it meets the pool at
        # exactly the point the other two do.
        set(_glk "tests/benchmarks/gunrock_lookup_bench.cu")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_glk}")
            ConfigureBaselineExperiment(gunrock_bigpool GUNROCK_BIGPOOL
                                        GUNROCK_BIGPOOL_LOOKUP_BENCH ${_glk})
            if(IPDPS_ARCH_gunrock)
                set_target_properties(GUNROCK_BIGPOOL_LOOKUP_BENCH
                    PROPERTIES CUDA_ARCHITECTURES "${IPDPS_ARCH_gunrock}")
            endif()
        endif()

        # And the same for the deletion study, which inserts the same windows
        # and then removes a window's worth per step, so it reaches the same
        # peak occupancy the lookup study does.
        set(_gdel "tests/benchmarks/gunrock_deletion_bench.cu")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_gdel}")
            ConfigureBaselineExperiment(gunrock_bigpool GUNROCK_BIGPOOL
                                        GUNROCK_BIGPOOL_DELETION_BENCH ${_gdel})
            if(IPDPS_ARCH_gunrock)
                set_target_properties(GUNROCK_BIGPOOL_DELETION_BENCH
                    PROPERTIES CUDA_ARCHITECTURES "${IPDPS_ARCH_gunrock}")
            endif()
        endif()

        # NOTE: and the same for the update study. It expires a window's worth
        # before admitting one, so its peak occupancy is below the deletion
        # study's, but the batch it hands SlabHash is the same size and the
        # small pool is what fails on the batch rather than on the total.
        set(_gupd "tests/benchmarks/gunrock_update_bench.cu")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_gupd}")
            ConfigureBaselineExperiment(gunrock_bigpool GUNROCK_BIGPOOL
                                        GUNROCK_BIGPOOL_UPDATE_BENCH ${_gupd})
            if(IPDPS_ARCH_gunrock)
                set_target_properties(GUNROCK_BIGPOOL_UPDATE_BENCH
                    PROPERTIES CUDA_ARCHITECTURES "${IPDPS_ARCH_gunrock}")
            endif()
        endif()
    endif()

endif()

################################################################################
# - install targets ------------------------------------------------------------
rapids_cmake_install_lib_dir( lib_dir )
include(CPack)

install(TARGETS cugraph
        DESTINATION ${lib_dir}
        EXPORT cugraph-exports)

install(DIRECTORY include/cugraph/
        DESTINATION include/cugraph)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/cugraph/version_config.hpp
        DESTINATION include/cugraph)

################################################################################
# - install export -------------------------------------------------------------

set(doc_string
[=[
Provide targets for cuGraph.

cuGraph library is a collection of GPU accelerated graph algorithms that process data found in
[GPU DataFrames](https://github.com/rapidsai/cudf).

]=])

rapids_export(INSTALL cugraph
    EXPORT_SET cugraph-exports
    GLOBAL_TARGETS cugraph
    NAMESPACE cugraph::
    DOCUMENTATION doc_string
    )

################################################################################
# - build export ---------------------------------------------------------------
rapids_export(BUILD cugraph
    EXPORT_SET cugraph-exports
    GLOBAL_TARGETS cugraph
    NAMESPACE cugraph::
    DOCUMENTATION doc_string
    )
