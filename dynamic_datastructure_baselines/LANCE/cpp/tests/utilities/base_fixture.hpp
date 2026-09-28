/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "utilities/cxxopts.hpp"
#include "utilities/test_graphs.hpp"

#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/pool_free_hook.hpp>

#include <rmm/exec_policy.hpp>
#include <rmm/mr/binning_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/managed_memory_resource.hpp>
#include <rmm/mr/owning_wrapper.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/resource_ref.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdlib>
#include <cuda_runtime.h>
#include <functional>
#include <limits>
#include <optional>

namespace cugraph {
namespace test {

// FIXME: The BaseFixture class is not used in any tests. This file is only needed for the
// CUGRAPH_TEST_PROGRAM_MAIN macro and the code that it calls, so consider removing the BaseFixture
// class and renaming this file, or moving CUGRAPH_TEST_PROGRAM_MAIN to the test_utilities.hpp file
// and removing this file completely.

/**
 * @brief Base test fixture class from which all libcugraph tests should inherit.
 *
 * Example:
 * ```
 * class MyTestFixture : public cugraph::test::BaseFixture {};
 * ```
 **/
class BaseFixture : public ::testing::Test {
  rmm::device_async_resource_ref _mr{rmm::mr::get_current_device_resource()};

 public:
  /**
   * @brief Returns pointer to `device_memory_resource` that should be used for all tests inheriting
   *from this fixture
   **/
  rmm::device_async_resource_ref mr() { return _mr; }
};

/// MR factory functions
inline auto make_cuda() { return std::make_shared<rmm::mr::cuda_memory_resource>(); }

inline auto make_managed() { return std::make_shared<rmm::mr::managed_memory_resource>(); }

// use_max set to true will use half of available GPU memory for RMM, otherwise
// otherwise we'll use 1/10.
inline auto make_pool(bool use_max = false)
{
  // Reduce the default pool allocation to 1/10 of GPU memory so that we can
  // run more than 2 tests in parallel at the same time. Changes to this value could
  // effect the maximum amount of parallel tests, and therefore `tests/CMakeLists.txt`
  // `_CUGRAPH_TEST_PERCENT` default value will need to be audited.
  auto const [free, total] = rmm::available_device_memory();
  auto const min_alloc =
    use_max ? rmm::align_down(std::min(free, total / 2), rmm::CUDA_ALLOCATION_ALIGNMENT)
            : rmm::align_down(std::min(free, total / 10), rmm::CUDA_ALLOCATION_ALIGNMENT);
  return rmm::mr::make_owning_wrapper<rmm::mr::pool_memory_resource>(make_cuda(), min_alloc);
}

// Pool wrapped in a statistics adaptor so that memory-budgeted code can ask how much of the device is
// actually free: pool_size - allocated, plus whatever the driver still has. Without it the only answer
// available is cudaMemGetInfo, which cannot see inside the pool -- once the pool has reserved most of
// the device and released it again internally, cudaMemGetInfo reports a nearly full GPU and a chunk
// sizer reading it budgets a few GiB out of the tens that are genuinely available.
//
// This used to be installed only when TRIPLET_CHUNK_MEM_GIB was set, to keep the adaptor's
// per-allocation counter out of the default path. That counter is an increment; being able to size
// chunks against real free memory is worth more, so it is always on now.
inline std::shared_ptr<rmm::mr::device_memory_resource> make_pool_tracked(bool use_max)
{
  auto pool = make_pool(use_max);

  auto stats      = rmm::mr::make_owning_wrapper<rmm::mr::statistics_resource_adaptor>(pool);
  auto* pool_ptr  = pool.get();   // owning_wrapper<pool_memory_resource<cuda_memory_resource>, ...>
  auto* stats_ptr = stats.get();  // owning_wrapper<statistics_resource_adaptor<...>, ...>
  cugraph::detail::pool_free_hook() = [pool_ptr, stats_ptr]() -> std::size_t {
    std::size_t reserved  = pool_ptr->wrapped().pool_size();
    std::size_t allocated = stats_ptr->wrapped().get_bytes_counter().value;
    std::size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return (reserved > allocated ? reserved - allocated : std::size_t{0}) + f;
  };
  return stats;  // keeps `pool` alive via the owning wrapper
}

inline auto make_binning()
{
  auto pool = make_pool();
  // Add a fixed_size_memory_resource for bins of size 256, 512, 1024, 2048 and 4096KiB
  // Larger allocations will use the pool resource
  auto mr = rmm::mr::make_owning_wrapper<rmm::mr::binning_memory_resource>(pool, 18, 22);
  return mr;
}

/**
 * @brief Creates a memory resource for the unit test environment given the name of the allocation
 * mode.
 *
 * The returned resource instance must be kept alive for the duration of the tests. Attaching the
 * resource to a TestEnvironment causes issues since the environment objects are not destroyed until
 * after the runtime is shutdown.
 *
 * @throw cugraph::logic_error if the `allocation_mode` is unsupported.
 *
 * @param allocation_mode String identifies which resource type.
 *        Accepted types are "pool", "cuda", "managed" and
 *        "maxpool" only.
 * @return Memory resource instance
 */
inline std::shared_ptr<rmm::mr::device_memory_resource> create_memory_resource(
  std::string const& allocation_mode)
{
  if (allocation_mode == "binning") return make_binning();
  if (allocation_mode == "cuda") return make_cuda();
  if (allocation_mode == "pool") return make_pool_tracked(false);
  if (allocation_mode == "maxpool") return make_pool_tracked(true);
  if (allocation_mode == "managed") return make_managed();
  CUGRAPH_FAIL("Invalid RMM allocation mode");
}

// these variables are updated by command line arguments
static bool g_perf{false};
static std::optional<size_t> g_rmat_scale{std::nullopt};
static std::optional<size_t> g_rmat_edge_factor{std::nullopt};
static std::optional<std::string> g_test_file_name{std::nullopt};
static std::optional<std::string> g_lookup_mode{std::nullopt};
// MOLT: store degree-1 (and degree-2 at int32) neighbours in the descriptor.
// Off keeps today's layout so insert and the existing tests are unchanged.
// ON BY DEFAULT AND ON FOR EVERY BENCHMARK. A degree-1 or degree-2 vertex keeps
// its neighbours in the descriptor and owns no block at all, which is most of
// the vertices of a real graph, so the footprint comparison in the paper is run
// with it on. Off exists only to produce the without-inline column, and nothing
// may depend on it being off: molt_reclaim_edges gates its size-class and
// inline demotions on this same flag so the two columns stay comparable.
static bool g_inline_low_degree{true};
// MOLT: address a multi-leaf vertex's leaves by HASHING the key instead of by
// descending an index (requirement 136). Off is byte for byte today's build, so
// the flag-off column of the bench is the real baseline. Phase 1 covers build,
// scan and lookup only, so insert and delete refuse a graph built with this on.
static bool g_partition{false};
// MOLT: give every key a second hashed bucket in its level, so a full home
// bucket costs one independent probe instead of a walk through its neighbours
// (molt_next_bucket). Ignored unless partition is on. The flag-off column is the
// forward cascade, which is what it has to beat on lookup as well as on insert.
static bool g_iceberg{false};
// MOLT: pin a key to the 32 B sector of its bucket that its product names, so a
// probe asks the memory system for 32 B instead of 128 B (molt_sector_slots).
// Needs partition. Defaults ON because the measurement it exists to take is
// whether the request count, not the bandwidth, is what bounds a lookup.
static bool g_sector{true};
// MOLT: lookup with ONE THREAD PER LEVEL of a query instead of one per query,
// so a deep vertex's levels are probed together rather than in sequence. The
// work id is (query, level) and it is computed, not listed. See
// molt_lookup_tile. Off by default; it exists to be measured.
static bool g_lookup_levels{false};
// MOLT: scan from a flat one-thread-per-BLOCK work list instead of the
// per-vertex small/large bins, so a hub cannot straggle a warp. See
// molt_extract_adjacency_work. Off by default.
static bool g_scan_work{false};
// MOLT: let insert walk a whole lap of a level rather than giving up after
// molt_level_window buckets. Fills levels as densely as the build does and cuts
// the level count, at an insert cost proportional to the level's bucket count.
// See molt_graph_t::has_cyclic. Off by default; it exists to be measured.
static bool g_cyclic{false};
// MOLT: group a batch by its target bucket so one thread settles every key that
// wants the same 128 B, instead of each key fetching it. See
// molt_graph_t::has_batch_delete. Off by default; both exist to be measured.
static bool g_batch_insert{false};
static bool g_batch_delete{false};
// MOLT: give a grown vertex a tag directory, so a lookup reads the ONE level
// holding its key instead of walking the levels in order (molt_overflow_view_t).
// Needs partition. Off is byte for byte the in-order walk, which is the baseline
// it has to beat, and the flag only decides whether insert BUILDS the directory:
// a graph without one is read correctly by the same probe.
static bool g_directory{false};
// MOLT: run PageRank after the mutation phases and time it, in all four
// push/pull x thread/warp modes. Off by default because it is an algorithm
// phase and every other row in the sweep is about the structure.
static bool g_pagerank{false};
// MOLT: size the traversal grid to the GPU instead of to the number of buckets,
// so each thread walks several through the grid-stride loop. The walk is
// latency-bound, 441 GB/s of ~1792 GB/s peak at s25, so what this buys is more
// independent loads per thread rather than fewer launches. See molt_grid_blocks.
static bool g_persist_grid{false};
// MOLT: PageRank iterations to time. Fixed rather than run to convergence, so a
// timing compares the same amount of work at every scale and between modes.
static int32_t g_pagerank_iters{20};
// MOLT: Morton-compress the directory's tag blocks. Ignored unless directory is
// on. Trades one indirection to decode a block's occupancy for the bytes its
// empty slots would otherwise cost.
static bool g_morton{false};
// The shape of the GPU grid: comm_size = gpu_row_comm_size x (comm_size / gpu_row_comm_size).
// Unset means the square-ish default. See initialize_mg_handle.
static std::optional<int> g_gpu_row_comm_size{std::nullopt};

inline Rmat_Usecase override_Rmat_Usecase_with_cmd_line_arguments(Rmat_Usecase usecase)
{
  if (g_rmat_scale) { usecase.set_scale(*g_rmat_scale); }
  if (g_rmat_edge_factor) { usecase.set_edge_factor(*g_rmat_edge_factor); }
  return usecase;
}

inline File_Usecase override_File_Usecase_with_cmd_line_arguments(File_Usecase usecase)
{
  if (g_test_file_name) { usecase.set_filename(*g_test_file_name); }
  return usecase;
}

template <typename T>
inline std::tuple<T, Rmat_Usecase> override_Rmat_Usecase_with_cmd_line_arguments(
  std::tuple<T, Rmat_Usecase> const& param)
{
  return std::make_tuple(std::get<0>(param),
                         override_Rmat_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

template <typename T>
inline std::tuple<T, File_Usecase> override_File_Usecase_with_cmd_line_arguments(
  std::tuple<T, File_Usecase> const& param)
{
  return std::make_tuple(std::get<0>(param),
                         override_File_Usecase_with_cmd_line_arguments(std::get<1>(param)));
}

}  // namespace test
}  // namespace cugraph

/**
 * @brief Parses the cuGraph test command line options.
 *
 * Currently supports 'rmm_mode', 'perf', 'rmat_scale', 'rmat_edge_factor',
 * 'lookup_mode' and 'gpu_row_comm_size'.
 * 'rmm_mode` string paramater sets the rmm allocation mode. The default value of the parameter is
 * 'pool'.
 * `perf` boolean parameter enables performance measurements. The default value of the
 * parameter is 'false' (if this option is not provided).
 * 'rmat_scale' integer parameter overrides the hardcoded R-mat scale if provided.
 * 'rmat_edge_factor' integer parameter overrides the hardcoded R-mat edge factor if provided.
 * 'lookup_mode' selects the MOLT lookup decomposition at run time:
 * `warp_per_query` or `thread_per_query`. Unset leaves the library default
 * (`thread_per_query`). MOLT_BENCH times both regardless.
 * 'inline_low_degree' stores degree-1 (and degree-2 at int32) neighbours in
 * the 16 B descriptor and allocates no leaf. MOLT_BENCH prints the used-byte
 * delta against a second build with the flag off. Default is off.
 * Scan always walks the consecutive leaf run; lookup always descends. There
 * is no body_run flag.
 * 'partition' hashes a multi-leaf vertex's key to the leaf holding it, so the
 * lookup computes the leaf address instead of descending an index to it
 * (requirement 136). Build, scan and lookup only: insert and delete throw on a
 * graph built with it.
 * 'gpu_row_comm_size' integer parameter overrides the shape of the GPU grid in multi-GPU runs; it
 * must divide the number of ranks. Multi-GPU only, ignored by single-GPU programs.
 *
 * 'perf', 'rmat_scale', 'rmat_edge_factor' are added mainly to support C++ benchmarking (to
 * override the input graph size through command line interface).
 *
 * Example:
 * ```
 * ./tests/PAGERANK_TEST --gtest_filter=rmat_benchmark_test/Tests_PageRank_Rmat.CheckInt32Int32*
 * --rmm_mode=pool --perf --rmat_scale=25 --rmat_edge_factor=16
 * ```
 *
 * @return Parsing results in the form of cxxopts::ParseResult
 */
inline auto parse_test_options(int argc, char** argv)
{
  try {
    cxxopts::Options options(argv[0], " - cuGraph tests command line options");
    options.allow_unrecognised_options().add_options()(
      "rmm_mode", "RMM allocation mode", cxxopts::value<std::string>()->default_value("pool"))(
      "perf", "enalbe performance measurements", cxxopts::value<bool>()->default_value("false"))(
      "rmat_scale", "override the hardcoded R-mat scale", cxxopts::value<size_t>())(
      "rmat_edge_factor", "override the hardcoded R-mat edge factor", cxxopts::value<size_t>())(
      "test_file_name", "override the hardcoded test filename", cxxopts::value<std::string>())(
      "lookup_mode",
      "MOLT lookup decomposition: warp_per_query or thread_per_query",
      cxxopts::value<std::string>())(
      "inline_low_degree",
      "MOLT: store degree-1 (and degree-2 at int32) neighbours in the descriptor",
      cxxopts::value<bool>()->default_value("true"))(
)->default_value("true"))(
      "partition",
      "MOLT: hash a key to its leaf instead of descending an index to it",
      cxxopts::value<bool>()->default_value("false"))(
      "iceberg",
      "MOLT: second hashed bucket per key instead of the forward cascade (needs partition)",
      cxxopts::value<bool>()->default_value("false"))(
      "directory",
      "MOLT: per-vertex tag directory, one level read instead of a walk (needs partition)",
      cxxopts::value<bool>()->default_value("false"))(
      "morton",
      "MOLT: Morton-compress the directory's tag blocks (needs directory)",
      cxxopts::value<bool>()->default_value("false"))(
      "pagerank",
      "MOLT: run and time PageRank in all four push/pull x thread/warp modes",
      cxxopts::value<bool>()->default_value("false"))(
      "persist_grid",
      "MOLT: size the traversal grid to the GPU, one thread walking several buckets",
      cxxopts::value<bool>()->default_value("false"))(
      "pagerank_iters",
      "MOLT: PageRank iterations to time (fixed, not run to convergence)",
      cxxopts::value<int32_t>()->default_value("20"))(
      "batch_insert",
      "MOLT: group an insert batch by target bucket, one read per bucket instead of per key",
      cxxopts::value<bool>()->default_value("false"))(
      "batch_delete",
      "MOLT: group a delete batch by target bucket, one read per bucket instead of per key",
      cxxopts::value<bool>()->default_value("false"))(
      "cyclic",
      "MOLT: insert walks a whole lap of a level instead of stopping at four buckets "
      "(needs partition); denser levels, slower apply",
      cxxopts::value<bool>()->default_value("false"))(
      "sector",
      "MOLT: pin a key to the 32 B sector its hash names, so a probe fetches 32 B "
      "instead of 128 B (needs partition)",
      cxxopts::value<bool>()->default_value("true"))(
      "lookup_levels",
      "MOLT: one thread per LEVEL of a query rather than one per query",
      cxxopts::value<bool>()->default_value("false"))(
      "scan_work",
      "MOLT: scan from a one-thread-per-block work list rather than per-vertex bins",
      cxxopts::value<bool>()->default_value("false"))(

      "gpu_row_comm_size",
      "override the GPU grid shape (rows; columns are comm_size / rows)",
      cxxopts::value<int>());

    return options.parse(argc, argv);
  } catch (const cxxopts::OptionException& e) {
    CUGRAPH_FAIL("Error parsing command line options");
  }
}

/**
 * @brief Macro that defines main function for gtest programs that use rmm
 *
 * Should be included in every test program that uses rmm allocators since it maintains the lifespan
 * of the rmm default memory resource. This `main` function is a wrapper around the google test
 * generated `main`, maintaining the original functionality. In addition, this custom `main`
 * function parses the command line to customize test behavior, like the allocation mode used for
 * creating the default memory resource.
 */
#define CUGRAPH_TEST_PROGRAM_MAIN()                                                     \
  int main(int argc, char** argv)                                                       \
  {                                                                                     \
    ::testing::InitGoogleTest(&argc, argv);                                             \
    auto const cmd_opts = parse_test_options(argc, argv);                               \
    auto const rmm_mode = cmd_opts["rmm_mode"].as<std::string>();                       \
    auto resource       = cugraph::test::create_memory_resource(rmm_mode);              \
    rmm::mr::set_current_device_resource_ref(resource.get());                           \
    cugraph::test::g_perf = cmd_opts["perf"].as<bool>();                                \
    cugraph::test::g_rmat_scale =                                                       \
      (cmd_opts.count("rmat_scale") > 0)                                                \
        ? std::make_optional<size_t>(cmd_opts["rmat_scale"].as<size_t>())               \
        : std::nullopt;                                                                 \
    cugraph::test::g_rmat_edge_factor =                                                 \
      (cmd_opts.count("rmat_edge_factor") > 0)                                          \
        ? std::make_optional<size_t>(cmd_opts["rmat_edge_factor"].as<size_t>())         \
        : std::nullopt;                                                                 \
    cugraph::test::g_test_file_name =                                                   \
      (cmd_opts.count("test_file_name") > 0)                                            \
        ? std::make_optional<std::string>(cmd_opts["test_file_name"].as<std::string>()) \
        : std::nullopt;                                                                 \
    if (cmd_opts.count("lookup_mode") > 0) {                                            \
      auto const s = cmd_opts["lookup_mode"].as<std::string>();                         \
      if (s != "warp_per_query" && s != "thread_per_query") {                           \
        CUGRAPH_FAIL("lookup_mode must be warp_per_query or thread_per_query");         \
      }                                                                                 \
      cugraph::test::g_lookup_mode = s;                                                 \
    } else {                                                                            \
      cugraph::test::g_lookup_mode = std::nullopt;                                      \
    }                                                                                   \
    cugraph::test::g_inline_low_degree = cmd_opts["inline_low_degree"].as<bool>();       \
    cugraph::test::g_partition         = cmd_opts["partition"].as<bool>();               \
    cugraph::test::g_iceberg           = cmd_opts["iceberg"].as<bool>();                 \
    cugraph::test::g_directory         = cmd_opts["directory"].as<bool>();               \
    cugraph::test::g_pagerank          = cmd_opts["pagerank"].as<bool>();                \
    cugraph::test::g_persist_grid      = cmd_opts["persist_grid"].as<bool>();            \
    cugraph::test::g_pagerank_iters    = cmd_opts["pagerank_iters"].as<int32_t>();       \
    cugraph::test::g_morton            = cmd_opts["morton"].as<bool>();                  \
    cugraph::test::g_sector            = cmd_opts["sector"].as<bool>();                  \
    cugraph::test::g_lookup_levels     = cmd_opts["lookup_levels"].as<bool>();           \
    cugraph::test::g_scan_work         = cmd_opts["scan_work"].as<bool>();               \
    cugraph::test::g_cyclic            = cmd_opts["cyclic"].as<bool>();                  \
    cugraph::test::g_batch_insert      = cmd_opts["batch_insert"].as<bool>();            \
    cugraph::test::g_batch_delete      = cmd_opts["batch_delete"].as<bool>();            \
                                                                                        \
    return RUN_ALL_TESTS();                                                             \
  }

#define CUGRAPH_MG_TEST_PROGRAM_MAIN()                                                  \
  int main(int argc, char** argv)                                                       \
  {                                                                                     \
    cugraph::test::initialize_mpi(argc, argv);                                          \
    auto comm_rank = cugraph::test::query_mpi_comm_world_rank();                        \
    auto comm_size = cugraph::test::query_mpi_comm_world_size();                        \
    int num_gpus_per_node{};                                                            \
    RAFT_CUDA_TRY(cudaGetDeviceCount(&num_gpus_per_node));                              \
    RAFT_CUDA_TRY(cudaSetDevice(comm_rank % num_gpus_per_node));                        \
    ::testing::InitGoogleTest(&argc, argv);                                             \
    auto const cmd_opts = parse_test_options(argc, argv);                               \
    auto const rmm_mode = cmd_opts["rmm_mode"].as<std::string>();                       \
    auto resource       = cugraph::test::create_memory_resource(rmm_mode);              \
    rmm::mr::set_current_device_resource_ref(resource.get());                           \
    cugraph::test::g_perf = cmd_opts["perf"].as<bool>();                                \
    cugraph::test::g_rmat_scale =                                                       \
      (cmd_opts.count("rmat_scale") > 0)                                                \
        ? std::make_optional<size_t>(cmd_opts["rmat_scale"].as<size_t>())               \
        : std::nullopt;                                                                 \
    cugraph::test::g_rmat_edge_factor =                                                 \
      (cmd_opts.count("rmat_edge_factor") > 0)                                          \
        ? std::make_optional<size_t>(cmd_opts["rmat_edge_factor"].as<size_t>())         \
        : std::nullopt;                                                                 \
    cugraph::test::g_test_file_name =                                                   \
      (cmd_opts.count("test_file_name") > 0)                                            \
        ? std::make_optional<std::string>(cmd_opts["test_file_name"].as<std::string>()) \
        : std::nullopt;                                                                 \
    cugraph::test::g_gpu_row_comm_size =                                                \
      (cmd_opts.count("gpu_row_comm_size") > 0)                                         \
        ? std::make_optional<int>(cmd_opts["gpu_row_comm_size"].as<int>())              \
        : std::nullopt;                                                                 \
                                                                                        \
    auto ret = RUN_ALL_TESTS();                                                         \
    cugraph::test::finalize_mpi();                                                      \
    return ret;                                                                         \
  }
