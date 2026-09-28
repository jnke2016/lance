/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * MOLT against cuGraph CSR on the same R-MAT edge list: build time, resident
 * bytes, lookup, and adjacency scan. Lookup is two numbers per structure, not
 * one: batch throughput (Mq/s, the device saturated) and per-query latency
 * (ns, one worker issuing the list in series). CSR has both; MOLT has both for
 * warp_per_query and for thread_per_query. molt_lookup_mode is a call argument,
 * not a compile-time choice; this file times both so the three comparisons
 * (warp vs CSR per query, both vs CSR as a batch, thread vs CSR per query) are
 * one run. First numbers for docs/WT-CSR_blueprint_v1/profiling_requirements;
 * P8 and P22 (the memory ratio) and the lookup rows are what this file exists
 * to decide with a measurement rather than an argument.
 *
 * Renumbering is on for both structures, which is the production cuGraph
 * default: vertices are degree-segmented before either layout is built.
 * Queries are taken from the built CSR so they are in that internal ID space.
 *
 * What is deliberately NOT claimed here. These are wall-clock kernel times from
 * CUDA events, so they answer "is it faster" and not "why": sectors per request,
 * L2 hit rate and the memory-level parallelism of the range descent (C6, item
 * 117) need ncu and are a separate exercise. Nothing here measures insert,
 * delete or the collector, because none of them exist yet.
 *
 * The edge list is deduplicated before either structure is built, for two
 * reasons: MOLT's index routes by disjoint key ranges and cannot represent a
 * repeated neighbour (see Part D of WT-CSR_implementation), and CSR's binary
 * search would otherwise find a different one of the duplicates than MOLT's
 * descent, so the cross-check below would report a disagreement that is not one.
 */

#include "structure/detail/molt_probe.cuh"
#include "structure/detail/molt_repartition.cuh"
#include "utilities/base_fixture.hpp"
#include "utilities/test_graphs.hpp"

#include <cugraph/graph.hpp>
#include <cugraph/graph_functions.hpp>
#include <cugraph/graph_generators.hpp>
#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_graph_functions.hpp>

#include <raft/core/handle.hpp>
#include <raft/random/rng.cuh>
#include <raft/random/rng_state.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/distance.h>
#include <thrust/fill.h>
#include <thrust/gather.h>
#include <thrust/partition.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/unique.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace {

using vertex_t = int32_t;
using edge_t   = int32_t;
using geometry = cugraph::molt_geometry_t<vertex_t, edge_t>;

int g_failures = 0;

double median(std::vector<double> v)
{
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

template <typename F>
double time_ms(raft::handle_t const& handle, F&& f, int reps = 5)
{
  f();
  handle.sync_stream();

  std::vector<double> times;
  for (int i = 0; i < reps; ++i) {
    auto const start = std::chrono::steady_clock::now();
    f();
    handle.sync_stream();
    auto const stop = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
  }

  return median(times);
}

struct stride_t {
  size_t stride{};

  __device__ size_t operator()(size_t i) const { return i * stride; }
};

struct next_pow2_deg {
  raft::device_span<edge_t const> offsets;

  __device__ int64_t operator()(vertex_t v) const
  {
    auto const d = offsets[v + 1] - offsets[v];
    if (d <= 1) { return static_cast<int64_t>(d); }
    return static_cast<int64_t>(1) << (32 - __clz(static_cast<unsigned>(d - 1)));
  }
};

// Edge-weighted share of the query stream owned by vertices of degree <= cap.
// The bench draws both query halves from every stride'th EDGE, so a family's
// query mix is degree-weighted, not vertex-weighted.
struct edges_upto_deg {
  raft::device_span<edge_t const> offsets;
  edge_t cap;

  __device__ size_t operator()(vertex_t v) const
  {
    auto const d = offsets[v + 1] - offsets[v];
    return (d >= 1 && d <= cap) ? static_cast<size_t>(d) : size_t{0};
  }
};

struct edge_major_t {
  raft::device_span<edge_t const> offsets;
  vertex_t num_vertices{};

  __device__ vertex_t operator()(size_t e) const
  {
    vertex_t lo = 0;
    vertex_t hi = num_vertices;
    while (lo < hi) {
      auto const mid = lo + (hi - lo) / 2;
      if (offsets[mid] <= static_cast<edge_t>(e)) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo - 1;
  }
};

template <typename T>
rmm::device_uvector<T> clone(raft::handle_t const& handle, rmm::device_uvector<T> const& src)
{
  rmm::device_uvector<T> out(src.size(), handle.get_stream());
  thrust::copy(handle.get_thrust_policy(), src.begin(), src.end(), out.begin());
  return out;
}

// ---------------------------------------------------------------------------
// the CSR side of each comparison
// ---------------------------------------------------------------------------

__device__ uint8_t csr_find(raft::device_span<edge_t const> offsets,
                            raft::device_span<vertex_t const> indices,
                            vertex_t major,
                            vertex_t key)
{
  auto const end   = offsets[major + 1];
  auto first       = offsets[major];
  auto last        = end;
  while (first < last) {
    auto const mid = first + (last - first) / 2;
    if (indices[mid] < key) {
      first = mid + 1;
    } else {
      last = mid;
    }
  }
  return (first < end && indices[first] == key) ? uint8_t{1} : uint8_t{0};
}

__global__ static void csr_lookup_kernel(raft::device_span<edge_t const> offsets,
                                         raft::device_span<vertex_t const> indices,
                                         raft::device_span<vertex_t const> majors,
                                         raft::device_span<vertex_t const> minors,
                                         raft::device_span<uint8_t> found)
{
  auto const tid = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  if (tid >= majors.size()) { return; }
  found[tid] = csr_find(offsets, indices, majors[tid], minors[tid]);
}

// one thread, queries in series: wall time / n is the cost of one CSR lookup
__global__ static void csr_lookup_serial_kernel(raft::device_span<edge_t const> offsets,
                                                raft::device_span<vertex_t const> indices,
                                                raft::device_span<vertex_t const> majors,
                                                raft::device_span<vertex_t const> minors,
                                                raft::device_span<uint8_t> found)
{
  if (threadIdx.x != 0 || blockIdx.x != 0) { return; }
  for (size_t i = 0; i < majors.size(); ++i) {
    found[i] = csr_find(offsets, indices, majors[i], minors[i]);
  }
}

// one thread, queries in series
__global__ static void molt_lookup_thread_serial_kernel(
  cugraph::molt_device_view_t<vertex_t, edge_t> view,
  raft::device_span<vertex_t const> majors,
  raft::device_span<vertex_t const> minors,
  raft::device_span<uint8_t> found)
{
  if (threadIdx.x != 0 || blockIdx.x != 0) { return; }
  for (size_t i = 0; i < majors.size(); ++i) {
    found[i] = cugraph::detail::molt_lookup_thread(view, majors[i], minors[i]) ? uint8_t{1}
                                                                              : uint8_t{0};
  }
}

// one warp, queries in series. All 32 lanes must call molt_lookup.
__global__ static void molt_lookup_warp_serial_kernel(
  cugraph::molt_device_view_t<vertex_t, edge_t> view,
  raft::device_span<vertex_t const> majors,
  raft::device_span<vertex_t const> minors,
  raft::device_span<uint8_t> found)
{
  if (blockIdx.x != 0) { return; }
  auto const lane = threadIdx.x;
  for (size_t i = 0; i < majors.size(); ++i) {
    auto const hit = cugraph::detail::molt_lookup(view, majors[i], minors[i]);
    if (lane == 0) { found[i] = hit ? uint8_t{1} : uint8_t{0}; }
  }
}

// one warp per vertex, copying its row out. The floor for the scan comparison:
// the addresses are consecutive and known without reading anything
__global__ static void csr_gather_kernel(raft::device_span<edge_t const> offsets,
                                         raft::device_span<vertex_t const> indices,
                                         raft::device_span<vertex_t> out)
{
  // size_t, NOT unsigned: a warp per vertex over 2^27 vertices wraps
  // blockIdx.x * blockDim.x at 2^32, which silently corrupted the very floor this
  // kernel is supposed to establish
  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = tid % raft::warp_size();
  size_t idx      = tid / raft::warp_size();

  while (idx + 1 < offsets.size()) {
    auto const first = offsets[idx];
    auto const last  = offsets[idx + 1];

    for (auto i = first + lane; i < last; i += raft::warp_size()) {
      out[i] = indices[i];
    }

    idx += gridDim.x * (blockDim.x / raft::warp_size());
  }
}

// ---------------------------------------------------------------------------

struct row_t {
  std::string name{};
  vertex_t num_vertices{};
  edge_t num_edges{};

  double csr_build_ms{};
  double molt_build_ms{};

  double csr_bytes{};
  double molt_bytes{};
  double molt_used_bytes{};
  double molt_used_bytes_no_inline{};
  bool inline_low_degree{false};
  bool partition{false};
  bool body_run{false};

  // No _descent twin for either lookup metric: lookup does not read body_run
  // (50b), so there is nothing to A/B. Scan keeps its twin below.
  double csr_lookup_mqps{};
  double molt_warp_mqps{};
  double molt_thread_mqps{};

  double csr_lookup_ns{};
  double molt_warp_ns{};
  double molt_thread_ns{};

  double csr_scan_ms{};
  double molt_scan_ms{};
  double molt_scan_ms_descent{};
  double molt_binned_ms[3]{};
  double partition_ms{};

  bool hornet_enabled{false};
  double hornet_build_ms{};
  double hornet_used_bytes{};
  double hornet_reserved_bytes{};
  double hornet_cuda_delta_bytes{};
  size_t hornet_num_arrays{};
  double hornet_pow2_slack{};
  double hornet_lookup_mqps{};
  double hornet_lookup_ns{};
  double hornet_scan_ms{};
};

row_t run_case(raft::handle_t const& handle,
               std::string const& name,
               vertex_t num_vertices,
               rmm::device_uvector<vertex_t>&& srcs_in,
               rmm::device_uvector<vertex_t>&& dsts_in)
{
  row_t row{};
  row.name = name;

  auto srcs = std::move(srcs_in);
  auto dsts = std::move(dsts_in);

  // dedupe: see the file header. cugraph::remove_multi_edges() is declared but
  // not instantiated in this pruned fork, so it is done here.
  {
    auto pairs = thrust::make_zip_iterator(srcs.begin(), dsts.begin());
    thrust::sort(handle.get_thrust_policy(), pairs, pairs + srcs.size());
    auto const last = thrust::unique(handle.get_thrust_policy(), pairs, pairs + srcs.size());
    auto const kept = static_cast<size_t>(thrust::distance(pairs, last));

    srcs.resize(kept, handle.get_stream());
    dsts.resize(kept, handle.get_stream());
  }

  row.num_vertices = num_vertices;
  row.num_edges    = static_cast<edge_t>(srcs.size());

  // A vertex list rather than nullopt, so both structures agree on V instead of
  // deriving it from the largest id present.
  auto const make_vertices = [&]() {
    rmm::device_uvector<vertex_t> vertices(static_cast<size_t>(row.num_vertices),
                                          handle.get_stream());
    thrust::sequence(handle.get_thrust_policy(), vertices.begin(), vertices.end(), vertex_t{0});
    return vertices;
  };

  auto const properties = cugraph::graph_properties_t{false, false};
  bool constexpr renumber = true;

  // 1. build. The edge list is consumed, so each repetition gets its own copy and
  //    the copy is made outside the timed region.
  std::vector<double> csr_times, molt_times;
  for (int rep = 0; rep < 3; ++rep) {
    {
      auto s = clone(handle, srcs);
      auto d = clone(handle, dsts);
      auto v = make_vertices();
      handle.sync_stream();

      auto const start = std::chrono::steady_clock::now();
      auto [graph, ignored, renumber_map] =
        cugraph::create_graph_from_edgelist<vertex_t, edge_t, false, false>(
          handle, std::move(v), std::move(s), std::move(d), {}, properties, renumber);
      handle.sync_stream();
      auto const stop = std::chrono::steady_clock::now();
      csr_times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }

    {
      auto s = clone(handle, srcs);
      auto d = clone(handle, dsts);
      auto v = make_vertices();
      handle.sync_stream();

      auto const start = std::chrono::steady_clock::now();
      auto [graph, renumber_map] =
        cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
          handle,
          std::move(v),
          std::move(s),
          std::move(d),
          properties,
          renumber,
          false,
          cugraph::test::g_inline_low_degree,
          cugraph::test::g_partition,
          cugraph::test::g_iceberg,
    cugraph::test::g_sector);
      handle.sync_stream();
      auto const stop = std::chrono::steady_clock::now();
      molt_times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
  }

  row.csr_build_ms  = median(csr_times);
  row.molt_build_ms = median(molt_times);

  // 2. the two structures, kept for the read benchmarks
  auto [csr_graph, csr_ignored, csr_map] =
    cugraph::create_graph_from_edgelist<vertex_t, edge_t, false, false>(
      handle,
      make_vertices(),
      clone(handle, srcs),
      clone(handle, dsts),
      {},
      properties,
      renumber);

  auto [molt_graph, molt_map] =
    cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
      handle,
      make_vertices(),
      clone(handle, srcs),
      clone(handle, dsts),
      properties,
      renumber,
      false,
      cugraph::test::g_inline_low_degree,
      cugraph::test::g_partition,
      cugraph::test::g_iceberg,
    cugraph::test::g_sector);

  auto const csr_view  = csr_graph.view();
  auto const molt_view = molt_graph.view();
  auto const molt_dev  = molt_view.device_view();

  auto const csr_part = csr_view.local_edge_partition_view();
  auto const offsets  = csr_part.offsets();
  auto const indices  = csr_part.indices();

#ifdef MOLT_BENCH_WITH_HORNET
  molt_bench_hornet::built_t hornet{};
  if (cugraph::test::g_hornet) {
    hornet = molt_bench_hornet::build_from_csr(
      handle, offsets, indices, row.num_vertices, row.num_edges);
    row.hornet_enabled          = true;
    row.hornet_build_ms         = hornet.build_ms;
    row.hornet_used_bytes       = hornet.used_bytes;
    row.hornet_reserved_bytes   = hornet.reserved_bytes;
    row.hornet_cuda_delta_bytes = hornet.cuda_delta_bytes;
    row.hornet_num_arrays       = hornet.num_arrays;

    auto const pow2_slots = thrust::transform_reduce(
      handle.get_thrust_policy(),
      thrust::make_counting_iterator(vertex_t{0}),
      thrust::make_counting_iterator(row.num_vertices),
      next_pow2_deg{offsets},
      int64_t{0},
      thrust::plus<int64_t>{});
    row.hornet_pow2_slack =
      row.num_edges == 0 ? 0.0 : static_cast<double>(pow2_slots) / static_cast<double>(row.num_edges);
  }
#endif

  // 3. bytes. CSR is the offset array plus the index array. MOLT is the
  //    descriptors plus the chunks it holds; `used` counts only the units in use,
  //    which is what the design predicts, while `bytes` counts what rmm is
  //    actually holding — the difference is the partly filled last chunk of each
  //    class and it is 6 MB at any graph size (decision A8).
  row.csr_bytes = static_cast<double>(sizeof(edge_t)) * (row.num_vertices + 1) +
                  static_cast<double>(sizeof(vertex_t)) * row.num_edges;

  auto const& layout = molt_view.layout();
  double chunk_bytes = 0, used_bytes = 0;
  for (uint32_t c = 0; c < cugraph::molt_num_size_classes; ++c) {
    chunk_bytes += static_cast<double>(layout.chunks[c]) * geometry::chunk_bytes;
    used_bytes += static_cast<double>(layout.units[c]) * geometry::unit_bytes;
  }

  row.molt_bytes = static_cast<double>(sizeof(cugraph::molt_descriptor_t)) * row.num_vertices +
                   chunk_bytes;
  row.molt_used_bytes =
    static_cast<double>(sizeof(cugraph::molt_descriptor_t)) * row.num_vertices + used_bytes;
  row.inline_low_degree = cugraph::test::g_inline_low_degree;
  row.partition         = cugraph::test::g_partition;

  // The flag exists to measure this number. A second build with the flag off
  // is the baseline; the difference is the leaves that inlining did not allocate.
  if (cugraph::test::g_inline_low_degree) {
    auto [baseline, ignored] =
      cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
        handle,
        make_vertices(),
        clone(handle, srcs),
        clone(handle, dsts),
        properties,
        renumber,
        false,
        false);
    auto const baseline_view    = baseline.view();
    auto const& baseline_layout = baseline_view.layout();
    double baseline_used        = 0;
    for (uint32_t c = 0; c < cugraph::molt_num_size_classes; ++c) {
      baseline_used += static_cast<double>(baseline_layout.units[c]) * geometry::unit_bytes;
    }
    row.molt_used_bytes_no_inline =
      static_cast<double>(sizeof(cugraph::molt_descriptor_t)) * row.num_vertices + baseline_used;
  }

  // 4. lookup. Half the queries are present edges, half are random pairs that are
  //    mostly absent, because a structure that answers "present" quickly and
  //    "absent" slowly would look good on either half alone.
  size_t const num_queries = std::min<size_t>(4u << 20, static_cast<size_t>(row.num_edges));

  rmm::device_uvector<vertex_t> q_majors(num_queries * 2, handle.get_stream());
  rmm::device_uvector<vertex_t> q_minors(num_queries * 2, handle.get_stream());

  {
    // every stride'th edge of the built CSR, so the sample is in the internal
    // ID space (degree-segmented when renumbering is on) and spans the degree
    // distribution instead of the first num_queries rows
    auto const sampled = thrust::make_transform_iterator(
      thrust::make_counting_iterator(size_t{0}),
      stride_t{static_cast<size_t>(row.num_edges) / num_queries});

    thrust::transform(handle.get_thrust_policy(),
                      sampled,
                      sampled + num_queries,
                      q_majors.begin(),
                      edge_major_t{offsets, row.num_vertices});
    thrust::gather(
      handle.get_thrust_policy(), sampled, sampled + num_queries, indices.data(), q_minors.begin());

    // The absent half asks about the SAME vertices with a random key, rather than
    // about random vertices. Otherwise the hub case measures the wrong thing: all
    // but 64 of its 8 M vertices have degree 1, so a random major would almost
    // always be a one-key row that both structures answer trivially, and half the
    // benchmark would be about the graph's padding.
    thrust::copy(handle.get_thrust_policy(),
                 q_majors.begin(),
                 q_majors.begin() + num_queries,
                 q_majors.begin() + num_queries);

    raft::random::RngState query_rng{7};
    raft::random::uniformInt(handle,
                             query_rng,
                             q_minors.data() + num_queries,
                             num_queries,
                             vertex_t{0},
                             row.num_vertices);
  }

  // THE DEGREE THE QUERIES ACTUALLY ASK ABOUT, which is not the graph's average.
  // The sample above is one query per stride'th EDGE, so a vertex enters it in
  // proportion to its degree and the queried majors are degree-weighted: the
  // mean here is E[d^2]/E[d], not E[d]. That distinction decides how to read the
  // lookup numbers, because a binary search over a row that fits one cache line
  // costs one transaction while MOLT's bucket costs 128 B either way.
  {
    rmm::device_uvector<edge_t> qdeg(num_queries, handle.get_stream());
    auto const off = offsets;
    thrust::transform(handle.get_thrust_policy(),
                      q_majors.begin(),
                      q_majors.begin() + static_cast<ptrdiff_t>(num_queries),
                      qdeg.begin(),
                      [off] __device__(vertex_t v) -> edge_t {
                        return off[v + 1] - off[v];
                      });

    // double, not edge_t: the queries are degree weighted, so this sum is on the
    // order of E[d^2] and overflows a 32-bit accumulator on any real graph.
    auto const total = thrust::transform_reduce(
      handle.get_thrust_policy(),
      qdeg.begin(),
      qdeg.end(),
      [] __device__(edge_t d) -> double { return static_cast<double>(d); },
      0.0,
      thrust::plus<double>{});

    thrust::sort(handle.get_thrust_policy(), qdeg.begin(), qdeg.end());
    edge_t med{}, p90{}, p99{}, mx{};
    raft::update_host(&med, qdeg.data() + num_queries / 2, 1, handle.get_stream());
    raft::update_host(&p90, qdeg.data() + (num_queries * 9) / 10, 1, handle.get_stream());
    raft::update_host(&p99, qdeg.data() + (num_queries * 99) / 100, 1, handle.get_stream());
    raft::update_host(&mx, qdeg.data() + num_queries - 1, 1, handle.get_stream());
    handle.sync_stream();

    std::printf("    qdeg       n %zu  graph avg %.1f  QUERIED mean %.1f  median %lld  p90 %lld"
                "  p99 %lld  max %lld\n",
                num_queries,
                static_cast<double>(row.num_edges) / static_cast<double>(row.num_vertices),
                total / static_cast<double>(num_queries),
                static_cast<long long>(med),
                static_cast<long long>(p90),
                static_cast<long long>(p99),
                static_cast<long long>(mx));

    std::printf("    qdeg hist ");
    edge_t lo = 0;
    for (uint32_t b = 0; b <= 22; ++b) {
      auto const hi = (b == 22) ? std::numeric_limits<edge_t>::max() : static_cast<edge_t>(1) << b;
      auto const n  = thrust::count_if(
        handle.get_thrust_policy(), qdeg.begin(), qdeg.end(), [lo, hi] __device__(edge_t d) {
          return (d > lo) && (d <= hi);
        });
      if (n != 0) {
        std::printf(" <=%lld:%.1f%%",
                    static_cast<long long>(hi == std::numeric_limits<edge_t>::max() ? -1 : hi),
                    100.0 * static_cast<double>(n) / static_cast<double>(num_queries));
      }
      lo = hi;
    }
    std::printf("\n");
  }

  raft::device_span<vertex_t const> const majors_view(q_majors.data(), q_majors.size());
  raft::device_span<vertex_t const> const minors_view(q_minors.data(), q_minors.size());

  rmm::device_uvector<uint8_t> csr_found(q_majors.size(), handle.get_stream());

  auto const csr_lookup_ms = time_ms(handle, [&]() {
    auto const block = 256;
    auto const grid  = (q_majors.size() + block - 1) / block;
    csr_lookup_kernel<<<grid, block, 0, handle.get_stream()>>>(
      offsets,
      indices,
      majors_view,
      minors_view,
      raft::device_span<uint8_t>(csr_found.data(), csr_found.size()));
  });

  // Warp and thread decompositions, timed separately and each checked against
  // CSR. molt_lookup_edges owns the launch geometry, so what is timed here is
  // the library's choice and not the bench's.
  using cugraph::detail::molt_lookup_mode_t;

  rmm::device_uvector<uint8_t> molt_found(0, handle.get_stream());

  auto const lookup_ms = [&](cugraph::molt_device_view_t<vertex_t, edge_t> const& dev,
                             molt_lookup_mode_t mode) {
    return time_ms(handle, [&]() {
      molt_found = cugraph::detail::molt_lookup_edges<vertex_t, edge_t>(
        handle, dev, majors_view, minors_view, mode);
    });
  };

  auto const warp_ms    = lookup_ms(molt_dev, molt_lookup_mode_t::warp_per_query);
  auto const check_warp = clone(handle, molt_found);

  auto const thread_ms = lookup_ms(molt_dev, molt_lookup_mode_t::thread_per_query);

  row.csr_lookup_mqps  = q_majors.size() / csr_lookup_ms / 1e3;
  row.molt_warp_mqps   = q_majors.size() / warp_ms / 1e3;
  row.molt_thread_mqps = q_majors.size() / thread_ms / 1e3;

  // Per query: one worker issues the list in series, so wall time / n is the
  // cost of one lookup, not the cost of saturating the device. A prefix of the
  // same query list, short enough that a serial pass is still a few tens of ms.
  auto const n_serial = std::min<size_t>(1u << 16, q_majors.size());
  raft::device_span<vertex_t const> const serial_majors(q_majors.data(), n_serial);
  raft::device_span<vertex_t const> const serial_minors(q_minors.data(), n_serial);
  rmm::device_uvector<uint8_t> serial_found(n_serial, handle.get_stream());
  auto serial_found_view = raft::device_span<uint8_t>(serial_found.data(), serial_found.size());

  auto const csr_serial_ms = time_ms(handle, [&]() {
    csr_lookup_serial_kernel<<<1, 1, 0, handle.get_stream()>>>(
      offsets, indices, serial_majors, serial_minors, serial_found_view);
  });

  auto const molt_thread_serial_ms = time_ms(handle, [&]() {
    molt_lookup_thread_serial_kernel<<<1, 1, 0, handle.get_stream()>>>(
      molt_dev, serial_majors, serial_minors, serial_found_view);
  });

  auto const molt_warp_serial_ms = time_ms(handle, [&]() {
    molt_lookup_warp_serial_kernel<<<1, raft::warp_size(), 0, handle.get_stream()>>>(
      molt_dev, serial_majors, serial_minors, serial_found_view);
  });

  row.csr_lookup_ns    = csr_serial_ms * 1.0e6 / static_cast<double>(n_serial);
  row.molt_thread_ns   = molt_thread_serial_ms * 1.0e6 / static_cast<double>(n_serial);
  row.molt_warp_ns     = molt_warp_serial_ms * 1.0e6 / static_cast<double>(n_serial);

  // There is no body-run A/B for lookup and there should not be one: lookup
  // ignores the flag, so a second timing would print 1.00x forever. The pair was
  // measured, the body search lost on every graph and both metrics, and the
  // branch is gone (50b). The scan A/B below is the one that still says
  // something.

  auto const disagrees_with_csr = [&](rmm::device_uvector<uint8_t> const& other) {
    return thrust::count_if(
      handle.get_thrust_policy(),
      thrust::make_counting_iterator(size_t{0}),
      thrust::make_counting_iterator(csr_found.size()),
      [csr = raft::device_span<uint8_t const>(csr_found.data(), csr_found.size()),
       oth = raft::device_span<uint8_t const>(other.data(), other.size())] __device__(size_t i) {
        return csr[i] != oth[i];
      });
  };

  auto const disagreements =
    disagrees_with_csr(check_warp) + disagrees_with_csr(molt_found);

  if (disagreements != 0) {
    std::printf("    FAIL: %ld lookup answers differ from CSR's across warp and thread modes\n",
                static_cast<long>(disagreements));
    ++g_failures;
  }

#ifdef MOLT_BENCH_WITH_HORNET
  if (row.hornet_enabled) {
    auto const hd = hornet.graph->device();
    rmm::device_uvector<uint8_t> hornet_found(q_majors.size(), handle.get_stream());
    auto const hornet_lookup_ms = time_ms(handle, [&]() {
      auto const block = 256;
      auto const grid  = (q_majors.size() + block - 1) / block;
      molt_bench_hornet::lookup_kernel<<<grid, block, 0, handle.get_stream()>>>(
        hd,
        majors_view,
        minors_view,
        raft::device_span<uint8_t>(hornet_found.data(), hornet_found.size()));
    });
    row.hornet_lookup_mqps = q_majors.size() / hornet_lookup_ms / 1e3;

    auto const hornet_serial_ms = time_ms(handle, [&]() {
      molt_bench_hornet::lookup_serial_kernel<<<1, 1, 0, handle.get_stream()>>>(
        hd, serial_majors, serial_minors, serial_found_view);
    });
    row.hornet_lookup_ns = hornet_serial_ms * 1.0e6 / static_cast<double>(n_serial);

    auto const hornet_disagreements = disagrees_with_csr(hornet_found);
    if (hornet_disagreements != 0) {
      std::printf("    FAIL: %ld Hornet lookup answers differ from CSR's\n",
                  static_cast<long>(hornet_disagreements));
      ++g_failures;
    }
  }
#endif

  auto const hits = thrust::count(
    handle.get_thrust_policy(), csr_found.begin(), csr_found.end(), uint8_t{1});

  // 5. scan. Both write every neighbour into a buffer of the same size, so the
  //    difference is the traversal and not the output. CSR's addresses are
  //    consecutive and free; MOLT walks the consecutive leaf run.
  rmm::device_uvector<vertex_t> scratch(static_cast<size_t>(row.num_edges), handle.get_stream());

  row.csr_scan_ms = time_ms(handle, [&]() {
    raft::grid_1d_warp_t grid(
      static_cast<size_t>(row.num_vertices), 128, handle.get_device_properties().maxGridSize[0]);
    csr_gather_kernel<<<grid.num_blocks, grid.block_size, 0, handle.get_stream()>>>(
      offsets, indices, raft::device_span<vertex_t>(scratch.data(), scratch.size()));
  });

  auto csr_scan_ref = clone(handle, scratch);

  rmm::device_uvector<edge_t> counts(static_cast<size_t>(row.num_vertices), handle.get_stream());

  raft::device_span<edge_t const> const counts_view(counts.data(), counts.size());

  auto const count_mismatches = [&]() {
    return thrust::count_if(
      handle.get_thrust_policy(),
      thrust::make_counting_iterator(size_t{0}),
      thrust::make_counting_iterator(static_cast<size_t>(row.num_vertices)),
      [off = offsets, cnt = counts_view] __device__(size_t v) {
        return cnt[v] != off[v + 1] - off[v];
      });
  };

  long wrong_counts = 0;

  // Production scan: binned at molt_range_thread_class (2). KERNEL TIME ONLY.
  // Partition is timed separately; it is part of the real extract cost.
  rmm::device_uvector<vertex_t> small(static_cast<size_t>(row.num_vertices), handle.get_stream());
  rmm::device_uvector<vertex_t> large(static_cast<size_t>(row.num_vertices), handle.get_stream());

  size_t num_small = 0, num_large = 0;

  row.partition_ms = time_ms(handle, [&]() {
    auto const ends = thrust::partition_copy(
      handle.get_thrust_policy(),
      thrust::make_counting_iterator(vertex_t{0}),
      thrust::make_counting_iterator(row.num_vertices),
      small.begin(),
      large.begin(),
      cugraph::detail::molt_range_is_small_t<vertex_t, edge_t>{
        molt_dev.descriptors,
        cugraph::detail::molt_range_thread_class,
        molt_dev.inline_low_degree});

    num_small = static_cast<size_t>(thrust::distance(small.begin(), ends.first));
    num_large = static_cast<size_t>(thrust::distance(large.begin(), ends.second));
  });

  // One binned scan, timed, over whichever view it is handed.
  auto const scan_ms = [&](cugraph::molt_device_view_t<vertex_t, edge_t> const& dev) {
    thrust::fill(handle.get_thrust_policy(), scratch.begin(), scratch.end(), vertex_t{-1});

    return time_ms(handle, [&]() {
      auto const keys_out = raft::device_span<vertex_t>(scratch.data(), scratch.size());
      auto const cnt_out  = raft::device_span<edge_t>(counts.data(), counts.size());

      if (num_small > 0) {
        auto const small_grid = raft::grid_1d_thread_t(
          num_small, cugraph::detail::molt_probe_block_size,
          handle.get_device_properties().maxGridSize[0]);
        cugraph::detail::molt_range_thread_bin_kernel<vertex_t, edge_t>
          <<<small_grid.num_blocks, small_grid.block_size, 0, handle.get_stream()>>>(
            dev,
            raft::device_span<vertex_t const>(small.data(), num_small),
            offsets,
            keys_out,
            cnt_out);
      }

      if (num_large > 0) {
        raft::grid_1d_warp_t large_grid(num_large,
                                        cugraph::detail::molt_probe_block_size,
                                        handle.get_device_properties().maxGridSize[0]);
        cugraph::detail::molt_range_warp_bin_kernel<vertex_t, edge_t>
          <<<large_grid.num_blocks, large_grid.block_size, 0, handle.get_stream()>>>(
            dev,
            raft::device_span<vertex_t const>(large.data(), num_large),
            offsets,
            keys_out,
            cnt_out);
      }
    });
  };

  auto const check_scan = [&](char const* what) {
    // A partitioned row comes back in bucket order, so position-by-position
    // against CSR would fail on every key of a correct scan. The comparison
    // becomes per row and order-free: count, sum and xor of the keys. Sorting the
    // output instead would be exact, but it wants a second copy of the edge list
    // and this is 266M keys — and the exact per-row check already exists in
    // MOLT_PROBE_TEST, on graphs small enough to hold both.
    auto const differs =
      cugraph::test::g_partition
        ? thrust::count_if(
            handle.get_thrust_policy(),
            thrust::make_counting_iterator(vertex_t{0}),
            thrust::make_counting_iterator(row.num_vertices),
            [off = offsets,
             a   = raft::device_span<vertex_t const>(csr_scan_ref.data(), csr_scan_ref.size()),
             b   = raft::device_span<vertex_t const>(scratch.data(), scratch.size())] __device__(
              vertex_t v) {
              uint64_t sum_a = 0, sum_b = 0, xor_a = 0, xor_b = 0;
              for (auto i = off[v]; i < off[v + 1]; ++i) {
                auto const ka = static_cast<uint64_t>(a[i]);
                auto const kb = static_cast<uint64_t>(b[i]);
                sum_a += ka;
                sum_b += kb;
                xor_a ^= ka;
                xor_b ^= kb;
              }
              return sum_a != sum_b || xor_a != xor_b;
            })
        : thrust::count_if(
            handle.get_thrust_policy(),
            thrust::make_counting_iterator(size_t{0}),
            thrust::make_counting_iterator(static_cast<size_t>(row.num_edges)),
            [a = raft::device_span<vertex_t const>(csr_scan_ref.data(), csr_scan_ref.size()),
             b = raft::device_span<vertex_t const>(scratch.data(), scratch.size())] __device__(
              size_t i) { return a[i] != b[i]; });

    if (differs != 0) {
      std::printf("    FAIL: MOLT scan (%s) differs from CSR on %ld %s\n",
                  what,
                  static_cast<long>(differs),
                  cugraph::test::g_partition ? "rows" : "keys");
      ++g_failures;
    }

    auto const bad_counts = count_mismatches();
    if (bad_counts != 0) {
      std::printf("    FAIL: %ld vertices scanned (%s) to a different degree than CSR's\n",
                  static_cast<long>(bad_counts),
                  what);
      ++g_failures;

      rmm::device_uvector<vertex_t> bad(static_cast<size_t>(row.num_vertices),
                                        handle.get_stream());
      auto const bad_end = thrust::copy_if(handle.get_thrust_policy(),
                                           thrust::make_counting_iterator(vertex_t{0}),
                                           thrust::make_counting_iterator(row.num_vertices),
                                           bad.begin(),
                                           [off = offsets, cnt = counts_view] __device__(vertex_t v) {
                                             return cnt[v] != off[v + 1] - off[v];
                                           });
      auto const n_bad = static_cast<size_t>(thrust::distance(bad.begin(), bad_end));
      auto const show  = std::min<size_t>(n_bad, 8);

      std::vector<vertex_t> h_bad(show);
      raft::update_host(h_bad.data(), bad.data(), show, handle.get_stream());
      std::vector<edge_t> h_cnt(static_cast<size_t>(row.num_vertices));
      raft::update_host(h_cnt.data(), counts.data(), h_cnt.size(), handle.get_stream());
      std::vector<edge_t> h_off(static_cast<size_t>(row.num_vertices) + 1);
      raft::update_host(h_off.data(), offsets.data(), h_off.size(), handle.get_stream());
      handle.sync_stream();

      for (size_t i = 0; i < show; ++i) {
        auto const v  = h_bad[i];
        auto const d  = h_off[v + 1] - h_off[v];
        auto const nb = cugraph::molt_partition_buckets<vertex_t, edge_t>(
          static_cast<uint64_t>(d));
        std::printf("      v=%d degree=%ld emitted=%ld nb=%u\n",
                    static_cast<int>(v),
                    static_cast<long>(d),
                    static_cast<long>(h_cnt[v]),
                    static_cast<unsigned>(nb));
      }
    }
    wrong_counts += bad_counts;
  };

  row.molt_scan_ms = scan_ms(molt_dev);
  check_scan("binned");

#ifdef MOLT_BENCH_WITH_HORNET
  if (row.hornet_enabled) {
    auto const hd = hornet.graph->device();
    thrust::fill(handle.get_thrust_policy(), scratch.begin(), scratch.end(), vertex_t{-1});
    row.hornet_scan_ms = time_ms(handle, [&]() {
      raft::grid_1d_warp_t grid(
        static_cast<size_t>(row.num_vertices), 128, handle.get_device_properties().maxGridSize[0]);
      molt_bench_hornet::gather_kernel<<<grid.num_blocks, grid.block_size, 0, handle.get_stream()>>>(
        hd, offsets, raft::device_span<vertex_t>(scratch.data(), scratch.size()));
    });

    auto const hornet_scan_differs = thrust::count_if(
      handle.get_thrust_policy(),
      thrust::make_counting_iterator(size_t{0}),
      thrust::make_counting_iterator(static_cast<size_t>(row.num_edges)),
      [a = raft::device_span<vertex_t const>(csr_scan_ref.data(), csr_scan_ref.size()),
       b = raft::device_span<vertex_t const>(scratch.data(), scratch.size())] __device__(size_t i) {
        return a[i] != b[i];
      });
    if (hornet_scan_differs != 0) {
      std::printf("    FAIL: Hornet scan differs from CSR on %ld keys\n",
                  static_cast<long>(hornet_scan_differs));
      ++g_failures;
    }
  }
#endif

  std::printf("  %-16s V %9d  E %10d  avg deg %6.1f  (%.1f%% hit, %ld disagreements)\n",
              name.c_str(),
              row.num_vertices,
              row.num_edges,
              static_cast<double>(row.num_edges) / row.num_vertices,
              100.0 * static_cast<double>(hits) / static_cast<double>(csr_found.size()),
              static_cast<long>(disagreements));

  {
    auto const share = [&](edge_t cap) {
      auto const covered =
        thrust::transform_reduce(handle.get_thrust_policy(),
                                 thrust::make_counting_iterator(vertex_t{0}),
                                 thrust::make_counting_iterator(row.num_vertices),
                                 edges_upto_deg{offsets, cap},
                                 size_t{0},
                                 thrust::plus<size_t>{});
      return 100.0 * static_cast<double>(covered) / static_cast<double>(row.num_edges);
    };
    std::printf("    h1cover    d<=32 %5.1f%%   d<=16 %5.1f%%   d<=8 %5.1f%%\n",
                share(32),
                share(16),
                share(8));
  }

  return row;
}

void print_row(row_t const& r)
{
  auto const mib = 1048576.0;
  // Which MOLT this row is: a layout flag changes every number below it, so a
  // pasted result that does not say so is not a result.
  //
  // EVERY ONE OF THESE DEFAULTS OFF and comes from the command line only, which
  // makes a forgotten flag invisible rather than loud: a run without
  // --partition measures the tree descent and prints numbers that look exactly
  // like the hash path's. Naming all three is the only thing that makes a log
  // self-describing, so add to this line whenever a layout flag is added.
  std::printf("    layout     MOLT inline %s  partition %s  iceberg %s  directory %s  morton %s\n",
              r.inline_low_degree ? "on " : "off",
              r.partition ? "on " : "off",
              cugraph::test::g_iceberg ? "on " : "off",
              cugraph::test::g_directory ? "on " : "off",
              cugraph::test::g_morton ? "on " : "off");
  std::printf("    build      CSR %8.2f ms   MOLT %8.2f ms", r.csr_build_ms, r.molt_build_ms);
  if (r.hornet_enabled) {
    std::printf("   HORNET %8.2f ms   M/C %5.2fx  H/C %6.2fx",
                r.hornet_build_ms,
                r.molt_build_ms / r.csr_build_ms,
                r.hornet_build_ms / r.csr_build_ms);
  } else {
    std::printf("   %6.2fx", r.molt_build_ms / r.csr_build_ms);
  }
  std::printf("\n");

  std::printf("    bytes      CSR %8.1f MiB  MOLT %8.1f MiB    %5.2fx   %.1f B/edge\n",
              r.csr_bytes / mib,
              r.molt_bytes / mib,
              r.molt_bytes / r.csr_bytes,
              r.molt_bytes / r.num_edges);

  std::printf("    used       MOLT %8.1f MiB  %.1f B/edge",
              r.molt_used_bytes / mib,
              r.molt_used_bytes / r.num_edges);
  if (r.inline_low_degree && r.molt_used_bytes_no_inline > 0.0) {
    auto const saved = r.molt_used_bytes_no_inline - r.molt_used_bytes;
    std::printf("  vs no-inline %8.1f MiB  saved %8.1f MiB (%.1f%%)",
                r.molt_used_bytes_no_inline / mib,
                saved / mib,
                100.0 * saved / r.molt_used_bytes_no_inline);
  }
  std::printf("\n");

  if (r.hornet_enabled) {
    std::printf(
      "    bytes      HORNET used %8.1f MiB  reserved %8.1f MiB  slack %5.2fx  "
      "pow2 Σ/E %5.2fx  arrays %zu  cuda %8.1f MiB   M/H used %5.2fx  M/H reserved %5.2fx\n",
      r.hornet_used_bytes / mib,
      r.hornet_reserved_bytes / mib,
      r.hornet_used_bytes > 0.0 ? r.hornet_reserved_bytes / r.hornet_used_bytes : 0.0,
      r.hornet_pow2_slack,
      r.hornet_num_arrays,
      r.hornet_cuda_delta_bytes / mib,
      r.molt_used_bytes / r.hornet_used_bytes,
      r.molt_bytes / r.hornet_reserved_bytes);
  }

  std::printf(
    "    lookup batch   Mq/s   CSR %8.0f   MOLT warp %7.0f (%5.2fx)   MOLT thread %7.0f (%5.2fx)",
    r.csr_lookup_mqps,
    r.molt_warp_mqps,
    r.molt_warp_mqps / r.csr_lookup_mqps,
    r.molt_thread_mqps,
    r.molt_thread_mqps / r.csr_lookup_mqps);
  if (r.hornet_enabled) {
    std::printf("  HORNET %7.0f (%5.2fx vs CSR, %5.2fx vs MOLT thread)",
                r.hornet_lookup_mqps,
                r.hornet_lookup_mqps / r.csr_lookup_mqps,
                r.hornet_lookup_mqps / r.molt_thread_mqps);
  }
  std::printf("\n");

  std::printf(
    "    lookup /query  ns     CSR %8.1f   MOLT warp %7.1f (%5.2fx)   MOLT thread %7.1f (%5.2fx)",
    r.csr_lookup_ns,
    r.molt_warp_ns,
    r.molt_warp_ns / r.csr_lookup_ns,
    r.molt_thread_ns,
    r.molt_thread_ns / r.csr_lookup_ns);
  if (r.hornet_enabled) {
    std::printf("  HORNET %7.1f (%5.2fx vs CSR, %5.2fx vs MOLT thread)",
                r.hornet_lookup_ns,
                r.hornet_lookup_ns / r.csr_lookup_ns,
                r.hornet_lookup_ns / r.molt_thread_ns);
  }
  std::printf("\n");

  auto const molt_best =
    (r.molt_scan_ms > 0.0) ? r.molt_scan_ms : r.csr_scan_ms;
  std::printf("    scan       CSR %8.2f ms   MOLT %8.2f    %5.2fx  (+%.2f part)",
              r.csr_scan_ms,
              r.molt_scan_ms,
              r.molt_scan_ms / r.csr_scan_ms,
              r.partition_ms);
  if (r.hornet_enabled) {
    std::printf("  HORNET %8.2f ms  (%5.2fx vs CSR, %5.2fx vs MOLT best)",
                r.hornet_scan_ms,
                r.hornet_scan_ms / r.csr_scan_ms,
                r.hornet_scan_ms / molt_best);
  }
  std::printf("\n");
}

cugraph::test::Rmat_Usecase rmat(size_t scale, size_t ef = 16)
{
  return cugraph::test::Rmat_Usecase(scale, ef, 0.57, 0.19, 0.19, 0, false, false);
}

}  // namespace

class Tests_MoltBench_Rmat : public ::testing::TestWithParam<cugraph::test::Rmat_Usecase> {
 public:
  void run_current_test(cugraph::test::Rmat_Usecase const& graph_usecase)
  {
    raft::handle_t handle{};
    g_failures                      = 0;
    auto [srcs, dsts, num_vertices] = graph_usecase.construct_edgelist<vertex_t>(handle);
    auto const row =
      run_case(handle, graph_usecase.label(), num_vertices, std::move(srcs), std::move(dsts));
    print_row(row);
    EXPECT_EQ(g_failures, 0) << "MOLT disagreed with CSR";
  }
};

class Tests_MoltBench_Hub : public ::testing::TestWithParam<cugraph::test::Hub_Usecase> {
 public:
  void run_current_test(cugraph::test::Hub_Usecase const& graph_usecase)
  {
    raft::handle_t handle{};
    g_failures                      = 0;
    auto [srcs, dsts, num_vertices] = graph_usecase.construct_edgelist<vertex_t>(handle);
    auto const row =
      run_case(handle, graph_usecase.label(), num_vertices, std::move(srcs), std::move(dsts));
    print_row(row);
    EXPECT_EQ(g_failures, 0) << "MOLT disagreed with CSR";
  }
};

class Tests_MoltBench_Uniform : public ::testing::TestWithParam<cugraph::test::Uniform_Usecase> {
 public:
  void run_current_test(cugraph::test::Uniform_Usecase const& graph_usecase)
  {
    raft::handle_t handle{};
    g_failures                      = 0;
    auto [srcs, dsts, num_vertices] = graph_usecase.construct_edgelist<vertex_t>(handle);
    auto const row =
      run_case(handle, graph_usecase.label(), num_vertices, std::move(srcs), std::move(dsts));
    print_row(row);
    EXPECT_EQ(g_failures, 0) << "MOLT disagreed with CSR";
  }
};

TEST_P(Tests_MoltBench_Rmat, CheckInt32Int32)
{
  run_current_test(cugraph::test::override_Rmat_Usecase_with_cmd_line_arguments(GetParam()));
}

TEST_P(Tests_MoltBench_Hub, CheckInt32Int32) { run_current_test(GetParam()); }

TEST_P(Tests_MoltBench_Uniform, CheckInt32Int32) { run_current_test(GetParam()); }

INSTANTIATE_TEST_SUITE_P(rmat_small_test,
                         Tests_MoltBench_Rmat,
                         ::testing::Values(rmat(16), rmat(18)));

INSTANTIATE_TEST_SUITE_P(rmat_benchmark_test,
                         Tests_MoltBench_Rmat,
                         ::testing::Values(rmat(20),
                                           rmat(22),
                                           rmat(23),
                                           rmat(24),
                                           rmat(25),
                                           rmat(20, 64),
                                           rmat(26),
                                           rmat(27),
                                           rmat(24, 64)));

INSTANTIATE_TEST_SUITE_P(hub_benchmark_test,
                         Tests_MoltBench_Hub,
                         ::testing::Values(cugraph::test::Hub_Usecase(20, 65536, 64),
                                           cugraph::test::Hub_Usecase(20, 4096, 1024),
                                           cugraph::test::Hub_Usecase(23, 512, 131072),
                                           cugraph::test::Hub_Usecase(23, 64, 1000000),
                                           cugraph::test::Hub_Usecase(27, 512, 131072),
                                           cugraph::test::Hub_Usecase(27, 64, 1000000)));

INSTANTIATE_TEST_SUITE_P(uniform_benchmark_test,
                         Tests_MoltBench_Uniform,
                         ::testing::Values(cugraph::test::Uniform_Usecase(24, 16),
                                           cugraph::test::Uniform_Usecase(23, 32),
                                           cugraph::test::Uniform_Usecase(21, 128),
                                           cugraph::test::Uniform_Usecase(19, 512),
                                           cugraph::test::Uniform_Usecase(17, 2048)));

INSTANTIATE_TEST_SUITE_P(just_past_pow2_test,
                         Tests_MoltBench_Uniform,
                         ::testing::Values(cugraph::test::Uniform_Usecase(24, 17),
                                           cugraph::test::Uniform_Usecase(23, 33),
                                           cugraph::test::Uniform_Usecase(21, 129),
                                           cugraph::test::Uniform_Usecase(19, 513)));

CUGRAPH_TEST_PROGRAM_MAIN()
