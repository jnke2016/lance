/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Insert stress and timings. CSR has no insert (implementation_style 0.3), so
 * the baseline is a static MOLT build of the same unique edge list, plus an
 * oracle: the inserted graph's extracted adjacency must equal that list, and
 * lookups must agree with a CSR built from it (renumber off, so the IDs match).
 *
 * Four numbers per graph, and they are different questions:
 *
 *   static build     create_molt_graph_from_edgelist of the unique list
 *   insert           empty graph, then one molt_insert_edges of the unique list
 *   duplicate        the same list again; applied must be 0 (item 13)
 *   Me/s             unique edges / insert wall
 *
 * From-empty dump of a whole graph is a load, not an insert measurement.
 * The stress suite builds a graph first, then inserts new edges. Duplicate of
 * that same batch is the floor (descent + has_key, no write). Cases:
 *
 *   39     slack in a class-0 leaf
 *   34     7→8 promote
 *   45f    31→32 first split to height 2
 *   40     full leaf, sibling has room
 *   41     both siblings full, 2-into-3
 *   45h    rightmost, new keys exceed every key in it
 *   stream several 39 launches vs one launch of the same keys
 */

#include "structure/detail/molt_probe.cuh"
#include "structure/detail/structure_utils.cuh"
#include "utilities/base_fixture.hpp"

#include <cugraph/graph.hpp>
#include <cugraph/graph_functions.hpp>
#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_graph_functions.hpp>

#include <gtest/gtest.h>

#include <raft/core/handle.hpp>
#include <raft/random/rng.cuh>
#include <raft/random/rng_state.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/distance.h>
#include <thrust/equal.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/set_operations.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_scan.h>
#include <thrust/unique.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

using vertex_t = int32_t;
using edge_t   = int32_t;

int g_failures = 0;

void check(bool condition, std::string const& what)
{
  if (!condition) {
    std::printf("    FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

template <typename T>
rmm::device_uvector<T> clone(raft::handle_t const& handle, rmm::device_uvector<T> const& src)
{
  rmm::device_uvector<T> out(src.size(), handle.get_stream());
  thrust::copy(handle.get_thrust_policy(), src.begin(), src.end(), out.begin());
  return out;
}

rmm::device_uvector<vertex_t> make_vertices(raft::handle_t const& handle, vertex_t n)
{
  rmm::device_uvector<vertex_t> vertices(static_cast<size_t>(n), handle.get_stream());
  thrust::sequence(handle.get_thrust_policy(), vertices.begin(), vertices.end(), vertex_t{0});
  return vertices;
}

void unique_edgelist(raft::handle_t const& handle,
                     rmm::device_uvector<vertex_t>& srcs,
                     rmm::device_uvector<vertex_t>& dsts)
{
  auto pairs = thrust::make_zip_iterator(srcs.begin(), dsts.begin());
  thrust::sort(handle.get_thrust_policy(), pairs, pairs + srcs.size());
  auto const last = thrust::unique(handle.get_thrust_policy(), pairs, pairs + srcs.size());
  auto const kept = static_cast<size_t>(thrust::distance(pairs, last));
  srcs.resize(kept, handle.get_stream());
  dsts.resize(kept, handle.get_stream());
}

cugraph::molt_graph_t<vertex_t, edge_t, false, false> make_empty_molt(raft::handle_t const& handle,
                                                                      vertex_t n)
{
  rmm::device_uvector<vertex_t> srcs(0, handle.get_stream());
  rmm::device_uvector<vertex_t> dsts(0, handle.get_stream());
  auto [graph, map] = cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
    handle,
    std::make_optional(make_vertices(handle, n)),
    std::move(srcs),
    std::move(dsts),
    cugraph::graph_properties_t{false, false},
    false,
    false,
    cugraph::test::g_inline_low_degree,
    cugraph::test::g_partition,
    cugraph::test::g_iceberg,
    cugraph::test::g_sector);
  (void)map;
  graph.set_has_directory(cugraph::test::g_directory);
  graph.set_has_morton(cugraph::test::g_morton);
  return std::move(graph);
}

struct vertex_degree_t {
  raft::device_span<edge_t const> offsets;

  __device__ edge_t operator()(vertex_t v) const { return offsets[v + 1] - offsets[v]; }
};

struct locator_height_t {
  __device__ uint32_t operator()(cugraph::molt_descriptor_t d) const
  {
    return cugraph::molt_height(d.locator);
  }
};

// 0 for a vertex the partition declined, else the levels it now holds. Under
// --partition the level count is what the insert actually costs: a batch that
// fits in level 0's slack never allocates, and one that does not pays a level.
struct partition_levels_t {
  __device__ uint32_t operator()(cugraph::molt_descriptor_t d) const
  {
    auto const h = cugraph::molt_height(d.locator);
    return cugraph::molt_is_partitioned(h) ? cugraph::molt_partition_levels(h) : 0u;
  }
};

/// Resident bytes, the same accounting MOLT_BENCH uses, plus the growth record —
/// which MOLT_BENCH never sees, because it exists only after a mutation. Reserved
/// counts the pool's chunks, used counts the units actually handed out; the
/// descriptors and the growth arrays are exact either way.
struct molt_footprint_t {
  double reserved{};
  double used{};
  double growth_rows{};
};

template <typename graph_t>
molt_footprint_t molt_footprint(graph_t& graph, size_t num_vertices)
{
  using geometry = cugraph::molt_geometry_t<vertex_t, edge_t>;

  auto const view    = graph.view();
  auto const& layout = view.layout();
  molt_footprint_t f{};
  for (uint32_t c = 0; c < cugraph::molt_num_size_classes; ++c) {
    f.reserved += static_cast<double>(layout.chunks[c]) * geometry::chunk_bytes;
    f.used += static_cast<double>(layout.units[c]) * geometry::unit_bytes;
  }

  f.growth_rows  = static_cast<double>(graph.growth_rows().size()) * sizeof(cugraph::molt_level_t);

  auto const dir = static_cast<double>(graph.overflow_words().size()) * sizeof(cugraph::molt_overflow_word_t);

  auto const fixed = static_cast<double>(sizeof(cugraph::molt_descriptor_t)) * num_vertices +
                     f.growth_rows + dir;
  f.reserved += fixed;
  f.used += fixed;
  return f;
}

struct bytes_ne_t {
  raft::device_span<uint8_t const> a;
  raft::device_span<uint8_t const> b;

  __device__ bool operator()(size_t i) const { return a[i] != b[i]; }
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

void verify_inserted(raft::handle_t const& handle,
                     cugraph::molt_graph_t<vertex_t, edge_t, false, false> const& graph,
                     rmm::device_uvector<vertex_t> const& srcs,
                     rmm::device_uvector<vertex_t> const& dsts,
                     std::string const& label)
{
  check(graph.number_of_edges() == static_cast<edge_t>(srcs.size()),
        label + ": carried edge count equals the unique list");

  auto [off, keys] =
    cugraph::detail::molt_extract_adjacency<vertex_t, edge_t>(handle, graph.view().device_view());

  check(keys.size() == srcs.size(), label + ": extract length equals the unique list");

  auto const n_verts = static_cast<vertex_t>(off.size() - 1);
  rmm::device_uvector<vertex_t> majors(keys.size(), handle.get_stream());
  thrust::transform(
    handle.get_thrust_policy(),
    thrust::make_counting_iterator(size_t{0}),
    thrust::make_counting_iterator(keys.size()),
    majors.begin(),
    edge_major_t{raft::device_span<edge_t const>(off.data(), off.size()), n_verts});

  auto got = thrust::make_zip_iterator(majors.begin(), keys.begin());
  thrust::sort(handle.get_thrust_policy(), got, got + static_cast<ptrdiff_t>(keys.size()));

  auto const want = thrust::make_zip_iterator(srcs.begin(), dsts.begin());
  auto const same = thrust::equal(
    handle.get_thrust_policy(), got, got + static_cast<ptrdiff_t>(keys.size()), want);
  check(same, label + ": extracted (src,dst) equals the unique list");

  auto const& loc = graph.descriptors();
  auto const max_h = thrust::transform_reduce(
    handle.get_thrust_policy(),
    loc.begin(),
    loc.end(),
    locator_height_t{},
    uint32_t{0},
    thrust::maximum<uint32_t>());
  (void)max_h;
}

__global__ void csr_lookup_kernel(raft::device_span<edge_t const> offsets,
                                  raft::device_span<vertex_t const> indices,
                                  raft::device_span<vertex_t const> majors,
                                  raft::device_span<vertex_t const> minors,
                                  raft::device_span<uint8_t> found)
{
  auto const tid = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  if (tid >= majors.size()) { return; }
  auto const major = majors[tid];
  auto const key   = minors[tid];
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
  found[tid] = (first < end && indices[first] == key) ? uint8_t{1} : uint8_t{0};
}

void verify_lookups_vs_csr(raft::handle_t const& handle,
                           cugraph::molt_graph_t<vertex_t, edge_t, false, false> const& molt,
                           raft::device_span<edge_t const> offsets,
                           raft::device_span<vertex_t const> indices,
                           rmm::device_uvector<vertex_t> const& srcs,
                           rmm::device_uvector<vertex_t> const& dsts,
                           vertex_t num_vertices,
                           std::string const& label)
{
  auto const n_present = std::min<size_t>(srcs.size(), size_t{1} << 20);
  auto const n_query   = n_present * 2;

  rmm::device_uvector<vertex_t> q_maj(n_query, handle.get_stream());
  rmm::device_uvector<vertex_t> q_min(n_query, handle.get_stream());

  thrust::copy(handle.get_thrust_policy(), srcs.begin(), srcs.begin() + n_present, q_maj.begin());
  thrust::copy(handle.get_thrust_policy(), dsts.begin(), dsts.begin() + n_present, q_min.begin());
  thrust::copy(
    handle.get_thrust_policy(), q_maj.begin(), q_maj.begin() + n_present, q_maj.begin() + n_present);

  raft::random::RngState rng{11};
  raft::random::uniformInt(handle,
                           rng,
                           q_min.data() + n_present,
                           n_present,
                           vertex_t{0},
                           num_vertices);

  rmm::device_uvector<uint8_t> csr_found(n_query, handle.get_stream());
  auto const block = 256;
  auto const grid  = static_cast<int>((n_query + block - 1) / block);
  csr_lookup_kernel<<<grid, block, 0, handle.get_stream()>>>(
    offsets,
    indices,
    raft::device_span<vertex_t const>(q_maj.data(), q_maj.size()),
    raft::device_span<vertex_t const>(q_min.data(), q_min.size()),
    raft::device_span<uint8_t>(csr_found.data(), csr_found.size()));

  auto molt_found = cugraph::detail::molt_lookup_edges<vertex_t, edge_t>(
    handle,
    molt.view().device_view(),
    raft::device_span<vertex_t const>(q_maj.data(), q_maj.size()),
    raft::device_span<vertex_t const>(q_min.data(), q_min.size()),
    cugraph::detail::molt_lookup_mode_t::thread_per_query);

  auto const disagreements = thrust::count_if(
    handle.get_thrust_policy(),
    thrust::make_counting_iterator(size_t{0}),
    thrust::make_counting_iterator(n_query),
    bytes_ne_t{raft::device_span<uint8_t const>(csr_found.data(), csr_found.size()),
               raft::device_span<uint8_t const>(molt_found.data(), molt_found.size())});

  check(disagreements == 0, label + ": lookup agrees with CSR");

  auto const present_hits = thrust::count(
    handle.get_thrust_policy(), csr_found.begin(), csr_found.begin() + n_present, uint8_t{1});
  check(present_hits == static_cast<edge_t>(n_present),
        label + ": every sampled unique edge is present");
}

struct row_t {
  std::string name{};
  vertex_t num_vertices{};
  edge_t num_edges{};
  edge_t max_degree{};
  uint32_t max_height{};

  double build_ms{};
  double insert_ms{};
  double duplicate_ms{};
  edge_t applied{};
  edge_t duplicate_applied{};
};

void print_row(row_t const& row)
{
  auto const mes = (row.insert_ms <= 0.0)
                     ? 0.0
                     : static_cast<double>(row.num_edges) / row.insert_ms / 1.0e3;
  auto const vs_build = (row.build_ms <= 0.0) ? 0.0 : row.insert_ms / row.build_ms;

  std::printf("  %-20s V %9d  E %10d  maxdeg %7d  height %u\n",
              row.name.c_str(),
              row.num_vertices,
              row.num_edges,
              row.max_degree,
              row.max_height);
  std::printf("    static build  %8.2f ms\n", row.build_ms);
  std::printf("    insert        %8.2f ms   %7.1f Me/s   applied %d   %5.2fx vs build\n",
              row.insert_ms,
              mes,
              row.applied,
              vs_build);
  std::printf("    duplicate     %8.2f ms   applied %d\n",
              row.duplicate_ms,
              row.duplicate_applied);
}

row_t run_stream_case(raft::handle_t const& handle,
                      std::string const& name,
                      vertex_t num_vertices,
                      rmm::device_uvector<vertex_t>&& srcs_in,
                      rmm::device_uvector<vertex_t>&& dsts_in)
{
  row_t row{};
  row.name          = name;
  row.num_vertices  = num_vertices;

  auto srcs = std::move(srcs_in);
  auto dsts = std::move(dsts_in);
  unique_edgelist(handle, srcs, dsts);
  row.num_edges = static_cast<edge_t>(srcs.size());

  auto const properties = cugraph::graph_properties_t{false, false};

  {
    auto s = clone(handle, srcs);
    auto d = clone(handle, dsts);
    auto v = make_vertices(handle, num_vertices);
    handle.sync_stream();
    auto const start = std::chrono::steady_clock::now();
    auto [g, map]    = cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
      handle,
      std::make_optional(std::move(v)),
      std::move(s),
      std::move(d),
      properties,
      false,
      false,
      cugraph::test::g_inline_low_degree,
      cugraph::test::g_partition,
      cugraph::test::g_iceberg,
    cugraph::test::g_sector);
    handle.sync_stream();
    auto const stop = std::chrono::steady_clock::now();
    row.build_ms    = std::chrono::duration<double, std::milli>(stop - start).count();
    (void)g;
    (void)map;
  }

  auto [csr, ignored, csr_map] = cugraph::create_graph_from_edgelist<vertex_t, edge_t, false, false>(
    handle,
    std::make_optional(make_vertices(handle, num_vertices)),
    clone(handle, srcs),
    clone(handle, dsts),
    {},
    properties,
    false);
  (void)ignored;
  (void)csr_map;
  auto const csr_part = csr.view().local_edge_partition_view();

  auto graph = make_empty_molt(handle, num_vertices);

  auto const t0 = std::chrono::steady_clock::now();
  row.applied   = cugraph::molt_insert_edges(
    handle,
    graph,
    raft::device_span<vertex_t const>(srcs.data(), srcs.size()),
    raft::device_span<vertex_t const>(dsts.data(), dsts.size()),
    false,
    true,
    true);
  handle.sync_stream();
  auto const t1 = std::chrono::steady_clock::now();
  row.insert_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  auto const t2         = std::chrono::steady_clock::now();
  row.duplicate_applied = cugraph::molt_insert_edges(
    handle,
    graph,
    raft::device_span<vertex_t const>(srcs.data(), srcs.size()),
    raft::device_span<vertex_t const>(dsts.data(), dsts.size()),
    false,
    true,
    true);
  handle.sync_stream();
  auto const t3    = std::chrono::steady_clock::now();
  row.duplicate_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

  auto const in_off = cugraph::detail::compute_sparse_offsets<edge_t>(
    handle, srcs.begin(), srcs.end(), vertex_t{0}, num_vertices, true);
  row.max_degree = thrust::transform_reduce(
    handle.get_thrust_policy(),
    thrust::make_counting_iterator(vertex_t{0}),
    thrust::make_counting_iterator(num_vertices),
    vertex_degree_t{raft::device_span<edge_t const>(in_off.data(), in_off.size())},
    edge_t{0},
    thrust::maximum<edge_t>());

  row.max_height = thrust::transform_reduce(
    handle.get_thrust_policy(),
    graph.descriptors().begin(),
    graph.descriptors().end(),
    locator_height_t{},
    uint32_t{0},
    thrust::maximum<uint32_t>());

  check(row.applied == row.num_edges, name + ": applied equals unique");
  check(row.duplicate_applied == 0, name + ": re-insert applies nothing");

  print_row(row);

  verify_inserted(handle, graph, srcs, dsts, name);
  verify_lookups_vs_csr(handle,
                        graph,
                        csr_part.offsets(),
                        csr_part.indices(),
                        srcs,
                        dsts,
                        num_vertices,
                        name);

  return row;
}

void run_insert_on_existing(raft::handle_t const& handle, size_t scale, size_t edge_factor)
{
  auto const base_uc =
    cugraph::test::Rmat_Usecase(scale, edge_factor, 0.57, 0.19, 0.19, 0, false, false);
  auto const add_uc =
    cugraph::test::Rmat_Usecase(scale, edge_factor, 0.57, 0.19, 0.19, 1, false, false);

  auto [base_s, base_d, num_vertices] = base_uc.construct_edgelist<vertex_t>(handle);
  unique_edgelist(handle, base_s, base_d);
  auto const n_base = static_cast<edge_t>(base_s.size());

  auto [add_s, add_d, ignored_n] = add_uc.construct_edgelist<vertex_t>(handle);
  (void)ignored_n;
  unique_edgelist(handle, add_s, add_d);
  auto const n_add_raw = static_cast<edge_t>(add_s.size());

  rmm::device_uvector<vertex_t> new_s(add_s.size(), handle.get_stream());
  rmm::device_uvector<vertex_t> new_d(add_d.size(), handle.get_stream());
  auto const base_zip = thrust::make_zip_iterator(base_s.begin(), base_d.begin());
  auto const add_zip  = thrust::make_zip_iterator(add_s.begin(), add_d.begin());
  auto const new_zip  = thrust::make_zip_iterator(new_s.begin(), new_d.begin());
  auto const new_end  = thrust::set_difference(
    handle.get_thrust_policy(),
    add_zip,
    add_zip + add_s.size(),
    base_zip,
    base_zip + base_s.size(),
    new_zip);
  auto const n_new = static_cast<edge_t>(thrust::distance(new_zip, new_end));
  new_s.resize(static_cast<size_t>(n_new), handle.get_stream());
  new_d.resize(static_cast<size_t>(n_new), handle.get_stream());
  add_s.resize(0, handle.get_stream());
  add_d.resize(0, handle.get_stream());

  auto const new_off = cugraph::detail::compute_sparse_offsets<edge_t>(
    handle, new_s.begin(), new_s.end(), vertex_t{0}, num_vertices, true);
  auto const new_maxdeg = thrust::transform_reduce(
    handle.get_thrust_policy(),
    thrust::make_counting_iterator(vertex_t{0}),
    thrust::make_counting_iterator(num_vertices),
    vertex_degree_t{raft::device_span<edge_t const>(new_off.data(), new_off.size())},
    edge_t{0},
    thrust::maximum<edge_t>());
  auto const n_new_src = thrust::count_if(
    handle.get_thrust_policy(),
    thrust::make_counting_iterator(vertex_t{0}),
    thrust::make_counting_iterator(num_vertices),
    [first = new_off.data()] __device__(vertex_t v) { return first[v + 1] > first[v]; });
  auto count_new_deg = [&](edge_t lo, edge_t hi) {
    return thrust::count_if(
      handle.get_thrust_policy(),
      thrust::make_counting_iterator(vertex_t{0}),
      thrust::make_counting_iterator(num_vertices),
      [first = new_off.data(), lo, hi] __device__(vertex_t v) {
        auto const d = first[v + 1] - first[v];
        return d >= lo && d < hi;
      });
  };
  auto const n_deg1      = count_new_deg(1, 2);
  auto const n_deg2_31   = count_new_deg(2, 32);
  auto const n_deg32_255 = count_new_deg(32, 256);
  auto const n_deg256    = count_new_deg(256, std::numeric_limits<edge_t>::max());

  auto [graph, map] = cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
    handle,
    std::make_optional(make_vertices(handle, num_vertices)),
    clone(handle, base_s),
    clone(handle, base_d),
    cugraph::graph_properties_t{false, false},
    false,
    false,
    cugraph::test::g_inline_low_degree,
    cugraph::test::g_partition,
    cugraph::test::g_iceberg,
    cugraph::test::g_sector);
  (void)map;
  graph.set_has_directory(cugraph::test::g_directory);
  graph.set_has_morton(cugraph::test::g_morton);

  auto const before = molt_footprint(graph, num_vertices);

  handle.sync_stream();
  auto const t0      = std::chrono::steady_clock::now();
  auto const applied = cugraph::molt_insert_edges(
    handle,
    graph,
    raft::device_span<vertex_t const>(new_s.data(), new_s.size()),
    raft::device_span<vertex_t const>(new_d.data(), new_d.size()),
    false,
    true,
    true);
  handle.sync_stream();
  auto const t1        = std::chrono::steady_clock::now();
  auto const insert_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  auto const t2     = std::chrono::steady_clock::now();
  auto const dup_ap = cugraph::molt_insert_edges(
    handle,
    graph,
    raft::device_span<vertex_t const>(new_s.data(), new_s.size()),
    raft::device_span<vertex_t const>(new_d.data(), new_d.size()),
    false,
    true,
    true);
  handle.sync_stream();
  auto const t3     = std::chrono::steady_clock::now();
  auto const dup_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

  auto const mes = (insert_ms <= 0.0) ? 0.0 : static_cast<double>(n_new) / insert_ms / 1.0e3;

  std::printf(
    "  insert-on-existing %s\n"
    "    base graph       E %d\n"
    "    second R-MAT     E %d unique (seed 1)\n"
    "    actually new     E %d  sources %d  maxdeg %d\n"
    "    new-deg buckets  1: %d   2-31: %d   32-255: %d   256+: %d   mean/src %.1f\n"
    "    insert           %8.2f ms   %7.1f Me/s   applied %d\n"
    "    duplicate        %8.2f ms   applied %d\n",
    base_uc.label().c_str(),
    n_base,
    n_add_raw,
    n_new,
    static_cast<int>(n_new_src),
    new_maxdeg,
    static_cast<int>(n_deg1),
    static_cast<int>(n_deg2_31),
    static_cast<int>(n_deg32_255),
    static_cast<int>(n_deg256),
    n_new_src == 0 ? 0.0 : static_cast<double>(n_new) / static_cast<double>(n_new_src),
    insert_ms,
    mes,
    applied,
    dup_ms,
    dup_ap);

  if (cugraph::test::g_partition) {
    auto const levels = thrust::transform_reduce(handle.get_thrust_policy(),
                                                 graph.descriptors().begin(),
                                                 graph.descriptors().end(),
                                                 partition_levels_t{},
                                                 uint32_t{0},
                                                 thrust::maximum<uint32_t>());
    auto count_levels = [&](uint32_t lo) {
      return thrust::count_if(handle.get_thrust_policy(),
                              graph.descriptors().begin(),
                              graph.descriptors().end(),
                              [lo] __device__(cugraph::molt_descriptor_t d) {
                                return partition_levels_t{}(d) >= lo;
                              });
    };
    std::printf("    partitioned      V %d  deepest %u level(s)  grew a level %d\n",
                static_cast<int>(count_levels(1)),
                levels,
                static_cast<int>(count_levels(2)));
  }

  // The footprint the insert cost, split so the growth record is visible on its
  // own: it is the only term that did not exist at build, and it is the one the
  // level design trades against. Both passes are included, but the duplicate pass
  // applied nothing, so any change here is the first pass alone.
  {
    auto const after      = molt_footprint(graph, num_vertices);
    auto constexpr mib    = 1024.0 * 1024.0;
    auto const total_edge = static_cast<double>(n_base) + static_cast<double>(n_new);

    std::printf(
      "    bytes before     reserved %8.1f MiB  used %8.1f MiB  %.1f B/edge\n"
      "    bytes after      reserved %8.1f MiB  used %8.1f MiB  %.1f B/edge   grew %8.1f MiB\n"
      "    growth record    index    %8.1f MiB  rows %8.1f MiB  total %.1f MiB (%.1f%% of "
      "reserved)\n",
      before.reserved / mib,
      before.used / mib,
      before.used / static_cast<double>(n_base),
      after.reserved / mib,
      after.used / mib,
      after.used / total_edge,
      (after.reserved - before.reserved) / mib,
      after.growth_rows / mib,
      after.growth_rows / mib,
      100.0 * after.growth_rows / after.reserved);
  }
  std::fflush(stdout);

  check(applied == n_new, "on-existing: applied equals new edges");
  check(dup_ap == 0, "on-existing: re-insert applies nothing");

  rmm::device_uvector<vertex_t> all_s(static_cast<size_t>(n_base) + static_cast<size_t>(n_new),
                                      handle.get_stream());
  rmm::device_uvector<vertex_t> all_d(all_s.size(), handle.get_stream());
  thrust::copy(handle.get_thrust_policy(), base_s.begin(), base_s.end(), all_s.begin());
  thrust::copy(handle.get_thrust_policy(), base_d.begin(), base_d.end(), all_d.begin());
  thrust::copy(
    handle.get_thrust_policy(), new_s.begin(), new_s.end(), all_s.begin() + n_base);
  thrust::copy(
    handle.get_thrust_policy(), new_d.begin(), new_d.end(), all_d.begin() + n_base);
  unique_edgelist(handle, all_s, all_d);
  auto const [ex_off, ex_keys] =
    cugraph::detail::molt_extract_adjacency<vertex_t, edge_t>(handle, graph.view().device_view());
  std::printf(
    "    after both passes  number_of_edges %d  extract %zu  union unique %zu\n",
    graph.number_of_edges(),
    ex_keys.size(),
    all_s.size());
  std::fflush(stdout);
  (void)ex_off;
  verify_inserted(handle, graph, all_s, all_d, "on-existing " + base_uc.label());
}

struct owner_t {
  edge_t degree{};
  vertex_t num_vertices{};

  __device__ vertex_t operator()(size_t i) const { return static_cast<vertex_t>(i / degree); }
};

struct dest_base_t {
  edge_t degree{};
  vertex_t base{};

  __device__ vertex_t operator()(size_t i) const
  {
    return base + static_cast<vertex_t>(static_cast<edge_t>(i) % degree);
  }
};

void make_rows(raft::handle_t const& handle,
               vertex_t n,
               edge_t degree,
               vertex_t dest_base,
               rmm::device_uvector<vertex_t>& srcs,
               rmm::device_uvector<vertex_t>& dsts)
{
  auto const ne = static_cast<size_t>(n) * static_cast<size_t>(degree);
  srcs.resize(ne, handle.get_stream());
  dsts.resize(ne, handle.get_stream());
  thrust::transform(handle.get_thrust_policy(),
                    thrust::make_counting_iterator(size_t{0}),
                    thrust::make_counting_iterator(ne),
                    srcs.begin(),
                    owner_t{degree, n});
  thrust::transform(handle.get_thrust_policy(),
                    thrust::make_counting_iterator(size_t{0}),
                    thrust::make_counting_iterator(ne),
                    dsts.begin(),
                    dest_base_t{degree, dest_base});
}

struct two_run_dst_t {
  edge_t n0{};
  edge_t n1{};
  vertex_t b0{};
  vertex_t b1{};

  __device__ vertex_t operator()(size_t i) const
  {
    auto const deg = n0 + n1;
    auto const k   = static_cast<edge_t>(i) % deg;
    return (k < n0) ? (b0 + static_cast<vertex_t>(k))
                    : (b1 + static_cast<vertex_t>(k - n0));
  }
};

void make_two_runs(raft::handle_t const& handle,
                   vertex_t n,
                   edge_t n0,
                   vertex_t b0,
                   edge_t n1,
                   vertex_t b1,
                   rmm::device_uvector<vertex_t>& srcs,
                   rmm::device_uvector<vertex_t>& dsts)
{
  auto const degree = n0 + n1;
  auto const ne     = static_cast<size_t>(n) * static_cast<size_t>(degree);
  srcs.resize(ne, handle.get_stream());
  dsts.resize(ne, handle.get_stream());
  thrust::transform(handle.get_thrust_policy(),
                    thrust::make_counting_iterator(size_t{0}),
                    thrust::make_counting_iterator(ne),
                    srcs.begin(),
                    owner_t{degree, n});
  thrust::transform(handle.get_thrust_policy(),
                    thrust::make_counting_iterator(size_t{0}),
                    thrust::make_counting_iterator(ne),
                    dsts.begin(),
                    two_run_dst_t{n0, n1, b0, b1});
}

void warmup(raft::handle_t const& handle)
{
  auto graph = make_empty_molt(handle, vertex_t{1 << 12});
  rmm::device_uvector<vertex_t> srcs(0, handle.get_stream());
  rmm::device_uvector<vertex_t> dsts(0, handle.get_stream());
  make_rows(handle, vertex_t{1 << 12}, edge_t{4}, vertex_t{0}, srcs, dsts);
  (void)cugraph::molt_insert_edges(
    handle,
    graph,
    raft::device_span<vertex_t const>(srcs.data(), srcs.size()),
    raft::device_span<vertex_t const>(dsts.data(), dsts.size()),
    false,
    true,
    true);
  handle.sync_stream();
}

void print_stress(std::string const& name,
                  vertex_t n,
                  edge_t want,
                  double insert_ms,
                  double dup_ms,
                  edge_t applied)
{
  auto const ins = (insert_ms <= 0.0) ? 0.0 : static_cast<double>(want) / insert_ms / 1.0e3;
  auto const dup = (dup_ms <= 0.0) ? 0.0 : static_cast<double>(want) / dup_ms / 1.0e3;
  auto const mut = insert_ms - dup_ms;
  auto const mut_mes =
    (mut <= 0.0) ? 0.0 : static_cast<double>(want) / mut / 1.0e3;
  std::printf(
    "  %-16s V %7d  E %8d  insert %7.2f ms %6.1f Me/s  dup %6.2f ms %6.1f Me/s  over-floor %6.2f ms %6.1f Me/s  applied %d\n",
    name.c_str(),
    n,
    want,
    insert_ms,
    ins,
    dup_ms,
    dup,
    mut,
    mut_mes,
    applied);
}

void run_insert_on(raft::handle_t const& handle,
                   std::string const& name,
                   vertex_t n,
                   rmm::device_uvector<vertex_t>& built_s,
                   rmm::device_uvector<vertex_t>& built_d,
                   rmm::device_uvector<vertex_t> const& ins_s,
                   rmm::device_uvector<vertex_t> const& ins_d)
{
  auto const want    = static_cast<edge_t>(ins_s.size());
  auto const built_n = built_s.size();

  rmm::device_uvector<vertex_t> all_s(built_n + ins_s.size(), handle.get_stream());
  rmm::device_uvector<vertex_t> all_d(built_n + ins_d.size(), handle.get_stream());
  thrust::copy(handle.get_thrust_policy(), built_s.begin(), built_s.end(), all_s.begin());
  thrust::copy(handle.get_thrust_policy(), built_d.begin(), built_d.end(), all_d.begin());
  thrust::copy(handle.get_thrust_policy(), ins_s.begin(), ins_s.end(), all_s.begin() + built_n);
  thrust::copy(handle.get_thrust_policy(), ins_d.begin(), ins_d.end(), all_d.begin() + built_n);
  unique_edgelist(handle, all_s, all_d);

  auto [graph, map] = cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
    handle,
    std::make_optional(make_vertices(handle, n)),
    std::move(built_s),
    std::move(built_d),
    cugraph::graph_properties_t{false, false},
    false,
    false,
    cugraph::test::g_inline_low_degree,
    cugraph::test::g_partition,
    cugraph::test::g_iceberg,
    cugraph::test::g_sector);
  (void)map;
  graph.set_has_directory(cugraph::test::g_directory);
  graph.set_has_morton(cugraph::test::g_morton);

  handle.sync_stream();
  auto const t0      = std::chrono::steady_clock::now();
  auto const applied = cugraph::molt_insert_edges(
    handle,
    graph,
    raft::device_span<vertex_t const>(ins_s.data(), ins_s.size()),
    raft::device_span<vertex_t const>(ins_d.data(), ins_d.size()),
    false,
    true,
    true);
  handle.sync_stream();
  auto const t1        = std::chrono::steady_clock::now();
  auto const insert_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  auto const t2     = std::chrono::steady_clock::now();
  auto const dup_ap = cugraph::molt_insert_edges(
    handle,
    graph,
    raft::device_span<vertex_t const>(ins_s.data(), ins_s.size()),
    raft::device_span<vertex_t const>(ins_d.data(), ins_d.size()),
    false,
    true,
    true);
  handle.sync_stream();
  auto const t3     = std::chrono::steady_clock::now();
  auto const dup_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

  check(applied == want, name + ": applied equals unique");
  check(dup_ap == 0, name + ": duplicate applies nothing");
  verify_inserted(handle, graph, all_s, all_d, name);
  print_stress(name, n, want, insert_ms, dup_ms, applied);
}

void run_rows(raft::handle_t const& handle,
              std::string const& name,
              vertex_t n,
              edge_t built_degree,
              vertex_t built_base,
              edge_t insert_degree,
              vertex_t insert_base)
{
  rmm::device_uvector<vertex_t> bsrc(0, handle.get_stream());
  rmm::device_uvector<vertex_t> bdst(0, handle.get_stream());
  rmm::device_uvector<vertex_t> isrc(0, handle.get_stream());
  rmm::device_uvector<vertex_t> idst(0, handle.get_stream());
  make_rows(handle, n, built_degree, built_base, bsrc, bdst);
  make_rows(handle, n, insert_degree, insert_base, isrc, idst);
  run_insert_on(handle, name, n, bsrc, bdst, isrc, idst);
}

void run_two_then_one(raft::handle_t const& handle,
                      std::string const& name,
                      vertex_t n,
                      edge_t n0,
                      vertex_t b0,
                      edge_t n1,
                      vertex_t b1,
                      edge_t insert_degree,
                      vertex_t insert_base)
{
  rmm::device_uvector<vertex_t> bsrc(0, handle.get_stream());
  rmm::device_uvector<vertex_t> bdst(0, handle.get_stream());
  rmm::device_uvector<vertex_t> isrc(0, handle.get_stream());
  rmm::device_uvector<vertex_t> idst(0, handle.get_stream());
  make_two_runs(handle, n, n0, b0, n1, b1, bsrc, bdst);
  make_rows(handle, n, insert_degree, insert_base, isrc, idst);
  run_insert_on(handle, name, n, bsrc, bdst, isrc, idst);
}

void run_stream_39(raft::handle_t const& handle, vertex_t n, int launches)
{
  rmm::device_uvector<vertex_t> bsrc(0, handle.get_stream());
  rmm::device_uvector<vertex_t> bdst(0, handle.get_stream());
  make_rows(handle, n, edge_t{3}, vertex_t{0}, bsrc, bdst);
  auto [graph, map] = cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
    handle,
    std::make_optional(make_vertices(handle, n)),
    std::move(bsrc),
    std::move(bdst),
    cugraph::graph_properties_t{false, false},
    false,
    false,
    cugraph::test::g_inline_low_degree,
    cugraph::test::g_partition,
    cugraph::test::g_iceberg,
    cugraph::test::g_sector);
  (void)map;
  graph.set_has_directory(cugraph::test::g_directory);
  graph.set_has_morton(cugraph::test::g_morton);

  rmm::device_uvector<vertex_t> isrc(0, handle.get_stream());
  rmm::device_uvector<vertex_t> idst(0, handle.get_stream());
  edge_t applied = 0;
  handle.sync_stream();
  auto const t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < launches; ++r) {
    make_rows(handle, n, edge_t{1}, vertex_t{3 + r}, isrc, idst);
    applied += cugraph::molt_insert_edges(
      handle,
      graph,
      raft::device_span<vertex_t const>(isrc.data(), isrc.size()),
      raft::device_span<vertex_t const>(idst.data(), idst.size()),
      false,
      false,
      false);  // each launch writes a fresh column, so nothing here is a duplicate
  }
  handle.sync_stream();
  auto const t1 = std::chrono::steady_clock::now();
  auto const ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  auto const want = static_cast<edge_t>(n) * static_cast<edge_t>(launches);
  check(applied == want, "stream 39: applied equals unique");
  auto const mes = (ms <= 0.0) ? 0.0 : static_cast<double>(want) / ms / 1.0e3;
  std::printf("  %-16s V %7d  E %8d  insert %7.2f ms %6.1f Me/s  %d launches  applied %d\n",
              "stream-39",
              n,
              want,
              ms,
              mes,
              launches,
              applied);
}

}  // namespace

struct Molt_Insert_Usecase {
  bool check_answers{true};
};

class Tests_MoltInsert_Rmat
  : public ::testing::TestWithParam<std::tuple<Molt_Insert_Usecase, cugraph::test::Rmat_Usecase>> {
 public:
  template <typename vertex_t_, typename edge_t_>
  void run_current_test(
    std::tuple<Molt_Insert_Usecase, cugraph::test::Rmat_Usecase> const& param)
  {
    auto [usecase, graph_usecase] = param;
    (void)usecase;
    raft::handle_t handle{};
    auto [srcs, dsts, num_vertices] = graph_usecase.construct_edgelist<vertex_t_>(handle);
    g_failures                      = 0;
    auto const row =
      run_stream_case(handle, graph_usecase.label(), num_vertices, std::move(srcs), std::move(dsts));
    print_row(row);
    EXPECT_EQ(g_failures, 0) << "insert disagreed with the unique list or with CSR";
  }
};

class Tests_MoltInsert_Hub
  : public ::testing::TestWithParam<std::tuple<Molt_Insert_Usecase, cugraph::test::Hub_Usecase>> {
 public:
  template <typename vertex_t_, typename edge_t_>
  void run_current_test(std::tuple<Molt_Insert_Usecase, cugraph::test::Hub_Usecase> const& param)
  {
    auto [usecase, graph_usecase] = param;
    (void)usecase;
    raft::handle_t handle{};
    auto [srcs, dsts, num_vertices] = graph_usecase.construct_edgelist<vertex_t_>(handle);
    g_failures                      = 0;
    auto const row =
      run_stream_case(handle, graph_usecase.label(), num_vertices, std::move(srcs), std::move(dsts));
    print_row(row);
    EXPECT_EQ(g_failures, 0) << "insert disagreed with the unique list or with CSR";
  }
};

TEST_P(Tests_MoltInsert_Rmat, CheckInt32Int32)
{
  run_current_test<int32_t, int32_t>(
    cugraph::test::override_Rmat_Usecase_with_cmd_line_arguments(GetParam()));
}

TEST_P(Tests_MoltInsert_Hub, CheckInt32Int32) { run_current_test<int32_t, int32_t>(GetParam()); }

TEST(Tests_MoltInsert_Regimes, AppendPromoteSplitHub)
{
  raft::handle_t handle{};
  g_failures = 0;

  std::printf(
    "MOLT insert stress (prebuilt graph, then new edges; dup is the has_key floor)\n");

  warmup(handle);

  auto const wide = vertex_t{1 << 17};

  // 39: class 0 has 7 slots; 3 live + 2 new stays an append
  run_rows(handle, "39-append", wide, edge_t{3}, vertex_t{0}, edge_t{2}, vertex_t{3});
  // 34: 7 live + 1 new promotes 32 B -> 64 B
  run_rows(handle, "34-promote", wide, edge_t{7}, vertex_t{0}, edge_t{1}, vertex_t{7});
  // 45f: 31 live + 1 new is the first split to height 2
  run_rows(handle, "45f-split", vertex_t{1 << 16}, edge_t{31}, vertex_t{0}, edge_t{1}, vertex_t{31});

  // 40: full 31-key leaf + sibling with 20 free; new keys 31..40 land in the full leaf
  run_two_then_one(handle,
                   "40-borrow",
                   vertex_t{1 << 16},
                   edge_t{31},
                   vertex_t{0},
                   edge_t{20},
                   vertex_t{100},
                   edge_t{10},
                   vertex_t{31});
  // 41: two full leaves (0..30 and 32..62); insert 31 into the left
  run_two_then_one(handle,
                   "41-2into3",
                   vertex_t{1 << 16},
                   edge_t{31},
                   vertex_t{0},
                   edge_t{31},
                   vertex_t{32},
                   edge_t{1},
                   vertex_t{31});
  // 45h: two full leaves 0..61, new keys 62..93 all exceed the rightmost max
  run_rows(handle, "45h-tail", vertex_t{1 << 14}, edge_t{62}, vertex_t{0}, edge_t{32}, vertex_t{62});

  run_stream_39(handle, wide, 4);
  run_rows(handle, "39-batch4", wide, edge_t{3}, vertex_t{0}, edge_t{4}, vertex_t{3});

  EXPECT_EQ(g_failures, 0) << "a stress case disagreed with its oracle";
}

INSTANTIATE_TEST_SUITE_P(
  rmat_small_test,
  Tests_MoltInsert_Rmat,
  ::testing::Combine(
    ::testing::Values(Molt_Insert_Usecase{}),
    ::testing::Values(cugraph::test::Rmat_Usecase(12, 16, 0.57, 0.19, 0.19, 0, false, false),
                      cugraph::test::Rmat_Usecase(16, 16, 0.57, 0.19, 0.19, 0, false, false))));

INSTANTIATE_TEST_SUITE_P(
  rmat_benchmark_test,
  Tests_MoltInsert_Rmat,
  ::testing::Combine(
    ::testing::Values(Molt_Insert_Usecase{}),
    ::testing::Values(cugraph::test::Rmat_Usecase(18, 16, 0.57, 0.19, 0.19, 0, false, false),
                      cugraph::test::Rmat_Usecase(20, 16, 0.57, 0.19, 0.19, 0, false, false))));

INSTANTIATE_TEST_SUITE_P(
  hub_small_test,
  Tests_MoltInsert_Hub,
  ::testing::Combine(::testing::Values(Molt_Insert_Usecase{}),
                     ::testing::Values(cugraph::test::Hub_Usecase(16, 256, 64))));

INSTANTIATE_TEST_SUITE_P(
  hub_benchmark_test,
  Tests_MoltInsert_Hub,
  ::testing::Combine(::testing::Values(Molt_Insert_Usecase{}),
                     ::testing::Values(cugraph::test::Hub_Usecase(18, 64, 512),
                                       cugraph::test::Hub_Usecase(18, 16, 2048))));

TEST(Tests_MoltInsert_OnExisting, Rmat)
{
  raft::handle_t handle{};
  g_failures           = 0;
  auto const scale     = cugraph::test::g_rmat_scale.value_or(size_t{25});
  auto const ef        = cugraph::test::g_rmat_edge_factor.value_or(size_t{16});
  std::printf("MOLT insert on an existing graph (build, then add a disjoint R-MAT)\n");
  run_insert_on_existing(handle, scale, ef);
  EXPECT_EQ(g_failures, 0) << "insert-on-existing disagreed with the union oracle";
}

CUGRAPH_TEST_PROGRAM_MAIN()
