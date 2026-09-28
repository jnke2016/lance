/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Builds the same edge list through both pipelines and requires them to agree.
 * The CSR path (create_graph_from_edgelist) is the oracle; the WT-CSR path
 * differs only in how the sorted edges are compressed, so vertex counts, edge
 * counts, renumbering, and per-vertex adjacency must all match.
 */

#include <cugraph/graph.hpp>
#include <cugraph/graph_functions.hpp>
#include <cugraph/graph_generators.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/wt_csr_graph.hpp>
#include <cugraph/wt_csr_graph_functions.hpp>

#include <raft/core/handle.hpp>
#include <raft/random/rng_state.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool condition, std::string const& what)
{
  if (!condition) {
    std::printf("    FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

using vertex_t = int32_t;
using edge_t   = int32_t;

auto constexpr store_transposed = false;
auto constexpr multi_gpu        = false;

using geometry = cugraph::leaf_geometry_t<vertex_t>;

template <typename T>
std::vector<T> to_host(raft::handle_t const& handle, raft::device_span<T const> d)
{
  std::vector<T> h(d.size());
  raft::update_host(h.data(), d.data(), d.size(), handle.get_stream());
  handle.sync_stream();
  return h;
}

template <typename T>
rmm::device_uvector<T> to_device(raft::handle_t const& handle, std::vector<T> const& h)
{
  rmm::device_uvector<T> d(h.size(), handle.get_stream());
  raft::update_device(d.data(), h.data(), h.size(), handle.get_stream());
  return d;
}

// adjacency of every vertex, read out of a CSR graph
std::vector<std::vector<vertex_t>> csr_adjacency(
  raft::handle_t const& handle,
  cugraph::graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& view)
{
  auto partition = view.local_edge_partition_view();
  auto offsets   = to_host(handle, partition.offsets());
  auto indices   = to_host(handle, partition.indices());

  std::vector<std::vector<vertex_t>> adjacency(view.number_of_vertices());
  for (vertex_t v = 0; v < view.number_of_vertices(); ++v) {
    adjacency[v].assign(indices.begin() + offsets[v], indices.begin() + offsets[v + 1]);
  }
  return adjacency;
}

// adjacency of every vertex, read out of a WT-CSR graph by walking live slots
std::vector<std::vector<vertex_t>> wt_csr_adjacency(
  raft::handle_t const& handle,
  cugraph::wt_csr_graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> const& view)
{
  auto leaf_offsets = to_host(handle, view.leaf_offsets());
  auto leaves       = to_host(handle, view.leaves());

  std::vector<std::vector<vertex_t>> adjacency(view.number_of_vertices());
  for (vertex_t v = 0; v < view.number_of_vertices(); ++v) {
    for (auto k = static_cast<size_t>(leaf_offsets[v]);
         k < static_cast<size_t>(leaf_offsets[v + 1]);
         ++k) {
      auto const* leaf = leaves.data() + k * geometry::words;
      auto const mask  = static_cast<uint32_t>(leaf[geometry::mask_word_offset]);
      for (size_t slot = 0; slot < geometry::capacity; ++slot) {
        if ((mask >> slot) & 1u) { adjacency[v].push_back(leaf[slot]); }
      }
    }
  }
  return adjacency;
}

// R-MAT gives the skewed degree distributions that uniform random misses: a few
// vertices spanning hundreds of leaves alongside a long tail of degree-0 and
// degree-1 vertices.
std::pair<std::vector<vertex_t>, std::vector<vertex_t>> generate_rmat(
  raft::handle_t const& handle,
  raft::random::RngState& rng_state,
  size_t scale,
  size_t edge_factor,
  bool scramble_vertex_ids)
{
  auto [d_srcs, d_dsts] =
    cugraph::generate_rmat_edgelist<vertex_t>(handle,
                                              rng_state,
                                              scale,
                                              (size_t{1} << scale) * edge_factor,
                                              0.57,
                                              0.19,
                                              0.19,
                                              false /* clip_and_flip */,
                                              scramble_vertex_ids);

  return {to_host(handle, raft::device_span<vertex_t const>(d_srcs.data(), d_srcs.size())),
          to_host(handle, raft::device_span<vertex_t const>(d_dsts.data(), d_dsts.size()))};
}

// Projected footprint of candidate layouts, to decide whether binning low-degree
// vertices is worth the loss of a uniform stride. Sizes are per vertex:
//   uniform  : ceil(d / 31) * 128 B, what is built today
//   binned   : 32 B if d <= 7, 64 B if d <= 15, else ceil(d / 31) * 128 B
//   pow2     : Hornet style, next_pow2(d) * 4 B plus 16 B of block metadata
// Directory cost differs too: a prefix sum needs 4 B per vertex, a per-vertex
// descriptor (base + count + size class) needs 8 B.
void report_layouts(std::vector<std::vector<vertex_t>> const& adjacency, size_t num_edges)
{
  auto const V = adjacency.size();

  size_t uniform_leaves = 0, binned_bytes = 0, pow2_bytes = 0;
  for (auto const& nbrs : adjacency) {
    auto const d = nbrs.size();
    uniform_leaves += (d + 30) / 31;

    if (d == 0) {
      // nothing allocated in any scheme
    } else if (d <= 7) {
      binned_bytes += 32;
    } else if (d <= 15) {
      binned_bytes += 64;
    } else {
      binned_bytes += ((d + 30) / 31) * 128;
    }

    if (d > 0) {
      size_t cap = 1;
      while (cap < d) {
        cap *= 2;
      }
      pow2_bytes += cap * sizeof(vertex_t) + 16;
    }
  }

  auto const live      = num_edges * sizeof(vertex_t);
  auto const csr       = live + (V + 1) * sizeof(edge_t);
  auto const uniform   = uniform_leaves * 128 + uniform_leaves * 4 + (V + 1) * sizeof(edge_t);
  auto const binned    = binned_bytes + uniform_leaves * 4 + V * 8;
  auto const to_mb     = [](size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
  auto const per_edge  = [num_edges](size_t b) { return static_cast<double>(b) / num_edges; };

  std::printf(
    "    layout MB (B/edge):  csr %.1f (%.1f)  uniform %.1f (%.1f)  binned %.1f (%.1f)  "
    "pow2 %.1f (%.1f)\n",
    to_mb(csr),
    per_edge(csr),
    to_mb(uniform),
    per_edge(uniform),
    to_mb(binned),
    per_edge(binned),
    to_mb(pow2_bytes),
    per_edge(pow2_bytes));
}

void run_case(raft::handle_t const& handle,
              std::string const& name,
              std::vector<vertex_t> const& srcs,
              std::vector<vertex_t> const& dsts,
              bool renumber)
{
  std::printf("  %s (E=%zu, renumber=%s)\n", name.c_str(), srcs.size(), renumber ? "on" : "off");

  auto [csr_graph, csr_edge_properties, csr_renumber_map] =
    cugraph::create_graph_from_edgelist<vertex_t, edge_t, store_transposed, multi_gpu>(
      handle,
      std::nullopt,
      to_device(handle, srcs),
      to_device(handle, dsts),
      std::vector<cugraph::arithmetic_device_uvector_t>{},
      cugraph::graph_properties_t{false, true},
      renumber,
      std::nullopt,
      std::nullopt,
      true /* do_expensive_check */);

  auto [wt_graph, wt_renumber_map] =
    cugraph::create_wt_csr_graph_from_edgelist<vertex_t, edge_t, store_transposed, multi_gpu>(
      handle,
      std::nullopt,
      to_device(handle, srcs),
      to_device(handle, dsts),
      cugraph::graph_properties_t{false, true},
      renumber,
      true /* do_expensive_check */);

  auto csr_view = csr_graph.view();
  auto wt_view  = wt_graph.view();

  check(wt_view.number_of_vertices() == csr_view.number_of_vertices(), "vertex counts agree");
  check(wt_graph.number_of_edges() == csr_graph.number_of_edges(), "edge counts agree");
  check(wt_graph.number_of_edges() == static_cast<edge_t>(srcs.size()),
        "edge count equals the input size");

  check(csr_renumber_map.has_value() == renumber, "CSR renumber map presence");
  check(wt_renumber_map.has_value() == renumber, "WT-CSR renumber map presence");
  if (renumber) {
    auto csr_map = to_host(
      handle, raft::device_span<vertex_t const>((*csr_renumber_map).data(), (*csr_renumber_map).size()));
    auto wt_map = to_host(
      handle, raft::device_span<vertex_t const>((*wt_renumber_map).data(), (*wt_renumber_map).size()));
    check(csr_map == wt_map, "both pipelines produce the same renumbering");
  }

  if (wt_view.number_of_vertices() != csr_view.number_of_vertices()) { return; }

  auto expected = csr_adjacency(handle, csr_view);
  auto actual   = wt_csr_adjacency(handle, wt_view);

  size_t mismatched = 0;
  for (size_t v = 0; v < expected.size(); ++v) {
    // CSR construction leaves each row sorted, and leaves are filled in that
    // same order, so this is an ordered comparison rather than a set one.
    if (expected[v] != actual[v]) { ++mismatched; }
  }
  check(mismatched == 0,
        "adjacency matches the CSR oracle for every vertex (" + std::to_string(mismatched) +
          " mismatched)");

  // leaf count per vertex must be exactly what the degree requires
  auto leaf_offsets = to_host(handle, wt_view.leaf_offsets());
  size_t bad_leaf_counts = 0;
  size_t max_degree      = 0;
  size_t num_isolated    = 0;
  for (size_t v = 0; v < expected.size(); ++v) {
    auto const expected_leaves =
      (expected[v].size() + geometry::capacity - 1) / geometry::capacity;
    if (static_cast<size_t>(leaf_offsets[v + 1] - leaf_offsets[v]) != expected_leaves) {
      ++bad_leaf_counts;
    }
    max_degree = std::max(max_degree, expected[v].size());
    if (expected[v].empty()) { ++num_isolated; }
  }
  check(bad_leaf_counts == 0, "leaves per vertex follow from the degree");

  std::printf("    V=%d  leaves=%zu  max degree=%zu (%zu leaves)  isolated=%zu\n",
              wt_view.number_of_vertices(),
              wt_view.number_of_leaves(),
              max_degree,
              (max_degree + geometry::capacity - 1) / geometry::capacity,
              num_isolated);
  report_layouts(expected, srcs.size());

  // separators must be the min key of their leaf
  auto leaves     = to_host(handle, wt_view.leaves());
  auto separators = to_host(handle, wt_view.separators());
  check(separators.size() == wt_view.number_of_leaves(), "one separator per leaf");
  size_t bad_separators = 0;
  for (size_t k = 0; k < separators.size(); ++k) {
    if (separators[k] != leaves[k * geometry::words]) { ++bad_separators; }
  }
  check(bad_separators == 0, "separators are leaf min keys");
}

}  // namespace

int main()
{
  raft::handle_t handle{};

  std::printf("create_wt_csr_graph_from_edgelist vs. CSR oracle\n");

  for (bool renumber : {false, true}) {
    {
      std::vector<vertex_t> const srcs{0, 0, 1, 2, 2, 2, 4}, dsts{1, 3, 2, 0, 1, 4, 0};
      run_case(handle, "small graph", srcs, dsts, renumber);
    }

    {
      // one vertex far past a leaf boundary, the rest sparse
      std::vector<vertex_t> srcs, dsts;
      for (vertex_t d = 0; d < 100; ++d) {
        srcs.push_back(0);
        dsts.push_back(d);
      }
      srcs.push_back(50);
      dsts.push_back(7);
      run_case(handle, "one high-degree vertex", srcs, dsts, renumber);
    }

    {
      std::mt19937 gen{7};
      vertex_t const num_vertices = 20000;
      std::uniform_int_distribution<vertex_t> dist{0, num_vertices - 1};
      std::vector<vertex_t> srcs, dsts;
      for (size_t i = 0; i < 500000; ++i) {
        srcs.push_back(dist(gen));
        dsts.push_back(dist(gen));
      }
      run_case(handle, "random graph", srcs, dsts, renumber);
    }

    {
      raft::random::RngState rng_state{0};
      auto [srcs, dsts] = generate_rmat(handle, rng_state, 14, 16, false /* scramble */);
      run_case(handle, "rmat scale 14", srcs, dsts, renumber);
    }

    {
      raft::random::RngState rng_state{1};
      auto [srcs, dsts] = generate_rmat(handle, rng_state, 14, 16, true /* scramble */);
      run_case(handle, "rmat scale 14 scrambled", srcs, dsts, renumber);
    }

    {
      raft::random::RngState rng_state{2};
      auto [srcs, dsts] = generate_rmat(handle, rng_state, 18, 8, false /* scramble */);
      run_case(handle, "rmat scale 18", srcs, dsts, renumber);
    }
  }

  if (g_failures == 0) {
    std::printf("PASSED\n");
    return 0;
  }
  std::printf("FAILED (%d)\n", g_failures);
  return 1;
}
