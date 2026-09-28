/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Checks sort_and_build_leaves() against a host-computed CSR oracle: the live
 * slots of a vertex's leaves, read in order, must equal that vertex's sorted
 * adjacency.
 */

#include "structure/detail/leaf_utils.cuh"

#include <cugraph/graph.hpp>

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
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

using geometry = cugraph::leaf_geometry_t<vertex_t>;

template <typename T>
std::vector<T> to_host(raft::handle_t const& handle, rmm::device_uvector<T> const& d)
{
  std::vector<T> h(d.size());
  raft::update_host(h.data(), d.data(), d.size(), handle.get_stream());
  handle.sync_stream();
  return h;
}

void run_case(raft::handle_t const& handle,
              std::string const& name,
              vertex_t num_vertices,
              std::vector<vertex_t> const& srcs,
              std::vector<vertex_t> const& dsts)
{
  std::printf("  %s (V=%d, E=%zu)\n", name.c_str(), num_vertices, srcs.size());

  rmm::device_uvector<vertex_t> d_srcs(srcs.size(), handle.get_stream());
  rmm::device_uvector<vertex_t> d_dsts(dsts.size(), handle.get_stream());
  raft::update_device(d_srcs.data(), srcs.data(), srcs.size(), handle.get_stream());
  raft::update_device(d_dsts.data(), dsts.data(), dsts.size(), handle.get_stream());

  auto [d_leaf_offsets, d_leaves, d_separators] =
    cugraph::detail::sort_and_build_leaves<vertex_t, edge_t, false>(
      handle, std::move(d_srcs), std::move(d_dsts), vertex_t{0}, num_vertices);

  auto leaf_offsets = to_host(handle, d_leaf_offsets);
  auto leaves       = to_host(handle, d_leaves);
  auto separators   = to_host(handle, d_separators);

  // Oracle: sorted adjacency per vertex.
  std::map<vertex_t, std::vector<vertex_t>> adjacency;
  for (size_t i = 0; i < srcs.size(); ++i) {
    adjacency[srcs[i]].push_back(dsts[i]);
  }
  for (auto& [v, nbrs] : adjacency) {
    std::sort(nbrs.begin(), nbrs.end());
  }

  check(leaf_offsets.size() == static_cast<size_t>(num_vertices) + 1,
        "leaf_offsets has V + 1 entries");

  auto const num_leaves = static_cast<size_t>(leaf_offsets.back());
  check(leaves.size() == num_leaves * geometry::words, "leaves is num_leaves whole cache lines");
  check(separators.size() == num_leaves, "one separator per leaf");

  size_t total_live = 0;

  for (vertex_t v = 0; v < num_vertices; ++v) {
    auto const first = static_cast<size_t>(leaf_offsets[v]);
    auto const last  = static_cast<size_t>(leaf_offsets[v + 1]);
    check(last >= first, "leaf_offsets is non-decreasing");

    auto const it     = adjacency.find(v);
    auto const& nbrs  = (it != adjacency.end()) ? it->second : std::vector<vertex_t>{};
    auto const degree = nbrs.size();

    auto const expected_leaves = (degree + geometry::capacity - 1) / geometry::capacity;
    check(last - first == expected_leaves, "vertex " + std::to_string(v) + " leaf count");

    // Walk the vertex's leaves and rebuild its adjacency from live slots only.
    std::vector<vertex_t> recovered;
    for (size_t k = first; k < last; ++k) {
      auto const* leaf = leaves.data() + k * geometry::words;
      auto const mask  = static_cast<uint32_t>(leaf[geometry::mask_word_offset]);

      auto const live = static_cast<size_t>(__builtin_popcount(mask));
      check(live > 0, "no empty leaf is allocated");
      total_live += live;

      // Build packs from slot 0 upward, so live bits must be a low run.
      check(mask == ((uint32_t{1} << live) - 1), "mask is a contiguous low run at build time");

      for (size_t slot = 0; slot < geometry::capacity; ++slot) {
        auto const occupied = (mask >> slot) & 1u;
        if (occupied) {
          recovered.push_back(leaf[slot]);
        } else {
          check(leaf[slot] == cugraph::invalid_vertex_id<vertex_t>::value,
                "dead slot holds the invalid sentinel");
        }
      }

      check(separators[k] == leaf[0], "separator is the leaf's min key");
      if (k > first) {
        check(separators[k - 1] <= separators[k], "separators ascend within a vertex");
      }
    }

    check(recovered == nbrs, "vertex " + std::to_string(v) + " adjacency round-trips");
  }

  check(total_live == srcs.size(), "live slots total the edge count");
}

}  // namespace

int main()
{
  raft::handle_t handle{};

  std::printf("sort_and_build_leaves\n");

  {
    // Degrees straddling the leaf boundary: 30 (partial), 31 (exactly full),
    // 32 (spills one edge), 62 (two full), 63 (two full plus one).
    std::vector<vertex_t> srcs, dsts;
    std::vector<size_t> const degrees{30, 31, 32, 62, 63, 0, 1};
    for (vertex_t v = 0; v < static_cast<vertex_t>(degrees.size()); ++v) {
      for (size_t i = 0; i < degrees[v]; ++i) {
        srcs.push_back(v);
        dsts.push_back(static_cast<vertex_t>(1000 - i * 3));  // unsorted on purpose
      }
    }
    run_case(handle, "leaf boundary degrees", static_cast<vertex_t>(degrees.size()), srcs, dsts);
  }

  {
    std::vector<vertex_t> const srcs{}, dsts{};
    run_case(handle, "empty edge list", 8, srcs, dsts);
  }

  {
    // Isolated vertices at both ends of the range.
    std::vector<vertex_t> const srcs{4, 4, 4, 2}, dsts{9, 1, 5, 7};
    run_case(handle, "sparse with isolated vertices", 10, srcs, dsts);
  }

  {
    std::mt19937 gen{42};
    vertex_t const num_vertices = 5000;
    std::uniform_int_distribution<vertex_t> dist{0, num_vertices - 1};
    std::vector<vertex_t> srcs, dsts;
    for (size_t i = 0; i < 200000; ++i) {
      srcs.push_back(dist(gen));
      dsts.push_back(dist(gen));
    }
    run_case(handle, "random with duplicates", num_vertices, srcs, dsts);
  }

  if (g_failures == 0) {
    std::printf("PASSED\n");
    return 0;
  }
  std::printf("FAILED (%d)\n", g_failures);
  return 1;
}
