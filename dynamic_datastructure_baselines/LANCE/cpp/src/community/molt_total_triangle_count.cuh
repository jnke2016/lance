/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Total triangle count on MOLT, written against the MOLT prims the way
 * cuGraph's total_triangle_count is written against its own, so the two read
 * alike and a difference in the numbers is a difference in the structure rather
 * than in the algorithm.
 *
 * WHAT IS COUNTED. For every base edge (v0, v1) and every common neighbor w of
 * its endpoints, one. Summed, that is the triangle count, because the walk
 * admits each triangle from exactly one of its six directed edges; see the two
 * gates in molt_count_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e.
 * The CSR entry point returns the sum undivided and leaves the divisor to the
 * caller, so that a run on a raw symmetric graph can return 6T and a run on a
 * DODG can return T through the same code. This returns T, and the caller's
 * divisor is 1, which is the CSR path's TTC_DODG=1 case.
 *
 * WHAT THE CSR PATH DOES HERE AND THIS ONE DOES NOT:
 *
 *   the DODG        built there as an edge mask, from compute_out_degrees plus
 *                   update_edge_src/dst_property plus transform_e, and timed
 *                   separately because it is a real pass over the edges. Here
 *                   there is nothing to build: the degree is lane 0 of the
 *                   descriptor, so the orientation is a comparison made during
 *                   the walk against whatever the degrees are at that instant.
 *                   That is the property that makes the count survive a batch
 *                   of insertions without a rebuild.
 *   the self-loop   a second mask there when the DODG is off. Not needed in
 *   mask          either mode here, because gate 1 is a strict comparison and
 *                   v0 == v1 fails it.
 *   the per-edge    an edge_property_t of one edge_t per edge, filled by the
 *   accumulator     prim and then reduced. It exists there because the same
 *                   prim also serves the per-edge edge_triangle_count. A total
 *                   needs only the sum, so the walk accumulates in a register
 *                   and the reduction is the atomic itself.
 *
 * WHAT IT DOES INSTEAD, and it is the one pass with a cost worth reporting: the
 * bucket work list, which is this structure's edge iterator. Built once per
 * shape change, reported separately, and reused across lookup modes exactly as
 * the CSR path reports dodg_construction separately from the count.
 */
#pragma once

#include "prims/molt_count_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e.cuh"
#include "structure/detail/molt_probe.cuh"

#include <cugraph/molt_graph.hpp>
#include <cugraph/utilities/error.hpp>

#include <raft/core/handle.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>

namespace cugraph {
namespace detail {

struct molt_total_triangle_count_options_t {
  /// Which probe the intersection uses. A runtime choice because the three
  /// differ only in how many lanes go to one query, and which wins is a
  /// property of the graph rather than of the algorithm.
  molt_lookup_mode_t lookup{molt_lookup_mode_t::thread_per_query};
  /// Sync and report the count separately from the index build. Off by default:
  /// the syncs themselves cost, so a timed run is for attribution.
  bool time_phases{false};
};

struct molt_total_triangle_count_result_t {
  uint64_t triangles{};
  /// The bucket work list, which the CSR path's dodg_construction corresponds
  /// to. Zero when the caller supplied its own index.
  double t_index_ms{};
  double t_count_ms{};
};

/**
 * @brief Total triangle count, from a work list the caller already owns.
 *
 * @p index is passed in rather than built here for the reason
 * molt_pagerank takes its block list: it is invariant across calls that do not
 * change the shape, and a dynamic run rebuilds it once per window and then
 * counts, reporting the two costs separately.
 *
 * The graph must be SYMMETRIC and must not be a multigraph, which are the CSR
 * entry point's preconditions too. Symmetric because the intersection asks
 * whether w is a neighbor of v and must get the same answer whichever endpoint
 * it asks from; simple because a repeated edge would be found twice.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
uint64_t molt_total_triangle_count(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph,
  molt_tc_index_t<vertex_t, edge_t> const& index,
  molt_lookup_mode_t lookup = molt_lookup_mode_t::thread_per_query)
{
  static_assert(!multi_gpu, "MOLT total_triangle_count is single-GPU only.");

  return molt_count_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e<vertex_t,
                                                                          edge_t,
                                                                          store_transposed,
                                                                          multi_gpu>(
    handle, graph, index, lookup);
}

/**
 * @brief Total triangle count, building the work list itself.
 *
 * The counterpart of cugraph::total_triangle_count(handle, graph_view,
 * do_expensive_check) for a caller that has a graph and wants a number. The
 * index build is reported the way that function reports dodg_construction: on
 * stderr, separately, and outside the counting timer.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
molt_total_triangle_count_result_t molt_total_triangle_count(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph,
  molt_total_triangle_count_options_t const& options)
{
  static_assert(!multi_gpu, "MOLT total_triangle_count is single-GPU only.");

  molt_total_triangle_count_result_t result{};

  auto const tick = [&]() {
    handle.sync_stream();
    return std::chrono::steady_clock::now();
  };
  auto const tock = [&](auto const& t0) {
    handle.sync_stream();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
      .count();
  };

  auto t0 = tick();
  auto const index =
    molt_make_tc_index<vertex_t, edge_t, store_transposed, multi_gpu>(handle, graph);
  result.t_index_ms = tock(t0);

  t0 = tick();
  result.triangles = molt_total_triangle_count<vertex_t, edge_t, store_transposed, multi_gpu>(
    handle, graph, index, options.lookup);
  result.t_count_ms = tock(t0);

  if (options.time_phases) {
    fprintf(stderr,
            "  [molt_total_triangle_count] work_list: %.3f ms\n"
            "  [molt_total_triangle_count] base-edge-only sum = %llu "
            "(DODG predicate: triangles = sum) in %.3f ms\n",
            result.t_index_ms,
            static_cast<unsigned long long>(result.triangles),
            result.t_count_ms);
  }

  return result;
}

}  // namespace detail
}  // namespace cugraph
