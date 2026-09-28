/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Tiled (WT-CSR) adjacency construction. Sibling of
 * sort_and_compress_edgelist() in structure_utils.cuh: the sort is identical,
 * only the compression step differs.
 */

#pragma once

#include "structure_utils.cuh"

#include <cugraph/graph.hpp>
#include <cugraph/utilities/device_functors.cuh>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/misc_utils.cuh>
#include <cugraph/utilities/packed_bool_utils.hpp>
#include <cugraph/wt_csr_graph.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/std/algorithm>

#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/scan.h>
#include <thrust/scatter.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_scan.h>

#include <tuple>
#include <utility>

namespace cugraph {
namespace detail {

// number of leaves vertex @p v needs; the entry at @p num_majors is the padding
// slot that turns an exclusive scan into a (num_majors + 1) offset array
template <typename vertex_t, typename edge_t>
struct leaf_count_t {
  raft::device_span<edge_t const> offsets{};
  vertex_t num_majors{};

  __device__ edge_t operator()(vertex_t v) const
  {
    if (v == num_majors) { return edge_t{0}; }
    auto constexpr capacity = static_cast<edge_t>(leaf_geometry_t<vertex_t>::capacity);
    auto const degree       = offsets[v + 1] - offsets[v];
    return (degree + capacity - 1) / capacity;
  }
};

// flat position in the leaf array holding edge @p e
template <typename vertex_t, typename edge_t>
struct leaf_slot_t {
  raft::device_span<vertex_t const> majors{};
  raft::device_span<edge_t const> offsets{};
  raft::device_span<edge_t const> leaf_offsets{};

  __device__ size_t operator()(size_t e) const
  {
    auto constexpr words    = leaf_geometry_t<vertex_t>::words;
    auto constexpr capacity = leaf_geometry_t<vertex_t>::capacity;

    auto const v = majors[e];
    // edges are sorted by major, so an edge's rank within its vertex is its
    // distance from that vertex's row start
    auto const rank = static_cast<size_t>(static_cast<edge_t>(e) - offsets[v]);
    return (static_cast<size_t>(leaf_offsets[v]) + (rank / capacity)) * words + (rank % capacity);
  }
};

// liveness mask of leaf @p k; leaves are packed at build time, so the live
// count follows from the leaf's position within its vertex and no scan of the
// slots is needed
template <typename vertex_t, typename edge_t>
struct leaf_mask_t {
  raft::device_span<vertex_t const> leaf_owners{};
  raft::device_span<edge_t const> offsets{};
  raft::device_span<edge_t const> leaf_offsets{};

  __device__ vertex_t operator()(size_t k) const
  {
    auto constexpr capacity = leaf_geometry_t<vertex_t>::capacity;

    auto const v        = leaf_owners[k];
    auto const degree   = static_cast<size_t>(offsets[v + 1] - offsets[v]);
    auto const consumed = (k - static_cast<size_t>(leaf_offsets[v])) * capacity;

    return static_cast<vertex_t>(
      packed_bool_partial_mask(cuda::std::min(degree - consumed, capacity)));
  }
};

/**
 * @brief Number of leaves each vertex needs, as a prefix sum.
 *
 * Leaves are packed full at build time; slack is created only by later splits,
 * where insertions actually occur. There is deliberately no fill-factor
 * parameter, because the workload's insertion behaviour is not knowable here.
 *
 * @return `leaf_offsets`, @p num_majors + 1 entries. Vertex `v` owns leaves
 * `[leaf_offsets[v], leaf_offsets[v + 1])`.
 */
template <typename vertex_t, typename edge_t>
rmm::device_uvector<edge_t> compute_leaf_offsets(raft::handle_t const& handle,
                                                 raft::device_span<edge_t const> offsets,
                                                 vertex_t num_majors)
{
  rmm::device_uvector<edge_t> leaf_offsets(static_cast<size_t>(num_majors) + 1,
                                           handle.get_stream());

  thrust::transform_exclusive_scan(handle.get_thrust_policy(),
                                   thrust::make_counting_iterator(vertex_t{0}),
                                   thrust::make_counting_iterator(num_majors + 1),
                                   leaf_offsets.begin(),
                                   leaf_count_t<vertex_t, edge_t>{offsets, num_majors},
                                   edge_t{0},
                                   thrust::plus<edge_t>{});

  return leaf_offsets;
}

/**
 * @brief Sort an edge list and build the tiled (WT-CSR) adjacency.
 *
 * The sort is the same single lexicographic sort on (major, minor) that CSR
 * construction performs, and both of its effects are required here too: it
 * groups edges by row, and it leaves each row's destinations ascending. The
 * second property is what makes the per-leaf separator keys meaningful.
 *
 * Only the compression step differs. Instead of emitting row pointers, each
 * vertex's sorted run is chunked into fixed-size leaves.
 *
 * @return `(leaf_offsets, leaves, separators)`.
 *  - `leaf_offsets`: @p num_majors + 1 entries, leaves per vertex.
 *  - `leaves`: `num_leaves * leaf_geometry_t::words` words. Slot `j` of leaf
 *    `k` is `leaves[k * words + j]`; the mask is the leaf's final word. Dead
 *    slots hold `invalid_vertex_id`, so a warp-wide compare cannot match on
 *    stale data even if a mask bit is misread.
 *  - `separators`: one min-key per leaf, indexed identically to leaves.
 *
 * The live edge count is *not* derivable from `leaves.size()`, which counts
 * padding and mask words. Callers carry it as a scalar (see R6b).
 */
template <typename vertex_t, typename edge_t, bool store_transposed>
std::tuple<rmm::device_uvector<edge_t>,
           rmm::device_uvector<vertex_t>,
           rmm::device_uvector<vertex_t>>
sort_and_build_leaves(raft::handle_t const& handle,
                      rmm::device_uvector<vertex_t>&& edgelist_srcs,
                      rmm::device_uvector<vertex_t>&& edgelist_dsts,
                      vertex_t major_range_first,
                      vertex_t major_range_last)
{
  auto constexpr words    = leaf_geometry_t<vertex_t>::words;
  auto constexpr mask_off = leaf_geometry_t<vertex_t>::mask_word_offset;

  CUGRAPH_EXPECTS(edgelist_srcs.size() == edgelist_dsts.size(),
                  "Invalid input arguments: edgelist_srcs.size() != edgelist_dsts.size().");
  CUGRAPH_EXPECTS(major_range_first == vertex_t{0},
                  "Invalid input argument: only a zero-based major range is supported.");

  auto edgelist_majors = std::move(store_transposed ? edgelist_dsts : edgelist_srcs);
  auto edgelist_minors = std::move(store_transposed ? edgelist_srcs : edgelist_dsts);

  auto const num_majors = major_range_last - major_range_first;
  auto const num_edges  = edgelist_minors.size();

  // 1. sort, exactly as CSR construction does
  auto pair_first = thrust::make_zip_iterator(edgelist_majors.begin(), edgelist_minors.begin());
  thrust::sort(handle.get_thrust_policy(), pair_first, pair_first + num_edges);

  // 2. per-vertex edge ranges, used only to derive degrees and each edge's rank
  //    within its vertex; these CSR offsets are not part of the result
  auto offsets = compute_sparse_offsets<edge_t>(handle,
                                                edgelist_majors.begin(),
                                                edgelist_majors.end(),
                                                major_range_first,
                                                major_range_last,
                                                true /* edgelist_major_sorted */);
  raft::device_span<edge_t const> offsets_view(offsets.data(), offsets.size());

  // 3. leaf ranges per vertex, and the owning vertex of each leaf
  auto leaf_offsets = compute_leaf_offsets<vertex_t, edge_t>(handle, offsets_view, num_majors);
  raft::device_span<edge_t const> leaf_offsets_view(leaf_offsets.data(), leaf_offsets.size());

  auto leaf_owners =
    expand_sparse_offsets(leaf_offsets_view, vertex_t{0}, handle.get_stream());
  auto const num_leaves = leaf_owners.size();

  // 4. scatter destinations into leaf slots
  rmm::device_uvector<vertex_t> leaves(num_leaves * words, handle.get_stream());
  thrust::fill(handle.get_thrust_policy(),
               leaves.begin(),
               leaves.end(),
               invalid_vertex_id<vertex_t>::value);

  thrust::scatter(
    handle.get_thrust_policy(),
    edgelist_minors.begin(),
    edgelist_minors.end(),
    thrust::make_transform_iterator(
      thrust::make_counting_iterator(size_t{0}),
      leaf_slot_t<vertex_t, edge_t>{
        raft::device_span<vertex_t const>(edgelist_majors.data(), num_edges),
        offsets_view,
        leaf_offsets_view}),
    leaves.begin());

  // 5. mask per leaf, written into each leaf's final word
  thrust::transform(
    handle.get_thrust_policy(),
    thrust::make_counting_iterator(size_t{0}),
    thrust::make_counting_iterator(num_leaves),
    thrust::make_permutation_iterator(
      leaves.begin(),
      thrust::make_transform_iterator(thrust::make_counting_iterator(size_t{0}),
                                      multiply_and_add_t<size_t>{words, mask_off})),
    leaf_mask_t<vertex_t, edge_t>{
      raft::device_span<vertex_t const>(leaf_owners.data(), leaf_owners.size()),
      offsets_view,
      leaf_offsets_view});

  // 6. separator per leaf: slots are sorted, so it is the leaf's first slot
  rmm::device_uvector<vertex_t> separators(num_leaves, handle.get_stream());
  thrust::gather(handle.get_thrust_policy(),
                 thrust::make_transform_iterator(thrust::make_counting_iterator(size_t{0}),
                                                 multiplier_t<size_t>{words}),
                 thrust::make_transform_iterator(thrust::make_counting_iterator(num_leaves),
                                                 multiplier_t<size_t>{words}),
                 leaves.begin(),
                 separators.begin());

  edgelist_majors.resize(0, handle.get_stream());
  edgelist_majors.shrink_to_fit(handle.get_stream());
  edgelist_minors.resize(0, handle.get_stream());
  edgelist_minors.shrink_to_fit(handle.get_stream());

  return std::make_tuple(std::move(leaf_offsets), std::move(leaves), std::move(separators));
}

}  // namespace detail
}  // namespace cugraph
