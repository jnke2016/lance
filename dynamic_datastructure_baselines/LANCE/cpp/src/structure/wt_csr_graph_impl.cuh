/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "structure/detail/leaf_utils.cuh"

#include <cugraph/utilities/error.hpp>
#include <cugraph/wt_csr_graph.hpp>

#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/count.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>

namespace cugraph {

namespace {

// popcount of a leaf's mask word; the sum over all leaves is the live edge count
template <typename vertex_t, typename edge_t>
struct leaf_popcount_t {
  raft::device_span<vertex_t const> leaves{};

  __device__ edge_t operator()(size_t k) const
  {
    auto constexpr words    = leaf_geometry_t<vertex_t>::words;
    auto constexpr mask_off = leaf_geometry_t<vertex_t>::mask_word_offset;

    return static_cast<edge_t>(__popc(static_cast<uint32_t>(leaves[k * words + mask_off])));
  }
};

}  // namespace

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
wt_csr_graph_t<vertex_t, edge_t, store_transposed, multi_gpu, std::enable_if_t<!multi_gpu>>::
  wt_csr_graph_t(raft::handle_t const& handle,
                 rmm::device_uvector<edge_t>&& leaf_offsets,
                 rmm::device_uvector<vertex_t>&& leaves,
                 rmm::device_uvector<vertex_t>&& separators,
                 wt_csr_graph_meta_t<vertex_t, edge_t, multi_gpu> meta,
                 bool do_expensive_check)
  : detail::graph_base_t<vertex_t, edge_t>(
      meta.number_of_vertices, meta.number_of_edges, meta.properties),
    leaf_offsets_(std::move(leaf_offsets)),
    leaves_(std::move(leaves)),
    separators_(std::move(separators)),
    segment_offsets_(meta.segment_offsets),
    hypersparse_degree_offsets_(meta.hypersparse_degree_offsets)
{
  auto constexpr words = leaf_geometry_t<vertex_t>::words;

  CUGRAPH_EXPECTS(leaf_offsets_.size() == static_cast<size_t>(meta.number_of_vertices) + 1,
                  "Invalid input argument: leaf_offsets.size() != number_of_vertices + 1.");
  CUGRAPH_EXPECTS(leaves_.size() == separators_.size() * words,
                  "Invalid input argument: leaves.size() != separators.size() * words.");

  if (do_expensive_check) {
    // The edge count is carried as a scalar and updated by mutations as edges
    // are actually added or removed, because deriving it here costs a full pass
    // over the leaf array (see wt_csr_graph_meta_t::number_of_edges). That pass
    // is exactly what makes a good oracle, so run it under check builds only
    // (R6b).
    auto popcount_first = thrust::make_transform_iterator(
      thrust::make_counting_iterator(size_t{0}),
      leaf_popcount_t<vertex_t, edge_t>{
        raft::device_span<vertex_t const>(leaves_.data(), leaves_.size())});
    auto num_live = thrust::reduce(handle.get_thrust_policy(),
                                   popcount_first,
                                   popcount_first + separators_.size(),
                                   edge_t{0});
    CUGRAPH_EXPECTS(num_live == meta.number_of_edges,
                    "Invalid input argument: meta.number_of_edges does not match the number of "
                    "live slots in the leaves.");
  }
}

}  // namespace cugraph
