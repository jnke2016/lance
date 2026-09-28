/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// The legacy CSR pipeline is included rather than copied: its validation
// helpers are reused verbatim so that both paths reject exactly the same
// inputs, which is what lets the CSR graph serve as an oracle.
#include "structure/create_graph_from_edgelist_impl.cuh"
#include "structure/detail/leaf_utils.cuh"

#include <cugraph/detail/utility_wrappers.hpp>
#include <cugraph/graph_functions.hpp>
#include <cugraph/utilities/error.hpp>
#include <cugraph/wt_csr_graph.hpp>
#include <cugraph/wt_csr_graph_functions.hpp>

#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>

#include <optional>
#include <tuple>

namespace cugraph {

namespace {

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::enable_if_t<!multi_gpu,
                 std::tuple<wt_csr_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
                            std::optional<rmm::device_uvector<vertex_t>>>>
create_wt_csr_graph_from_edgelist_impl(raft::handle_t const& handle,
                                       std::optional<rmm::device_uvector<vertex_t>>&& vertices,
                                       rmm::device_uvector<vertex_t>&& edgelist_srcs,
                                       rmm::device_uvector<vertex_t>&& edgelist_dsts,
                                       graph_properties_t graph_properties,
                                       bool renumber,
                                       bool do_expensive_check)
{
  CUGRAPH_EXPECTS(
    !vertices || ((*vertices).size() < static_cast<size_t>(std::numeric_limits<vertex_t>::max())),
    "Invalid input arguments: # unique vertex IDs should be smaller than "
    "std::numeric_limits<vertex_t>::Max().");
  CUGRAPH_EXPECTS(edgelist_srcs.size() == edgelist_dsts.size(),
                  "Invalid input arguments: edgelist_srcs.size() != edgelist_dsts.size().");

  if (do_expensive_check) {
    expensive_check_edgelist<vertex_t, multi_gpu>(handle,
                                                  vertices,
                                                  store_transposed ? edgelist_dsts : edgelist_srcs,
                                                  store_transposed ? edgelist_srcs : edgelist_dsts,
                                                  renumber);

    if (graph_properties.is_symmetric) {
      CUGRAPH_EXPECTS(
        (check_symmetric<vertex_t, store_transposed, multi_gpu>(
          handle,
          raft::device_span<vertex_t const>(edgelist_srcs.data(), edgelist_srcs.size()),
          raft::device_span<vertex_t const>(edgelist_dsts.data(), edgelist_dsts.size()))),
        "Invalid input arguments: graph_properties.is_symmetric is true but the input edge "
        "list is "
        "not symmetric.");
    }

    if (!graph_properties.is_multigraph) {
      CUGRAPH_EXPECTS(
        check_no_parallel_edge(
          handle,
          raft::device_span<vertex_t const>(edgelist_srcs.data(), edgelist_srcs.size()),
          raft::device_span<vertex_t const>(edgelist_dsts.data(), edgelist_dsts.size())),
        "Invalid input arguments: graph_properties.is_multigraph is false but the input edge "
        "list "
        "has parallel edges.");
    }
  }

  // 1. renumber

  std::optional<rmm::device_uvector<vertex_t>> renumber_map_labels{std::nullopt};
  renumber_meta_t<vertex_t, edge_t, multi_gpu> meta{};
  if (renumber) {
    std::tie(renumber_map_labels, meta) = cugraph::renumber_edgelist<vertex_t, edge_t, multi_gpu>(
      handle,
      std::move(vertices),
      edgelist_srcs.data(),
      edgelist_dsts.data(),
      static_cast<edge_t>(edgelist_srcs.size()),
      store_transposed);
  }

  vertex_t num_vertices{};
  if (renumber) {
    num_vertices = static_cast<vertex_t>((*renumber_map_labels).size());
  } else {
    if (vertices) {
      num_vertices = (*vertices).size();
    } else {
      if (edgelist_srcs.size() > 0) {
        num_vertices = 1 + cugraph::detail::compute_maximum_vertex_id(
                             handle.get_stream(), edgelist_srcs, edgelist_dsts);
      } else {
        num_vertices = 0;
      }
    }
  }

  // 2. convert edge list (COO) to the tiled format
  //
  // This is the point of divergence from the CSR pipeline, which calls
  // sort_and_compress_edgelist() here. Record the edge count before the edge
  // list is consumed: the leaf arrays cannot yield it afterwards (R6b).

  auto const num_edges = static_cast<edge_t>(edgelist_srcs.size());

  auto [leaf_offsets, leaves, separators] =
    detail::sort_and_build_leaves<vertex_t, edge_t, store_transposed>(
      handle, std::move(edgelist_srcs), std::move(edgelist_dsts), vertex_t{0}, num_vertices);

  // 3. wt_csr_graph_t constructor

  return std::make_tuple(
    cugraph::wt_csr_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>(
      handle,
      std::move(leaf_offsets),
      std::move(leaves),
      std::move(separators),
      cugraph::wt_csr_graph_meta_t<vertex_t, edge_t, multi_gpu>{
        num_vertices,
        num_edges,
        graph_properties,
        renumber ? std::optional<std::vector<vertex_t>>{meta.segment_offsets} : std::nullopt,
        meta.hypersparse_degree_offsets},
      do_expensive_check),
    std::move(renumber_map_labels));
}

}  // namespace

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::tuple<wt_csr_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::optional<rmm::device_uvector<vertex_t>>>
create_wt_csr_graph_from_edgelist(raft::handle_t const& handle,
                                  std::optional<rmm::device_uvector<vertex_t>>&& vertices,
                                  rmm::device_uvector<vertex_t>&& edgelist_srcs,
                                  rmm::device_uvector<vertex_t>&& edgelist_dsts,
                                  graph_properties_t graph_properties,
                                  bool renumber,
                                  bool do_expensive_check)
{
  static_assert(!multi_gpu, "WT-CSR is single-GPU only.");

  return create_wt_csr_graph_from_edgelist_impl<vertex_t, edge_t, store_transposed, multi_gpu>(
    handle,
    std::move(vertices),
    std::move(edgelist_srcs),
    std::move(edgelist_dsts),
    graph_properties,
    renumber,
    do_expensive_check);
}

}  // namespace cugraph
