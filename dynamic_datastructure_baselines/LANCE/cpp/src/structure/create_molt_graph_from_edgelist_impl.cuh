/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// The legacy CSR pipeline is included rather than copied: its validation
// helpers are reused verbatim so that both paths reject exactly the same
// inputs, which is what lets the CSR graph serve as an oracle.
#include "structure/create_graph_from_edgelist_impl.cuh"
#include "structure/detail/molt_build.cuh"
#include "structure/detail/structure_utils.cuh"

#include <cugraph/detail/utility_wrappers.hpp>
#include <cugraph/graph_functions.hpp>
#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_graph_functions.hpp>
#include <cugraph/utilities/error.hpp>

#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>

#include <limits>
#include <optional>
#include <tuple>

namespace cugraph {

namespace {

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::enable_if_t<!multi_gpu,
                 std::tuple<molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
                            std::optional<rmm::device_uvector<vertex_t>>>>
create_molt_graph_from_edgelist_impl(raft::handle_t const& handle,
                                     std::optional<rmm::device_uvector<vertex_t>>&& vertices,
                                     rmm::device_uvector<vertex_t>&& edgelist_srcs,
                                     rmm::device_uvector<vertex_t>&& edgelist_dsts,
                                     graph_properties_t graph_properties,
                                     bool renumber,
                                     bool do_expensive_check,
                                     bool inline_low_degree,
                                     bool partition,
                                     bool iceberg,
                                     bool sector)
{
  // Verbatim from create_graph_from_edgelist_impl.cuh and
  // create_wt_csr_graph_from_edgelist_impl.cuh, including the message text: all
  // three paths must reject the same inputs with the same string for the CSR
  // path to be usable as an oracle.
  //
  // There is deliberately no MOLT-specific guard here. Nothing in the descriptor
  // caps the vertex count, the degree or the height (decision A3), so there is
  // no MOLT ceiling to check that CSR does not already have. The one runtime
  // ceiling MOLT does have is the pool's, and it belongs where the counts exist
  // rather than here, which is inside build_molt.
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

  // 2. S1. convert the edge list (COO) to the compressed form, exactly as the
  //    CSR pipeline does — the same call, with the same arguments, including the
  //    mem_frugal_threshold computation below.
  //
  //    This is where MOLT's divergence point differs from WT-CSR's. WT-CSR
  //    diverges at the sort: sort_and_build_leaves() calls thrust::sort itself
  //    and then compresses into leaves (create_wt_csr_graph_from_edgelist_impl
  //    .cuh:109-113). MOLT diverges AFTER the compression, and calls
  //    sort_and_compress_edgelist() whole, for two concrete reasons:
  //
  //      it carries the memory-frugal partitioned sort for inputs above the
  //      threshold, plus a uint32_t major-offset transform that halves the sort
  //      key width when vertex_t is 64-bit and the range fits. Reimplementing
  //      either is how a build path gets quietly slower or wrong on large graphs
  //
  //      MOLT needs both of its outputs anyway. `offsets` is the degree source
  //      for the shape function and the rank source for slot placement, and
  //      `indices` is the array the leaves are filled from. WT-CSR's leaf builder
  //      needs neither, because it derives ranks from the sorted majors it still
  //      holds
  //
  //    The compressed form IS the CSR, so oracle #1 of stage S8 costs nothing to
  //    produce; it is discarded here only because nothing in this function needs
  //    it. Record the edge count before the edge list is consumed: no array in
  //    the finished structure yields it (R6b).

  auto const num_edges = static_cast<edge_t>(edgelist_srcs.size());

  size_t element_size       = sizeof(vertex_t) * 2;
  auto mem_frugal_threshold = std::numeric_limits<size_t>::max();
  {
    auto total_global_mem   = handle.get_device_properties().totalGlobalMem;
    auto constexpr mem_frugal_ratio = 0.25;
    mem_frugal_threshold =
      static_cast<size_t>(static_cast<double>(total_global_mem / element_size) * mem_frugal_ratio);
  }

  rmm::device_uvector<edge_t> offsets(size_t{0}, handle.get_stream());
  rmm::device_uvector<vertex_t> minors(size_t{0}, handle.get_stream());

  std::forward_as_tuple(offsets, minors, std::ignore) =
    detail::sort_and_compress_edgelist<vertex_t, edge_t, store_transposed>(
      handle,
      std::move(edgelist_srcs),
      std::move(edgelist_dsts),
      vertex_t{0},
      std::optional<vertex_t>{std::nullopt},
      num_vertices,
      vertex_t{0},
      num_vertices,
      mem_frugal_threshold);

  // 3. S2-S6. shape, placement, descriptors, leaves, index nodes

  auto [descriptors, pool] = detail::build_molt<vertex_t, edge_t>(handle,
                                                                 std::move(offsets),
                                                                 std::move(minors),
                                                                 num_vertices,
                                                                 inline_low_degree,
                                                                 partition,
                                                                 partition && iceberg,
                                                                 partition && sector);

  // 4. S7. molt_graph_t constructor
  //
  // segment_offsets is dropped rather than forwarded, even when renumbering
  // produced one. MOLT's work partition is the three size classes, which are a
  // placement property rather than a degree binning (item 31, contribution C18),
  // and carrying an unused degree binning would invite a prim to launch over it.
  // See molt_graph_meta_t::segment_offsets.

  return std::make_tuple(
    cugraph::molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>(
      handle,
      std::move(descriptors),
      std::move(pool),
      cugraph::molt_graph_meta_t<vertex_t, edge_t, multi_gpu>{
        num_vertices,
        num_edges,
        graph_properties,
        inline_low_degree,
        partition,
        partition && iceberg,
        partition && sector,
        std::nullopt,
        std::nullopt},
      do_expensive_check),
    std::move(renumber_map_labels));
}

}  // namespace

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::tuple<molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::optional<rmm::device_uvector<vertex_t>>>
create_molt_graph_from_edgelist(raft::handle_t const& handle,
                                std::optional<rmm::device_uvector<vertex_t>>&& vertices,
                                rmm::device_uvector<vertex_t>&& edgelist_srcs,
                                rmm::device_uvector<vertex_t>&& edgelist_dsts,
                                graph_properties_t graph_properties,
                                bool renumber,
                                bool do_expensive_check,
                                bool inline_low_degree,
                                bool partition,
                                bool iceberg,
                                bool sector)
{
  static_assert(!multi_gpu, "MOLT is single-GPU only.");

  return create_molt_graph_from_edgelist_impl<vertex_t, edge_t, store_transposed, multi_gpu>(
    handle,
    std::move(vertices),
    std::move(edgelist_srcs),
    std::move(edgelist_dsts),
    graph_properties,
    renumber,
    do_expensive_check,
    inline_low_degree,
    partition,
    iceberg,
    sector);
}

}  // namespace cugraph
