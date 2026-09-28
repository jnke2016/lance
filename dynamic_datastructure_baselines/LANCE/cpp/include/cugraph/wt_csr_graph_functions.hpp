/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cugraph/graph_view.hpp>
#include <cugraph/wt_csr_graph.hpp>

#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>

#include <optional>
#include <tuple>

namespace cugraph {

/**
 * @brief Construct a WT-CSR graph from an edge list.
 *
 * Mirrors create_graph_from_edgelist() and shares its front half verbatim:
 * the same validation, the same renumbering, and the same lexicographic sort.
 * The two diverge only at compression, where this emits leaves instead of row
 * pointers (see detail::sort_and_build_leaves).
 *
 * Per-edge properties are not carried yet: with padded leaves an external
 * property array inherits the padding, which is the dominant memory risk for
 * this layout (R11b). Until that is designed, this takes none.
 *
 * @return `(graph, renumber_map)`; the renumber map is valid only if @p renumber.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::tuple<wt_csr_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::optional<rmm::device_uvector<vertex_t>>>
create_wt_csr_graph_from_edgelist(raft::handle_t const& handle,
                                  std::optional<rmm::device_uvector<vertex_t>>&& vertices,
                                  rmm::device_uvector<vertex_t>&& edgelist_srcs,
                                  rmm::device_uvector<vertex_t>&& edgelist_dsts,
                                  graph_properties_t graph_properties,
                                  bool renumber,
                                  bool do_expensive_check = false);

}  // namespace cugraph
