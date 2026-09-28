/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Portions of this file are derived from the RAPIDS cuGraph project
 * (Apache-2.0), adapted for the dygraph dynamic adjacency structure.
 */

#pragma once

#include <dygraph/context.hpp>
#include <dygraph/structure/graph.hpp>
#include <dygraph/structure/graph_properties.hpp>
#include <dygraph/structure/storage_tags.hpp>
#include <dygraph/utilities/device_buffer.hpp>
#include <dygraph/utilities/device_span.hpp>

#include <optional>
#include <tuple>

namespace dygraph {

/// Builds a graph from an edge list.
///
/// @param ctx        Execution context.
/// @param vertices   Optional vertex list. Supply it to keep isolated vertices,
///                   which the edge list alone cannot reveal. When `renumber`
///                   is false these must be consecutive integers from 0.
/// @param srcs       Edge sources; consumed.
/// @param dsts       Edge destinations; consumed.
/// @param properties Declarative graph properties. Not enforced — only checked
///                   when `do_expensive_check` is set.
/// @param renumber   Assign internal ids in descending degree order. Strongly
///                   recommended: it is what makes the degree segments
///                   available, and the storage layer uses them.
/// @param do_expensive_check Run O(E log E) validation of the inputs.
///
/// @return The graph and, when renumbering, the map from internal id to
///         external id.
///
/// Construction performs no deduplication and no self-loop removal.
template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          typename Storage = csr_storage_tag>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu, Storage>,
           std::optional<device_buffer<vertex_t>>>
create_graph_from_edgelist(context const& ctx,
                           std::optional<device_buffer<vertex_t>>&& vertices,
                           device_buffer<vertex_t>&& srcs,
                           device_buffer<vertex_t>&& dsts,
                           graph_properties_t properties,
                           bool renumber,
                           bool do_expensive_check = false);

}  // namespace dygraph
