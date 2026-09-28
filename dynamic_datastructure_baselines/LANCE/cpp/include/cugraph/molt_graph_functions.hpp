/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cugraph/graph_view.hpp>
#include <cugraph/molt_graph.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>

#include <optional>
#include <tuple>

namespace cugraph {

/**
 * @brief Construct a MOLT graph from an edge list.
 *
 * Mirrors create_graph_from_edgelist() and shares its front half verbatim: the
 * same validation, the same renumbering, and then the same
 * detail::sort_and_compress_edgelist() — the sort AND the compression, not the
 * sort alone.
 *
 * The point of divergence is therefore AFTER the compression rather than at it,
 * which is where create_wt_csr_graph_from_edgelist() diverges. Both of the
 * compressed outputs are used: `offsets` supplies every vertex's degree and
 * every edge's rank within its vertex, and `indices` is the array the leaves are
 * filled from. What follows is per-vertex shape, per-class placement,
 * descriptors, leaves and index nodes (see detail::build_molt).
 *
 * Per-edge properties are not carried yet, for the reason WT-CSR gives: with
 * padded blocks an external property array inherits the padding. MOLT makes the
 * eventual answer easier rather than harder, since a (block, slot) pair is a
 * stable edge identity (item 66), but until that is designed this takes none.
 *
 * @p iceberg gives every key a second candidate bucket within its level instead
 * of only the next one along, so a full home bucket costs one independent probe
 * rather than a walk through buckets that are full for the same reason it was.
 * Ignored unless @p partition. It decides WHERE a key lives, so it travels with
 * the graph and every later read and insert must agree with it —
 * see molt_next_bucket.
 *
 * @return `(graph, renumber_map)`; the renumber map is valid only if @p renumber.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::tuple<molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>,
           std::optional<rmm::device_uvector<vertex_t>>>
create_molt_graph_from_edgelist(raft::handle_t const& handle,
                                std::optional<rmm::device_uvector<vertex_t>>&& vertices,
                                rmm::device_uvector<vertex_t>&& edgelist_srcs,
                                rmm::device_uvector<vertex_t>&& edgelist_dsts,
                                graph_properties_t graph_properties,
                                bool renumber,
                                bool do_expensive_check = false,
                                bool inline_low_degree  = false,
                                bool partition          = false,
                                bool iceberg            = false,
                                bool sector             = false);

/**
 * @brief Insert a batch of edges into a MOLT graph.
 *
 * One warp owns one source (item 45j), so a leaf is never split twice in the
 * same launch and the split-claim bit is uncontended.
 *
 * @p unique_pairs  keep one copy of each (src, dst) in the incoming list.
 * @p skip_present  do not apply an edge the graph already has (has_key).
 * False means the caller already cleaned the batch; the kernel still sorts by
 * source so one warp can own it. Item 13 needs both true.
 *
 * @p skip_present defaults true because a partitioned major cannot detect a
 * duplicate on its own: the level has room for a second copy of the key, so an
 * uncaught duplicate is emitted twice by scan. It costs a lookup per key, so a
 * caller whose batch is already disjoint should pass false.
 *
 * @p srcs and @p dsts are borrowed; the caller keeps them. Returns the number
 * of edges that made a 0->1 mask transition (or all keys if skip_present is
 * false).
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
edge_t molt_insert_edges(raft::handle_t const& handle,
                         molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>& graph,
                         raft::device_span<vertex_t const> srcs,
                         raft::device_span<vertex_t const> dsts,
                         bool do_expensive_check = false,
                         bool unique_pairs       = false,
                         bool skip_present       = true);

}  // namespace cugraph
