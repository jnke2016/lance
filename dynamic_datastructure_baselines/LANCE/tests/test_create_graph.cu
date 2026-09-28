/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "testing.hpp"

#include <cugraph/context.hpp>
#include <cugraph/structure/graph_functions.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

using namespace cugraph;

namespace {

template <typename T>
std::vector<T> to_host(device_span<T const> span, cudaStream_t stream)
{
  std::vector<T> host(span.size());
  if (!span.empty()) {
    CUGRAPH_CUDA_TRY(cudaMemcpyAsync(
      host.data(), span.data(), span.size() * sizeof(T), cudaMemcpyDeviceToHost, stream));
    CUGRAPH_CUDA_TRY(cudaStreamSynchronize(stream));
  }
  return host;
}

/// Convenience: build an int32 edge list on device.
std::tuple<device_buffer<int32_t>, device_buffer<int32_t>> make_edgelist(
  context const& ctx, std::vector<int32_t> const& srcs, std::vector<int32_t> const& dsts)
{
  return std::make_tuple(device_buffer<int32_t>::from_host(srcs, ctx.stream()),
                         device_buffer<int32_t>::from_host(dsts, ctx.stream()));
}

}  // namespace

CUGRAPH_TEST(csr_from_edgelist_without_renumbering)
{
  context ctx;
  auto [srcs, dsts] = make_edgelist(ctx, {0, 0, 1, 2, 3}, {1, 2, 2, 3, 0});

  auto [graph, renumber_map] =
    create_graph_from_edgelist<int32_t, int32_t, false, false>(ctx,
                                                              std::nullopt,
                                                              std::move(srcs),
                                                              std::move(dsts),
                                                              graph_properties_t{false, false},
                                                              /*renumber=*/false,
                                                              /*do_expensive_check=*/true);

  CHECK_TRUE(!renumber_map.has_value());
  CHECK_EQ(graph.number_of_vertices(), 4);
  CHECK_EQ(graph.number_of_edges(), 5);

  auto const view      = graph.view();
  auto const partition = view.local_edge_partition_view();
  auto const offsets   = to_host(partition.offsets(), ctx.stream());
  auto const indices   = to_host(partition.indices(), ctx.stream());

  std::vector<int32_t> const expected_offsets{0, 2, 3, 4, 5};
  std::vector<int32_t> const expected_indices{1, 2, 2, 3, 0};
  CHECK_TRUE(offsets == expected_offsets);
  CHECK_TRUE(indices == expected_indices);
}

CUGRAPH_TEST(neighbor_lists_are_sorted_by_destination)
{
  context ctx;
  // Destinations deliberately out of order within row 0.
  auto [srcs, dsts] = make_edgelist(ctx, {0, 0, 0, 0}, {3, 1, 2, 0});

  auto [graph, unused] =
    create_graph_from_edgelist<int32_t, int32_t, false, false>(ctx,
                                                              std::nullopt,
                                                              std::move(srcs),
                                                              std::move(dsts),
                                                              graph_properties_t{false, false},
                                                              /*renumber=*/false);
  static_cast<void>(unused);

  auto const view    = graph.view();
  auto const indices = to_host(view.local_edge_partition_view().indices(), ctx.stream());

  // Both backends depend on this: CSR for binary search, the tiled backend for
  // deriving valid leaf separator keys.
  CHECK_TRUE(std::is_sorted(indices.begin(), indices.end()));
}

CUGRAPH_TEST(renumbering_orders_vertices_by_descending_degree)
{
  context ctx;
  // Degrees: 10 -> 3, 20 -> 1, 50 -> 1, and 30/40/60 are destinations only.
  auto [srcs, dsts] = make_edgelist(ctx, {10, 10, 10, 20, 50}, {20, 30, 40, 30, 60});

  auto [graph, renumber_map] =
    create_graph_from_edgelist<int32_t, int32_t, false, false>(ctx,
                                                              std::nullopt,
                                                              std::move(srcs),
                                                              std::move(dsts),
                                                              graph_properties_t{false, false},
                                                              /*renumber=*/true);

  CHECK_EQ(graph.number_of_vertices(), 6);
  CHECK_EQ(graph.number_of_edges(), 5);
  CHECK_TRUE(renumber_map.has_value());

  // Ties break by ascending external id because the degree sort is stable,
  // which is what makes renumbering reproducible across runs.
  auto const map = (*renumber_map).to_host();
  std::vector<int32_t> const expected_map{10, 20, 50, 30, 40, 60};
  CHECK_TRUE(map == expected_map);

  auto const view    = graph.view();
  auto const offsets = to_host(view.local_edge_partition_view().offsets(), ctx.stream());
  std::vector<int32_t> const expected_offsets{0, 3, 4, 5, 5, 5, 5};
  CHECK_TRUE(offsets == expected_offsets);

  // Degrees must be non-increasing in internal id order.
  for (std::size_t i = 1; i + 1 < offsets.size(); ++i) {
    auto const prev = offsets[i] - offsets[i - 1];
    auto const cur  = offsets[i + 1] - offsets[i];
    CHECK_TRUE(prev >= cur);
  }
}

CUGRAPH_TEST(segment_offsets_bracket_the_degree_bins)
{
  context ctx;
  auto [srcs, dsts] = make_edgelist(ctx, {10, 10, 10, 20, 50}, {20, 30, 40, 30, 60});

  auto [graph, renumber_map] =
    create_graph_from_edgelist<int32_t, int32_t, false, false>(ctx,
                                                              std::nullopt,
                                                              std::move(srcs),
                                                              std::move(dsts),
                                                              graph_properties_t{false, false},
                                                              /*renumber=*/true);

  auto const view     = graph.view();
  auto const segments = view.local_edge_partition_segment_offsets();
  CHECK_TRUE(segments.has_value());
  CHECK_EQ((*segments).size(), detail::segment_offsets_size);

  // No vertex reaches the mid or high thresholds here, so those segments are
  // empty; three vertices have degree >= 1; the rest are isolated.
  std::vector<int32_t> const expected{0, 0, 0, 3, 6};
  CHECK_TRUE(*segments == expected);

  CHECK_TRUE(std::is_sorted((*segments).begin(), (*segments).end()));
  CHECK_EQ((*segments).back(), graph.number_of_vertices());
}

CUGRAPH_TEST(explicit_vertex_list_preserves_isolated_vertices)
{
  context ctx;
  auto [srcs, dsts] = make_edgelist(ctx, {0, 1}, {1, 2});
  // Vertices 3 and 4 appear in no edge and must survive construction.
  auto vertices = device_buffer<int32_t>::from_host({0, 1, 2, 3, 4}, ctx.stream());

  auto [graph, renumber_map] =
    create_graph_from_edgelist<int32_t, int32_t, false, false>(ctx,
                                                              std::move(vertices),
                                                              std::move(srcs),
                                                              std::move(dsts),
                                                              graph_properties_t{false, false},
                                                              /*renumber=*/true,
                                                              /*do_expensive_check=*/true);

  CHECK_EQ(graph.number_of_vertices(), 5);
  CHECK_EQ(graph.number_of_edges(), 2);
}

CUGRAPH_TEST(store_transposed_indexes_by_destination)
{
  context ctx;
  auto [srcs, dsts] = make_edgelist(ctx, {0, 1, 2}, {3, 3, 3});

  // CSC: vertex 3 becomes the major with in-degree 3.
  auto [graph, unused] =
    create_graph_from_edgelist<int32_t, int32_t, true, false>(ctx,
                                                             std::nullopt,
                                                             std::move(srcs),
                                                             std::move(dsts),
                                                             graph_properties_t{false, false},
                                                             /*renumber=*/false);
  static_cast<void>(unused);

  auto const view    = graph.view();
  auto const offsets = to_host(view.local_edge_partition_view().offsets(), ctx.stream());
  std::vector<int32_t> const expected_offsets{0, 0, 0, 0, 3};
  CHECK_TRUE(offsets == expected_offsets);
}

CUGRAPH_TEST(construction_does_not_deduplicate)
{
  context ctx;
  auto [srcs, dsts] = make_edgelist(ctx, {0, 0, 0}, {1, 1, 1});

  // graph_properties_t is declarative: a multigraph keeps its parallel edges.
  auto [graph, unused] =
    create_graph_from_edgelist<int32_t, int32_t, false, false>(ctx,
                                                              std::nullopt,
                                                              std::move(srcs),
                                                              std::move(dsts),
                                                              graph_properties_t{false, true},
                                                              /*renumber=*/false);
  static_cast<void>(unused);

  CHECK_EQ(graph.number_of_edges(), 3);
}

CUGRAPH_TEST(expensive_check_rejects_parallel_edges_in_a_simple_graph)
{
  context ctx;
  auto [srcs, dsts] = make_edgelist(ctx, {0, 0}, {1, 1});

  CHECK_THROWS(create_graph_from_edgelist<int32_t, int32_t, false, false>(
    ctx,
    std::nullopt,
    std::move(srcs),
    std::move(dsts),
    graph_properties_t{false, /*is_multigraph=*/false},
    /*renumber=*/false,
    /*do_expensive_check=*/true));
}

CUGRAPH_TEST(mismatched_endpoint_arrays_are_rejected)
{
  context ctx;
  auto srcs = device_buffer<int32_t>::from_host({0, 1, 2}, ctx.stream());
  auto dsts = device_buffer<int32_t>::from_host({1, 2}, ctx.stream());

  CHECK_THROWS(create_graph_from_edgelist<int32_t, int32_t, false, false>(
    ctx,
    std::nullopt,
    std::move(srcs),
    std::move(dsts),
    graph_properties_t{false, false},
    /*renumber=*/false));
}

CUGRAPH_TEST(empty_edgelist_yields_an_empty_graph)
{
  context ctx;
  auto [srcs, dsts] = make_edgelist(ctx, {}, {});

  auto [graph, unused] =
    create_graph_from_edgelist<int32_t, int32_t, false, false>(ctx,
                                                              std::nullopt,
                                                              std::move(srcs),
                                                              std::move(dsts),
                                                              graph_properties_t{false, false},
                                                              /*renumber=*/false);
  static_cast<void>(unused);

  CHECK_EQ(graph.number_of_vertices(), 0);
  CHECK_EQ(graph.number_of_edges(), 0);
}
