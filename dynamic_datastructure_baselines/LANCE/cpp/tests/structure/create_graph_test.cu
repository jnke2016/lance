/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cugraph/graph_functions.hpp>

#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace {

template <typename T>
rmm::device_uvector<T> to_device(std::vector<T> const& host, raft::handle_t const& handle)
{
  rmm::device_uvector<T> out(host.size(), handle.get_stream());
  if (!host.empty()) {
    raft::update_device(out.data(), host.data(), host.size(), handle.get_stream());
    handle.sync_stream();
  }
  return out;
}

template <typename T>
std::vector<T> to_host(raft::device_span<T const> span, raft::handle_t const& handle)
{
  std::vector<T> host(span.size());
  if (!span.empty()) {
    raft::update_host(host.data(), span.data(), span.size(), handle.get_stream());
    handle.sync_stream();
  }
  return host;
}

template <typename T>
std::vector<T> to_host(rmm::device_uvector<T> const& v, raft::handle_t const& handle)
{
  std::vector<T> host(v.size());
  if (!v.empty()) {
    raft::update_host(host.data(), v.data(), v.size(), handle.get_stream());
    handle.sync_stream();
  }
  return host;
}

}  // namespace

TEST(CreateGraph, CsrFromEdgelistWithoutRenumbering)
{
  raft::handle_t handle{};

  auto srcs = to_device<int32_t>({0, 0, 1, 2, 3}, handle);
  auto dsts = to_device<int32_t>({1, 2, 2, 3, 0}, handle);

  auto [graph, renumber_map] = cugraph::create_graph_from_edgelist<int32_t, int32_t, false, false>(
    handle,
    std::nullopt,
    std::move(srcs),
    std::move(dsts),
    cugraph::graph_properties_t{false, false},
    false,
    true);

  ASSERT_FALSE(renumber_map.has_value());
  ASSERT_EQ(graph.number_of_vertices(), 4);
  ASSERT_EQ(graph.number_of_edges(), 5);

  auto const view      = graph.view();
  auto const partition = view.local_edge_partition_view();

  auto const offsets = to_host<int32_t>(partition.offsets(), handle);
  auto const indices = to_host<int32_t>(partition.indices(), handle);

  EXPECT_EQ(offsets, (std::vector<int32_t>{0, 2, 3, 4, 5}));
  EXPECT_EQ(indices, (std::vector<int32_t>{1, 2, 2, 3, 0}));
}

TEST(CreateGraph, NeighborListsAreSortedByDestination)
{
  raft::handle_t handle{};

  // Destinations deliberately out of order within row 0.
  auto srcs = to_device<int32_t>({0, 0, 0, 0}, handle);
  auto dsts = to_device<int32_t>({3, 1, 2, 0}, handle);

  auto [graph, renumber_map] = cugraph::create_graph_from_edgelist<int32_t, int32_t, false, false>(
    handle,
    std::nullopt,
    std::move(srcs),
    std::move(dsts),
    cugraph::graph_properties_t{false, false},
    false);

  auto const view = graph.view();
  auto const indices = to_host<int32_t>(view.local_edge_partition_view().indices(), handle);

  // Both backends rely on this: CSR for binary search, the tiled backend for
  // deriving valid leaf separator keys.
  EXPECT_TRUE(std::is_sorted(indices.begin(), indices.end()));
}

TEST(CreateGraph, RenumberingOrdersVerticesByDescendingDegree)
{
  raft::handle_t handle{};

  // Degrees: 10 -> 3, 20 -> 1, 50 -> 1; 30, 40, 60 are destinations only.
  auto srcs = to_device<int32_t>({10, 10, 10, 20, 50}, handle);
  auto dsts = to_device<int32_t>({20, 30, 40, 30, 60}, handle);

  auto [graph, renumber_map] = cugraph::create_graph_from_edgelist<int32_t, int32_t, false, false>(
    handle,
    std::nullopt,
    std::move(srcs),
    std::move(dsts),
    cugraph::graph_properties_t{false, false},
    true);

  ASSERT_EQ(graph.number_of_vertices(), 6);
  ASSERT_EQ(graph.number_of_edges(), 5);
  ASSERT_TRUE(renumber_map.has_value());

  // The degree sort is unstable, so vertices of equal degree may land in either
  // order. Assert the ordering invariant rather than one particular permutation.
  auto const map = to_host<int32_t>(*renumber_map, handle);

  EXPECT_EQ(map[0], 10);  // the only degree-3 vertex

  std::vector<int32_t> degree_one{map[1], map[2]};
  std::sort(degree_one.begin(), degree_one.end());
  EXPECT_EQ(degree_one, (std::vector<int32_t>{20, 50}));

  std::vector<int32_t> isolated{map[3], map[4], map[5]};
  std::sort(isolated.begin(), isolated.end());
  EXPECT_EQ(isolated, (std::vector<int32_t>{30, 40, 60}));

  auto const view    = graph.view();
  auto const offsets = to_host<int32_t>(view.local_edge_partition_view().offsets(), handle);
  EXPECT_EQ(offsets, (std::vector<int32_t>{0, 3, 4, 5, 5, 5, 5}));

  // Degrees must be non-increasing in internal ID order.
  for (size_t i = 1; i + 1 < offsets.size(); ++i) {
    EXPECT_GE(offsets[i] - offsets[i - 1], offsets[i + 1] - offsets[i]);
  }
}

TEST(CreateGraph, SegmentOffsetsBracketTheDegreeBins)
{
  raft::handle_t handle{};

  auto srcs = to_device<int32_t>({10, 10, 10, 20, 50}, handle);
  auto dsts = to_device<int32_t>({20, 30, 40, 30, 60}, handle);

  auto [graph, renumber_map] = cugraph::create_graph_from_edgelist<int32_t, int32_t, false, false>(
    handle,
    std::nullopt,
    std::move(srcs),
    std::move(dsts),
    cugraph::graph_properties_t{false, false},
    true);

  auto const view     = graph.view();
  auto const segments = view.local_edge_partition_segment_offsets();

  ASSERT_TRUE(segments.has_value());
  ASSERT_EQ((*segments).size(), cugraph::detail::segment_offsets_size);

  // No vertex reaches the mid or high threshold here, so those segments are
  // empty; three vertices have degree >= 1 and the rest are isolated.
  EXPECT_EQ(*segments, (std::vector<int32_t>{0, 0, 0, 3, 6}));
  EXPECT_TRUE(std::is_sorted((*segments).begin(), (*segments).end()));
  EXPECT_EQ((*segments).back(), graph.number_of_vertices());
}

TEST(CreateGraph, ExplicitVertexListPreservesIsolatedVertices)
{
  raft::handle_t handle{};

  auto srcs = to_device<int32_t>({0, 1}, handle);
  auto dsts = to_device<int32_t>({1, 2}, handle);
  // Vertices 3 and 4 appear in no edge and must survive construction.
  auto vertices = to_device<int32_t>({0, 1, 2, 3, 4}, handle);

  auto [graph, renumber_map] = cugraph::create_graph_from_edgelist<int32_t, int32_t, false, false>(
    handle,
    std::move(vertices),
    std::move(srcs),
    std::move(dsts),
    cugraph::graph_properties_t{false, false},
    true,
    true);

  EXPECT_EQ(graph.number_of_vertices(), 5);
  EXPECT_EQ(graph.number_of_edges(), 2);
}

TEST(CreateGraph, StoreTransposedIndexesByDestination)
{
  raft::handle_t handle{};

  auto srcs = to_device<int32_t>({0, 1, 2}, handle);
  auto dsts = to_device<int32_t>({3, 3, 3}, handle);

  // CSC: vertex 3 becomes the major, with in-degree 3.
  auto [graph, renumber_map] = cugraph::create_graph_from_edgelist<int32_t, int32_t, true, false>(
    handle,
    std::nullopt,
    std::move(srcs),
    std::move(dsts),
    cugraph::graph_properties_t{false, false},
    false);

  auto const view    = graph.view();
  auto const offsets = to_host<int32_t>(view.local_edge_partition_view().offsets(), handle);
  EXPECT_EQ(offsets, (std::vector<int32_t>{0, 0, 0, 0, 3}));
}

TEST(CreateGraph, ConstructionDoesNotDeduplicate)
{
  raft::handle_t handle{};

  auto srcs = to_device<int32_t>({0, 0, 0}, handle);
  auto dsts = to_device<int32_t>({1, 1, 1}, handle);

  // graph_properties_t is declarative: a multigraph keeps its parallel edges.
  auto [graph, renumber_map] = cugraph::create_graph_from_edgelist<int32_t, int32_t, false, false>(
    handle,
    std::nullopt,
    std::move(srcs),
    std::move(dsts),
    cugraph::graph_properties_t{false, true},
    false);

  EXPECT_EQ(graph.number_of_edges(), 3);
}

TEST(CreateGraph, ExpensiveCheckRejectsParallelEdgesInASimpleGraph)
{
  raft::handle_t handle{};

  auto srcs = to_device<int32_t>({0, 0}, handle);
  auto dsts = to_device<int32_t>({1, 1}, handle);

  EXPECT_THROW(
    {
      auto result = cugraph::create_graph_from_edgelist<int32_t, int32_t, false, false>(
        handle,
        std::nullopt,
        std::move(srcs),
        std::move(dsts),
        cugraph::graph_properties_t{false, false},
        false,
        true);
    },
    cugraph::logic_error);
}

TEST(CreateGraph, MismatchedEndpointArraysAreRejected)
{
  raft::handle_t handle{};

  auto srcs = to_device<int32_t>({0, 1, 2}, handle);
  auto dsts = to_device<int32_t>({1, 2}, handle);

  EXPECT_THROW(
    {
      auto result = cugraph::create_graph_from_edgelist<int32_t, int32_t, false, false>(
        handle,
        std::nullopt,
        std::move(srcs),
        std::move(dsts),
        cugraph::graph_properties_t{false, false},
        false);
    },
    cugraph::logic_error);
}

TEST(CreateGraph, EmptyEdgelistYieldsAnEmptyGraph)
{
  raft::handle_t handle{};

  auto srcs = to_device<int32_t>({}, handle);
  auto dsts = to_device<int32_t>({}, handle);

  auto [graph, renumber_map] = cugraph::create_graph_from_edgelist<int32_t, int32_t, false, false>(
    handle,
    std::nullopt,
    std::move(srcs),
    std::move(dsts),
    cugraph::graph_properties_t{false, false},
    false);

  EXPECT_EQ(graph.number_of_vertices(), 0);
  EXPECT_EQ(graph.number_of_edges(), 0);
}
