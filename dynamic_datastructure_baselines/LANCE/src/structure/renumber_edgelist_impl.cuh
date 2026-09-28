/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Portions of this file are derived from the RAPIDS cuGraph project
 * (Apache-2.0), adapted for the dygraph dynamic adjacency structure.
 */

#pragma once

#include <dygraph/context.hpp>
#include <dygraph/structure/graph_properties.hpp>
#include <dygraph/utilities/device_buffer.hpp>
#include <dygraph/utilities/device_span.hpp>
#include <dygraph/utilities/error.hpp>
#include <dygraph/utilities/thrust_policy.cuh>

#include <cuda/atomic>

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/merge.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/unique.h>

#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace dygraph {
namespace detail {

/// Sorted, deduplicated copy of `input`.
template <typename vertex_t>
device_buffer<vertex_t> sorted_unique(context const& ctx, device_span<vertex_t const> input)
{
  device_buffer<vertex_t> out(input.size(), ctx.stream());
  thrust::copy(thrust_policy(ctx), input.begin(), input.end(), out.begin());
  thrust::sort(thrust_policy(ctx), out.begin(), out.end());
  auto const last = thrust::unique(thrust_policy(ctx), out.begin(), out.end());
  out.resize(static_cast<std::size_t>(last - out.begin()));
  return out;
}

/// Union of the two endpoint arrays: every vertex incident to at least one edge.
template <typename vertex_t>
device_buffer<vertex_t> collect_unique_vertices(context const& ctx,
                                                device_span<vertex_t const> majors,
                                                device_span<vertex_t const> minors)
{
  auto unique_majors = sorted_unique(ctx, majors);
  auto unique_minors = sorted_unique(ctx, minors);

  device_buffer<vertex_t> merged(unique_majors.size() + unique_minors.size(), ctx.stream());
  thrust::merge(thrust_policy(ctx),
                unique_majors.begin(),
                unique_majors.end(),
                unique_minors.begin(),
                unique_minors.end(),
                merged.begin());
  auto const last = thrust::unique(thrust_policy(ctx), merged.begin(), merged.end());
  merged.resize(static_cast<std::size_t>(last - merged.begin()));
  return merged;
}

/// Out-degree of each vertex in `sorted_vertices`, counting major endpoints only.
///
/// Major endpoints are what the CSR major axis indexes, so this is the degree
/// that determines a vertex's storage cost and its segment.
template <typename vertex_t, typename edge_t>
device_buffer<edge_t> compute_major_degrees(context const& ctx,
                                            device_span<vertex_t const> sorted_vertices,
                                            device_span<vertex_t const> majors)
{
  device_buffer<edge_t> degrees(sorted_vertices.size(), ctx.stream());
  thrust::fill(thrust_policy(ctx), degrees.begin(), degrees.end(), edge_t{0});

  thrust::for_each(thrust_policy(ctx),
                   majors.begin(),
                   majors.end(),
                   [sorted_vertices,
                    degrees = device_span<edge_t>(degrees.data(), degrees.size())] __device__(
                     vertex_t major) {
                     auto const it = thrust::lower_bound(
                       thrust::seq, sorted_vertices.begin(), sorted_vertices.end(), major);
                     auto const idx = static_cast<std::size_t>(it - sorted_vertices.begin());
                     cuda::atomic_ref<edge_t, cuda::thread_scope_device> counter(degrees[idx]);
                     counter.fetch_add(edge_t{1}, cuda::std::memory_order_relaxed);
                   });

  return degrees;
}

/// Segment boundaries over a descending-degree vertex ordering.
///
/// Returns `segment_offsets_size` entries: 0, the end of the high segment, the
/// end of mid, the end of low (equivalently the start of the zero-degree
/// segment), and a trailing sentinel equal to the vertex count.
template <typename vertex_t, typename edge_t>
std::vector<vertex_t> compute_segment_offsets(context const& ctx,
                                              device_span<edge_t const> degrees_descending)
{
  auto const num_vertices = degrees_descending.size();

  std::vector<edge_t> const host_thresholds{static_cast<edge_t>(mid_degree_threshold),
                                            static_cast<edge_t>(low_degree_threshold),
                                            edge_t{1}};
  auto thresholds = device_buffer<edge_t>::from_host(host_thresholds, ctx.stream());
  device_buffer<vertex_t> boundaries(host_thresholds.size(), ctx.stream());

  // Degrees descend, so `upper_bound` under `greater` yields, for each
  // threshold, the index of the first vertex whose degree falls below it —
  // which is exactly the count of vertices at or above that threshold.
  thrust::upper_bound(thrust_policy(ctx),
                      degrees_descending.begin(),
                      degrees_descending.end(),
                      thresholds.begin(),
                      thresholds.end(),
                      boundaries.begin(),
                      thrust::greater<edge_t>{});

  auto const host_boundaries = boundaries.to_host();

  std::vector<vertex_t> segment_offsets;
  segment_offsets.reserve(segment_offsets_size);
  segment_offsets.push_back(vertex_t{0});
  for (auto b : host_boundaries) {
    segment_offsets.push_back(b);
  }
  segment_offsets.push_back(static_cast<vertex_t>(num_vertices));

  DYGRAPH_EXPECTS(segment_offsets.size() == segment_offsets_size,
                  "segment_offsets has the wrong number of entries");
  return segment_offsets;
}

}  // namespace detail

/// Result of renumbering: the external id of every internal id, plus segments.
template <typename vertex_t, typename edge_t>
struct renumber_result_t {
  /// `renumber_map[i]` is the external id of internal vertex `i`.
  device_buffer<vertex_t> renumber_map;
  std::vector<vertex_t> segment_offsets;
};

/// Rewrites an edge list in place from external to internal vertex ids.
///
/// Internal ids are assigned in descending degree order, so a vertex's id
/// encodes its degree segment and the segment boundaries are contiguous ranges.
/// That ordering is what lets the storage layer pick a representation per
/// vertex without a classification pass of its own.
///
/// The external-to-internal mapping is a sort plus binary search rather than a
/// hash table: O(E log V) instead of O(E), but it removes a dependency and is
/// not the bottleneck next to the edge sort.
template <typename vertex_t, typename edge_t>
renumber_result_t<vertex_t, edge_t> renumber_edgelist(
  context const& ctx,
  std::optional<device_span<vertex_t const>> vertices,
  device_buffer<vertex_t>& majors,
  device_buffer<vertex_t>& minors)
{
  DYGRAPH_EXPECTS(majors.size() == minors.size(),
                  "major and minor arrays must have the same length");

  // 1. The vertex set: taken from the caller when given (so isolated vertices
  //    survive), otherwise inferred from the endpoints.
  device_buffer<vertex_t> sorted_vertices(0, ctx.stream());
  if (vertices) {
    sorted_vertices = detail::sorted_unique(ctx, *vertices);
    DYGRAPH_EXPECTS(sorted_vertices.size() == (*vertices).size(),
                    "the vertex list must not contain duplicates");
  } else {
    sorted_vertices = detail::collect_unique_vertices<vertex_t>(
      ctx, majors.view(), minors.view());
  }
  auto const num_vertices = sorted_vertices.size();

  // 2. Degree of each vertex, then order vertices by descending degree.
  auto degrees = detail::compute_major_degrees<vertex_t, edge_t>(
    ctx, sorted_vertices.view(), majors.view());

  // Stable so that renumbering is reproducible run to run: ties break by
  // ascending external id, which matters when comparing backends.
  thrust::stable_sort_by_key(thrust_policy(ctx),
                             degrees.begin(),
                             degrees.end(),
                             sorted_vertices.begin(),
                             thrust::greater<edge_t>{});

  auto segment_offsets =
    detail::compute_segment_offsets<vertex_t, edge_t>(ctx, degrees.view());

  // `sorted_vertices` is now the renumber map: index = internal id.
  auto renumber_map = std::move(sorted_vertices);

  // 3. Invert it. Sorting (external, internal) pairs by external id gives a
  //    lookup table a binary search can use.
  device_buffer<vertex_t> lookup_keys(num_vertices, ctx.stream());
  thrust::copy(
    thrust_policy(ctx), renumber_map.begin(), renumber_map.end(), lookup_keys.begin());

  device_buffer<vertex_t> lookup_values(num_vertices, ctx.stream());
  thrust::sequence(thrust_policy(ctx), lookup_values.begin(), lookup_values.end(), vertex_t{0});

  thrust::sort_by_key(
    thrust_policy(ctx), lookup_keys.begin(), lookup_keys.end(), lookup_values.begin());

  // 4. Rewrite both endpoint arrays in place.
  auto const keys   = device_span<vertex_t const>(lookup_keys.data(), lookup_keys.size());
  auto const values = device_span<vertex_t const>(lookup_values.data(), lookup_values.size());

  auto to_internal = [keys, values] __device__(vertex_t external) {
    auto const it = thrust::lower_bound(thrust::seq, keys.begin(), keys.end(), external);
    return values[static_cast<std::size_t>(it - keys.begin())];
  };

  thrust::transform(thrust_policy(ctx), majors.begin(), majors.end(), majors.begin(), to_internal);
  thrust::transform(thrust_policy(ctx), minors.begin(), minors.end(), minors.begin(), to_internal);

  return renumber_result_t<vertex_t, edge_t>{std::move(renumber_map), std::move(segment_offsets)};
}

}  // namespace dygraph
