/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Portions of this file are derived from the RAPIDS cuGraph project
 * (Apache-2.0), adapted for the dygraph dynamic adjacency structure.
 */

#pragma once

#include <dygraph/context.hpp>
#include <dygraph/utilities/device_buffer.hpp>
#include <dygraph/utilities/device_span.hpp>
#include <dygraph/utilities/error.hpp>
#include <dygraph/utilities/thrust_policy.cuh>

#include <thrust/binary_search.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sort.h>

#include <tuple>
#include <utility>

namespace dygraph {
namespace detail {

/// Builds CSR row pointers from a *sorted* major array.
///
/// Because the majors are already sorted, the row pointers are exactly the
/// upper bound of each vertex id within them — no per-row counting and no
/// prefix sum. `offsets[v + 1] - offsets[v]` is then the degree of `v`.
template <typename edge_t, typename VertexIterator>
device_buffer<edge_t> compute_sparse_offsets(context const& ctx,
                                             VertexIterator major_first,
                                             VertexIterator major_last,
                                             typename thrust::iterator_traits<VertexIterator>::value_type major_range_first,
                                             typename thrust::iterator_traits<VertexIterator>::value_type major_range_last)
{
  auto const num_majors = static_cast<std::size_t>(major_range_last - major_range_first);
  device_buffer<edge_t> offsets(num_majors + 1, ctx.stream());

  // Async memset rather than set_element: the latter synchronizes.
  DYGRAPH_CUDA_TRY(cudaMemsetAsync(offsets.data(), 0, sizeof(edge_t), ctx.stream()));
  thrust::upper_bound(thrust_policy(ctx),
                      major_first,
                      major_last,
                      thrust::make_counting_iterator(major_range_first),
                      thrust::make_counting_iterator(major_range_last),
                      offsets.data() + 1);

  return offsets;
}

/// Sorts a COO edge list and compresses it to CSR.
///
/// The single lexicographic sort on `(major, minor)` does double duty: it
/// groups edges by row *and* leaves each neighbour list sorted by destination.
/// Both backends depend on that second property — CSR for binary search, the
/// tiled backend for chunking runs into leaves with valid separator keys.
///
/// No deduplication and no self-loop removal: `graph_properties_t` is
/// declarative, and enforcing it here would silently change the caller's graph.
///
/// Consumes both input arrays; `indices` is moved out of `minors` rather than
/// copied.
template <typename vertex_t, typename edge_t>
std::tuple<device_buffer<edge_t>, device_buffer<vertex_t>> sort_and_compress_edgelist(
  context const& ctx,
  device_buffer<vertex_t>&& majors,
  device_buffer<vertex_t>&& minors,
  vertex_t major_range_first,
  vertex_t major_range_last)
{
  DYGRAPH_EXPECTS(majors.size() == minors.size(),
                  "major and minor arrays must have the same length");

  auto edge_first = thrust::make_zip_iterator(majors.begin(), minors.begin());
  thrust::sort(thrust_policy(ctx), edge_first, edge_first + majors.size());

  auto offsets = compute_sparse_offsets<edge_t>(
    ctx, majors.begin(), majors.end(), major_range_first, major_range_last);

  majors.clear();
  auto indices = std::move(minors);

  return std::make_tuple(std::move(offsets), std::move(indices));
}

}  // namespace detail
}  // namespace dygraph
