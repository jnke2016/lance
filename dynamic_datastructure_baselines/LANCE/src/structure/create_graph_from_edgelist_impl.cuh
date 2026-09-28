/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Portions of this file are derived from the RAPIDS cuGraph project
 * (Apache-2.0), adapted for the cugraph dynamic adjacency structure.
 */

#pragma once

#include "renumber_edgelist_impl.cuh"
#include "detail/structure_utils.cuh"

#include <cugraph/structure/graph_functions.hpp>
#include <cugraph/utilities/thrust_policy.cuh>

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/functional.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/logical.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace cugraph {
namespace detail {

/// One past the largest id appearing in either endpoint array.
template <typename vertex_t>
vertex_t compute_number_of_vertices(context const& ctx,
                                    device_span<vertex_t const> srcs,
                                    device_span<vertex_t const> dsts)
{
  if (srcs.empty()) { return vertex_t{0}; }

  auto const max_src =
    thrust::reduce(thrust_policy(ctx),
                   srcs.begin(),
                   srcs.end(),
                   std::numeric_limits<vertex_t>::lowest(),
                   thrust::maximum<vertex_t>{});
  auto const max_dst =
    thrust::reduce(thrust_policy(ctx),
                   dsts.begin(),
                   dsts.end(),
                   std::numeric_limits<vertex_t>::lowest(),
                   thrust::maximum<vertex_t>{});
  ctx.synchronize();

  return static_cast<vertex_t>(std::max(max_src, max_dst)) + vertex_t{1};
}

/// Validates the edge list. Only invoked under `do_expensive_check`.
template <typename vertex_t>
void expensive_check_edgelist(context const& ctx,
                              std::optional<device_span<vertex_t const>> vertices,
                              device_span<vertex_t const> srcs,
                              device_span<vertex_t const> dsts,
                              bool renumber)
{
  if (vertices) {
    auto sorted = sorted_unique<vertex_t>(ctx, *vertices);
    CUGRAPH_EXPECTS(sorted.size() == (*vertices).size(),
                    "the vertex list must not contain duplicates");

    if (!renumber) {
      auto const host = sorted.to_host();
      for (std::size_t i = 0; i < host.size(); ++i) {
        CUGRAPH_EXPECTS(host[i] == static_cast<vertex_t>(i),
                        "without renumbering, vertex ids must be consecutive from 0");
      }
    }

    // Every endpoint must appear in the vertex list.
    auto const keys = device_span<vertex_t const>(sorted.data(), sorted.size());
    auto const in_set = [keys] __device__(vertex_t v) {
      return thrust::binary_search(thrust::seq, keys.begin(), keys.end(), v);
    };
    CUGRAPH_EXPECTS(thrust::all_of(thrust_policy(ctx), srcs.begin(), srcs.end(), in_set),
                    "every edge source must appear in the vertex list");
    CUGRAPH_EXPECTS(thrust::all_of(thrust_policy(ctx), dsts.begin(), dsts.end(), in_set),
                    "every edge destination must appear in the vertex list");
    ctx.synchronize();
  } else if (!renumber) {
    auto const non_negative = [] __device__(vertex_t v) { return v >= vertex_t{0}; };
    CUGRAPH_EXPECTS(thrust::all_of(thrust_policy(ctx), srcs.begin(), srcs.end(), non_negative),
                    "vertex ids must be non-negative");
    CUGRAPH_EXPECTS(thrust::all_of(thrust_policy(ctx), dsts.begin(), dsts.end(), non_negative),
                    "vertex ids must be non-negative");
    ctx.synchronize();
  }
}

/// Confirms no (src, dst) pair repeats. Sorts a copy, so it is not cheap.
template <typename vertex_t>
void check_no_parallel_edge(context const& ctx,
                            device_span<vertex_t const> srcs,
                            device_span<vertex_t const> dsts)
{
  device_buffer<vertex_t> s(srcs.size(), ctx.stream());
  device_buffer<vertex_t> d(dsts.size(), ctx.stream());
  thrust::copy(thrust_policy(ctx), srcs.begin(), srcs.end(), s.begin());
  thrust::copy(thrust_policy(ctx), dsts.begin(), dsts.end(), d.begin());

  auto edge_first = thrust::make_zip_iterator(s.begin(), d.begin());
  thrust::sort(thrust_policy(ctx), edge_first, edge_first + s.size());
  auto const last = thrust::unique(thrust_policy(ctx), edge_first, edge_first + s.size());
  ctx.synchronize();

  CUGRAPH_EXPECTS(static_cast<std::size_t>(last - edge_first) == s.size(),
                  "is_multigraph is false but the edge list contains parallel edges");
}

}  // namespace detail

template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          typename Storage>
std::tuple<graph_t<vertex_t, edge_t, store_transposed, multi_gpu, Storage>,
           std::optional<device_buffer<vertex_t>>>
create_graph_from_edgelist(context const& ctx,
                           std::optional<device_buffer<vertex_t>>&& vertices,
                           device_buffer<vertex_t>&& srcs,
                           device_buffer<vertex_t>&& dsts,
                           graph_properties_t properties,
                           bool renumber,
                           bool do_expensive_check)
{
  static_assert(!multi_gpu, "only single-GPU construction is implemented");
  static_assert(std::is_same_v<Storage, csr_storage_tag>,
                "only the CSR backend is implemented so far");

  // --- Stage 1: validate -----------------------------------------------------
  CUGRAPH_EXPECTS(srcs.size() == dsts.size(),
                  "source and destination arrays must have the same length");

  auto const vertices_view =
    vertices ? std::optional<device_span<vertex_t const>>((*vertices).view())
             : std::nullopt;

  if (do_expensive_check) {
    detail::expensive_check_edgelist<vertex_t>(
      ctx, vertices_view, srcs.view(), dsts.view(), renumber);
    if (!properties.is_multigraph) {
      detail::check_no_parallel_edge<vertex_t>(ctx, srcs.view(), dsts.view());
    }
  }

  // `store_transposed` selects which endpoint indexes the major axis: sources
  // for CSR, destinations for CSC.
  auto& majors = store_transposed ? dsts : srcs;
  auto& minors = store_transposed ? srcs : dsts;

  // --- Stage 2: renumber (optional) -----------------------------------------
  std::optional<device_buffer<vertex_t>> renumber_map{std::nullopt};
  std::optional<std::vector<vertex_t>> segment_offsets{std::nullopt};
  vertex_t num_vertices{0};

  if (renumber) {
    auto result = renumber_edgelist<vertex_t, edge_t>(ctx, vertices_view, majors, minors);
    num_vertices    = static_cast<vertex_t>(result.renumber_map.size());
    segment_offsets = std::move(result.segment_offsets);
    renumber_map    = std::move(result.renumber_map);
  } else if (vertices) {
    num_vertices = static_cast<vertex_t>((*vertices).size());
  } else {
    num_vertices = detail::compute_number_of_vertices<vertex_t>(ctx, srcs.view(), dsts.view());
  }

  // --- Stage 3: sort and compress -------------------------------------------
  auto [offsets, indices] = detail::sort_and_compress_edgelist<vertex_t, edge_t>(
    ctx, std::move(majors), std::move(minors), vertex_t{0}, num_vertices);

  // --- Stage 4: construct ----------------------------------------------------
  graph_meta_t<vertex_t, edge_t, multi_gpu> meta{};
  meta.number_of_vertices = num_vertices;
  meta.properties         = properties;
  meta.segment_offsets    = std::move(segment_offsets);

  graph_t<vertex_t, edge_t, store_transposed, multi_gpu, Storage> graph(
    ctx, std::move(offsets), std::move(indices), std::move(meta), do_expensive_check);

  return std::make_tuple(std::move(graph), std::move(renumber_map));
}

}  // namespace cugraph
