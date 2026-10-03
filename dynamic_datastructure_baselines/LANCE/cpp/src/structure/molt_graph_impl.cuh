/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "structure/detail/molt_probe.cuh"

#include <cugraph/molt_graph.hpp>
#include <cugraph/utilities/error.hpp>

#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>

#include <cstdio>

#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

namespace cugraph {

namespace {

// Live keys in one leaf block, summed by the caller. Counts non-pad slots rather
// than mask bits (requirement 134): there is no mask word, and the live slots are
// a dense prefix, so this is the count of slots before the first molt_key_pad.
//
// The mid-split companion question this functor used to answer with
// `select = claim_mask` is gone with the claim bit, which nothing ever set.
//
// The block ordinal is a class-relative one: block b of class c is at unit
// class_units(c) * b, because a class holds nothing but its own equally sized
// blocks. That is the sweep the size classes exist to make possible — no
// segment offsets, no degree bins, no indirection (item 31, contribution C18) —
// and it is why this check can recompute the edge count without ever reading a
// descriptor or walking a tree.
template <typename vertex_t, typename edge_t>
struct molt_leaf_live_count_t {
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  molt_pool_view_t<vertex_t, edge_t> pool{};
  uint32_t size_class{};

  __device__ edge_t operator()(size_t block) const
  {
    auto const unit =
      static_cast<molt_unit_t>(geometry::class_units(size_class)) * static_cast<molt_unit_t>(block);
    auto const slots = static_cast<uint32_t>(geometry::class_slots(size_class));
    auto const* keys = pool.leaf_keys(size_class, unit);

    // Counted rather than short-circuited at the first pad. Equivalent here,
    // since the sweep covers exactly the leaves the build allocated and every one
    // of them has a dense prefix, but this form does not depend on that and the
    // check exists to catch a layout that is wrong.
    edge_t n = 0;
    for (uint32_t i = 0; i < slots; ++i) {
      if (molt_slot_live<vertex_t>(keys[i])) { ++n; }
    }
    return n;
  }
};

// inlined neighbours have no leaf, so the mask sweep is short by their degrees
template <typename vertex_t, typename edge_t>
struct molt_inline_degree_t {
  raft::device_span<molt_descriptor_t const> descriptors{};

  __device__ edge_t operator()(size_t v) const
  {
    auto const d = molt_degree_of(descriptors[v]);
    // The tag: see the note above molt_degree_of.
    return molt_is_inline_desc(descriptors[v]) ? static_cast<edge_t>(d)
                                                                : edge_t{0};
  }
};

}  // namespace

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu, std::enable_if_t<!multi_gpu>>::
  molt_graph_t(raft::handle_t const& handle,
               rmm::device_uvector<molt_descriptor_t>&& descriptors,
               molt_pool_t<vertex_t, edge_t>&& pool,
               molt_graph_meta_t<vertex_t, edge_t, multi_gpu> meta,
               bool do_expensive_check)
  : detail::graph_base_t<vertex_t, edge_t>(
      meta.number_of_vertices, meta.number_of_edges, meta.properties),
    descriptors_(std::move(descriptors)),
    pool_(std::move(pool)),
    growth_rows_(0, handle.get_stream()),
    ov_words_(0, handle.get_stream()),
    deep_levels_(0, handle.get_stream()),
    inline_low_degree_(meta.inline_low_degree),
    has_partitioned_(meta.has_partitioned),
    has_iceberg_(meta.has_iceberg),
    has_sector_(meta.has_sector),
    segment_offsets_(meta.segment_offsets),
    hypersparse_degree_offsets_(meta.hypersparse_degree_offsets)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  CUGRAPH_EXPECTS(descriptors_.size() == static_cast<size_t>(meta.number_of_vertices),
                  "Invalid input argument: descriptors.size() != number_of_vertices.");

  auto const& layout = pool_.layout();

  CUGRAPH_EXPECTS(layout.internal_base % geometry::class_units(geometry::multi_leaf_class) == 0,
                  "Invalid input argument: layout.internal_base is not a whole number of "
                  "largest-class blocks.");

  if (do_expensive_check) {
    // Three independent numbers that must agree, none of them a re-reading of
    // the field the normal path trusts. meta.number_of_edges is carried; the
    // degree sum comes from lane 0 of every descriptor; the popcount sum comes
    // from the masks alone, reached by class sweep and not through a descriptor.
    // A build that placed a vertex's leaves at the wrong units would still pass
    // the first two and fail the third (R6b, stage S8).
    raft::device_span<molt_descriptor_t const> const descriptors_view(descriptors_.data(),
                                                                     descriptors_.size());

    auto degree_sum =
      thrust::transform_reduce(handle.get_thrust_policy(),
                               thrust::make_counting_iterator(size_t{0}),
                               thrust::make_counting_iterator(descriptors_.size()),
                               detail::molt_degree_t<vertex_t, edge_t>{descriptors_view},
                               edge_t{0},
                               thrust::plus<edge_t>{});

    CUGRAPH_EXPECTS(degree_sum == meta.number_of_edges,
                    "Invalid input argument: meta.number_of_edges does not match the sum of the "
                    "descriptor degrees.");

    auto const pool_view = pool_.view();

    edge_t live_sum{0};

    for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
      // only the largest class holds internal nodes, and they sit above the
      // leaves (decision B2), so the leaf blocks of that class stop at
      // internal_base
      auto const leaf_units =
        (c == geometry::multi_leaf_class) ? layout.internal_base : layout.units[c];
      auto const num_blocks = static_cast<size_t>(leaf_units / geometry::class_units(c));

      auto const first = thrust::make_counting_iterator(size_t{0});

      live_sum += thrust::transform_reduce(handle.get_thrust_policy(),
                                           first,
                                           first + num_blocks,
                                           molt_leaf_live_count_t<vertex_t, edge_t>{pool_view, c},
                                           edge_t{0},
                                           thrust::plus<edge_t>{});
    }

    edge_t inline_sum{0};
    if (meta.inline_low_degree) {
      inline_sum = thrust::transform_reduce(
        handle.get_thrust_policy(),
        thrust::make_counting_iterator(size_t{0}),
        thrust::make_counting_iterator(descriptors_.size()),
        molt_inline_degree_t<vertex_t, edge_t>{descriptors_view},
        edge_t{0},
        thrust::plus<edge_t>{});
    }

    // Now a stronger check than it was, and worth noting why: it used to compare
    // the edge count against a sum of MASK popcounts, so a leaf whose mask said
    // "3 live" passed regardless of what its slots held. It now counts non-pad
    // slots, which is the same thing the lookup probe believes, so a leaf missing
    // its padding fails here (requirement 134).
    CUGRAPH_EXPECTS(live_sum + inline_sum == meta.number_of_edges,
                    "Invalid input argument: meta.number_of_edges does not match the number of "
                    "live slots in the leaves plus inlined neighbours.");

    // The split-claim check is gone with the claim bit itself, which nothing ever
    // set (requirement 134).
  }
}

}  // namespace cugraph
