/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Portions of this file are derived from the RAPIDS cuGraph project
 * (Apache-2.0), adapted for the dygraph dynamic adjacency structure.
 */

#pragma once

#include <dygraph/context.hpp>
#include <dygraph/structure/graph_base.hpp>
#include <dygraph/structure/graph_properties.hpp>
#include <dygraph/structure/graph_view.hpp>
#include <dygraph/structure/storage_tags.hpp>
#include <dygraph/utilities/device_buffer.hpp>

#include <type_traits>
#include <utility>

namespace dygraph {

/// Owning graph container.
///
/// The owning/view split (R0.2) mirrors the layout algorithms expect: this type
/// holds storage, `view()` hands out a lightweight non-owning object, and every
/// primitive is written against the view.
template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          typename Storage = csr_storage_tag,
          typename Enable  = void>
class graph_t;

/// Single-GPU CSR specialization: the reference backend (R0.4).
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
class graph_t<vertex_t,
              edge_t,
              store_transposed,
              multi_gpu,
              csr_storage_tag,
              std::enable_if_t<!multi_gpu>> : public detail::graph_base_t<vertex_t, edge_t> {
 public:
  using vertex_type                           = vertex_t;
  using edge_type                             = edge_t;
  using storage_type                          = csr_storage_tag;
  static constexpr bool is_storage_transposed = store_transposed;
  static constexpr bool is_multi_gpu          = multi_gpu;

  explicit graph_t(context const& ctx)
    : detail::graph_base_t<vertex_t, edge_t>(),
      offsets_(0, ctx.stream()),
      indices_(0, ctx.stream())
  {
  }

  /// Takes ownership of compressed storage.
  ///
  /// The edge count is derived from `indices`, never passed separately, so the
  /// two cannot disagree.
  graph_t(context const& ctx,
          device_buffer<edge_t>&& offsets,
          device_buffer<vertex_t>&& indices,
          graph_meta_t<vertex_t, edge_t, multi_gpu> meta,
          bool do_expensive_check = false)
    : detail::graph_base_t<vertex_t, edge_t>(
        meta.number_of_vertices, static_cast<edge_t>(indices.size()), meta.properties),
      offsets_(std::move(offsets)),
      indices_(std::move(indices)),
      segment_offsets_(std::move(meta.segment_offsets))
  {
    DYGRAPH_EXPECTS(
      offsets_.size() == static_cast<std::size_t>(meta.number_of_vertices) + 1,
      "offsets must hold number_of_vertices + 1 entries");
    if (segment_offsets_) {
      DYGRAPH_EXPECTS((*segment_offsets_).size() == detail::segment_offsets_size,
                      "segment_offsets has the wrong number of entries");
    }
    if (do_expensive_check) { validate(ctx); }
  }

  edge_t number_of_edges() const { return this->number_of_edges_; }

  graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu, csr_storage_tag> view() const
  {
    return graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu, csr_storage_tag>(
      device_span<edge_t const>(offsets_.data(), offsets_.size()),
      device_span<vertex_t const>(indices_.data(), indices_.size()),
      graph_view_meta_t<vertex_t, edge_t, store_transposed, multi_gpu>{
        this->number_of_vertices(),
        this->number_of_edges(),
        this->properties_,
        segment_offsets_});
  }

 private:
  /// Confirms the offsets array is a valid monotone row-pointer array. Only run
  /// under `do_expensive_check`; it synchronizes.
  void validate(context const& ctx) const
  {
    auto const host_offsets = offsets_.to_host();
    DYGRAPH_EXPECTS(host_offsets.front() == edge_t{0}, "offsets must begin at 0");
    DYGRAPH_EXPECTS(host_offsets.back() == this->number_of_edges_,
                    "the final offset must equal the edge count");
    for (std::size_t i = 1; i < host_offsets.size(); ++i) {
      DYGRAPH_EXPECTS(host_offsets[i] >= host_offsets[i - 1], "offsets must be non-decreasing");
    }
    static_cast<void>(ctx);
  }

  device_buffer<edge_t> offsets_;
  device_buffer<vertex_t> indices_;
  std::optional<std::vector<vertex_t>> segment_offsets_{std::nullopt};
};

}  // namespace dygraph
