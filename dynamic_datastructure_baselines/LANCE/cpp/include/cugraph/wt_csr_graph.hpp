/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cugraph/graph_view.hpp>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/packed_bool_utils.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>

#include <cstddef>
#include <optional>
#include <type_traits>
#include <vector>

namespace cugraph {

/**
 * @brief Geometry of a single leaf.
 *
 * A leaf is exactly one 128-byte cache line, so a probe fetches the keys and
 * the liveness mask in a single coalesced request — four 32-byte sectors, one
 * line tag. The final word holds the mask, leaving @p capacity slots for
 * destination IDs.
 *
 * For 4-byte vertex_t: 32 words, 31 slots, 31-bit mask.
 * For 8-byte vertex_t: 16 words, 15 slots, 15-bit mask.
 */
template <typename vertex_t>
struct leaf_geometry_t {
  static constexpr size_t bytes            = 128;
  static constexpr size_t words            = bytes / sizeof(vertex_t);
  static constexpr size_t capacity         = words - 1;  // last word is the mask
  static constexpr size_t mask_word_offset = words - 1;

  static_assert(capacity >= 1 && capacity <= packed_bools_per_word(),
                "leaf capacity must fit in a packed bool word");
};

template <typename vertex_t, typename edge_t, bool multi_gpu, typename Enable = void>
struct wt_csr_graph_meta_t;

// single-GPU version
template <typename vertex_t, typename edge_t, bool multi_gpu>
struct wt_csr_graph_meta_t<vertex_t, edge_t, multi_gpu, std::enable_if_t<!multi_gpu>> {
  vertex_t number_of_vertices{};

  // Unlike CSR, where the edge count is simply indices.size(), the leaf arrays
  // include padding and mask words, so no array size yields it.
  //
  // It can still be recovered exactly:
  //
  //   number_of_edges = sum over leaves k of __popc(leaves[k * words + mask])
  //
  // but that is a full pass over the structure. There are E/capacity mask
  // words, and they sit 128 bytes apart, so each 4-byte mask read pulls its own
  // 32-byte sector: the scan moves 32 bytes per 128-byte leaf, a quarter of the
  // whole leaf array, to use 4 bytes of each sector. That is roughly 1 byte of
  // traffic per live edge, and every sector of it is 1/8 useful. It also needs
  // a device-wide reduction and a host synchronization to read the result back.
  // Callers ask for the edge count constantly (sizing temporary buffers, load
  // balancing), and it has to be O(1) for them.
  //
  // It is therefore supplied at build time and thereafter maintained
  // incrementally: every insertion and deletion adjusts this scalar. The rule
  // that must not be broken is to count *applied* changes, not requested ones —
  // inserting an edge that already exists, or deleting one that is not there,
  // leaves the masks untouched and must leave this untouched too. Batches
  // therefore reduce over actual mask transitions (0->1 and 1->0), not over
  // input size (R6b).
  //
  // The popcount scan remains available as a test-only oracle; see the
  // do_expensive_check path of the wt_csr_graph_t constructor.
  edge_t number_of_edges{};

  graph_properties_t properties{};

  // segment offsets based on vertex degree, relevant only if vertex IDs are renumbered
  std::optional<std::vector<vertex_t>> segment_offsets{std::nullopt};
  std::optional<std::vector<vertex_t>> hypersparse_degree_offsets{std::nullopt};
};

// wt_csr_graph_view_t is a non-owning WT-CSR graph class (note that wt_csr_graph_t is an owning
// WT-CSR graph class)
template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          typename Enable = void>
class wt_csr_graph_view_t;

// single-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
class wt_csr_graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu, std::enable_if_t<!multi_gpu>>
  : public detail::graph_base_t<vertex_t, edge_t> {
 public:
  using vertex_type                           = vertex_t;
  using edge_type                             = edge_t;
  using geometry_type                         = leaf_geometry_t<vertex_t>;
  static constexpr bool is_storage_transposed = store_transposed;
  static constexpr bool is_multi_gpu          = multi_gpu;

  wt_csr_graph_view_t(raft::device_span<edge_t const> leaf_offsets,
                      raft::device_span<vertex_t const> leaves,
                      raft::device_span<vertex_t const> separators,
                      wt_csr_graph_meta_t<vertex_t, edge_t, multi_gpu> meta)
    : detail::graph_base_t<vertex_t, edge_t>(
        meta.number_of_vertices, meta.number_of_edges, meta.properties),
      leaf_offsets_(leaf_offsets),
      leaves_(leaves),
      separators_(separators),
      segment_offsets_(meta.segment_offsets),
      hypersparse_degree_offsets_(meta.hypersparse_degree_offsets)
  {
  }

  edge_t number_of_edges() const { return this->number_of_edges_; }

  size_t number_of_leaves() const { return separators_.size(); }

  // vertex v owns leaves [leaf_offsets()[v], leaf_offsets()[v + 1])
  raft::device_span<edge_t const> leaf_offsets() const { return leaf_offsets_; }

  // num_leaves * geometry_type::words words; slot j of leaf k is
  // leaves()[k * words + j] and the mask is the leaf's final word
  raft::device_span<vertex_t const> leaves() const { return leaves_; }

  // min key of each leaf, indexed identically to the leaves
  raft::device_span<vertex_t const> separators() const { return separators_; }

  std::optional<std::vector<vertex_t>> const& local_edge_partition_segment_offsets() const
  {
    return segment_offsets_;
  }

 private:
  raft::device_span<edge_t const> leaf_offsets_{};
  raft::device_span<vertex_t const> leaves_{};
  raft::device_span<vertex_t const> separators_{};

  std::optional<std::vector<vertex_t>> segment_offsets_{};
  std::optional<std::vector<vertex_t>> hypersparse_degree_offsets_{};
};

// wt_csr_graph_t is an owning WT-CSR graph class (note that wt_csr_graph_view_t is a non-owning
// WT-CSR graph class)
template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          typename Enable = void>
class wt_csr_graph_t;

// single-GPU version
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
class wt_csr_graph_t<vertex_t, edge_t, store_transposed, multi_gpu, std::enable_if_t<!multi_gpu>>
  : public detail::graph_base_t<vertex_t, edge_t> {
 public:
  using vertex_type                           = vertex_t;
  using edge_type                             = edge_t;
  using geometry_type                         = leaf_geometry_t<vertex_t>;
  static constexpr bool is_storage_transposed = store_transposed;
  static constexpr bool is_multi_gpu          = multi_gpu;

  wt_csr_graph_t(raft::handle_t const& handle)
    : detail::graph_base_t<vertex_t, edge_t>(),
      leaf_offsets_(0, handle.get_stream()),
      leaves_(0, handle.get_stream()),
      separators_(0, handle.get_stream()) {};

  wt_csr_graph_t(raft::handle_t const& handle,
                 rmm::device_uvector<edge_t>&& leaf_offsets,
                 rmm::device_uvector<vertex_t>&& leaves,
                 rmm::device_uvector<vertex_t>&& separators,
                 wt_csr_graph_meta_t<vertex_t, edge_t, multi_gpu> meta,
                 bool do_expensive_check = false);

  edge_t number_of_edges() const { return this->number_of_edges_; }

  size_t number_of_leaves() const { return separators_.size(); }

  wt_csr_graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu> view() const
  {
    return wt_csr_graph_view_t<vertex_t, edge_t, store_transposed, multi_gpu>(
      raft::device_span<edge_t const>(leaf_offsets_.data(), leaf_offsets_.size()),
      raft::device_span<vertex_t const>(leaves_.data(), leaves_.size()),
      raft::device_span<vertex_t const>(separators_.data(), separators_.size()),
      wt_csr_graph_meta_t<vertex_t, edge_t, multi_gpu>{this->number_of_vertices(),
                                                       this->number_of_edges(),
                                                       this->properties_,
                                                       segment_offsets_,
                                                       hypersparse_degree_offsets_});
  }

 private:
  rmm::device_uvector<edge_t> leaf_offsets_;
  rmm::device_uvector<vertex_t> leaves_;
  rmm::device_uvector<vertex_t> separators_;

  // segment offsets based on vertex degree, relevant only if vertex IDs are renumbered
  std::optional<std::vector<vertex_t>> segment_offsets_{};
  std::optional<std::vector<vertex_t>> hypersparse_degree_offsets_{};
};

}  // namespace cugraph
