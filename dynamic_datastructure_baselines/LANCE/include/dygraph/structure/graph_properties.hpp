#pragma once

#include <cstddef>
#include <optional>
#include <type_traits>
#include <vector>

namespace dygraph {

/// Declarative properties of the graph an edge list represents.
///
/// These are assertions by the caller, not something construction enforces:
/// construction performs no deduplication and no self-loop removal. They are
/// verified only when `do_expensive_check` is requested.
struct graph_properties_t {
  bool is_symmetric{false};
  bool is_multigraph{false};
};

namespace detail {

/// Degree thresholds partitioning vertices into segments during renumbering.
///
/// Vertices are renumbered in descending degree order, so these thresholds
/// yield contiguous internal id ranges per segment. `low_degree_threshold`
/// equals the warp width, which is also the leaf capacity — a vertex in the low
/// segment therefore fits in a single leaf.
inline constexpr std::size_t low_degree_threshold{32};
inline constexpr std::size_t mid_degree_threshold{1024};
inline constexpr std::size_t num_sparse_segments{3};  // high, mid, low

/// segment_offsets holds one boundary per sparse segment, plus the start of the
/// zero-degree segment, plus a trailing sentinel equal to the vertex count.
inline constexpr std::size_t segment_offsets_size{num_sparse_segments + 2};

}  // namespace detail

/// Structural metadata carried alongside the storage arrays.
template <typename vertex_t, typename edge_t>
struct graph_meta_t {
  vertex_t number_of_vertices{};
  graph_properties_t properties{};

  /// Degree-segment boundaries in internal vertex id space. Present only when
  /// the graph was renumbered, since otherwise ids carry no degree ordering.
  std::optional<std::vector<vertex_t>> segment_offsets{std::nullopt};
};

/// Metadata a view carries. Unlike `graph_meta_t` it includes the edge count,
/// because a view has no storage to derive it from.
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
struct graph_view_meta_t {
  vertex_t number_of_vertices{};
  edge_t number_of_edges{};
  graph_properties_t properties{};
  std::optional<std::vector<vertex_t>> segment_offsets{std::nullopt};
};

}  // namespace dygraph
