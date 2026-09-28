/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <thrust/copy.h>
#include <cugraph/graph_generators.hpp>
#include <cugraph/utilities/error.hpp>

#include <raft/core/handle.hpp>
#include <raft/random/rng.cuh>
#include <raft/random/rng_state.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>

namespace cugraph {
namespace test {

namespace detail {

// edge i belongs to vertex i / degree
template <typename vertex_t>
struct uniform_owner_t {
  size_t degree{};

  __device__ vertex_t operator()(size_t i) const { return static_cast<vertex_t>(i / degree); }
};

// the first `count` vertices own `degree` edges each; everyone after owns one, so
// that the graph has the sparse tail a real skewed graph has
template <typename vertex_t>
struct hub_owner_t {
  size_t count{};
  size_t degree{};

  __device__ vertex_t operator()(size_t i) const
  {
    auto const hub_edges = count * degree;
    return static_cast<vertex_t>((i < hub_edges) ? (i / degree) : (count + (i - hub_edges)));
  }
};

}  // namespace detail

class Rmat_Usecase {
 public:
  Rmat_Usecase() = delete;

  Rmat_Usecase(size_t scale,
               size_t edge_factor,
               double a,
               double b,
               double c,
               uint64_t base_seed,
               bool undirected,
               bool scramble_vertex_ids)
    : scale_(scale),
      edge_factor_(edge_factor),
      a_(a),
      b_(b),
      c_(c),
      base_seed_(base_seed),
      undirected_(undirected),
      scramble_vertex_ids_(scramble_vertex_ids)
  {
  }

  /**
   * @brief EIGHT CHUNKS FROM ONE RNG STATE, byte for byte what cuGraph's
   *        Rmat_Usecase does on a single GPU.
   *
   * This used to be one call for all `edge_factor * 2^scale` edges, which looked
   * equivalent and is not. cuGraph splits the generation into
   * `num_partitions_per_gpu = 8` chunks and calls generate_rmat_edgelist once
   * per chunk, all sharing a single RngState, so the random stream is consumed
   * in a different shape. Same seed, same a/b/c, same scale, same edge factor,
   * DIFFERENT GRAPH: measured at scale 14 as 228,384 edges against 228,306,
   * only 34% of edges in common, and top degrees of 2490 against 2442. Every
   * statistic matched and not one elementwise comparison was meaningful.
   *
   * The chunk split is only there to cap cuGraph's peak memory, so copying it
   * buys nothing here except the one thing that matters: the same edge list, so
   * that PageRank scores can be compared vertex by vertex rather than in
   * aggregate.
   *
   * Single GPU only, which is what this bench runs, so the multi-GPU rank
   * offsets, the shuffle and the symmetrize collapse out and the remaining
   * arithmetic is cuGraph's with `num_partitions == num_partitions_per_gpu`.
   */
  template <typename vertex_t>
  std::tuple<rmm::device_uvector<vertex_t>, rmm::device_uvector<vertex_t>, vertex_t>
  construct_edgelist(raft::handle_t const& handle) const
  {
    CUGRAPH_EXPECTS(
      (size_t{1} << scale_) <= static_cast<size_t>(std::numeric_limits<vertex_t>::max()),
      "Invalid template parameter: scale_ too large for vertex_t.");

    size_t constexpr num_partitions = 8;  // cuGraph's num_partitions_per_gpu

    auto const number_of_vertices = static_cast<vertex_t>(size_t{1} << scale_);
    auto const number_of_edges    = static_cast<size_t>(number_of_vertices) * edge_factor_;

    // ONE state across every chunk, not one per chunk: the draws of chunk i+1
    // continue the stream chunk i left off at, and that ordering is the whole
    // reason the lists match.
    raft::random::RngState rng_state{base_seed_};

    rmm::device_uvector<vertex_t> srcs(0, handle.get_stream());
    rmm::device_uvector<vertex_t> dsts(0, handle.get_stream());
    srcs.reserve(number_of_edges, handle.get_stream());
    dsts.reserve(number_of_edges, handle.get_stream());

    for (size_t i = 0; i < num_partitions; ++i) {
      auto const n = number_of_edges / num_partitions +
                     ((i < number_of_edges % num_partitions) ? size_t{1} : size_t{0});

      auto [chunk_s, chunk_d] = cugraph::generate_rmat_edgelist<vertex_t>(
        handle, rng_state, scale_, n, a_, b_, c_, undirected_ ? true : false, scramble_vertex_ids_);

      auto const at = srcs.size();
      srcs.resize(at + chunk_s.size(), handle.get_stream());
      dsts.resize(at + chunk_d.size(), handle.get_stream());
      thrust::copy(handle.get_thrust_policy(), chunk_s.begin(), chunk_s.end(), srcs.begin() + at);
      thrust::copy(handle.get_thrust_policy(), chunk_d.begin(), chunk_d.end(), dsts.begin() + at);
    }

    return std::make_tuple(std::move(srcs), std::move(dsts), number_of_vertices);
  }

  std::string label() const
  {
    return "rmat s" + std::to_string(scale_) + " ef" + std::to_string(edge_factor_);
  }

  void set_scale(size_t scale) { scale_ = scale; }
  void set_edge_factor(size_t edge_factor) { edge_factor_ = edge_factor; }

  size_t scale() const { return scale_; }
  size_t edge_factor() const { return edge_factor_; }

 private:
  size_t scale_{};
  size_t edge_factor_{};
  double a_{};
  double b_{};
  double c_{};
  uint64_t base_seed_{};
  bool undirected_{};
  bool scramble_vertex_ids_{};
};

/**
 * @brief EVERY vertex of degree @p degree in a graph of 2^scale.
 *
 * The degree sweep the other two families cannot express. R-MAT fixes a skew and
 * varies the average; Hub_Usecase puts the mass in a few rows and leaves a
 * degree-1 tail. Here every row is the same length, so a sweep over @p degree at
 * a constant EDGE COUNT changes one thing only — the body length, and therefore
 * the height — and the scan and lookup numbers can be read against it directly.
 *
 * Destinations come from the whole vertex space, so keep 2^scale well above
 * @p degree or deduplication eats the row; see Hub_Usecase for the same warning
 * and the arithmetic behind it.
 */
class Uniform_Usecase {
 public:
  Uniform_Usecase() = delete;

  Uniform_Usecase(size_t scale, size_t degree, uint64_t base_seed = 29)
    : scale_(scale), degree_(degree), base_seed_(base_seed)
  {
  }

  template <typename vertex_t>
  std::tuple<rmm::device_uvector<vertex_t>, rmm::device_uvector<vertex_t>, vertex_t>
  construct_edgelist(raft::handle_t const& handle) const
  {
    auto const num_vertices = size_t{1} << scale_;

    CUGRAPH_EXPECTS(num_vertices <= static_cast<size_t>(std::numeric_limits<vertex_t>::max()),
                    "Invalid template parameter: scale_ too large for vertex_t.");

    auto const num_edges = num_vertices * degree_;

    rmm::device_uvector<vertex_t> srcs(num_edges, handle.get_stream());
    rmm::device_uvector<vertex_t> dsts(num_edges, handle.get_stream());

    thrust::transform(handle.get_thrust_policy(),
                      thrust::make_counting_iterator(size_t{0}),
                      thrust::make_counting_iterator(num_edges),
                      srcs.begin(),
                      detail::uniform_owner_t<vertex_t>{degree_});

    raft::random::RngState rng_state{base_seed_};
    raft::random::uniformInt(handle,
                             rng_state,
                             dsts.data(),
                             dsts.size(),
                             vertex_t{0},
                             static_cast<vertex_t>(num_vertices));

    return std::make_tuple(std::move(srcs), std::move(dsts), static_cast<vertex_t>(num_vertices));
  }

  std::string label() const
  {
    return "uniform d" + std::to_string(degree_) + " s" + std::to_string(scale_);
  }

  void set_scale(size_t scale) { scale_ = scale; }
  void set_degree(size_t degree) { degree_ = degree; }

  size_t scale() const { return scale_; }
  size_t degree() const { return degree_; }

 private:
  size_t scale_{};
  size_t degree_{};
  uint64_t base_seed_{};
};

/**
 * @brief @p num_hubs vertices of degree @p hub_degree in a graph of 2^scale.
 *
 * Destinations are drawn from the WHOLE vertex space, which is the difference
 * between this and giving every vertex the same degree: draw d destinations for a
 * vertex out of a space of only d and deduplication leaves about 63% of them, so
 * a requested degree of 8192 measures an actual degree near 5000 and no amount of
 * asking gets past the vertex count. To reach a hub the space must be far larger
 * than the degree.
 *
 * Every vertex past the hubs owns exactly one edge, so the graph keeps a sparse
 * tail and the hub measurement is not also a measurement of an empty graph.
 */
class Hub_Usecase {
 public:
  Hub_Usecase() = delete;

  Hub_Usecase(size_t scale, size_t num_hubs, size_t hub_degree, uint64_t base_seed = 23)
    : scale_(scale), num_hubs_(num_hubs), hub_degree_(hub_degree), base_seed_(base_seed)
  {
  }

  template <typename vertex_t>
  std::tuple<rmm::device_uvector<vertex_t>, rmm::device_uvector<vertex_t>, vertex_t>
  construct_edgelist(raft::handle_t const& handle) const
  {
    auto const num_vertices = size_t{1} << scale_;

    CUGRAPH_EXPECTS(num_vertices <= static_cast<size_t>(std::numeric_limits<vertex_t>::max()),
                    "Invalid template parameter: scale_ too large for vertex_t.");
    CUGRAPH_EXPECTS(num_hubs_ < num_vertices,
                    "Invalid input argument: num_hubs must be below the vertex count.");

    auto const num_edges = num_hubs_ * hub_degree_ + (num_vertices - num_hubs_);

    rmm::device_uvector<vertex_t> srcs(num_edges, handle.get_stream());
    rmm::device_uvector<vertex_t> dsts(num_edges, handle.get_stream());

    thrust::transform(handle.get_thrust_policy(),
                      thrust::make_counting_iterator(size_t{0}),
                      thrust::make_counting_iterator(num_edges),
                      srcs.begin(),
                      detail::hub_owner_t<vertex_t>{num_hubs_, hub_degree_});

    raft::random::RngState rng_state{base_seed_};
    raft::random::uniformInt(handle,
                             rng_state,
                             dsts.data(),
                             dsts.size(),
                             vertex_t{0},
                             static_cast<vertex_t>(num_vertices));

    return std::make_tuple(std::move(srcs), std::move(dsts), static_cast<vertex_t>(num_vertices));
  }

  std::string label() const
  {
    return "hub " + std::to_string(num_hubs_) + "x" + std::to_string(hub_degree_);
  }

  void set_scale(size_t scale) { scale_ = scale; }
  void set_hub_degree(size_t hub_degree) { hub_degree_ = hub_degree; }

  size_t scale() const { return scale_; }
  size_t num_hubs() const { return num_hubs_; }
  size_t hub_degree() const { return hub_degree_; }

 private:
  size_t scale_{};
  size_t num_hubs_{};
  size_t hub_degree_{};
  uint64_t base_seed_{};
};

class File_Usecase {
 public:
  File_Usecase() = default;
  explicit File_Usecase(std::string filename) : filename_(std::move(filename)) {}
  void set_filename(std::string filename) { filename_ = std::move(filename); }
  std::string const& filename() const { return filename_; }

 private:
  std::string filename_{};
};

}  // namespace test
}  // namespace cugraph
