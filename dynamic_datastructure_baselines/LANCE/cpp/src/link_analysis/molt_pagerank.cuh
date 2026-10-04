/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * PageRank on MOLT, written against the MOLT prims the way cuGraph's is written
 * against its own, so the two read alike and a difference in the numbers is a
 * difference in the structure rather than in the algorithm.
 *
 * THE FORMULA, so every symbol below has a name:
 *
 *     PR(u) = (1 - a)/n  +  a * ( sum over v in In(u) of PR(v)/outdeg(v)
 *                                 + (1/n) * sum over dangling d of PR(d) )
 *
 *   n         vertices
 *   a         damping, `alpha`, conventionally 0.85
 *   In(u)     vertices with an edge into u
 *   outdeg(v) edges leaving v, or the sum of their weights when weighted
 *   dangling  a vertex with outdeg 0; its rank would otherwise leak out of the
 *             system, so it is redistributed uniformly
 *
 * The two terms that do not depend on u are folded into one constant per
 * iteration, which is `base` below, and the remaining sum is the edge walk.
 *
 * DIRECTION IS A PROPERTY OF THE GRAPH, NOT OF THIS FILE. MOLT stores major to
 * minors, so:
 *
 *   push  the graph holds OUT-neighbours. Every v sends PR(v)/outdeg(v) to each
 *         of its out-neighbours and each u accumulates what arrives. One atomic
 *         per edge, because the destination differs per slot.
 *   pull  the graph was built from the reversed edge list, so it holds
 *         IN-neighbours and the sum above is walked directly. One atomic per
 *         BUCKET, because the destination is the bucket's owner.
 *
 * Both are the same total, since what arrives at u is exactly the sum over
 * In(u), and addition commutes so the order neighbours are visited in does not
 * matter. That is also why no ordering is needed anywhere in the walk.
 *
 * WHERE outdeg COMES FROM, and it is not symmetric between the two. On push the
 * descriptor's degree IS the out-degree, so it is O(1) per vertex and free,
 * where cuGraph pays a full edge reduction for it. On pull the descriptor holds
 * the in-degree, so the out-degrees are scattered once with
 * molt_transform_reduce_e_by_endpoint, before the iteration rather than inside
 * it. Weighted, both become the sum of outgoing weights and the push side loses
 * its free ride.
 */
#pragma once

#include "structure/detail/molt_prims.cuh"

#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_property.hpp>
#include <cugraph/utilities/error.hpp>

#include <raft/core/device_span.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#include <chrono>
#include <cmath>

namespace cugraph {
namespace detail {

struct molt_pagerank_options_t {
  double alpha{0.85};
  double epsilon{1e-6};
  size_t max_iterations{100};
  molt_direction_t direction{molt_direction_t::push};
  molt_granularity_t granularity{molt_granularity_t::thread};
  /// Sync after each phase and record where the time went. Off by default: the
  /// syncs themselves cost, so a timed run is for attribution, not for quoting.
  bool time_phases{false};
  /// Size the grid to the DEVICE rather than to the job count, so each thread
  /// takes several buckets through the grid-stride loop and can keep several
  /// independent loads in flight. See molt_grid_blocks.
  bool persist_grid{false};
};

struct molt_pagerank_result_t {
  size_t iterations{};
  double residual{};

  // WHERE THE ITERATION GOES, accumulated over every iteration. The walk is one
  // kernel and easy to profile; everything around it is thrust and was being
  // guessed at. Filled only when molt_pagerank_options_t::time_phases is set,
  // because each phase ends in a stream sync to attribute the time.
  double t_dangling_ms{};
  double t_contrib_ms{};
  double t_copy_ms{};
  double t_walk_ms{};
  double t_diff_ms{};
};

/**
 * @brief PageRank, weighted if @p edge_weights is a real property and not if it
 *        is molt_dummy_property_view_t.
 *
 * ONE INSTANTIATION SERVES BOTH, which is what the dummy view is for: an
 * unweighted run passes a view whose get() returns molt_nothing_t, the e_op
 * multiplies by nothing, and the compiler removes the load. cuGraph writes the
 * two calls out separately at the call site; folding them here costs an
 * overload of the weight product and saves the duplicate.
 *
 * @p blocks is passed in rather than built here because it is invariant across
 * the iteration and across calls: a hundred iterations over an unchanging shape
 * must not re-derive the owner map a hundred times.
 */
template <typename vertex_t,
          typename edge_t,
          typename result_t,
          bool store_transposed,
          bool multi_gpu,
          typename EdgeValueView>
molt_pagerank_result_t molt_pagerank(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph,
  molt_block_list_t<vertex_t, edge_t> const& blocks,
  EdgeValueView edge_weights,
  raft::device_span<result_t> pageranks,
  molt_pagerank_options_t const& options,
  size_t* stray_out = nullptr)
{
  auto const stream = handle.get_stream();
  auto const policy = handle.get_thrust_policy();
  auto const n      = graph.descriptors().size();
  auto const pool   = graph.view().device_view().pool;

  CUGRAPH_EXPECTS(pageranks.size() == n,
                  "MOLT pagerank: the output must have one entry per vertex.");
  CUGRAPH_EXPECTS(n > 0, "MOLT pagerank: the graph has no vertices.");

  auto const alpha = static_cast<result_t>(options.alpha);
  auto const nv    = static_cast<result_t>(n);

  // 1. Out-degree, or out-weight-sum. Free on push and unweighted, since that is
  //    the descriptor's own degree; a single scatter otherwise.
  rmm::device_uvector<result_t> out_sums(n, stream);
  if ((options.direction == molt_direction_t::push) && !edge_weights.present()) {
    auto const* desc = graph.descriptors().data();
    thrust::transform(policy,
                      thrust::make_counting_iterator(size_t{0}),
                      thrust::make_counting_iterator(n),
                      out_sums.begin(),
                      [desc] __device__(size_t v) -> result_t {
                        return static_cast<result_t>(molt_degree_of(desc[v]));
                      });
  } else {
    // onto_minor when the graph holds in-neighbours: the edge leaving a vertex
    // is the one arriving at it in storage order, so the sum lands on the minor.
    molt_transform_reduce_e_by_endpoint<vertex_t, edge_t, result_t>(
      handle,
      blocks,
      pool,
      graph.descriptors().data(),
      edge_weights,
      [] __device__(vertex_t, vertex_t, auto w) -> result_t { return molt_weight_of<result_t>(w); },
      raft::device_span<result_t>(out_sums.data(), out_sums.size()),
      options.direction == molt_direction_t::pull);
  }

  // 2. Seed uniform, which is cuGraph's start and makes the two comparable
  //    iteration by iteration rather than only at convergence.
  thrust::fill(policy, pageranks.begin(), pageranks.end(), result_t{1} / nv);

  rmm::device_uvector<result_t> old_ranks(n, stream);
  rmm::device_uvector<result_t> contrib(n, stream);

  molt_pagerank_result_t result{};

  auto const tick = [&]() {
    if (options.time_phases) { handle.sync_stream(); }
    return std::chrono::steady_clock::now();
  };
  auto const tock = [&](auto const& t0, double& into) {
    if (!options.time_phases) { return; }
    handle.sync_stream();
    into += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  for (size_t iter = 0; iter < options.max_iterations; ++iter) {
    auto t0 = tick();
    thrust::copy(policy, pageranks.begin(), pageranks.end(), old_ranks.begin());
    tock(t0, result.t_copy_ms);
    t0 = tick();

    // 3. Dangling mass, the rank sitting on vertices with nowhere to send it.
    //    Left in place it would vanish from the total and the ranks would decay.
    // ACCUMULATED IN DOUBLE THOUGH THE RANKS ARE FLOAT, and this is not
    // fussiness. Summing V values of order 1/V into a float accumulator stalls
    // as soon as the running total reaches 1.0, because 1.0 + 3e-8 rounds back
    // to 1.0 at float epsilon. Measured as the ranks summing to 0.729 at s25
    // while every individual rank was correct. The rank array stays float so
    // the per-edge gather stays 4 B; only the reduction widens.
    auto const dangling = static_cast<result_t>(thrust::transform_reduce(
      policy,
      thrust::make_counting_iterator(size_t{0}),
      thrust::make_counting_iterator(n),
      [pr = pageranks.data(), os = out_sums.data()] __device__(size_t v) -> double {
        return (os[v] == result_t{0}) ? static_cast<double>(pr[v]) : 0.0;
      },
      double{0},
      thrust::plus<double>{}));
    tock(t0, result.t_dangling_ms);
    t0 = tick();

    // 4. Each vertex's per-edge share. Divide once here rather than once per
    //    edge inside the walk, which is the whole reason this array exists.
    thrust::transform(policy,
                      thrust::make_counting_iterator(size_t{0}),
                      thrust::make_counting_iterator(n),
                      contrib.begin(),
                      [pr = pageranks.data(), os = out_sums.data()] __device__(size_t v) -> result_t {
                        return (os[v] == result_t{0}) ? result_t{0} : (pr[v] / os[v]);
                      });

    tock(t0, result.t_contrib_ms);

    auto const base = (dangling * alpha + (result_t{1} - alpha)) / nv;
    t0              = tick();

    // 5. The walk. `base` is the init, so every vertex starts with the two terms
    //    that do not depend on its neighbours and the reduction adds the rest.
    molt_per_v_transform_reduce_e<vertex_t, edge_t, result_t>(
      handle,
      blocks,
      pool,
      graph.descriptors().data(),
      molt_vertex_property_view_t<result_t>{contrib.data(), n},
      edge_weights,
      [alpha] __device__(vertex_t, vertex_t, result_t src_val, auto w) -> result_t {
        return alpha * src_val * molt_weight_of<result_t>(w);
      },
      base,
      pageranks,
      options.direction,
      options.granularity,
      stray_out,
      options.persist_grid);
    tock(t0, result.t_walk_ms);
    t0 = tick();

    // 6. L1 change, which is cuGraph's convergence test exactly.
    // Same reason as the dangling sum: an L1 norm over V terms cannot be
    // accumulated at the element type or the convergence test silently stops
    // making progress.
    auto const diff = thrust::transform_reduce(
      policy,
      thrust::make_counting_iterator(size_t{0}),
      thrust::make_counting_iterator(n),
      [pr = pageranks.data(), op = old_ranks.data()] __device__(size_t v) -> double {
        auto const d = static_cast<double>(pr[v]) - static_cast<double>(op[v]);
        return (d < 0.0) ? -d : d;
      },
      double{0},
      thrust::plus<double>{});

    tock(t0, result.t_diff_ms);

    result.iterations = iter + 1;
    result.residual   = diff;
    /* NOTE: the L1 test no longer ends the loop. Every baseline in the
     * PageRank study runs exactly max_iterations, because each one shipped a
     * different stop constant and the iteration counts were not comparable.
     * The residual is still computed. ORIGINAL:
     *   if (diff < options.epsilon) { break; }
     */
  }

  return result;
}

}  // namespace detail
}  // namespace cugraph
