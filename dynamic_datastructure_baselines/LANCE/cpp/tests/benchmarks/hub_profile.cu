/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * What does one vertex start with, end with, and WHEN does it get there?
 *
 * Diagnostic, not a measurement, and a companion to batch_profile: that one
 * reports which vertices a batch touches, this one follows individual
 * vertices through the stream. Out-degree only, counting the major of each
 * edge, because that is the quantity every window statistic is keyed on.
 *
 * Thirty vertices in three tiers, ranked by the degree they START with, so
 * "hub" means hub in the base graph rather than whatever the batch happened
 * to favour. Vertices with no base edge at all are excluded, since R-MAT
 * leaves a large share of the vertex space empty and a tier drawn from it
 * would report nothing but zeros.
 *
 * WHY BOTH ORDERS ARE RUN even though start and final cannot differ. uniform
 * and bursty are the same edge set cut the same way, so a vertex's final
 * degree is identical under both; what the order changes is WHICH window its
 * new edges arrive in. So the two order columns are the per-window spread:
 * `wins` is how many windows the vertex's additions are split across and
 * `peak` is the largest share any one window carries. A shuffle spreads a
 * vertex evenly over every window, so wins is N and peak is near 1/N. A
 * bursty order delivers in one go, so wins collapses and peak approaches 1.
 */

#include "benchmarks/bench_args.h"
#include "utilities/graph_source.h"

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>
#include <rmm/device_uvector.hpp>

#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <cstdio>
#include <vector>

using vertex_t = int32_t;

namespace {

// Out-degree by major, one atomic per edge. A sort would be faster and is not
// worth the lines in a diagnostic that runs once.
void degree_of(raft::handle_t const& handle,
               vertex_t const* srcs,
               int64_t n,
               rmm::device_uvector<int32_t>& deg)
{
  thrust::fill(handle.get_thrust_policy(), deg.begin(), deg.end(), 0);
  if (n <= 0) return;
  thrust::for_each(
    handle.get_thrust_policy(),
    thrust::make_counting_iterator(int64_t{0}),
    thrust::make_counting_iterator(n),
    [s = srcs, d = deg.data(), nv = static_cast<vertex_t>(deg.size())] __device__(int64_t i) {
      auto const u = s[i];
      if (u >= 0 && u < nv) { atomicAdd(d + u, 1); }
    });
}

struct Spread {
  int wins{0};
  double peak{0.0};
};

// For each of the picked vertices, how its additions are spread over the
// windows of one order. The whole per-vertex histogram is built on the device
// and only the picked rows are brought back.
std::vector<Spread> spread_of(raft::handle_t& handle,
                              graph_src::Source* src,
                              double fraction,
                              int n_windows,
                              double hot,
                              graph_src::StreamOrder order,
                              std::vector<vertex_t> const& pick,
                              size_t nv)
{
  auto const nw = graph_src::stream_init(src, fraction, n_windows, hot, order);

  std::vector<std::vector<int32_t>> per_win(static_cast<size_t>(nw));
  rmm::device_uvector<int32_t> deg(nv, handle.get_stream());
  std::vector<int32_t> host(nv);

  for (int w = 0; w < nw; ++w) {
    auto const win = graph_src::stream_window(src, w);
    degree_of(handle, win.d_srcs, win.num_edges, deg);
    raft::update_host(host.data(), deg.data(), nv, handle.get_stream());
    handle.sync_stream();

    auto& row = per_win[static_cast<size_t>(w)];
    row.resize(pick.size());
    for (size_t i = 0; i < pick.size(); ++i)
      row[i] = host[static_cast<size_t>(pick[i])];
  }

  std::vector<Spread> out(pick.size());
  for (size_t i = 0; i < pick.size(); ++i) {
    int32_t total = 0, best = 0, used = 0;
    for (int w = 0; w < nw; ++w) {
      auto const c = per_win[static_cast<size_t>(w)][i];
      total += c;
      if (c > 0) ++used;
      if (c > best) best = c;
    }
    out[i].wins = used;
    out[i].peak = (total > 0) ? static_cast<double>(best) / static_cast<double>(total) : 0.0;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv)
{
  auto const args  = bench::parse(argc, argv);
  auto const nw    = (args.stream_windows > 0) ? args.stream_windows : 5;
  auto* source     = graph_src::create_rmat(
    args.rmat_scale, args.rmat_edge_factor, args.device, args.symmetrize);
  graph_src::set_batch_gamma(source, args.batch_gamma);
  graph_src::set_stream_shape(source, graph_src::parse_stream_shape(args.stream_shape));
  auto const base  = graph_src::edges(source);
  auto const batch = graph_src::insert_batch(source, args.pct / 100.0);

  raft::handle_t handle{};
  auto const nv = static_cast<size_t>(base.num_vertices);

  rmm::device_uvector<int32_t> d_base(nv, handle.get_stream());
  rmm::device_uvector<int32_t> d_batch(nv, handle.get_stream());
  degree_of(handle, base.d_srcs, base.num_edges, d_base);
  degree_of(handle, batch.d_srcs, batch.num_edges, d_batch);

  rmm::device_uvector<int32_t> key(nv, handle.get_stream());
  rmm::device_uvector<vertex_t> idx(nv, handle.get_stream());
  thrust::copy(handle.get_thrust_policy(), d_base.begin(), d_base.end(), key.begin());
  thrust::sequence(handle.get_thrust_policy(), idx.begin(), idx.end());
  thrust::sort_by_key(
    handle.get_thrust_policy(), key.begin(), key.end(), idx.begin(), thrust::greater<int32_t>{});

  std::vector<int32_t> rank_deg(nv);
  std::vector<vertex_t> rank_v(nv);
  std::vector<int32_t> h_base(nv), h_batch(nv);
  raft::update_host(rank_deg.data(), key.data(), nv, handle.get_stream());
  raft::update_host(rank_v.data(), idx.data(), nv, handle.get_stream());
  raft::update_host(h_base.data(), d_base.data(), nv, handle.get_stream());
  raft::update_host(h_batch.data(), d_batch.data(), nv, handle.get_stream());
  handle.sync_stream();

  size_t live = 0;
  while (live < nv && rank_deg[live] > 0) ++live;

  int const k = 10;
  if (live < static_cast<size_t>(3 * k)) {
    std::fprintf(stderr, "too few non-isolated vertices\n");
    graph_src::destroy(source);
    return 1;
  }

  // hub, mid, low by rank among the vertices that have a base edge.
  std::vector<vertex_t> pick;
  std::vector<char const*> tier;
  auto take = [&](size_t first, char const* t) {
    for (int i = 0; i < k; ++i) {
      pick.push_back(rank_v[first + static_cast<size_t>(i)]);
      tier.push_back(t);
    }
  };
  take(0, "hub");
  take(live / 2 - static_cast<size_t>(k) / 2, "mid");
  take(live - static_cast<size_t>(k), "low");

  auto const uni = spread_of(handle,
                             source,
                             args.pct / 100.0,
                             nw,
                             args.stream_hot,
                             graph_src::StreamOrder::uniform,
                             pick,
                             nv);
  auto const bur = spread_of(handle,
                             source,
                             args.pct / 100.0,
                             nw,
                             args.stream_hot,
                             graph_src::StreamOrder::bursty,
                             pick,
                             nv);

  std::printf("# rmat s%d ef%d pct=%.1f windows=%d hot=%.2f base_E=%lld batch_E=%lld\n",
              args.rmat_scale,
              args.rmat_edge_factor,
              args.pct,
              nw,
              args.stream_hot,
              static_cast<long long>(base.num_edges),
              static_cast<long long>(batch.num_edges));
  std::printf("tier\tvertex\tstart_deg\tadded\tfinal_deg\tgrowth_pct"
              "\tuni_wins\tuni_peak\tbur_wins\tbur_peak\n");
  for (size_t i = 0; i < pick.size(); ++i) {
    auto const v = pick[i];
    auto const b = h_base[static_cast<size_t>(v)];
    auto const a = h_batch[static_cast<size_t>(v)];
    std::printf("%s\t%d\t%d\t%d\t%d\t%.2f\t%d\t%.3f\t%d\t%.3f\n",
                tier[i],
                v,
                b,
                a,
                b + a,
                (b > 0) ? 100.0 * static_cast<double>(a) / static_cast<double>(b) : 0.0,
                uni[i].wins,
                uni[i].peak,
                bur[i].wins,
                bur[i].peak);
  }

  graph_src::destroy(source);
  return 0;
}
