/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * What is actually in an insertion batch?
 *
 * Diagnostic, not a measurement. graph_source canonicalises the batch, which
 * sorts it by (src, dst), and then hands back a prefix of that array for a
 * fraction below 100%. A prefix of a source-sorted list is every edge of the
 * lowest-numbered sources, so this reports the source range each fraction
 * actually touches and how the new edges are spread over vertices.
 */

#include "benchmarks/bench_args.h"
#include "utilities/graph_source.h"

#include <raft/core/handle.hpp>
#include <rmm/device_uvector.hpp>

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/distance.h>
#include <thrust/extrema.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <cstdio>
#include <vector>

using vertex_t = int32_t;

int main(int argc, char** argv)
{
  auto const args = bench::parse(argc, argv);
  auto* source    = graph_src::create_rmat(
    args.rmat_scale, args.rmat_edge_factor, args.device, args.symmetrize);
  graph_src::set_batch_gamma(source, args.batch_gamma);
  graph_src::set_stream_shape(source, graph_src::parse_stream_shape(args.stream_shape));
  auto const base = graph_src::edges(source);

  raft::handle_t handle{};
  auto policy = handle.get_thrust_policy();

  std::printf("base: V=%d E=%lld\n",
              base.num_vertices, static_cast<long long>(base.num_edges));
  std::printf("%8s %14s %10s %10s %12s %10s\n",
              "pct", "batch_E", "min_src", "max_src", "distinct_src", "cover%");

  for (double pct : {0.1, 1.0, 10.0, 20.0, 40.0, 80.0}) {
    auto const b = graph_src::insert_batch(source, pct / 100.0);
    auto const n = static_cast<size_t>(b.num_edges);
    if (n == 0) continue;

    auto const mm = thrust::minmax_element(policy, b.d_srcs, b.d_srcs + n);
    vertex_t lo{}, hi{};
    raft::update_host(&lo, mm.first, 1, handle.get_stream());
    raft::update_host(&hi, mm.second, 1, handle.get_stream());

    rmm::device_uvector<vertex_t> u(n, handle.get_stream());
    thrust::copy(policy, b.d_srcs, b.d_srcs + n, u.begin());
    thrust::sort(policy, u.begin(), u.end());
    auto const distinct = static_cast<size_t>(
      thrust::distance(u.begin(), thrust::unique(policy, u.begin(), u.end())));
    handle.sync_stream();

    std::printf("%7.1f%% %14lld %10d %10d %12lld %9.2f%%\n",
                pct,
                static_cast<long long>(n),
                lo,
                hi,
                static_cast<long long>(distinct),
                100.0 * static_cast<double>(distinct) /
                  static_cast<double>(base.num_vertices));
  }

  graph_src::destroy(source);
  return 0;
}
