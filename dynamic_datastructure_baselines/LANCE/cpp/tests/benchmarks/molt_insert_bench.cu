/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Insertion cost and footprint growth for LANCE. See insert_report.h for the
 * protocol and the output contract.
 *
 * No pool allocator by default, for the same reason as the footprint
 * benchmark: a pool takes a slab up front and cudaMemGetInfo would then
 * report the slab rather than the structure, which would make the growth
 * this benchmark measures invisible.
 *
 * --rmm_pool turns one on anyway, to separate allocator cost from insertion
 * cost in the timing. The pool is never counted as memory: with it on, the
 * memory columns come from an RMM statistics adaptor, which reports the
 * bytes the structure asked for rather than the bytes the pool holds.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/insert_report.h"
#include "benchmarks/molt_profile.h"
#include "utilities/graph_source.h"

#include <cugraph/graph.hpp>
#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_graph_functions.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <memory>

#include <thrust/copy.h>
#include <thrust/sequence.h>

#include <chrono>
#include <cstdio>
#include <cstdint>

using vertex_t = int32_t;
using edge_t   = int32_t;

namespace {

rmm::device_uvector<vertex_t> copy_of(raft::handle_t const& handle,
                                     vertex_t const* p,
                                     size_t n)
{
  rmm::device_uvector<vertex_t> out(n, handle.get_stream());
  thrust::copy(handle.get_thrust_policy(), p, p + n, out.begin());
  return out;
}

}  // namespace

int main(int argc, char** argv)
{
  auto const args = bench::parse(argc, argv);

  auto* source = args.file ? graph_src::create_from_file(args.file, args.device, args.symmetrize)
                           : graph_src::create_rmat(
                               args.rmat_scale, args.rmat_edge_factor, args.device, args.symmetrize);
  graph_src::set_batch_gamma(source, args.batch_gamma);
  graph_src::set_stream_shape(source, graph_src::parse_stream_shape(args.stream_shape));
  auto const base  = graph_src::edges(source);
  auto const batch = graph_src::insert_batch(source, args.pct / 100.0);
  auto const* name = graph_src::label(source);
  insertion::emit_batch("MOLT", name, args.pct, graph_src::batch_stats(source));

  // With --rmm_pool the allocations LANCE makes during insertion are served
  // from a pool instead of the driver, so the timing no longer includes
  // cudaMalloc. Memory then has to come from the statistics adaptor: the
  // pool's own footprint is not the structure's and must not be reported.
  using pool_mr_t  = rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource>;
  using stats_mr_t = rmm::mr::statistics_resource_adaptor<pool_mr_t>;
  rmm::mr::cuda_memory_resource cuda_mr{};
  std::unique_ptr<pool_mr_t> pool_mr;
  std::unique_ptr<stats_mr_t> stats_mr;
  if (args.rmm_pool) {
    pool_mr  = std::make_unique<pool_mr_t>(&cuda_mr, size_t{1} << 30);
    stats_mr = std::make_unique<stats_mr_t>(pool_mr.get());
    rmm::mr::set_current_device_resource_ref(*stats_mr);
  }
  auto const mark = [&]() -> int64_t {
    return args.rmm_pool
             ? static_cast<int64_t>(stats_mr->get_bytes_counter().value)
             : insertion::device_used_bytes();
  };

  raft::handle_t handle{};
  auto const n_base = static_cast<size_t>(base.num_edges);

  auto const before_build = mark();

  auto vertices = rmm::device_uvector<vertex_t>(
    static_cast<size_t>(base.num_vertices), handle.get_stream());
  thrust::sequence(handle.get_thrust_policy(), vertices.begin(), vertices.end(), vertex_t{0});
  auto s = copy_of(handle, base.d_srcs, n_base);
  auto d = copy_of(handle, base.d_dsts, n_base);
  handle.sync_stream();

  // inline_low_degree and sector default to false but are true everywhere
  // else in this project; see molt_footprint_bench.cu.
  auto const t0 = std::chrono::steady_clock::now();
  auto [graph, renumber_map] =
    cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
      handle,
      std::move(vertices),
      std::move(s),
      std::move(d),
      cugraph::graph_properties_t{false, false},
      false /* renumber: the batch is in the input ID space, so keep it */,
      false /* do_expensive_check */,
      args.inline_low_degree,
      args.partition,
      args.iceberg,
      args.sector);
  // INSERT-TIME INTENT, set after the build since create_molt_graph does not grow
  // levels; a single host bool, so it is outside any device work. Off leaves the
  // structure identical to the shipped one. See bench_args.h / molt_graph_t.
  graph.set_allow_deep_levels(args.deep_levels);
  handle.sync_stream();
  auto const t1         = std::chrono::steady_clock::now();
  auto const after_build = mark();

  // Structural profile, off unless --profile. The first call has no previous
  // heights to compare against, so its escalation count reads -1; it is the
  // baseline the windows are measured from.
  rmm::device_uvector<uint8_t> prev_height(0, handle.get_stream());
  rmm::device_uvector<uint8_t> prev_inline(0, handle.get_stream());
  if (args.profile) {
    molt_profile::emit(name, args.pct, -1,
                       molt_profile::take(handle, graph, prev_height, prev_inline));
  }

  // A log line that does not say which build flags produced it is not
  // interpretable, since inline_low_degree and sector both move the footprint.
  char molt_note[160];
  std::snprintf(molt_note, sizeof(molt_note),
                "dynamic; inline=%d partition=%d iceberg=%d sector=%d deep_levels=%d rmm_pool=%d",
                int(args.inline_low_degree), int(args.partition),
                int(args.iceberg), int(args.sector), int(args.deep_levels),
                int(args.rmm_pool));

  // All three off, matching the established LANCE-against-Hornet insertion
  // benchmark. skip_present is the one that matters: with it on, every edge
  // pays a presence probe before being written, and that probe can never
  // find anything here because graph_source differenced the batch against
  // the base. Leaving it on measured a duplicate check nothing could hit.
  // STREAMING: the batch arrives as N windows rather than in one call, each
  // inserted into the structure the previous windows have already grown.
  // One STREAM line per window, then nothing else: an INSERT line would
  // claim a one-shot measurement that was never taken.
  if (args.stream_windows > 0) {
    auto const n = graph_src::stream_init(
      source, args.pct / 100.0, args.stream_windows, args.stream_hot,
      graph_src::parse_stream_order(args.stream_order));
    int64_t cum = 0;
    for (int w = 0; w < n; ++w) {
      auto const win = graph_src::stream_window(source, w);
      auto const w0  = std::chrono::steady_clock::now();
      auto const got = cugraph::molt_insert_edges(
        handle,
        graph,
        raft::device_span<vertex_t const>(win.d_srcs, static_cast<size_t>(win.num_edges)),
        raft::device_span<vertex_t const>(win.d_dsts, static_cast<size_t>(win.num_edges)),
        false /* do_expensive_check */,
        false /* unique_pairs */,
        false /* skip_present */);
      handle.sync_stream();
      auto const w1 = std::chrono::steady_clock::now();
      cum += win.num_edges;
      insertion::emit(insertion::Window{
        "MOLT", name, args.pct, w, n, args.stream_hot,
        args.stream_order,
        base.num_vertices, base.num_edges, win.num_edges, cum,
        static_cast<int64_t>(got),
        std::chrono::duration<double, std::milli>(w1 - w0).count(),
        after_build - before_build, mark() - before_build, molt_note},
        graph_src::window_stats(source, w));
      if (args.profile) {
        molt_profile::emit(name, args.pct, w,
                           molt_profile::take(handle, graph, prev_height, prev_inline));
      }
    }
    graph_src::destroy(source);
    return 0;
  }

  auto const t2 = std::chrono::steady_clock::now();
  auto const applied = cugraph::molt_insert_edges(
    handle,
    graph,
    raft::device_span<vertex_t const>(batch.d_srcs, static_cast<size_t>(batch.num_edges)),
    raft::device_span<vertex_t const>(batch.d_dsts, static_cast<size_t>(batch.num_edges)),
    false /* do_expensive_check */,
    false /* unique_pairs */,
    false /* skip_present */);
  handle.sync_stream();
  auto const t3          = std::chrono::steady_clock::now();
  auto const after_insert = mark();

  if (args.profile) {
    molt_profile::emit(name, args.pct, 0,
                       molt_profile::take(handle, graph, prev_height, prev_inline));
  }

  insertion::emit({"MOLT",
                   name,
                   args.pct,
                   base.num_vertices,
                   base.num_edges,
                   batch.num_edges,
                   static_cast<int64_t>(applied),
                   std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   std::chrono::duration<double, std::milli>(t3 - t2).count(),
                   after_build - before_build,
                   after_insert - before_build,
                   molt_note});

  graph_src::destroy(source);
  return 0;
}
