/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Point lookup through an insertion pipeline, for LANCE. See lookup_report.h
 * for the protocol and the output contract.
 *
 * THREE MODES, ONE ROW EACH. molt_lookup_mode_t is not a tuning knob with an
 * obvious default: warp_per_query spends 31 idle lanes to make the block
 * compare a single instruction, thread_per_query keeps 32x the queries in
 * flight and compares serially in registers, and level_per_thread gives four
 * lanes to each query so that a warp holds eight and still issues 32
 * independent requests. Depth is what accumulates through this pipeline, and
 * level_per_thread is the mode built for it, so all three are run and the
 * baseline column carries which one.
 *
 * THE INDEX IS FREE HERE, unlike the scan. A lookup reads a descriptor and
 * probes a bucket; there is no work list to flatten and no prefix sum to
 * take, so index_ms is 0 and every millisecond is the query. That is the
 * honest comparison against the two PMAs, whose sorted order is likewise
 * already paid for inside their insertion time.
 *
 * THE BUILD FLAGS ARE THE ONES EVERY OTHER LANCE MEASUREMENT USES, partition,
 * iceberg, inline and sector, passed by the runner rather than defaulted
 * here, because create_molt_graph_from_edgelist defaults three of them off.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/lookup_report.h"
#include "benchmarks/scan_stages.h"
#include "structure/detail/molt_probe.cuh"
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

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/inner_product.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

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

struct mode_entry_t {
  char const* name;
  cugraph::detail::molt_lookup_mode_t mode;
};

}  // namespace

int main(int argc, char** argv)
{
  auto const args = bench::parse(argc, argv);

  auto* source = args.file ? graph_src::create_from_file(args.file, args.device, args.symmetrize)
                           : graph_src::create_rmat(
                               args.rmat_scale, args.rmat_edge_factor, args.device, args.symmetrize);
  auto const base  = graph_src::edges(source);
  auto const* name = graph_src::label(source);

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
             : lookup::device_used_bytes();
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

  auto [graph, renumber_map] =
    cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
      handle,
      std::move(vertices),
      std::move(s),
      std::move(d),
      cugraph::graph_properties_t{false, false},
      false /* renumber */,
      false /* do_expensive_check */,
      args.inline_low_degree,
      args.partition,
      args.iceberg,
      args.sector);
  handle.sync_stream();

  // THE LADDER, and the batch it is cut from; see scan_stages.h.
  auto const pcts    = scanning::parse_pcts(args.pcts);
  auto const slices  = scanning::plan(pcts, args.windows, args.stream_hot, source);

  // THE QUERY SET IS DRAWN ONCE, before the pipeline, and never regenerated.
  // It has to be identical at every window for the windows to be comparable,
  // and identical across baselines for the baselines to be. Its answer is
  // constant too, which is what the check below relies on.
  auto const mix  = (std::strcmp(args.lookup_mix, "hits") == 0)   ? graph_src::QueryMix::hits
                    : (std::strcmp(args.lookup_mix, "misses") == 0) ? graph_src::QueryMix::misses
                                                                    : graph_src::QueryMix::mixed;
  auto const draw = (std::strcmp(args.lookup_draw, "vertex") == 0)
                      ? graph_src::QueryDraw::vertex_uniform
                      : graph_src::QueryDraw::edge_uniform;
  auto const n_q = graph_src::query_init(source, mix, draw, args.queries, 20260929u);
  if (n_q <= 0) {
    std::fprintf(stderr, "no queries generated\n");
    graph_src::destroy(source);
    return 1;
  }
  auto const q      = graph_src::queries(source);
  auto const* want  = graph_src::query_expected(source);
  auto const majors = raft::device_span<vertex_t const>(q.d_srcs, static_cast<size_t>(n_q));
  auto const minors = raft::device_span<vertex_t const>(q.d_dsts, static_cast<size_t>(n_q));
  auto const expect_found = thrust::count(
    handle.get_thrust_policy(), want, want + n_q, uint8_t{1});

  char note[192];
  std::snprintf(note, sizeof(note),
                "inline=%d partition=%d iceberg=%d sector=%d rmm_pool=%d queries=%lld",
                int(args.inline_low_degree), int(args.partition),
                int(args.iceberg), int(args.sector), int(args.rmm_pool),
                static_cast<long long>(n_q));

  std::vector<mode_entry_t> modes;
  auto const want_mode = [&](char const* m) {
    return std::strcmp(args.lookup_mode, "all") == 0 ||
           std::strcmp(args.lookup_mode, m) == 0;
  };
  if (want_mode("thread")) {
    modes.push_back({"MOLT_thread", cugraph::detail::molt_lookup_mode_t::thread_per_query});
  }
  if (want_mode("warp")) {
    modes.push_back({"MOLT_warp", cugraph::detail::molt_lookup_mode_t::warp_per_query});
  }
  if (want_mode("level")) {
    modes.push_back({"MOLT_level", cugraph::detail::molt_lookup_mode_t::level_per_thread});
  }

  int64_t cum = 0;
  for (auto const& sl : slices) {
    auto const win   = graph_src::stream_window(source, sl.w);
    auto const n_win = static_cast<size_t>(win.num_edges);

    auto const w0  = std::chrono::steady_clock::now();
    auto const got = cugraph::molt_insert_edges(
      handle,
      graph,
      raft::device_span<vertex_t const>(win.d_srcs, n_win),
      raft::device_span<vertex_t const>(win.d_dsts, n_win),
      false /* do_expensive_check */,
      false /* unique_pairs */,
      false /* skip_present */);
    handle.sync_stream();
    auto const w1 = std::chrono::steady_clock::now();
    cum += static_cast<int64_t>(got);
    auto const insert_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();

    auto const resident = mark() - before_build;
    auto const view     = graph.view().device_view();

    for (auto const& m : modes) {
      // ONE UNTIMED PASS FIRST, per mode. Whichever mode ran first would
      // otherwise pay for pulling the descriptors into L2 and for growing the
      // RMM pool, and the scan study measured that as enough to invert the
      // ordering of two passes over the same structure.
      {
        auto warm = cugraph::detail::molt_lookup_edges<vertex_t, edge_t>(
          handle, view, majors, minors, m.mode);
        handle.sync_stream();
      }

      auto const t0    = std::chrono::steady_clock::now();
      auto const found = cugraph::detail::molt_lookup_edges<vertex_t, edge_t>(
        handle, view, majors, minors, m.mode);
      handle.sync_stream();
      auto const t1 = std::chrono::steady_clock::now();

      // OUTSIDE THE TIMER. Two reductions over the result: how many hits were
      // reported, and how many results disagree with the answer drawn with
      // the query set. A disagreement is a wrong lookup, not a slow one.
      auto const n_found = static_cast<int64_t>(thrust::count(
        handle.get_thrust_policy(), found.begin(), found.end(), uint8_t{1}));
      auto const wrong = static_cast<int64_t>(thrust::inner_product(
        handle.get_thrust_policy(),
        found.begin(),
        found.end(),
        want,
        int64_t{0},
        thrust::plus<int64_t>{},
        [] __device__(uint8_t a, uint8_t b) { return (a != b) ? int64_t{1} : int64_t{0}; }));

      lookup::emit(lookup::Lookup{
        m.name, name, sl.pct, sl.w, sl.n_windows,
        base.num_vertices, base.num_edges, sl.count, cum,
        insert_ms,
        0.0,  // no index: a probe needs nothing rebuilt after an insertion
        std::chrono::duration<double, std::milli>(t1 - t0).count(),
        n_q, n_found, expect_found, wrong,
        resident,
        args.lookup_mix, args.lookup_draw, "probe", note});
    }
  }

  graph_src::destroy(source);
  return 0;
}
