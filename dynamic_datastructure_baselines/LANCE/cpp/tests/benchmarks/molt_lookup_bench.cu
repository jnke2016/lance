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

// ===================== BEGIN probe-count profiling toggle ====================
// NON-PAPER, throwaway. Define MOLT_PROBE_COUNT (here or via -D) to turn the
// thread probe's per-bucket / per-level tallies on and dump a PROBECOUNT line at
// the end; see molt_count in molt_probe.cuh. TIMING IS MEANINGLESS when on (every
// bucket read becomes a global atomic), so a count build is run separately from a
// timing build. Leave commented for every normal build. Remove this block + the
// PROBECOUNT dump below to revert.
// #define MOLT_PROBE_COUNT 1
// ====================== END probe-count profiling toggle =====================
#include "benchmarks/bench_args.h"
#include "benchmarks/lookup_report.h"
#include "benchmarks/molt_profile.h"
#include "benchmarks/scan_stages.h"
#include "structure/detail/molt_delete.cuh"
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
  graph_src::set_batch_gamma(source, args.batch_gamma);
  graph_src::set_stream_shape(source, graph_src::parse_stream_shape(args.stream_shape));
  auto const base  = graph_src::edges(source);
  auto const* name = graph_src::label(source);

  using pool_mr_t  = rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource>;
  using stats_mr_t = rmm::mr::statistics_resource_adaptor<pool_mr_t>;
  rmm::mr::cuda_memory_resource cuda_mr{};
  std::unique_ptr<pool_mr_t> pool_mr;
  std::unique_ptr<stats_mr_t> stats_mr;
  if (args.rmm_pool) {
    // MAXPOOL: pre-grab one large contiguous arena up front rather than letting the
    // pool grow in geometric chunks. At high scale a single big request (the batch
    // and structure) can fail to FRAGMENTATION on a device that still holds the free
    // bytes, which is what the 22.8 GiB failure on an otherwise-empty 95 GiB card was.
    // The base R-MAT source was allocated before this on the default resource, so the
    // pool takes a share of what is free NOW; the statistics adaptor still counts only
    // the bytes actually sub-allocated, so the memory columns stay honest.
    // ORIGINAL: pool_mr_t(&cuda_mr, size_t{1} << 30) — 1 GiB initial, grow on demand.
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    // the pool requires the initial size to be a multiple of 256 bytes, so round down.
    size_t pool_sz = static_cast<size_t>(static_cast<double>(free_b) * 0.90);
    pool_sz &= ~static_cast<size_t>(255);
    pool_mr  = std::make_unique<pool_mr_t>(&cuda_mr, pool_sz, pool_sz);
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
  // Set after the build, as in molt_insert_bench.cu: create_molt_graph does not
  // grow levels, so the cap only matters to the windows inserted below.
  graph.set_allow_deep_levels(args.deep_levels);
  handle.sync_stream();

  // THE LADDER, and the batch it is cut from; see scan_stages.h.
  auto const pcts    = scanning::parse_pcts(args.pcts);
  auto const slices  = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  // THE QUERY SET IS DRAWN ONCE, before the pipeline, and never regenerated.
  // It has to be identical at every window for the windows to be comparable,
  // and identical across baselines for the baselines to be. Its ANSWER is not
  // constant, because half of it asks about edges this pipeline inserts; that
  // is read per window below.

  // WHAT THE STRUCTURE HAS BEEN THROUGH BEFORE THE PROBE, which is the state
  // a point query runs against and is not a property of the query.
  // --lookup_history slide turns this pipeline into the sliding window of
  // PVLDB 11(1):107-120: every window expires a slice of the base of its own
  // size before admitting its arrivals, so the live edge count is the same at
  // every probe and the only thing that separates the first probe from the
  // last is what the structure has been through. Under the default, insert,
  // nothing is expired and probe cost mixes size with history.
  //
  // IT HAS TO RUN BEFORE query_init, which draws its base hits from the base
  // edges this plan never takes. A base hit is recorded as present at every
  // window, and an expired one would make that answer false. See
  // graph_source.h.
  auto const slide = std::strcmp(args.lookup_history, "slide") == 0;
  if (slide) {
    // THE ARRIVALS CANNOT OUTNUMBER THE BASE. delete_init indexes its expiry
    // permutation modulo the base size, so a stream larger than the graph
    // would expire the same edge twice and the live count would fall instead
    // of holding. --pcts 100 is the largest this protocol admits.
    int64_t plan_E = 0;
    for (auto const& sl : slices) { plan_E += sl.count; }
    if (plan_E > base.num_edges) {
      std::fprintf(stderr,
                   "--lookup_history slide needs the stream to fit in the base: stream has %lld "
                   "edges and the base has %lld; lower --pcts\n",
                   static_cast<long long>(plan_E),
                   static_cast<long long>(base.num_edges));
      graph_src::destroy(source);
      return 1;
    }
    auto const n_plan = graph_src::delete_init(
      source, graph_src::DeleteFrom::base, graph_src::QueryMix::hits, 0, 20261001u);
    if (n_plan < static_cast<int>(slices.size())) {
      std::fprintf(stderr,
                   "the expiry plan covers %d windows and the stream has %zu\n",
                   n_plan,
                   slices.size());
      graph_src::destroy(source);
      return 1;
    }
  }

  auto const mix  = (std::strcmp(args.lookup_mix, "hits") == 0)   ? graph_src::QueryMix::hits
                    : (std::strcmp(args.lookup_mix, "misses") == 0) ? graph_src::QueryMix::misses
                                                                    : graph_src::QueryMix::mixed;
  auto const draw = (std::strcmp(args.lookup_draw, "vertex") == 0)
                      ? graph_src::QueryDraw::vertex_uniform
                      : graph_src::QueryDraw::edge_uniform;
  auto const n_q = graph_src::query_init(
    source, mix, draw, graph_src::parse_query_from(args.lookup_from), args.queries,
    20260929u);
  if (n_q <= 0) {
    std::fprintf(stderr, "no queries generated\n");
    graph_src::destroy(source);
    return 1;
  }
  auto const q      = graph_src::queries(source);
  auto const majors = raft::device_span<vertex_t const>(q.d_srcs, static_cast<size_t>(n_q));
  auto const minors = raft::device_span<vertex_t const>(q.d_dsts, static_cast<size_t>(n_q));

  char note[192];
  std::snprintf(note, sizeof(note),
                "inline=%d partition=%d iceberg=%d sector=%d deep_levels=%d rmm_pool=%d "
                "queries=%lld hot=%.2f order=%s",
                int(args.inline_low_degree), int(args.partition),
                int(args.iceberg), int(args.sector), int(args.deep_levels),
                int(args.rmm_pool),
                static_cast<long long>(n_q), args.stream_hot, args.stream_order);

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
  if (want_mode("truelevel_uncap")) {
    modes.push_back(
      {"MOLT_truelevel_uncap", cugraph::detail::molt_lookup_mode_t::true_level_uncapped});
  }
  if (want_mode("truelevel_cap")) {
    modes.push_back(
      {"MOLT_truelevel_cap", cugraph::detail::molt_lookup_mode_t::true_level_capped});
  }

  int64_t cum = 0;
  // EXPIRATIONS SO FAR, from the plan rather than from each structure's own
  // counter; see the note on live_edges in lookup_report.h.
  int64_t expired = 0;
  for (auto const& sl : slices) {
    auto const win   = graph_src::stream_window(source, sl.w);
    auto const n_win = static_cast<size_t>(win.num_edges);

    // EXPIRE FIRST, THEN ADMIT, the order the sliding window states: "we need
    // to update the graph by deleting expired edges and inserting arrived
    // edges". Expiring first also keeps the live count from ever rising above
    // the constant it is meant to hold, so no probe sees a graph larger than
    // the one window 0 saw.
    double delete_ms = -1.0;
    if (slide) {
      auto const del   = graph_src::delete_window(source, sl.w);
      auto const n_del = static_cast<size_t>(del.num_edges);
      if (n_del > 0) {
        double freed_gib = 0.0;
        auto const d0    = std::chrono::steady_clock::now();
        cugraph::detail::molt_delete_edges<vertex_t, edge_t, false, false>(
          handle,
          graph,
          raft::device_span<vertex_t const>(del.d_srcs, n_del),
          raft::device_span<vertex_t const>(del.d_dsts, n_del),
          cugraph::molt_dummy_property_view_t{},
          &freed_gib);
        handle.sync_stream();
        auto const d1 = std::chrono::steady_clock::now();
        delete_ms     = std::chrono::duration<double, std::milli>(d1 - d0).count();
      }
      expired += graph_src::delete_expected_removed(source, sl.w);
    }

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

    // THE ANSWER AT THIS WINDOW. Half the queries ask about edges this
    // pipeline inserts, and those are a legitimate miss until their own
    // window lands, so the expected answer moves with w instead of being one
    // constant for the whole run. Rebuilt outside every timer.
    auto const* want        = graph_src::query_expected(source, sl.w);
    auto const expect_found = graph_src::query_expected_count(source, sl.w);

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

      auto row = lookup::Lookup{
        m.name, name, sl.pct, sl.w, sl.n_windows,
        base.num_vertices, base.num_edges, sl.count, cum,
        insert_ms,
        0.0,  // no index: a probe needs nothing rebuilt after an insertion
        std::chrono::duration<double, std::milli>(t1 - t0).count(),
        n_q, graph_src::query_base_count(source), graph_src::query_batch_count(source),
        n_found, expect_found, wrong,
        resident,
        args.lookup_mix, args.lookup_draw, args.lookup_from, "probe", note};
      // SET BY NAME, not by position: see the note at the end of Lookup.
      row.delete_ms  = delete_ms;
      // THE WHOLE SLIDE, which for a two-entry-point API is the sum of its
      // halves. delete_ms is -1 when the window had nothing to expire, so the
      // sum is only taken when there was a delete to add. fused stays 0: see
      // the note at the end of Lookup for which two of the seven are not.
      row.update_ms  = (delete_ms < 0.0) ? insert_ms : (insert_ms + delete_ms);
      row.live_edges = slide ? (base.num_edges + cum - expired) : int64_t{-1};
      row.history    = args.lookup_history;
      lookup::emit(row, graph_src::window_stats(source, sl.w));
    }
  }

  // STRUCTURAL PROFILE of the final (last-window) graph, gated on --profile and
  // outside every timer. Reports the level histogram so the row-slot ablation
  // can see how deep the slide protocol drives the structure. prev_* are empty,
  // so escalations read -1 (no baseline); every other field is a snapshot.
  if (args.profile) {
    rmm::device_uvector<uint8_t> ph(0, handle.get_stream());
    rmm::device_uvector<uint8_t> pi(0, handle.get_stream());
    molt_profile::emit(name,
                       pcts.empty() ? 0.0 : pcts.back(),
                       static_cast<int>(slices.size()) - 1,
                       molt_profile::take(handle, graph, ph, pi));
  }

#ifdef MOLT_PROBE_COUNT
  // Dump the thread-path tallies accumulated over every lookup pass. Reported as
  // per-query averages (robust to pass count) plus the bucket-outcome split;
  // full_frac is the fraction of bucket reads that hit a FULL bucket and had to
  // keep walking -- the locality signal that separates the cheap common case
  // from the expensive continuation.
  {
    using cugraph::detail::molt_count::level_cap;
    using cugraph::detail::molt_count::walk_cap;
    unsigned long long h_level[level_cap + 1]      = {};
    unsigned long long h_bucket[3]                 = {};
    unsigned long long h_query[2]                  = {};
    unsigned long long h_walk[2][walk_cap + 1]     = {};
    cudaMemcpyFromSymbol(h_level, cugraph::detail::molt_count::level, sizeof(h_level));
    cudaMemcpyFromSymbol(h_bucket, cugraph::detail::molt_count::bucket, sizeof(h_bucket));
    cudaMemcpyFromSymbol(h_query, cugraph::detail::molt_count::query, sizeof(h_query));
    cudaMemcpyFromSymbol(h_walk, cugraph::detail::molt_count::walk, sizeof(h_walk));
    unsigned long long const q       = h_query[0] + h_query[1];
    unsigned long long const buckets = h_bucket[0] + h_bucket[1] + h_bucket[2];
    unsigned long long levels        = 0;
    for (int i = 0; i <= static_cast<int>(level_cap); ++i) { levels += h_level[i]; }
    double const denom = q ? static_cast<double>(q) : 1.0;
    std::printf("PROBECOUNT graph=\"%s\" draw=%s probe_queries=%llu buckets_per_q=%.4f "
                "levels_per_q=%.4f full=%llu miss_stop=%llu hit=%llu full_frac=%.4f\n",
                name, args.lookup_draw, q,
                static_cast<double>(buckets) / denom,
                static_cast<double>(levels) / denom,
                h_bucket[0], h_bucket[1], h_bucket[2],
                buckets ? static_cast<double>(h_bucket[0]) / static_cast<double>(buckets) : 0.0);
    // Per-LEVEL bucket-walk length: how many buckets one level's walk reads before
    // it hits or stops (hit+miss combined), saturating at walk_cap. This is the
    // per-level-thread work, whose tail is the straggler that sets level-mode
    // latency. Reports the histogram and the mean/tail.
    unsigned long long walks = 0, walk_sum = 0, walk_tail = 0;
    for (int n = 0; n <= static_cast<int>(walk_cap); ++n) {
      auto const c = h_walk[0][n] + h_walk[1][n];
      walks += c;
      walk_sum += static_cast<unsigned long long>(n) * c;
      if (n >= 3) { walk_tail += c; }
    }
    std::printf("WALKDIST graph=\"%s\" draw=%s level_walks=%llu mean_walk=%.4f tail3plus_frac=%.4f "
                "w1=%llu w2=%llu w3=%llu w4=%llu w5=%llu w6=%llu w7=%llu w8plus=%llu\n",
                name, args.lookup_draw, walks,
                walks ? static_cast<double>(walk_sum) / static_cast<double>(walks) : 0.0,
                walks ? static_cast<double>(walk_tail) / static_cast<double>(walks) : 0.0,
                h_walk[0][1] + h_walk[1][1], h_walk[0][2] + h_walk[1][2],
                h_walk[0][3] + h_walk[1][3], h_walk[0][4] + h_walk[1][4],
                h_walk[0][5] + h_walk[1][5], h_walk[0][6] + h_walk[1][6],
                h_walk[0][7] + h_walk[1][7], h_walk[0][8] + h_walk[1][8]);
    std::fflush(stdout);
  }
#endif

  graph_src::destroy(source);
  return 0;
}
