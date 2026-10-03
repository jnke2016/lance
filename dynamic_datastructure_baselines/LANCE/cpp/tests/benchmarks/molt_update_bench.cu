/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * A SLIDING WINDOW OVER A GRAPH STREAM, for LANCE, which is PVLDB
 * 11(1):107-120's update experiment: "Whenever the window slides, we need to
 * update the graph by deleting expired edges and inserting arrived edges
 * until there are no new edges left in the stream." One update is therefore
 * BOTH halves, and the live edge count comes back to where it started. See
 * update_report.h for the output contract, graph_source.h for how the
 * arrivals and the expirations are drawn, and
 * IPDPS/figure_script/update/update_sliding_window/README.md for the whole
 * protocol and for which parts of it are theirs and which are ours.
 *
 * EXPIRE FIRST, THEN ADMIT, in the order that sentence gives them, with the
 * two halves on separate clocks where the API has two entry points and on
 * one clock where it has one. update_ms is the slide; insert_ms and
 * delete_ms are -1 when the call cannot be split.
 *
 * THE INSERTION HALF IS THE LOOKUP STUDY'S, UNCHANGED, so insert_ms stays
 * the same measurement across the studies. What is new is that every window
 * also expires a slice of the base of its own size, so nothing grows: at
 * --pcts 100 the base has drained completely and the live graph is the
 * arrival stream alone.
 *
 * ONE ROW PER WINDOW AND ONE MODE, unlike the lookup. molt_lookup_mode_t
 * picks how a probe is parallelised and all three are worth a row; deletion
 * has one kernel per path and no such choice, so the mode here only appears
 * in the untimed check below, where level_per_thread is used because it is
 * the mode the lookup study found holds up as depth accumulates.
 *
 * WHAT `wrong` COUNTS, and it is two independent failures rather than one.
 * First, the reported count against the number of that window's edges that
 * were actually present: a delete that reports removing a pair screened
 * absent from the base and the whole batch has removed something it invented.
 * Second, a lookup over the whole window afterwards, which must find nothing:
 * a delete that reports the right count but leaves the key reachable has
 * failed at the thing deletion is for. The second check is what a tombstone
 * design has to earn, because an erased slot that still ends a probe early
 * would pass the first and fail this one, on a LATER key rather than the
 * removed one.
 *
 * `freed_GiB` IS KEY-SLOT CAPACITY, taken from molt_delete_edges' own
 * out-parameter, and it is not memory returned to the driver. LANCE returns
 * none; what it does is make the slot claimable again, so the number is what
 * the next insertion can use without growing. total_MiB beside it is what is
 * still resident, and the two together are the whole of the space story.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/update_report.h"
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

rmm::device_uvector<vertex_t> copy_of(raft::handle_t const& handle, vertex_t const* p, size_t n)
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
    return args.rmm_pool ? static_cast<int64_t>(stats_mr->get_bytes_counter().value)
                         : update::device_used_bytes();
  };

  raft::handle_t handle{};
  auto const n_base = static_cast<size_t>(base.num_edges);

  auto const before_build = mark();

  auto vertices =
    rmm::device_uvector<vertex_t>(static_cast<size_t>(base.num_vertices), handle.get_stream());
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
  // INSERT-TIME INTENT, set after the build since create_molt_graph does not grow
  // levels. Off leaves the structure identical to the shipped one; see bench_args.h.
  graph.set_allow_deep_levels(args.deep_levels);
  handle.sync_stream();

  // THE INSERTION STREAM, cut exactly as the lookup study cuts it.
  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);
  if (slices.empty()) {
    std::fprintf(stderr, "no stream windows\n");
    graph_src::destroy(source);
    return 1;
  }

  // THE ARRIVALS CANNOT OUTNUMBER THE BASE. delete_init indexes its expiry
  // permutation modulo the base size, so a batch larger than the graph would
  // expire the same edge twice and the live count would fall. --pcts 100 is
  // the largest this protocol admits, and it is the point at which the base
  // has drained completely and the live graph is the arrival batch alone.
  int64_t plan_E = 0;
  for (auto const& sl : slices) { plan_E += sl.count; }
  if (plan_E > base.num_edges) {
    std::fprintf(stderr,
                 "update: the stream holds %lld edges but the base has only %lld, so the expiry "
                 "would wrap and remove an edge twice; use --pcts 100 or less\n",
                 static_cast<long long>(plan_E),
                 static_cast<long long>(base.num_edges));
    graph_src::destroy(source);
    return 1;
  }

  // THE REMOVAL PLAN, drawn once on the same window boundaries. Fixed before
  // the pipeline for the same reason the lookup's query set is: the windows
  // have to be comparable to each other and to the other six baselines, and
  // the expected answer has to exist before anything is timed.
  // THE EXPIRY PLAN IS NOT A CHOICE HERE. A sliding window expires edges that
  // are live, in an order fixed before the pipeline, with no lag, so the plan
  // is base / hits / 0 and nothing else. --delete_from, --delete_mix and
  // --delete_lag are what the deletion study varies; each of them would break
  // this protocol, so none is read.
  auto const n_pipeline = graph_src::delete_init(
    source, graph_src::DeleteFrom::base, graph_src::QueryMix::hits, 0, 20261001u);
  if (n_pipeline <= 0) {
    std::fprintf(stderr, "no expiry plan\n");
    graph_src::destroy(source);
    return 1;
  }

  char note[224];
  std::snprintf(note,
                sizeof(note),
                "inline=%d partition=%d iceberg=%d sector=%d deep_levels=%d rmm_pool=%d hot=%.2f order=%s",
                int(args.inline_low_degree),
                int(args.partition),
                int(args.iceberg),
                int(args.sector),
                int(args.deep_levels),
                int(args.rmm_pool),
                args.stream_hot, args.stream_order);

  auto const n_stream = static_cast<int>(slices.size());
  auto const pct      = slices.front().pct;
  int64_t live        = base.num_edges;

  static_cast<void>(n_stream);  // with no lag every slide has both halves

  for (int w = 0; w < n_pipeline; ++w) {
    // EXPIRE FIRST, THEN ADMIT, which is the order the paper states: "we need
    // to update the graph by deleting expired edges and inserting arrived
    // edges". It also keeps the live count from ever exceeding the window
    // size, so the footprint of a slide is the footprint of the window.
    auto const del   = graph_src::delete_window(source, w);
    auto const n_del = static_cast<size_t>(del.num_edges);

    double delete_ms          = 0.0;
    double freed_gib          = 0.0;
    int64_t removed           = 0;
    int64_t still_present     = 0;
    auto const expect_removed = graph_src::delete_expected_removed(source, w);

    if (n_del > 0) {
      auto const majors = raft::device_span<vertex_t const>(del.d_srcs, n_del);
      auto const minors = raft::device_span<vertex_t const>(del.d_dsts, n_del);

      auto const d0   = std::chrono::steady_clock::now();
      auto const gone = cugraph::detail::molt_delete_edges<vertex_t, edge_t, false, false>(
        handle,
        graph,
        majors,
        minors,
        cugraph::molt_dummy_property_view_t{},
        &freed_gib);
      handle.sync_stream();
      auto const d1 = std::chrono::steady_clock::now();

      delete_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
      removed   = static_cast<int64_t>(gone);
      live -= removed;

      // OUTSIDE THE TIMER. Every edge of the window is looked up again and
      // none of them may be found, whether it was present and has just been
      // removed or was never there. This is the check a tombstone design owes
      // the reader: a slot that still stops a probe would keep the right
      // count and lose a DIFFERENT key, and only a probe catches that.
      auto const found = cugraph::detail::molt_lookup_edges<vertex_t, edge_t>(
        handle,
        graph.view().device_view(),
        majors,
        minors,
        cugraph::detail::molt_lookup_mode_t::level_per_thread);
      handle.sync_stream();
      still_present = static_cast<int64_t>(
        thrust::count(handle.get_thrust_policy(), found.begin(), found.end(), uint8_t{1}));
    }

    // THE ADMIT HALF, on its own clock. The slot the expiry just freed is
    // the slot this window would like to use, so whether the two halves cost
    // what they cost in isolation is exactly the question.
    auto const win   = graph_src::stream_window(source, w);
    auto const n_win = static_cast<size_t>(win.num_edges);

    auto const i0  = std::chrono::steady_clock::now();
    auto const got = cugraph::molt_insert_edges(
      handle,
      graph,
      raft::device_span<vertex_t const>(win.d_srcs, n_win),
      raft::device_span<vertex_t const>(win.d_dsts, n_win),
      false /* do_expensive_check */,
      false /* unique_pairs */,
      false /* skip_present */);
    handle.sync_stream();
    auto const i1 = std::chrono::steady_clock::now();

    auto const insert_ms    = std::chrono::duration<double, std::milli>(i1 - i0).count();
    auto const insert_edges = static_cast<int64_t>(win.num_edges);
    live += static_cast<int64_t>(got);

    auto const wrong =
      (removed > expect_removed ? removed - expect_removed : expect_removed - removed) +
      still_present;

    // NOT FUSED. This system has two entry points and nothing that takes both
    // halves, so a slide costs two passes over the structure and update_ms is
    // their sum. See update_report.h for which two of the seven can fuse and
    // why that asymmetry is a result rather than a harness limitation.
    auto const update_ms     = (insert_ms < 0.0 || delete_ms < 0.0) ? -1.0 : insert_ms + delete_ms;
    auto const insert_ms_out = insert_ms;
    auto const delete_ms_out = delete_ms;
    int const fused          = 0;

    update::emit(update::Update{.baseline       = "MOLT",
                                .graph          = name,
                                .pct            = pct,
                                .w              = w,
                                .n_windows      = n_pipeline,
                                .num_vertices   = base.num_vertices,
                                .base_edges     = base.num_edges,
                                .insert_edges   = insert_edges,
                                .delete_edges   = static_cast<int64_t>(n_del),
                                .live_edges     = live,
                                .update_ms      = update_ms,
                                .insert_ms      = insert_ms_out,
                                .index_ms       = 0.0,
                                .delete_ms      = delete_ms_out,
                                .removed        = removed,
                                .expect_removed = expect_removed,
                                .wrong          = wrong,
                                .freed_GiB      = freed_gib,
                                .total_bytes    = mark() - before_build,
                                .fused          = fused,
                                .mechanism      = "probe",
                                .note           = note},
                 graph_src::window_stats(source, w));
  }

  graph_src::destroy(source);
  return 0;
}
