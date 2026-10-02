/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Deletion through an insertion pipeline, for LANCE. See deletion_report.h
 * for the output contract and graph_source.h for how the removal sets are
 * drawn.
 *
 * THE INSERTION HALF IS THE LOOKUP STUDY'S, UNCHANGED, so that the two
 * studies' insert_ms columns are the same measurement and a reader can put
 * them side by side. Build from the whole base, cut one percentage of new
 * edges into windows, insert window w. Then remove window w - lag's set and
 * time that separately.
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
#include "benchmarks/deletion_report.h"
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
    pool_mr  = std::make_unique<pool_mr_t>(&cuda_mr, size_t{1} << 30);
    stats_mr = std::make_unique<stats_mr_t>(pool_mr.get());
    rmm::mr::set_current_device_resource_ref(*stats_mr);
  }
  auto const mark = [&]() -> int64_t {
    return args.rmm_pool ? static_cast<int64_t>(stats_mr->get_bytes_counter().value)
                         : deletion::device_used_bytes();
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
  handle.sync_stream();

  // THE INSERTION STREAM, cut exactly as the lookup study cuts it.
  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);
  if (slices.empty()) {
    std::fprintf(stderr, "no stream windows\n");
    graph_src::destroy(source);
    return 1;
  }

  // THE REMOVAL PLAN, drawn once on the same window boundaries. Fixed before
  // the pipeline for the same reason the lookup's query set is: the windows
  // have to be comparable to each other and to the other six baselines, and
  // the expected answer has to exist before anything is timed.
  auto const from = (std::strcmp(args.delete_from, "base") == 0) ? graph_src::DeleteFrom::base
                    : (std::strcmp(args.delete_from, "mixed") == 0)
                      ? graph_src::DeleteFrom::mixed
                      : graph_src::DeleteFrom::batch;
  auto const mix  = (std::strcmp(args.delete_mix, "misses") == 0) ? graph_src::QueryMix::misses
                    : (std::strcmp(args.delete_mix, "mixed") == 0) ? graph_src::QueryMix::mixed
                                                                   : graph_src::QueryMix::hits;
  auto const n_pipeline = graph_src::delete_init(source, from, mix, args.delete_lag, 20260930u);
  if (n_pipeline <= 0) {
    std::fprintf(stderr, "no deletion plan\n");
    graph_src::destroy(source);
    return 1;
  }

  char note[224];
  std::snprintf(note,
                sizeof(note),
                "inline=%d partition=%d iceberg=%d sector=%d rmm_pool=%d hot=%.2f order=%s",
                int(args.inline_low_degree),
                int(args.partition),
                int(args.iceberg),
                int(args.sector),
                int(args.rmm_pool),
                args.stream_hot, args.stream_order);

  auto const n_stream = static_cast<int>(slices.size());
  auto const pct      = slices.front().pct;
  int64_t live        = base.num_edges;

  for (int w = 0; w < n_pipeline; ++w) {
    // THE INSERT HALF. The last `lag` windows insert nothing: the stream is
    // exhausted and they only drain what is left, which is where a structure
    // that never reuses a removed slot shows it.
    double insert_ms   = 0.0;
    int64_t insert_edges = 0;
    if (w < n_stream) {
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

      insert_ms    = std::chrono::duration<double, std::milli>(i1 - i0).count();
      insert_edges = static_cast<int64_t>(win.num_edges);
      live += static_cast<int64_t>(got);
    }

    // THE DELETE HALF, on its own clock. Empty while the lag has not been
    // made up, and the row is still emitted so that the insert-only windows
    // are on the record rather than silently missing.
    auto const del   = graph_src::delete_window(source, w);
    auto const n_del = static_cast<size_t>(del.num_edges);

    double delete_ms     = 0.0;
    double freed_gib     = 0.0;
    int64_t removed       = 0;
    int64_t still_present = 0;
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

    auto const wrong =
      (removed > expect_removed ? removed - expect_removed : expect_removed - removed) +
      still_present;

    deletion::emit(deletion::Deletion{"MOLT",
                                      name,
                                      pct,
                                      w,
                                      n_pipeline,
                                      args.delete_lag,
                                      base.num_vertices,
                                      base.num_edges,
                                      insert_edges,
                                      static_cast<int64_t>(n_del),
                                      live,
                                      insert_ms,
                                      0.0,  // no index: a delete needs nothing rebuilt
                                      delete_ms,
                                      removed,
                                      expect_removed,
                                      wrong,
                                      freed_gib,
                                      mark() - before_build,
                                      args.delete_from,
                                      args.delete_mix,
                                      "probe",
                                      note},
                   graph_src::window_stats(source, w));
  }

  graph_src::destroy(source);
  return 0;
}
