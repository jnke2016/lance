/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Neighborhood scan through an insertion pipeline, for LANCE. See
 * scan_report.h for the protocol and the output contract.
 *
 * THE BUILD FLAGS ARE THE ONES EVERY OTHER LANCE MEASUREMENT USES, partition,
 * iceberg, inline and sector, passed by the runner rather than defaulted here,
 * because create_molt_graph_from_edgelist defaults three of them off and would
 * otherwise measure a different structure than the rest of the paper.
 *
 * THE INDEX IS REBUILT AFTER EVERY WINDOW. molt_make_block_list flattens the
 * buckets of every vertex into one work list, and an insertion that spills adds
 * buckets the list does not contain, so a list carried across a window would
 * both miss keys and understate the cost. It is therefore rebuilt and timed as
 * `index_ms`, separately from the enumeration it enables.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/scan_report.h"
#include "benchmarks/scan_sample.h"
#include "benchmarks/scan_stages.h"
#include "benchmarks/molt_profile.h"
#include "structure/detail/molt_prims.cuh"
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

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/equal.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/partition.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>

using vertex_t = int32_t;
using edge_t   = int32_t;

namespace {

// One edge as a sortable 64-bit key, so a multiset comparison is a sort and a
// scan rather than a join.
struct pack_t {
  __device__ uint64_t operator()(vertex_t s, vertex_t d) const
  {
    return (static_cast<uint64_t>(static_cast<uint32_t>(s)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(d));
  }
};

// upper_bound over the offsets gives the owning vertex plus one, so the pack
// subtracts it back out.
struct pack_owned_t {
  __device__ uint64_t operator()(thrust::tuple<edge_t, vertex_t> t) const
  {
    auto const v = static_cast<uint32_t>(thrust::get<0>(t) - 1);
    auto const k = static_cast<uint32_t>(thrust::get<1>(t));
    return (static_cast<uint64_t>(v) << 32) | static_cast<uint64_t>(k);
  }
};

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
             : scanning::device_used_bytes();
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

  char note[128];
  std::snprintf(note, sizeof(note),
                "inline=%d partition=%d iceberg=%d sector=%d rmm_pool=%d scan_work=%d",
                int(args.inline_low_degree), int(args.partition),
                int(args.iceberg), int(args.sector), int(args.rmm_pool),
                int(args.scan_work));

  // One scan of the whole structure: rebuild the work list, enumerate into the
  // key buffer, and report both halves. The returned cursor holds the keys
  // recovered per vertex, so summing it is the count the report checks.
  // TWO MAPS, ONE OUTPUT. The work-list form flattens every bucket into a
  // thread-per-block list, which has to be rebuilt after an insertion that
  // spills and is charged as index_ms. The binned form needs no such list and
  // walks the vertices directly, so its index_ms is 0 and any straggling hub
  // shows up inside the scan instead. --scan_work picks between them.
  //
  // TWO TIMED PASSES OVER ONE WINDOW, not two sweeps. `walk_ms` is the binned
  // traversal with store off, and `scan_ms` is the same traversal writing the
  // keys. They have to see the same structure, so both run inside the window
  // rather than in separate runs that would have to replay insertion exactly.
  // The walk's per-vertex counts are what `scanned_E` is checked against, and
  // the materialising pass is what --verify compares against the input, so
  // neither check depends on the pass it is checking.
  auto const scan_once = [&](double& index_ms, double& walk_ms, double& scan_ms) {
    if (!args.scan_work) {
      auto const view = graph.view().device_view();

      // INDEX. The offsets prefix scan over every vertex, the host read that
      // sizes the key buffer, its allocation, and the partition into the two
      // bins. All of it is per-vertex work done before a bucket is read, and
      // Hornet charges the same class of work to index_ms, so leaving it in
      // the scan compared a traversal against a traversal plus a prepass.
      auto const i0 = std::chrono::steady_clock::now();
      auto plan = cugraph::detail::molt_extract_prepare<vertex_t, edge_t>(handle, view);
      handle.sync_stream();
      auto const i1 = std::chrono::steady_clock::now();
      index_ms      = std::chrono::duration<double, std::milli>(i1 - i0).count();

      // ONE UNTIMED PASS FIRST, or the two timers do not see the same machine.
      // Whichever pass runs first pays for pulling the structure into L2, and
      // measured at scale 20 that was enough to put the walk ABOVE the
      // materialising pass, 0.53 ms against 0.37, the opposite of the truth.
      cugraph::detail::molt_extract_launch<vertex_t, edge_t>(handle, view, plan, false);
      handle.sync_stream();

      // BOTH SINKS FROM ONE PLAN, so the only difference between the two
      // timings is the store itself.
      auto const w0 = std::chrono::steady_clock::now();
      cugraph::detail::molt_extract_launch<vertex_t, edge_t>(handle, view, plan, false);
      handle.sync_stream();
      auto const w1 = std::chrono::steady_clock::now();
      walk_ms       = std::chrono::duration<double, std::milli>(w1 - w0).count();

      auto const s0 = std::chrono::steady_clock::now();
      cugraph::detail::molt_extract_launch<vertex_t, edge_t>(handle, view, plan, true);
      handle.sync_stream();
      auto const s1 = std::chrono::steady_clock::now();
      scan_ms       = std::chrono::duration<double, std::milli>(s1 - s0).count();

      return std::make_tuple(
        std::move(plan.offsets), std::move(plan.keys), std::move(plan.counts));
    }

    // THE LEVEL-BALANCED WALK (--scan_work 2). A hub is split by its levels, each
    // a contiguous run handed to a warp, or to a block when the run is big enough
    // to straggle a warp. WALK ONLY: it counts rather than materialises, so there
    // is no scan_ms and no key buffer, and `walk_ms` carries the traversal the
    // figure plots. Index is the O(levels) entry build, directly comparable to
    // scan_work 0's O(vertices) prepass and Hornet's balancer.
    if (args.scan_work == 2) {
      auto const view = graph.view().device_view();

      auto const i0 = std::chrono::steady_clock::now();
      auto plan     = cugraph::detail::molt_extract_prepare_levels<vertex_t, edge_t>(handle, view);
      handle.sync_stream();
      auto const i1 = std::chrono::steady_clock::now();
      index_ms      = std::chrono::duration<double, std::milli>(i1 - i0).count();

      // One untimed pass first, for the same L2 reason scan_work 0 has one.
      cugraph::detail::molt_extract_launch_levels<vertex_t, edge_t>(handle, view, plan);
      handle.sync_stream();

      auto const w0 = std::chrono::steady_clock::now();
      cugraph::detail::molt_extract_launch_levels<vertex_t, edge_t>(handle, view, plan);
      handle.sync_stream();
      auto const w1 = std::chrono::steady_clock::now();
      walk_ms       = std::chrono::duration<double, std::milli>(w1 - w0).count();

      scan_ms = -1.0;  // no materialising pass; this path is the walk alone
      return std::make_tuple(rmm::device_uvector<edge_t>(0, handle.get_stream()),
                             rmm::device_uvector<vertex_t>(0, handle.get_stream()),
                             std::move(plan.counts));
    }

    // The work-list form has no walk variant: molt_extract_adjacency_work is
    // the ablation kept on the record, not a column in the paper.
    walk_ms       = -1.0;
    auto const i0 = std::chrono::steady_clock::now();
    auto list     = cugraph::detail::molt_make_block_list<vertex_t, edge_t, false, false>(
      handle, graph);
    handle.sync_stream();
    auto const i1 = std::chrono::steady_clock::now();

    auto const s0 = std::chrono::steady_clock::now();
    auto out      = cugraph::detail::molt_extract_adjacency_work<vertex_t, edge_t, false, false>(
      handle, graph, list);
    handle.sync_stream();
    auto const s1 = std::chrono::steady_clock::now();

    index_ms = std::chrono::duration<double, std::milli>(i1 - i0).count();
    scan_ms  = std::chrono::duration<double, std::milli>(s1 - s0).count();
    return out;
  };

  // THE MIXED BATCH'S QUERY HALF: the same traversal restricted to the
  // vertices the batch asked for. The plan is built exactly as above, and
  // then its two bins are rebuilt from the SAMPLE rather than from the whole
  // vertex set, which is all the restriction takes — the bin kernels already
  // read their vertices out of those arrays and write each one's neighbours at
  // plan.offsets[v], so an offsets array that is sparse rather than dense
  // costs nothing and keeps every vertex at the position it would have had.
  //
  // THE WHOLE-VERTEX PREPASS STAYS IN index_ms. molt_extract_prepare scans and
  // partitions every vertex whether or not the walk will visit it, and that is
  // left in rather than specialised away because every other baseline's index
  // pass is whole-graph too — cuStinger's degree read, Gunrock's live-edge
  // reduction, Hornet's balancer. Specialising one of them would make index_ms
  // the one column that is not comparable. The WALK is what this figure plots.
  auto const walk_sampled = [&](double& index_ms, double& walk_ms,
                                int32_t const* d_sample, int64_t k) {
    auto const view = graph.view().device_view();

    auto const i0 = std::chrono::steady_clock::now();
    auto plan     = cugraph::detail::molt_extract_prepare<vertex_t, edge_t>(
      handle, view, false /* store */);

    auto const ends = thrust::partition_copy(
      handle.get_thrust_policy(),
      d_sample,
      d_sample + k,
      plan.small.begin(),
      plan.large.begin(),
      cugraph::detail::molt_range_is_small_t<vertex_t, edge_t>{
        view.descriptors, cugraph::detail::molt_range_thread_class, view.inline_low_degree});
    plan.num_small = static_cast<size_t>(thrust::distance(plan.small.begin(), ends.first));
    plan.num_large = static_cast<size_t>(thrust::distance(plan.large.begin(), ends.second));
    handle.sync_stream();
    auto const i1 = std::chrono::steady_clock::now();
    index_ms      = std::chrono::duration<double, std::milli>(i1 - i0).count();

    // One untimed pass first, for the same reason the whole-graph path has one.
    cugraph::detail::molt_extract_launch<vertex_t, edge_t>(handle, view, plan, false);
    handle.sync_stream();

    auto const w0 = std::chrono::steady_clock::now();
    cugraph::detail::molt_extract_launch<vertex_t, edge_t>(handle, view, plan, false);
    handle.sync_stream();
    auto const w1 = std::chrono::steady_clock::now();
    walk_ms       = std::chrono::duration<double, std::milli>(w1 - w0).count();

    // Gathered over the sample and not summed over the whole counts array:
    // the launch only wrote the entries its two bins named, so every other
    // entry still holds whatever the allocation came with.
    return static_cast<int64_t>(
      thrust::reduce(handle.get_thrust_policy(),
                     thrust::make_permutation_iterator(plan.counts.begin(), d_sample),
                     thrust::make_permutation_iterator(plan.counts.begin(), d_sample + k),
                     edge_t{0}));
  };

  // The edge list the structure should hold, accumulated as it is handed
  // over. Only materialised under --verify, since it is a second copy.
  rmm::device_uvector<uint64_t> given(0, handle.get_stream());

  // THE LADDER, walked once on one structure; see scan_stages.h.
  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  // THE QUERY HALF OF THE BATCH, off unless --scan_ratio asks for it; see
  // scan_sample.h for what the ratio counts and where it comes from.
  scanning::reject_verify_with_sampling(args.verify, args.scan_ratio);
  scanning::Sampler sampler(args.scan_ratio, static_cast<uint64_t>(args.scan_seed),
                            base.num_vertices);
  scanning::DegreeTable degs;
  if (sampler.on()) {
    degs.init(base.num_vertices);
    degs.add(base.d_srcs, base.num_edges);
  }

  if (args.verify) {
    given.resize(n_base, handle.get_stream());
    thrust::transform(handle.get_thrust_policy(),
                      base.d_srcs, base.d_srcs + n_base, base.d_dsts,
                      given.begin(), pack_t{});
  }

  // Structural profile buffers, used only under --profile; carried across
  // windows so escalations can be counted. See molt_profile.h.
  rmm::device_uvector<uint8_t> prev_height(0, handle.get_stream());
  rmm::device_uvector<uint8_t> prev_inline(0, handle.get_stream());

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

    if (args.verify) {
      auto const at = given.size();
      given.resize(at + n_win, handle.get_stream());
      thrust::transform(handle.get_thrust_policy(),
                        win.d_srcs, win.d_srcs + n_win,
                        win.d_dsts, given.begin() + at, pack_t{});
    }

    if (sampler.on()) {
      degs.add(win.d_srcs, static_cast<int64_t>(n_win));
      int64_t k           = 0;
      auto const* d_smp   = sampler.draw(scanning::scan_ops(n_win, args.scan_ratio), sl.w, &k);
      double s_index = -1.0, s_walk = -1.0;
      auto const got_keys = (k > 0) ? walk_sampled(s_index, s_walk, d_smp, k) : 0;

      scanning::emit(scanning::Scan{
        "MOLT", name, sl.pct, sl.w, sl.n_windows,
        base.num_vertices, base.num_edges, sl.count, cum,
        std::chrono::duration<double, std::milli>(w1 - w0).count(),
        s_index, -1.0 /* no materialising pass in a mixed batch */,
        got_keys, degs.sum_over(d_smp, k),
        mark() - before_build, -1, note, s_walk,
        args.scan_ratio, k});
      if (args.profile) {
        molt_profile::emit(name, sl.pct, sl.w,
                           molt_profile::take(handle, graph, prev_height, prev_inline));
      }
      continue;
    }

    double index_ms = -1.0, walk_ms = -1.0, scan_ms = -1.0;
    auto [offsets, keys, cursor] = scan_once(index_ms, walk_ms, scan_ms);
    // From the WALK's per-vertex counts, which is a real check: keys.size() is
    // only the room the offsets scan reserved, so it equals expect_E whether
    // or not the traversal wrote anything into it.
    auto const scanned =
      cursor.size() > 0
        ? static_cast<int64_t>(thrust::reduce(
            handle.get_thrust_policy(), cursor.begin(), cursor.end(), edge_t{0}))
        : static_cast<int64_t>(keys.size());
    // Released before mark() below, so total_MiB keeps meaning what it meant
    // before the walk pass existed: one edge_t per vertex is 67 MB at s24.
    cursor = rmm::device_uvector<edge_t>(0, handle.get_stream());

    int verified = -1;
    if (args.verify) {
      auto const n_keys = keys.size();
      rmm::device_uvector<edge_t> owner(n_keys, handle.get_stream());
      thrust::upper_bound(handle.get_thrust_policy(),
                          offsets.begin(), offsets.end(),
                          thrust::make_counting_iterator(edge_t{0}),
                          thrust::make_counting_iterator(static_cast<edge_t>(n_keys)),
                          owner.begin());
      rmm::device_uvector<uint64_t> got_pairs(n_keys, handle.get_stream());
      thrust::transform(handle.get_thrust_policy(),
                        thrust::make_zip_iterator(owner.begin(), keys.begin()),
                        thrust::make_zip_iterator(owner.end(), keys.end()),
                        got_pairs.begin(), pack_owned_t{});
      rmm::device_uvector<uint64_t> want(given.size(), handle.get_stream());
      thrust::copy(handle.get_thrust_policy(), given.begin(), given.end(), want.begin());
      thrust::sort(handle.get_thrust_policy(), got_pairs.begin(), got_pairs.end());
      thrust::sort(handle.get_thrust_policy(), want.begin(), want.end());
      verified = (got_pairs.size() == want.size() &&
                  thrust::equal(handle.get_thrust_policy(),
                                got_pairs.begin(), got_pairs.end(), want.begin()))
                   ? 1 : 0;
    }

    scanning::emit(scanning::Scan{
      "MOLT", name, sl.pct, sl.w, sl.n_windows,
      base.num_vertices, base.num_edges, sl.count, cum,
      std::chrono::duration<double, std::milli>(w1 - w0).count(),
      index_ms, scan_ms,
      scanned, base.num_edges + cum,
      mark() - before_build, verified, note, walk_ms});
    if (args.profile) {
      molt_profile::emit(name, sl.pct, sl.w,
                         molt_profile::take(handle, graph, prev_height, prev_inline));
    }
  }

  graph_src::destroy(source);
  return 0;
}
