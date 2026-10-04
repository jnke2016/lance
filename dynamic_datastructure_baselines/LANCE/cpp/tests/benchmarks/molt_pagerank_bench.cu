/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * PageRank through an insertion pipeline, for LANCE. See pagerank_report.h for
 * the protocol and the output contract, and molt_scan_bench.cu for the
 * pipeline, which this file copies so that the two studies drive the same
 * insertion.
 *
 * THE RECURRENCE IS cuGraph's, because molt_pagerank is. It redistributes the
 * rank of a dangling vertex rather than dropping it, so the vector sums to one
 * at every iteration, and it stops on an absolute L1 change. That is not what
 * any other baseline in this study computes; see pagerank_report.h.
 *
 * THE BUILD FLAGS ARE THE ONES EVERY OTHER LANCE MEASUREMENT USES, partition,
 * iceberg, inline and sector, passed by the runner rather than defaulted here,
 * for the reason molt_scan_bench.cu gives.
 *
 * THE INDEX IS THE BLOCK LIST, REBUILT AFTER EVERY WINDOW. molt_pagerank takes
 * it rather than building it, because it is invariant across a hundred
 * iterations and must not be re-derived a hundred times. It is not invariant
 * across an insertion that spills, so a list carried over a window would miss
 * buckets. Rebuilding is therefore the one thing PageRank needs before its
 * first iteration can start, which is exactly what `index_ms` is for.
 *
 * FROM THE OFFSETS, NOT WARP-PER-VERTEX. molt_make_block_list_fast produces the
 * same three arrays in the same order for the same consumers, and the file that
 * defines both calls the warp-per-vertex enumeration the expensive way: 11.5 ms
 * against 0.3 ms at scale 22, because 4.19 M vertices almost all own one block
 * and 31 lanes of every warp idle. It has no other caller in the tree, so
 * --verify is what exercises it here: a wrong owner map produces wrong ranks,
 * and the reference compares the whole vector.
 *
 * TWO GRANULARITIES, ONE ROW EACH, the same arrangement molt_lookup_bench.cu
 * uses and for the reason molt_prims.cuh gives: a static graph is dense
 * multi-leaf buckets while a mutated one is mostly small blocks and tombstones,
 * and those do not want the same shape. This study walks the mutated case after
 * the first window, so which point wins is a question rather than a default.
 *
 * PUSH, so the graph holds out-neighbours and the out-degree is the
 * descriptor's own degree. That is the direction the rest of the study runs,
 * since none of the other baselines maintain a reversed structure.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/pagerank_report.h"
#include "benchmarks/pagerank_verify.h"
#include "benchmarks/scan_stages.h"
#include "link_analysis/molt_pagerank.cuh"
#include "structure/detail/molt_prims.cuh"
#include "utilities/graph_source.h"

#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_graph_functions.hpp>
#include <cugraph/molt_property.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <thrust/copy.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

using vertex_t = int32_t;
using edge_t   = int32_t;
using result_t = float;

namespace {

// One edge as a sortable 64-bit key, the packing pagerank_verify.h reads.
struct pack_t {
  __device__ uint64_t operator()(vertex_t s, vertex_t d) const
  {
    return (static_cast<uint64_t>(static_cast<uint32_t>(s)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(d));
  }
};

struct grain_entry_t {
  char const* label;
  cugraph::detail::molt_granularity_t grain;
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
             : pagerank::device_used_bytes();
  };

  raft::handle_t handle{};
  auto const n_base = static_cast<size_t>(base.num_edges);
  auto const nv     = static_cast<size_t>(base.num_vertices);

  auto const before_build = mark();

  auto vertices = rmm::device_uvector<vertex_t>(nv, handle.get_stream());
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

  // cuGraph's parameters, which are molt_pagerank's own defaults. --pr_max_iter
  // and --pr_delta carry across the study; the stop constant does not, so it
  // stays at 1e-6 unless asked for. See bench_args.h.
  cugraph::detail::molt_pagerank_options_t opt{};
  opt.alpha          = args.pr_delta;
  opt.epsilon        = bench::pr_threshold_or(args, 1e-6);
  opt.max_iterations = static_cast<size_t>(args.pr_max_iter);
  opt.direction      = cugraph::detail::molt_direction_t::push;

  std::vector<grain_entry_t> grains;
  auto const want_grain = [&](char const* g) {
    return std::strcmp(args.pr_grain, "all") == 0 || std::strcmp(args.pr_grain, g) == 0;
  };
  if (want_grain("thread")) {
    grains.push_back({"MOLT_thread", cugraph::detail::molt_granularity_t::thread});
  }
  if (want_grain("warp")) {
    grains.push_back({"MOLT_warp", cugraph::detail::molt_granularity_t::warp});
  }

  char note[220];
  std::snprintf(note, sizeof(note),
                "inline=%d partition=%d iceberg=%d sector=%d rmm_pool=%d; push; "
                "alpha=%.2f epsilon=%.1e max_iter=%d; runs exactly max_iter, no early stop; dangling rank "
                "redistributed; out-degree is the descriptor's own",
                int(args.inline_low_degree), int(args.partition),
                int(args.iceberg), int(args.sector), int(args.rmm_pool),
                opt.alpha, opt.epsilon, int(opt.max_iterations));

  // The edge list the structure should hold, accumulated as it is handed over.
  // Only materialised under --verify, since it is a second copy.
  rmm::device_uvector<uint64_t> given(0, handle.get_stream());
  if (args.verify) {
    given.resize(n_base, handle.get_stream());
    thrust::transform(handle.get_thrust_policy(),
                      base.d_srcs, base.d_srcs + n_base, base.d_dsts,
                      given.begin(), pack_t{});
  }

  // THE LADDER, walked once on one structure; see scan_stages.h.
  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  rmm::device_uvector<result_t> pr(nv, handle.get_stream());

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

    // INDEX. The owner map every iteration reads, rebuilt because the window
    // just moved buckets, and built once for both granularities since the list
    // does not depend on how many threads later share a bucket.
    auto const i0 = std::chrono::steady_clock::now();
    auto blocks   = cugraph::detail::molt_make_block_list_fast<vertex_t, edge_t, false, false>(
      handle, graph);
    handle.sync_stream();
    auto const i1 = std::chrono::steady_clock::now();
    auto const index_ms = std::chrono::duration<double, std::milli>(i1 - i0).count();

    // The edges are read once per window rather than once per granularity,
    // since the reference does not depend on the walk's shape either.
    std::vector<uint64_t> h_edges;
    std::vector<double> ref;
    int ref_iters = 0;
    if (args.verify) {
      h_edges.resize(given.size());
      raft::update_host(h_edges.data(), given.data(), given.size(), handle.get_stream());
      handle.sync_stream();
      ref = pagerank::reference_cugraph(h_edges, base.num_vertices, opt.alpha, opt.epsilon,
                                        static_cast<int>(opt.max_iterations), &ref_iters);
    }

    for (auto const& g : grains) {
      opt.granularity = g.grain;

      // ONE UNTIMED PASS FIRST, for the reason molt_scan_bench.cu gives: the
      // first pass over a structure pays for pulling it into L2. Per
      // granularity, so whichever runs first does not carry the other.
      (void)cugraph::detail::molt_pagerank<vertex_t, edge_t, result_t, false, false>(
        handle, graph, blocks, cugraph::molt_dummy_property_view_t{},
        raft::device_span<result_t>(pr.data(), pr.size()), opt);
      handle.sync_stream();

      auto const p0 = std::chrono::steady_clock::now();
      auto const r  = cugraph::detail::molt_pagerank<vertex_t, edge_t, result_t, false, false>(
        handle, graph, blocks, cugraph::molt_dummy_property_view_t{},
        raft::device_span<result_t>(pr.data(), pr.size()), opt);
      handle.sync_stream();
      auto const p1 = std::chrono::steady_clock::now();

      // Untimed from here down.
      auto const ranked = pagerank::ranked(pr.data(), pr.size());

      int verified   = -1;
      double rel_err = -1.0;
      if (args.verify) {
        std::vector<result_t> h_got(nv);
        raft::update_host(h_got.data(), pr.data(), pr.size(), handle.get_stream());
        handle.sync_stream();
        rel_err  = pagerank::max_rel_err(h_got, ref);
        verified = pagerank::verdict(static_cast<int>(r.iterations), ref_iters, rel_err,
                                     pagerank::Params{}.tolerance);
      }

      pagerank::emit(pagerank::Run{
        g.label, name, sl.pct, sl.w, sl.n_windows,
        base.num_vertices, base.num_edges, sl.count, cum,
        std::chrono::duration<double, std::milli>(w1 - w0).count(),
        index_ms,
        std::chrono::duration<double, std::milli>(p1 - p0).count(),
        static_cast<int>(r.iterations), ranked, base.num_vertices,
        base.num_edges + cum,
        mark() - before_build, verified, rel_err,
        args.verify ? ref_iters : -1, "cugraph-push", note});
    }

    // Released after the rows are out, so total_MiB is measured with the list
    // resident the way the iterations saw it, and not carried into the next
    // window on top of the one rebuilt there. Three arrays of one entry per
    // block, which is not small.
    blocks = cugraph::detail::molt_block_list_t<vertex_t, edge_t>(handle.get_stream());
  }

  graph_src::destroy(source);
  return 0;
}
