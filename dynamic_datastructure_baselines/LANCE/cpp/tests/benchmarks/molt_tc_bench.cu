/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Total triangle count through an insertion pipeline, for LANCE. See
 * tc_report.h for the protocol and the output contract, and
 * molt_pagerank_bench.cu for the pipeline, which this file copies so that the
 * two studies drive the same insertion.
 *
 * WHAT THIS STUDY IS FOR. The CSR baseline counts on a degree-ordered
 * directed graph, and building that DODG is a pass over the edges that has to
 * be repeated every time the degrees change — which, in a stream of
 * insertions, is every window. LANCE holds the degree in lane 0 of the
 * descriptor, so it evaluates the same orientation inline during the walk and
 * builds nothing. The column that shows this is `index_ms`: the CSR path pays
 * a DODG there every window, and this path pays only the bucket work list.
 *
 * THE GRAPH IS SYMMETRIC AND STAYS SYMMETRIC. The base edge list is
 * symmetrised by the loader and every inserted window is handed over in both
 * directions, because the intersection asks whether w is a neighbour of v and
 * has to get the same answer whichever endpoint it asks from. No orientation
 * is ever materialised; see
 * molt_count_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e for why
 * the two gates make the count exact anyway, and why the divisor is 1.
 *
 * SIMPLE, NOT MULTI. skip_present is on for the insertion, because a repeated
 * edge would be counted twice and the reference entry point rejects
 * multigraphs outright. This is the one place this pipeline differs from the
 * PageRank one, which does not care.
 *
 * THE INDEX IS THE BLOCK LIST PLUS ITS OFFSETS, REBUILT AFTER EVERY WINDOW,
 * for the reason molt_pagerank_bench.cu gives: it is not invariant across an
 * insertion that spills, so a list carried over a window would miss buckets.
 * Built once per window and shared by every lookup mode, since the list does
 * not depend on how many lanes later share a probe. That is `index_ms`.
 *
 * THREE LOOKUP MODES, ONE ROW EACH, the same arrangement molt_lookup_bench.cu
 * uses. They are not a tuning ladder, they are different trades, and the
 * pattern of queries a triangle count makes is not the pattern a lookup batch
 * makes: grouped by base edge, and overwhelmingly misses. See --tc_lookup.
 *
 * THE BUILD FLAGS ARE THE ONES EVERY OTHER LANCE MEASUREMENT USES, partition,
 * iceberg, inline and sector, passed by the runner rather than defaulted here.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/scan_stages.h"
#include "benchmarks/tc_report.h"
#include "benchmarks/tc_verify.h"
#include "community/molt_total_triangle_count.cuh"
#include "utilities/graph_source.h"

#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_graph_functions.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <thrust/transform_reduce.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

using vertex_t = int32_t;
using edge_t   = int32_t;

namespace {

struct mode_entry_t {
  char const* label;
  cugraph::detail::molt_lookup_mode_t mode;
};

rmm::device_uvector<vertex_t> copy_of(raft::handle_t const& handle, vertex_t const* p, size_t n)
{
  rmm::device_uvector<vertex_t> out(n, handle.get_stream());
  thrust::copy(handle.get_thrust_policy(), p, p + n, out.begin());
  return out;
}

/// Append a window's edges to the host list the reference is computed from.
void append_host(raft::handle_t const& handle,
                 vertex_t const* d_srcs,
                 vertex_t const* d_dsts,
                 size_t n,
                 std::vector<std::pair<vertex_t, vertex_t>>& into)
{
  if (n == 0) { return; }
  std::vector<vertex_t> hs(n), hd(n);
  raft::update_host(hs.data(), d_srcs, n, handle.get_stream());
  raft::update_host(hd.data(), d_dsts, n, handle.get_stream());
  handle.sync_stream();
  for (size_t i = 0; i < n; ++i) { into.emplace_back(hs[i], hd[i]); }
}

}  // namespace

int main(int argc, char** argv)
{
  auto const args = bench::parse(argc, argv);

  // Symmetrised whatever the runner asked, because the intersection requires
  // it. See the header.
  auto* source = args.file ? graph_src::create_from_file(args.file, args.device, true)
                           : graph_src::create_rmat(
                               args.rmat_scale, args.rmat_edge_factor, args.device, true);
  auto const base  = graph_src::edges(source);
  auto const* name = graph_src::label(source);

  using pool_mr_t  = rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource>;
  using stats_mr_t = rmm::mr::statistics_resource_adaptor<pool_mr_t>;
  rmm::mr::cuda_memory_resource cuda_mr{};
  std::unique_ptr<pool_mr_t> pool_mr;
  std::unique_ptr<stats_mr_t> stats_mr;
  if (args.rmm_pool) {
    // MAXPOOL: pre-grab one large contiguous arena up front rather than letting the
    // pool grow in geometric chunks. At high scale a single big request can fail to
    // FRAGMENTATION on a device that still holds the free bytes. The base source was
    // allocated before this on the default resource, so the pool takes a share of what
    // is free NOW; the statistics adaptor still counts only the bytes sub-allocated.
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
                         : tc::device_used_bytes();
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
      cugraph::graph_properties_t{true /* symmetric */, false /* multigraph */},
      false /* renumber */,
      false /* do_expensive_check */,
      args.inline_low_degree,
      args.partition,
      args.iceberg,
      args.sector);
  handle.sync_stream();

  std::vector<mode_entry_t> modes;
  auto const want_mode = [&](char const* m) {
    return std::strcmp(args.tc_lookup, "all") == 0 || std::strcmp(args.tc_lookup, m) == 0;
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

  char note[256];
  std::snprintf(note, sizeof(note),
                "inline=%d partition=%d iceberg=%d sector=%d rmm_pool=%d; symmetric; "
                "orientation evaluated inline from live degrees, nothing materialised; "
                "divisor=1; ref=%s",
                int(args.inline_low_degree), int(args.partition), int(args.iceberg),
                int(args.sector), int(args.rmm_pool),
                args.verify ? "host" : (modes.size() > 1 ? "cross-mode" : "none"));

  // The edge list the reference is computed from, accumulated as the windows
  // are handed over. Only materialised under --verify: it is a host copy, and
  // the count over it is single-threaded.
  std::vector<std::pair<vertex_t, vertex_t>> host_edges;
  if (args.verify) {
    host_edges.reserve(n_base);
    append_host(handle, base.d_srcs, base.d_dsts, n_base, host_edges);
  }

  // THE LADDER, walked once on one structure; see scan_stages.h.
  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  int64_t cum = 0;
  for (auto const& sl : slices) {
    auto const win   = graph_src::stream_window(source, sl.w);
    auto const n_win = static_cast<size_t>(win.num_edges);

    // BOTH DIRECTIONS, EXPLICITLY. The loader symmetrises the base edge list,
    // but a window is a SLICE of that list and a slice need not hold both
    // directions of an edge: the counterpart can land in a later window, or in
    // the part of the stream this ladder never reaches. Inserting a window as
    // given therefore leaves the structure asymmetric, and an asymmetric
    // structure undercounts, because the intersection asks whether w is a
    // neighbour of v and gets the wrong answer whenever only (w, v) is stored.
    // So the reverse is built here and handed over with the window. Doubling
    // the batch is the honest cost of keeping the graph symmetric under
    // insertion, and it is inside the insertion timer for that reason.
    rmm::device_uvector<vertex_t> ins_s(2 * n_win, handle.get_stream());
    rmm::device_uvector<vertex_t> ins_d(2 * n_win, handle.get_stream());
    {
      auto const policy = handle.get_thrust_policy();
      thrust::copy(policy, win.d_srcs, win.d_srcs + n_win, ins_s.begin());
      thrust::copy(policy, win.d_dsts, win.d_dsts + n_win, ins_s.begin() + n_win);
      thrust::copy(policy, win.d_dsts, win.d_dsts + n_win, ins_d.begin());
      thrust::copy(policy, win.d_srcs, win.d_srcs + n_win, ins_d.begin() + n_win);
    }

    auto const w0  = std::chrono::steady_clock::now();
    auto const got = cugraph::molt_insert_edges(
      handle,
      graph,
      raft::device_span<vertex_t const>(ins_s.data(), ins_s.size()),
      raft::device_span<vertex_t const>(ins_d.data(), ins_d.size()),
      false /* do_expensive_check */,
      false /* unique_pairs */,
      true /* skip_present */);
    handle.sync_stream();
    auto const w1 = std::chrono::steady_clock::now();
    cum += static_cast<int64_t>(got);

    if (args.verify) { append_host(handle, win.d_srcs, win.d_dsts, n_win, host_edges); }

    // INDEX. The work list every mode reads, rebuilt because the window just
    // moved buckets, and built once for all three since the list does not
    // depend on how many lanes later share a probe. This is the column the
    // CSR baseline pays a whole DODG construction in.
    auto const i0 = std::chrono::steady_clock::now();
    auto index =
      cugraph::detail::molt_make_tc_index<vertex_t, edge_t, false, false>(handle, graph);
    handle.sync_stream();
    auto const i1       = std::chrono::steady_clock::now();
    auto const index_ms = std::chrono::duration<double, std::milli>(i1 - i0).count();

    // Computed once per window rather than once per mode, since the answer
    // does not depend on the walk's shape either.
    int64_t ref = -1;
    if (args.verify) {
      ref = static_cast<int64_t>(tc::reference_host<vertex_t>(host_edges, base.num_vertices));

      // THE EDGE SETS, BEFORE THE TRIANGLES. A count that disagrees with the
      // reference means either the walk is wrong or the two sides are not
      // looking at the same graph, and those need different fixes. The sum of
      // the descriptors' degrees is the directed edge count the structure
      // holds; the host's is its deduplicated, symmetrised, self-loop-free
      // list. They must be equal before a triangle comparison means anything.
      auto const* desc = graph.descriptors().data();
      auto const n_v   = graph.descriptors().size();
      auto const deg_sum = thrust::transform_reduce(
        handle.get_thrust_policy(),
        thrust::make_counting_iterator(size_t{0}),
        thrust::make_counting_iterator(n_v),
        [desc] __device__(size_t v) -> uint64_t {
          return static_cast<uint64_t>(cugraph::molt_degree_of(desc[v]));
        },
        uint64_t{0},
        thrust::plus<uint64_t>{});
      auto const enumerated =
        cugraph::detail::molt_tc_enumerated_edges<vertex_t, edge_t, false, false>(
          handle, graph, index);
      auto const misses = cugraph::detail::molt_tc_probe_misses<vertex_t, edge_t, false, false>(
        handle, graph, index);

      // THE SAME QUESTION THROUGH LANCE'S OWN PUBLIC BATCH LOOKUP, on the
      // deduplicated edge list the host says the structure holds. It shares no
      // code with the walk above, so if it also reports misses then the
      // disagreement is between molt_lookup_edges and the structure, and this
      // primitive is not involved in it at all.
      auto const want = tc::reference_directed_edge_list<vertex_t>(host_edges, base.num_vertices);
      std::vector<vertex_t> h_maj(want.size()), h_min(want.size());
      for (size_t i = 0; i < want.size(); ++i) {
        h_maj[i] = want[i].first;
        h_min[i] = want[i].second;
      }
      rmm::device_uvector<vertex_t> d_maj(want.size(), handle.get_stream());
      rmm::device_uvector<vertex_t> d_min(want.size(), handle.get_stream());
      raft::update_device(d_maj.data(), h_maj.data(), h_maj.size(), handle.get_stream());
      raft::update_device(d_min.data(), h_min.data(), h_min.size(), handle.get_stream());

      char api[128] = "";
      for (auto const& m : modes) {
        auto const found = cugraph::detail::molt_lookup_edges<vertex_t, edge_t>(
          handle,
          graph.view().device_view(),
          raft::device_span<vertex_t const>(d_maj.data(), d_maj.size()),
          raft::device_span<vertex_t const>(d_min.data(), d_min.size()),
          m.mode);
        auto const hits = thrust::count(
          handle.get_thrust_policy(), found.begin(), found.end(), uint8_t{1});
        std::snprintf(api + std::strlen(api), sizeof(api) - std::strlen(api),
                      " %s=%lld", m.label,
                      static_cast<long long>(static_cast<int64_t>(want.size()) - hits));
      }

      std::fprintf(stderr,
                   "  [edges] pct=%.3f w=%d structure_directed=%llu host_directed=%llu "
                   "enumerated=%llu probe_misses=%llu api_misses:%s\n",
                   sl.pct, sl.w,
                   static_cast<unsigned long long>(deg_sum),
                   static_cast<unsigned long long>(want.size()),
                   static_cast<unsigned long long>(enumerated),
                   static_cast<unsigned long long>(misses),
                   api);

      if (misses > 0) {
        auto const dump = cugraph::detail::molt_tc_miss_dump<vertex_t, edge_t, false, false>(
          handle, graph, index, 12);
        for (auto const& m : dump) {
          std::fprintf(stderr,
                       "    [miss] v=%lld key=%lld deg=%llu height=%u cls=%u inline=%u "
                       "part=%u levels=%u nb0=%u root=%llu ov=%u slot=%u\n",
                       static_cast<long long>(m.v), static_cast<long long>(m.key),
                       static_cast<unsigned long long>(m.degree), m.height, m.size_class,
                       m.is_inline, m.is_partitioned, m.levels, m.nb0,
                       static_cast<unsigned long long>(m.root), m.has_overflow, m.slot);
        }
      }
    }

    int64_t first_answer = -1;
    for (auto const& m : modes) {
      // ONE UNTIMED PASS FIRST, for the reason molt_scan_bench.cu gives: the
      // first pass over a structure pays for pulling it into L2. Per mode, so
      // whichever runs first does not carry the others.
      (void)cugraph::detail::molt_total_triangle_count<vertex_t, edge_t, false, false>(
        handle, graph, index, m.mode);
      handle.sync_stream();

      auto const t0 = std::chrono::steady_clock::now();
      auto const triangles =
        cugraph::detail::molt_total_triangle_count<vertex_t, edge_t, false, false>(
          handle, graph, index, m.mode);
      handle.sync_stream();
      auto const t1 = std::chrono::steady_clock::now();

      // Untimed from here down. Without a host reference the modes check each
      // other: the first to run sets the expectation and the rest are compared
      // against it. Weaker than a host count and not nothing; see tc_report.h.
      if (first_answer < 0) { first_answer = static_cast<int64_t>(triangles); }
      auto const against = (ref >= 0) ? ref : (modes.size() > 1 ? first_answer : int64_t{-1});

      tc::emit(tc::Run{
        m.label, name, sl.pct, sl.w, sl.n_windows,
        base.num_vertices, base.num_edges, sl.count, cum,
        std::chrono::duration<double, std::milli>(w1 - w0).count(),
        index_ms,
        std::chrono::duration<double, std::milli>(t1 - t0).count(),
        static_cast<int64_t>(triangles), against,
        base.num_edges + cum,
        mark() - before_build, note});
    }

    // Released after the rows are out, so total_MiB is measured with the index
    // resident the way the count saw it, and not carried into the next window
    // on top of the one rebuilt there.
    index = cugraph::detail::molt_tc_index_t<vertex_t, edge_t>(handle.get_stream());
  }

  graph_src::destroy(source);
  return 0;
}
