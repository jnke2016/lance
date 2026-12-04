/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * A SLIDING WINDOW OVER A GRAPH STREAM, for cuSTINGER, which is PVLDB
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
 * CUSTINGER'S OWN DELETE, AND IT IS A BATCH. cuStinger.hpp:159 declares
 * `edgeDeletions(BatchUpdate&)` and that is the entry point used here.
 *
 * IT REPORTS NO COUNT, SO ITS OWN DEGREE ARRAY IS READ INSTEAD.
 * deviceEdgeDeletesSweep1 marks each batch position with the index of the
 * matching edge or with DELETION_MARKER when the scan found nothing, and
 * sweep2 skips the marked positions and does `atomicSub(d_utilized+src, 1)`
 * exactly once per position it did not skip (cuStingerDeletions.cu:79-113).
 * So the sum of getUsed() before minus after is cuSTINGER's own count of what
 * it removed, screened against its own adjacency.
 *
 * WHY THE MISS COLUMN IS THE EXPENSIVE ONE HERE, and it is worth stating
 * because it is the reverse of the scan intuition. Sweep1 walks the whole
 * adjacency from index 0 with a block-wide stride and an early exit on
 * `*found`, so an edge near the front of the list is cheap, an edge at the
 * back costs the degree, and an absent edge costs the degree with no chance
 * of an early exit. The batch draw removes edges that an INSERT appended, so
 * they sit at the back.
 *
 * REMOVAL COMPACTS: sweep2 moves the last live edge into the hole and lowers
 * the degree, so the slot is reused by the next insertion and freed_GiB is
 * the vertexId_t slots handed back.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/update_report.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include <update.hpp>

#include <cuStinger.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// The lookup bench's scan, reused as the correctness gate.
__global__ void lookup_kernel(cuStinger* cs,
                              vertexId_t const* majors,
                              vertexId_t const* minors,
                              uint8_t* found,
                              int64_t n,
                              vertexId_t nv)
{
  auto const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    auto const u = majors[i];
    auto const v = minors[i];
    if (u < 0 || u >= nv) { found[i] = 0; continue; }
    auto const used = cs->dVD->getUsed()[u];
    auto const adj  = cs->dVD->getAdj()[u]->dst;
    uint8_t hit = 0;
    for (length_t k = 0; k < used; ++k) {
      if (adj[k] == v) { hit = 1; break; }
    }
    found[i] = hit;
  }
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
  auto const csr   = graph_src::host_csr(source);
  auto const* name = graph_src::label(source);

  auto const before_build = update::device_used_bytes();

  cuStingerInitConfig cfg;
  cfg.initState  = eInitStateCSR;
  cfg.maxNV      = static_cast<length_t>(csr.num_vertices) + 1;
  cfg.useVWeight = false;
  cfg.isSemantic = false;
  cfg.useEWeight = false;
  cfg.csrNV      = static_cast<length_t>(csr.num_vertices);
  cfg.csrNE      = static_cast<length_t>(csr.num_edges);
  cfg.csrOff     = const_cast<length_t*>(reinterpret_cast<length_t const*>(csr.offsets));
  cfg.csrAdj     = const_cast<vertexId_t*>(reinterpret_cast<vertexId_t const*>(csr.indices));
  cfg.csrVW      = nullptr;
  cfg.csrEW      = nullptr;

  cuStinger cs(defaultInitAllocater, defaultUpdateAllocater);
  cs.initializeCuStinger(cfg);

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

  // cuSTINGER's own live-edge total. getNumberEdgesUsed sums the per-vertex
  // used counts (cuStinger.hpp:142), which is the array its delete
  // decrements. Read outside every timer.
  auto const live_edges = [&]() -> int64_t {
    return static_cast<int64_t>(cs.getNumberEdgesUsed());
  };

  int64_t max_del = 0;
  for (int w = 0; w < n_pipeline; ++w) {
    max_del = std::max<int64_t>(max_del, graph_src::delete_window(source, w).num_edges);
  }
  uint8_t* d_found = nullptr;
  cudaMalloc(&d_found, static_cast<size_t>(max_del > 0 ? max_del : 1));
  std::vector<uint8_t> h_found(static_cast<size_t>(max_del > 0 ? max_del : 1));

  char note[192];
  std::snprintf(note, sizeof(note),
                "hot=%.2f order=%s custinger_edgeDeletions reuse=yes slot_bytes=%zu",
                args.stream_hot, args.stream_order, sizeof(vertexId_t));

  int constexpr BLOCK = 256;
  auto const n_stream = static_cast<int>(slices.size());
  auto const pct      = slices.front().pct;

  for (int w = 0; w < n_pipeline; ++w) {
    // EXPIRE FIRST, THEN ADMIT, which is the order the paper states: "we need
    // to update the graph by deleting expired edges and inserting arrived
    // edges". It also keeps the live count from ever exceeding the window
    // size, so the footprint of a slide is the footprint of the window.
    auto const del   = graph_src::host_delete_window(source, w);
    auto const n_del = static_cast<size_t>(del.num_edges);

    double delete_ms          = 0.0;
    int64_t removed           = 0;
    int64_t still_present     = 0;
    auto const expect_removed = graph_src::delete_expected_removed(source, w);

    if (n_del > 0) {
      // Staged into cuSTINGER's own batch form outside the timer, exactly as
      // the insertion half stages its window.
      BatchUpdateData dbud(static_cast<length_t>(n_del), true,
                           static_cast<length_t>(csr.num_vertices));
      std::memcpy(dbud.getSrc(), del.h_srcs, n_del * sizeof(vertexId_t));
      std::memcpy(dbud.getDst(), del.h_dsts, n_del * sizeof(vertexId_t));
      BatchUpdate dbu(dbud);

      auto const before_live = live_edges();

      auto const d0 = std::chrono::steady_clock::now();
      cs.edgeDeletions(dbu);
      cudaDeviceSynchronize();
      auto const d1 = std::chrono::steady_clock::now();

      delete_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
      removed   = before_live - live_edges();

      // OUTSIDE THE TIMER.
      auto const grid = static_cast<unsigned>(
        std::min<int64_t>((static_cast<int64_t>(n_del) + BLOCK - 1) / BLOCK, 65535));
      lookup_kernel<<<grid, BLOCK>>>(cs.devicePtr(),
                                     reinterpret_cast<vertexId_t const*>(del.d_srcs),
                                     reinterpret_cast<vertexId_t const*>(del.d_dsts),
                                     d_found,
                                     static_cast<int64_t>(n_del),
                                     static_cast<vertexId_t>(csr.num_vertices));
      cudaDeviceSynchronize();
      cudaMemcpy(h_found.data(), d_found, n_del, cudaMemcpyDeviceToHost);
      for (size_t i = 0; i < n_del; ++i) { still_present += (h_found[i] != 0) ? 1 : 0; }
    }

    // THE ADMIT HALF, on its own clock. The slot the expiry just freed is the
    // slot this window would like to use, so whether the two halves cost what
    // they cost in isolation is exactly the question.
    double insert_ms     = 0.0;
    int64_t insert_edges = 0;
    // NOTE 2026-10-06: an empty arrival window is skipped. edgeInsertions
    // sizes its grid from the batch, so an empty batch launches zero blocks
    // and fails with "invalid configuration argument"; the bursty stream's
    // last window can be empty. ORIGINAL:
    //   if (w < n_stream) {
    //     auto const win = graph_src::host_stream_window(source, w);
    auto const win_n = (w < n_stream) ? graph_src::host_stream_window(source, w).num_edges : 0;
    if (w < n_stream && win_n > 0) {
      auto const win = graph_src::host_stream_window(source, w);
      BatchUpdateData bud(static_cast<length_t>(win.num_edges), true,
                          static_cast<length_t>(csr.num_vertices));
      std::memcpy(bud.getSrc(), win.h_srcs,
                  static_cast<size_t>(win.num_edges) * sizeof(vertexId_t));
      std::memcpy(bud.getDst(), win.h_dsts,
                  static_cast<size_t>(win.num_edges) * sizeof(vertexId_t));
      BatchUpdate bu(bud);

      auto const i0 = std::chrono::steady_clock::now();
      length_t allocs = 0;
      cs.edgeInsertions(bu, allocs);
      cudaDeviceSynchronize();
      auto const i1 = std::chrono::steady_clock::now();

      insert_ms    = std::chrono::duration<double, std::milli>(i1 - i0).count();
      insert_edges = win.num_edges;
    }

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

    update::emit(update::Update{.baseline       = "CUSTINGER",
                                .graph          = name,
                                .pct            = pct,
                                .w              = w,
                                .n_windows      = n_pipeline,
                                .num_vertices   = base.num_vertices,
                                .base_edges     = base.num_edges,
                                .insert_edges   = insert_edges,
                                .delete_edges   = static_cast<int64_t>(n_del),
                                .live_edges     = live_edges(),
                                .update_ms      = update_ms,
                                .insert_ms      = insert_ms_out,
                                .index_ms       = 0.0,
                                .delete_ms      = delete_ms_out,
                                .removed        = removed,
                                .expect_removed = expect_removed,
                                .wrong          = wrong,
                                .freed_GiB      = static_cast<double>(removed * static_cast<int64_t>(sizeof(vertexId_t))) /
                        static_cast<double>(int64_t{1} << 30),
                                .total_bytes    = update::device_used_bytes() - before_build,
                                .fused          = fused,
                                .mechanism      = "scan",
                                .note           = note},
                 graph_src::window_stats(source, w));
  }

  cudaFree(d_found);
  graph_src::destroy(source);
  return 0;
}
