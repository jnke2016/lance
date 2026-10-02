/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Insertion cost and footprint growth for cuStinger. See insert_report.h.
 *
 * The batch goes in through BatchUpdateData on the host, filled directly
 * rather than through cuStinger's own generateEdgeUpdates, so that every
 * system receives the identical batch. edgeInsertions reports back how much
 * reallocation it had to do, which is the interesting part: a list that
 * outgrows its 1.5x margin forces a new block and a copy.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/insert_report.h"
#include "utilities/graph_source.h"

// update.hpp first: cuStinger.hpp declares methods taking BatchUpdate without
// forward declaring it.
#include <update.hpp>

#include <cuStinger.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv)
{
  auto const args = bench::parse(argc, argv);

  auto* source = args.file ? graph_src::create_from_file(args.file, args.device, args.symmetrize)
                           : graph_src::create_rmat(
                               args.rmat_scale, args.rmat_edge_factor, args.device, args.symmetrize);
  graph_src::set_batch_gamma(source, args.batch_gamma);
  graph_src::set_stream_shape(source, graph_src::parse_stream_shape(args.stream_shape));
  auto const csr   = graph_src::host_csr(source);
  auto const batch = graph_src::host_insert_batch(source, args.pct / 100.0);
  auto const* name = graph_src::label(source);
  insertion::emit_batch("cuStinger", name, args.pct, graph_src::batch_stats(source));

  // No conversion, no copy. cuStinger's length_t and vertexId_t are both
  // int32_t, which is what graph_source hands out, so its arrays are already
  // in the baseline's types. The element-by-element loop this replaces cost
  // half a billion host iterations at the larger scales, all of it outside
  // the timed region and all of it pointless.
  static_assert(sizeof(length_t) == sizeof(int32_t), "cuStinger length_t is not 32-bit");
  static_assert(sizeof(vertexId_t) == sizeof(int32_t), "cuStinger vertexId_t is not 32-bit");
  auto* off = const_cast<length_t*>(reinterpret_cast<length_t const*>(csr.offsets));
  auto* adj = const_cast<vertexId_t*>(reinterpret_cast<vertexId_t const*>(csr.indices));

  cuStingerInitConfig init;
  init.initState  = eInitStateCSR;
  init.maxNV      = csr.num_vertices + 1;
  init.useVWeight = false;
  init.isSemantic = false;
  init.useEWeight = false;
  init.csrNV      = static_cast<vertexId_t>(csr.num_vertices);
  init.csrNE      = static_cast<length_t>(csr.num_edges);
  init.csrOff     = off;
  init.csrAdj     = adj;
  init.csrVW      = nullptr;
  init.csrEW      = nullptr;

  auto const before_build = insertion::device_used_bytes();

  auto const t0 = std::chrono::steady_clock::now();
  cuStinger custing(defaultInitAllocater, defaultUpdateAllocater);
  custing.initializeCuStinger(init);
  auto const t1          = std::chrono::steady_clock::now();
  auto const after_build = insertion::device_used_bytes();
  auto const used_base   = static_cast<int64_t>(custing.getNumberEdgesUsed());

  auto const n = static_cast<length_t>(batch.num_edges);
  BatchUpdateData bud(n, true, csr.num_vertices);
  // Same types again, so two memcpys rather than 2n scalar stores.
  std::memcpy(bud.getSrc(), batch.h_srcs, static_cast<size_t>(n) * sizeof(vertexId_t));
  std::memcpy(bud.getDst(), batch.h_dsts, static_cast<size_t>(n) * sizeof(vertexId_t));
  BatchUpdate bu(bud);

  // STREAMING: the batch arrives as N windows rather than in one call, each
  // inserted into the structure the previous windows have already grown.
  // See graph_source.h for the window model and insert_report.h for why the
  // STREAM line is kept separate from INSERT.
  if (args.stream_windows > 0) {
    auto const nw = graph_src::stream_init(
      source, args.pct / 100.0, args.stream_windows, args.stream_hot,
      graph_src::parse_stream_order(args.stream_order));
    int64_t cum = 0;
    for (int w = 0; w < nw; ++w) {
      auto const win = graph_src::host_stream_window(source, w);
      auto const wn  = static_cast<length_t>(win.num_edges);
      BatchUpdateData wbud(wn, true, csr.num_vertices);
      std::memcpy(wbud.getSrc(), win.h_srcs, static_cast<size_t>(wn) * sizeof(vertexId_t));
      std::memcpy(wbud.getDst(), win.h_dsts, static_cast<size_t>(wn) * sizeof(vertexId_t));
      BatchUpdate wbu(wbud);
      length_t wallocs = 0;
      auto const w0 = std::chrono::steady_clock::now();
      custing.edgeInsertions(wbu, wallocs);
      cudaDeviceSynchronize();
      auto const w1 = std::chrono::steady_clock::now();
      cum += win.num_edges;
      char wnote[64];
      std::snprintf(wnote, sizeof(wnote), "dynamic; reallocations=%ld", static_cast<long>(wallocs));
      insertion::emit(insertion::Window{
        "cuStinger", name, args.pct, w, nw, args.stream_hot,
        args.stream_order,
        csr.num_vertices, csr.num_edges, win.num_edges, cum, -1,
        std::chrono::duration<double, std::milli>(w1 - w0).count(),
        after_build - before_build,
        insertion::device_used_bytes() - before_build, wnote},
        graph_src::window_stats(source, w));
    }
    graph_src::destroy(source);
    return 0;
  }

  length_t allocs = 0;
  auto const t2   = std::chrono::steady_clock::now();
  custing.edgeInsertions(bu, allocs);
  cudaDeviceSynchronize();
  auto const t3           = std::chrono::steady_clock::now();
  auto const after_insert = insertion::device_used_bytes();

  char note[128];
  std::snprintf(note, sizeof(note), "dynamic; reallocations=%ld", static_cast<long>(allocs));

  insertion::emit({"cuStinger",
                   name,
                   args.pct,
                   csr.num_vertices,
                   csr.num_edges,
                   batch.num_edges,
                   static_cast<int64_t>(custing.getNumberEdgesUsed()) - used_base,
                   std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   std::chrono::duration<double, std::milli>(t3 - t2).count(),
                   after_build - before_build,
                   after_insert - before_build,
                   note});

  graph_src::destroy(source);
  return 0;
}
