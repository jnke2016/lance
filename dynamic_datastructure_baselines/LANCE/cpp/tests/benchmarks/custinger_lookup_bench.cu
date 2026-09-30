/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Point lookup through an insertion pipeline, for cuSTINGER. See
 * lookup_report.h for the protocol and the output contract.
 *
 * CUSTINGER HAS NO POINT QUERY. cuStinger.hpp exposes getAdj and getUsed and
 * nothing that answers "is edge (u,v) present", so the query is a linear scan
 * of the vertex's adjacency, one thread per query. That is the structure's
 * capability rather than one this harness adds.
 *
 * A SORTED ADJACENCY IS AVAILABLE HERE AND IS NOT USED, which is the opposite
 * of Hornet's situation and worth stating so the two are not conflated.
 * cuSTINGER ships edgeInsertionsSorted beside edgeInsertions
 * (cuStinger.hpp:157-158), and that path preserves order for real:
 * deviceUpdatesMerge marks duplicates with intersectCount and then calls
 * mergeYintoX, a backward merge over both runs that writes the larger of
 * X[xcur] and Y[ycur] to X[xcur + ycur + 1 - numDups]
 * (cuStingerInsertions.cu:414-432). Both inputs must be sorted and the output
 * is sorted, so cuSTINGER can hold a sorted adjacency through insertion
 * without a rebuild, and the base it needs is already sorted because
 * graph_source hands over a canonical edge list.
 *
 * WE USE THE UNSORTED PATH, for comparability rather than principle.
 * edgeInsertionsSorted is a different insertion operation from the
 * edgeInsertions the insertion study measured, and it is strictly more work
 * per window than the append it replaces, so a lookup study built on it would
 * report insert times that do not match that table: faster lookups against
 * slower insertions, with neither comparable. The sorted variant is a real
 * ablation, not an impossibility. See the experiment's README.
 *
 * index_ms IS 0 because nothing is rebuilt, and the whole cost is the scan.
 * On a degree-weighted query set that scan is the hub's degree.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/lookup_report.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include <update.hpp>

#include <cuStinger.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// ONE THREAD PER QUERY, early exit on a hit. A hit therefore costs half the
// degree on average and a miss the whole degree, which is the asymmetry the
// miss query set exists to show.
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
  auto const base  = graph_src::edges(source);
  auto const csr   = graph_src::host_csr(source);
  auto const* name = graph_src::label(source);

  auto const before_build = lookup::device_used_bytes();

  cuStingerInitConfig cfg;
  cfg.initState      = eInitStateCSR;
  cfg.maxNV          = static_cast<length_t>(csr.num_vertices) + 1;
  cfg.useVWeight     = false;
  cfg.isSemantic     = false;
  cfg.useEWeight     = false;
  cfg.csrNV          = static_cast<length_t>(csr.num_vertices);
  cfg.csrNE          = static_cast<length_t>(csr.num_edges);
  cfg.csrOff         = const_cast<length_t*>(reinterpret_cast<length_t const*>(csr.offsets));
  cfg.csrAdj         = const_cast<vertexId_t*>(reinterpret_cast<vertexId_t const*>(csr.indices));
  cfg.csrVW          = nullptr;
  cfg.csrEW          = nullptr;

  cuStinger cs(defaultInitAllocater, defaultUpdateAllocater);
  cs.initializeCuStinger(cfg);

  auto const pcts    = scanning::parse_pcts(args.pcts);
  auto const slices  = scanning::plan(pcts, args.windows, args.stream_hot, source);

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
  auto const q       = graph_src::queries(source);
  auto const* h_want = graph_src::host_query_expected(source);

  auto const* d_majors = reinterpret_cast<vertexId_t const*>(q.d_srcs);
  auto const* d_minors = reinterpret_cast<vertexId_t const*>(q.d_dsts);

  uint8_t* d_found = nullptr;
  cudaMalloc(&d_found, static_cast<size_t>(n_q));
  std::vector<uint8_t> h_found(static_cast<size_t>(n_q));

  int64_t expect_found = 0;
  for (int64_t i = 0; i < n_q; ++i) { expect_found += (h_want[i] != 0) ? 1 : 0; }

  char note[128];
  std::snprintf(note, sizeof(note), "queries=%lld", static_cast<long long>(n_q));

  int constexpr BLOCK = 256;
  auto const grid     = static_cast<unsigned>(
    std::min<int64_t>((n_q + BLOCK - 1) / BLOCK, 65535));

  int64_t cum = 0;
  for (auto const& sl : slices) {
    auto const win = graph_src::host_stream_window(source, sl.w);
    BatchUpdateData bud(static_cast<length_t>(sl.count), true,
                        static_cast<length_t>(csr.num_vertices));
    std::memcpy(bud.getSrc(), win.h_srcs,
                static_cast<size_t>(sl.count) * sizeof(vertexId_t));
    std::memcpy(bud.getDst(), win.h_dsts,
                static_cast<size_t>(sl.count) * sizeof(vertexId_t));
    BatchUpdate bu(bud);

    auto const w0 = std::chrono::steady_clock::now();
    length_t allocs = 0;
    cs.edgeInsertions(bu, allocs);
    cudaDeviceSynchronize();
    auto const w1 = std::chrono::steady_clock::now();
    cum += sl.count;
    auto const insert_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();

    // ONE UNTIMED PASS FIRST; see lookup_report.h.
    lookup_kernel<<<grid, BLOCK>>>(cs.devicePtr(), d_majors, d_minors, d_found, n_q,
                                   static_cast<vertexId_t>(csr.num_vertices));
    cudaDeviceSynchronize();

    auto const t0 = std::chrono::steady_clock::now();
    lookup_kernel<<<grid, BLOCK>>>(cs.devicePtr(), d_majors, d_minors, d_found, n_q,
                                   static_cast<vertexId_t>(csr.num_vertices));
    cudaDeviceSynchronize();
    auto const t1 = std::chrono::steady_clock::now();

    cudaMemcpy(h_found.data(), d_found, static_cast<size_t>(n_q), cudaMemcpyDeviceToHost);
    int64_t n_found = 0, wrong = 0;
    for (int64_t i = 0; i < n_q; ++i) {
      n_found += (h_found[i] != 0) ? 1 : 0;
      wrong += (h_found[i] != h_want[i]) ? 1 : 0;
    }

    lookup::emit(lookup::Lookup{
      "CUSTINGER", name, sl.pct, sl.w, sl.n_windows,
      base.num_vertices, base.num_edges, sl.count, cum,
      insert_ms, 0.0,
      std::chrono::duration<double, std::milli>(t1 - t0).count(),
      n_q, n_found, expect_found, wrong,
      lookup::device_used_bytes() - before_build,
      args.lookup_mix, args.lookup_draw, "scan", note});
  }

  cudaFree(d_found);
  graph_src::destroy(source);
  return 0;
}
