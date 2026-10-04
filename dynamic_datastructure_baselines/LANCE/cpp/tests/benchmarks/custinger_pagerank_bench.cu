/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * PageRank through an insertion pipeline, for cuStinger. See pagerank_report.h
 * for the protocol and the output contract, and custinger_scan_bench.cu for the
 * pipeline, which this file copies so the two studies drive one insertion.
 *
 * THE ALGORITHM COMES FROM A SECOND REPOSITORY. custinger_scan_bench.cu says
 * "cuStinger ships no algorithm library in this checkout", and for the checkout
 * it was written against that was true: src/ holds the structure, insertions,
 * deletions and a duplicate check. The algorithms live in the companion repo
 * cuStinger/cuStingerAlg, which clone.log never fetched. StaticPageRank is
 * there, and it is by the same author as Hornet's, with the same design.
 *
 * THE OPERATORS ARE cuStingerAlg's OWN FILE, INCLUDED UNMODIFIED.
 * static_page_rank/pr.cuh is header-only: pageRankData and every operator in
 * StaticPageRankOperator are declared in it, so the algorithm is taken as
 * written. What this file does not use is StaticPageRank::Run, because Run
 * builds its load balancer in Init and this study has to rebuild it after every
 * window and charge it as index_ms. The loop below is Run statement for
 * statement with the balancer lifted out.
 *
 * PUSH, WHICH IS THE OPERATOR Run LEAVES COMMENTED OUT. cuStingerAlg ships both
 * addContribuitions, which sends contri[src] to currPR[dst], and
 * addContribuitionsUndirected, which adds contri[dst] to currPR[src]. Run calls
 * the second and has the first commented out one line below it. On an
 * undirected graph they agree, which is what that name means; on this study's
 * directed R-MAT stored as out-neighbours the second computes PageRank on the
 * reverse graph. addContribuitions is named here so that cuStinger and Hornet,
 * which are the same algorithm, are also the same computation.
 *
 * THE INDEX IS cusLoadBalance, built per window. It is the prefix sum over the
 * per-vertex work plus the partition search that allVinA_TraverseEdges_LB
 * needs, which is the same job Hornet's BinarySearch and LANCE's block list do.
 *
 * NO DANGLING REDISTRIBUTION, and the stop rule is an absolute L1 change, both
 * as in Hornet; see pagerank_verify.h for why that needs its own reference.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/pagerank_report.h"
#include "benchmarks/pagerank_verify.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include <update.hpp>

#include <cuStinger.hpp>

#include <operators.cuh>
#include <static_page_rank/pr.cuh>

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace cuStingerAlgs;

int main(int argc, char** argv)
{
  auto const args = bench::parse(argc, argv);

  auto* source = args.file ? graph_src::create_from_file(args.file, args.device, args.symmetrize)
                           : graph_src::create_rmat(
                               args.rmat_scale, args.rmat_edge_factor, args.device, args.symmetrize);
  graph_src::set_batch_gamma(source, args.batch_gamma);
  graph_src::set_stream_shape(source, graph_src::parse_stream_shape(args.stream_shape));
  auto const csr   = graph_src::host_csr(source);
  auto const* name = graph_src::label(source);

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

  auto const before_build = pagerank::device_used_bytes();

  cuStinger custing(defaultInitAllocater, defaultUpdateAllocater);
  custing.initializeCuStinger(init);
  cudaDeviceSynchronize();

  auto const n_v = static_cast<size_t>(csr.num_vertices);

  // StaticPageRank::Init's allocations, nv + 1 as it sizes them, once rather
  // than per window since the vertex count does not change. The balancer that
  // Init also builds is not here; it is rebuilt inside the loop.
  pageRankData host_pr{};
  host_pr.nv      = static_cast<length_t>(csr.num_vertices);
  host_pr.prevPR  = (prType*)allocDeviceArray(host_pr.nv + 1, sizeof(prType));
  host_pr.currPR  = (prType*)allocDeviceArray(host_pr.nv + 1, sizeof(prType));
  host_pr.absDiff = (prType*)allocDeviceArray(host_pr.nv + 1, sizeof(prType));
  host_pr.contri  = (prType*)allocDeviceArray(host_pr.nv + 1, sizeof(prType));
  host_pr.reductionOut = (prType*)allocDeviceArray(1, sizeof(prType));

  // setInputParameters, with cuStingerAlg's shipped threshold of 0.001. Same
  // unit as Hornet's and no other baseline's; see bench_args.h.
  host_pr.iteration      = 0;
  host_pr.iterationMax   = static_cast<length_t>(args.pr_max_iter);
  host_pr.threshhold     = static_cast<prType>(bench::pr_threshold_or(args, 0.001));
  host_pr.damp           = static_cast<prType>(args.pr_delta);
  host_pr.normalizedDamp = (1 - host_pr.damp) / float(host_pr.nv);

  auto* device_pr = (pageRankData*)allocDeviceArray(1, sizeof(pageRankData));
  auto const sync_device = [&]() {
    copyArrayHostToDevice(&host_pr, device_pr, 1, sizeof(pageRankData));
  };
  sync_device();

  char note[200];
  std::snprintf(note, sizeof(note),
                "dynamic; push (Run ships the undirected operator); damp=%.2f "
                "threshold=%.1e max_iter=%d; runs exactly max_iter, no early stop; queueZeros "
                "off, so a degree-0 vertex is never damped; expect_V is "
                "non-isolated V",
                double(host_pr.damp), double(host_pr.threshhold),
                int(host_pr.iterationMax));

  // StaticPageRank::Run, statement for statement, with the balancer passed in
  // because it is rebuilt per window and charged as index_ms.
  auto const run = [&](cusLoadBalance& lb) {
    allVinG_TraverseVertices<StaticPageRankOperator::init>(custing, device_pr);
    length_t it  = 0;
    prType h_out = host_pr.threshhold + 1;
    /* NOTE: the threshold test is not the exit. Every baseline runs exactly
     * iterationMax. The host copy of the residual stays. ORIGINAL:
     *   while (it < host_pr.iterationMax && h_out > host_pr.threshhold) {
     */
    while (it < host_pr.iterationMax) {
      sync_device();
      allVinA_TraverseVertices<StaticPageRankOperator::resetCurr>(custing, device_pr, lb);
      allVinA_TraverseVertices<StaticPageRankOperator::computeContribuitionPerVertex>(
        custing, device_pr, lb);
      allVinA_TraverseEdges_LB<StaticPageRankOperator::addContribuitions>(
        custing, device_pr, lb);
      allVinA_TraverseVertices<StaticPageRankOperator::dampAndDiffAndCopy>(
        custing, device_pr, lb);
      allVinG_TraverseVertices<StaticPageRankOperator::sum>(custing, device_pr);
      copyArrayDeviceToHost(host_pr.reductionOut, &h_out, 1, sizeof(prType));
      ++it;
    }
    return static_cast<int>(it);
  };

  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  // Every edge handed to the structure, so the ranks can be checked against a
  // reference over the same edges. The base arrives as a host CSR here.
  std::vector<uint64_t> given;
  if (args.verify) {
    given.resize(static_cast<size_t>(csr.num_edges));
    for (int64_t v = 0; v < csr.num_vertices; ++v) {
      for (auto i = csr.offsets[v]; i < csr.offsets[v + 1]; ++i) {
        given[i] = (static_cast<uint64_t>(static_cast<uint32_t>(v)) << 32) |
                   static_cast<uint64_t>(static_cast<uint32_t>(csr.indices[i]));
      }
    }
  }

  // HOW MANY VERTICES SHOULD HAVE A RANK, WHICH FOR cuSTINGER IS NOT ALL OF
  // THEM. The balancer is built with queueZeros = false, so a vertex with no
  // out-edges is never damped and never given the teleport term; if nothing
  // points at it either, it ends at exactly the 0 that init wrote. See
  // pagerank_verify.h. So `expect_V` here is the number of NON-ISOLATED
  // vertices, and it is maintained whether or not --verify runs, because it is
  // the cheap check and must not depend on the expensive one.
  std::vector<char> touched(n_v, 0);
  for (int64_t v = 0; v < csr.num_vertices; ++v) {
    for (auto i = csr.offsets[v]; i < csr.offsets[v + 1]; ++i) {
      touched[static_cast<size_t>(v)]              = 1;
      touched[static_cast<size_t>(csr.indices[i])] = 1;
    }
  }

  int64_t cum = 0;
  for (auto const& sl : slices) {
    auto const win = graph_src::host_stream_window(source, sl.w);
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
    cum += wn;

    for (length_t i = 0; i < wn; ++i) {
      touched[static_cast<size_t>(win.h_srcs[i])] = 1;
      touched[static_cast<size_t>(win.h_dsts[i])] = 1;
    }

    if (args.verify) {
      auto const at = given.size();
      given.resize(at + static_cast<size_t>(wn));
      for (length_t i = 0; i < wn; ++i) {
        given[at + i] = (static_cast<uint64_t>(static_cast<uint32_t>(win.h_srcs[i])) << 32) |
                        static_cast<uint64_t>(static_cast<uint32_t>(win.h_dsts[i]));
      }
    }

    // INDEX. The balancer, with the arguments Init passes: queueZeros off so a
    // degree-zero vertex is not given work, queueRandomly on.
    auto const i0 = std::chrono::steady_clock::now();
    cusLoadBalance lb(custing, false, true);
    cudaDeviceSynchronize();
    auto const i1 = std::chrono::steady_clock::now();

    // ONE UNTIMED PASS FIRST, so both the balancer's arrays and the adjacency
    // are in L2 before the timer starts, as in the scan study.
    (void)run(lb);
    cudaDeviceSynchronize();

    auto const p0    = std::chrono::steady_clock::now();
    auto const iters = run(lb);
    cudaDeviceSynchronize();
    auto const p1 = std::chrono::steady_clock::now();

    // Untimed from here down.
    auto const ranked =
      pagerank::ranked(thrust::device_pointer_cast(host_pr.currPR), n_v);

    int64_t expect = 0;
    for (auto const t : touched) { expect += t ? 1 : 0; }

    int verified   = -1;
    double rel_err = -1.0;
    int ref_iters  = -1;
    if (args.verify) {
      std::vector<prType> h_got(n_v);
      copyArrayDeviceToHost(host_pr.currPR, h_got.data(),
                            static_cast<length_t>(n_v), sizeof(prType));

      ref_iters      = 0;
      auto const ref = pagerank::reference_custinger(
        given, csr.num_vertices, host_pr.damp, host_pr.threshhold,
        static_cast<int>(host_pr.iterationMax), &ref_iters);
      rel_err  = pagerank::max_rel_err(h_got, ref);
      verified = pagerank::verdict(iters, ref_iters, rel_err,
                                   pagerank::Params{}.tolerance);
    }

    pagerank::emit(pagerank::Run{
      "cuStinger", name, sl.pct, sl.w, sl.n_windows,
      csr.num_vertices, csr.num_edges, wn, cum,
      std::chrono::duration<double, std::milli>(w1 - w0).count(),
      std::chrono::duration<double, std::milli>(i1 - i0).count(),
      std::chrono::duration<double, std::milli>(p1 - p0).count(),
      iters, ranked, expect, csr.num_edges + cum,
      pagerank::device_used_bytes() - before_build, verified, rel_err, ref_iters,
      "custinger-l1-push-unqueued", note});
  }

  freeDeviceArray(device_pr);
  freeDeviceArray(host_pr.currPR);
  freeDeviceArray(host_pr.prevPR);
  freeDeviceArray(host_pr.absDiff);
  freeDeviceArray(host_pr.contri);
  freeDeviceArray(host_pr.reductionOut);

  graph_src::destroy(source);
  return 0;
}
