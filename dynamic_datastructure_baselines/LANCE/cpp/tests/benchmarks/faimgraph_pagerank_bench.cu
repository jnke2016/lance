/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * PageRank through an insertion pipeline, for faimGraph. See pagerank_report.h
 * for the protocol and the output contract, and faimgraph_scan_bench.cu for the
 * pipeline, which this file copies so the two studies drive one insertion.
 *
 * THE ALGORITHM IS faimGraph's OWN, CALLED THROUGH ITS OWN ENTRY POINT. The
 * PageRank object and algPageRankNaive come from include/algorithms/PageRank.h
 * and PageRank.cuh; nothing about the iteration is rewritten here. Three things
 * about it are unusual enough to write down, because each one shows up in the
 * numbers and none of them is a fault of this harness.
 *
 * ONE ITERATION PER CALL, AND NO STOP RULE. algPageRankNaive runs a single
 * iteration and returns a difference; the caller supplies the loop and decides
 * when to stop. src/algorithms/PR.cpp, faimGraph's own driver, hard-codes
 * `int iterations = 20` and ignores the return value. So `iters` here is
 * whatever --pr_max_iter says and is not a convergence measurement: faimGraph
 * always runs exactly that many iterations, where every other baseline in the
 * study stops when its own test is satisfied.
 *
 * THE RETURN VALUE COULD NOT BE USED AS A STOP RULE ANYWAY. d_applyPageRank
 * stores `old - new`, a SIGNED difference, and algPageRankNaive sums it with
 * thrust::inclusive_scan and reads the last element. Positive and negative
 * movements cancel, so the sum can sit near zero while individual ranks are
 * still moving. Driving a loop from it would stop early on cancellation rather
 * than on convergence.
 *
 * THE SEED IS NOT 0.25. initializePageRankVector takes a float and passes it
 * straight to cudaMemset, whose second argument is an int converted to a byte.
 * 0.25f converts to 0, so every byte is zeroed and the seed is 0.0f, not the
 * 0.25 the comment beside the call intends. It still converges: the iteration
 * is affine and contracts by the damping factor, and after one pass every
 * vertex holds the teleport term (1 - damp)/V, so no rank stays at zero and
 * `ranked_V` is full from the first iteration. The reference reproduces the
 * zero seed rather than the intended one.
 *
 * NAIVE, NOT BALANCED, AND THE REASON IS A STATIC. algPageRankBalanced is the
 * page-balanced variant and would be this study's analogue of Hornet's
 * BinarySearch, but its work-balance arrays are built inside its FIRST call,
 * guarded by `if (d_vertex_index == nullptr)` and paired with a function-local
 * `static int number_pages`. The build therefore cannot be separated from the
 * first iteration, which is exactly the index_ms / pr_ms split this study
 * needs, and pre-building it from outside leaves the static stale so the kernel
 * launches over zero pages. The naive variant has no such prepass at all, which
 * is also what faimgraph_scan_bench.cu charges: a vertex is owned by one thread
 * however long its page chain is.
 *
 * `index_ms` is therefore the host-side memory manager refresh alone, the same
 * prologue the scan study times, because the PageRank kernels read the same
 * next_free_vertex_index and number_vertices it updates.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/pagerank_report.h"
#include "benchmarks/pagerank_verify.h"
#include "benchmarks/scan_stages.h"
#include "benchmarks/scan_verify.h"
#include "utilities/graph_source.h"

#include "faimGraph.h"
#include "EdgeUpdate.h"
#include "MemoryManager.h"

// THE DECLARATION ONLY, NOT PageRank.cuh. Instantiations.cu, which is already
// on faimGraph's build path here, includes PageRank.cuh and explicitly
// instantiates algPageRankNaive and algPageRankBalanced for this vertex and
// edge type, so the definitions arrive at link time. Including the .cuh here
// as well duplicates d_applyPageRank, which is a plain __global__ in a header
// with no inline linkage, and the link fails on a multiple definition.
#include "algorithms/PageRank.h"

#include <thrust/device_vector.h>
#include <thrust/transform.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

__global__ void interleave_kernel(int32_t const* srcs,
                                  int32_t const* dsts,
                                  EdgeDataUpdate* out,
                                  int64_t n)
{
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    out[i].source             = static_cast<vertex_t>(srcs[i]);
    out[i].update.destination = static_cast<vertex_t>(dsts[i]);
  }
}

std::shared_ptr<Config> make_config(int device_id)
{
  // The same configuration the insertion and scan benchmarks use, including
  // VERTEXCENTRICSORTED; see faimgraph_insert_bench.cu for why.
  auto cfg              = std::make_shared<Config>();
  cfg->deviceID_        = device_id;
  cfg->device_mem_size_ = 8.0f;
  cfg->testrun_index_   = 0;

  auto tr    = std::make_unique<Testruns>();
  tr->params = std::make_unique<ConfigurationParameters>();
  auto& p    = *tr->params;

  p.rounds_                       = 10;
  p.update_rounds_                = 10;
  p.page_size_                    = EDGEBLOCKSIZE;
  p.init_launch_block_size_       = KERNEL_LAUNCH_BLOCK_SIZE;
  p.insert_launch_block_size_     = KERNEL_LAUNCH_BLOCK_SIZE_INSERT;
  p.delete_launch_block_size_     = KERNEL_LAUNCH_BLOCK_SIZE_DELETE;
  p.verification_                 = false;
  p.update_variant_               = ConfigurationParameters::UpdateVariant::VERTEXCENTRICSORTED;
  p.deletion_variant_             = ConfigurationParameters::DeletionVariant::STANDARD;
  p.performance_output_           = ConfigurationParameters::PerformanceOutput::CSV;
  p.memory_overallocation_factor_ = 1.0f;
  p.memory_layout_                = ConfigurationParameters::MemoryLayout::AOS;
  p.graph_mode_                   = ConfigurationParameters::GraphMode::SIMPLE;
  p.stacksize_                    = 200000000;
  p.queuesize_                    = 2000000;
  p.directionality_               = ConfigurationParameters::GraphDirectionality::UNDIRECTED;
  p.sorting_                      = false;
  p.page_linkage_                 = ConfigurationParameters::PageLinkage::SINGLE;

  cfg->testruns_.push_back(std::move(tr));
  return cfg;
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
  auto const csr   = graph_src::device_csr(source);
  auto const* name = graph_src::label(source);

  auto const V = static_cast<vertex_t>(csr.num_vertices);
  auto const E = static_cast<vertex_t>(csr.num_edges);

  // One allocation holding offsets, adjacency and the two derived arrays, as in
  // faimgraph_insert_bench.cu, because CSRData frees the block itself.
  size_t const blob = size_t{V} + 1 + E + V + V + 1;
  vertex_t* d_blob  = nullptr;
  cudaMalloc(&d_blob, blob * sizeof(vertex_t));
  cudaMemcpy(d_blob, csr.offsets, (size_t{V} + 1) * sizeof(vertex_t), cudaMemcpyDeviceToDevice);
  cudaMemcpy(d_blob + V + 1, csr.indices, size_t{E} * sizeof(vertex_t), cudaMemcpyDeviceToDevice);
  cudaDeviceSynchronize();

  auto config = make_config(args.device);
  std::unique_ptr<GraphParser> parser(new GraphParser(std::string{"unused"}));

  auto const before_build = pagerank::device_used_bytes();

  using FG = faimGraph<VertexData, VertexUpdate, EdgeData, EdgeDataUpdate>;
  std::unique_ptr<FG> fg(new FG(config, parser));
  fg->memory_manager->number_vertices        = V;
  fg->memory_manager->number_edges           = E;
  fg->memory_manager->next_free_vertex_index = V;
  fg->initializeMemory(d_blob, d_blob + V + 1, static_cast<int>(V));
  cudaDeviceSynchronize();

  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  char note[200];
  std::snprintf(note, sizeof(note),
                "dynamic; naive; push; damp=%.2f; NO STOP RULE, exactly %d "
                "iterations every window; seed is 0.0 not 0.25 (memset of a "
                "float); dangling rank dropped",
                double(args.pr_delta), args.pr_max_iter);

  // Every edge handed to the structure, so the ranks can be checked against a
  // reference over the same edges. Only under --verify.
  thrust::device_vector<uint64_t> given;
  if (args.verify) {
    given = scanning::csr_pairs(thrust::device_pointer_cast(csr.offsets),
                                static_cast<size_t>(V) + 1,
                                thrust::device_pointer_cast(csr.indices),
                                static_cast<size_t>(E));
  }

  int64_t cum = 0;
  for (auto const& sl : slices) {
    auto const win      = graph_src::stream_window(source, sl.w);
    auto const n_win    = win.num_edges;
    auto wupd           = std::make_unique<EdgeUpdateBatch<EdgeDataUpdate>>();
    EdgeDataUpdate* w_d = nullptr;
    cudaMalloc(&w_d, static_cast<size_t>(n_win) * sizeof(EdgeDataUpdate));
    interleave_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts, w_d, n_win);
    cudaDeviceSynchronize();
    wupd->d_edge_update = w_d;
    wupd->edge_update.resize(static_cast<size_t>(n_win));

    auto const w0 = std::chrono::steady_clock::now();
    fg->edge_update_manager->receiveEdgeUpdates(std::move(wupd), EdgeUpdateVersion::GENERAL);
    fg->edgeInsertion();
    cudaDeviceSynchronize();
    auto const w1 = std::chrono::steady_clock::now();
    cum += n_win;

    if (args.verify) {
      auto const at = given.size();
      given.resize(at + static_cast<size_t>(n_win));
      thrust::transform(thrust::device,
                        win.d_srcs, win.d_srcs + n_win, win.d_dsts,
                        given.begin() + at, scanning::pack_t{});
    }

    // INDEX. The host-side memory manager refresh, which the PageRank kernels
    // read through next_free_vertex_index and number_vertices. faimGraph has no
    // balancer in the naive variant, so there is nothing else to build.
    auto const i0 = std::chrono::steady_clock::now();
    updateMemoryManagerHost(fg->memory_manager);
    cudaDeviceSynchronize();
    auto const i1 = std::chrono::steady_clock::now();

    auto const n_v = static_cast<size_t>(fg->memory_manager->next_free_vertex_index);

    // A FRESH OBJECT PER WINDOW. The constructor takes its arrays from the
    // temporary memory heap at next_free_vertex_index, which the insertion just
    // moved, so an object built before the window would hold stale pointers.
    auto const iterate = [&](int rounds) {
      PageRank<VertexData, EdgeData> pr(fg->memory_manager, PageRankVariant::NAIVE);
      pr.dampening_factor = static_cast<float>(args.pr_delta);
      pr.initializePageRankVector(0.25f, static_cast<uint32_t>(n_v));
      for (int i = 0; i < rounds; ++i) {
        (void)pr.algPageRankNaive(fg->memory_manager);
      }
      cudaDeviceSynchronize();
      // The object's arrays come off the temporary heap, so the ranks have to
      // be read before it goes out of scope.
      std::vector<float> out(n_v);
      cudaMemcpy(out.data(), pr.d_page_rank, n_v * sizeof(float), cudaMemcpyDeviceToHost);
      return out;
    };

    // ONE UNTIMED PASS FIRST, for the reason the scan bench gives: the first
    // pass over a grown structure pays for pulling its page chains into L2.
    (void)iterate(args.pr_max_iter);

    auto const p0      = std::chrono::steady_clock::now();
    auto const h_ranks = iterate(args.pr_max_iter);
    auto const p1      = std::chrono::steady_clock::now();

    // Untimed from here down. The ranks are already on the host, since the
    // device arrays belong to an object that has gone out of scope.
    int64_t ranked = 0;
    for (auto const r : h_ranks) {
      if (std::isfinite(r) && r > 0.0f) { ++ranked; }
    }

    int verified   = -1;
    double rel_err = -1.0;
    if (args.verify) {
      std::vector<uint64_t> h_edges(given.size());
      thrust::copy(given.begin(), given.end(), h_edges.begin());
      auto const ref = pagerank::reference_faimgraph(
        h_edges, static_cast<int64_t>(n_v), args.pr_delta, args.pr_max_iter);
      rel_err = pagerank::max_rel_err(h_ranks, ref);
      // No iteration count to compare: faimGraph has no stop rule, so both
      // sides ran exactly pr_max_iter and the count carries no information.
      verified = pagerank::verdict(args.pr_max_iter, args.pr_max_iter, rel_err,
                                   pagerank::Params{}.tolerance);
    }

    pagerank::emit(pagerank::Run{
      "faimGraph", name, sl.pct, sl.w, sl.n_windows,
      static_cast<int64_t>(V), static_cast<int64_t>(E), n_win, cum,
      std::chrono::duration<double, std::milli>(w1 - w0).count(),
      std::chrono::duration<double, std::milli>(i1 - i0).count(),
      std::chrono::duration<double, std::milli>(p1 - p0).count(),
      args.pr_max_iter, ranked, static_cast<int64_t>(n_v),
      static_cast<int64_t>(E) + cum,
      pagerank::device_used_bytes() - before_build, verified, rel_err,
      args.verify ? args.pr_max_iter : -1, "faimgraph-fixed-push", note});

    cudaFree(w_d);
  }

  graph_src::destroy(source);
  return 0;
}
