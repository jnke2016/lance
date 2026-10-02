/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Total triangle count through an insertion pipeline, for faimGraph. See
 * tc_report.h for the protocol and faimgraph_pagerank_bench.cu for the
 * pipeline, which this file copies so the studies drive one insertion.
 *
 * THE ALGORITHM IS faimGraph's OWN. STC::StaticTriangleCounting comes from
 * include/algorithms/STC.h and STC.cuh and nothing about the intersection is
 * rewritten here. Only STC.h is included, not STC.cuh, for the reason the
 * PageRank bench gives: Instantiations.cu already instantiates this template
 * (line 115) so the definition arrives at link time, while including the .cuh
 * would duplicate its plain __global__ symbols and fail the link.
 *
 * THIS IS THE OPPOSITE CASE TO cuSTINGER, AND THAT IS WHY IT IS HERE. Both
 * counts need sorted adjacency and neither structure's insertion maintains it.
 * cuStinger's order maintenance is FUSED into edgeInsertionsSorted and cannot
 * be separated by any single call, so it lands in insert_ms and outside
 * total_ms. faimGraph's is a SEPARATE CALL AFTER the insertion --
 * memory_manager->sortAdjacency -- so by the rule this study applies to every
 * baseline it is a post-insertion step, is charged to index_ms, and appears in
 * total_ms IN FULL. That is a full-graph sort per window and it is an
 * unflattering number, which is the point: it demonstrates that the timing
 * rule does not treat keeping-order as free. cuStinger escapes the charge for
 * a structural reason, not a favourable one.
 *
 * THE SORT IS MANDATORY, NOT A PRECAUTION. faimGraph's own driver does exactly
 * this before counting: src/algorithms/STC.cpp:146 calls sortAdjacency with
 * SortOrder::ASCENDING and only then constructs the STC object and counts.
 *
 * THREE OF STC.h's FOUR VARIANTS ARE RUN, for the reason LANCE's three lookup
 * modes are. STC.h holds NAIVE, BALANCED, WARPSIZED and WARPSIZEDBALANCED.
 * NAIVE IS EXCLUDED ENTIRELY and no flag value selects it; see variants_from
 * for the measurement behind that. Of the three that remain, which wins is
 * a property of the degree distribution rather than of the algorithm, and
 * quoting one of four would understate faimGraph the same way quoting one of
 * cuStingerAlg's 36 tuning points understated it. Each is emitted as its own
 * row, faimGraph_naive and so on, so collect.py's family grouping sees them as
 * one system with four variants. The insertion and the sort are done ONCE per
 * window and shared, so those columns repeat across the four rows and must not
 * be summed across them.
 *
 * THE uint32 TOTAL IS NOT USED, BECAUSE IT SILENTLY WRAPS. Called with
 * global_TC_count=true, StaticTriangleCounting runs a thrust::inclusive_scan
 * over uint32_t and returns the last element as a uint32_t. That ceiling is
 * 4.29e9 while the count at R-MAT scale 24 is 1.04e10, so the number it
 * returns there is a plausible wrong answer rather than a failure -- the exact
 * trap that cost us a debugging cycle on cuStingerAlg's int32 accumulator.
 * This bench therefore passes global_TC_count=FALSE, which skips that scan
 * entirely, and reduces the per-vertex d_triangles array itself in 64 bits.
 * No faimGraph file is modified to get this.
 *
 * The per-vertex entries are still uint32_t and that is faimGraph's own
 * storage, so a single vertex carrying more than 4.29e9 triangles would still
 * wrap. That needs one hub to sit on 4.29e9 triangles, far beyond the ~1.9e3
 * mean at scale 24, and --verify is what would catch it.
 *
 * THE DIVISOR IS 3, not cuStinger's 6, and it is a flag for the same reason
 * that one is: it is an empirical property of the kernel's accounting and
 * getting it wrong yields a plausible number. Every row prints the undivided
 * sum beside the divided one so the choice is checkable rather than asserted.
 *
 * --symmetrize IS REQUIRED, as everywhere in this study. The intersection asks
 * whether w is a neighbour of v and must get the same answer from either
 * endpoint; without it the count comes back a clean factor low, which looks
 * exactly like a divisor mistake.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/scan_stages.h"
#include "benchmarks/tc_report.h"
#include "benchmarks/tc_verify.h"
#include "utilities/graph_source.h"

#include "faimGraph.h"
#include "EdgeUpdate.h"
#include "MemoryManager.h"

#include "algorithms/STC.h"

#include <thrust/device_ptr.h>
#include <thrust/reduce.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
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
  // Identical to the PageRank and insertion benches, including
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

/// The variants STC.h declares, in the order they are reported.
struct Variant {
  STCVariant    which;
  char const*   label;
};

std::vector<Variant> variants_from(std::string const& sel)
{
  // STCVariant::NAIVE IS NOT REACHABLE FROM THIS BENCHMARK AT ALL, by choice.
  // It gives one thread to a vertex however long that vertex's page chain is,
  // and at R-MAT scale 18 it took 124448 ms against BALANCED's 1361 ms on the
  // same graph -- 91x slower for an identical count. It is not a configuration
  // anyone would publish, and running it dominated the wall clock of the sweep
  // badly enough that the warp variants never got a turn. There is deliberately
  // no flag value that selects it.
  // "all" IS BALANCED ALONE, because it is the only one of STC.h's four that
  // both finishes and is right. The other two are reachable by name so the
  // claim stays checkable, but neither belongs in a default run:
  //
  //   WARPSIZED    does not finish ONE count in 600 s at scale 18 nor in
  //                1200 s at scale 17, a graph a quarter the size where
  //                BALANCED answers in 655 ms. Not slowness a smaller input
  //                relieves.
  //   WARPSIZEDBAL finishes quickly -- 1606 ms at scale 17 -- and returns
  //                23622318 where BALANCED, the host reference and cuStinger
  //                all say 37619935. A 37% UNDERCOUNT, and the ratio of 1.59
  //                is not a divisor so it is simply wrong. It is the dangerous
  //                one: run alone it reports ok=-1 with nothing to disagree
  //                with, so a default run would quietly publish a bad number.
  //
  // Both are faimGraph's own kernels used exactly as src/algorithms/STC.cpp
  // uses BALANCED -- sortAdjacency(ASCENDING), construct with the variant,
  // call with global_TC_count=false -- and BALANCED is correct through that
  // same path, so these are upstream faults rather than harness faults. Their
  // own driver only ever instantiates BALANCED, so WARPSIZEDBALANCED was
  // probably never exercised. Fixing their kernel would make the number ours
  // rather than theirs, which is the line already drawn for Hornet and LPMA.
  std::vector<Variant> all{{STCVariant::BALANCED, "faimGraph_balanced"}};
  if (sel == "warp") { return {{STCVariant::WARPSIZED, "faimGraph_warp"}}; }
  if (sel == "warpbal") { return {{STCVariant::WARPSIZEDBALANCED, "faimGraph_warpbal"}}; }
  if (sel == "all") { return all; }
  for (auto const& v : all) {
    // Match on the part after the underscore, so --tc_fg_variant warp works.
    if (sel == std::string{v.label}.substr(std::string{"faimGraph_"}.size())) { return {v}; }
  }
  return all;
}

/// Append a device edge window to the host list the reference is computed from.
void append_host(int32_t const* d_srcs,
                 int32_t const* d_dsts,
                 int64_t n,
                 std::vector<std::pair<int32_t, int32_t>>& out)
{
  std::vector<int32_t> h_s(static_cast<size_t>(n)), h_d(static_cast<size_t>(n));
  cudaMemcpy(h_s.data(), d_srcs, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_d.data(), d_dsts, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyDeviceToHost);
  for (int64_t i = 0; i < n; ++i) { out.emplace_back(h_s[(size_t)i], h_d[(size_t)i]); }
}

}  // namespace

int main(int argc, char** argv)
{
  auto const args = bench::parse(argc, argv);

  auto* source = args.file ? graph_src::create_from_file(args.file, args.device, args.symmetrize)
                           : graph_src::create_rmat(
                               args.rmat_scale, args.rmat_edge_factor, args.device, args.symmetrize);
  graph_src::set_batch_gamma(source, args.batch_gamma);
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

  auto const before_build = tc::device_used_bytes();

  using FG = faimGraph<VertexData, VertexUpdate, EdgeData, EdgeDataUpdate>;
  std::unique_ptr<FG> fg(new FG(config, parser));
  fg->memory_manager->number_vertices        = V;
  fg->memory_manager->number_edges           = E;
  fg->memory_manager->next_free_vertex_index = V;
  fg->initializeMemory(d_blob, d_blob + V + 1, static_cast<int>(V));
  cudaDeviceSynchronize();

  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);
  auto const vars   = variants_from(args.tc_fg_variant);
  auto const divisor = args.tc_fg_divisor;

  char cfg[448];
  std::snprintf(cfg, sizeof(cfg),
                "static full recount per window (STC::StaticTriangleCounting); "
                "index_ms = memory manager refresh + sortAdjacency(ASCENDING), which "
                "the count requires and which is a separate call AFTER insertion, so "
                "it is charged in full; global_TC_count=false and the per-vertex array "
                "is reduced in 64 bits because the uint32 total wraps; ref=%s",
                args.verify ? "host" : "cross-variant");

  // The edge list the reference is computed from. Only built under --verify.
  std::vector<std::pair<int32_t, int32_t>> host_edges;
  if (args.verify) {
    std::vector<int32_t> h_off(static_cast<size_t>(V) + 1), h_ind(static_cast<size_t>(E));
    cudaMemcpy(h_off.data(), csr.offsets, (size_t{V} + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ind.data(), csr.indices, size_t{E} * sizeof(int32_t), cudaMemcpyDeviceToHost);
    for (int32_t u = 0; u < V; ++u) {
      for (int32_t k = h_off[(size_t)u]; k < h_off[(size_t)u + 1]; ++k) {
        host_edges.emplace_back(u, h_ind[(size_t)k]);
      }
    }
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

    // INSERTION. Timed but NOT in total_ms, as for every baseline here.
    auto const w0 = std::chrono::steady_clock::now();
    fg->edge_update_manager->receiveEdgeUpdates(std::move(wupd), EdgeUpdateVersion::GENERAL);
    fg->edgeInsertion();
    cudaDeviceSynchronize();
    auto const w1 = std::chrono::steady_clock::now();
    cum += n_win;

    if (args.verify) { append_host(win.d_srcs, win.d_dsts, n_win, host_edges); }

    // INDEX. The memory manager refresh the kernels read through
    // next_free_vertex_index, plus the whole-graph sort the intersection needs.
    // Done ONCE and shared by every variant, since neither depends on which
    // kernel later walks the pages.
    auto const i0 = std::chrono::steady_clock::now();
    updateMemoryManagerHost(fg->memory_manager);
    fg->memory_manager->template sortAdjacency<VertexData, EdgeData>(config, SortOrder::ASCENDING);
    cudaDeviceSynchronize();
    auto const i1 = std::chrono::steady_clock::now();

    auto const n_v = static_cast<size_t>(fg->memory_manager->next_free_vertex_index);

    int64_t ref = -1;
    if (args.verify) {
      ref = static_cast<int64_t>(tc::reference_host<int32_t>(host_edges, static_cast<int32_t>(V)));
    }

    int64_t first_answer = -1;
    for (auto const& v : vars) {
      // A FRESH OBJECT PER VARIANT. Its arrays come off the temporary heap at
      // next_free_vertex_index, which the insertion just moved, and the
      // balanced variants cache d_vertex_index on first use.
      auto const count_once = [&]() -> int64_t {
        STC<VertexData, EdgeData> stc(fg->memory_manager, v.which);
        // WARPSIZED is the one variant that does not clear d_triangles itself,
        // and the array comes from a temporary heap that is not zeroed.
        cudaMemset(stc.d_triangles, 0, sizeof(uint32_t) * n_v);
        (void)stc.StaticTriangleCounting(fg->memory_manager, false);
        cudaDeviceSynchronize();
        thrust::device_ptr<uint32_t> p(stc.d_triangles);
        return static_cast<int64_t>(
          thrust::reduce(p, p + n_v, uint64_t{0}, thrust::plus<uint64_t>()));
      };

      // ONE UNTIMED PASS FIRST, as every other study here does: the first pass
      // over a grown structure pays for pulling its page chains into L2.
      (void)count_once();

      auto const t0  = std::chrono::steady_clock::now();
      auto const raw = count_once();
      auto const t1  = std::chrono::steady_clock::now();

      auto const triangles = raw / divisor;
      if (first_answer < 0) { first_answer = triangles; }
      auto const against = (ref >= 0) ? ref : (vars.size() > 1 ? first_answer : int64_t{-1});

      char note[576];
      std::snprintf(note, sizeof(note), "%s; raw=%lld divisor=%d", cfg,
                    static_cast<long long>(raw), divisor);

      tc::emit(tc::Run{v.label, name, sl.pct, sl.w, sl.n_windows,
                       csr.num_vertices, csr.num_edges, n_win, cum,
                       std::chrono::duration<double, std::milli>(w1 - w0).count(),
                       std::chrono::duration<double, std::milli>(i1 - i0).count(),
                       std::chrono::duration<double, std::milli>(t1 - t0).count(),
                       triangles, against, csr.num_edges + cum,
                       tc::device_used_bytes() - before_build, note});
    }

    cudaFree(w_d);
  }

  graph_src::destroy(source);
  return 0;
}
