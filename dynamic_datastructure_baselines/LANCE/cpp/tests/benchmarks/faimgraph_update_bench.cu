/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * A SLIDING WINDOW OVER A GRAPH STREAM, for faimGraph, which is PVLDB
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
 * FAIMGRAPH'S OWN DELETE, AND IT IS A BATCH. faimGraph.h:47 declares
 * `edgeDeletion()`, which forwards to
 * EdgeUpdateManager::deviceEdgeDeletion (EdgeDeletion.cuh:721). The batch is
 * handed over through receiveEdgeUpdates, exactly as the insertion half hands
 * over its window, and the update_variant_ is VERTEXCENTRICSORTED, so the
 * kernel that runs is d_edgeDeletionVertexCentricSorted, the match for the
 * sorted insertion this pipeline uses.
 *
 * IT REPORTS NO COUNT, SO ITS OWN DEGREE FIELD IS READ INSTEAD. The kernel
 * ends in `vertices[tid].neighbours -= actual_updates`
 * (EdgeDeletion.cuh:317), where actual_updates is incremented once per
 * adjacency entry that matched an update. Summing that field before and after
 * is faimGraph's own count of what it removed, screened against its own
 * adjacency.
 *
 * FAIMGRAPH IS THE ONE BASELINE THAT RETURNS PAGES. The same kernel walks to
 * the end of the compacted list and enqueues every whole page that is now
 * empty back into d_page_queue (EdgeDeletion.cuh:303-314), lowering
 * vertices[tid].capacity as it goes. So its freed capacity is pages rather
 * than slots, and that is what freed_GiB reports here.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/update_report.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include "benchmarks/faimgraph_compat.h"  // must precede the faimGraph headers

#include "EdgeQuery.cuh"
#include "faimGraph.h"

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

// faimGraph's own per-vertex degree and capacity, gathered so the host can
// reduce them. VertexData is laid out in the same device memory the kernels
// read, so this is the structure's own accounting rather than a shadow copy.
__global__ void gather_vertex_state(memory_t* memory,
                                    int n_vertices,
                                    uint64_t* d_neighbours,
                                    uint64_t* d_capacity)
{
  auto const tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_vertices) { return; }
  auto* vertices = reinterpret_cast<VertexData*>(memory);
  d_neighbours[tid] =
    (vertices[tid].host_identifier == DELETIONMARKER)
      ? uint64_t{0}
      : static_cast<uint64_t>(vertices[tid].neighbours);
  d_capacity[tid] = (vertices[tid].host_identifier == DELETIONMARKER)
                      ? uint64_t{0}
                      : static_cast<uint64_t>(vertices[tid].capacity);
}

std::shared_ptr<Config> make_config(int device_id)
{
  // The same configuration the insertion and lookup benchmarks use.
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
  auto const base  = graph_src::edges(source);
  auto const csr   = graph_src::device_csr(source);
  auto const* name = graph_src::label(source);

  auto const V = static_cast<vertex_t>(csr.num_vertices);
  auto const E = static_cast<vertex_t>(csr.num_edges);

  auto config = make_config(args.device);
  std::unique_ptr<GraphParser> parser(new GraphParser(std::string{"unused"}));

  auto const before_build = update::device_used_bytes();

  // ONE CONTIGUOUS ALLOCATION; see faimgraph_lookup_bench.cu for why this is
  // a requirement rather than a convenience.
  size_t const blob = size_t{V} + 1 + E + V + V + 1;
  vertex_t* d_blob  = nullptr;
  cudaMalloc(&d_blob, blob * sizeof(vertex_t));
  cudaMemcpy(d_blob, csr.offsets, (size_t{V} + 1) * sizeof(vertex_t), cudaMemcpyDeviceToDevice);
  cudaMemcpy(d_blob + V + 1, csr.indices, size_t{E} * sizeof(vertex_t), cudaMemcpyDeviceToDevice);
  cudaDeviceSynchronize();

  using FG = faimGraph<VertexData, VertexUpdate, EdgeData, EdgeDataUpdate>;
  std::unique_ptr<FG> fg(new FG(config, parser));
  fg->memory_manager->number_vertices        = V;
  fg->memory_manager->number_edges           = E;
  fg->memory_manager->next_free_vertex_index = V;
  fg->initializeMemory(d_blob, d_blob + V + 1, static_cast<int>(V));
  cudaDeviceSynchronize();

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

  uint64_t* d_nb = nullptr;
  uint64_t* d_cp = nullptr;
  cudaMalloc(&d_nb, static_cast<size_t>(V) * sizeof(uint64_t));
  cudaMalloc(&d_cp, static_cast<size_t>(V) * sizeof(uint64_t));
  auto const vertex_state = [&](int64_t* live, int64_t* capacity) {
    int constexpr B = 256;
    gather_vertex_state<<<(V + B - 1) / B, B>>>(
      fg->memory_manager->d_data, static_cast<int>(V), d_nb, d_cp);
    cudaDeviceSynchronize();
    *live = static_cast<int64_t>(thrust::reduce(
      thrust::device, thrust::device_pointer_cast(d_nb), thrust::device_pointer_cast(d_nb) + V,
      uint64_t{0}));
    *capacity = static_cast<int64_t>(thrust::reduce(
      thrust::device, thrust::device_pointer_cast(d_cp), thrust::device_pointer_cast(d_cp) + V,
      uint64_t{0}));
  };

  int64_t max_del = 0;
  for (int w = 0; w < n_pipeline; ++w) {
    max_del = std::max<int64_t>(max_del, graph_src::delete_window(source, w).num_edges);
  }
  auto const check_n = static_cast<size_t>(max_del > 0 ? max_del : 1);
  EdgeDataUpdate* d_check = nullptr;
  bool* d_found           = nullptr;
  cudaMalloc(&d_check, check_n * sizeof(EdgeDataUpdate));
  cudaMalloc(&d_found, check_n * sizeof(bool));
  std::vector<char> raw(check_n);

  char note[192];
  std::snprintf(note, sizeof(note),
                "hot=%.2f order=%s faimgraph_edgeDeletion vertexcentricsorted reuse=pages",
                args.stream_hot, args.stream_order);

  int constexpr BLOCK = 256;
  auto const n_stream = static_cast<int>(slices.size());
  auto const pct      = slices.front().pct;

  for (int w = 0; w < n_pipeline; ++w) {
    // EXPIRE FIRST, THEN ADMIT, which is the order the paper states: "we need
    // to update the graph by deleting expired edges and inserting arrived
    // edges". It also keeps the live count from ever exceeding the window
    // size, so the footprint of a slide is the footprint of the window.
    auto const del   = graph_src::delete_window(source, w);
    auto const n_del = static_cast<size_t>(del.num_edges);

    double delete_ms          = 0.0;
    double freed_gib          = 0.0;
    int64_t removed           = 0;
    int64_t still_present     = 0;
    auto const expect_removed = graph_src::delete_expected_removed(source, w);

    int64_t live = 0, capacity = 0;
    vertex_state(&live, &capacity);

    if (n_del > 0) {
      auto dupd = std::make_unique<EdgeUpdateBatch<EdgeDataUpdate>>();
      EdgeDataUpdate* d_d = nullptr;
      cudaMalloc(&d_d, n_del * sizeof(EdgeDataUpdate));
      interleave_kernel<<<1024, 256>>>(
        del.d_srcs, del.d_dsts, d_d, static_cast<int64_t>(n_del));
      cudaDeviceSynchronize();
      dupd->d_edge_update = d_d;
      dupd->edge_update.resize(n_del);

      auto const before_live     = live;
      auto const before_capacity = capacity;

      auto const d0 = std::chrono::steady_clock::now();
      fg->edge_update_manager->receiveEdgeUpdates(std::move(dupd), EdgeUpdateVersion::GENERAL);
      fg->edgeDeletion();
      cudaDeviceSynchronize();
      auto const d1 = std::chrono::steady_clock::now();
      delete_ms     = std::chrono::duration<double, std::milli>(d1 - d0).count();

      updateMemoryManagerHost(fg->memory_manager);
      cudaDeviceSynchronize();
      vertex_state(&live, &capacity);
      removed = before_live - live;
      // PAGES, NOT SLOTS. The capacity field falls only when a whole page
      // goes back on the queue, so this is what faimGraph actually released.
      freed_gib = static_cast<double>((before_capacity - capacity) *
                                      static_cast<int64_t>(sizeof(vertex_t))) /
                  static_cast<double>(int64_t{1} << 30);

      // OUTSIDE THE TIMER. faimGraph's own query kernel over the window, and
      // none of the edges may be found. Cleared first, since
      // d_resolveQueries returns early without writing on a deleted vertex.
      interleave_kernel<<<1024, 256>>>(
        del.d_srcs, del.d_dsts, d_check, static_cast<int64_t>(n_del));
      cudaMemset(d_found, 0, n_del * sizeof(bool));
      cudaDeviceSynchronize();
      auto const grid = static_cast<unsigned>((n_del + BLOCK - 1) / BLOCK);
      faimGraphEdgeQueries::d_resolveQueries<VertexData, EdgeData><<<grid, BLOCK>>>(
        reinterpret_cast<MemoryManager*>(fg->memory_manager->d_memory),
        fg->memory_manager->d_data,
        fg->memory_manager->page_size,
        d_check,
        static_cast<int>(n_del),
        d_found);
      cudaDeviceSynchronize();
      cudaMemcpy(raw.data(), d_found, n_del * sizeof(bool), cudaMemcpyDeviceToHost);
      for (size_t i = 0; i < n_del; ++i) { still_present += (raw[i] != 0) ? 1 : 0; }
    }

    // THE ADMIT HALF, on its own clock. The slot the expiry just freed is the
    // slot this window would like to use, so whether the two halves cost what
    // they cost in isolation is exactly the question.
    double insert_ms     = 0.0;
    double index_ms      = 0.0;
    int64_t insert_edges = 0;
    if (w < n_stream) {
      auto const win = graph_src::stream_window(source, w);
      auto wupd      = std::make_unique<EdgeUpdateBatch<EdgeDataUpdate>>();
      EdgeDataUpdate* w_d = nullptr;
      cudaMalloc(&w_d, static_cast<size_t>(win.num_edges) * sizeof(EdgeDataUpdate));
      interleave_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts, w_d, win.num_edges);
      cudaDeviceSynchronize();
      wupd->d_edge_update = w_d;
      wupd->edge_update.resize(static_cast<size_t>(win.num_edges));

      auto const i0 = std::chrono::steady_clock::now();
      fg->edge_update_manager->receiveEdgeUpdates(std::move(wupd), EdgeUpdateVersion::GENERAL);
      fg->edgeInsertion();
      cudaDeviceSynchronize();
      auto const i1 = std::chrono::steady_clock::now();
      insert_ms     = std::chrono::duration<double, std::milli>(i1 - i0).count();
      insert_edges  = win.num_edges;

      auto const x0 = std::chrono::steady_clock::now();
      updateMemoryManagerHost(fg->memory_manager);
      cudaDeviceSynchronize();
      auto const x1 = std::chrono::steady_clock::now();
      index_ms      = std::chrono::duration<double, std::milli>(x1 - x0).count();
    }

    // THE LIVE COUNT AFTER BOTH HALVES, not after the expiry alone: the
    // degree sum is read again here because the admit half has landed since
    // the last read and the index step above has just refreshed the host
    // side of the memory manager.
    vertex_state(&live, &capacity);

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

    update::emit(update::Update{.baseline       = "FAIMGRAPH",
                                .graph          = name,
                                .pct            = pct,
                                .w              = w,
                                .n_windows      = n_pipeline,
                                .num_vertices   = base.num_vertices,
                                .base_edges     = base.num_edges,
                                .insert_edges   = insert_edges,
                                .delete_edges   = static_cast<int64_t>(n_del),
                                .live_edges     = live,
                                .update_ms      = update_ms,
                                .insert_ms      = insert_ms_out,
                                .index_ms       = index_ms,
                                .delete_ms      = delete_ms_out,
                                .removed        = removed,
                                .expect_removed = expect_removed,
                                .wrong          = wrong,
                                .freed_GiB      = freed_gib,
                                .total_bytes    = update::device_used_bytes() - before_build,
                                .fused          = fused,
                                .mechanism      = "scan",
                                .note           = note},
                 graph_src::window_stats(source, w));
  }

  // d_blob is NOT freed here: CSRData took it as its `allocation`.
  cudaFree(d_nb);
  cudaFree(d_cp);
  cudaFree(d_check);
  cudaFree(d_found);
  graph_src::destroy(source);
  return 0;
}
