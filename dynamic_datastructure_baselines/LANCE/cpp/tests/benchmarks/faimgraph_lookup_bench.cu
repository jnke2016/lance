/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Point lookup through an insertion pipeline, for faimGraph. See
 * lookup_report.h for the protocol and the output contract.
 *
 * FAIMGRAPH IS THE ONE SCANNING BASELINE WITH A REAL QUERY PATH.
 * EdgeQuery.cuh ships d_resolveQueries, one thread per query, which reads the
 * vertex record and walks its page list looking for the destination, writing
 * a bool per query. It is called directly here rather than through
 * EdgeQueryManager::deviceQuery, because that wrapper also generates its own
 * random queries and allocates through the temporary-memory dispenser, and
 * this study needs the query set every other baseline receives.
 *
 * SO THE MECHANISM IS STILL A SCAN, not a probe. The walk is over pages
 * rather than one contiguous run, so a hub costs a pointer-chase per page,
 * and a miss costs the whole list where a hit stops early.
 *
 * index_ms IS THE HOST-SIDE MEMORY MANAGER REFRESH, as in the scan study:
 * updateMemoryManagerHost copies the device-side manager back after an
 * insertion, and the query kernel reads state that refresh updates, so it is
 * charged here rather than left out.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/lookup_report.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include "benchmarks/faimgraph_compat.h"  // must precede the faimGraph headers

#include "EdgeQuery.cuh"
#include "faimGraph.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {

// The query set in faimGraph's own update form, which is what
// d_resolveQueries consumes: source plus a destination in the update payload.
__global__ void interleave_kernel(int32_t const* srcs,
                                  int32_t const* dsts,
                                  EdgeDataUpdate* out,
                                  int64_t n)
{
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    out[i].source           = static_cast<vertex_t>(srcs[i]);
    out[i].update.destination = static_cast<vertex_t>(dsts[i]);
  }
}

std::shared_ptr<Config> make_config(int device_id)
{
  // The same configuration the insertion benchmark uses, including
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
  auto const base  = graph_src::edges(source);
  auto const csr   = graph_src::device_csr(source);
  auto const* name = graph_src::label(source);

  auto const V = static_cast<vertex_t>(csr.num_vertices);
  auto const E = static_cast<vertex_t>(csr.num_edges);

  auto config = make_config(args.device);
  std::unique_ptr<GraphParser> parser(new GraphParser(std::string{"unused"}));

  auto const before_build = lookup::device_used_bytes();

  // ONE CONTIGUOUS ALLOCATION, and this is a requirement rather than a
  // convenience. CSRData's external-allocation constructor derives two more
  // arrays by walking off the end of the adjacency,
  //
  //   d_neighbours         = d_adjacency + number_edges;
  //   d_block_requirements = d_neighbours + number_vertices;
  //
  // and d_calculateMemoryRequirements writes into both (MemoryManager.h:432).
  // Handing it graph_source's two separate allocations would compile and then
  // write 2*V vertex_t past the end of the index array, into whatever RMM put
  // there. Same sizing as faimgraph_scan_bench.cu and the insert bench.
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
  auto const slices  = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);


  // WHAT THE STRUCTURE HAS BEEN THROUGH BEFORE THE PROBE, which is the state
  // a point query runs against and is not a property of the query.
  // --lookup_history slide turns this pipeline into the sliding window of
  // PVLDB 11(1):107-120: every window expires a slice of the base of its own
  // size before admitting its arrivals, so the live edge count is the same at
  // every probe and the only thing that separates the first probe from the
  // last is what the structure has been through. Under the default, insert,
  // nothing is expired and probe cost mixes size with history.
  //
  // IT HAS TO RUN BEFORE query_init, which draws its base hits from the base
  // edges this plan never takes. A base hit is recorded as present at every
  // window, and an expired one would make that answer false. See
  // graph_source.h.
  auto const slide = std::strcmp(args.lookup_history, "slide") == 0;
  if (slide) {
    // THE ARRIVALS CANNOT OUTNUMBER THE BASE. delete_init indexes its expiry
    // permutation modulo the base size, so a stream larger than the graph
    // would expire the same edge twice and the live count would fall instead
    // of holding. --pcts 100 is the largest this protocol admits.
    int64_t plan_E = 0;
    for (auto const& sl : slices) { plan_E += sl.count; }
    if (plan_E > base.num_edges) {
      std::fprintf(stderr,
                   "--lookup_history slide needs the stream to fit in the base: stream has %lld "
                   "edges and the base has %lld; lower --pcts\n",
                   static_cast<long long>(plan_E),
                   static_cast<long long>(base.num_edges));
      graph_src::destroy(source);
      return 1;
    }
    auto const n_plan = graph_src::delete_init(
      source, graph_src::DeleteFrom::base, graph_src::QueryMix::hits, 0, 20261001u);
    if (n_plan < static_cast<int>(slices.size())) {
      std::fprintf(stderr,
                   "the expiry plan covers %d windows and the stream has %zu\n",
                   n_plan,
                   slices.size());
      graph_src::destroy(source);
      return 1;
    }
  }

  auto const mix  = (std::strcmp(args.lookup_mix, "hits") == 0)   ? graph_src::QueryMix::hits
                    : (std::strcmp(args.lookup_mix, "misses") == 0) ? graph_src::QueryMix::misses
                                                                    : graph_src::QueryMix::mixed;
  auto const draw = (std::strcmp(args.lookup_draw, "vertex") == 0)
                      ? graph_src::QueryDraw::vertex_uniform
                      : graph_src::QueryDraw::edge_uniform;
  auto const n_q = graph_src::query_init(
    source, mix, draw, graph_src::parse_query_from(args.lookup_from), args.queries,
    20260929u);
  if (n_q <= 0) {
    std::fprintf(stderr, "no queries generated\n");
    graph_src::destroy(source);
    return 1;
  }
  auto const q       = graph_src::queries(source);

  // Built once, outside the pipeline, as every other baseline's query set is.
  EdgeDataUpdate* d_q = nullptr;
  cudaMalloc(&d_q, static_cast<size_t>(n_q) * sizeof(EdgeDataUpdate));
  interleave_kernel<<<1024, 256>>>(q.d_srcs, q.d_dsts, d_q, n_q);
  cudaDeviceSynchronize();

  bool* d_found = nullptr;
  cudaMalloc(&d_found, static_cast<size_t>(n_q) * sizeof(bool));
  std::vector<uint8_t> h_found(static_cast<size_t>(n_q));
  std::vector<char> raw(static_cast<size_t>(n_q));


  char note[128];
  std::snprintf(note, sizeof(note), "queries=%lld hot=%.2f order=%s", static_cast<long long>(n_q), args.stream_hot, args.stream_order);

  int constexpr BLOCK = 256;
  auto const grid     = static_cast<unsigned>((n_q + BLOCK - 1) / BLOCK);

  int64_t cum = 0;
  // EXPIRATIONS SO FAR, from the plan rather than from each structure's own
  // counter; see the note on live_edges in lookup_report.h.
  int64_t expired = 0;
  for (auto const& sl : slices) {
    auto wupd = std::make_unique<EdgeUpdateBatch<EdgeDataUpdate>>();
    EdgeDataUpdate* w_d = nullptr;
    cudaMalloc(&w_d, static_cast<size_t>(sl.count) * sizeof(EdgeDataUpdate));
    auto const win = graph_src::stream_window(source, sl.w);
    interleave_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts, w_d, sl.count);
    cudaDeviceSynchronize();
    wupd->d_edge_update = w_d;
    wupd->edge_update.resize(static_cast<size_t>(sl.count));

    // EXPIRE FIRST, THEN ADMIT, the order the sliding window states: "we need
    // to update the graph by deleting expired edges and inserting arrived
    // edges". Expiring first also keeps the live count from ever rising above
    // the constant it is meant to hold, so no probe sees a graph larger than
    // the one window 0 saw. The batch is handed over through
    // receiveEdgeUpdates exactly as the admit half hands over its window, so
    // the kernel that runs is the vertex-centric sorted deletion matching the
    // sorted insertion this pipeline uses.
    double delete_ms = -1.0;
    if (slide) {
      auto const del   = graph_src::delete_window(source, sl.w);
      auto const n_del = static_cast<size_t>(del.num_edges);
      if (n_del > 0) {
        auto dupd = std::make_unique<EdgeUpdateBatch<EdgeDataUpdate>>();
        EdgeDataUpdate* d_d = nullptr;
        cudaMalloc(&d_d, n_del * sizeof(EdgeDataUpdate));
        interleave_kernel<<<1024, 256>>>(
          del.d_srcs, del.d_dsts, d_d, static_cast<int64_t>(n_del));
        cudaDeviceSynchronize();
        dupd->d_edge_update = d_d;
        dupd->edge_update.resize(n_del);

        auto const d0 = std::chrono::steady_clock::now();
        fg->edge_update_manager->receiveEdgeUpdates(std::move(dupd), EdgeUpdateVersion::GENERAL);
        fg->edgeDeletion();
        cudaDeviceSynchronize();
        auto const d1 = std::chrono::steady_clock::now();
        delete_ms     = std::chrono::duration<double, std::milli>(d1 - d0).count();

        // OUTSIDE THE TIMER, and required rather than cosmetic: the deletion
        // returns whole empty pages to the queue, and the host side of the
        // memory manager has to be told before the admit half below asks it
        // for a page.
        updateMemoryManagerHost(fg->memory_manager);
        cudaDeviceSynchronize();
      }
      expired += graph_src::delete_expected_removed(source, sl.w);
    }

    auto const w0 = std::chrono::steady_clock::now();
    fg->edge_update_manager->receiveEdgeUpdates(std::move(wupd), EdgeUpdateVersion::GENERAL);
    fg->edgeInsertion();
    cudaDeviceSynchronize();
    auto const w1 = std::chrono::steady_clock::now();
    cum += sl.count;
    auto const insert_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();

    // THE ANSWER AT THIS WINDOW. Half the queries ask about edges this
    // pipeline inserts, and those are a legitimate miss until their own
    // window lands, so the expected answer moves with w instead of being one
    // constant for the whole run. Rebuilt outside both timers.
    auto const* h_want      = graph_src::host_query_expected(source, sl.w);
    auto const expect_found = graph_src::query_expected_count(source, sl.w);

    auto const i0 = std::chrono::steady_clock::now();
    updateMemoryManagerHost(fg->memory_manager);
    cudaDeviceSynchronize();
    auto const i1 = std::chrono::steady_clock::now();
    auto const index_ms = std::chrono::duration<double, std::milli>(i1 - i0).count();

    // The argument forms are deviceQuery's own; see EdgeQuery.cuh:229.
    auto* d_mm  = reinterpret_cast<MemoryManager*>(fg->memory_manager->d_memory);
    auto* d_dat = fg->memory_manager->d_data;
    auto const page_size = fg->memory_manager->page_size;

    // CLEARED BEFORE EVERY LAUNCH, as deviceQuery does at EdgeQuery.cuh:251.
    // d_resolveQueries returns early WITHOUT writing query_results[tid] if
    // the queried vertex is a deletion marker, so a slot left over from the
    // previous window would be read as this window's answer. Nothing here
    // deletes a vertex, but the correctness gate must not depend on that.
    // Outside the timer, as the check itself is.
    cudaMemset(d_found, 0, static_cast<size_t>(n_q) * sizeof(bool));
    cudaDeviceSynchronize();

    // ONE UNTIMED PASS FIRST; see lookup_report.h.
    faimGraphEdgeQueries::d_resolveQueries<VertexData, EdgeData><<<grid, BLOCK>>>(
      d_mm, d_dat, page_size, d_q, static_cast<int>(n_q), d_found);
    cudaDeviceSynchronize();

    cudaMemset(d_found, 0, static_cast<size_t>(n_q) * sizeof(bool));
    cudaDeviceSynchronize();

    auto const t0 = std::chrono::steady_clock::now();
    faimGraphEdgeQueries::d_resolveQueries<VertexData, EdgeData><<<grid, BLOCK>>>(
      d_mm, d_dat, page_size, d_q, static_cast<int>(n_q), d_found);
    cudaDeviceSynchronize();
    auto const t1 = std::chrono::steady_clock::now();

    cudaMemcpy(raw.data(), d_found, static_cast<size_t>(n_q) * sizeof(bool),
               cudaMemcpyDeviceToHost);
    int64_t n_found = 0, wrong = 0;
    for (int64_t i = 0; i < n_q; ++i) {
      auto const got = static_cast<uint8_t>(raw[i] != 0 ? 1 : 0);
      n_found += got;
      wrong += (got != h_want[i]) ? 1 : 0;
    }

    auto row = lookup::Lookup{
      "FAIMGRAPH", name, sl.pct, sl.w, sl.n_windows,
      base.num_vertices, base.num_edges, sl.count, cum,
      insert_ms, index_ms,
      std::chrono::duration<double, std::milli>(t1 - t0).count(),
      n_q, graph_src::query_base_count(source), graph_src::query_batch_count(source),
      n_found, expect_found, wrong,
      lookup::device_used_bytes() - before_build,
      args.lookup_mix, args.lookup_draw, args.lookup_from, "scan", note};
    // SET BY NAME, not by position: see the note at the end of Lookup.
    row.delete_ms  = delete_ms;
    // THE WHOLE SLIDE, which for a two-entry-point API is the sum of its
    // halves. delete_ms is -1 when the window had nothing to expire, so the
    // sum is only taken when there was a delete to add. fused stays 0: see
    // the note at the end of Lookup for which two of the seven are not.
    row.update_ms  = (delete_ms < 0.0) ? insert_ms : (insert_ms + delete_ms);
    row.live_edges = slide ? (base.num_edges + cum - expired) : int64_t{-1};
    row.history    = args.lookup_history;
    lookup::emit(row, graph_src::window_stats(source, sl.w));
  }

  // d_blob is NOT freed here: CSRData took it as its `allocation` and frees
  // the block itself. See MemoryManager.h:432.
  cudaFree(d_found);
  cudaFree(d_q);
  graph_src::destroy(source);
  return 0;
}
