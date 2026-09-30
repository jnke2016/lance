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

  // Built once, outside the pipeline, as every other baseline's query set is.
  EdgeDataUpdate* d_q = nullptr;
  cudaMalloc(&d_q, static_cast<size_t>(n_q) * sizeof(EdgeDataUpdate));
  interleave_kernel<<<1024, 256>>>(q.d_srcs, q.d_dsts, d_q, n_q);
  cudaDeviceSynchronize();

  bool* d_found = nullptr;
  cudaMalloc(&d_found, static_cast<size_t>(n_q) * sizeof(bool));
  std::vector<uint8_t> h_found(static_cast<size_t>(n_q));
  std::vector<char> raw(static_cast<size_t>(n_q));

  int64_t expect_found = 0;
  for (int64_t i = 0; i < n_q; ++i) { expect_found += (h_want[i] != 0) ? 1 : 0; }

  char note[128];
  std::snprintf(note, sizeof(note), "queries=%lld", static_cast<long long>(n_q));

  int constexpr BLOCK = 256;
  auto const grid     = static_cast<unsigned>((n_q + BLOCK - 1) / BLOCK);

  int64_t cum = 0;
  for (auto const& sl : slices) {
    auto wupd = std::make_unique<EdgeUpdateBatch<EdgeDataUpdate>>();
    EdgeDataUpdate* w_d = nullptr;
    cudaMalloc(&w_d, static_cast<size_t>(sl.count) * sizeof(EdgeDataUpdate));
    auto const win = graph_src::stream_window(source, sl.w);
    interleave_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts, w_d, sl.count);
    cudaDeviceSynchronize();
    wupd->d_edge_update = w_d;
    wupd->edge_update.resize(static_cast<size_t>(sl.count));

    auto const w0 = std::chrono::steady_clock::now();
    fg->edge_update_manager->receiveEdgeUpdates(std::move(wupd), EdgeUpdateVersion::GENERAL);
    fg->edgeInsertion();
    cudaDeviceSynchronize();
    auto const w1 = std::chrono::steady_clock::now();
    cum += sl.count;
    auto const insert_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();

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

    lookup::emit(lookup::Lookup{
      "FAIMGRAPH", name, sl.pct, sl.w, sl.n_windows,
      base.num_vertices, base.num_edges, sl.count, cum,
      insert_ms, index_ms,
      std::chrono::duration<double, std::milli>(t1 - t0).count(),
      n_q, n_found, expect_found, wrong,
      lookup::device_used_bytes() - before_build,
      args.lookup_mix, args.lookup_draw, "scan", note});
  }

  // d_blob is NOT freed here: CSRData took it as its `allocation` and frees
  // the block itself. See MemoryManager.h:432.
  cudaFree(d_found);
  cudaFree(d_q);
  graph_src::destroy(source);
  return 0;
}
