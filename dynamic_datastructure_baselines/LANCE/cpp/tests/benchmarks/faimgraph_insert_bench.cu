/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Insertion cost and footprint growth for faimGraph. See insert_report.h.
 *
 * The batch is handed over the way main.cpp does it, receiveEdgeUpdates then
 * edgeInsertion, except that the EdgeUpdateBatch is filled with our edges
 * rather than produced by generateEdgeUpdates, so every system receives the
 * identical batch.
 *
 * Its arena is sized by estimateStorageRequirements from the base graph, so
 * an insertion either fits in the pages already reserved, in which case the
 * device delta is zero and the cost is hidden in the build, or it does not,
 * in which case faimGraph must grow. Both outcomes are visible in the two
 * memory marks.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/insert_report.h"
#include "utilities/graph_source.h"

#include "benchmarks/faimgraph_compat.h"  // must precede the faimGraph headers

#include "ConfigurationParser.h"
#include "GraphParser.h"
#include "faimGraph.h"

#include <chrono>
#include <cstdint>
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
  // ConfigurationParser's defaults, so this is the shipped configuration.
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
  // VERTEXCENTRICSORTED rather than the STANDARD the shipped
  // configuration.xml asks for, and the reason is measured rather than
  // assumed. STANDARD runs one thread per update and each takes a per-vertex
  // spinlock, so every edge aimed at the same vertex serialises. Instrumented
  // at scale 22 with a 1% batch: 17,926,665,322 failed lock acquisitions for
  // 641,518 updates, against 230,287,140 useful slot comparisons, which is
  // 78 spins for every unit of real work. Contention grows with the square of
  // the batch, so a 10% batch did not finish in 300s and a 40% batch did not
  // finish in 55s, against 2.1s for 1%.
  //
  // The vertex-centric kernels are indexed by vertex, so one thread owns a
  // vertex and all of its updates and no lock exists at all: neither
  // d_edgeInsertionVertexCentric nor d_edgeInsertionVertexCentricSorted
  // mentions locking, atomicExch or atomicCAS. SORTED is the one chosen
  // because the plain VERTEXCENTRIC path additionally calls
  // edgeUpdateDuplicateChecking, a separate presence-probe pass that the
  // other systems in this study do not pay.
  //
  // This is a configuration choice, not a change to faimGraph: all four
  // variants are paths it ships and dispatches on, selectable through
  // <updatevariant> in its own configuration.xml.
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
  auto const batch = graph_src::insert_batch(source, args.pct / 100.0);
  auto const* name = graph_src::label(source);
  insertion::emit_batch("faimGraph", name, args.pct, graph_src::batch_stats(source));

  auto const V = static_cast<vertex_t>(csr.num_vertices);
  auto const E = static_cast<vertex_t>(csr.num_edges);

  // offsets | adjacency | neighbours | block requirements, in one allocation,
  // because CSRData derives the last three by pointer arithmetic and frees
  // the block in its destructor.
  size_t const blob = size_t{V} + 1 + E + V + V + 1;
  // NOTE 2026-10-04: marked before d_blob is allocated, because faimGraph's
  // CSRData frees d_blob inside initializeMemory; marked after it, the freed
  // block was subtracted from faimGraph's own footprint. ORIGINAL position:
  // below the GraphParser, see the NOTE there.
  auto const before_build = insertion::device_used_bytes();
  vertex_t* d_blob  = nullptr;
  cudaMalloc(&d_blob, blob * sizeof(vertex_t));
  cudaMemcpy(d_blob, csr.offsets, (size_t{V} + 1) * sizeof(vertex_t), cudaMemcpyDeviceToDevice);
  cudaMemcpy(d_blob + V + 1, csr.indices, size_t{E} * sizeof(vertex_t), cudaMemcpyDeviceToDevice);
  cudaDeviceSynchronize();

  auto config = make_config(args.device);
  std::unique_ptr<GraphParser> parser(new GraphParser(std::string{"unused"}));

  // NOTE 2026-10-04: moved above the d_blob allocation. ORIGINAL:
  //   auto const before_build = insertion::device_used_bytes();

  using FG = faimGraph<VertexData, VertexUpdate, EdgeData, EdgeDataUpdate>;
  auto const t0 = std::chrono::steady_clock::now();
  std::unique_ptr<FG> fg(new FG(config, parser));
  // GraphParser cannot be told a size, so the counts are set where they are
  // public; see faimgraph_footprint_bench.cu.
  fg->memory_manager->number_vertices = V;
  fg->memory_manager->number_edges    = E;
  // next_free_vertex_index too, and not only for tidiness. It comes from the
  // GraphParser, which is a stub here, so it would otherwise stay 0. The
  // build does not care, because initializeMemory takes the vertex count as
  // an argument, but the insertion does: deviceEdgeInsertion places its
  // staging buffer at d_data + sizeof(VertexData) * next_free_vertex_index,
  // which at 0 is the vertex array itself, and every vertex-indexed kernel
  // is guarded by `if (tid >= next_free_vertex_index) return`.
  fg->memory_manager->next_free_vertex_index = V;
  fg->initializeMemory(d_blob, d_blob + V + 1, static_cast<int>(V));
  cudaDeviceSynchronize();
  auto const t1          = std::chrono::steady_clock::now();
  auto const after_build = insertion::device_used_bytes();
  auto const pages_base  = static_cast<int64_t>(fg->memory_manager->next_free_page);

  // The update array is interleaved (source, destination) per element, while
  // graph_source keeps the two columns separate, so it has to be built rather
  // than copied. Build it on the DEVICE and bring it back in one transfer:
  // the scalar host loop this replaces ran once per edge, which at scale 23
  // and a 20% batch is 25.8M single-element stores on one core, outside the
  // timed region and the reason a sweep took hours.
  // The batch is staged on the DEVICE and left there. It never touches the
  // host: graph_source already holds it in device memory, the interleave runs
  // on the device, and d_edge_update is handed to faimGraph directly so that
  // deviceEdgeInsertion skips its own host-to-device copy. That copy would
  // otherwise fall inside the timed region and count a PCIe transfer as
  // insertion time, which none of the other baselines pay.
  auto updates = std::make_unique<EdgeUpdateBatch<EdgeDataUpdate>>();
  EdgeDataUpdate* d_upd = nullptr;
  cudaMalloc(&d_upd, static_cast<size_t>(batch.num_edges) * sizeof(EdgeDataUpdate));
  interleave_kernel<<<1024, 256>>>(batch.d_srcs, batch.d_dsts, d_upd, batch.num_edges);
  cudaDeviceSynchronize();
  updates->d_edge_update = d_upd;
  // deviceEdgeInsertion reads the size off this vector, so it has to have the
  // right length; it is never read from, and resizing it does not copy.
  updates->edge_update.resize(static_cast<size_t>(batch.num_edges));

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
      auto const win = graph_src::stream_window(source, w);
      auto wupd = std::make_unique<EdgeUpdateBatch<EdgeDataUpdate>>();
      EdgeDataUpdate* w_d = nullptr;
      cudaMalloc(&w_d, static_cast<size_t>(win.num_edges) * sizeof(EdgeDataUpdate));
      interleave_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts, w_d, win.num_edges);
      cudaDeviceSynchronize();
      wupd->d_edge_update = w_d;
      wupd->edge_update.resize(static_cast<size_t>(win.num_edges));

      auto const w0 = std::chrono::steady_clock::now();
      fg->edge_update_manager->receiveEdgeUpdates(std::move(wupd), EdgeUpdateVersion::GENERAL);
      fg->edgeInsertion();
      cudaDeviceSynchronize();
      auto const w1 = std::chrono::steady_clock::now();

      cum += win.num_edges;
      insertion::emit(insertion::Window{
        "faimGraph", name, args.pct, w, nw, args.stream_hot,
        args.stream_order,
        V, E, win.num_edges, cum, -1,
        std::chrono::duration<double, std::milli>(w1 - w0).count(),
        after_build - before_build,
        insertion::device_used_bytes() - before_build, "dynamic"},
        graph_src::window_stats(source, w));
      cudaFree(w_d);
    }
    graph_src::destroy(source);
    return 0;
  }

  auto const t2 = std::chrono::steady_clock::now();
  fg->edge_update_manager->receiveEdgeUpdates(std::move(updates), EdgeUpdateVersion::GENERAL);
  fg->edgeInsertion();
  // faimGraph checks no launch status anywhere on this path, so a kernel that
  // fails to launch leaves the structure untouched and still reports success.
  auto const launch = cudaGetLastError();
  auto const sync   = cudaDeviceSynchronize();
  auto const t3           = std::chrono::steady_clock::now();
  auto const after_insert = insertion::device_used_bytes();

  updateMemoryManagerHost(fg->memory_manager);

  // faimGraph reports no per-batch applied count, so count what is actually
  // resident instead. numberEdgesInMemory walks every vertex's page list and
  // sums the live slots, which is the only way to tell an insertion that
  // stored its edges from one that silently dropped them.
  vertex_t* d_counts = nullptr;
  cudaMalloc(&d_counts, (size_t{V} + 1) * sizeof(vertex_t));
  auto const resident = static_cast<int64_t>(
    fg->memory_manager->numberEdgesInMemory<VertexData>(d_counts, true));
  cudaFree(d_counts);

  char note[256];
  std::snprintf(note, sizeof(note),
                "dynamic; pages %ld -> %ld; launch=%s sync=%s; resident_E=%ld",
                pages_base, static_cast<long>(fg->memory_manager->next_free_page),
                cudaGetErrorName(launch), cudaGetErrorName(sync),
                static_cast<long>(resident));

  insertion::emit({"faimGraph",
                   name,
                   args.pct,
                   csr.num_vertices,
                   csr.num_edges,
                   batch.num_edges,
                   -1,  // faimGraph reports no per-batch applied count
                   std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   std::chrono::duration<double, std::milli>(t3 - t2).count(),
                   after_build - before_build,
                   after_insert - before_build,
                   note});

  graph_src::destroy(source);
  return 0;
}
