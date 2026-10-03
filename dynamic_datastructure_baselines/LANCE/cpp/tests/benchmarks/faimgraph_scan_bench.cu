/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Neighborhood scan through an insertion pipeline, for faimGraph. See
 * scan_report.h for the protocol and the output contract.
 *
 * ITS ENUMERATION IS d_faimGraphToCSR, ONE KERNEL, AND THAT IS WHAT IS TIMED.
 * The obvious entry point, verifyGraphStructure, is a wrapper around that
 * kernel that also copies the offsets to the host, mallocs a host buffer for
 * the whole adjacency, and copies EVERY EDGE back over PCIe
 * (faimGraph.cuh:840). Timing the wrapper measured a device-to-host transfer
 * of the entire graph, not a traversal, and it is why faimGraph read 1,313 to
 * 3,672 ms per scan against LANCE's 6 to 19. The kernel is launched directly
 * here instead, exactly as the wrapper launches it.
 *
 * faimGraph ships no load-balancing pass, so a vertex is owned by one thread
 * however long its page chain is. `index_ms` is the degree pass and the
 * offsets that the kernel needs before it can write anything.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/scan_report.h"
#include "benchmarks/scan_sample.h"
#include "benchmarks/scan_stages.h"
#include "benchmarks/scan_verify.h"
#include "utilities/graph_source.h"

#include "benchmarks/faimgraph_compat.h"  // must precede the faimGraph headers

#include "ConfigurationParser.h"
#include "GraphParser.h"
#include "faimGraph.h"

// The kernel this file times lives in faimGraph.cuh, but that header also
// defines non-template kernels that Instantiations.cu.o already carries, so
// including it here would duplicate them at link time. Declaring it instead;
// Instantiations.cu explicitly instantiates it for <VertexData, EdgeData>.
namespace faimGraphGeneral {
template <typename VertexDataType, typename EdgeDataType>
__global__ void d_faimGraphToCSR(MemoryManager* memory_manager,
                                 memory_t* memory,
                                 vertex_t* adjacency,
                                 vertex_t* offset,
                                 int page_size,
                                 bool store,
                                 const vertex_t* vertex_list,
                                 int vertex_list_size,
                                 unsigned long long* walk_sink);
}  // namespace faimGraphGeneral

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

// HOW MANY NEIGHBOURS A SAMPLED WALK READ. d_faimGraphToCSR bounds each
// vertex's page chase by `number_neighbours` out of the vertex record, which
// is the same quantity the offsets were prefix-summed from, so the span of a
// vertex in `offset` IS the number of destinations its thread visited. There
// is no counter to read instead: the kernel's only output is the adjacency it
// writes, and a mixed batch runs it with `store` false.
__global__ void sampled_span_kernel(vertex_t const* offset,
                                    int32_t const* sample,
                                    int64_t n,
                                    unsigned long long* out)
{
  unsigned long long acc = 0;
  auto const step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    auto const v = sample[i];
    acc += static_cast<unsigned long long>(offset[v + 1] - offset[v]);
  }
  atomicAdd(out, acc);
}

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
  auto const csr   = graph_src::device_csr(source);
  auto const* name = graph_src::label(source);

  auto const V = static_cast<vertex_t>(csr.num_vertices);
  auto const E = static_cast<vertex_t>(csr.num_edges);

  // One allocation holding offsets, adjacency and the two derived arrays, as
  // in faimgraph_insert_bench.cu, because CSRData frees the block itself.
  size_t const blob = size_t{V} + 1 + E + V + V + 1;
  vertex_t* d_blob  = nullptr;
  cudaMalloc(&d_blob, blob * sizeof(vertex_t));
  cudaMemcpy(d_blob, csr.offsets, (size_t{V} + 1) * sizeof(vertex_t), cudaMemcpyDeviceToDevice);
  cudaMemcpy(d_blob + V + 1, csr.indices, size_t{E} * sizeof(vertex_t), cudaMemcpyDeviceToDevice);
  cudaDeviceSynchronize();

  auto config = make_config(args.device);
  std::unique_ptr<GraphParser> parser(new GraphParser(std::string{"unused"}));

  auto const before_build = scanning::device_used_bytes();

  using FG = faimGraph<VertexData, VertexUpdate, EdgeData, EdgeDataUpdate>;
  std::unique_ptr<FG> fg(new FG(config, parser));
  fg->memory_manager->number_vertices        = V;
  fg->memory_manager->number_edges           = E;
  fg->memory_manager->next_free_vertex_index = V;
  fg->initializeMemory(d_blob, d_blob + V + 1, static_cast<int>(V));
  cudaDeviceSynchronize();

  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  // The kernel's output and its offsets, allocated once. Sized to the base
  // plus every window, so no reallocation can land inside a measurement.
  int64_t total_window = 0;
  for (auto const& sl : slices) { total_window += sl.count; }

  // Every edge handed to the structure, so the scan can be checked against the
  // input and not only against the memory manager's own tally. The base is a
  // device CSR here, so its pairs come from the same offsets-plus-indices
  // shape the scan output has. Only under --verify.
  thrust::device_vector<uint64_t> given;
  if (args.verify) {
    given = scanning::csr_pairs(thrust::device_pointer_cast(csr.offsets),
                                static_cast<size_t>(V) + 1,
                                thrust::device_pointer_cast(csr.indices),
                                static_cast<size_t>(E));
  }

  // THE QUERY HALF OF THE BATCH, off unless --scan_ratio asks for it; see
  // scan_sample.h. The base is a device CSR here, so the degrees come from
  // its offsets rather than from a histogram over the edge list.
  scanning::reject_verify_with_sampling(args.verify, args.scan_ratio);
  scanning::Sampler sampler(args.scan_ratio, static_cast<uint64_t>(args.scan_seed),
                            static_cast<int64_t>(V));
  scanning::DegreeTable degs;
  unsigned long long* d_span = nullptr;
  if (sampler.on()) {
    degs.init(static_cast<int64_t>(V));
    degs.seed_from_offsets(csr.offsets);
    cudaMalloc(&d_span, sizeof(unsigned long long));
  }

  vertex_t* d_mem_req   = nullptr;
  vertex_t* d_offset    = nullptr;
  vertex_t* d_adjacency = nullptr;
  cudaMalloc(&d_mem_req, (size_t{V} + 1) * sizeof(vertex_t));
  cudaMalloc(&d_offset, (size_t{V} + 1) * sizeof(vertex_t));
  cudaMalloc(&d_adjacency,
             (static_cast<size_t>(E) + static_cast<size_t>(total_window)) * sizeof(vertex_t));
  // One sink cell per thread the walk launches, so a store-off walk keeps its
  // reads live (see d_faimGraphToCSR's walk_sink). The grid is at most
  // (V / block) + 1 blocks, so V + block cells covers every thread index.
  unsigned long long* d_walk_sink = nullptr;
  cudaMalloc(&d_walk_sink,
             (static_cast<size_t>(V) + KERNEL_LAUNCH_BLOCK_SIZE) * sizeof(unsigned long long));
  cudaDeviceSynchronize();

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

    // INDEX. faimGraph has no balancer, but the page walk reads state the
    // memory manager has to refresh on the host after an insertion, so that
    // refresh is timed here rather than left out, matching how LANCE and
    // Hornet charge their prepasses.
    // INDEX. The host-side memory manager refresh, plus the degree pass and
    // the offsets d_faimGraphToCSR needs before it can place anything. This
    // is the prologue verifyGraphStructure runs before its one kernel.
    auto const i0 = std::chrono::steady_clock::now();
    updateMemoryManagerHost(fg->memory_manager);
    auto const n_v = fg->memory_manager->next_free_vertex_index;
    auto const scanned =
      static_cast<int64_t>(fg->memory_manager->numberEdgesInMemory<VertexData>(d_mem_req, true));
    cudaMemcpy(d_offset, d_mem_req, sizeof(vertex_t) * (static_cast<size_t>(n_v) + 1),
               cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
    auto const i1 = std::chrono::steady_clock::now();

    // The page walk itself, launched the way the wrapper launches it, writing
    // into a device buffer allocated once outside this loop. No host transfer
    // is involved. Run twice, differing only in whether the neighbours are
    // written, so the walk and the materialisation are separable.
    // In a mixed batch the page walk covers the drawn sample instead of every
    // vertex, and the materialising pass does not run at all; see
    // scan_report.h for why that mode reports no scan_ms.
    int64_t k            = 0;
    int32_t const* d_smp = nullptr;
    if (sampler.on()) {
      degs.add(win.d_srcs, n_win);
      d_smp = sampler.draw(scanning::scan_ops(n_win, args.scan_ratio), sl.w, &k);
    }
    auto const n_walk = sampler.on() ? static_cast<vertex_t>(k) : n_v;
    auto const grid   = (n_walk / KERNEL_LAUNCH_BLOCK_SIZE) + 1;
    auto const walk   = [&](bool store) {
      faimGraphGeneral::d_faimGraphToCSR<VertexData, EdgeData>
        <<<grid, KERNEL_LAUNCH_BLOCK_SIZE>>>((MemoryManager*)fg->memory_manager->d_memory,
                                             fg->memory_manager->d_data,
                                             d_adjacency,
                                             d_offset,
                                             fg->memory_manager->page_size,
                                             store,
                                             // faimGraph's vertex_t is uint32_t and the sampler
                                             // hands out int32_t, as the other six benches want.
                                             // Every id is a vertex index, so it is non-negative
                                             // and the bit pattern is the same either way.
                                             reinterpret_cast<vertex_t const*>(d_smp),
                                             static_cast<int>(k),
                                             // Only the store-off walk needs the sink to stay live;
                                             // the materialising pass is kept alive by its writes.
                                             store ? nullptr : d_walk_sink);
      cudaDeviceSynchronize();
    };
    walk(false);

    auto const k0 = std::chrono::steady_clock::now();
    walk(false);
    auto const k1 = std::chrono::steady_clock::now();

    double mat_ms = -1.0;
    if (!sampler.on()) {
      auto const s0 = std::chrono::steady_clock::now();
      walk(true);
      auto const s1 = std::chrono::steady_clock::now();
      mat_ms        = std::chrono::duration<double, std::milli>(s1 - s0).count();
    }

    auto sampled_scanned = int64_t{0};
    if (sampler.on() && k > 0) {
      cudaMemset(d_span, 0, sizeof(unsigned long long));
      sampled_span_kernel<<<4096, 256>>>(d_offset, d_smp, k, d_span);
      unsigned long long h_span = 0;
      cudaMemcpy(&h_span, d_span, sizeof(h_span), cudaMemcpyDeviceToHost);
      sampled_scanned = static_cast<int64_t>(h_span);
    }

    // Untimed. The kernel filled d_adjacency at the offsets in d_offset, so
    // the owning vertex of each key comes from a search over those offsets.
    int verified = -1;
    if (args.verify) {
      auto got = scanning::csr_pairs(thrust::device_pointer_cast(d_offset),
                                     static_cast<size_t>(n_v) + 1,
                                     thrust::device_pointer_cast(d_adjacency),
                                     static_cast<size_t>(scanned));
      verified = scanning::equal_multiset(given, got);
    }

    scanning::emit(scanning::Scan{
      "faimGraph", name, sl.pct, sl.w, sl.n_windows,
      static_cast<int64_t>(V), static_cast<int64_t>(E), n_win, cum,
      std::chrono::duration<double, std::milli>(w1 - w0).count(),
      std::chrono::duration<double, std::milli>(i1 - i0).count(),
      mat_ms,
      sampler.on() ? sampled_scanned : scanned,
      sampler.on() ? degs.sum_over(d_smp, k) : static_cast<int64_t>(E) + cum,
      scanning::device_used_bytes() - before_build, verified, "dynamic; no balancer",
      std::chrono::duration<double, std::milli>(k1 - k0).count(),
      args.scan_ratio, sampler.on() ? k : int64_t{-1}});

    cudaFree(w_d);
  }

  cudaFree(d_mem_req); cudaFree(d_offset); cudaFree(d_adjacency); cudaFree(d_walk_sink);
  if (d_span != nullptr) { cudaFree(d_span); }

  graph_src::destroy(source);
  return 0;
}
