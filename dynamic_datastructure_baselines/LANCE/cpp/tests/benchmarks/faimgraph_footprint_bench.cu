/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Resident bytes after build, for faimGraph. See footprint_report.h.
 *
 * faimGraph takes the CSR on the DEVICE, which is the exception among these
 * baselines, so this reads graph_src::device_csr and copies it into the one
 * contiguous blob CSRData expects.
 *
 * TWO THINGS HAVE TO BE WORKED AROUND, NEITHER BY EDITING faimGraph.
 *
 * It has no way to be told a graph's size. MemoryManager's constructor reads
 * the vertex and edge counts out of a GraphParser, and GraphParser only gets
 * them by reading a file; the counts are private with no setter. Writing this
 * graph to disk as Matrix Market just so its own reader can count the lines
 * would be a gigabyte of text and minutes of host parsing, for two integers.
 * The same two integers are public on MemoryManager, so a GraphParser is
 * constructed and left unparsed and the counts are set there instead. Nothing
 * between construction and initializeMemory reads the parser again.
 *
 * CSRData's destructor frees the pointer it was handed, which is deliberate
 * on the path it was written for (reinitializeFaimGraph passes it a scratch
 * export) but means the input blob cannot be graph_src's. It gets its own,
 * laid out the way CSRData slices it: offsets, adjacency, then room for the
 * per-vertex neighbour counts and the block requirements the setup kernels
 * scan over.
 *
 *   reserved  memory_manager->total_memory, the arena. Note this is NOT the
 *             device_mem_size_ from configuration.xml: ESTIMATE_MEMORY makes
 *             estimateStorageRequirements derive it from the graph, which is
 *             the honest number and the reason this baseline is comparable at
 *             all.
 *   used      total_memory - free_memory after the build, faimGraph's own
 *             book-keeping of what it handed out.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/footprint_report.h"
#include "utilities/graph_source.h"

#include "benchmarks/faimgraph_compat.h"  // must precede the faimGraph headers

#include "ConfigurationParser.h"
#include "GraphParser.h"
#include "faimGraph.h"

#include <chrono>
#include <cstdint>
#include <memory>

namespace {

std::shared_ptr<Config> make_config(int device_id)
{
  // The values ConfigurationParser writes when a tag is absent
  // (ConfigurationParser.cpp:103-120), so this is the shipped configuration
  // with nothing invented.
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
  p.update_variant_               = ConfigurationParameters::UpdateVariant::STANDARD;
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

  // Marked before the CSR blob, not after: CSRData's destructor frees it at
  // the end of initializeMemory, so a mark taken after it would report the
  // arena minus the blob.
  auto const before = footprint::device_used_bytes();

  // offsets | adjacency | neighbours | block requirements, in one allocation,
  // because CSRData derives the last three from the first by pointer
  // arithmetic (MemoryManager.h:432-456).
  size_t const blob = size_t{V} + 1 + E + V + V + 1;
  vertex_t* d_blob  = nullptr;
  cudaMalloc(&d_blob, blob * sizeof(vertex_t));
  cudaMemcpy(d_blob, csr.offsets, (size_t{V} + 1) * sizeof(vertex_t), cudaMemcpyDeviceToDevice);
  cudaMemcpy(
    d_blob + V + 1, csr.indices, size_t{E} * sizeof(vertex_t), cudaMemcpyDeviceToDevice);
  cudaDeviceSynchronize();

  auto config = make_config(args.device);
  std::unique_ptr<GraphParser> parser(new GraphParser(std::string{"unused"}));

  auto const t0 = std::chrono::steady_clock::now();

  using FG = faimGraph<VertexData, VertexUpdate, EdgeData, EdgeDataUpdate>;
  std::unique_ptr<FG> fg(new FG(config, parser));
  fg->memory_manager->number_vertices = V;
  fg->memory_manager->number_edges    = E;

  fg->initializeMemory(d_blob, d_blob + V + 1, static_cast<int>(V));
  cudaDeviceSynchronize();

  auto const after = footprint::device_used_bytes();
  auto const t1    = std::chrono::steady_clock::now();

  // `used` is the pages actually handed out plus the vertex records, NOT
  // total_memory - free_memory. free_memory is initialized from
  // device_mem_size_ and estimateStorageRequirements then overwrites only
  // total_memory, so the difference is against the configured 8 GiB rather
  // than against the arena and comes out negative.
  auto const total = static_cast<int64_t>(fg->memory_manager->total_memory);
  auto const used  = static_cast<int64_t>(fg->memory_manager->next_free_page) *
                      fg->memory_manager->page_size +
                    static_cast<int64_t>(sizeof(VertexData)) * V;

  footprint::emit({"faimGraph",
                   name,
                   csr.num_vertices,
                   csr.num_edges,
                   std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   used,
                   total,
                   after - before,
                   "dynamic"});

  graph_src::destroy(source);
  return 0;
}
