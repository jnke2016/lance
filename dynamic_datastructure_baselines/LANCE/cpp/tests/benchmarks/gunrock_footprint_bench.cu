/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Resident bytes after build, for Gunrock's dynamic graph. See
 * footprint_report.h.
 *
 * This is the hashing system in the VLDB survey's six, and the reason a bare
 * SlabHash is not benchmarked here: SlabHash is the table, Gunrock is the
 * graph built out of it. Per the survey, "each vertex has an independent hash
 * table to keep its neighbors", and the decisive implementation detail is
 * that the tables SHARE ONE ALLOCATOR (slabhash_graph_base.cuh:67), so the
 * fixed 1 GiB SlabAlloc pool is paid once rather than per vertex.
 *
 * TWO THINGS TO KNOW WHEN READING THE NUMBER.
 *
 * It is weighted and cannot be otherwise. SlabHashGraphSet, the unweighted
 * backend, is a stub: BulkBuildFromCsr returns success without doing anything
 * (slabhash_graph_set.cuh:79-83). So only HAS_EDGE_VALUES works, and Gunrock
 * stores a ValueT next to every neighbour that the other baselines do not.
 * That is a property of the only working configuration, not a choice made
 * here, and it is why its per-edge cost is not directly comparable to the
 * unweighted structures without saying so.
 *
 * Allocate() must be given the vertex count. Its default is 1 << 20 nodes,
 * so the FromCsr path silently reserves context arrays for a million
 * vertices whatever the graph size. The explicit path is used instead, which
 * is also what the shipped driver examples/dynamic_graph/test_dynamic_graph.cu
 * does, and it lets the load factor be stated rather than inherited from
 * BulkBuildFromCsr's hardcoded 0.7.
 *
 *   reserved  the shared SlabAlloc pool, plus one 128 byte base slab per
 *             bucket, plus the per-vertex context and counter arrays. Buckets
 *             per vertex are ceil(degree / (load_factor * 15)), so the slack
 *             is a bucket's worth of empty key slots per vertex plus whatever
 *             the load factor leaves.
 *   used      the live neighbours, read back from d_edges_per_node, times a
 *             key plus a value.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/footprint_report.h"
#include "utilities/graph_source.h"

#include "benchmarks/gunrock_compat.h"  // must precede the gunrock headers

#include <gunrock/graph/dynamic_graph/dynamic_graph.cuh>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace {

using VertexT = uint32_t;
using SizeT   = uint32_t;
using ValueT  = uint32_t;

using DynT = gunrock::graph::Dyn<VertexT,
                                 SizeT,
                                 ValueT,
                                 gunrock::graph::HAS_EDGE_VALUES | gunrock::graph::HAS_DYN>;

// BulkBuildFromCsr hands the insert kernels a uint2 edge list, so that is the
// PairT the lower layer expects.
__global__ void pack_kernel(int32_t const* srcs,
                            int32_t const* dsts,
                            uint2* pairs,
                            ValueT* vals,
                            int64_t n)
{
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    pairs[i] = make_uint2(static_cast<unsigned>(srcs[i]), static_cast<unsigned>(dsts[i]));
    vals[i]  = 1;
  }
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
  auto const csr   = graph_src::host_csr(source);
  auto const in    = graph_src::edges(source);
  auto const* name = graph_src::label(source);

  auto const nodes = static_cast<SizeT>(csr.num_vertices);
  auto const n     = static_cast<size_t>(in.num_edges);

  // InitHashTables sizes each vertex's table from the host row offsets.
  // One memcpy, not V+1 scalar stores: SizeT and graph_source's offset type
  // are both 32-bit, so the arrays are layout compatible.
  static_assert(sizeof(SizeT) == sizeof(int32_t), "Gunrock SizeT is not 32-bit");
  std::vector<SizeT> h_offsets(static_cast<size_t>(nodes) + 1);
  std::memcpy(h_offsets.data(), csr.offsets, h_offsets.size() * sizeof(SizeT));

  uint2* d_pairs  = nullptr;
  ValueT* d_vals  = nullptr;
  cudaMalloc(&d_pairs, n * sizeof(uint2));
  cudaMalloc(&d_vals, n * sizeof(ValueT));
  pack_kernel<<<1024, 256>>>(in.d_srcs, in.d_dsts, d_pairs, d_vals, in.num_edges);
  cudaDeviceSynchronize();

  // BulkBuildFromCsr's own globalLoadFactor. A LOWER value gives each vertex
  // more buckets, so fewer keys collide and fewer overflow slabs are drawn
  // from the one shared 1 GiB SlabAlloc pool, at the cost of 128 bytes of
  // base slab per extra bucket. Exposed because whether that pool is the wall
  // at scale 26 is a question about Gunrock worth answering with a
  // measurement.
  float load_factor = 0.7f;
  if (auto const* env = std::getenv("GUNROCK_LOAD_FACTOR")) {
    auto const v = std::atof(env);
    if (v > 0.0) { load_factor = static_cast<float>(v); }
  }

  auto const before = footprint::device_used_bytes();
  auto const t0     = std::chrono::steady_clock::now();

  DynT dyn;
  dyn.Allocate(nodes);
  dyn.dynamicGraph.InitHashTables(nodes, load_factor, h_offsets.data());
  dyn.is_directed = true;
  dyn.nodes       = nodes;
  dyn.edges       = static_cast<SizeT>(in.num_edges);
  // One call for the whole graph is what Gunrock's own driver does
  // (examples/dynamic_graph/test_dynamic_graph.cu), and is the default here.
  // GUNROCK_INSERT_BATCH splits it, to test whether a single billion-edge
  // batch is what stalls at scale 26: the tables grow out of one shared
  // 1 GiB SlabAlloc pool, so how many of them are growing at once may matter.
  int64_t chunk = in.num_edges;
  if (auto const* env = std::getenv("GUNROCK_INSERT_BATCH")) {
    auto const v = std::atoll(env);
    if (v > 0) { chunk = v; }
  }
  for (int64_t at = 0; at < in.num_edges; at += chunk) {
    auto const n_this = std::min<int64_t>(chunk, in.num_edges - at);
    dyn.dynamicGraph.InsertEdgesBatch(
      d_pairs + at, d_vals + at, static_cast<SizeT>(n_this), false);
  }
  cudaDeviceSynchronize();

  auto const after = footprint::device_used_bytes();
  auto const t1    = std::chrono::steady_clock::now();

  auto const buckets = static_cast<int64_t>(dyn.dynamicGraph.GetSlabsCapacity());
  auto const caps    = static_cast<int64_t>(dyn.dynamicGraph.GetNodesCapacity());

  std::vector<SizeT> h_deg(nodes);
  cudaMemcpy(h_deg.data(),
             dyn.dynamicGraph.d_edges_per_node,
             sizeof(SizeT) * nodes,
             cudaMemcpyDeviceToHost);
  auto const live =
    std::accumulate(h_deg.begin(), h_deg.end(), int64_t{0}, [](int64_t a, SizeT b) {
      return a + static_cast<int64_t>(b);
    });

  int64_t constexpr slab_bytes = 128;   // one 32-lane concurrent_slab
  int64_t constexpr pool_bytes = 1074790400;  // SlabAllocLight<8,32,1>, one instance

  auto const reserved = pool_bytes + slab_bytes * buckets +
                        static_cast<int64_t>(sizeof(SizeT)) * caps +
                        2 * static_cast<int64_t>(sizeof(SizeT)) * buckets;
  auto const used = live * static_cast<int64_t>(sizeof(VertexT) + sizeof(ValueT));

  // The load factor goes in the note because it is not a detail: it decides
  // whether this baseline completes at all above scale 25, and it changes the
  // footprint by 1.35x. A row without it is not interpretable.
  char note[160];
  std::snprintf(note,
                sizeof(note),
                "dynamic; weighted only; load_factor=%.2f; shared 1 GiB slab pool",
                static_cast<double>(load_factor));

  footprint::emit({"Gunrock",
                   name,
                   csr.num_vertices,
                   csr.num_edges,
                   std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   used,
                   reserved,
                   after - before,
                   note});

  dyn.Release();
  graph_src::destroy(source);
  return 0;
}
