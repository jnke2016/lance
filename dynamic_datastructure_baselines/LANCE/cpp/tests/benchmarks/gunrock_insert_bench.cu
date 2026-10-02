/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Insertion cost and footprint growth for Gunrock's dynamic graph. See
 * insert_report.h.
 *
 * Two things carry over from the footprint benchmark and matter here too. It
 * is weighted only, since its unweighted backend is a stub, so it writes a
 * value beside every neighbour. And its per-vertex tables are sized once by
 * InitHashTables from the base degrees, so an inserted batch has no bucket of
 * its own and must come out of the shared slab pool; GUNROCK_LOAD_FACTOR is
 * exposed for the same reason as before.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/insert_report.h"
#include "utilities/graph_source.h"

#include "benchmarks/gunrock_compat.h"  // must precede the gunrock headers

#include <gunrock/graph/dynamic_graph/dynamic_graph.cuh>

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

int64_t live_edges(DynT& dyn, SizeT nodes)
{
  std::vector<SizeT> deg(nodes);
  cudaMemcpy(deg.data(), dyn.dynamicGraph.d_edges_per_node,
             sizeof(SizeT) * nodes, cudaMemcpyDeviceToHost);
  return std::accumulate(deg.begin(), deg.end(), int64_t{0},
                         [](int64_t a, SizeT b) { return a + static_cast<int64_t>(b); });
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
  auto const base  = graph_src::edges(source);
  auto const batch = graph_src::insert_batch(source, args.pct / 100.0);
  auto const* name = graph_src::label(source);
  insertion::emit_batch("Gunrock", name, args.pct, graph_src::batch_stats(source));

  auto const nodes = static_cast<SizeT>(csr.num_vertices);

  // One memcpy, not V+1 scalar stores: SizeT and graph_source's offset type
  // are both 32-bit, so the arrays are layout compatible.
  static_assert(sizeof(SizeT) == sizeof(int32_t), "Gunrock SizeT is not 32-bit");
  std::vector<SizeT> h_offsets(static_cast<size_t>(nodes) + 1);
  std::memcpy(h_offsets.data(), csr.offsets, h_offsets.size() * sizeof(SizeT));

  uint2* d_bp = nullptr;
  ValueT* d_bv = nullptr;
  uint2* d_ip = nullptr;
  ValueT* d_iv = nullptr;
  cudaMalloc(&d_bp, static_cast<size_t>(base.num_edges) * sizeof(uint2));
  cudaMalloc(&d_bv, static_cast<size_t>(base.num_edges) * sizeof(ValueT));
  cudaMalloc(&d_ip, static_cast<size_t>(batch.num_edges) * sizeof(uint2));
  cudaMalloc(&d_iv, static_cast<size_t>(batch.num_edges) * sizeof(ValueT));
  pack_kernel<<<1024, 256>>>(base.d_srcs, base.d_dsts, d_bp, d_bv, base.num_edges);
  pack_kernel<<<1024, 256>>>(batch.d_srcs, batch.d_dsts, d_ip, d_iv, batch.num_edges);
  cudaDeviceSynchronize();

  float load_factor = 0.7f;
  if (auto const* env = std::getenv("GUNROCK_LOAD_FACTOR")) {
    auto const v = std::atof(env);
    if (v > 0.0) { load_factor = static_cast<float>(v); }
  }

  auto const before_build = insertion::device_used_bytes();

  auto const t0 = std::chrono::steady_clock::now();
  DynT dyn;
  dyn.Allocate(nodes);
  dyn.dynamicGraph.InitHashTables(nodes, load_factor, h_offsets.data());
  dyn.is_directed = true;
  dyn.nodes       = nodes;
  dyn.edges       = static_cast<SizeT>(base.num_edges);
  dyn.dynamicGraph.InsertEdgesBatch(d_bp, d_bv, static_cast<SizeT>(base.num_edges), false);
  cudaDeviceSynchronize();
  auto const t1          = std::chrono::steady_clock::now();
  auto const after_build = insertion::device_used_bytes();
  auto const live_base   = live_edges(dyn, nodes);

  char note[160];
  std::snprintf(note, sizeof(note),
                "dynamic; weighted only; load_factor=%.2f", static_cast<double>(load_factor));


  // STREAMING: the batch arrives as N windows rather than in one call, each
  // inserted into the structure the previous windows have already grown.
  // See graph_source.h for the window model and insert_report.h for why the
  // STREAM line is kept separate from INSERT.
  if (args.stream_windows > 0) {
    auto const n = graph_src::stream_init(
      source, args.pct / 100.0, args.stream_windows, args.stream_hot,
      graph_src::parse_stream_order(args.stream_order));
    int64_t cum = 0;
    for (int w = 0; w < n; ++w) {
      auto const win = graph_src::stream_window(source, w);
      uint2*  w_p = nullptr;
      ValueT* w_v = nullptr;
      cudaMalloc(&w_p, static_cast<size_t>(win.num_edges) * sizeof(uint2));
      cudaMalloc(&w_v, static_cast<size_t>(win.num_edges) * sizeof(ValueT));
      pack_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts, w_p, w_v, win.num_edges);
      cudaDeviceSynchronize();
      auto const before = live_edges(dyn, nodes);
      auto const w0 = std::chrono::steady_clock::now();
      dyn.dynamicGraph.InsertEdgesBatch(w_p, w_v, static_cast<SizeT>(win.num_edges), false);
      cudaDeviceSynchronize();
      auto const w1 = std::chrono::steady_clock::now();
      cum += win.num_edges;
      insertion::emit(insertion::Window{
        "Gunrock", name, args.pct, w, n, args.stream_hot,
        args.stream_order,
        csr.num_vertices, base.num_edges, win.num_edges, cum,
        live_edges(dyn, nodes) - before,
        std::chrono::duration<double, std::milli>(w1 - w0).count(),
        after_build - before_build,
        insertion::device_used_bytes() - before_build, note},
        graph_src::window_stats(source, w));
      cudaFree(w_p); cudaFree(w_v);
    }
    graph_src::destroy(source);
    return 0;
  }

  auto const t2 = std::chrono::steady_clock::now();
  dyn.dynamicGraph.InsertEdgesBatch(d_ip, d_iv, static_cast<SizeT>(batch.num_edges), false);
  cudaDeviceSynchronize();
  auto const t3           = std::chrono::steady_clock::now();
  auto const after_insert = insertion::device_used_bytes();

  insertion::emit({"Gunrock",
                   name,
                   args.pct,
                   csr.num_vertices,
                   base.num_edges,
                   batch.num_edges,
                   live_edges(dyn, nodes) - live_base,
                   std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   std::chrono::duration<double, std::milli>(t3 - t2).count(),
                   after_build - before_build,
                   after_insert - before_build,
                   note});

  dyn.Release();
  graph_src::destroy(source);
  return 0;
}
