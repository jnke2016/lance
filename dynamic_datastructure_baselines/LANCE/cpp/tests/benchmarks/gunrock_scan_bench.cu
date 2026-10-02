/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Neighborhood scan through an insertion pipeline, for Gunrock's dynamic
 * graph. See scan_report.h for the protocol and the output contract.
 *
 * ITS OWN ENUMERATION PATH IS ToCsr, which walks the per-vertex hash tables
 * and their overflow slabs and writes the neighbors out, so that is what is
 * timed rather than a traversal written here. The balancing happens inside
 * those kernels, so `index_ms` is 0 and the whole cost lands in `scan_ms`.
 *
 * Weighted only, as in the other Gunrock benchmarks, since its unweighted
 * backend is a stub.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/scan_report.h"
#include "benchmarks/scan_sample.h"
#include "benchmarks/scan_stages.h"
#include "benchmarks/scan_verify.h"
#include "utilities/graph_source.h"

#include "benchmarks/gunrock_compat.h"  // must precede the gunrock headers

// graph_iterator.cuh declares the primary ParallelIterator template and must
// precede the dynamic graph's partial specialisation of it.
#include <gunrock/graph/graph_iterator.cuh>

#include <gunrock/graph/dynamic_graph/dynamic_graph.cuh>
#include <gunrock/graph/dynamic_graph/dynamic_graph_parallel_iterator.cuh>
#include <gunrock/util/type_limits.cuh>

#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

// GUNROCK'S OWN TRAVERSAL, which is ParallelIterator and not ToCsr. Every
// Gunrock algorithm that walks neighbours reaches them through
// graph::ParallelIterator: oprtr/simple_advance/kernel.cuh declares
// `using EdgeItT = graph::ParallelIterator<VertexT, SizeT, ValueT, graph.FLAG>`
// and the dynamic graph specialises it as SlabHashGraphParallelIterator.
// ToCsr converts the whole structure into CSR arrays, keys and values both,
// which is a materialisation rather than a traversal — the analogue of asking
// Hornet to rebuild a CSR instead of calling forAllEdges. So the walk uses the
// iterator and ToCsr is kept as Gunrock's materialising sink.
//
// The loop shape is the advance kernel's, deliberately: one warp per vertex,
// `size()` slots taken 32 at a time, and `neighbor()` returning InvalidValue
// for the empty ones. `size()` reports slab CAPACITY rather than the live
// degree, and it is always a multiple of kKeysPerSlab = 32, so every lane
// participates in every iteration and the warp-wide shuffle inside readSlab
// is never called under divergence.
using EdgeItT = gunrock::graph::ParallelIterator<VertexT, SizeT, ValueT, DynT::FLAG>;

//
// @p list, when it is not null, names the vertices to visit and @p nodes is
// how many of them there are, which is the query half of a mixed batch. Null
// keeps the whole-graph walk, where the warp index IS the vertex.
__global__ void walk_kernel(DynT graph,
                            SizeT nodes,
                            unsigned long long* n_out,
                            unsigned long long* sum_out,
                            int32_t const* list = nullptr)
{
  auto constexpr kInvalid = gunrock::util::PreDefinedValues<VertexT>::InvalidValue;
  auto const lane         = threadIdx.x & 0x1F;
  auto const warps        = static_cast<size_t>(gridDim.x) * (blockDim.x / 32);
  auto warp = (threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x) / 32;

  unsigned long long n = 0, s = 0;
  for (; warp < nodes; warp += warps) {
    auto const v = (list == nullptr) ? static_cast<VertexT>(warp)
                                     : static_cast<VertexT>(list[warp]);
    EdgeItT it(v, &graph);
    auto const cap = it.size();
    for (SizeT i = 0; i < cap; i += 32) {
      auto const off = i + lane;
      auto const nb  = (off < cap) ? it.neighbor(off) : kInvalid;
      if (nb != kInvalid) {
        ++n;
        s += static_cast<unsigned long long>(static_cast<uint32_t>(nb));
      }
    }
  }

  atomicAdd(n_out, n);
  atomicAdd(sum_out, s);
}

// ToCsr has to be told how many edges the structure holds. Reduced on the
// DEVICE: the host form copied the whole per-vertex degree array over PCIe as
// pageable memory and summed it single-threaded, which cost 75 to 130 ms per
// window at scale 25 against a 20 ms scan.
int64_t live_edges(DynT& dyn, SizeT nodes)
{
  thrust::device_ptr<SizeT> deg(dyn.dynamicGraph.d_edges_per_node);
  return thrust::reduce(thrust::device, deg, deg + nodes, int64_t{0},
                        thrust::plus<int64_t>{});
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
  auto const* name = graph_src::label(source);

  auto const nodes = static_cast<SizeT>(csr.num_vertices);
  std::vector<SizeT> h_offsets(static_cast<size_t>(nodes) + 1);
  std::memcpy(h_offsets.data(), csr.offsets, h_offsets.size() * sizeof(SizeT));

  uint2* d_bp  = nullptr;
  ValueT* d_bv = nullptr;
  cudaMalloc(&d_bp, static_cast<size_t>(base.num_edges) * sizeof(uint2));
  cudaMalloc(&d_bv, static_cast<size_t>(base.num_edges) * sizeof(ValueT));
  pack_kernel<<<1024, 256>>>(base.d_srcs, base.d_dsts, d_bp, d_bv, base.num_edges);
  cudaDeviceSynchronize();

  float load_factor = 0.7f;
  if (auto const* env = std::getenv("GUNROCK_LOAD_FACTOR")) {
    auto const v = std::atof(env);
    if (v > 0.0) { load_factor = static_cast<float>(v); }
  }

  auto const before_build = scanning::device_used_bytes();

  DynT dyn;
  dyn.Allocate(nodes);
  dyn.dynamicGraph.InitHashTables(nodes, load_factor, h_offsets.data());
  dyn.is_directed = true;
  dyn.nodes       = nodes;
  dyn.edges       = static_cast<SizeT>(base.num_edges);
  dyn.dynamicGraph.InsertEdgesBatch(d_bp, d_bv, static_cast<SizeT>(base.num_edges), false);
  cudaDeviceSynchronize();

  char note[160];
  std::snprintf(note, sizeof(note),
                "dynamic; weighted only; load_factor=%.2f; balancer in kernel",
                static_cast<double>(load_factor));

  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  // THE INSERT LOOP IS THE INSERTION BENCHMARK'S, VERBATIM, including the
  // per-window cudaMalloc and cudaFree of the pair and value arrays. An
  // earlier version here hoisted those out, on a wrong guess that the churn
  // was what stalled Gunrock at window 3; it was not, and the only way the
  // two studies can be compared is if the insertion they drive is the same
  // code. The scan's own output buffers are separate and do stay outside the
  // loop, sized to the maxima the ladder can reach.
  int64_t total_window = 0;
  for (auto const& sl : slices) { total_window += sl.count; }
  auto const max_live = base.num_edges + total_window;

  // THE QUERY HALF OF THE BATCH, off unless --scan_ratio asks for it; see
  // scan_sample.h.
  scanning::reject_verify_with_sampling(args.verify, args.scan_ratio);
  scanning::Sampler sampler(args.scan_ratio, static_cast<uint64_t>(args.scan_seed),
                            csr.num_vertices);
  scanning::DegreeTable degs;
  if (sampler.on()) {
    degs.init(csr.num_vertices);
    degs.add(base.d_srcs, base.num_edges);
  }

  // Every edge handed to the structure, so the scan can be checked against the
  // input and not only against a count. Only under --verify.
  thrust::device_vector<uint64_t> given;
  if (args.verify) {
    given.resize(static_cast<size_t>(base.num_edges));
    thrust::transform(thrust::device,
                      base.d_srcs, base.d_srcs + base.num_edges, base.d_dsts,
                      given.begin(), scanning::pack_t{});
  }

  SizeT* d_off   = nullptr;
  VertexT* d_ind = nullptr;
  ValueT* d_val  = nullptr;
  cudaMalloc(&d_off, (static_cast<size_t>(nodes) + 1) * sizeof(SizeT));
  cudaMalloc(&d_ind, static_cast<size_t>(max_live) * sizeof(VertexT));
  cudaMalloc(&d_val, static_cast<size_t>(max_live) * sizeof(ValueT));

  // The walk's two accumulators, and a grid sized to keep one warp per vertex
  // without an unbounded launch.
  unsigned long long* d_n = nullptr;
  cudaMalloc(&d_n, 2 * sizeof(unsigned long long));
  auto const grid = static_cast<unsigned>(
    std::min<size_t>(65535, (static_cast<size_t>(nodes) + 7) / 8));
  cudaDeviceSynchronize();

  // Phase markers on stderr, behind an env flag, so a cell that stops making
  // progress says which call it stopped in rather than only that it stopped.
  bool const trace = std::getenv("GUNROCK_TRACE") != nullptr;
  auto const mark  = [&](int w, char const* phase) {
    if (trace) { std::fprintf(stderr, "[w=%d] %s\n", w, phase); std::fflush(stderr); }
  };

  int64_t cum = 0;
  for (auto const& sl : slices) {
    mark(sl.w, "pack");
    auto const win   = graph_src::stream_window(source, sl.w);
    auto const n_win = win.num_edges;
    uint2* w_p       = nullptr;
    ValueT* w_v      = nullptr;
    cudaMalloc(&w_p, static_cast<size_t>(n_win) * sizeof(uint2));
    cudaMalloc(&w_v, static_cast<size_t>(n_win) * sizeof(ValueT));
    pack_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts, w_p, w_v, n_win);
    cudaDeviceSynchronize();
    mark(sl.w, "insert");

    auto const w0 = std::chrono::steady_clock::now();
    dyn.dynamicGraph.InsertEdgesBatch(w_p, w_v, static_cast<SizeT>(n_win), false);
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

    // INDEX. Gunrock has no balancer to rebuild, but it cannot call ToCsr
    // until it knows how many edges the structure holds, and that reduction
    // is the same class of per-vertex work LANCE charges to index_ms and
    // Hornet charges for its balancer, so it is timed rather than left out.
    // The buffers it would size are preallocated above, so nothing but the
    // reduction is in here.
    mark(sl.w, "live_edges");
    auto const i0   = std::chrono::steady_clock::now();
    auto const live = live_edges(dyn, nodes);
    cudaDeviceSynchronize();
    auto const i1 = std::chrono::steady_clock::now();

    // WALK. Gunrock's own traversal, counted and not stored. One untimed pass
    // first, for the same reason LANCE has one: whichever timed pass runs
    // first pays for pulling the structure into L2. In a mixed batch the walk
    // covers the drawn sample instead of every vertex.
    int64_t k            = 0;
    int32_t const* d_smp = nullptr;
    if (sampler.on()) {
      degs.add(win.d_srcs, n_win);
      d_smp = sampler.draw(scanning::scan_ops(n_win, args.scan_ratio), sl.w, &k);
    }
    auto const walk_n = sampler.on() ? static_cast<SizeT>(k) : nodes;

    mark(sl.w, "walk warmup");
    cudaMemset(d_n, 0, sizeof(unsigned long long) * 2);
    walk_kernel<<<grid, 256>>>(dyn, walk_n, d_n, d_n + 1, d_smp);
    cudaDeviceSynchronize();

    mark(sl.w, "walk timed");
    cudaMemset(d_n, 0, sizeof(unsigned long long) * 2);
    auto const k0 = std::chrono::steady_clock::now();
    walk_kernel<<<grid, 256>>>(dyn, walk_n, d_n, d_n + 1, d_smp);
    cudaDeviceSynchronize();
    auto const k1 = std::chrono::steady_clock::now();

    // scanned_E comes from the walk's own counter. The old figure was
    // d_off[nodes], which ToCsr builds by prefix-summing the same degrees
    // live_edges already read, so it compared the degrees against the degrees
    // and could not see a traversal that emitted fewer keys.
    unsigned long long h_n[2] = {0, 0};
    cudaMemcpy(h_n, d_n, sizeof(h_n), cudaMemcpyDeviceToHost);

    // MATERIALISE. ToCsr, which is what a caller pays to get the neighbours
    // and their values out into CSR arrays. SKIPPED IN A MIXED BATCH, and not
    // because it is slow: ToCsr converts the WHOLE structure and takes no
    // vertex list, so it cannot answer for a sample, and timing a whole-graph
    // materialisation beside a sampled walk would make scan_ms the one column
    // that is not comparable. See scan_report.h.
    double scan_ms = -1.0;
    if (!sampler.on()) {
      mark(sl.w, "ToCsr");
      auto const s0 = std::chrono::steady_clock::now();
      dyn.dynamicGraph.ToCsr(d_off, d_ind, d_val, nodes, static_cast<SizeT>(live), nullptr);
      cudaDeviceSynchronize();
      auto const s1 = std::chrono::steady_clock::now();
      scan_ms       = std::chrono::duration<double, std::milli>(s1 - s0).count();
    }

    // Untimed. ToCsr filled d_ind at the offsets it wrote into d_off, so the
    // owning vertex of each key comes from a binary search over those offsets.
    int verified = -1;
    if (args.verify) {
      thrust::device_ptr<SizeT> off(d_off);
      thrust::device_ptr<VertexT> ind(d_ind);
      auto got = scanning::csr_pairs(off, static_cast<size_t>(nodes) + 1, ind,
                                     static_cast<size_t>(live));
      verified = scanning::equal_multiset(given, got);
    }

    scanning::emit(scanning::Scan{
      "Gunrock", name, sl.pct, sl.w, sl.n_windows,
      csr.num_vertices, base.num_edges, n_win, cum,
      std::chrono::duration<double, std::milli>(w1 - w0).count(),
      std::chrono::duration<double, std::milli>(i1 - i0).count(),
      scan_ms,
      static_cast<int64_t>(h_n[0]),
      sampler.on() ? degs.sum_over(d_smp, k) : base.num_edges + cum,
      scanning::device_used_bytes() - before_build, verified, note,
      std::chrono::duration<double, std::milli>(k1 - k0).count(),
      args.scan_ratio, sampler.on() ? k : int64_t{-1}});

    cudaFree(w_p); cudaFree(w_v);
  }

  cudaFree(d_off); cudaFree(d_ind); cudaFree(d_val); cudaFree(d_n);

  dyn.Release();
  graph_src::destroy(source);
  return 0;
}
