/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * PageRank through an insertion pipeline, for Gunrock's dynamic graph. The
 * pipeline is gunrock_scan_bench.cu's, unchanged, with PageRank in place of
 * the scan. See pagerank_report.h for the output contract.
 *
 * GUNROCK'S PAGERANK DOES NOT READ THE DYNAMIC GRAPH, so it is ported here.
 * app/pr is complete and maintained, but it picks its representation at the
 * call site: the enactor passes graph.csc() into a NeighborReduce for the
 * pull direction and graph.coo() into an Advance for the push direction, so
 * no dispatch could ever hand it a Dyn. Nothing under app/ so much as names
 * HAS_DYN, and in all of oprtr/ only simple_advance/kernel.cuh does.
 *
 * WHAT IS PORTED IS THE PUSH DIRECTION, WHICH IS WHAT GUNROCK SHIPS. `pull`
 * defaults to false (pr_problem.cuh), and the push path maps onto the dynamic
 * graph with nothing invented:
 *
 *   - the per-edge operator is a bare atomicAdd of the source's value into
 *     the destination, so it needs a source and a destination and nothing
 *     else, and drops into a ParallelIterator walk of the shape the scan
 *     bench already runs;
 *   - the filter is not an edge operator at all. It runs BY_PASS over a
 *     vertex list and touches only rank_curr, rank_next and degrees, so it
 *     is a per-vertex kernel;
 *   - degrees are free. The structure already maintains d_edges_per_node,
 *     which is exactly what GetNeighborsCount returns, so there is no degree
 *     pass to build and index_ms is 0. Gunrock's own Init materialises a
 *     degrees array only because its COO path has no such thing.
 *
 * THE PULL DIRECTION IS NOT PORTED and could not be. It runs NeighborReduce
 * over graph.csc() with a segmented reduce-to-src, and the dynamic graph has
 * neither a CSC nor a segmented-reduce path.
 *
 * Every constant and every step below is Gunrock's, taken from
 * pr_problem.cuh::Reset and pr_enactor.cuh::Core. pagerank_verify.h documents
 * the three details of that loop that are easy to get wrong, and the
 * reference it checks against reproduces them.
 *
 * Weighted only, as in the other Gunrock benchmarks, since its unweighted
 * backend is a stub.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/pagerank_report.h"
#include "benchmarks/pagerank_verify.h"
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

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using VertexT = uint32_t;
using SizeT   = uint32_t;
using ValueT  = uint32_t;
using RankT   = float;  // Gunrock's PR ValueT for this app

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

// pr_problem.cuh::Reset. rank_curr holds PR(v)/deg(v) for the whole loop, so
// the per-edge operator can be a bare atomicAdd; the division is undone once
// at the end by fixup_kernel.
__global__ void init_kernel(RankT* rank_curr,
                            RankT* rank_next,
                            SizeT const* degrees,
                            RankT init_value,
                            SizeT nodes)
{
  for (SizeT v = blockIdx.x * blockDim.x + threadIdx.x; v < nodes;
       v += gridDim.x * blockDim.x) {
    auto const d = degrees[v];
    rank_curr[v] = (d == 0) ? init_value : init_value / static_cast<RankT>(d);
    rank_next[v] = RankT{0};
  }
}

// pr_enactor.cuh::Core, the filter. BY_PASS over every vertex, so the only
// thing the frontier contributed was the count of vertices that moved, which
// is the atomic below. The body is Gunrock's line for line.
__global__ void filter_kernel(RankT* rank_curr,
                              RankT const* rank_next,
                              SizeT const* degrees,
                              RankT delta,
                              RankT threshold,
                              RankT reset_value,
                              SizeT nodes,
                              unsigned long long* updated)
{
  unsigned long long mine = 0;
  for (SizeT v = blockIdx.x * blockDim.x + threadIdx.x; v < nodes;
       v += gridDim.x * blockDim.x) {
    RankT old_value = rank_curr[v];
    RankT new_value = delta * rank_next[v];
    new_value       = reset_value + new_value;
    if (degrees[v] != 0) { new_value /= static_cast<RankT>(degrees[v]); }
    if (!isfinite(new_value)) { new_value = 0; }
    rank_curr[v] = new_value;
    if (fabsf(new_value - old_value) > threshold * old_value) { ++mine; }
  }
  if (mine != 0) { atomicAdd(updated, mine); }
}

// pr_enactor.cuh::Core, the advance, in ALL_EDGES mode. The operator body is
//
//     ValueT add_value = rank_curr[src];
//     if (isfinite(add_value)) atomicAdd(rank_next + dest, add_value);
//
// and it is reproduced below with rank_curr[src] read once per warp rather
// than once per edge, since src is the warp's vertex and the value cannot
// change during the pass.
//
// The loop shape is the scan bench's, which is simple_advance/kernel.cuh's:
// one warp per vertex, size() slots taken 32 at a time, neighbor() returning
// InvalidValue for the empty ones. size() reports slab CAPACITY rather than
// the live degree and is always a multiple of 32, so every lane participates
// in every iteration and the warp-wide shuffle inside readSlab is never
// called under divergence.
using EdgeItT = gunrock::graph::ParallelIterator<VertexT, SizeT, ValueT, DynT::FLAG>;

__global__ void advance_kernel(DynT graph,
                               SizeT nodes,
                               RankT const* rank_curr,
                               RankT* rank_next)
{
  auto constexpr kInvalid = gunrock::util::PreDefinedValues<VertexT>::InvalidValue;
  auto const lane         = threadIdx.x & 0x1F;
  auto const warps        = static_cast<size_t>(gridDim.x) * (blockDim.x / 32);
  auto warp = (threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x) / 32;

  for (; warp < nodes; warp += warps) {
    EdgeItT it(static_cast<VertexT>(warp), &graph);
    auto const cap       = it.size();
    RankT const add_value = rank_curr[warp];
    auto const live       = isfinite(add_value);
    for (SizeT i = 0; i < cap; i += 32) {
      auto const off = i + lane;
      auto const nb  = (off < cap) ? it.neighbor(off) : kInvalid;
      if (nb != kInvalid && live) { atomicAdd(rank_next + nb, add_value); }
    }
  }
}

// pr_enactor.cuh::Extract's companion, the fix-up that runs once after the
// loop and turns PR(v)/deg(v) back into PR(v).
__global__ void fixup_kernel(RankT* rank_curr, SizeT const* degrees, SizeT nodes)
{
  for (SizeT v = blockIdx.x * blockDim.x + threadIdx.x; v < nodes;
       v += gridDim.x * blockDim.x) {
    if (degrees[v] != 0) { rank_curr[v] *= static_cast<RankT>(degrees[v]); }
  }
}

// Untimed, for the edge rate only. Reduced on the DEVICE for the reason the
// scan bench gives: the host form copied the whole degree array over PCIe as
// pageable memory and summed it single-threaded.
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

  auto const before_build = pagerank::device_used_bytes();

  DynT dyn;
  dyn.Allocate(nodes);
  dyn.dynamicGraph.InitHashTables(nodes, load_factor, h_offsets.data());
  dyn.is_directed = true;
  dyn.nodes       = nodes;
  dyn.edges       = static_cast<SizeT>(base.num_edges);
  dyn.dynamicGraph.InsertEdgesBatch(d_bp, d_bv, static_cast<SizeT>(base.num_edges), false);
  cudaDeviceSynchronize();

  // Gunrock's shipped PageRank parameters. normalize is on and scale is off,
  // which is what fixes init_value and reset_value below. The threshold is
  // Gunrock's own 0.01, and it counts vertices whose rank moved by more than
  // that fraction of its old value, which is not the unit any other baseline
  // stops on; see bench_args.h.
  pagerank::Params params;
  params.delta     = args.pr_delta;
  params.threshold = bench::pr_threshold_or(args, 0.01);
  params.max_iter  = args.pr_max_iter;

  char note[200];
  std::snprintf(note, sizeof(note),
                "dynamic; weighted only; load_factor=%.2f; push; ported to "
                "ParallelIterator; delta=%.2f threshold=%.3f max_iter=%d; "
                "runs exactly max_iter, no early stop; degrees maintained by the structure",
                static_cast<double>(load_factor), params.delta, params.threshold,
                params.max_iter);

  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  // THE INSERT LOOP IS THE INSERTION BENCHMARK'S, VERBATIM, including the
  // per-window cudaMalloc and cudaFree of the pair and value arrays, for the
  // reason gunrock_scan_bench.cu gives: the only way the studies can be
  // compared is if the insertion they drive is the same code.
  auto const init_value  = static_cast<RankT>(1.0 / static_cast<double>(nodes));
  auto const reset_value =
    static_cast<RankT>((1.0 - params.delta) / static_cast<double>(nodes));

  RankT* d_curr  = nullptr;
  RankT* d_next  = nullptr;
  cudaMalloc(&d_curr, static_cast<size_t>(nodes) * sizeof(RankT));
  cudaMalloc(&d_next, static_cast<size_t>(nodes) * sizeof(RankT));

  unsigned long long* d_updated = nullptr;
  cudaMalloc(&d_updated, sizeof(unsigned long long));

  // One warp per vertex for the advance, one thread per vertex for the rest.
  auto const warp_grid = static_cast<unsigned>(
    std::min<size_t>(65535, (static_cast<size_t>(nodes) + 7) / 8));
  auto const vert_grid = static_cast<unsigned>(
    std::min<size_t>(65535, (static_cast<size_t>(nodes) + 255) / 256));
  cudaDeviceSynchronize();

  // Every edge handed to the structure, so the ranks can be checked against a
  // reference built from the input. Only under --verify.
  thrust::device_vector<uint64_t> given;
  if (args.verify) {
    given.resize(static_cast<size_t>(base.num_edges));
    thrust::transform(thrust::device,
                      base.d_srcs, base.d_srcs + base.num_edges, base.d_dsts,
                      given.begin(), scanning::pack_t{});
  }

  // Phase markers on stderr, behind an env flag, so a cell that stops making
  // progress says which call it stopped in.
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

    // INDEX. Nothing to build. The structure maintains d_edges_per_node,
    // which is what GetNeighborsCount reads, so the degree array PageRank
    // needs already exists and is used in place.
    SizeT const* d_deg = dyn.dynamicGraph.d_edges_per_node;
    auto const index_ms = 0.0;

    // One untimed iteration pair first, for the same reason the scan bench
    // has one: whichever timed pass runs first pays for pulling the structure
    // into L2.
    mark(sl.w, "warmup");
    init_kernel<<<vert_grid, 256>>>(d_curr, d_next, d_deg, init_value, nodes);
    advance_kernel<<<warp_grid, 256>>>(dyn, nodes, d_curr, d_next);
    cudaDeviceSynchronize();

    // PAGERANK. pr_enactor.cuh's loop: Stop_Condition is tested BEFORE each
    // iteration, so the first has no filter and the last advance's result is
    // never read. Both are deliberate; see pagerank_verify.h.
    mark(sl.w, "pagerank");
    int iters                = 0;
    unsigned long long moved = 1;
    auto const p0            = std::chrono::steady_clock::now();
    init_kernel<<<vert_grid, 256>>>(d_curr, d_next, d_deg, init_value, nodes);
    /* NOTE: moved == 0 is not the exit. The filter still writes every vertex;
     * it only used to end the loop. Every baseline runs exactly max_iter.
     * ORIGINAL:
     *   while (moved != 0 && iters < params.max_iter) {
     */
    while (iters < params.max_iter) {
      if (iters != 0) {
        cudaMemset(d_updated, 0, sizeof(unsigned long long));
        filter_kernel<<<vert_grid, 256>>>(d_curr, d_next, d_deg,
                                          static_cast<RankT>(params.delta),
                                          static_cast<RankT>(params.threshold),
                                          reset_value, nodes, d_updated);
        cudaMemcpy(&moved, d_updated, sizeof(moved), cudaMemcpyDeviceToHost);
        // 0.0f is all-zero bits, so a memset is the fill.
        cudaMemset(d_next, 0, static_cast<size_t>(nodes) * sizeof(RankT));
      }
      advance_kernel<<<warp_grid, 256>>>(dyn, nodes, d_curr, d_next);
      cudaDeviceSynchronize();
      ++iters;
    }
    fixup_kernel<<<vert_grid, 256>>>(d_curr, d_deg, nodes);
    cudaDeviceSynchronize();
    auto const p1 = std::chrono::steady_clock::now();

    // Untimed from here down.
    auto const ranked = pagerank::ranked(thrust::device_pointer_cast(d_curr),
                                         static_cast<size_t>(nodes));

    int verified    = -1;
    double rel_err  = -1.0;
    int ref_iters   = -1;
    if (args.verify) {
      std::vector<uint64_t> h_edges(given.size());
      thrust::copy(given.begin(), given.end(), h_edges.begin());
      std::vector<RankT> h_got(static_cast<size_t>(nodes));
      cudaMemcpy(h_got.data(), d_curr, h_got.size() * sizeof(RankT),
                 cudaMemcpyDeviceToHost);

      ref_iters = 0;
      auto const ref =
        pagerank::reference_push(h_edges, csr.num_vertices, params, &ref_iters);
      rel_err  = pagerank::max_rel_err(h_got, ref);
      verified = pagerank::verdict(iters, ref_iters, rel_err, params.tolerance);
    }

    pagerank::emit(pagerank::Run{
      "Gunrock", name, sl.pct, sl.w, sl.n_windows,
      csr.num_vertices, base.num_edges, n_win, cum,
      std::chrono::duration<double, std::milli>(w1 - w0).count(),
      index_ms,
      std::chrono::duration<double, std::milli>(p1 - p0).count(),
      iters, ranked, csr.num_vertices, live_edges(dyn, nodes),
      pagerank::device_used_bytes() - before_build, verified, rel_err, ref_iters,
      "gunrock-push", note});

    cudaFree(w_p); cudaFree(w_v);
  }

  cudaFree(d_curr); cudaFree(d_next); cudaFree(d_updated);

  dyn.Release();
  graph_src::destroy(source);
  return 0;
}
