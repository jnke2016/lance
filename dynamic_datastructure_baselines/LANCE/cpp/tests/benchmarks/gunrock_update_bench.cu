/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * A SLIDING WINDOW OVER A GRAPH STREAM, for Gunrock, which is PVLDB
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
 * GUNROCK'S OWN DELETE, AND IT IS A BATCH. slabhash_graph_map.cuh:79 declares
 * `DeleteEdgesBatch(PairT* d_edges, SizeT batch_size, bool
 * double_batch_edges)`, which launches slabhash_map_kernels::DeleteEdges.
 * That is the entry point used here, matched to the
 * `dynamicGraph.InsertEdgesBatch` the insertion half calls.
 *
 * IT IS A REAL DELETE ONLY BECAUSE THIS BENCH IS WEIGHTED. The graph is
 * declared with HAS_EDGE_VALUES, so it is slabhash_graph_map. The UNWEIGHTED
 * path is a stub: slabhash_graph_set.cuh:66 DeleteEdgesBatch has a body of
 * `return cudaSuccess;` and deletes nothing.
 *
 * IT REPORTS NO COUNT, SO ITS OWN PER-VERTEX COUNTER IS READ INSTEAD.
 * deleteWarpEdges ballots the return of SlabHash's deleteKey, which is true
 * only when the atomicExch handed back the key it was looking for
 * (SlabHash concurrent_map/warp/delete.cuh:73-75), and does
 * `atomicSub(&d_edges_per_vertex[cur_src], deleted_count)`
 * (map/delete.cuh:48). So the sum of d_edges_per_node before minus after is
 * Gunrock's own count of what it removed.
 *
 * GUNROCK DELIBERATELY DOES NOT REUSE THE SLOT. deleteKey writes
 * EMPTY_PAIR_64 over the pair and the slab keeps its size; Gunrock's own
 * paper states that "tombstones are disregarded in edge insertion", which
 * buys a faster insert "at the expense of having unused memory locations".
 * That is the opposite trade to LANCE, so freed_GiB is reported as 0 here:
 * the pair is gone but nothing can claim the space.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/update_report.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include "benchmarks/gunrock_compat.h"  // must precede the gunrock headers

#include <gunrock/graph/dynamic_graph/dynamic_graph.cuh>

#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/distance.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    if (vals != nullptr) { vals[i] = 1; }
  }
}

// gunrock_lookup_bench.cu's kernel, unchanged: search_table's body with the
// context loaded per warp, one warp per major. See that file for why the
// context must be uniform across the warp and why the queries are grouped.
template <typename ContextT>
__global__ void search_table_per_vertex(ContextT* ctx,
                                        VertexT const* seg_major,
                                        uint32_t const* seg_begin,
                                        uint32_t const* seg_end,
                                        uint32_t num_segments,
                                        VertexT const* sorted_minors,
                                        uint8_t* d_results,
                                        VertexT nv)
{
  uint32_t const laneId = threadIdx.x & 0x1F;
  uint32_t const warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  uint32_t const nwarps = (gridDim.x * blockDim.x) >> 5;

  for (uint32_t seg = warpId; seg < num_segments; seg += nwarps) {
    VertexT const v = seg_major[seg];
    if (v >= nv) { continue; }

    ContextT& h = ctx[v];

    auto const lo = seg_begin[seg];
    auto const hi = seg_end[seg];

    for (uint32_t base = lo; base < hi; base += 32) {
      uint32_t const idx = base + laneId;

      ValueT myResult   = static_cast<ValueT>(SEARCH_NOT_FOUND);
      VertexT myQuery   = 0;
      uint32_t myBucket = 0;
      bool to_search    = false;
      if (idx < hi) {
        myQuery   = sorted_minors[idx];
        myBucket  = h.computeBucket(myQuery);
        to_search = true;
      }

      h.searchKey(to_search, laneId, myQuery, myResult, myBucket);

      if (idx < hi) {
        d_results[idx] =
          (myResult != static_cast<ValueT>(SEARCH_NOT_FOUND)) ? uint8_t{1} : uint8_t{0};
      }
    }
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
  auto const base  = graph_src::edges(source);
  auto const* name = graph_src::label(source);

  auto const nodes = static_cast<SizeT>(base.num_vertices);

  auto const before_build = update::device_used_bytes();

  float load_factor = 0.7f;
  if (auto const* env = std::getenv("GUNROCK_LOAD_FACTOR")) {
    auto const v = std::atof(env);
    if (v > 0.0) { load_factor = static_cast<float>(v); }
  }

  auto const h_csr = graph_src::host_csr(source);
  std::vector<SizeT> h_offsets(static_cast<size_t>(nodes) + 1);
  for (size_t i = 0; i < h_offsets.size(); ++i) {
    h_offsets[i] = static_cast<SizeT>(h_csr.offsets[i]);
  }

  DynT dyn;
  dyn.Allocate(nodes);
  dyn.dynamicGraph.InitHashTables(nodes, load_factor, h_offsets.data());
  dyn.is_directed = true;
  dyn.nodes       = nodes;
  dyn.edges       = static_cast<SizeT>(base.num_edges);

  uint2* d_bp  = nullptr;
  ValueT* d_bv = nullptr;
  cudaMalloc(&d_bp, static_cast<size_t>(base.num_edges) * sizeof(uint2));
  cudaMalloc(&d_bv, static_cast<size_t>(base.num_edges) * sizeof(ValueT));
  pack_kernel<<<1024, 256>>>(base.d_srcs, base.d_dsts, d_bp, d_bv, base.num_edges);
  cudaDeviceSynchronize();
  dyn.dynamicGraph.InsertEdgesBatch(d_bp, d_bv, static_cast<SizeT>(base.num_edges), false);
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

  // Gunrock's own live-edge total: the per-vertex counter its delete
  // decrements. Read outside every timer.
  auto const live_edges = [&]() -> int64_t {
    cudaDeviceSynchronize();
    return static_cast<int64_t>(thrust::reduce(
      thrust::device,
      thrust::device_pointer_cast(dyn.dynamicGraph.d_edges_per_node),
      thrust::device_pointer_cast(dyn.dynamicGraph.d_edges_per_node) + nodes,
      uint64_t{0}));
  };

  int64_t max_del = 0;
  for (int w = 0; w < n_pipeline; ++w) {
    max_del = std::max<int64_t>(max_del, graph_src::delete_window(source, w).num_edges);
  }
  auto const check_n = static_cast<size_t>(max_del > 0 ? max_del : 1);

  uint2* d_dp = nullptr;
  cudaMalloc(&d_dp, check_n * sizeof(uint2));
  uint8_t* d_found = nullptr;
  cudaMalloc(&d_found, check_n);
  std::vector<uint8_t> h_found(check_n);

  // The check needs the window grouped by major for the same reason the
  // lookup study's query set is grouped; see gunrock_lookup_bench.cu. It is
  // rebuilt per window because the window changes, and it is outside every
  // timer.
  thrust::device_vector<VertexT> s_maj(check_n), s_min(check_n);
  thrust::device_vector<VertexT> seg_major(check_n);
  thrust::device_vector<uint32_t> seg_count(check_n), seg_begin(check_n), seg_end(check_n);

  char note[192];
  std::snprintf(note, sizeof(note),
                "hot=%.2f order=%s weighted gunrock_DeleteEdgesBatch reuse=no",
                args.stream_hot, args.stream_order);

  int constexpr BLOCK = 128;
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
    int64_t removed           = 0;
    int64_t still_present     = 0;
    auto const expect_removed = graph_src::delete_expected_removed(source, w);

    if (n_del > 0) {
      pack_kernel<<<1024, 256>>>(
        del.d_srcs, del.d_dsts, d_dp, nullptr, static_cast<int64_t>(n_del));
      cudaDeviceSynchronize();

      auto const before_live = live_edges();

      auto const d0 = std::chrono::steady_clock::now();
      dyn.dynamicGraph.DeleteEdgesBatch(d_dp, static_cast<SizeT>(n_del), false);
      cudaDeviceSynchronize();
      auto const d1 = std::chrono::steady_clock::now();
      delete_ms     = std::chrono::duration<double, std::milli>(d1 - d0).count();
      removed       = before_live - live_edges();

      // OUTSIDE THE TIMER. Group the window by major, then probe it with
      // SlabHash's own search; none of the edges may be found.
      thrust::copy(thrust::device,
                   thrust::device_pointer_cast(reinterpret_cast<VertexT const*>(del.d_srcs)),
                   thrust::device_pointer_cast(reinterpret_cast<VertexT const*>(del.d_srcs)) +
                     n_del,
                   s_maj.begin());
      thrust::copy(thrust::device,
                   thrust::device_pointer_cast(reinterpret_cast<VertexT const*>(del.d_dsts)),
                   thrust::device_pointer_cast(reinterpret_cast<VertexT const*>(del.d_dsts)) +
                     n_del,
                   s_min.begin());
      thrust::sort_by_key(thrust::device, s_maj.begin(), s_maj.begin() + n_del, s_min.begin());
      auto const rle_end = thrust::reduce_by_key(thrust::device,
                                                 s_maj.begin(),
                                                 s_maj.begin() + n_del,
                                                 thrust::make_constant_iterator<uint32_t>(1),
                                                 seg_major.begin(),
                                                 seg_count.begin());
      auto const nseg =
        static_cast<uint32_t>(thrust::distance(seg_major.begin(), rle_end.first));
      thrust::exclusive_scan(
        thrust::device, seg_count.begin(), seg_count.begin() + nseg, seg_begin.begin());
      thrust::transform(thrust::device,
                        seg_begin.begin(),
                        seg_begin.begin() + nseg,
                        seg_count.begin(),
                        seg_end.begin(),
                        thrust::plus<uint32_t>{});
      cudaMemset(d_found, 0, n_del);
      cudaDeviceSynchronize();

      auto const grid = static_cast<unsigned>(std::min<uint64_t>(
        (static_cast<uint64_t>(nseg > 0 ? nseg : 1) * 32 + BLOCK - 1) / BLOCK, 65535));
      search_table_per_vertex<<<grid, BLOCK>>>(dyn.dynamicGraph.d_hash_context,
                                               thrust::raw_pointer_cast(seg_major.data()),
                                               thrust::raw_pointer_cast(seg_begin.data()),
                                               thrust::raw_pointer_cast(seg_end.data()),
                                               nseg,
                                               thrust::raw_pointer_cast(s_min.data()),
                                               d_found,
                                               static_cast<VertexT>(nodes));
      cudaDeviceSynchronize();
      cudaMemcpy(h_found.data(), d_found, n_del, cudaMemcpyDeviceToHost);
      for (size_t i = 0; i < n_del; ++i) { still_present += (h_found[i] != 0) ? 1 : 0; }
    }

    // THE ADMIT HALF, on its own clock. The slot the expiry just freed is the
    // slot this window would like to use, so whether the two halves cost what
    // they cost in isolation is exactly the question.
    double insert_ms     = 0.0;
    int64_t insert_edges = 0;
    if (w < n_stream) {
      auto const win = graph_src::stream_window(source, w);
      uint2* w_p  = nullptr;
      ValueT* w_v = nullptr;
      cudaMalloc(&w_p, static_cast<size_t>(win.num_edges) * sizeof(uint2));
      cudaMalloc(&w_v, static_cast<size_t>(win.num_edges) * sizeof(ValueT));
      pack_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts, w_p, w_v, win.num_edges);
      cudaDeviceSynchronize();

      auto const i0 = std::chrono::steady_clock::now();
      dyn.dynamicGraph.InsertEdgesBatch(w_p, w_v, static_cast<SizeT>(win.num_edges), false);
      cudaDeviceSynchronize();
      auto const i1 = std::chrono::steady_clock::now();
      insert_ms     = std::chrono::duration<double, std::milli>(i1 - i0).count();
      insert_edges  = win.num_edges;

      cudaFree(w_p);
      cudaFree(w_v);
    }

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

    update::emit(update::Update{.baseline       = "GUNROCK",
                                .graph          = name,
                                .pct            = pct,
                                .w              = w,
                                .n_windows      = n_pipeline,
                                .num_vertices   = base.num_vertices,
                                .base_edges     = base.num_edges,
                                .insert_edges   = insert_edges,
                                .delete_edges   = static_cast<int64_t>(n_del),
                                .live_edges     = live_edges(),
                                .update_ms      = update_ms,
                                .insert_ms      = insert_ms_out,
                                .index_ms       = 0.0,
                                .delete_ms      = delete_ms_out,
                                .removed        = removed,
                                .expect_removed = expect_removed,
                                .wrong          = wrong,
                                .freed_GiB      = 0.0,
                                .total_bytes    = update::device_used_bytes() - before_build,
                                .fused          = fused,
                                .mechanism      = "probe",
                                .note           = note},
                 graph_src::window_stats(source, w));
  }

  cudaFree(d_found);
  cudaFree(d_dp);
  cudaFree(d_bp);
  cudaFree(d_bv);
  graph_src::destroy(source);
  return 0;
}
