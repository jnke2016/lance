/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Point lookup through an insertion pipeline, for Gunrock. See
 * lookup_report.h for the protocol and the output contract.
 *
 * GUNROCK HAS NO LOOKUP API, AND THIS KERNEL IS HARNESS CODE. Its dynamic
 * graph exposes Allocate, InitHashTables, Release, ExtendCapacity,
 * InsertEdgesBatch, DeleteEdgesBatch, FromCsr, BulkBuildFromCsr, ToCsr,
 * GetNeighborsCount, GetEdgeSrcDest and a ParallelIterator that reaches a
 * neighbour by INDEX rather than by key. kernels/map/ holds insert.cuh,
 * delete.cuh and helper.cuh, and there is no search kernel anywhere in the
 * Gunrock tree. So "is edge (u,v) present" has no entry point and the
 * traversal below was written for this study.
 *
 * IT IS SLABHASH'S OWN KERNEL, COPIED TO THE LETTER. SlabHash does ship the
 * recommended search, GpuSlabHash::searchIndividual, which launches
 * search_table (concurrent_map/device/search_kernel.cuh:21). That kernel
 * cannot be pointed at a Gunrock graph, because it takes ONE
 * GpuSlabHashContext by value for the whole launch while Gunrock holds
 * `HashContextT* d_hash_context`, one context per vertex. What follows is
 * search_table's body verbatim, with the context loaded per warp instead of
 * passed per launch. Every line of the probe itself is SlabHash's:
 *
 *   ValueT myResult = static_cast<ValueT>(SEARCH_NOT_FOUND);
 *   if (tid < num_queries) { myQuery = ...; myBucket = h.computeBucket(myQuery);
 *                            to_search = true; }
 *   h.searchKey(to_search, laneId, myQuery, myResult, myBucket);
 *
 * including the guard `if ((tid - laneId) >= num_queries) return;`, the
 * unconditional searchKey call, and the SEARCH_NOT_FOUND initialisation.
 *
 * THE CALL IS UNCONDITIONAL BECAUSE IT HAS TO BE. searchKey runs
 * `while ((work_queue = __ballot_sync(0xFFFFFFFF, to_be_searched)))` and
 * broadcasts with __shfl_sync on a full mask, so every lane of the warp must
 * enter it; lanes with nothing to do pass to_search = false. Guarding the
 * call would leave the full-mask ballot with non-participating threads.
 *
 * AND ONE WARP PER MAJOR, FOR THE SAME REASON. searchKey broadcasts only
 * src_bucket and wanted_key from the source lane, then reads through
 * getPointerFromBucket on EACH LANE'S OWN `this`. If the lanes of a warp held
 * different per-vertex contexts they would probe the wrong table, so the
 * context must be uniform across the warp.
 *
 * That rules out a warp per 32 queries. The query set is sorted by major and
 * run-length encoded into one segment per vertex, and a warp takes a SEGMENT,
 * looping over its queries in chunks of 32 with ctx[v] loaded once. A warp
 * per 32 sorted queries would be wrong on the vertex-uniform draw, where a
 * million queries over 16.7M vertices leaves almost every query with a
 * distinct major and a warp spanning up to 32 tables at once. A segment of
 * one query and a segment of ten thousand are both handled correctly here,
 * and it is the shape Gunrock's own ToCsr uses: a warp per vertex.
 *
 * This is a concession Gunrock's API shape forces and no other baseline
 * receives: its queries arrive sorted and grouped. The sort and the encoding
 * are preparation for a fixed query set, done once rather than per window, so
 * they sit outside index_ms as well; see the experiment's README.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/lookup_report.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include "benchmarks/gunrock_compat.h"  // must precede the gunrock headers

#include <gunrock/graph/dynamic_graph/dynamic_graph.cuh>

#include <thrust/copy.h>
#include <thrust/distance.h>
#include <thrust/execution_policy.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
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

// The pair form InsertEdgesBatch takes, as in the scan and insertion benches.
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

// search_table's body, with the context loaded once per warp and the warp
// walking one vertex's queries. One lane per query inside the chunk, as
// SlabHash does it; searchKey is entered by every lane unconditionally.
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
  uint32_t const laneId  = threadIdx.x & 0x1F;
  uint32_t const warpId  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  uint32_t const nwarps  = (gridDim.x * blockDim.x) >> 5;

  for (uint32_t seg = warpId; seg < num_segments; seg += nwarps) {
    VertexT const v = seg_major[seg];
    if (v >= nv) { continue; }

    // BOUND, NOT COPIED. insertWarpEdges calls
    // hashContexts[cur_src].insertPair(...) on the array element itself, and
    // the probe is done the same way.
    //
    // A local copy does not work: the copy constructor at cmap_class.cuh:37
    // ends with `global_allocator_ctx_ = rhs.getAllocatorContext()`, and that
    // assignment kills the warp in device code. It reported no launch error
    // and no result, so every query came back absent. searchKey still needs
    // the context uniform across the warp, and it is, because the warp owns
    // one segment and a segment is one major.
    ContextT& h = ctx[v];

    auto const lo = seg_begin[seg];
    auto const hi = seg_end[seg];

    // Chunks of 32. Every lane enters searchKey on every chunk, including
    // the lanes past the end of the segment, which pass to_search = false.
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

  auto const before_build = lookup::device_used_bytes();

  float load_factor = 0.7f;
  if (auto const* env = std::getenv("GUNROCK_LOAD_FACTOR")) {
    auto const v = std::atof(env);
    if (v > 0.0) { load_factor = static_cast<float>(v); }
  }

  // Same construction as gunrock_scan_bench.cu: Allocate takes the node count,
  // then InitHashTables sizes the per-vertex tables from the CSR degrees.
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

  auto const pcts    = scanning::parse_pcts(args.pcts);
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

  // SORTED BY MAJOR, ONCE, OUTSIDE THE TIMER. The query set is fixed for the
  // whole pipeline, so this is preparation rather than per-window work. The
  // original order is kept so a result can be checked against the answer
  // graph_source drew with the query.
  thrust::device_vector<VertexT> s_maj(static_cast<size_t>(n_q));
  thrust::device_vector<VertexT> s_min(static_cast<size_t>(n_q));
  thrust::device_vector<uint32_t> s_pos(static_cast<size_t>(n_q));
  thrust::copy(thrust::device_pointer_cast(reinterpret_cast<VertexT const*>(q.d_srcs)),
               thrust::device_pointer_cast(reinterpret_cast<VertexT const*>(q.d_srcs)) + n_q,
               s_maj.begin());
  thrust::copy(thrust::device_pointer_cast(reinterpret_cast<VertexT const*>(q.d_dsts)),
               thrust::device_pointer_cast(reinterpret_cast<VertexT const*>(q.d_dsts)) + n_q,
               s_min.begin());
  thrust::sequence(thrust::device, s_pos.begin(), s_pos.end());
  thrust::sort_by_key(thrust::device, s_maj.begin(), s_maj.end(),
                      thrust::make_zip_iterator(s_min.begin(), s_pos.begin()));

  // ONE SEGMENT PER MAJOR, by run-length encoding the sorted majors. A warp
  // takes a segment, so a vertex with one query and a hub with ten thousand
  // are both handled by a uniform context. Prepared once for a fixed query
  // set, outside the timer and outside index_ms.
  thrust::device_vector<VertexT> seg_major(static_cast<size_t>(n_q));
  thrust::device_vector<uint32_t> seg_count(static_cast<size_t>(n_q));
  auto const rle_end = thrust::reduce_by_key(thrust::device,
                                             s_maj.begin(),
                                             s_maj.end(),
                                             thrust::make_constant_iterator<uint32_t>(1),
                                             seg_major.begin(),
                                             seg_count.begin());
  auto const num_segments =
    static_cast<uint32_t>(thrust::distance(seg_major.begin(), rle_end.first));
  thrust::device_vector<uint32_t> seg_begin(num_segments);
  thrust::device_vector<uint32_t> seg_end(num_segments);
  thrust::exclusive_scan(thrust::device, seg_count.begin(), seg_count.begin() + num_segments,
                         seg_begin.begin());
  thrust::transform(thrust::device, seg_begin.begin(), seg_begin.begin() + num_segments,
                    seg_count.begin(), seg_end.begin(), thrust::plus<uint32_t>{});
  cudaDeviceSynchronize();

  uint8_t* d_found = nullptr;
  cudaMalloc(&d_found, static_cast<size_t>(n_q));
  std::vector<uint8_t> h_sorted(static_cast<size_t>(n_q));
  std::vector<uint32_t> h_pos(static_cast<size_t>(n_q));
  cudaMemcpy(h_pos.data(), thrust::raw_pointer_cast(s_pos.data()),
             static_cast<size_t>(n_q) * sizeof(uint32_t), cudaMemcpyDeviceToHost);


  char note[160];
  std::snprintf(note, sizeof(note),
                "queries=%lld weighted harness_lookup warp_per_major segments=%u "
                "hot=%.2f order=%s",
                static_cast<long long>(n_q), num_segments,
                args.stream_hot, args.stream_order);

  // search_table's block size, and enough warps to cover the segments. The
  // grid is capped because a warp loops over segments rather than owning one.
  int constexpr BLOCK = 128;
  auto const warps_wanted = (num_segments > 0) ? num_segments : 1u;
  auto const grid = static_cast<unsigned>(
    std::min<uint64_t>((static_cast<uint64_t>(warps_wanted) * 32 + BLOCK - 1) / BLOCK, 65535));

  auto const* d_smin  = thrust::raw_pointer_cast(s_min.data());
  auto const* d_sgmaj = thrust::raw_pointer_cast(seg_major.data());
  auto const* d_sgb   = thrust::raw_pointer_cast(seg_begin.data());
  auto const* d_sge   = thrust::raw_pointer_cast(seg_end.data());

  int64_t cum = 0;
  // EXPIRATIONS SO FAR, from the plan rather than from each structure's own
  // counter; see the note on live_edges in lookup_report.h.
  int64_t expired = 0;
  for (auto const& sl : slices) {
    uint2* w_p  = nullptr;
    ValueT* w_v = nullptr;
    cudaMalloc(&w_p, static_cast<size_t>(sl.count) * sizeof(uint2));
    cudaMalloc(&w_v, static_cast<size_t>(sl.count) * sizeof(ValueT));
    auto const win = graph_src::stream_window(source, sl.w);
    pack_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts, w_p, w_v, sl.count);
    cudaDeviceSynchronize();

    // EXPIRE FIRST, THEN ADMIT, the order the sliding window states: "we need
    // to update the graph by deleting expired edges and inserting arrived
    // edges". Expiring first also keeps the live count from ever rising above
    // the constant it is meant to hold, so no probe sees a graph larger than
    // the one window 0 saw.
    //
    // DeleteEdgesBatch TAKES ONLY THE PAIRS, but a values buffer is allocated
    // beside them anyway because pack_kernel above writes one value per pair
    // unconditionally and this bench packs with that same kernel.
    //
    // IT IS A REAL DELETE ONLY BECAUSE THIS GRAPH IS WEIGHTED: the unweighted
    // slabhash_graph_set DeleteEdgesBatch is a stub that returns success and
    // removes nothing. The slot is not reclaimed either, since Gunrock
    // disregards tombstones on insertion, so what accumulates through this
    // pipeline is a table that keeps growing while its live count holds. That
    // is the point of probing it.
    double delete_ms = -1.0;
    if (slide) {
      auto const del   = graph_src::delete_window(source, sl.w);
      auto const n_del = static_cast<size_t>(del.num_edges);
      if (n_del > 0) {
        uint2* d_p  = nullptr;
        ValueT* d_v = nullptr;
        cudaMalloc(&d_p, n_del * sizeof(uint2));
        cudaMalloc(&d_v, n_del * sizeof(ValueT));
        pack_kernel<<<1024, 256>>>(
          del.d_srcs, del.d_dsts, d_p, d_v, static_cast<int64_t>(n_del));
        cudaDeviceSynchronize();

        auto const d0 = std::chrono::steady_clock::now();
        dyn.dynamicGraph.DeleteEdgesBatch(d_p, static_cast<SizeT>(n_del), false);
        cudaDeviceSynchronize();
        auto const d1 = std::chrono::steady_clock::now();
        delete_ms     = std::chrono::duration<double, std::milli>(d1 - d0).count();

        cudaFree(d_p);
        cudaFree(d_v);
      }
      expired += graph_src::delete_expected_removed(source, sl.w);
    }

    auto const w0 = std::chrono::steady_clock::now();
    dyn.dynamicGraph.InsertEdgesBatch(w_p, w_v, static_cast<SizeT>(sl.count), false);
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

    auto* ctx = dyn.dynamicGraph.d_hash_context;

    // The clear is OUTSIDE the timer. The kernel only ever writes a positive
    // result, so the buffer has to start at zero, but zeroing it is this
    // harness's bookkeeping and not part of Gunrock's lookup.
    auto const clear = [&]() {
      cudaMemset(d_found, 0, static_cast<size_t>(n_q));
      cudaDeviceSynchronize();
    };
    auto const run = [&]() {
      search_table_per_vertex<<<grid, BLOCK>>>(
        ctx, d_sgmaj, d_sgb, d_sge, num_segments, d_smin, d_found,
        static_cast<VertexT>(nodes));
      cudaDeviceSynchronize();
    };

    // ONE UNTIMED PASS FIRST; see lookup_report.h.
    clear();
    run();
    if (auto const e = cudaGetLastError(); e != cudaSuccess) {
      std::fprintf(stderr, "search_table_per_vertex: %s\n", cudaGetErrorString(e));
      return 1;
    }

    clear();
    auto const t0 = std::chrono::steady_clock::now();
    run();
    auto const t1 = std::chrono::steady_clock::now();

    // OUTSIDE THE TIMER. The results are in sorted order, so they are mapped
    // back through the permutation before being compared with the answer.
    cudaMemcpy(h_sorted.data(), d_found, static_cast<size_t>(n_q), cudaMemcpyDeviceToHost);
    int64_t n_found = 0, wrong = 0;
    for (int64_t i = 0; i < n_q; ++i) {
      auto const got = h_sorted[i];
      n_found += (got != 0) ? 1 : 0;
      wrong += (got != h_want[h_pos[i]]) ? 1 : 0;
    }

    auto row = lookup::Lookup{
      "GUNROCK", name, sl.pct, sl.w, sl.n_windows,
      base.num_vertices, base.num_edges, sl.count, cum,
      insert_ms, 0.0,
      std::chrono::duration<double, std::milli>(t1 - t0).count(),
      n_q, graph_src::query_base_count(source), graph_src::query_batch_count(source),
      n_found, expect_found, wrong,
      lookup::device_used_bytes() - before_build,
      args.lookup_mix, args.lookup_draw, args.lookup_from, "probe", note};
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

    cudaFree(w_p);
    cudaFree(w_v);
  }

  cudaFree(d_found);
  cudaFree(d_bp);
  cudaFree(d_bv);
  graph_src::destroy(source);
  return 0;
}
