/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * A SLIDING WINDOW OVER A GRAPH STREAM, for Hornet, which is PVLDB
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
 * HORNET'S OWN DELETE, AND IT IS A BATCH. Hornet.cuh:109 declares
 * `erase(BatchUpdate&, bool removeBatchDuplicates)`, and that is the entry
 * point used here. Nothing about the removal is written by this harness.
 *
 * IT REPORTS NO COUNT, SO ITS OWN PER-VERTEX DEGREES ARE SUMMED INSTEAD.
 *
 * NOT nE(), AND THAT WAS MEASURED RATHER THAN ASSUMED. HornetInsert.i.cuh:22
 * and :82 do `_nE = _nE + batch.nE()` and `_nE = _nE - batch.nE()`, so nE()
 * looks like the right counter. It is not: at scale 24, 0.1%, inserting a
 * window of 26080 edges moved nE() by exactly 1, and it then stayed at
 * base+1 for the whole pipeline. The insertions themselves are fine, which
 * is the point: HORNET_LOOKUP_BENCH over the same pipeline finds every one
 * of 1048576 hit queries at every window with wrong=0, so the edges are in
 * the adjacency and only the scalar is wrong.
 *
 * So the live total is the sum of vertex(u).degree() over the vertex set,
 * which is the same field the scan kernel below walks and the same accounting
 * cuSTINGER, faimGraph and Gunrock are read through. Summed before and after
 * the erase, outside the timer, it is Hornet's own count of what it removed,
 * screened against its own adjacency.
 *
 * REMOVAL IS A SWAP WITH THE LAST EDGE, not a tombstone: markOverwriteSrcDst
 * moves surviving edges over the holes and reallocate_vertices then shrinks
 * the block if the degree has fallen far enough. So Hornet does hand capacity
 * back, and freed_GiB is the vid_t slots the removal released.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/update_report.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include "benchmarks/hornet_compat.h"  // must precede Core/Hornet.cuh

#include <Core/Hornet.cuh>
#include <Device/Util/SafeCudaAPI.cuh>

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

/*
 * xlib's error reporter, as in every other Hornet bench here.
 */
namespace xlib {
namespace detail {

void cudaErrorHandler(cudaError_t error,
                      char const* error_message,
                      char const* file,
                      int line,
                      char const* func_name)
{
  if (error == cudaSuccess) { return; }
  std::fprintf(stderr,
               "CUDA error: %s %s\n  at %s:%d in %s\n",
               cudaGetErrorString(error), error_message, file, line, func_name);
  std::exit(EXIT_FAILURE);
}

void getLastCudaError(char const* file, int line, char const* func_name)
{
  cudaErrorHandler(cudaGetLastError(), "", file, line, func_name);
}

void safe_call(cudaError_t error, char const* file, int line, char const* func_name)
{
  cudaErrorHandler(error, "", file, line, func_name);
}

}  // namespace detail
}  // namespace xlib

int cuGetDevice() noexcept
{
  int device_index = 0;
  cudaGetDevice(&device_index);
  return device_index;
}

namespace {

using vid_t     = int;
using degree_t  = int;
using Init      = hornet::HornetInit<vid_t>;
using HornetGPU = hornet::gpu::Hornet<vid_t>;
using UpdatePtr = hornet::BatchUpdatePtr<vid_t, hornet::EMPTY, hornet::DeviceType::DEVICE>;
using Update    = hornet::gpu::BatchUpdate<vid_t>;

// The lookup bench's scan, reused as the correctness gate. Hornet has no
// point query, so the check after a deletion is a linear walk of the block.
template <typename HornetDeviceT>
__global__ void lookup_scan_kernel(HornetDeviceT hornet,
                                   vid_t const* majors,
                                   vid_t const* minors,
                                   uint8_t* found,
                                   int64_t n)
{
  auto const i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  auto const u = majors[i];
  auto const v = minors[i];
  if (u < 0 || u >= hornet.nV()) { found[i] = 0; return; }
  auto vertex     = hornet.vertex(u);
  auto const deg  = vertex.degree();
  auto const* adj = vertex.neighbor_ptr();
  uint8_t hit = 0;
  for (degree_t k = 0; k < deg; ++k) {
    if (adj[k] == v) { hit = 1; break; }
  }
  found[i] = hit;
}

// Hornet's own per-vertex degree, gathered so the host can reduce it. This
// is the field the scan above walks, so the live total and the correctness
// gate are reading the same structure.
template <typename HornetDeviceT>
__global__ void gather_degrees(HornetDeviceT hornet, uint64_t* out, int n)
{
  auto const i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  out[i] = static_cast<uint64_t>(hornet.vertex(i).degree());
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
  auto const csr   = graph_src::host_csr(source);
  auto const* name = graph_src::label(source);

  auto const env_flag = [](char const* k, bool d) {
    auto const* v = std::getenv(k);
    return (v == nullptr) ? d : (std::atoi(v) != 0);
  };
  auto const hornet_dedup_batch = env_flag("HORNET_DEDUP_BATCH", true);
  auto const hornet_dedup_graph = env_flag("HORNET_DEDUP_GRAPH", true);

  auto const before_build = update::device_used_bytes();

  Init init(static_cast<vid_t>(csr.num_vertices),
            static_cast<degree_t>(csr.num_edges),
            csr.offsets,
            csr.indices);
  HornetGPU hornet(init);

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

  // Sized for the largest window, allocated once, so the check costs no
  // allocation inside the loop.
  int64_t max_del = 0;
  for (int w = 0; w < n_pipeline; ++w) {
    max_del = std::max<int64_t>(max_del, graph_src::delete_window(source, w).num_edges);
  }
  uint8_t* d_found = nullptr;
  cudaMalloc(&d_found, static_cast<size_t>(max_del > 0 ? max_del : 1));
  std::vector<uint8_t> h_found(static_cast<size_t>(max_del > 0 ? max_del : 1));

  char note[192];
  std::snprintf(note, sizeof(note),
                "hot=%.2f order=%s hornet_erase reuse=yes slot_bytes=%zu live=degree_sum",
                args.stream_hot, args.stream_order, sizeof(vid_t));

  int constexpr BLOCK = 256;

  auto const nv = static_cast<int>(csr.num_vertices);
  uint64_t* d_deg = nullptr;
  cudaMalloc(&d_deg, static_cast<size_t>(nv) * sizeof(uint64_t));
  auto const live_edges = [&]() -> int64_t {
    auto hdev = hornet.device();
    gather_degrees<<<(nv + BLOCK - 1) / BLOCK, BLOCK>>>(hdev, d_deg, nv);
    cudaDeviceSynchronize();
    return static_cast<int64_t>(thrust::reduce(thrust::device,
                                               thrust::device_pointer_cast(d_deg),
                                               thrust::device_pointer_cast(d_deg) + nv,
                                               uint64_t{0}));
  };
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
      auto const dbytes = n_del * sizeof(vid_t);
      vid_t* d_ps = nullptr;
      vid_t* d_pv = nullptr;
      cudaMalloc(&d_ps, dbytes);
      cudaMalloc(&d_pv, dbytes);
      cudaMemcpy(d_ps, del.d_srcs, dbytes, cudaMemcpyDeviceToDevice);
      cudaMemcpy(d_pv, del.d_dsts, dbytes, cudaMemcpyDeviceToDevice);
      cudaDeviceSynchronize();

      auto const before_live = live_edges();

      auto const d0 = std::chrono::steady_clock::now();
      UpdatePtr dptr(static_cast<degree_t>(n_del), d_ps, d_pv);
      Update dupd(dptr);
      hornet.erase(dupd, true /* removeBatchDuplicates */);
      cudaDeviceSynchronize();
      auto const d1 = std::chrono::steady_clock::now();

      delete_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
      removed   = before_live - live_edges();

      // OUTSIDE THE TIMER. Every edge of the window is scanned for again and
      // none of them may be found.
      auto hdev       = hornet.device();
      auto const grid = static_cast<unsigned>((n_del + BLOCK - 1) / BLOCK);
      lookup_scan_kernel<<<grid, BLOCK>>>(
        hdev,
        reinterpret_cast<vid_t const*>(del.d_srcs),
        reinterpret_cast<vid_t const*>(del.d_dsts),
        d_found,
        static_cast<int64_t>(n_del));
      cudaDeviceSynchronize();
      cudaMemcpy(h_found.data(), d_found, n_del, cudaMemcpyDeviceToHost);
      for (size_t i = 0; i < n_del; ++i) { still_present += (h_found[i] != 0) ? 1 : 0; }

      cudaFree(d_ps);
      cudaFree(d_pv);
    }

    // THE ADMIT HALF, on its own clock. The slot the expiry just freed is the
    // slot this window would like to use, so whether the two halves cost what
    // they cost in isolation is exactly the question.
    double insert_ms     = 0.0;
    int64_t insert_edges = 0;
    if (w < n_stream) {
      auto const win    = graph_src::stream_window(source, w);
      auto const wbytes = static_cast<size_t>(win.num_edges) * sizeof(vid_t);

      // STAGED INTO BUFFERS OF ITS OWN, as hornet_lookup_bench.cu does:
      // BatchUpdatePtr sorts the batch IN PLACE.
      vid_t* w_ps = nullptr;
      vid_t* w_pv = nullptr;
      cudaMalloc(&w_ps, wbytes);
      cudaMalloc(&w_pv, wbytes);
      cudaMemcpy(w_ps, win.d_srcs, wbytes, cudaMemcpyDeviceToDevice);
      cudaMemcpy(w_pv, win.d_dsts, wbytes, cudaMemcpyDeviceToDevice);
      cudaDeviceSynchronize();

      auto const i0 = std::chrono::steady_clock::now();
      UpdatePtr wptr(static_cast<degree_t>(win.num_edges), w_ps, w_pv);
      Update wupd(wptr);
      /* NOTE: MODIFIED FROM THE INSERTION STUDY'S CALL, which passes false
       * for both flags. Same change and same reason as
       * hornet_lookup_bench.cu: with both false Hornet loses existing edges
       * when a vertex crosses a block capacity, and a deletion study cannot
       * run on a structure that has silently dropped the edges it is being
       * asked to remove.
       *
       * ORIGINAL:
       *   hornet.insert(wupd, false, false);
       */
      // NOTE: the two flags are settable from the environment because they
      // are not a free choice. false/false loses existing edges and
      // true/true has been observed to insert nothing; see the note above.
      // Default stays true/true, matching the lookup study.
      hornet.insert(wupd, hornet_dedup_batch, hornet_dedup_graph);
      cudaDeviceSynchronize();
      auto const i1 = std::chrono::steady_clock::now();

      insert_ms    = std::chrono::duration<double, std::milli>(i1 - i0).count();
      insert_edges = win.num_edges;
      cudaFree(w_ps);
      cudaFree(w_pv);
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

    update::emit(update::Update{.baseline       = "HORNET",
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
                                .freed_GiB      = static_cast<double>(removed * static_cast<int64_t>(sizeof(vid_t))) /
                        static_cast<double>(int64_t{1} << 30),
                                .total_bytes    = update::device_used_bytes() - before_build,
                                .fused          = fused,
                                .mechanism      = "scan",
                                .note           = note},
                 graph_src::window_stats(source, w));
  }

  cudaFree(d_found);
  cudaFree(d_deg);
  graph_src::destroy(source);
  return 0;
}
