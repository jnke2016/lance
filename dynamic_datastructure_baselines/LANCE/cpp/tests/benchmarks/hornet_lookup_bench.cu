/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Point lookup through an insertion pipeline, for Hornet. See lookup_report.h
 * for the protocol and the output contract.
 *
 * HORNET HAS NO POINT QUERY. HornetQuery.i.cuh offers max_degree, max_degree_id
 * and getCSR; none of them answers "is edge (u,v) present". So the query is a
 * linear scan of the vertex's block, one thread per query, which is the
 * capability the structure has rather than one this harness adds.
 *
 * A BINARY SEARCH IS NOT AVAILABLE, and the reason is worth stating because it
 * looks available. The base adjacency arrives in key order, since graph_source
 * hands every baseline a canonically sorted edge list, and Hornet's insert
 * does sort: `insert` calls `batch.preprocess`, whose first act is `sort()`.
 * But it sorts the BATCH and then calls `appendBatchEdges`, which appends it
 * to each vertex's block rather than merging it in order. After one window a
 * block is a sorted prefix followed by a sorted run, and a binary search over
 * the whole block returns false negatives on exactly the edges the pipeline
 * just inserted.
 *
 * AND HORNET SHIPS NO WAY TO FIX THAT. Its only sorting entry points are
 * getCSR(bool sortAdjacencyList) and getCOO(bool sortAdjacencyList), and
 * neither touches the structure: getCSR allocates a fresh COO of nE() edges
 * plus an offset array of nV()+1, flattens every block into it, and sorts the
 * COPY (HornetQuery.i.cuh:70-91). Obtaining a searchable Hornet therefore
 * means rebuilding the whole graph after every window, which defeats the
 * purpose of a dynamic structure and would measure a reconstructed static CSR
 * rather than Hornet. So there is one row here, scanning, and index_ms is 0.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/lookup_report.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include "benchmarks/hornet_compat.h"  // must precede Core/Hornet.cuh

#include <Core/Hornet.cuh>
#include <Device/Util/SafeCudaAPI.cuh>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

/*
 * xlib's error reporter, as in every other Hornet bench here: its definition
 * lives in a .cpp that cannot be compiled alone, and supplying the three
 * symbols is smaller than dragging in the file reader this harness replaces.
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

// NOTE: also from SafeCudaAPI.cpp, and declared at global scope there rather
// than inside xlib. xlib::DeviceProperty calls it to pick a device at runtime,
// so the insertion and scan benches define it too; without it this one fails
// to link on DeviceProperty::resident_blocks_per_SM.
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

// ONE THREAD PER QUERY, scanning the major's block to the first match. Early
// exit on a hit, so a hit costs half a degree on average and a miss costs the
// whole degree, which is the asymmetry the miss query set exists to expose.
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

}  // namespace

int main(int argc, char** argv)
{
  auto const args = bench::parse(argc, argv);

  auto* source = args.file ? graph_src::create_from_file(args.file, args.device, args.symmetrize)
                           : graph_src::create_rmat(
                               args.rmat_scale, args.rmat_edge_factor, args.device, args.symmetrize);
  auto const base  = graph_src::edges(source);
  auto const csr   = graph_src::host_csr(source);
  auto const* name = graph_src::label(source);

  auto const before_build = lookup::device_used_bytes();

  Init init(static_cast<vid_t>(csr.num_vertices),
            static_cast<degree_t>(csr.num_edges),
            csr.offsets,
            csr.indices);
  HornetGPU hornet(init);

  auto const pcts    = scanning::parse_pcts(args.pcts);
  auto const slices  = scanning::plan(pcts, args.windows, args.stream_hot, source);

  auto const mix  = (std::strcmp(args.lookup_mix, "hits") == 0)   ? graph_src::QueryMix::hits
                    : (std::strcmp(args.lookup_mix, "misses") == 0) ? graph_src::QueryMix::misses
                                                                    : graph_src::QueryMix::mixed;
  auto const draw = (std::strcmp(args.lookup_draw, "vertex") == 0)
                      ? graph_src::QueryDraw::vertex_uniform
                      : graph_src::QueryDraw::edge_uniform;
  auto const n_q = graph_src::query_init(source, mix, draw, args.queries, 20260929u);
  if (n_q <= 0) {
    std::fprintf(stderr, "no queries generated\n");
    graph_src::destroy(source);
    return 1;
  }
  auto const q     = graph_src::queries(source);
  auto const* h_want = graph_src::host_query_expected(source);

  // vid_t is int and graph_source hands back int32_t, the same width, so the
  // query arrays are used directly rather than copied.
  auto const* d_majors = reinterpret_cast<vid_t const*>(q.d_srcs);
  auto const* d_minors = reinterpret_cast<vid_t const*>(q.d_dsts);

  uint8_t* d_found = nullptr;
  cudaMalloc(&d_found, static_cast<size_t>(n_q));
  std::vector<uint8_t> h_found(static_cast<size_t>(n_q));

  int64_t expect_found = 0;
  for (int64_t i = 0; i < n_q; ++i) { expect_found += (h_want[i] != 0) ? 1 : 0; }

  char note[160];
  std::snprintf(note, sizeof(note), "queries=%lld", static_cast<long long>(n_q));

  int constexpr BLOCK = 256;
  auto const grid     = static_cast<unsigned>((n_q + BLOCK - 1) / BLOCK);

  int64_t cum = 0;
  for (auto const& sl : slices) {
    auto const win = graph_src::stream_window(source, sl.w);

    // STAGED INTO BUFFERS OF ITS OWN, as hornet_insert_bench.cu does and for
    // the same reason: BatchUpdatePtr takes non-const pointers because insert
    // calls batch.preprocess, whose first act is to sort the batch IN PLACE.
    // Handing it graph_source's window let Hornet reorder the edge list every
    // other baseline reads, and it cost correctness: 0.019% of the hits came
    // back absent, in proportion to the batch size. The copy is outside the
    // timer, so Hornet's insertion time is unchanged.
    vid_t* w_ps = nullptr;
    vid_t* w_pv = nullptr;
    auto const wbytes = static_cast<size_t>(sl.count) * sizeof(vid_t);
    cudaMalloc(&w_ps, wbytes);
    cudaMalloc(&w_pv, wbytes);
    cudaMemcpy(w_ps, win.d_srcs, wbytes, cudaMemcpyDeviceToDevice);
    cudaMemcpy(w_pv, win.d_dsts, wbytes, cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();

    auto const w0 = std::chrono::steady_clock::now();
    UpdatePtr wptr(static_cast<degree_t>(sl.count), w_ps, w_pv);
    Update wupd(wptr);
    /* NOTE: MODIFIED FROM THE INSERTION STUDY'S CALL, which passes false for
     * both flags so that Hornet is not charged for a duplicate probe the
     * other systems do not run.
     *
     * Reason: with both false, Hornet LOSES EXISTING EDGES. Measured here at
     * scale 20, 1%: 33 of 65536 hit queries came back absent, and every one
     * of them was present in Hornet before the window was inserted, so the
     * insert destroyed them. The adjacency shows how. A vertex with base
     * degree 14 and three new edges reads
     *
     *     0 0 0 0 0 0 0 0 0 0 0 0 0 0 6674 65536 264996
     *
     * The first 14 slots, exactly the old degree, are zero and the three new
     * edges follow. Crossing a block capacity moves the neighbour list to a
     * larger block and the old neighbours are not carried over. The count of
     * affected queries is proportional to the batch size, about 0.019% of the
     * inserted edges, which is why the scan study's edge totals still add up:
     * the degree is right, the contents are not.
     *
     * With both flags true the same cells report wrong=0, and insertion was
     * not slower in this measurement (4.65 ms against 6.82 ms), so the fair
     * comparison argument does not apply. A lookup study cannot run on a
     * structure that answers absent for edges it was given.
     *
     * ORIGINAL:
     *   hornet.insert(wupd, false, false);
     */
    hornet.insert(wupd, true /* removeBatchDuplicates */, true /* removeGraphDuplicates */);
    cudaDeviceSynchronize();
    auto const w1 = std::chrono::steady_clock::now();
    cum += sl.count;
    auto const insert_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();

    auto hdev = hornet.device();

    // NO INDEX. Nothing can be rebuilt without rebuilding the graph.
    // ONE UNTIMED PASS FIRST; see lookup_report.h.
    lookup_scan_kernel<<<grid, BLOCK>>>(hdev, d_majors, d_minors, d_found, n_q);
    cudaDeviceSynchronize();

    auto const t0 = std::chrono::steady_clock::now();
    lookup_scan_kernel<<<grid, BLOCK>>>(hdev, d_majors, d_minors, d_found, n_q);
    cudaDeviceSynchronize();
    auto const t1 = std::chrono::steady_clock::now();

    // OUTSIDE THE TIMER.
    cudaMemcpy(h_found.data(), d_found, static_cast<size_t>(n_q), cudaMemcpyDeviceToHost);
    int64_t n_found = 0, wrong = 0;
    for (int64_t i = 0; i < n_q; ++i) {
      n_found += (h_found[i] != 0) ? 1 : 0;
      wrong += (h_found[i] != h_want[i]) ? 1 : 0;
    }
    lookup::emit(lookup::Lookup{
      "HORNET", name, sl.pct, sl.w, sl.n_windows,
      base.num_vertices, base.num_edges, sl.count, cum,
      insert_ms, 0.0,
      std::chrono::duration<double, std::milli>(t1 - t0).count(),
      n_q, n_found, expect_found, wrong,
      lookup::device_used_bytes() - before_build,
      args.lookup_mix, args.lookup_draw, "scan", note});
  }

  cudaFree(d_found);
  graph_src::destroy(source);
  return 0;
}
