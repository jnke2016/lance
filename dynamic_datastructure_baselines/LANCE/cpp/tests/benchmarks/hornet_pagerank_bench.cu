/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * PageRank through an insertion pipeline, for Hornet. See pagerank_report.h for
 * the protocol and the output contract, and hornet_scan_bench.cu for the
 * pipeline, which this file copies so the two studies drive one insertion.
 *
 * THE OPERATORS ARE HORNET'S OWN FILE, INCLUDED UNMODIFIED. PageRankOperators.cuh
 * is the algorithm: the seed, the per-vertex contribution, the push, the damping
 * and the L1 reduction are all in there and none of it is rewritten here. What
 * this file does not use is StaticPageRank itself, because that derives from
 * StaticAlgorithm in HornetAlg.hpp, which pulls in xlib's GraphStd and with it
 * StructureProp, defined in sources this target does not build. It is the same
 * reason hornet_scan_bench.cu takes only the primitives it needs. So PrData is
 * declared here exactly as PageRank.cuh declares it, the arrays are allocated as
 * StaticPageRank::Init allocates them, and the loop below is
 * StaticPageRank::run() statement for statement, minus its two printfs.
 *
 * PUSH, WHICH THE FLAG CALLS isUndirected. Hornet ships both operators and
 * selects between them on a bool named for undirected graphs, where the two
 * agree. This study's R-MAT is directed and stored as out-neighbours, so the
 * push operator is the one that computes PageRank on the graph as given; the
 * pull operator would compute it on the reverse. AddContribuitionsPush is
 * therefore named directly rather than going through the flag.
 *
 * THE INDEX IS THE BALANCER, as in the scan study. load_balancing::BinarySearch
 * is built from the graph and handed to forAllEdges, the same job LANCE's block
 * list does, and it is rebuilt after every window rather than hoisted out.
 *
 * NO DANGLING REDISTRIBUTION. ComputeContribuitionPerVertex gives a degree-zero
 * vertex a contribution of 0 and nothing reclaims its rank, so the vector does
 * not sum to one. That is Hornet's formulation, not an omission here, and it is
 * why this baseline needs its own reference; see pagerank_verify.h.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/pagerank_report.h"
#include "benchmarks/pagerank_verify.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include "benchmarks/hornet_compat.h"  // must precede Core/Hornet.cuh

#include <Core/Hornet.cuh>

#include <BasicTypes.hpp>
#include <HostDeviceVar.cuh>
#include <LoadBalancing/BinarySearch.cuh>
#include <Operator++.cuh>
#include <StandardAPI.hpp>

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/transform.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace xlib {
namespace detail {

// See hornet_footprint_bench.cu for why these are defined here.
void cudaErrorHandler(cudaError_t error,
                      char const* error_message,
                      char const* file,
                      int line,
                      char const* func_name)
{
  if (error == cudaSuccess) { return; }
  std::fprintf(stderr,
               "CUDA error: %s %s\n  at %s:%d in %s\n",
               cudaGetErrorString(error),
               error_message,
               file,
               line,
               func_name);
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

namespace hornets_nest {

using vid_t     = int;
using degree_t  = int;
using Init      = hornet::HornetInit<vid_t>;
using HornetGPU = hornet::gpu::Hornet<vid_t>;
using UpdatePtr = hornet::BatchUpdatePtr<vid_t, hornet::EMPTY, hornet::DeviceType::DEVICE>;
using Update    = hornet::gpu::BatchUpdate<vid_t>;

using pr_t = float;

// VERBATIM FROM hornetsnest/include/Static/PageRank/PageRank.cuh. Declared here
// rather than included because that header includes HornetAlg.hpp; see the file
// comment. PageRankOperators.cuh below is the real file and needs this name.
struct PrData {
  pr_t* prev_pr;
  pr_t* curr_pr;
  pr_t* abs_diff;

  pr_t* reduction_out;
  pr_t* contri;

  int iteration;
  int iteration_max;
  int nV;
  pr_t threshold;
  pr_t damp;
  pr_t normalized_damp;
};

}  // namespace hornets_nest

// Hornet's operators, unmodified. IPDPS_INC_hornet carries the directory.
#include <PageRankOperators.cuh>

namespace hornets_nest {
namespace {

struct pack_t {
  __device__ uint64_t operator()(thrust::tuple<vid_t, vid_t> t) const
  {
    return (static_cast<uint64_t>(static_cast<uint32_t>(thrust::get<0>(t))) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(thrust::get<1>(t)));
  }
};

// Every edge the structure yields, packed the way `given` is packed, so the two
// multisets can be compared directly.
//
// This exists because Hornet is the one baseline here whose rank disagreement
// turned out not to be arithmetic. See the note next to the check itself.
struct TakePairs {
  uint64_t* out;
  unsigned long long* cursor;
  OPERATOR(Vertex& src, Edge& edge)
  {
    auto const at = atomicAdd(cursor, 1ull);
    out[at] = (static_cast<uint64_t>(static_cast<uint32_t>(src.id())) << 32) |
              static_cast<uint64_t>(static_cast<uint32_t>(edge.dst_id()));
  }
};

// LOAD-BALANCER PROBE operator. An empty edge body, so forAllEdges(..., lb)
// pays only the balancer's own cost: deriving the thread->edge assignment by
// binary search on the degree prefix sum, and enumerating the edges. This is
// the per-pass cost Hornet re-pays every PageRank iteration because it holds no
// materialised work list; see the timed loop in main. Kept non-trivial enough
// (touching the edge) that the dispatch is not optimised away.
struct NoOpEdge {
  unsigned long long* sink;
  OPERATOR(Vertex& src, Edge& edge)
  {
    if (edge.dst_id() == static_cast<vid_t>(-1)) { atomicAdd(sink, 1ull); }
  }
};

}  // namespace
}  // namespace hornets_nest

using namespace hornets_nest;

int main(int argc, char** argv)
{
  auto const args = bench::parse(argc, argv);

  auto* source = args.file ? graph_src::create_from_file(args.file, args.device, args.symmetrize)
                           : graph_src::create_rmat(
                               args.rmat_scale, args.rmat_edge_factor, args.device, args.symmetrize);
  graph_src::set_batch_gamma(source, args.batch_gamma);
  graph_src::set_stream_shape(source, graph_src::parse_stream_shape(args.stream_shape));
  auto const csr   = graph_src::host_csr(source);
  auto const* name = graph_src::label(source);

  auto const before_build = pagerank::device_used_bytes();

  Init init(static_cast<vid_t>(csr.num_vertices),
            static_cast<degree_t>(csr.num_edges),
            csr.offsets,
            csr.indices);
  HornetGPU hornet(init);
  cudaDeviceSynchronize();

  auto const n_v = static_cast<size_t>(csr.num_vertices);

  // StaticPageRank::Init's allocations, nV + 1 as it sizes them, once rather
  // than per window since the vertex count does not change.
  HostDeviceVar<PrData> hd;
  gpu::allocate(hd().prev_pr, hornet.nV() + 1);
  gpu::allocate(hd().curr_pr, hornet.nV() + 1);
  gpu::allocate(hd().abs_diff, hornet.nV() + 1);
  gpu::allocate(hd().contri, hornet.nV() + 1);
  gpu::allocate(hd().reduction_out, 1);
  hd().nV = hornet.nV();

  // setInputParameters, with Hornet's shipped threshold of 0.001. It is an
  // absolute L1 change over the whole rank vector, which is not the unit any
  // other baseline stops on; see bench_args.h.
  hd().iteration_max   = args.pr_max_iter;
  hd().threshold       = static_cast<pr_t>(bench::pr_threshold_or(args, 0.001));
  hd().damp            = static_cast<pr_t>(args.pr_delta);
  hd().normalized_damp = (1.0f - hd().damp) / static_cast<float>(hornet.nV());
  hd().iteration       = 0;

  char note[200];
  std::snprintf(note, sizeof(note),
                "dynamic; push; damp=%.2f threshold=%.1e max_iter=%d; runs exactly "
                "max_iter, no early stop; dangling rank dropped; balancer rebuilt per window",
                double(hd().damp), double(hd().threshold), hd().iteration_max);

  // StaticPageRank::run(), statement for statement. `lb` is passed in because
  // it is rebuilt per window and charged as index_ms.
  auto const run = [&](load_balancing::BinarySearch& lb) {
    forAllnumV(hornet, InitOperator{hd});
    int it       = 0;
    pr_t h_out   = hd().threshold + 1;
    /* NOTE: the threshold test is not the exit. Every baseline runs exactly
     * iteration_max. The host copy of the residual stays, so a pass still
     * pays for it. ORIGINAL:
     *   while (it < hd().iteration_max && h_out > hd().threshold) {
     */
    while (it < hd().iteration_max) {
      forAllnumV(hornet, ResetCurr{hd});
      forAllVertices(hornet, ComputeContribuitionPerVertex{hd});
      forAllEdges(hornet, AddContribuitionsPush{hd}, lb);
      forAllnumV(hornet, DampAndDiffAndCopy{hd});
      forAllnumV(hornet, Sum{hd});
      hd.sync();
      host::copyFromDevice(hd().reduction_out, h_out);
      ++it;
    }
    return it;
  };

  // Every edge handed to the structure, so the ranks can be checked against a
  // reference over the same edges. Only under --verify.
  thrust::device_vector<uint64_t> given;
  if (args.verify) {
    given.resize(static_cast<size_t>(csr.num_edges));
    thrust::device_vector<vid_t> s(csr.num_edges), d(csr.num_edges);
    std::vector<vid_t> hs(csr.num_edges);
    for (int64_t v = 0; v < csr.num_vertices; ++v) {
      for (auto i = csr.offsets[v]; i < csr.offsets[v + 1]; ++i) {
        hs[i] = static_cast<vid_t>(v);
      }
    }
    thrust::copy(hs.begin(), hs.end(), s.begin());
    thrust::copy(csr.indices, csr.indices + csr.num_edges, d.begin());
    thrust::transform(thrust::make_zip_iterator(s.begin(), d.begin()),
                      thrust::make_zip_iterator(s.end(), d.end()),
                      given.begin(), pack_t{});
  }

  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  int64_t cum = 0;
  for (auto const& sl : slices) {
    auto const win    = graph_src::host_stream_window(source, sl.w);
    auto const n_win  = win.num_edges;
    vid_t* d_ws       = nullptr;
    vid_t* d_wd       = nullptr;
    auto const wbytes = static_cast<size_t>(n_win) * sizeof(vid_t);
    cudaMalloc(&d_ws, wbytes);
    cudaMalloc(&d_wd, wbytes);
    cudaMemcpy(d_ws, win.h_srcs, wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wd, win.h_dsts, wbytes, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    // RECORDED FROM THE GENERATOR'S OWN ARRAYS, AND BEFORE THE INSERT. Hornet
    // is the only baseline here whose insert takes the caller's arrays as the
    // batch itself rather than copying them, and it PERMUTES THEM IN PLACE: it
    // sorts the batch, and d_ws and d_wd do not come back paired the way they
    // went in. Building the expected edge list from d_ws and d_wd afterwards
    // therefore recorded scrambled pairs, which showed up as 2234 of 3.8 M
    // edges apparently arriving at the wrong destination at scale 18, varying
    // run to run, and nothing at all below scale 17 where the batch is small
    // enough that the sort leaves it alone. win.h_srcs and win.h_dsts are the
    // generator's, Hornet never sees them, and they are read before the call
    // regardless.
    //
    // The scan study could not have caught this: it checks how many edges the
    // traversal yields, and a permutation of the batch changes no count.
    if (args.verify) {
      auto const at = given.size();
      std::vector<uint64_t> h(static_cast<size_t>(n_win));
      for (int64_t i = 0; i < n_win; ++i) {
        h[i] = (static_cast<uint64_t>(static_cast<uint32_t>(win.h_srcs[i])) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(win.h_dsts[i]));
      }
      given.resize(at + static_cast<size_t>(n_win));
      thrust::copy(h.begin(), h.end(), given.begin() + at);
    }

    auto const w0 = std::chrono::steady_clock::now();
    UpdatePtr wptr(static_cast<degree_t>(n_win), d_ws, d_wd);
    Update wupd(wptr);
    hornet.insert(wupd, false /* removeBatchDuplicates */, false /* removeGraphDuplicates */);
    cudaDeviceSynchronize();
    auto const w1 = std::chrono::steady_clock::now();
    cum += n_win;

    // INDEX. The balancer alone, which is what Hornet must build before it can
    // traverse, exactly as the scan study charges it.
    auto const i0 = std::chrono::steady_clock::now();
    load_balancing::BinarySearch lb(hornet);
    cudaDeviceSynchronize();
    auto const i1 = std::chrono::steady_clock::now();

    // ONE UNTIMED PASS FIRST, for the reason the scan bench gives: the first
    // pass over a grown structure pays for pulling it into L2, and here that
    // would land entirely on the first iteration.
    (void)run(lb);
    cudaDeviceSynchronize();

    auto const p0    = std::chrono::steady_clock::now();
    auto const iters = run(lb);
    cudaDeviceSynchronize();
    auto const p1 = std::chrono::steady_clock::now();

    // LOAD-BALANCER PROBE. index_ms above charges only building `lb` once; but
    // Hornet re-runs the balanced traversal every iteration (forAllEdges(...,lb)
    // inside run), because nothing is materialised. Here we time that recurring
    // cost directly: the same iteration_max passes with a no-op edge operator,
    // so the result is balancer + edge-dispatch alone, measured as it is paid.
    // One untimed warmup pass, matching the walk's.
    thrust::device_vector<unsigned long long> d_lb_sink(1, 0ull);
    NoOpEdge noop{thrust::raw_pointer_cast(d_lb_sink.data())};
    forAllEdges(hornet, noop, lb);
    cudaDeviceSynchronize();
    auto const lb0 = std::chrono::steady_clock::now();
    for (int it = 0; it < hd().iteration_max; ++it) { forAllEdges(hornet, noop, lb); }
    cudaDeviceSynchronize();
    auto const lb1    = std::chrono::steady_clock::now();
    auto const lb_ms  = std::chrono::duration<double, std::milli>(lb1 - lb0).count();
    std::printf("LBPROBE baseline=Hornet graph=\"%s\" pct=%.3f w=%d iters=%d "
                "index_ms=%.3f lb_ms=%.3f lb_ms_per_iter=%.4f\n",
                name, sl.pct, sl.w, hd().iteration_max,
                std::chrono::duration<double, std::milli>(i1 - i0).count(),
                lb_ms, lb_ms / hd().iteration_max);
    std::fflush(stdout);

    // Untimed from here down.
    auto const ranked =
      pagerank::ranked(thrust::device_pointer_cast(hd().curr_pr), n_v);

    int verified   = -1;
    double rel_err = -1.0;
    int ref_iters  = -1;
    char const* note = "";
    char buf[96]     = {0};
    if (args.verify) {
      std::vector<uint64_t> h_edges(given.size());
      thrust::copy(given.begin(), given.end(), h_edges.begin());
      std::vector<pr_t> h_got(n_v);
      cudaMemcpy(h_got.data(), hd().curr_pr, n_v * sizeof(pr_t), cudaMemcpyDeviceToHost);

      ref_iters      = 0;
      auto const ref = pagerank::reference_damped_l1(
        h_edges, csr.num_vertices, hd().damp, hd().threshold, hd().iteration_max,
        false /* push */, &ref_iters);
      rel_err  = pagerank::max_rel_err(h_got, ref);
      verified = pagerank::verdict(iters, ref_iters, rel_err,
                                   pagerank::Params{}.tolerance);

      // THE EDGES AND NOT ONLY THE RANKS, because on this baseline the ranks
      // were once wrong for a reason that had nothing to do with arithmetic.
      //
      // Hornet's ranks disagreed with the reference by 46% at scale 18 while
      // iterating exactly as many times as the reference. The structure did
      // not hold the edge multiset it was handed: xlib sizes the grid for
      // appendBatchEdgesKernel on the host and the work per block inside the
      // kernel, from two copies of one formula that disagree on this GPU, so
      // the last 4% of every block's share of a batch was never written. The
      // degrees are set before the append, so they and the total edge count
      // stayed right and no count check could see it. Fixed in xlib; the note
      // on DeviceProperty::smem_per_block in DeviceProperties.i.cuh has the
      // arithmetic.
      //
      // The check stays because that is the failure a rank comparison alone
      // reports as a 46% numerical error, sending the reader after a
      // formulation difference that does not exist.
      thrust::device_vector<uint64_t> d_pairs(h_edges.size(), 0ull);
      thrust::device_vector<unsigned long long> d_cur(1, 0ull);
      forAllEdges(hornet,
                  TakePairs{thrust::raw_pointer_cast(d_pairs.data()),
                            thrust::raw_pointer_cast(d_cur.data())},
                  lb);
      cudaDeviceSynchronize();
      std::vector<uint64_t> got_pairs(h_edges.size());
      thrust::copy(d_pairs.begin(), d_pairs.end(), got_pairs.begin());
      auto want_pairs = h_edges;
      std::sort(got_pairs.begin(), got_pairs.end());
      std::sort(want_pairs.begin(), want_pairs.end());
      int64_t bad_edges = 0;
      for (size_t i = 0; i < want_pairs.size(); ++i) {
        if (got_pairs[i] != want_pairs[i]) { ++bad_edges; }
      }

      // A rank mismatch on top of an edge mismatch says nothing about the
      // arithmetic, so say which one it is rather than leaving a bare zero.
      if (bad_edges != 0) {
        std::snprintf(buf, sizeof(buf), "insert-misplaced-%lld-of-%zu-edges",
                      static_cast<long long>(bad_edges), want_pairs.size());
        note     = buf;
        verified = 0;
      }
    }

    pagerank::emit(pagerank::Run{
      "Hornet", name, sl.pct, sl.w, sl.n_windows,
      csr.num_vertices, csr.num_edges, n_win, cum,
      std::chrono::duration<double, std::milli>(w1 - w0).count(),
      std::chrono::duration<double, std::milli>(i1 - i0).count(),
      std::chrono::duration<double, std::milli>(p1 - p0).count(),
      iters, ranked, csr.num_vertices, csr.num_edges + cum,
      pagerank::device_used_bytes() - before_build, verified, rel_err, ref_iters,
      "hornet-l1-push", note});

    cudaFree(d_ws);
    cudaFree(d_wd);
  }

  gpu::free(hd().prev_pr);
  gpu::free(hd().curr_pr);
  gpu::free(hd().abs_diff);
  gpu::free(hd().contri);
  gpu::free(hd().reduction_out);

  graph_src::destroy(source);
  return 0;
}
