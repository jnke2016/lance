/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * PageRank through an insertion pipeline, for GPMA. See pagerank_report.h for
 * the protocol and the output contract, and gpma_scan_bench.cu for the
 * pipeline, which this file copies so the two studies drive one insertion.
 *
 * THE KERNEL IS GPMA's OWN, UNMODIFIED. Every floating-point operation below
 * happens inside gpma_pr.cuh: pagerank_one_iteration dispatches to their
 * templated SpMV kernel, and the convergence test is their thrust reduction.
 * What is written out here rather than calling gpma_pr is the host driver
 * around those two, because gpma_pr is one function that does the index build
 * and the iteration together and this study reports them separately. The lines
 * are gpma_pr's, in gpma_pr's order, with a timer between the two halves.
 *
 * THE INDEX IS A HOST ROUND TRIP, AND IT IS THE INTERESTING NUMBER HERE.
 * gpma_pr needs an array of per-column in-degrees, and it builds it by copying
 * row_offset, keys and values to the HOST, running a nested loop over every
 * edge in serial, and copying the result back. Not a kernel, not a prepass on
 * the device: three device-to-host transfers of the whole structure and a
 * single-threaded pass over it, once per call. That is what `index_ms` is, and
 * separating it from `pr_ms` is the only way the iteration cost is visible at
 * all, since at these scales the round trip dominates.
 *
 * THE RECURRENCE IS NOT PAGERANK AS THE OTHER BASELINES COMPUTE IT, and this
 * matters more than the timing. Four differences, all of them theirs:
 *
 *  - the seed is 1.0 at every vertex, not 1/V;
 *  - the additive term is (1 - q) flat, not (1 - q)/V, so the vector is scaled
 *    by roughly V relative to a normalised PageRank;
 *  - the walk reads out-neighbours but divides by the IN-degree of the
 *    neighbour, which is PageRank on the reversed graph;
 *  - it stops when the L2 distance between the two buffers, each L2-normalised
 *    first, falls to or below PR_THRES, which is 0.001. That is a test on the
 *    DIRECTION of the rank vector rather than on its values, which is the
 *    eigenvector reading of PageRank rather than the random-walk one.
 *
 * Both buffers are seeded to 1.0, so the first iteration's test compares the
 * new vector against the seed. See pagerank_verify.h for the reference.
 *
 * THE LOOP HAS NO ITERATION BOUND. gpma_pr's `do { } while (norm2 > PR_THRES)`
 * cannot exit any other way. --pr_max_iter is applied here as a bound so a
 * non-converging window ends the run instead of hanging, and `iters` reaching
 * it exactly is how that shows.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/pagerank_report.h"
#include "benchmarks/pagerank_verify.h"
#include "benchmarks/scan_stages.h"
#include "benchmarks/scan_verify.h"
#include "utilities/graph_source.h"

#include "gpma.cuh"
#include "gpma_pr.cuh"

#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

__global__ void pack_kernel(int32_t const* srcs, int32_t const* dsts, KEY_TYPE* keys, int64_t n)
{
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    keys[i] = (static_cast<KEY_TYPE>(srcs[i]) << 32) | static_cast<KEY_TYPE>(dsts[i]);
  }
}

DEV_VEC_KEY packed(int32_t const* s, int32_t const* d, int64_t n)
{
  DEV_VEC_KEY keys(static_cast<size_t>(n));
  pack_kernel<<<1024, 256>>>(s, d, thrust::raw_pointer_cast(keys.data()), n);
  cudaDeviceSynchronize();
  return keys;
}

// The live-slot test gpma_pr's own kernel applies, which is not the one the
// scan study applies. gpma_csr_spmv_pr_kernel keeps a slot when
// `COL_IDX_NONE != (key & COL_IDX_NONE) && value != VALUE_NONE`, so it drops
// the per-vertex row walls, whose low word is COL_IDX_NONE, and keeps
// everything else. It does NOT test for KEY_MAX, which is what the scan study
// has to exclude separately. This is used only for the edge count reported
// beside the rate, so that the count describes the slots the iteration read.
__global__ void live_pr_kernel(SIZE_TYPE const* row_offset,
                               KEY_TYPE const* keys,
                               VALUE_TYPE const* values,
                               SIZE_TYPE rows,
                               unsigned long long* n_out)
{
  unsigned long long cnt = 0;
  for (SIZE_TYPE row = blockIdx.x; row < rows; row += gridDim.x) {
    for (auto i = row_offset[row] + threadIdx.x; i < row_offset[row + 1]; i += blockDim.x) {
      auto const col = static_cast<SIZE_TYPE>(keys[i] & COL_IDX_NONE);
      if (col != static_cast<SIZE_TYPE>(COL_IDX_NONE) && values[i] != VALUE_NONE) { ++cnt; }
    }
  }
  atomicAdd(n_out, cnt);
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

  auto base_keys = packed(base.d_srcs, base.d_dsts, base.num_edges);
  DEV_VEC_VALUE base_vals(static_cast<size_t>(base.num_edges), 1);

  auto const before_build = pagerank::device_used_bytes();

  GPMA gpma;
  init_csr_gpma(gpma, static_cast<SIZE_TYPE>(base.num_vertices));
  cudaDeviceSynchronize();
  update_gpma(gpma, base_keys, base_vals);
  cudaDeviceSynchronize();

  auto const rows = static_cast<SIZE_TYPE>(gpma.row_num);
  auto const q    = static_cast<VALUE_TYPE>(args.pr_delta);
  auto const thres = bench::pr_threshold_or(args, PR_THRES);

  char note[220];
  std::snprintf(note, sizeof(note),
                "dynamic; pull over out-neighbours divided by in-degree; q=%.2f "
                "thres=%.1e max_iter=%d; seed 1.0; teleport (1-q) flat; runs exactly "
                "max_iter, no early stop; index is a host round trip",
                double(q), thres, args.pr_max_iter);

  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  // Every edge handed to the structure, so the ranks can be checked against a
  // reference over the same edges. Only under --verify.
  thrust::device_vector<uint64_t> given;
  if (args.verify) {
    given.resize(static_cast<size_t>(base.num_edges));
    thrust::transform(thrust::device,
                      base.d_srcs, base.d_srcs + base.num_edges, base.d_dsts,
                      given.begin(), scanning::pack_t{});
  }

  int64_t cum = 0;
  for (auto const& sl : slices) {
    auto const win   = graph_src::stream_window(source, sl.w);
    auto const n_win = win.num_edges;
    auto w_keys      = packed(win.d_srcs, win.d_dsts, n_win);
    DEV_VEC_VALUE w_vals(static_cast<size_t>(n_win), 1);
    cudaDeviceSynchronize();

    auto const w0 = std::chrono::steady_clock::now();
    update_gpma(gpma, w_keys, w_vals);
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

    // INDEX. gpma_pr's lp build, line for line: three transfers to the host, a
    // serial nested loop over every slot, and one transfer back.
    auto const i0 = std::chrono::steady_clock::now();
    thrust::host_vector<SIZE_TYPE> h_row_offset = gpma.row_offset;
    thrust::host_vector<KEY_TYPE> h_keys        = gpma.keys;
    thrust::host_vector<VALUE_TYPE> h_values    = gpma.values;
    thrust::host_vector<VALUE_TYPE> h_lp(rows, 0.0);
    cudaDeviceSynchronize();
    for (SIZE_TYPE i = 0; i < rows; i++) {
      for (auto j = h_row_offset[i]; j < h_row_offset[i + 1]; j++) {
        KEY_TYPE key     = h_keys[j];
        VALUE_TYPE value = h_values[j];
        SIZE_TYPE col_idx = key & COL_IDX_NONE;
        if (COL_IDX_NONE != col_idx && value != VALUE_NONE) { h_lp[col_idx] += 1.0; }
      }
    }
    DEV_VEC_VALUE d_lp;
    d_lp = h_lp;
    cudaDeviceSynchronize();
    auto const i1 = std::chrono::steady_clock::now();

    auto const nnz_num          = static_cast<SIZE_TYPE>(gpma.get_size());
    auto const avg_nnz_per_row  = nnz_num / rows;

    // gpma_pr's iteration, with the buffers it allocates and seeds.
    DEV_VEC_VALUE pr[2], norm_pr[2];
    pr[0].resize(rows, 1);
    pr[1].resize(rows, 1);
    norm_pr[0].resize(rows);
    norm_pr[1].resize(rows);
    DEV_VEC_VALUE dist(rows);

    auto const iterate = [&](int bound) {
      thrust::fill(pr[0].begin(), pr[0].end(), 1.0);
      thrust::fill(pr[1].begin(), pr[1].end(), 1.0);
      int cnt = 0;
      double norm2 = 0.0;
      do {
        pagerank_one_iteration(RAW_PTR(gpma.row_offset), RAW_PTR(gpma.keys),
                               RAW_PTR(gpma.values), rows, RAW_PTR(d_lp), q,
                               RAW_PTR(pr[cnt % 2]), RAW_PTR(pr[(cnt + 1) % 2]),
                               avg_nnz_per_row);
        cnt++;

        double mod1 = std::sqrt(thrust::transform_reduce(
          pr[0].begin(), pr[0].end(), square<double>(), 0.0, thrust::plus<double>()));
        double mod2 = std::sqrt(thrust::transform_reduce(
          pr[1].begin(), pr[1].end(), square<double>(), 0.0, thrust::plus<double>()));

        thrust::constant_iterator<double> ci_mod1(mod1);
        thrust::constant_iterator<double> ci_mod2(mod2);

        thrust::transform(pr[0].begin(), pr[0].end(), ci_mod1, norm_pr[0].begin(),
                          thrust::divides<double>());
        thrust::transform(pr[1].begin(), pr[1].end(), ci_mod2, norm_pr[1].begin(),
                          thrust::divides<double>());

        thrust::transform(norm_pr[0].begin(), norm_pr[0].end(), norm_pr[1].begin(),
                          dist.begin(), thrust::minus<double>());
        norm2 = std::sqrt(thrust::transform_reduce(
          dist.begin(), dist.end(), square<double>(), 0.0, thrust::plus<double>()));
      /* NOTE: norm2 is not the exit. Every baseline runs exactly the bound,
       * which is --pr_max_iter. The L2 distance is still computed. ORIGINAL:
       *   } while (norm2 > thres && cnt < bound);
       */
      } while (cnt < bound);
      cudaDeviceSynchronize();
      return cnt;
    };

    // ONE UNTIMED PASS FIRST, for the reason the scan bench gives: the first
    // pass over a grown array pays for pulling it into L2.
    (void)iterate(args.pr_max_iter);

    auto const p0    = std::chrono::steady_clock::now();
    auto const iters = iterate(args.pr_max_iter);
    cudaDeviceSynchronize();
    auto const p1 = std::chrono::steady_clock::now();

    // Untimed from here down. gpma_pr returns pr[cnt % 2], the buffer the last
    // iteration wrote.
    auto const& out = pr[iters % 2];
    auto const ranked = pagerank::ranked(out.begin(), static_cast<size_t>(rows));

    thrust::device_vector<unsigned long long> acc(1, 0ULL);
    live_pr_kernel<<<65535, 32>>>(RAW_PTR(gpma.row_offset), RAW_PTR(gpma.keys),
                                  RAW_PTR(gpma.values), rows,
                                  thrust::raw_pointer_cast(acc.data()));
    cudaDeviceSynchronize();
    auto const live_edges = static_cast<int64_t>(acc[0]);

    int verified   = -1;
    double rel_err = -1.0;
    int ref_iters  = -1;
    if (args.verify) {
      std::vector<uint64_t> h_edges(given.size());
      thrust::copy(given.begin(), given.end(), h_edges.begin());
      std::vector<VALUE_TYPE> h_got(static_cast<size_t>(rows));
      thrust::copy(out.begin(), out.end(), h_got.begin());

      ref_iters      = 0;
      auto const ref = pagerank::reference_gpma(h_edges, base.num_vertices, q, thres,
                                                args.pr_max_iter, &ref_iters);
      rel_err  = pagerank::max_rel_err(h_got, ref);
      verified = pagerank::verdict(iters, ref_iters, rel_err,
                                   pagerank::Params{}.tolerance);
    }

    pagerank::emit(pagerank::Run{
      "GPMA", name, sl.pct, sl.w, sl.n_windows,
      base.num_vertices, base.num_edges, n_win, cum,
      std::chrono::duration<double, std::milli>(w1 - w0).count(),
      std::chrono::duration<double, std::milli>(i1 - i0).count(),
      std::chrono::duration<double, std::milli>(p1 - p0).count(),
      iters, ranked, base.num_vertices, live_edges,
      pagerank::device_used_bytes() - before_build, verified, rel_err, ref_iters,
      "gpma-spmv-reverse", note});
  }

  graph_src::destroy(source);
  return 0;
}
