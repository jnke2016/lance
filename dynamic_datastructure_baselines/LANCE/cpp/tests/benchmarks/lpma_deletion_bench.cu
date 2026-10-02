/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Deletion through an insertion pipeline, for LPMA. See deletion_report.h for
 * the output contract and graph_source.h for how the removal sets are drawn.
 * The insertion half is lpma_lookup_bench.cu's, unchanged.
 *
 * LPMA HAS NO DELETE FUNCTION EITHER. rpma.cuh exports init_csr_rpma and
 * update_rpma, and deletion is an update whose VALUE is the empty value, as
 * in GPMA. So `update_rpma(rpma, keys, VALUE_NONE, ...)` IS LPMA's delete and
 * it is what the timer wraps; the only thing this harness supplies is the
 * value array and the throwaway query buffers update_rpma requires, which
 * are passed empty exactly as lpma_scan_bench.cu passes them.
 *
 * SO insert_ms AND delete_ms ARE THE SAME FUNCTION with different payloads,
 * and the pair of columns exists so the reader can see that rather than
 * assume it.
 *
 * IT REPORTS NO COUNT, SO ITS OWN DESCENT IS USED TO COUNT. The kernel below
 * is lpma_lookup_bench.cu's, which is locate_leaf_kernel_mixed's query branch
 * verbatim followed by the equality test that branch omits; see that file for
 * why the shipped `edgequery_flag` cannot answer this question. Running it
 * over the window before and after the update gives LPMA's own answer to how
 * many of those keys were live.
 *
 * A TOMBSTONE IS REUSED ONLY BY A REBALANCE, as in GPMA, so freed_GiB is slot
 * capacity a later rebalance can reclaim rather than anything released now.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/deletion_report.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include "benchmarks/legacy_thrust.h"  // must precede rpma.cuh

#include <rpma.cuh>

#include <thrust/device_vector.h>
#include <thrust/fill.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// lpma_lookup_bench.cu's kernel, unchanged.
__global__ void lookup_kernel(KEY_PTR* levels_key,
                              VALUE_PTR* levels_value,
                              SIZE_TYPE seg_length,
                              SIZE_TYPE tree_height,
                              KEY_TYPE const* q,
                              VALUE_TYPE* flag,
                              int64_t n)
{
  auto const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    auto const key = q[i];

    SIZE_TYPE idx = 0, lane = 0;
    while (idx < tree_height && KEY_NONE != levels_key[idx][lane]) {
      if (levels_key[idx][lane] > key) {
        ++idx;
        lane <<= 1;
        continue;
      }

      SIZE_TYPE l = 0, r = seg_length - 1;
      while (l < r) {
        SIZE_TYPE mid = (l + r + 1) >> 1;
        if (levels_key[idx][lane + mid] == KEY_NONE) {
          r = mid - 1;
        } else {
          l = mid;
        }
      }

      if (key > levels_key[idx][lane + l]) {
        ++idx;
        lane = (lane << 1) + seg_length;
      } else {
        break;
      }
    }

    // THE LEVELS RUN 0 TO tree_height INCLUSIVE; see lpma_lookup_bench.cu.
    VALUE_TYPE hit = 0;
    for (SIZE_TYPE k = 0; k < seg_length; ++k) {
      if (levels_key[idx][lane + k] == key) {
        hit = (levels_value[idx][lane + k] != VALUE_NONE) ? 1 : 0;
        break;
      }
    }
    flag[i] = hit;
  }
}

__global__ void pack_kernel(int32_t const* srcs,
                            int32_t const* dsts,
                            KEY_TYPE* keys,
                            int64_t n)
{
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    keys[i] = (static_cast<KEY_TYPE>(srcs[i]) << SRC_SHIFT) |
              (static_cast<KEY_TYPE>(dsts[i]) << DST_SHIFT);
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

  auto const before_build = deletion::device_used_bytes();

  DEV_VEC_KEY base_keys(static_cast<size_t>(base.num_edges));
  DEV_VEC_VALUE base_vals(static_cast<size_t>(base.num_edges), 1);
  pack_kernel<<<1024, 256>>>(
    base.d_srcs, base.d_dsts, thrust::raw_pointer_cast(base_keys.data()), base.num_edges);
  cudaDeviceSynchronize();

  RPMA rpma;
  init_csr_rpma(rpma, static_cast<SIZE_TYPE>(base.num_vertices));
  cudaDeviceSynchronize();

  DEV_VEC_KEY q_base(static_cast<size_t>(base.num_edges));
  DEV_VEC_VALUE qf_base(static_cast<size_t>(base.num_edges), 0);
  update_rpma(rpma, base_keys, base_vals, q_base, qf_base, 0);
  cudaDeviceSynchronize();

  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);
  if (slices.empty()) {
    std::fprintf(stderr, "no stream windows\n");
    graph_src::destroy(source);
    return 1;
  }

  auto const from = (std::strcmp(args.delete_from, "base") == 0) ? graph_src::DeleteFrom::base
                    : (std::strcmp(args.delete_from, "mixed") == 0)
                      ? graph_src::DeleteFrom::mixed
                      : graph_src::DeleteFrom::batch;
  auto const mix  = (std::strcmp(args.delete_mix, "misses") == 0) ? graph_src::QueryMix::misses
                    : (std::strcmp(args.delete_mix, "mixed") == 0) ? graph_src::QueryMix::mixed
                                                                   : graph_src::QueryMix::hits;
  auto const n_pipeline = graph_src::delete_init(source, from, mix, args.delete_lag, 20260930u);
  if (n_pipeline <= 0) {
    std::fprintf(stderr, "no deletion plan\n");
    graph_src::destroy(source);
    return 1;
  }

  int64_t max_del = 0;
  for (int w = 0; w < n_pipeline; ++w) {
    max_del = std::max<int64_t>(max_del, graph_src::delete_window(source, w).num_edges);
  }
  auto const check_n = static_cast<size_t>(max_del > 0 ? max_del : 1);
  DEV_VEC_VALUE d_flag(check_n, 0);
  std::vector<VALUE_TYPE> h_flag(check_n);

  char note[208];
  std::snprintf(note, sizeof(note),
                "hot=%.2f order=%s lpma_update_with_VALUE_NONE reuse=on_rebalance slot_bytes=%zu",
                args.stream_hot, args.stream_order, sizeof(KEY_TYPE) + sizeof(VALUE_TYPE));

  auto const n_stream = static_cast<int>(slices.size());
  auto const pct      = slices.front().pct;
  int64_t live        = base.num_edges;

  for (int w = 0; w < n_pipeline; ++w) {
    double insert_ms     = 0.0;
    int64_t insert_edges = 0;
    if (w < n_stream) {
      auto const win = graph_src::stream_window(source, w);
      DEV_VEC_KEY w_keys(static_cast<size_t>(win.num_edges));
      DEV_VEC_VALUE w_vals(static_cast<size_t>(win.num_edges), 1);
      pack_kernel<<<1024, 256>>>(
        win.d_srcs, win.d_dsts, thrust::raw_pointer_cast(w_keys.data()), win.num_edges);
      cudaDeviceSynchronize();

      DEV_VEC_KEY w_q(static_cast<size_t>(win.num_edges));
      DEV_VEC_VALUE w_qf(static_cast<size_t>(win.num_edges), 0);

      auto const i0 = std::chrono::steady_clock::now();
      update_rpma(rpma, w_keys, w_vals, w_q, w_qf, 0);
      cudaDeviceSynchronize();
      auto const i1 = std::chrono::steady_clock::now();
      insert_ms     = std::chrono::duration<double, std::milli>(i1 - i0).count();
      insert_edges  = win.num_edges;
      live += win.num_edges;
    }

    auto const del   = graph_src::delete_window(source, w);
    auto const n_del = static_cast<size_t>(del.num_edges);

    double delete_ms          = 0.0;
    int64_t removed           = 0;
    int64_t still_present     = 0;
    auto const expect_removed = graph_src::delete_expected_removed(source, w);

    if (n_del > 0) {
      DEV_VEC_KEY d_keys(n_del);
      DEV_VEC_VALUE d_vals(n_del, VALUE_NONE);
      pack_kernel<<<1024, 256>>>(
        del.d_srcs, del.d_dsts, thrust::raw_pointer_cast(d_keys.data()),
        static_cast<int64_t>(n_del));
      cudaDeviceSynchronize();

      DEV_VEC_KEY d_q(n_del);
      DEV_VEC_VALUE d_qf(n_del, 0);

      auto const count_live = [&]() -> int64_t {
        thrust::fill(d_flag.begin(), d_flag.begin() + n_del, static_cast<VALUE_TYPE>(0));
        cudaDeviceSynchronize();
        lookup_kernel<<<1024, 256>>>(RAW_PTR(rpma.levels_key_ptr_array),
                                     RAW_PTR(rpma.levels_value_ptr_array),
                                     rpma.segment_length,
                                     rpma.tree_height,
                                     RAW_PTR(d_keys),
                                     RAW_PTR(d_flag),
                                     static_cast<int64_t>(n_del));
        cudaDeviceSynchronize();
        cudaMemcpy(h_flag.data(), RAW_PTR(d_flag), n_del * sizeof(VALUE_TYPE),
                   cudaMemcpyDeviceToHost);
        int64_t n = 0;
        for (size_t i = 0; i < n_del; ++i) { n += (h_flag[i] != 0) ? 1 : 0; }
        return n;
      };

      // OUTSIDE THE TIMER, both of them.
      auto const before_live = count_live();

      auto const d0 = std::chrono::steady_clock::now();
      update_rpma(rpma, d_keys, d_vals, d_q, d_qf, 0);
      cudaDeviceSynchronize();
      auto const d1 = std::chrono::steady_clock::now();
      delete_ms     = std::chrono::duration<double, std::milli>(d1 - d0).count();

      still_present = count_live();
      removed       = before_live - still_present;
      live -= removed;
    }

    auto const wrong =
      (removed > expect_removed ? removed - expect_removed : expect_removed - removed) +
      still_present;

    deletion::emit(deletion::Deletion{
      "LPMA", name, pct, w, n_pipeline, args.delete_lag,
      base.num_vertices, base.num_edges,
      insert_edges, static_cast<int64_t>(n_del), live,
      insert_ms, 0.0, delete_ms,
      removed, expect_removed, wrong,
      static_cast<double>(removed *
                          static_cast<int64_t>(sizeof(KEY_TYPE) + sizeof(VALUE_TYPE))) /
        static_cast<double>(int64_t{1} << 30),
      deletion::device_used_bytes() - before_build,
      args.delete_from, args.delete_mix, "search", note},
                   graph_src::window_stats(source, w));
  }

  graph_src::destroy(source);
  return 0;
}
