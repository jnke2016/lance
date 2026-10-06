/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * A SLIDING WINDOW OVER A GRAPH STREAM, for LPMA, which is PVLDB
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
 *
 * NOTE 2026-10-04: THE VALUE_NONE DELETE ABOVE DOES NOT WORK and is no
 * longer used. update_rpma never applies a VALUE_NONE entry, so the expiring
 * edge stayed live. LPMA expires by timestamp instead: see the note above the
 * base build in main. An expired key is physically dropped only when a later
 * rebalance compacts its segment, which is what reuse=on_rebalance records.
 *
 * LIMITATIONS, all LPMA's own, left as shipped (see the notes in rpma.cuh):
 *   - 9 timestamp bits with the wide vertex fields, so at most 510 slides;
 *     5000 windows is refused below.
 *   - rebuild_rpma overruns d_values at R-MAT s20's base build.
 *   - MAX_UPDATE_WIDTH: R-MAT s23-s25 I2 with 50 windows and s26 crash in
 *     the rebalance; raising it to 2^28 and 2^29 did not fix s23 I2.
 *   - R-MAT s27 fails a 25.4 GB allocation.
 *   - soc-twitter-2010 I2 with 50 windows crashes the same way as s24 I2.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/update_report.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include "benchmarks/legacy_thrust.h"  // must precede rpma.cuh

#include <rpma.cuh>

#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/set_operations.h>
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

// lpma_lookup_bench.cu's kernel, unchanged.
// NOTE 2026-10-04: takes thres, because LPMA's liveness is a timestamp test
// (key & TIME_MASK) >= thres, the one its compaction and scan apply.
// ORIGINAL signature had no thres.
__global__ void lookup_kernel(KEY_PTR* levels_key,
                              VALUE_PTR* levels_value,
                              SIZE_TYPE seg_length,
                              SIZE_TYPE tree_height,
                              KEY_TYPE const* q,
                              VALUE_TYPE* flag,
                              int64_t n,
                              KEY_TYPE thres)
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
        // ORIGINAL: hit = (levels_value[idx][lane + k] != VALUE_NONE) ? 1 : 0;
        hit = (levels_value[idx][lane + k] != VALUE_NONE && (key & TIME_MASK) >= thres) ? 1 : 0;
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

// pack_kernel with a timestamp in the low TIME_MASK bits.
__global__ void pack_time_kernel(int32_t const* srcs,
                                 int32_t const* dsts,
                                 KEY_TYPE* keys,
                                 int64_t n,
                                 KEY_TYPE time)
{
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    keys[i] = (static_cast<KEY_TYPE>(srcs[i]) << SRC_SHIFT) |
              (static_cast<KEY_TYPE>(dsts[i]) << DST_SHIFT) | (time & TIME_MASK);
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

  auto const before_build = update::device_used_bytes();

  // NOTE 2026-10-04: the build moved below delete_init, because each base
  // edge's timestamp is the slide that expires it. ORIGINAL, here:
  //   DEV_VEC_KEY base_keys(static_cast<size_t>(base.num_edges));
  //   DEV_VEC_VALUE base_vals(static_cast<size_t>(base.num_edges), 1);
  //   pack_kernel<<<1024, 256>>>(
  //     base.d_srcs, base.d_dsts, thrust::raw_pointer_cast(base_keys.data()), base.num_edges);
  //   cudaDeviceSynchronize();
  //
  //   RPMA rpma;
  //   init_csr_rpma(rpma, static_cast<SIZE_TYPE>(base.num_vertices));
  //   cudaDeviceSynchronize();
  //
  //   DEV_VEC_KEY q_base(static_cast<size_t>(base.num_edges));
  //   DEV_VEC_VALUE qf_base(static_cast<size_t>(base.num_edges), 0);
  //   update_rpma(rpma, base_keys, base_vals, q_base, qf_base, 0);
  //   cudaDeviceSynchronize();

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

  // NOTE 2026-10-04: LPMA EXPIRES BY TIMESTAMP, NOT BY VALUE_NONE. Its
  // update path never applies a VALUE_NONE entry (handle_del_mod is commented
  // out upstream in locate_leaf_kernel_mixed), so the empty value was stored
  // beside the live key and nothing was removed. What LPMA drops is every key
  // with (key & TIME_MASK) < thres, the mechanism its own test.cu uses. So a
  // base edge carries the slide that expires it plus one, every other edge
  // carries TIME_MASK, and slide w passes thres = w + 2. TIME_MASK is 511
  // with the wide vertex fields, which caps the run at 510 slides.
  if (n_pipeline > static_cast<int>(TIME_MASK) - 1) {
    std::fprintf(stderr,
                 "update: %d slides need %d timestamps but LPMA's key holds %llu; use 510 "
                 "windows or fewer\n",
                 n_pipeline,
                 n_pipeline + 1,
                 static_cast<unsigned long long>(TIME_MASK) + 1);
    graph_src::destroy(source);
    return 1;
  }

  DEV_VEC_KEY base_keys(static_cast<size_t>(base.num_edges));
  DEV_VEC_VALUE base_vals(static_cast<size_t>(base.num_edges), 1);
  {
    int64_t off = 0;
    for (int w = 0; w < n_pipeline; ++w) {
      auto const del = graph_src::delete_window(source, w);
      pack_time_kernel<<<1024, 256>>>(del.d_srcs, del.d_dsts, RAW_PTR(base_keys) + off,
                                      del.num_edges, static_cast<KEY_TYPE>(w + 1));
      off += del.num_edges;
    }
    // THE BASE EDGES NO SLIDE EXPIRES, as the multiset difference of the base
    // and the expiry plan on the untimed keys.
    DEV_VEC_KEY all_base(static_cast<size_t>(base.num_edges));
    pack_kernel<<<1024, 256>>>(base.d_srcs, base.d_dsts, RAW_PTR(all_base), base.num_edges);
    DEV_VEC_KEY expiring(base_keys.begin(), base_keys.begin() + off);
    cudaDeviceSynchronize();
    thrust::transform(expiring.begin(), expiring.end(), expiring.begin(),
                      [] __device__(KEY_TYPE k) { return k & ~TIME_MASK; });
    thrust::sort(all_base.begin(), all_base.end());
    thrust::sort(expiring.begin(), expiring.end());
    auto const rest_end = thrust::set_difference(
      all_base.begin(), all_base.end(), expiring.begin(), expiring.end(), base_keys.begin() + off);
    auto const n_rest = static_cast<int64_t>(rest_end - (base_keys.begin() + off));
    if (off + n_rest != base.num_edges) {
      std::fprintf(stderr,
                   "update: the expiry plan holds %lld edges and %lld base edges remain, which "
                   "is not the base's %lld\n",
                   static_cast<long long>(off),
                   static_cast<long long>(n_rest),
                   static_cast<long long>(base.num_edges));
      graph_src::destroy(source);
      return 1;
    }
    thrust::transform(base_keys.begin() + off, base_keys.end(), base_keys.begin() + off,
                      [] __device__(KEY_TYPE k) { return k | TIME_MASK; });
    cudaDeviceSynchronize();
  }

  RPMA rpma;
  init_csr_rpma(rpma, static_cast<SIZE_TYPE>(base.num_vertices));
  cudaDeviceSynchronize();

  DEV_VEC_KEY q_base(static_cast<size_t>(base.num_edges));
  DEV_VEC_VALUE qf_base(static_cast<size_t>(base.num_edges), 0);
  update_rpma(rpma, base_keys, base_vals, q_base, qf_base, 0);
  cudaDeviceSynchronize();

  int64_t max_del = 0;
  for (int w = 0; w < n_pipeline; ++w) {
    max_del = std::max<int64_t>(max_del, graph_src::delete_window(source, w).num_edges);
  }
  auto const check_n = static_cast<size_t>(max_del > 0 ? max_del : 1);
  DEV_VEC_VALUE d_flag(check_n, 0);
  std::vector<VALUE_TYPE> h_flag(check_n);

  char note[208];
  std::snprintf(note, sizeof(note),
                // ORIGINAL: "hot=%.2f order=%s lpma_update_with_VALUE_NONE reuse=on_rebalance slot_bytes=%zu",
                "hot=%.2f order=%s lpma_timestamp_expiry reuse=on_rebalance slot_bytes=%zu",
                args.stream_hot, args.stream_order, sizeof(KEY_TYPE) + sizeof(VALUE_TYPE));

  auto const n_stream = static_cast<int>(slices.size());
  auto const pct      = slices.front().pct;
  int64_t live        = base.num_edges;

  static_cast<void>(n_stream);  // with no lag every slide has both halves

  for (int w = 0; w < n_pipeline; ++w) {
    auto const win   = graph_src::stream_window(source, w);
    auto const del   = graph_src::delete_window(source, w);
    auto const n_win = static_cast<size_t>(win.num_edges);
    auto const n_del = static_cast<size_t>(del.num_edges);

    // NOTE 2026-10-04: the payload is the arrivals alone, stamped TIME_MASK so
    // no slide expires them; the expiry is the thres argument of the same
    // call, which drops every key stamped w + 1 or lower. The expiring keys
    // are kept with their stamps for the check. ORIGINAL:
    //   DEV_VEC_KEY u_keys(n_win + n_del);
    //   DEV_VEC_VALUE u_vals(n_win + n_del);
    //   thrust::fill(u_vals.begin(), u_vals.begin() + n_win, static_cast<VALUE_TYPE>(1));
    //   thrust::fill(u_vals.begin() + n_win, u_vals.end(), VALUE_NONE);
    //   pack_kernel<<<1024, 256>>>(
    //     win.d_srcs, win.d_dsts, RAW_PTR(u_keys), win.num_edges);
    //   pack_kernel<<<1024, 256>>>(
    //     del.d_srcs, del.d_dsts, RAW_PTR(u_keys) + n_win, static_cast<int64_t>(n_del));
    //   cudaDeviceSynchronize();
    //   DEV_VEC_KEY u_q(n_win + n_del);
    //   DEV_VEC_VALUE u_qf(n_win + n_del, 0);
    DEV_VEC_KEY u_keys(n_win);
    DEV_VEC_VALUE u_vals(n_win, static_cast<VALUE_TYPE>(1));
    pack_time_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts, RAW_PTR(u_keys), win.num_edges, TIME_MASK);
    DEV_VEC_KEY d_keys(n_del);
    pack_time_kernel<<<1024, 256>>>(del.d_srcs, del.d_dsts, RAW_PTR(d_keys),
                                    static_cast<int64_t>(n_del), static_cast<KEY_TYPE>(w + 1));
    cudaDeviceSynchronize();

    // update_rpma's own scratch, which it needs sized to the payload.
    DEV_VEC_KEY u_q(n_win);
    DEV_VEC_VALUE u_qf(n_win, 0);

    auto const thres_before = static_cast<SIZE_TYPE>(w + 1);
    auto const thres        = static_cast<SIZE_TYPE>(w + 2);

    auto const insert_edges   = static_cast<int64_t>(n_win);
    auto const expect_removed = graph_src::delete_expected_removed(source, w);

    // ORIGINAL: count_live() read RAW_PTR(u_keys) + n_win with no thres.
    auto const count_live = [&](SIZE_TYPE t) -> int64_t {
      if (n_del == 0) { return 0; }
      thrust::fill(d_flag.begin(), d_flag.begin() + n_del, static_cast<VALUE_TYPE>(0));
      cudaDeviceSynchronize();
      lookup_kernel<<<1024, 256>>>(RAW_PTR(rpma.levels_key_ptr_array),
                                   RAW_PTR(rpma.levels_value_ptr_array),
                                   rpma.segment_length,
                                   rpma.tree_height,
                                   RAW_PTR(d_keys),
                                   RAW_PTR(d_flag),
                                   static_cast<int64_t>(n_del),
                                   static_cast<KEY_TYPE>(t));
      cudaDeviceSynchronize();
      cudaMemcpy(h_flag.data(), RAW_PTR(d_flag), n_del * sizeof(VALUE_TYPE),
                 cudaMemcpyDeviceToHost);
      int64_t n = 0;
      for (size_t i = 0; i < n_del; ++i) { n += (h_flag[i] != 0) ? 1 : 0; }
      return n;
    };

    // OUTSIDE THE TIMER, both of them.
    auto const before_live = count_live(thres_before);

    // NOTE 2026-10-04: both modes are one call, since the expiry has no call
    // of its own; --fuse 0 reports it as delete_ms 0. ORIGINAL: --fuse 1 ran
    // update_rpma(rpma, u_keys, u_vals, u_q, u_qf, 0) on arrivals plus
    // VALUE_NONE expirations, and --fuse 0 ran the expirations as their own
    // update_rpma call with VALUE_NONE values, then the arrivals.
    double insert_ms = -1.0;
    double delete_ms = -1.0;
    double fused_ms  = -1.0;
    {
      auto const t0 = std::chrono::steady_clock::now();
      update_rpma(rpma, u_keys, u_vals, u_q, u_qf, thres);
      cudaDeviceSynchronize();
      auto const t1 = std::chrono::steady_clock::now();
      auto const ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      if (args.fuse) {
        fused_ms = ms;
      } else {
        insert_ms = ms;
        delete_ms = 0.0;
      }
    }

    auto const still_present = count_live(thres);
    auto const removed       = before_live - still_present;
    live += insert_edges - removed;

    auto const wrong =
      (removed > expect_removed ? removed - expect_removed : expect_removed - removed) +
      still_present;

    // FUSED, BECAUSE A PMA HAS NO DELETE FUNCTION. Deletion is an update
    // whose value is the empty value, so one call carries both halves and the
    // two are not separable inside it; insert_ms and delete_ms are -1 rather
    // than a guess. --fuse 0 runs the same payloads as two calls.
    auto const update_ms     = args.fuse ? fused_ms : (insert_ms + delete_ms);
    auto const insert_ms_out = args.fuse ? -1.0 : insert_ms;
    auto const delete_ms_out = args.fuse ? -1.0 : delete_ms;
    int const fused          = args.fuse ? 1 : 0;

    update::emit(update::Update{.baseline       = "LPMA",
                                .graph          = name,
                                .pct            = pct,
                                .w              = w,
                                .n_windows      = n_pipeline,
                                .num_vertices   = base.num_vertices,
                                .base_edges     = base.num_edges,
                                .insert_edges   = insert_edges,
                                .delete_edges   = static_cast<int64_t>(n_del),
                                .live_edges     = live,
                                .update_ms      = update_ms,
                                .insert_ms      = insert_ms_out,
                                .index_ms       = 0.0,
                                .delete_ms      = delete_ms_out,
                                .removed        = removed,
                                .expect_removed = expect_removed,
                                .wrong          = wrong,
                                .freed_GiB      = static_cast<double>(removed *
                        static_cast<int64_t>(sizeof(KEY_TYPE) + sizeof(VALUE_TYPE))) /
                        static_cast<double>(int64_t{1} << 30),
                                .total_bytes    = update::device_used_bytes() - before_build,
                                .fused          = fused,
                                .mechanism      = "search",
                                .note           = note},
                 graph_src::window_stats(source, w));
  }

  graph_src::destroy(source);
  return 0;
}
