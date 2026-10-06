/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * A SLIDING WINDOW OVER A GRAPH STREAM, for GPMA, which is PVLDB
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
 * GPMA HAS NO DELETE FUNCTION, AND THAT IS NOT AN OMISSION IN THIS HARNESS.
 * gpma.cuh exports init_csr_gpma and update_gpma and nothing else that
 * changes the array. Deletion is an update whose VALUE is the empty value:
 * handle_del_mod (gpma.cuh) writes `values[pos] = value` on a key it already
 * holds and decrements the segment's live count when that value is
 * VALUE_NONE, and update_gpma's own sort-and-rebalance path is shared with
 * insertion. So `update_gpma(gpma, keys, VALUE_NONE)` IS GPMA's delete, and
 * it is what the timer below wraps. The only thing this harness supplies is
 * the value array.
 *
 * SO insert_ms AND delete_ms ARE THE SAME FUNCTION with different payloads,
 * and the pair of columns is the whole point: for a PMA the two costs really
 * are close, and the report should show that rather than assume it.
 *
 * IT REPORTS NO COUNT, SO ITS OWN DESCENT IS USED TO COUNT. The kernel below
 * is gpma_lookup_bench.cu's lookup, which is locate_leaf_kernel's descent
 * followed by handle_del_mod's segment scan with the write removed. Running
 * it over the window before and after gives GPMA's own answer to how many of
 * those keys were live, and the difference is what the delete removed.
 *
 * A TOMBSTONE IS REUSED ONLY BY A REBALANCE. The key stays in the array with
 * VALUE_NONE beside it and continues to occupy its slot until a rebalance of
 * its segment recompacts, so freed_GiB here is the slot capacity that a later
 * rebalance can reclaim rather than anything released at delete time.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/update_report.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include "benchmarks/legacy_thrust.h"  // must precede gpma.cuh

#include <gpma.cuh>

#include <thrust/device_vector.h>
#include <thrust/fill.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

__global__ void pack_kernel(int32_t const* srcs,
                            int32_t const* dsts,
                            KEY_TYPE* keys,
                            int64_t n)
{
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    keys[i] = (static_cast<KEY_TYPE>(srcs[i]) << 32) | static_cast<KEY_TYPE>(dsts[i]);
  }
}

// gpma_lookup_bench.cu's kernel, unchanged: locate_leaf_kernel's descent and
// handle_del_mod's scan, with the write removed.
__global__ void lookup_kernel(KEY_TYPE const* keys,
                              VALUE_TYPE const* values,
                              SIZE_TYPE seg_length,
                              SIZE_TYPE tree_height,
                              KEY_TYPE const* q,
                              uint8_t* found,
                              int64_t n)
{
  auto const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    auto const key = q[i];

    SIZE_TYPE prefix      = 0;
    SIZE_TYPE current_bit = seg_length << tree_height >> 1;
    while (seg_length <= current_bit) {
      if (keys[prefix | current_bit] <= key) { prefix |= current_bit; }
      current_bit >>= 1;
    }

    uint8_t hit = 0;
    for (SIZE_TYPE k = 0; k < seg_length; ++k) {
      if (keys[prefix + k] == key) {
        hit = (values[prefix + k] != VALUE_NONE) ? 1 : 0;
        break;
      }
    }
    found[i] = hit;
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

  DEV_VEC_KEY base_keys(static_cast<size_t>(base.num_edges));
  DEV_VEC_VALUE base_vals(static_cast<size_t>(base.num_edges), 1);
  pack_kernel<<<1024, 256>>>(
    base.d_srcs, base.d_dsts, thrust::raw_pointer_cast(base_keys.data()), base.num_edges);
  cudaDeviceSynchronize();

  GPMA gpma;
  init_csr_gpma(gpma, static_cast<SIZE_TYPE>(base.num_vertices));
  cudaDeviceSynchronize();
  update_gpma(gpma, base_keys, base_vals);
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

  int64_t max_del = 0;
  for (int w = 0; w < n_pipeline; ++w) {
    max_del = std::max<int64_t>(max_del, graph_src::delete_window(source, w).num_edges);
  }
  auto const check_n = static_cast<size_t>(max_del > 0 ? max_del : 1);
  uint8_t* d_found = nullptr;
  cudaMalloc(&d_found, check_n);
  std::vector<uint8_t> h_found(check_n);

  char note[192];
  std::snprintf(note, sizeof(note),
                "hot=%.2f order=%s gpma_update_with_VALUE_NONE reuse=on_rebalance slot_bytes=%zu",
                args.stream_hot, args.stream_order, sizeof(KEY_TYPE) + sizeof(VALUE_TYPE));

  int constexpr BLOCK = 256;
  auto const n_stream = static_cast<int>(slices.size());
  auto const pct      = slices.front().pct;
  int64_t live        = base.num_edges;

  static_cast<void>(n_stream);  // with no lag every slide has both halves

  for (int w = 0; w < n_pipeline; ++w) {
    auto const win   = graph_src::stream_window(source, w);
    auto const del   = graph_src::delete_window(source, w);
    auto const n_win = static_cast<size_t>(win.num_edges);
    auto const n_del = static_cast<size_t>(del.num_edges);

    // ONE ARRAY, ARRIVALS THEN EXPIRATIONS, which is gpma_demo.cu's own
    // layout: `step * 2` keys with 1 beside the first half and VALUE_NONE
    // beside the second. Packed outside the timer, as every other format
    // conversion in these benches is.
    DEV_VEC_KEY u_keys(n_win + n_del);
    DEV_VEC_VALUE u_vals(n_win + n_del);
    thrust::fill(u_vals.begin(), u_vals.begin() + n_win, static_cast<VALUE_TYPE>(1));
    thrust::fill(u_vals.begin() + n_win, u_vals.end(), VALUE_NONE);
    pack_kernel<<<1024, 256>>>(
      win.d_srcs, win.d_dsts, thrust::raw_pointer_cast(u_keys.data()), win.num_edges);
    pack_kernel<<<1024, 256>>>(del.d_srcs,
                               del.d_dsts,
                               thrust::raw_pointer_cast(u_keys.data()) + n_win,
                               static_cast<int64_t>(n_del));
    cudaDeviceSynchronize();

    // NOTE 2026-10-04: update_gpma sorts and compacts its key vector in
    // place, so after the fused call u_keys + n_win no longer holds the
    // expiring keys. count_live reads this copy instead.
    DEV_VEC_KEY del_keys(u_keys.begin() + n_win, u_keys.end());
    cudaDeviceSynchronize();

    auto const insert_edges   = static_cast<int64_t>(n_win);
    auto const expect_removed = graph_src::delete_expected_removed(source, w);

    // GPMA's own descent, over the EXPIRY half of the array, which is where
    // the keys that have to disappear live. See gpma_lookup_bench.cu for why
    // the shipped edgequery path cannot answer this question.
    auto const grid = static_cast<unsigned>(
      std::min<int64_t>((static_cast<int64_t>(n_del) + BLOCK - 1) / BLOCK, 65535));
    auto const count_live = [&]() -> int64_t {
      if (n_del == 0) { return 0; }
      lookup_kernel<<<grid, BLOCK>>>(thrust::raw_pointer_cast(gpma.keys.data()),
                                     thrust::raw_pointer_cast(gpma.values.data()),
                                     gpma.segment_length,
                                     gpma.tree_height,
                                     // ORIGINAL: thrust::raw_pointer_cast(u_keys.data()) + n_win,
                                     thrust::raw_pointer_cast(del_keys.data()),
                                     d_found,
                                     static_cast<int64_t>(n_del));
      cudaDeviceSynchronize();
      cudaMemcpy(h_found.data(), d_found, n_del, cudaMemcpyDeviceToHost);
      int64_t n = 0;
      for (size_t i = 0; i < n_del; ++i) { n += (h_found[i] != 0) ? 1 : 0; }
      return n;
    };

    // OUTSIDE THE TIMER, both of them.
    auto const before_live = count_live();

    double insert_ms = -1.0;
    double delete_ms = -1.0;
    double fused_ms  = -1.0;
    if (args.fuse) {
      auto const t0 = std::chrono::steady_clock::now();
      update_gpma(gpma, u_keys, u_vals);
      cudaDeviceSynchronize();
      auto const t1 = std::chrono::steady_clock::now();
      fused_ms      = std::chrono::duration<double, std::milli>(t1 - t0).count();
    } else {
      // THE SAME TWO PAYLOADS AS TWO CALLS, so what the fusion is worth is a
      // measurement rather than an argument. They are copied into their own
      // containers because update_gpma takes a whole vector and cannot be
      // handed a range, and the copies are outside the timers.
      DEV_VEC_KEY w_keys(u_keys.begin(), u_keys.begin() + n_win);
      DEV_VEC_VALUE w_vals(n_win, 1);
      DEV_VEC_KEY d_keys(u_keys.begin() + n_win, u_keys.end());
      DEV_VEC_VALUE d_vals(n_del, VALUE_NONE);
      cudaDeviceSynchronize();

      // EXPIRE FIRST, THEN ADMIT, the order the paper states.
      auto const d0 = std::chrono::steady_clock::now();
      update_gpma(gpma, d_keys, d_vals);
      cudaDeviceSynchronize();
      auto const d1 = std::chrono::steady_clock::now();
      delete_ms     = std::chrono::duration<double, std::milli>(d1 - d0).count();

      auto const i0 = std::chrono::steady_clock::now();
      update_gpma(gpma, w_keys, w_vals);
      cudaDeviceSynchronize();
      auto const i1 = std::chrono::steady_clock::now();
      insert_ms     = std::chrono::duration<double, std::milli>(i1 - i0).count();
    }

    auto const still_present = count_live();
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

    update::emit(update::Update{.baseline       = "GPMA",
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

  cudaFree(d_found);
  graph_src::destroy(source);
  return 0;
}
