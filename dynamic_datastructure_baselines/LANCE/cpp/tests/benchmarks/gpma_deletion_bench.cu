/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Deletion through an insertion pipeline, for GPMA. See deletion_report.h for
 * the output contract and graph_source.h for how the removal sets are drawn.
 * The insertion half is gpma_lookup_bench.cu's, unchanged.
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
#include "benchmarks/deletion_report.h"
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

  auto const before_build = deletion::device_used_bytes();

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

      auto const i0 = std::chrono::steady_clock::now();
      update_gpma(gpma, w_keys, w_vals);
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
      // GPMA's key form and the empty value, packed outside the timer the
      // same way the insertion half packs its window.
      DEV_VEC_KEY d_keys(n_del);
      DEV_VEC_VALUE d_vals(n_del, VALUE_NONE);
      pack_kernel<<<1024, 256>>>(
        del.d_srcs, del.d_dsts, thrust::raw_pointer_cast(d_keys.data()),
        static_cast<int64_t>(n_del));
      cudaDeviceSynchronize();

      auto const grid = static_cast<unsigned>(
        std::min<int64_t>((static_cast<int64_t>(n_del) + BLOCK - 1) / BLOCK, 65535));
      auto const count_live = [&]() -> int64_t {
        lookup_kernel<<<grid, BLOCK>>>(thrust::raw_pointer_cast(gpma.keys.data()),
                                       thrust::raw_pointer_cast(gpma.values.data()),
                                       gpma.segment_length,
                                       gpma.tree_height,
                                       thrust::raw_pointer_cast(d_keys.data()),
                                       d_found,
                                       static_cast<int64_t>(n_del));
        cudaDeviceSynchronize();
        cudaMemcpy(h_found.data(), d_found, n_del, cudaMemcpyDeviceToHost);
        int64_t n = 0;
        for (size_t i = 0; i < n_del; ++i) { n += (h_found[i] != 0) ? 1 : 0; }
        return n;
      };

      // OUTSIDE THE TIMER, both of them. GPMA's own descent answers how many
      // of these keys it held.
      auto const before_live = count_live();

      auto const d0 = std::chrono::steady_clock::now();
      update_gpma(gpma, d_keys, d_vals);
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
      "GPMA", name, pct, w, n_pipeline, args.delete_lag,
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

  cudaFree(d_found);
  graph_src::destroy(source);
  return 0;
}
