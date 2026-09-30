/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Point lookup through an insertion pipeline, for LPMA. See lookup_report.h
 * for the protocol and the output contract.
 *
 * LPMA SHIPS AN EDGE QUERY, BUT IT DOES NOT ANSWER THIS QUESTION. update_rpma
 * takes an `edgequery` array and an `edgequery_flag` array beside its update
 * batch (rpma.cuh:1797) and hands both to locate_leaf_batch_mixed. Inside
 * locate_leaf_kernel_mixed the query branch descends the levels and then does
 * this (rpma.cuh:424):
 *
 *     if (key > block_key_ptrs[idx][lane + l]) { ++idx; lane = ...; }
 *     else { edgequery_flag[i - update_size] = 1; break; }
 *
 * The flag is set when the key is NOT GREATER than the largest live key of the
 * segment it reached, which is a test that the key falls inside that segment's
 * range. It never compares the key against the keys in the segment. So it
 * answers "could this segment hold the key", not "is this edge present", and
 * it is the same test for a key that is there and a key that is not.
 *
 * SO THE DESCENT IS LPMA'S AND THE COMPARISON IS ADDED. lookup_kernel below
 * is locate_leaf_kernel_mixed's query branch, unchanged, followed by a scan of
 * the segment it lands on for a key equal to the query. That is the same shape
 * gpma_lookup_bench.cu uses on GPMA, whose shipped code has no query at all:
 * the baseline's own descent, then an equality test. The descent is the part
 * that is LPMA's design; the equality test is one comparison per slot of a
 * segment that the descent has already brought into cache.
 *
 * THE INSERTIONS STILL GO THROUGH update_rpma, unchanged, so the pipeline the
 * queries are measured against is the one the insertion study measures. The
 * throwaway query buffers it requires are passed empty, exactly as
 * lpma_scan_bench.cu passes them.
 *
 * NO INDEX: insertion leaves the levels ordered and that cost is inside
 * LPMA's reported insertion time, so index_ms is 0 honestly rather than by
 * omission.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/lookup_report.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include "benchmarks/legacy_thrust.h"  // must precede rpma.cuh

#include <rpma.cuh>

#include <thrust/device_vector.h>
#include <thrust/fill.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// LPMA's descent, then an equality test on the segment it reaches. The
// descent is copied from locate_leaf_kernel_mixed's query branch
// (rpma.cuh:404-432) including the binary search for the last live slot of a
// segment; what follows the descent is the comparison that branch omits.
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

    // THE PART THE SHIPPED QUERY LEAVES OUT. The descent has narrowed the key
    // to one segment; present means a slot of that segment holds it. A slot
    // holding the key with VALUE_NONE is a deleted entry, so absent.
    //
    // THE LEVELS RUN 0 TO tree_height INCLUSIVE, so idx == tree_height is a
    // real level and not the end of them. alloc_or_del_levels fills
    // levels_key_ptr_array[i] for i up to and including the new height
    // (rpma.cuh:1637), show_rpma walks the same closed range, and the slot
    // count LPMA itself uses is (seg_length << (tree_height + 1)) - seg_length
    // (rpma.cuh:1542), which is the sum of seg_length << i over that same
    // closed range. The descent loop stops at idx == tree_height because it
    // has arrived, so guarding the comparison with idx < tree_height threw
    // away the largest level and with it nearly half of every query set.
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
  auto const base  = graph_src::edges(source);
  auto const* name = graph_src::label(source);

  auto const before_build = lookup::device_used_bytes();

  DEV_VEC_KEY base_keys(static_cast<size_t>(base.num_edges));
  DEV_VEC_VALUE base_vals(static_cast<size_t>(base.num_edges), 1);
  pack_kernel<<<1024, 256>>>(
    base.d_srcs, base.d_dsts, thrust::raw_pointer_cast(base_keys.data()), base.num_edges);
  cudaDeviceSynchronize();

  RPMA rpma;
  init_csr_rpma(rpma, static_cast<SIZE_TYPE>(base.num_vertices));
  cudaDeviceSynchronize();

  // update_rpma's query arguments are required and unused for insertion, as in
  // lpma_scan_bench.cu.
  DEV_VEC_KEY q_base(static_cast<size_t>(base.num_edges));
  DEV_VEC_VALUE qf_base(static_cast<size_t>(base.num_edges), 0);
  update_rpma(rpma, base_keys, base_vals, q_base, qf_base, 0);
  cudaDeviceSynchronize();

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
  auto const q       = graph_src::queries(source);
  auto const* h_want = graph_src::host_query_expected(source);

  // The queries in LPMA's own key form, packed once outside the timer.
  DEV_VEC_KEY q_keys(static_cast<size_t>(n_q));
  pack_kernel<<<1024, 256>>>(q.d_srcs, q.d_dsts, thrust::raw_pointer_cast(q_keys.data()), n_q);
  cudaDeviceSynchronize();

  // The answer LPMA writes: one flag per query, set to 1 where the key is
  // found. Zeroed before every launch, since the kernel only ever writes 1.
  DEV_VEC_VALUE q_flag(static_cast<size_t>(n_q), 0);

  // locate_leaf_batch_mixed writes one leaf index per UPDATE, and with no
  // updates it writes none; the argument still has to be a valid pointer.
  DEV_VEC_SIZE leaf(1);

  std::vector<VALUE_TYPE> h_flag(static_cast<size_t>(n_q));

  int64_t expect_found = 0;
  for (int64_t i = 0; i < n_q; ++i) { expect_found += (h_want[i] != 0) ? 1 : 0; }

  char note[176];
  std::snprintf(note, sizeof(note),
                "queries=%lld segment_length=%d tree_height=%d lpma_descent_plus_equality",
                static_cast<long long>(n_q),
                static_cast<int>(rpma.segment_length),
                static_cast<int>(rpma.tree_height));

  int64_t cum = 0;
  for (auto const& sl : slices) {
    DEV_VEC_KEY w_keys(static_cast<size_t>(sl.count));
    DEV_VEC_VALUE w_vals(static_cast<size_t>(sl.count), 1);
    auto const win = graph_src::stream_window(source, sl.w);
    pack_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts,
                               thrust::raw_pointer_cast(w_keys.data()),
                               sl.count);
    cudaDeviceSynchronize();

    DEV_VEC_KEY w_q(static_cast<size_t>(sl.count));
    DEV_VEC_VALUE w_qf(static_cast<size_t>(sl.count), 0);

    auto const w0 = std::chrono::steady_clock::now();
    update_rpma(rpma, w_keys, w_vals, w_q, w_qf, 0);
    cudaDeviceSynchronize();
    auto const w1 = std::chrono::steady_clock::now();
    cum += sl.count;
    auto const insert_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();

    // The clear is OUTSIDE the timer. locate_leaf_kernel_mixed only ever
    // writes a 1 on a hit, so the flags have to start at zero, but zeroing
    // them is this harness's bookkeeping and not part of LPMA's lookup.
    auto const clear = [&]() {
      thrust::fill(q_flag.begin(), q_flag.end(), static_cast<VALUE_TYPE>(0));
      cudaDeviceSynchronize();
    };
    auto const run = [&]() {
      lookup_kernel<<<1024, 256>>>(RAW_PTR(rpma.levels_key_ptr_array),
                                   RAW_PTR(rpma.levels_value_ptr_array),
                                   rpma.segment_length,
                                   rpma.tree_height,
                                   RAW_PTR(q_keys),
                                   RAW_PTR(q_flag),
                                   n_q);
      cudaDeviceSynchronize();
    };

    // ONE UNTIMED PASS FIRST; see lookup_report.h.
    clear();
    run();

    clear();
    auto const t0 = std::chrono::steady_clock::now();
    run();
    auto const t1 = std::chrono::steady_clock::now();

    // OUTSIDE THE TIMER.
    cudaMemcpy(h_flag.data(), RAW_PTR(q_flag),
               static_cast<size_t>(n_q) * sizeof(VALUE_TYPE), cudaMemcpyDeviceToHost);
    int64_t n_found = 0, wrong = 0;
    for (int64_t i = 0; i < n_q; ++i) {
      auto const got = static_cast<uint8_t>(h_flag[i] != 0 ? 1 : 0);
      n_found += got;
      wrong += (got != h_want[i]) ? 1 : 0;
    }

    lookup::emit(lookup::Lookup{
      "LPMA", name, sl.pct, sl.w, sl.n_windows,
      base.num_vertices, base.num_edges, sl.count, cum,
      insert_ms, 0.0,
      std::chrono::duration<double, std::milli>(t1 - t0).count(),
      n_q, n_found, expect_found, wrong,
      lookup::device_used_bytes() - before_build,
      args.lookup_mix, args.lookup_draw, "search", note});
  }

  graph_src::destroy(source);
  return 0;
}
