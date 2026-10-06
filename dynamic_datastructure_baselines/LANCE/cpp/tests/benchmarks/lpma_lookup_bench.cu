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
 *
 * NOTE 2026-10-05: UNDER --lookup_history slide, LPMA EXPIRES BY TIMESTAMP,
 * as lpma_update_bench.cu does. update_rpma never applies a VALUE_NONE entry,
 * so the VALUE_NONE expiry this bench used left every expired edge live and
 * the structure grew by a window per slide. Each base edge now carries the
 * slide that expires it plus one, every other key carries TIME_MASK, slide w
 * passes thres = w + 2, and the queries carry TIME_MASK so they match the
 * unexpired keys. --lookup_history insert is unchanged.
 *
 * LIMITATIONS, LPMA's own (see the notes in rpma.cuh and lpma_update_bench.cu):
 *   - 9 timestamp bits with the wide vertex fields, so at most 510 slides.
 *   - MAX_UPDATE_WIDTH: a rebalance that needs more scratch is skipped, and
 *     the edges routed to it are lost, which a lookup reports as missing.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/lookup_report.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include "benchmarks/legacy_thrust.h"  // must precede rpma.cuh

#include <rpma.cuh>

#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/set_operations.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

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

// NOTE 2026-10-05: lpma_update_bench.cu's pack_time_kernel, unchanged:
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

  auto const before_build = lookup::device_used_bytes();

  // NOTE 2026-10-05: the build moved below delete_init, because under slide
  // each base edge's timestamp is the slide that expires it. ORIGINAL, here:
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
  //   // update_rpma's query arguments are required and unused for insertion, as in
  //   // lpma_scan_bench.cu.
  //   DEV_VEC_KEY q_base(static_cast<size_t>(base.num_edges));
  //   DEV_VEC_VALUE qf_base(static_cast<size_t>(base.num_edges), 0);
  //   update_rpma(rpma, base_keys, base_vals, q_base, qf_base, 0);
  //   cudaDeviceSynchronize();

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
  int n_plan       = 0;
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
    // ORIGINAL: auto const n_plan = graph_src::delete_init(
    n_plan = graph_src::delete_init(
      source, graph_src::DeleteFrom::base, graph_src::QueryMix::hits, 0, 20261001u);
    if (n_plan < static_cast<int>(slices.size())) {
      std::fprintf(stderr,
                   "the expiry plan covers %d windows and the stream has %zu\n",
                   n_plan,
                   slices.size());
      graph_src::destroy(source);
      return 1;
    }
    // NOTE 2026-10-05: one timestamp per slide, plus TIME_MASK for the edges
    // no slide expires; see the note at the top.
    if (n_plan > static_cast<int>(TIME_MASK) - 1) {
      std::fprintf(stderr,
                   "lookup: %d slides need %d timestamps but LPMA's key holds %llu; use 510 "
                   "windows or fewer\n",
                   n_plan,
                   n_plan + 1,
                   static_cast<unsigned long long>(TIME_MASK) + 1);
      graph_src::destroy(source);
      return 1;
    }
  }

  // THE BASE BUILD. Under insert the keys carry no timestamp, as before. Under
  // slide, delete_window(w)'s edges carry w + 1 and the rest of the base, the
  // multiset difference of the base and the expiry plan, carries TIME_MASK,
  // as in lpma_update_bench.cu.
  DEV_VEC_KEY base_keys(static_cast<size_t>(base.num_edges));
  DEV_VEC_VALUE base_vals(static_cast<size_t>(base.num_edges), 1);
  if (!slide) {
    pack_kernel<<<1024, 256>>>(
      base.d_srcs, base.d_dsts, thrust::raw_pointer_cast(base_keys.data()), base.num_edges);
    cudaDeviceSynchronize();
  } else {
    int64_t off = 0;
    for (int w = 0; w < n_plan; ++w) {
      auto const del = graph_src::delete_window(source, w);
      pack_time_kernel<<<1024, 256>>>(del.d_srcs, del.d_dsts, RAW_PTR(base_keys) + off,
                                      del.num_edges, static_cast<KEY_TYPE>(w + 1));
      off += del.num_edges;
    }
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
                   "lookup: the expiry plan holds %lld edges and %lld base edges remain, which "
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

  // update_rpma's query arguments are required and unused for insertion, as in
  // lpma_scan_bench.cu.
  DEV_VEC_KEY q_base(static_cast<size_t>(base.num_edges));
  DEV_VEC_VALUE qf_base(static_cast<size_t>(base.num_edges), 0);
  update_rpma(rpma, base_keys, base_vals, q_base, qf_base, 0);
  cudaDeviceSynchronize();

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

  // The queries in LPMA's own key form, packed once outside the timer.
  // NOTE 2026-10-05: under slide every unexpired key carries TIME_MASK, so the
  // queries do too, or no stored key would equal them. ORIGINAL, both modes:
  //   pack_kernel<<<1024, 256>>>(q.d_srcs, q.d_dsts, thrust::raw_pointer_cast(q_keys.data()), n_q);
  DEV_VEC_KEY q_keys(static_cast<size_t>(n_q));
  if (slide) {
    pack_time_kernel<<<1024, 256>>>(q.d_srcs, q.d_dsts, RAW_PTR(q_keys), n_q, TIME_MASK);
  } else {
    pack_kernel<<<1024, 256>>>(q.d_srcs, q.d_dsts, thrust::raw_pointer_cast(q_keys.data()), n_q);
  }
  cudaDeviceSynchronize();

  // The answer LPMA writes: one flag per query, set to 1 where the key is
  // found. Zeroed before every launch, since the kernel only ever writes 1.
  DEV_VEC_VALUE q_flag(static_cast<size_t>(n_q), 0);

  // locate_leaf_batch_mixed writes one leaf index per UPDATE, and with no
  // updates it writes none; the argument still has to be a valid pointer.
  DEV_VEC_SIZE leaf(1);

  std::vector<VALUE_TYPE> h_flag(static_cast<size_t>(n_q));


  char note[176];
  std::snprintf(note, sizeof(note),
                "queries=%lld segment_length=%d tree_height=%d lpma_descent_plus_equality "
                "hot=%.2f order=%s",
                static_cast<long long>(n_q),
                static_cast<int>(rpma.segment_length),
                static_cast<int>(rpma.tree_height),
                args.stream_hot, args.stream_order);

  int64_t cum = 0;
  // EXPIRATIONS SO FAR, from the plan rather than from each structure's own
  // counter; see the note on live_edges in lookup_report.h.
  int64_t expired = 0;
  for (auto const& sl : slices) {
    auto const win   = graph_src::stream_window(source, sl.w);
    auto const n_win = static_cast<size_t>(sl.count);

    // A PMA HAS NO DELETE FUNCTION, SO A SLIDE IS ONE CALL. Deletion here is
    // an update whose value is the empty value, so arrivals and expirations
    // go into one key array with 1 beside the first half and VALUE_NONE
    // beside the second. The two halves are not separable inside that call,
    // so insert_ms and delete_ms are -1 rather than a guess and update_ms
    // carries the slide. This figure plots the probe, not the slide, so there
    // is nothing to lose by fusing and the structure is driven the way a PMA
    // is meant to be driven. Same choice and same layout as the update study;
    // see update_report.h.
    //
    // THE TWO QUERY ARGUMENTS ARE THE REQUIRED-AND-UNUSED PAIR the insertion
    // path already passes, sized to the whole fused batch because that is
    // what update_rpma is given.
    double insert_ms = -1.0, delete_ms = -1.0, update_ms = -1.0;
    int fused = 0;

    if (slide) {
      // NOTE 2026-10-05: the payload is the arrivals alone, stamped TIME_MASK;
      // the expiry is the thres argument of the same call, which drops every
      // key stamped w + 1 or lower. ORIGINAL:
      //   auto const del   = graph_src::delete_window(source, sl.w);
      //   auto const n_del = static_cast<size_t>(del.num_edges);
      //
      //   DEV_VEC_KEY u_keys(n_win + n_del);
      //   DEV_VEC_VALUE u_vals(n_win + n_del);
      //   thrust::fill(u_vals.begin(), u_vals.begin() + n_win, static_cast<VALUE_TYPE>(1));
      //   thrust::fill(u_vals.begin() + n_win, u_vals.end(), VALUE_NONE);
      //   pack_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts,
      //                              thrust::raw_pointer_cast(u_keys.data()),
      //                              static_cast<int64_t>(n_win));
      //   if (n_del > 0) {
      //     pack_kernel<<<1024, 256>>>(del.d_srcs, del.d_dsts,
      //                                thrust::raw_pointer_cast(u_keys.data()) + n_win,
      //                                static_cast<int64_t>(n_del));
      //   }
      //   DEV_VEC_KEY u_q(n_win + n_del);
      //   DEV_VEC_VALUE u_qf(n_win + n_del, 0);
      //   cudaDeviceSynchronize();
      //
      //   auto const u0 = std::chrono::steady_clock::now();
      //   update_rpma(rpma, u_keys, u_vals, u_q, u_qf, 0);
      DEV_VEC_KEY u_keys(n_win);
      DEV_VEC_VALUE u_vals(n_win, static_cast<VALUE_TYPE>(1));
      pack_time_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts, RAW_PTR(u_keys),
                                      static_cast<int64_t>(n_win), TIME_MASK);
      DEV_VEC_KEY u_q(n_win);
      DEV_VEC_VALUE u_qf(n_win, 0);
      cudaDeviceSynchronize();
      auto const thres = static_cast<SIZE_TYPE>(sl.w + 2);

      auto const u0 = std::chrono::steady_clock::now();
      update_rpma(rpma, u_keys, u_vals, u_q, u_qf, thres);
      cudaDeviceSynchronize();
      auto const u1 = std::chrono::steady_clock::now();
      update_ms     = std::chrono::duration<double, std::milli>(u1 - u0).count();
      fused         = 1;
      expired += graph_src::delete_expected_removed(source, sl.w);
    } else {
      DEV_VEC_KEY w_keys(n_win);
      DEV_VEC_VALUE w_vals(n_win, 1);
      pack_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts,
                                 thrust::raw_pointer_cast(w_keys.data()),
                                 sl.count);
      DEV_VEC_KEY w_q(n_win);
      DEV_VEC_VALUE w_qf(n_win, 0);
      cudaDeviceSynchronize();

      auto const w0 = std::chrono::steady_clock::now();
      update_rpma(rpma, w_keys, w_vals, w_q, w_qf, 0);
      cudaDeviceSynchronize();
      auto const w1 = std::chrono::steady_clock::now();
      insert_ms     = std::chrono::duration<double, std::milli>(w1 - w0).count();
      update_ms     = insert_ms;
    }
    cum += sl.count;

    // THE ANSWER AT THIS WINDOW. Half the queries ask about edges this
    // pipeline inserts, and those are a legitimate miss until their own
    // window lands, so the expected answer moves with w instead of being one
    // constant for the whole run. Rebuilt outside both timers.
    auto const* h_want      = graph_src::host_query_expected(source, sl.w);
    auto const expect_found = graph_src::query_expected_count(source, sl.w);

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

    auto row = lookup::Lookup{
      "LPMA", name, sl.pct, sl.w, sl.n_windows,
      base.num_vertices, base.num_edges, sl.count, cum,
      insert_ms, 0.0,
      std::chrono::duration<double, std::milli>(t1 - t0).count(),
      n_q, graph_src::query_base_count(source), graph_src::query_batch_count(source),
      n_found, expect_found, wrong,
      lookup::device_used_bytes() - before_build,
      args.lookup_mix, args.lookup_draw, args.lookup_from, "search", note};
    // SET BY NAME, not by position: see the note at the end of Lookup.
    row.delete_ms  = delete_ms;
    row.update_ms  = update_ms;
    row.fused      = fused;
    row.live_edges = slide ? (base.num_edges + cum - expired) : int64_t{-1};
    row.history    = args.lookup_history;
    lookup::emit(row, graph_src::window_stats(source, sl.w));
  }

  graph_src::destroy(source);
  return 0;
}
