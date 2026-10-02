/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Point lookup through an insertion pipeline, for GPMA. See lookup_report.h
 * for the protocol and the output contract.
 *
 * THE SEARCH IS GPMA'S OWN, not one this harness invents. locate_leaf_kernel
 * is how insertion finds where a key belongs, and it is a lookup: a bit-by-bit
 * descent over the implicit tree, `keys[prefix | current_bit] <= key` for
 * tree_height steps, landing on the segment that would contain the key, after
 * which handle_del_mod scans that segment for an exact match. The kernel below
 * is that descent and that scan with the write removed.
 *
 * SO IT IS NOT A BINARY SEARCH OVER THE WHOLE ARRAY, and the reason matters
 * for reading the numbers. A PMA holds its keys in order but pads each segment
 * to a density bound with KEY_NONE, which is 0xFFFF...F and therefore the
 * maximum, so a segment's tail sorts above the next segment's head and the
 * array is not globally ordered. The cost is tree_height dependent random
 * accesses plus a linear scan of seg_length slots, not log of the capacity.
 *
 * NO INDEX. Insertion already leaves the array ordered and the density bound
 * held, and that cost is inside GPMA's reported insertion time, where
 * update_gpma sorts the batch and rebalances. So index_ms is 0 here honestly
 * rather than by omission.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/lookup_report.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include "benchmarks/legacy_thrust.h"  // must precede gpma.cuh

#include <gpma.cuh>

#include <thrust/device_vector.h>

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

// locate_leaf_kernel's descent and handle_del_mod's scan, with the write
// removed. One thread per query, as GPMA's own kernel uses.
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
        // A slot holding the key with VALUE_NONE is a deleted entry, which is
        // absent rather than present. Nothing here deletes, but the check
        // costs one load already in flight.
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

  auto const before_build = lookup::device_used_bytes();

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
    auto const n_plan = graph_src::delete_init(
      source, graph_src::DeleteFrom::base, graph_src::QueryMix::hits, 0, 20261001u);
    if (n_plan < static_cast<int>(slices.size())) {
      std::fprintf(stderr,
                   "the expiry plan covers %d windows and the stream has %zu\n",
                   n_plan,
                   slices.size());
      graph_src::destroy(source);
      return 1;
    }
  }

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

  // The queries in GPMA's own key form, packed once outside the timer, the
  // same way the insertion bench packs its batch outside the timer. Format
  // conversion is the harness's cost, not the structure's.
  DEV_VEC_KEY q_keys(static_cast<size_t>(n_q));
  pack_kernel<<<1024, 256>>>(q.d_srcs, q.d_dsts, thrust::raw_pointer_cast(q_keys.data()), n_q);
  cudaDeviceSynchronize();

  uint8_t* d_found = nullptr;
  cudaMalloc(&d_found, static_cast<size_t>(n_q));
  std::vector<uint8_t> h_found(static_cast<size_t>(n_q));


  char note[160];
  std::snprintf(note, sizeof(note), "queries=%lld seg_length=%d tree_height=%d hot=%.2f order=%s",
                static_cast<long long>(n_q),
                static_cast<int>(gpma.segment_length),
                static_cast<int>(gpma.tree_height),
                args.stream_hot, args.stream_order);

  int constexpr BLOCK = 256;
  auto const grid     = static_cast<unsigned>(
    std::min<int64_t>((n_q + BLOCK - 1) / BLOCK, 65535));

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
    // beside the second, which is gpma_demo.cu's own layout. The two halves
    // are not separable inside that call, so insert_ms and delete_ms are -1
    // rather than a guess and update_ms carries the slide. This figure plots
    // the probe, not the slide, so there is nothing to lose by fusing and the
    // structure is driven the way a PMA is meant to be driven. The same
    // choice and the same layout as the update study; see update_report.h.
    //
    // ARRIVALS AND EXPIRATIONS IN ONE PASS MEANS NO ORDER BETWEEN THEM, which
    // is also the paper's point about this design: "in the sliding window
    // models where the numbers of insertions and deletions are often equal,
    // the lazy deletions can be performed via marking the location as deleted
    // without triggering the density maintenance and recycling for new
    // insertions". Expire-then-admit, which the other five benches do because
    // they have two entry points, is the best a two-call API can manage.
    double insert_ms = -1.0, delete_ms = -1.0, update_ms = -1.0;
    int fused = 0;

    if (slide) {
      auto const del   = graph_src::delete_window(source, sl.w);
      auto const n_del = static_cast<size_t>(del.num_edges);

      // Packed outside the timer, as every other format conversion in these
      // benches is.
      DEV_VEC_KEY u_keys(n_win + n_del);
      DEV_VEC_VALUE u_vals(n_win + n_del);
      thrust::fill(u_vals.begin(), u_vals.begin() + n_win, static_cast<VALUE_TYPE>(1));
      thrust::fill(u_vals.begin() + n_win, u_vals.end(), VALUE_NONE);
      pack_kernel<<<1024, 256>>>(win.d_srcs, win.d_dsts,
                                 thrust::raw_pointer_cast(u_keys.data()),
                                 static_cast<int64_t>(n_win));
      if (n_del > 0) {
        pack_kernel<<<1024, 256>>>(del.d_srcs, del.d_dsts,
                                   thrust::raw_pointer_cast(u_keys.data()) + n_win,
                                   static_cast<int64_t>(n_del));
      }
      cudaDeviceSynchronize();

      auto const u0 = std::chrono::steady_clock::now();
      update_gpma(gpma, u_keys, u_vals);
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
      cudaDeviceSynchronize();

      auto const w0 = std::chrono::steady_clock::now();
      update_gpma(gpma, w_keys, w_vals);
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

    auto const* keys   = thrust::raw_pointer_cast(gpma.keys.data());
    auto const* values = thrust::raw_pointer_cast(gpma.values.data());
    auto const* qk     = thrust::raw_pointer_cast(q_keys.data());

    // ONE UNTIMED PASS FIRST; see lookup_report.h. A rebalance leaves the
    // array cold, and the descent is all random access.
    lookup_kernel<<<grid, BLOCK>>>(
      keys, values, gpma.segment_length, gpma.tree_height, qk, d_found, n_q);
    cudaDeviceSynchronize();

    auto const t0 = std::chrono::steady_clock::now();
    lookup_kernel<<<grid, BLOCK>>>(
      keys, values, gpma.segment_length, gpma.tree_height, qk, d_found, n_q);
    cudaDeviceSynchronize();
    auto const t1 = std::chrono::steady_clock::now();

    cudaMemcpy(h_found.data(), d_found, static_cast<size_t>(n_q), cudaMemcpyDeviceToHost);
    int64_t n_found = 0, wrong = 0;
    for (int64_t i = 0; i < n_q; ++i) {
      n_found += (h_found[i] != 0) ? 1 : 0;
      wrong += (h_found[i] != h_want[i]) ? 1 : 0;
    }

    auto row = lookup::Lookup{
      "GPMA", name, sl.pct, sl.w, sl.n_windows,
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

  cudaFree(d_found);
  graph_src::destroy(source);
  return 0;
}
