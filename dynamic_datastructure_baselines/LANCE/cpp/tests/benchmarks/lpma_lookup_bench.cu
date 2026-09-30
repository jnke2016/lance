/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Point lookup through an insertion pipeline, for LPMA. See lookup_report.h
 * for the protocol and the output contract.
 *
 * LPMA IS THE ONLY BASELINE BESIDES LANCE WITH A SHIPPED EDGE QUERY, and it is
 * fused into the update path rather than standing alone. update_rpma takes an
 * `edgequery` array and an `edgequery_flag` array beside its update batch
 * (rpma.cuh:1797) and hands both to locate_leaf_batch_mixed. Inside
 * locate_leaf_kernel_mixed, threads [0, update_size) service updates and
 * threads [update_size, update_size + edgequery_size) service queries: a
 * query thread walks the levels and, on the level whose lane holds the key,
 * sets edgequery_flag[i - update_size] = 1. The flag array is the answer,
 * one entry per query.
 *
 * WE CALL locate_leaf_batch_mixed DIRECTLY, WITH update_size = 0, rather than
 * update_rpma. That is LPMA's own host function launching LPMA's own kernel,
 * and it is both the cleaner and the cheaper measurement: going through
 * update_rpma would add a thrust::sort_by_key of the update batch, an
 * update_nodes allocation, compact_insertions, compress_insertions_by_node
 * and several device syncs, all of which are insertion scaffolding LPMA would
 * not run to answer a query. The sort in particular sorts update_keys and
 * never touches edgequery, so it is irrelevant to the query path. The kernel
 * grid is sized by update_size + edgequery_size, so with no updates it is
 * sized by the queries alone.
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
#include <cstring>
#include <vector>

namespace {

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
                "queries=%lld segment_length=%d tree_height=%d locate_leaf_batch_mixed",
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
      // update_size = 0, so every thread of the launch services a query.
      locate_leaf_batch_mixed(RAW_PTR(rpma.levels_key_ptr_array),
                              RAW_PTR(rpma.levels_value_ptr_array),
                              rpma.segment_length,
                              rpma.tree_height,
                              RAW_PTR(q_keys),   // update_keys, unused
                              nullptr,           // update_values, unused
                              0,                 // update_size
                              RAW_PTR(q_keys),
                              RAW_PTR(q_flag),
                              static_cast<SIZE_TYPE>(n_q),
                              RAW_PTR(leaf));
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
