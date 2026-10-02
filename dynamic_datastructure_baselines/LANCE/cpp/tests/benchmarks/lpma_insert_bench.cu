/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Insertion cost and footprint growth for LPMA. See insert_report.h.
 *
 * Its fixed MAX_UPDATE_WIDTH scratch is charged to the build, since
 * init_rpma reserves it there, so the insertion delta reported here is the
 * level growth alone.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/insert_report.h"
#include "utilities/graph_source.h"

#include "benchmarks/legacy_thrust.h"  // must precede rpma.cuh

#include <rpma.cuh>

#include <thrust/device_vector.h>

#include <chrono>
#include <cstdint>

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

DEV_VEC_KEY packed(int32_t const* s, int32_t const* d, int64_t n)
{
  DEV_VEC_KEY keys(static_cast<size_t>(n));
  pack_kernel<<<1024, 256>>>(s, d, thrust::raw_pointer_cast(keys.data()), n);
  cudaDeviceSynchronize();
  return keys;
}

int64_t capacity_slots(RPMA const& rpma)
{
  return static_cast<int64_t>(rpma.segment_length) * ((int64_t{2} << rpma.tree_height) - 1);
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
  auto const batch = graph_src::insert_batch(source, args.pct / 100.0);
  auto const* name = graph_src::label(source);
  insertion::emit_batch("LPMA", name, args.pct, graph_src::batch_stats(source));

  auto base_keys  = packed(base.d_srcs, base.d_dsts, base.num_edges);
  auto batch_keys = packed(batch.d_srcs, batch.d_dsts, batch.num_edges);
  DEV_VEC_VALUE base_vals(static_cast<size_t>(base.num_edges), 1);
  DEV_VEC_VALUE batch_vals(static_cast<size_t>(batch.num_edges), 1);
  DEV_VEC_KEY q_base(static_cast<size_t>(base.num_edges));
  DEV_VEC_VALUE qf_base(static_cast<size_t>(base.num_edges), 0);
  DEV_VEC_KEY q_batch(static_cast<size_t>(batch.num_edges));
  DEV_VEC_VALUE qf_batch(static_cast<size_t>(batch.num_edges), 0);

  auto const before_build = insertion::device_used_bytes();

  auto const t0 = std::chrono::steady_clock::now();
  RPMA rpma;
  init_csr_rpma(rpma, static_cast<SIZE_TYPE>(base.num_vertices));
  cudaDeviceSynchronize();
  update_rpma(rpma, base_keys, base_vals, q_base, qf_base, 0);
  cudaDeviceSynchronize();
  auto const t1          = std::chrono::steady_clock::now();
  auto const after_build = insertion::device_used_bytes();
  auto const cap_base    = capacity_slots(rpma);

  // STREAMING: the batch arrives as N windows rather than in one call, each
  // inserted into the structure the previous windows have already grown.
  // See graph_source.h for the window model and insert_report.h for why the
  // STREAM line is kept separate from INSERT.
  if (args.stream_windows > 0) {
    auto const n = graph_src::stream_init(
      source, args.pct / 100.0, args.stream_windows, args.stream_hot,
      graph_src::parse_stream_order(args.stream_order));
    int64_t cum = 0;
    for (int w = 0; w < n; ++w) {
      auto const win = graph_src::stream_window(source, w);
      auto w_keys = packed(win.d_srcs, win.d_dsts, win.num_edges);
      DEV_VEC_VALUE w_vals(static_cast<size_t>(win.num_edges), 1);
      DEV_VEC_KEY   w_q(static_cast<size_t>(win.num_edges));
      DEV_VEC_VALUE w_qf(static_cast<size_t>(win.num_edges), 0);
      cudaDeviceSynchronize();
      auto const w0 = std::chrono::steady_clock::now();
      update_rpma(rpma, w_keys, w_vals, w_q, w_qf, 0);
      cudaDeviceSynchronize();
      auto const w1 = std::chrono::steady_clock::now();
      cum += win.num_edges;
      insertion::emit(insertion::Window{
        "LPMA", name, args.pct, w, n, args.stream_hot,
        args.stream_order,
        base.num_vertices, base.num_edges, win.num_edges, cum, -1,
        std::chrono::duration<double, std::milli>(w1 - w0).count(),
        after_build - before_build,
        insertion::device_used_bytes() - before_build, "dynamic"},
        graph_src::window_stats(source, w));
    }
    graph_src::destroy(source);
    return 0;
  }

  auto const t2 = std::chrono::steady_clock::now();
  update_rpma(rpma, batch_keys, batch_vals, q_batch, qf_batch, 0);
  cudaDeviceSynchronize();
  auto const t3           = std::chrono::steady_clock::now();
  auto const after_insert = insertion::device_used_bytes();

  char note[160];
  std::snprintf(note, sizeof(note),
                "dynamic; level slots %ld -> %ld", cap_base, capacity_slots(rpma));

  insertion::emit({"LPMA",
                   name,
                   args.pct,
                   base.num_vertices,
                   base.num_edges,
                   batch.num_edges,
                   -1,  // no per-batch applied count without a full slot scan
                   std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   std::chrono::duration<double, std::milli>(t3 - t2).count(),
                   after_build - before_build,
                   after_insert - before_build,
                   note});

  graph_src::destroy(source);
  return 0;
}
