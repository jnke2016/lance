/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Resident bytes after build, for LPMA. See footprint_report.h.
 *
 * rpma.cuh and not LPMA's gpma.cuh: the directory ships both, but the flat
 * one is its reimplementation of GPMA and the leveled one is the structure
 * the paper is about. Keys are packed differently here, src << 42 | dst << 20,
 * leaving the low 20 bits for a timestamp this benchmark sets to zero.
 *
 *   used      live slots, which init plus the batch make num_edges plus one
 *             wall per vertex, times the 9 bytes a slot costs.
 *   reserved  the levels, segment_length * ((2 << tree_height) - 1) slots.
 *
 * THE SCRATCH IS REPORTED SEPARATELY AND IT IS THE LARGEST NUMBER HERE.
 * init_rpma unconditionally allocates six buffers of MAX_UPDATE_WIDTH =
 * 32 << 22 entries (rpma.cuh:55, 1786-1791), which is about 4 GiB regardless
 * of graph size. That is a real device allocation and `device` will show it,
 * so quoting only `reserved` for LPMA would understate it by more than the
 * structure itself costs at these scales. The note field carries it.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/footprint_report.h"
#include "utilities/graph_source.h"

#include "benchmarks/legacy_thrust.h"  // must precede rpma.cuh

#include <rpma.cuh>

#include <thrust/device_vector.h>

#include <chrono>
#include <cstdint>
#include <cstdio>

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
  graph_src::set_batch_gamma(source, args.batch_gamma);
  graph_src::set_stream_shape(source, graph_src::parse_stream_shape(args.stream_shape));
  auto const in    = graph_src::edges(source);
  auto const* name = graph_src::label(source);

  // No device heap or sync depth: the wide-node rebalance is a host loop now,
  // and cudaLimitDevRuntimeSyncDepth no longer exists in CUDA 12. See the
  // note on rebalancing_kernel in rpma.cuh.

  auto const n = static_cast<size_t>(in.num_edges);
  DEV_VEC_KEY keys(n);
  DEV_VEC_VALUE values(n, 1);
  DEV_VEC_KEY edgequery(n);
  DEV_VEC_VALUE edgequery_flag(n, 0);
  pack_kernel<<<1024, 256>>>(
    in.d_srcs, in.d_dsts, thrust::raw_pointer_cast(keys.data()), in.num_edges);
  cudaDeviceSynchronize();

  auto const before = footprint::device_used_bytes();
  auto const t0     = std::chrono::steady_clock::now();

  RPMA rpma;
  init_csr_rpma(rpma, static_cast<SIZE_TYPE>(in.num_vertices));
  cudaDeviceSynchronize();
  update_rpma(rpma, keys, values, edgequery, edgequery_flag, 0);
  cudaDeviceSynchronize();

  auto const after = footprint::device_used_bytes();
  auto const t1    = std::chrono::steady_clock::now();

  int64_t constexpr slot_bytes = sizeof(KEY_TYPE) + sizeof(VALUE_TYPE);
  auto const capacity =
    static_cast<int64_t>(rpma.segment_length) * ((int64_t{2} << rpma.tree_height) - 1);
  // One wall per vertex on top of the edges, as the reference test asserts.
  auto const live = in.num_edges + in.num_vertices;
  auto const csr_bytes =
    2 * (static_cast<int64_t>(in.num_vertices) + 1) * static_cast<int64_t>(sizeof(SIZE_TYPE));

  char note[128];
  std::snprintf(note, sizeof(note), "dynamic; fixed scratch MAX_UPDATE_WIDTH=%ld", MAX_UPDATE_WIDTH);

  footprint::emit({"LPMA",
                   name,
                   in.num_vertices,
                   in.num_edges,
                   std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   live * slot_bytes + csr_bytes,
                   capacity * slot_bytes + csr_bytes,
                   after - before,
                   note});

  graph_src::destroy(source);
  return 0;
}
