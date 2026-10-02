/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Resident bytes after build, for GPMA. See footprint_report.h.
 *
 * A GPMA is one packed memory array over the whole graph, not one per vertex:
 * an edge is the 64-bit key (src << 32) | dst, so the array is sorted by
 * source and then by destination and a row is a contiguous run. Rows are
 * separated by a wall key (src << 32) | 0xFFFFFFFF written by init_csr_gpma,
 * which is why the live count below is num_edges + num_vertices and the wall
 * keys are subtracted back out of the edge figure.
 *
 *   used      live slots times the 16 bytes a slot costs (an 8 byte key and
 *             an 8 byte double value), plus the row offset array.
 *   reserved  the whole array, live or not. The gap is the PMA's density
 *             slack: GPMA keeps leaf density in [0.08, 0.92] and root density
 *             in [0.42, 0.84] (gpma.cuh:46-49), so an array that is legal can
 *             be a little over half empty, and that is the cost this baseline
 *             pays for keeping its keys in sorted order.
 *
 * The device heap and sync depth limits are GPMA's own requirement, not this
 * harness's: rebalancing_kernel allocates and launches from device code.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/footprint_report.h"
#include "utilities/graph_source.h"

#include "benchmarks/legacy_thrust.h"  // must precede gpma.cuh

#include <gpma.cuh>

#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>

#include <chrono>
#include <cstdint>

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

struct live_slot {
  KEY_TYPE const* keys;
  VALUE_TYPE const* values;

  __device__ bool operator()(SIZE_TYPE i) const
  {
    return keys[i] != KEY_NONE && values[i] != VALUE_NONE;
  }
};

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

  // gpma_demo's driver raises cudaLimitMallocHeapSize and
  // cudaLimitDevRuntimeSyncDepth here, because its wide-node rebalance used
  // to allocate and launch from device code. That path is a host loop now
  // (see the note on rebalancing_kernel in gpma.cuh), so neither limit is
  // needed; cudaLimitDevRuntimeSyncDepth no longer exists in CUDA 12 and the
  // error it returns is picked up by the next Thrust call as its own.

  auto const n = static_cast<size_t>(in.num_edges);
  DEV_VEC_KEY keys(n);
  DEV_VEC_VALUE values(n, 1);
  pack_kernel<<<1024, 256>>>(
    in.d_srcs, in.d_dsts, thrust::raw_pointer_cast(keys.data()), in.num_edges);
  cudaDeviceSynchronize();

  auto const before = footprint::device_used_bytes();
  auto const t0     = std::chrono::steady_clock::now();

  GPMA gpma;
  init_csr_gpma(gpma, static_cast<SIZE_TYPE>(in.num_vertices));
  cudaDeviceSynchronize();
  update_gpma(gpma, keys, values);
  cudaDeviceSynchronize();

  auto const after = footprint::device_used_bytes();
  auto const t1    = std::chrono::steady_clock::now();

  auto const capacity = static_cast<int64_t>(gpma.get_size());
  auto const live     = static_cast<int64_t>(
    thrust::count_if(thrust::device,
                     thrust::make_counting_iterator(SIZE_TYPE{0}),
                     thrust::make_counting_iterator(static_cast<SIZE_TYPE>(capacity)),
                     live_slot{thrust::raw_pointer_cast(gpma.keys.data()),
                               thrust::raw_pointer_cast(gpma.values.data())}));

  int64_t constexpr slot_bytes = sizeof(KEY_TYPE) + sizeof(VALUE_TYPE);
  auto const row_bytes =
    static_cast<int64_t>(gpma.row_offset.size()) * static_cast<int64_t>(sizeof(SIZE_TYPE));

  footprint::emit({"GPMA",
                   name,
                   in.num_vertices,
                   in.num_edges,
                   std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   live * slot_bytes + row_bytes,
                   capacity * slot_bytes + row_bytes,
                   after - before,
                   "dynamic"});

  graph_src::destroy(source);
  return 0;
}
