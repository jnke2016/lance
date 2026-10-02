/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Resident bytes after build, for cuStinger. See footprint_report.h.
 *
 * The CSR is taken on the HOST: initializeCuStinger walks off_[v+1] - off_[v]
 * in an ordinary host loop (cuStinger.cpp:92).
 *
 * cuStinger is the one baseline that reports its own occupancy, so both
 * numbers here are read rather than modelled:
 *
 *   used      getNumberEdgesUsed(), the sum of used[v], times bytesPerEdge.
 *   reserved  getNumberEdgesAllocated(), the sum of max[v], times the same.
 *             max[v] is what defaultInitAllocater returned for the degree,
 *             which is 1.5x it above degree 5 and a floor of 10 below
 *             (cuStinger.cpp:177-186). That growth margin is cuStinger's
 *             equivalent of Hornet's power-of-two rounding.
 *
 * Both exclude the vertex metadata, which is nv * getBytesPerVertex(), so it
 * is added to each. The memory manager's own edge blocks are a further
 * rounding on top and have no public getter, which is what `device` catches.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/footprint_report.h"
#include "utilities/graph_source.h"

// update.hpp first: cuStinger.hpp declares methods taking BatchUpdate without
// forward declaring it, and cuStinger's own driver gets away with it only
// because main.hpp happens to include them in this order.
#include <update.hpp>

#include <cuStinger.hpp>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

int main(int argc, char** argv)
{
  auto const args = bench::parse(argc, argv);

  auto* source = args.file ? graph_src::create_from_file(args.file, args.device, args.symmetrize)
                           : graph_src::create_rmat(
                               args.rmat_scale, args.rmat_edge_factor, args.device, args.symmetrize);
  graph_src::set_batch_gamma(source, args.batch_gamma);
  graph_src::set_stream_shape(source, graph_src::parse_stream_shape(args.stream_shape));
  auto const csr   = graph_src::host_csr(source);
  auto const* name = graph_src::label(source);

  // cuStinger's length_t and vertexId_t need not be int32, so the CSR is
  // restated in its own types rather than cast at the call.
  // No conversion, no copy: cuStinger's length_t and vertexId_t are both
  // int32_t, which is what graph_source hands out.
  static_assert(sizeof(length_t) == sizeof(int32_t), "cuStinger length_t is not 32-bit");
  static_assert(sizeof(vertexId_t) == sizeof(int32_t), "cuStinger vertexId_t is not 32-bit");
  auto* off = const_cast<length_t*>(reinterpret_cast<length_t const*>(csr.offsets));
  auto* adj = const_cast<vertexId_t*>(reinterpret_cast<vertexId_t const*>(csr.indices));

  cuStingerInitConfig init;
  init.initState  = eInitStateCSR;
  init.maxNV      = csr.num_vertices + 1;
  init.useVWeight = false;
  init.isSemantic = false;
  init.useEWeight = false;
  init.csrNV      = static_cast<vertexId_t>(csr.num_vertices);
  init.csrNE      = static_cast<length_t>(csr.num_edges);
  init.csrOff     = off;
  init.csrAdj     = adj;
  init.csrVW      = nullptr;
  init.csrEW      = nullptr;

  auto const before = footprint::device_used_bytes();
  auto const t0     = std::chrono::steady_clock::now();

  cuStinger custing(defaultInitAllocater, defaultUpdateAllocater);
  custing.initializeCuStinger(init);

  auto const after = footprint::device_used_bytes();
  auto const t1    = std::chrono::steady_clock::now();

  auto const per_edge   = static_cast<int64_t>(custing.getBytesPerEdge());
  auto const vertex_mem = static_cast<int64_t>(csr.num_vertices) * custing.getBytesPerVertex();

  footprint::emit({"cuStinger",
                   name,
                   csr.num_vertices,
                   csr.num_edges,
                   std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   static_cast<int64_t>(custing.getNumberEdgesUsed()) * per_edge + vertex_mem,
                   static_cast<int64_t>(custing.getNumberEdgesAllocated()) * per_edge + vertex_mem,
                   after - before,
                   "dynamic"});

  graph_src::destroy(source);
  return 0;
}
