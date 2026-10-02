/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Resident bytes after build, for the public Hornet
 * (dynamic_datastructure_baselines/hornet). See footprint_report.h.
 *
 * `Core/Hornet.cuh` and not `Hornet.hpp`: the latter pulls in Graph/GraphStd,
 * Hornet's own file reader, which is the thing this harness replaces. The CSR
 * comes from graph_src on the HOST because HornetInitialize walks it in an
 * ordinary host loop (HornetInitialize.i.cuh:111).
 *
 * WHY THE BYTE COUNTS ARE COMPUTED AND NOT READ.
 *
 * Hornet exposes nV() and nE() and nothing else: the BlockArrayManager that
 * owns every edge allocation is a private member of gpu::Hornet with no
 * accessor and no iterator, so there is no way to ask it what it allocated.
 * Both numbers are therefore reconstructed from the allocation policy, which
 * is fixed and visible:
 *
 *   used      nE * sizeof(vid_t) for the edges, plus nV vertex records of
 *             TypeList<degree_t, byte_t*, degree_t, degree_t>.
 *   reserved  each vertex is given 1 << ceil_log2(degree) edge slots
 *             (HornetInitialize.i.cuh:127), so the slack is the gap up to the
 *             next power of two, summed. This is the number that makes Hornet
 *             larger than a CSR and it is the one the paper is about.
 *
 * `device` is measured, not computed, and is the check on both: it also
 * carries the block arrays' 2^23-slot granularity, which neither count above
 * predicts.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/footprint_report.h"
#include "utilities/graph_source.h"

#include "benchmarks/hornet_compat.h"  // must precede Core/Hornet.cuh

#include <Core/Hornet.cuh>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

/*
 * xlib's error reporter, which every SafeCudaAPI call in Hornet routes
 * through. Its definition lives in xlib/src/Device/Util/SafeCudaAPI.cpp, and
 * that file is the whole reason Hornet's CMake compiles all of xlib: taking
 * it alone does not work, because as a plain .cpp it never sees the
 * Host/Basic.hpp that declares xlib::byte_t. Supplying the three symbols here
 * is smaller than dragging in the file reader this harness exists to replace,
 * and the behaviour is the same one: report and abort.
 */
namespace xlib {
namespace detail {

void cudaErrorHandler(cudaError_t error,
                      char const* error_message,
                      char const* file,
                      int line,
                      char const* func_name)
{
  if (error == cudaSuccess) { return; }
  std::fprintf(stderr,
               "CUDA error: %s %s\n  at %s:%d in %s\n",
               cudaGetErrorString(error),
               error_message,
               file,
               line,
               func_name);
  std::exit(EXIT_FAILURE);
}

void getLastCudaError(char const* file, int line, char const* func_name)
{
  cudaErrorHandler(cudaGetLastError(), "", file, line, func_name);
}

void safe_call(cudaError_t error, char const* file, int line, char const* func_name)
{
  cudaErrorHandler(error, "", file, line, func_name);
}

}  // namespace detail
}  // namespace xlib

namespace {

using vid_t     = int;
using degree_t  = int;
using Init      = hornet::HornetInit<vid_t>;
using HornetGPU = hornet::gpu::Hornet<vid_t>;

// TypeList<degree_t, byte_t*, degree_t, degree_t>: degree, edge pointer,
// block size and the offset within the block. Hornet.cuh:69.
int64_t constexpr vertex_record_bytes =
  sizeof(degree_t) + sizeof(void*) + sizeof(degree_t) + sizeof(degree_t);

int64_t next_pow2(int64_t n)
{
  int64_t p = 1;
  while (p < n) { p <<= 1; }
  return p;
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
  auto const csr   = graph_src::host_csr(source);
  auto const* name = graph_src::label(source);

  auto const before = footprint::device_used_bytes();
  auto const t0     = std::chrono::steady_clock::now();

  Init init(static_cast<vid_t>(csr.num_vertices),
            static_cast<degree_t>(csr.num_edges),
            csr.offsets,
            csr.indices);
  HornetGPU hornet(init);

  auto const after = footprint::device_used_bytes();
  auto const t1    = std::chrono::steady_clock::now();

  int64_t const used = static_cast<int64_t>(csr.num_edges) * sizeof(vid_t) +
                       static_cast<int64_t>(csr.num_vertices) * vertex_record_bytes;

  int64_t slots = 0;
  for (int32_t v = 0; v < csr.num_vertices; ++v) {
    auto const d = static_cast<int64_t>(csr.offsets[v + 1] - csr.offsets[v]);
    if (d > 0) { slots += next_pow2(d); }
  }
  int64_t const reserved = slots * static_cast<int64_t>(sizeof(vid_t)) +
                           static_cast<int64_t>(csr.num_vertices) * vertex_record_bytes;

  footprint::emit({"Hornet",
                   name,
                   csr.num_vertices,
                   csr.num_edges,
                   std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   used,
                   reserved,
                   after - before,
                   "dynamic"});

  graph_src::destroy(source);
  return 0;
}
