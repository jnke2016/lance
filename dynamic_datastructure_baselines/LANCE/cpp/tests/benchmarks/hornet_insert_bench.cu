/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Insertion cost and footprint growth for Hornet. See insert_report.h.
 *
 * The batch goes in through BatchUpdatePtr on the HOST, matching
 * HornetInsertTest.cu, and both duplicate-removal flags are left off because
 * graph_source already deduplicated the batch and differenced it against the
 * base; turning them on would time Hornet's duplicate detection instead of
 * its insertion.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/insert_report.h"
#include "utilities/graph_source.h"

#include "benchmarks/hornet_compat.h"  // must precede Core/Hornet.cuh

#include <Core/Hornet.cuh>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace xlib {
namespace detail {

// See hornet_footprint_bench.cu for why these are defined here.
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

// Also from SafeCudaAPI.cpp, reached by xlib's runtime device query, which
// insertion uses and the footprint path did not.
int cuGetDevice() noexcept
{
  int device_index = 0;
  cudaGetDevice(&device_index);
  return device_index;
}

namespace {

using vid_t     = int;
using degree_t  = int;
using Init      = hornet::HornetInit<vid_t>;
using HornetGPU = hornet::gpu::Hornet<vid_t>;
// DEVICE, not HOST. With a HOST BatchUpdatePtr, Hornet copies the batch over
// PCIe inside gpu::BatchUpdate, which would land inside the timed region and
// make Hornet's insertion time incomparable with the systems that take device
// pointers. Every baseline here starts from a batch already resident on the
// device; only device-side work is timed.
using UpdatePtr = hornet::BatchUpdatePtr<vid_t, hornet::EMPTY, hornet::DeviceType::DEVICE>;
using Update    = hornet::gpu::BatchUpdate<vid_t>;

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
  auto const batch = graph_src::host_insert_batch(source, args.pct / 100.0);
  auto const* name = graph_src::label(source);
  insertion::emit_batch("Hornet", name, args.pct, graph_src::batch_stats(source));

  // BatchUpdatePtr takes non-const pointers, so the batch is staged into
  // device buffers of its own here, outside the timed region.
  vid_t* d_bs = nullptr;
  vid_t* d_bd = nullptr;
  auto const batch_bytes = static_cast<size_t>(batch.num_edges) * sizeof(vid_t);
  cudaMalloc(&d_bs, batch_bytes);
  cudaMalloc(&d_bd, batch_bytes);
  cudaMemcpy(d_bs, batch.h_srcs, batch_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_bd, batch.h_dsts, batch_bytes, cudaMemcpyHostToDevice);
  cudaDeviceSynchronize();

  auto const before_build = insertion::device_used_bytes();

  auto const t0 = std::chrono::steady_clock::now();
  Init init(static_cast<vid_t>(csr.num_vertices),
            static_cast<degree_t>(csr.num_edges),
            csr.offsets,
            csr.indices);
  HornetGPU hornet(init);
  auto const t1          = std::chrono::steady_clock::now();
  auto const after_build = insertion::device_used_bytes();

  // The BatchUpdate is built inside the timer because it is device-side
  // bookkeeping, but the batch it points at is already resident.
  // STREAMING: the batch arrives as N windows rather than in one call, each
  // inserted into the structure the previous windows have already grown.
  // This is the path where Hornet has to find a larger block and copy the
  // neighbour list into it, over and over, which one shot never shows.
  if (args.stream_windows > 0) {
    auto const nw = graph_src::stream_init(
      source, args.pct / 100.0, args.stream_windows, args.stream_hot,
      graph_src::parse_stream_order(args.stream_order));
    int64_t cum = 0;
    for (int w = 0; w < nw; ++w) {
      auto const win = graph_src::host_stream_window(source, w);
      vid_t* d_ws = nullptr;
      vid_t* d_wd = nullptr;
      auto const wbytes = static_cast<size_t>(win.num_edges) * sizeof(vid_t);
      cudaMalloc(&d_ws, wbytes);
      cudaMalloc(&d_wd, wbytes);
      cudaMemcpy(d_ws, win.h_srcs, wbytes, cudaMemcpyHostToDevice);
      cudaMemcpy(d_wd, win.h_dsts, wbytes, cudaMemcpyHostToDevice);
      cudaDeviceSynchronize();

      auto const w0 = std::chrono::steady_clock::now();
      UpdatePtr wptr(static_cast<degree_t>(win.num_edges), d_ws, d_wd);
      Update wupd(wptr);
      hornet.insert(wupd, false /* removeBatchDuplicates */, false /* removeGraphDuplicates */);
      cudaDeviceSynchronize();
      auto const w1 = std::chrono::steady_clock::now();

      cum += win.num_edges;
      insertion::emit(insertion::Window{
        "Hornet", name, args.pct, w, nw, args.stream_hot,
        args.stream_order,
        csr.num_vertices, csr.num_edges, win.num_edges, cum, win.num_edges,
        std::chrono::duration<double, std::milli>(w1 - w0).count(),
        after_build - before_build,
        insertion::device_used_bytes() - before_build, "dynamic"},
        graph_src::window_stats(source, w));
      cudaFree(d_ws);
      cudaFree(d_wd);
    }
    graph_src::destroy(source);
    return 0;
  }

  auto const t2 = std::chrono::steady_clock::now();
  UpdatePtr ptr(static_cast<degree_t>(batch.num_edges), d_bs, d_bd);
  Update update(ptr);
  hornet.insert(update, false /* removeBatchDuplicates */, false /* removeGraphDuplicates */);
  cudaDeviceSynchronize();
  auto const t3           = std::chrono::steady_clock::now();
  auto const after_insert = insertion::device_used_bytes();

  insertion::emit({"Hornet",
                   name,
                   args.pct,
                   csr.num_vertices,
                   csr.num_edges,
                   batch.num_edges,
                   static_cast<int64_t>(hornet.nE()) - csr.num_edges,
                   std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   std::chrono::duration<double, std::milli>(t3 - t2).count(),
                   after_build - before_build,
                   after_insert - before_build,
                   "dynamic"});

  graph_src::destroy(source);
  return 0;
}
