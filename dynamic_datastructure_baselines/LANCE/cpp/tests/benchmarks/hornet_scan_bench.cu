/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Neighborhood scan through an insertion pipeline, for Hornet. See
 * scan_report.h for the protocol and the output contract.
 *
 * HORNET IS THE ONE BASELINE WITH A COMPARABLE PREPASS. Its algorithms hold a
 * `load_balancing::BinarySearch` built from the graph and hand it to
 * `forAllEdges`, which is the same job LANCE's block list does: turn a flat
 * work id into a vertex and an offset so a hub cannot straggle a warp. It is
 * therefore constructed after every window and charged as `index_ms`, exactly
 * as LANCE's list is, rather than hoisted out of the measurement.
 *
 * The output cursor is one atomic per edge rather than per bucket, because
 * Hornet hands the operator one edge at a time and exposes no position within
 * the neighbor list. That is Hornet's shape, not a handicap imposed here.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/scan_report.h"
#include "benchmarks/scan_sample.h"
#include "benchmarks/scan_stages.h"
#include "utilities/graph_source.h"

#include "benchmarks/hornet_compat.h"  // must precede Core/Hornet.cuh

// HornetAlg.hpp is deliberately not included: it pulls in <Hornet.hpp> and
// with it xlib's GraphStd, whose StructureProp is defined in sources this
// target does not build. Only the two primitives the scan needs are taken.
#include <Core/Hornet.cuh>

#include <BasicTypes.hpp>
#include <LoadBalancing/BinarySearch.cuh>
#include <Operator++.cuh>

#include <thrust/binary_search.h>
#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/equal.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/inner_product.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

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

int cuGetDevice() noexcept
{
  int device_index = 0;
  cudaGetDevice(&device_index);
  return device_index;
}

namespace hornets_nest {
namespace {

using vid_t     = int;
using degree_t  = int;
using Init      = hornet::HornetInit<vid_t>;
using HornetGPU = hornet::gpu::Hornet<vid_t>;
using UpdatePtr = hornet::BatchUpdatePtr<vid_t, hornet::EMPTY, hornet::DeviceType::DEVICE>;
using Update    = hornet::gpu::BatchUpdate<vid_t>;

struct TakeDegree {
  degree_t* deg;
  OPERATOR(Vertex& v) { deg[v.id()] = v.degree(); }
};

// THE SINK IS THE WALK AND NOTHING ELSE. An earlier version placed every
// neighbor at off[src] + atomicAdd(cursor + src, 1), which charged the scan one
// atomic per edge, 64M of them at scale 24, and that is a property of how a
// result is stored rather than of how the structure is traversed. Here each
// thread accumulates into its own slot, so the traversal still has to read
// every neighbor and nothing can be optimised away, with no atomics at all.
// The reduction to a total happens afterwards, outside the timer.
//
// ONE SLOT PER THREAD, SIZED FROM THE GRID THE BALANCER ACTUALLY LAUNCHES.
// `cnt[tid] += 1u` is a plain read-modify-write, so it is correct only while
// every thread owns a distinct slot. The balancer sizes its own grid and the
// sink cannot see how large it is, so an earlier version masked the index into
// a fixed array; once the grid outgrew the mask two threads shared a slot and
// increments were lost, which is what made the count check fail by a few
// hundred edges in 523 M, varying window to window and sometimes zero.
//
// Widening the array is not a fix, only a smaller race: at scale 25 the grid
// reaches thread 43,638,367, so even 2^25 slots still alias. GridProbe below
// measures the grid in an untimed pass and the array is allocated to match, so
// the aliasing is gone by construction rather than made unlikely.
struct WalkSink {
  uint64_t* sum;
  uint32_t* cnt;
  OPERATOR(Vertex& v, Edge& e)
  {
    auto const tid = threadIdx.x + blockIdx.x * blockDim.x;
    sum[tid] += static_cast<uint64_t>(static_cast<uint32_t>(e.dst_id()));
    cnt[tid] += 1u;
  }
};

// The widest thread index the balancer launches, taken before the slot array
// EVERY EDGE THE STRUCTURE HOLDS, packed the way `given` is, so the two
// multisets can be compared. Untimed, and not part of the sink.
//
// A count cannot stand in for this, and an earlier version of this file left
// `verified` at -1 on the grounds that Hornet exposes no key buffer to compare.
// That was the one baseline here not checked against its input, and it was the
// one with something to find: a host/device disagreement in xlib's shared
// memory sizing left 4% of every inserted batch never written, while the
// degrees and the total edge count stayed exactly right. See the note on
// DeviceProperty::smem_per_block in xlib's DeviceProperties.i.cuh.
struct TakePairs {
  uint64_t* out;
  unsigned long long* cursor;
  OPERATOR(Vertex& v, Edge& e)
  {
    auto const at = atomicAdd(cursor, 1ull);
    out[at]       = (static_cast<uint64_t>(static_cast<uint32_t>(v.id())) << 32) |
              static_cast<uint64_t>(static_cast<uint32_t>(e.dst_id()));
  }
};

// is allocated. Untimed, and the only reason the sink can drop its mask.
struct GridProbe {
  uint32_t* hi;
  OPERATOR(Vertex& v, Edge& e)
  {
    atomicMax(hi, static_cast<uint32_t>(threadIdx.x + blockIdx.x * blockDim.x));
  }
};

struct pack_t {
  __device__ uint64_t operator()(thrust::tuple<vid_t, vid_t> t) const
  {
    return (static_cast<uint64_t>(static_cast<uint32_t>(thrust::get<0>(t))) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(thrust::get<1>(t)));
  }
};

}  // namespace
}  // namespace hornets_nest

using namespace hornets_nest;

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

  auto const before_build = scanning::device_used_bytes();

  Init init(static_cast<vid_t>(csr.num_vertices),
            static_cast<degree_t>(csr.num_edges),
            csr.offsets,
            csr.indices);
  HornetGPU hornet(init);
  cudaDeviceSynchronize();

  auto const n_v = static_cast<size_t>(csr.num_vertices);

  // Every edge handed to the structure, so the scan can be checked against the
  // input rather than against Hornet's own counts. Only under --verify.
  thrust::device_vector<uint64_t> given;
  if (args.verify) {
    given.resize(static_cast<size_t>(csr.num_edges));
    thrust::device_vector<vid_t> s(csr.num_edges), d(csr.num_edges);
    std::vector<vid_t> hs(csr.num_edges);
    for (int64_t v = 0; v < csr.num_vertices; ++v) {
      for (auto i = csr.offsets[v]; i < csr.offsets[v + 1]; ++i) {
        hs[i] = static_cast<vid_t>(v);
      }
    }
    thrust::copy(hs.begin(), hs.end(), s.begin());
    thrust::copy(csr.indices, csr.indices + csr.num_edges, d.begin());
    thrust::transform(thrust::make_zip_iterator(s.begin(), d.begin()),
                      thrust::make_zip_iterator(s.end(), d.end()),
                      given.begin(), pack_t{});
  }

  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  // THE QUERY HALF OF THE BATCH, off unless --scan_ratio asks for it; see
  // scan_sample.h. Hornet needs no new sink for it: forAllEdges already has
  // an overload taking a vertex array, which is how its algorithms traverse a
  // frontier rather than the whole graph.
  scanning::reject_verify_with_sampling(args.verify, args.scan_ratio);
  scanning::Sampler sampler(args.scan_ratio, static_cast<uint64_t>(args.scan_seed),
                            csr.num_vertices);
  scanning::DegreeTable degs;
  if (sampler.on()) {
    degs.init(csr.num_vertices);
    degs.seed_from_host_offsets(csr.offsets);
  }

  int64_t cum = 0;
  for (auto const& sl : slices) {
    auto const win    = graph_src::host_stream_window(source, sl.w);
    auto const n_win  = win.num_edges;
    vid_t* d_ws       = nullptr;
    vid_t* d_wd       = nullptr;
    auto const wbytes = static_cast<size_t>(n_win) * sizeof(vid_t);
    cudaMalloc(&d_ws, wbytes);
    cudaMalloc(&d_wd, wbytes);
    cudaMemcpy(d_ws, win.h_srcs, wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wd, win.h_dsts, wbytes, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    auto const w0 = std::chrono::steady_clock::now();
    UpdatePtr wptr(static_cast<degree_t>(n_win), d_ws, d_wd);
    Update wupd(wptr);
    hornet.insert(wupd, false /* removeBatchDuplicates */, false /* removeGraphDuplicates */);
    cudaDeviceSynchronize();
    auto const w1 = std::chrono::steady_clock::now();
    cum += n_win;

    if (args.verify) {
      auto const at = given.size();
      given.resize(at + static_cast<size_t>(n_win));
      thrust::device_ptr<vid_t> ws(d_ws), wd(d_wd);
      thrust::transform(thrust::make_zip_iterator(ws, wd),
                        thrust::make_zip_iterator(ws + n_win, wd + n_win),
                        given.begin() + at, pack_t{});
    }

    // INDEX. The balancer alone, which is what Hornet must build before it can
    // traverse; the output offsets the old sink needed are gone with it.
    auto const i0 = std::chrono::steady_clock::now();
    load_balancing::BinarySearch lb(hornet);
    cudaDeviceSynchronize();
    auto const i1 = std::chrono::steady_clock::now();

    // In a mixed batch the traversal covers the drawn sample instead of every
    // vertex, through forAllEdges' vertex-array overload.
    int64_t k            = 0;
    int32_t const* d_smp = nullptr;
    if (sampler.on()) {
      degs.add(d_ws, n_win);
      d_smp = sampler.draw(scanning::scan_ops(n_win, args.scan_ratio), sl.w, &k);
    }

    // Untimed: measure the grid, then give it exactly one slot per thread.
    thrust::device_vector<uint32_t> hi(1, 0);
    if (sampler.on()) {
      forAllEdges(hornet, d_smp, static_cast<int>(k),
                  GridProbe{thrust::raw_pointer_cast(hi.data())}, lb);
    } else {
      forAllEdges(hornet, GridProbe{thrust::raw_pointer_cast(hi.data())}, lb);
    }
    cudaDeviceSynchronize();
    auto const max_tid   = static_cast<size_t>(hi[0]);
    size_t const n_slots = max_tid + 1;

    thrust::device_vector<uint64_t> sum(n_slots, 0);
    thrust::device_vector<uint32_t> cnt(n_slots, 0);

    auto const s0 = std::chrono::steady_clock::now();
    if (sampler.on()) {
      forAllEdges(hornet, d_smp, static_cast<int>(k),
                  WalkSink{thrust::raw_pointer_cast(sum.data()),
                           thrust::raw_pointer_cast(cnt.data())},
                  lb);
    } else {
      forAllEdges(hornet,
                  WalkSink{thrust::raw_pointer_cast(sum.data()),
                           thrust::raw_pointer_cast(cnt.data())},
                  lb);
    }
    cudaDeviceSynchronize();
    auto const s1 = std::chrono::steady_clock::now();

    auto const scanned = static_cast<int64_t>(
      thrust::reduce(cnt.begin(), cnt.end(), uint64_t{0}));

    // Both checks, not just the count.
    int verified   = -1;
    int64_t bad    = 0;
    size_t written = 0;
    if (args.verify) {
      thrust::device_vector<uint64_t> got(given.size(), 0ull);
      thrust::device_vector<unsigned long long> cursor(1, 0ull);
      forAllEdges(hornet,
                  TakePairs{thrust::raw_pointer_cast(got.data()),
                            thrust::raw_pointer_cast(cursor.data())},
                  lb);
      cudaDeviceSynchronize();
      written = static_cast<size_t>(cursor[0]);

      thrust::device_vector<uint64_t> want = given;
      thrust::sort(got.begin(), got.end());
      thrust::sort(want.begin(), want.end());
      bad = static_cast<int64_t>(want.size()) -
            static_cast<int64_t>(thrust::inner_product(
              got.begin(), got.end(), want.begin(), size_t{0},
              thrust::plus<size_t>(), thrust::equal_to<uint64_t>()));
      verified = (written == given.size() && bad == 0) ? 1 : 0;
    }

    char note[96];
    if (verified == 0) {
      std::snprintf(note, sizeof(note), "dynamic misplaced=%lld of %zu", (long long)bad,
                    given.size());
    } else {
      std::snprintf(note, sizeof(note), "dynamic max_tid=%zu slots=%zu", max_tid, n_slots);
    }

    // THE SINK IS THE WALK EITHER WAY, so a mixed batch reports it in walk_ms
    // and leaves scan_ms absent, which is the column every baseline uses for
    // this mode. A whole-graph row keeps reporting it as scan_ms, which is
    // where every Hornet number already on record sits.
    auto const sink_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
    scanning::emit(scanning::Scan{
      "Hornet", name, sl.pct, sl.w, sl.n_windows,
      csr.num_vertices, csr.num_edges, n_win, cum,
      std::chrono::duration<double, std::milli>(w1 - w0).count(),
      std::chrono::duration<double, std::milli>(i1 - i0).count(),
      sampler.on() ? -1.0 : sink_ms,
      scanned,
      sampler.on() ? degs.sum_over(d_smp, k) : csr.num_edges + cum,
      scanning::device_used_bytes() - before_build, verified, note,
      sampler.on() ? sink_ms : -1.0,
      args.scan_ratio, sampler.on() ? k : int64_t{-1}});

    cudaFree(d_ws);
    cudaFree(d_wd);
  }

  graph_src::destroy(source);
  return 0;
}
