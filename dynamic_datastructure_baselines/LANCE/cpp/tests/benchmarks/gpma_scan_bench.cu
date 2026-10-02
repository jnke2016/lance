/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Neighborhood scan through an insertion pipeline, for GPMA. See
 * scan_report.h for the protocol and the output contract.
 *
 * A PMA HAS NO INDEX TO REBUILD, so `index_ms` is 0 and the whole cost is the
 * enumeration. What the enumeration pays instead is the gaps: the array is
 * held at a density bound, so a scan reads every slot of the capacity and
 * keeps the live ones, which is why its cost tracks the array rather than the
 * edge count. GPMA balances inside its own kernels through a block-wide
 * ExclusiveSum, so that cost is inside `scan_ms` and cannot be separated
 * without splitting the kernel.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/scan_report.h"
#include "benchmarks/scan_sample.h"
#include "benchmarks/scan_stages.h"
#include "benchmarks/scan_verify.h"
#include "utilities/graph_source.h"

#include "benchmarks/legacy_thrust.h"  // must precede gpma.cuh

#include <gpma.cuh>

#include <thrust/copy.h>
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

// NEITHER A WALL NOR A SENTINEL IS AN EDGE, and both are live by GPMA's own
// test. init_csr_gpma seeds one row wall per vertex, key
// (src << 32) | COL_IDX_NONE, to delimit the rows, and init_gpma writes two
// KEY_MAX entries with value 1 "to keep minimal valid structure"
// (gpma.cuh:917). Counting them made the scan report exactly
// num_vertices + 2 more edges than the structure holds, which is what failed
// the count check at every scale. gpma_footprint_bench.cu subtracts the walls
// back out for the same reason.
struct live_slot {
  KEY_TYPE const* keys;
  VALUE_TYPE const* values;

  __device__ bool operator()(SIZE_TYPE i) const
  {
    auto const k = keys[i];
    return k != KEY_NONE && k != KEY_MAX && values[i] != VALUE_NONE &&
           (k & 0xFFFFFFFFull) != COL_IDX_NONE;
  }
};

struct take_key {
  KEY_TYPE const* keys;
  __device__ KEY_TYPE operator()(SIZE_TYPE i) const { return keys[i]; }
};

// A ROW AT A TIME THROUGH row_offset, which is how GPMA's own algorithms read
// the structure. gpma_pr.cuh bounds each row with row_offset[row] and
// row_offset[row+1] and gives it a vector of threads, striding the range; so
// does gpma_bfs.cuh. An earlier version here swept the whole capacity with a
// flat thrust pass, which only visits the same slots if the rows tile the
// array exactly — an assumption about GPMA's layout that this file has no
// business making.
__device__ __forceinline__ bool gpma_live(KEY_TYPE k, VALUE_TYPE v)
{
  return k != KEY_NONE && k != KEY_MAX && v != VALUE_NONE &&
         (k & 0xFFFFFFFFull) != COL_IDX_NONE;
}

__global__ void row_scan_kernel(SIZE_TYPE const* row_offset,
                                KEY_TYPE const* keys,
                                VALUE_TYPE const* values,
                                SIZE_TYPE row_num,
                                KEY_TYPE* out,
                                unsigned long long* cursor)
{
  for (SIZE_TYPE row = blockIdx.x; row < row_num; row += gridDim.x) {
    auto const beg = row_offset[row];
    auto const end = row_offset[row + 1];
    for (auto i = beg + threadIdx.x; i < end; i += blockDim.x) {
      auto const k = keys[i];
      if (gpma_live(k, values[i])) { out[atomicAdd(cursor, 1ULL)] = k; }
    }
  }
}

// @p list, when it is not null, names the rows to walk and @p row_num is how
// many of them there are. A GPMA row IS a vertex's neighbour list, so a drawn
// sample of vertices is a drawn sample of rows and the walk is unchanged
// otherwise. Null keeps the whole-array walk.
__global__ void row_walk_kernel(SIZE_TYPE const* row_offset,
                                KEY_TYPE const* keys,
                                VALUE_TYPE const* values,
                                SIZE_TYPE row_num,
                                unsigned long long* n_out,
                                unsigned long long* sum_out,
                                int32_t const* list = nullptr)
{
  unsigned long long cnt = 0, sum = 0;
  for (SIZE_TYPE i = blockIdx.x; i < row_num; i += gridDim.x) {
    auto const row = (list == nullptr) ? i : static_cast<SIZE_TYPE>(list[i]);
    auto const beg = row_offset[row];
    auto const end = row_offset[row + 1];
    for (auto i = beg + threadIdx.x; i < end; i += blockDim.x) {
      auto const k = keys[i];
      if (gpma_live(k, values[i])) {
        ++cnt;
        sum += static_cast<unsigned long long>(k);
      }
    }
  }
  atomicAdd(n_out, cnt);
  atomicAdd(sum_out, sum);
}

DEV_VEC_KEY packed(int32_t const* s, int32_t const* d, int64_t n)
{
  DEV_VEC_KEY keys(static_cast<size_t>(n));
  pack_kernel<<<1024, 256>>>(s, d, thrust::raw_pointer_cast(keys.data()), n);
  cudaDeviceSynchronize();
  return keys;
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

  auto base_keys = packed(base.d_srcs, base.d_dsts, base.num_edges);
  DEV_VEC_VALUE base_vals(static_cast<size_t>(base.num_edges), 1);

  auto const before_build = scanning::device_used_bytes();

  GPMA gpma;
  init_csr_gpma(gpma, static_cast<SIZE_TYPE>(base.num_vertices));
  cudaDeviceSynchronize();
  update_gpma(gpma, base_keys, base_vals);
  cudaDeviceSynchronize();

  auto const pcts    = scanning::parse_pcts(args.pcts);
  auto const slices  = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  // THE QUERY HALF OF THE BATCH, off unless --scan_ratio asks for it; see
  // scan_sample.h.
  scanning::reject_verify_with_sampling(args.verify, args.scan_ratio);
  scanning::Sampler sampler(args.scan_ratio, static_cast<uint64_t>(args.scan_seed),
                            base.num_vertices);
  scanning::DegreeTable degs;
  if (sampler.on()) {
    degs.init(base.num_vertices);
    degs.add(base.d_srcs, base.num_edges);
  }

  // Every edge handed to the structure, so the scan can be checked against the
  // input and not only against a count. Only under --verify, since it is a
  // second copy of the graph.
  thrust::device_vector<uint64_t> given;
  if (args.verify) {
    given.resize(static_cast<size_t>(base.num_edges));
    thrust::transform(thrust::device,
                      base.d_srcs, base.d_srcs + base.num_edges, base.d_dsts,
                      given.begin(), scanning::pack_t{});
  }

  int64_t cum = 0;
  for (auto const& sl : slices) {
    auto const win   = graph_src::stream_window(source, sl.w);
    auto const n_win = win.num_edges;
    auto w_keys      = packed(win.d_srcs, win.d_dsts, n_win);
    DEV_VEC_VALUE w_vals(static_cast<size_t>(n_win), 1);
    cudaDeviceSynchronize();

    auto const w0 = std::chrono::steady_clock::now();
    update_gpma(gpma, w_keys, w_vals);
    cudaDeviceSynchronize();
    auto const w1 = std::chrono::steady_clock::now();
    cum += n_win;

    if (args.verify) {
      auto const at = given.size();
      given.resize(at + static_cast<size_t>(n_win));
      thrust::transform(thrust::device,
                        win.d_srcs, win.d_srcs + n_win, win.d_dsts,
                        given.begin() + at, scanning::pack_t{});
    }

    // THE MIXED BATCH. The row walk alone, over the drawn sample, with no
    // materialising pass; see scan_report.h for why that mode has no scan_ms.
    // A PMA has no index to rebuild and this path allocates no output, so
    // index_ms is 0 here rather than the output allocation it is below.
    if (sampler.on()) {
      degs.add(win.d_srcs, n_win);
      int64_t k         = 0;
      auto const* d_smp = sampler.draw(scanning::scan_ops(n_win, args.scan_ratio), sl.w, &k);

      thrust::device_vector<unsigned long long> s_acc(2, 0ULL);
      auto* d_sacc      = thrust::raw_pointer_cast(s_acc.data());
      auto const* s_ro  = thrust::raw_pointer_cast(gpma.row_offset.data());
      auto const* s_k   = thrust::raw_pointer_cast(gpma.keys.data());
      auto const* s_v   = thrust::raw_pointer_cast(gpma.values.data());
      auto const s_rows = static_cast<SIZE_TYPE>(k);

      row_walk_kernel<<<65535, 32>>>(s_ro, s_k, s_v, s_rows, d_sacc, d_sacc + 1, d_smp);
      cudaDeviceSynchronize();

      s_acc[0] = 0; s_acc[1] = 0;
      auto const sk0 = std::chrono::steady_clock::now();
      row_walk_kernel<<<65535, 32>>>(s_ro, s_k, s_v, s_rows, d_sacc, d_sacc + 1, d_smp);
      cudaDeviceSynchronize();
      auto const sk1 = std::chrono::steady_clock::now();

      char s_note[96];
      std::snprintf(s_note, sizeof(s_note), "dynamic; slots=%lld; balancer in kernel",
                    static_cast<long long>(gpma.get_size()));

      scanning::emit(scanning::Scan{
        "GPMA", name, sl.pct, sl.w, sl.n_windows,
        base.num_vertices, base.num_edges, n_win, cum,
        std::chrono::duration<double, std::milli>(w1 - w0).count(),
        0.0, -1.0,
        static_cast<int64_t>(s_acc[0]), degs.sum_over(d_smp, k),
        scanning::device_used_bytes() - before_build, -1, s_note,
        std::chrono::duration<double, std::milli>(sk1 - sk0).count(),
        args.scan_ratio, k});
      continue;
    }

    // INDEX. No balancer, but the output cannot be allocated until the slot
    // count is read back, and that allocation is the same class of work LANCE
    // and Hornet charge to index_ms rather than leave unmeasured.
    auto const i0  = std::chrono::steady_clock::now();
    auto const cap = static_cast<SIZE_TYPE>(gpma.get_size());
    DEV_VEC_KEY out(static_cast<size_t>(cap));
    thrust::device_vector<unsigned long long> acc(2, 0ULL);
    cudaDeviceSynchronize();
    auto const i1 = std::chrono::steady_clock::now();

    auto const rows   = static_cast<SIZE_TYPE>(gpma.row_num);
    auto const* d_ro  = thrust::raw_pointer_cast(gpma.row_offset.data());
    auto const* d_k   = thrust::raw_pointer_cast(gpma.keys.data());
    auto const* d_v   = thrust::raw_pointer_cast(gpma.values.data());
    auto* d_acc       = thrust::raw_pointer_cast(acc.data());
    auto const blocks = 65535u;

    // WALK. The same row walk with the live slots counted instead of written,
    // so `walk_ms` is the traversal and `scan_ms` is the traversal plus the
    // store. One untimed pass first, so both timers see a warm array.
    row_walk_kernel<<<blocks, 32>>>(d_ro, d_k, d_v, rows, d_acc, d_acc + 1);
    cudaDeviceSynchronize();

    acc[0] = 0; acc[1] = 0;
    auto const k0 = std::chrono::steady_clock::now();
    row_walk_kernel<<<blocks, 32>>>(d_ro, d_k, d_v, rows, d_acc, d_acc + 1);
    cudaDeviceSynchronize();
    auto const k1     = std::chrono::steady_clock::now();
    auto const walked = static_cast<int64_t>(acc[0]);

    thrust::device_vector<unsigned long long> cursor(1, 0ULL);
    auto const s0 = std::chrono::steady_clock::now();
    row_scan_kernel<<<blocks, 32>>>(d_ro, d_k, d_v, rows,
                                    thrust::raw_pointer_cast(out.data()),
                                    thrust::raw_pointer_cast(cursor.data()));
    cudaDeviceSynchronize();
    auto const s1 = std::chrono::steady_clock::now();

    // Untimed. GPMA's keys already ARE packed (src << 32) | dst, so the
    // emitted prefix of `out` is the pair multiset with no owner lookup.
    int verified = -1;
    if (args.verify) {
      auto const n_got = static_cast<size_t>(cursor[0]);
      thrust::device_vector<uint64_t> got(n_got);
      thrust::copy(out.begin(), out.begin() + n_got, got.begin());
      verified = scanning::equal_multiset(given, got);
    }

    char note[96];
    std::snprintf(note, sizeof(note), "dynamic; slots=%lld; balancer in kernel",
                  static_cast<long long>(cap));

    scanning::emit(scanning::Scan{
      "GPMA", name, sl.pct, sl.w, sl.n_windows,
      base.num_vertices, base.num_edges, n_win, cum,
      std::chrono::duration<double, std::milli>(w1 - w0).count(),
      std::chrono::duration<double, std::milli>(i1 - i0).count(),
      std::chrono::duration<double, std::milli>(s1 - s0).count(),
      walked, base.num_edges + cum,
      scanning::device_used_bytes() - before_build, verified, note,
      std::chrono::duration<double, std::milli>(k1 - k0).count()});
  }

  graph_src::destroy(source);
  return 0;
}
