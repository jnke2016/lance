/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Neighborhood scan through an insertion pipeline, for cuStinger. See
 * scan_report.h for the protocol and the output contract.
 *
 * NO BALANCER, WHICH IS THE POINT. cuStinger ships no load-balancing pass, so
 * `index_ms` is the prefix sum over `used` that the output buffer needs and
 * nothing more, and the enumeration is a thread per vertex over its own
 * adjacency. A hub therefore runs its whole neighbor list in one thread while
 * the rest of the warp idles, which is the cost the flat work list exists to
 * avoid.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/scan_report.h"
#include "benchmarks/scan_sample.h"
#include "benchmarks/scan_stages.h"
#include "benchmarks/scan_verify.h"
#include "utilities/graph_source.h"

#include <update.hpp>

#include <cuStinger.hpp>

#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/scan.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// Outside the vertex id range, so a slot still holding it was never written.
constexpr vertexId_t kUnwritten = -1;

struct written {
  __device__ bool operator()(vertexId_t k) const { return k != kUnwritten; }
};

__global__ void take_used_kernel(cuStinger* cs, length_t* out, vertexId_t nv)
{
  auto const step = blockDim.x * gridDim.x;
  for (auto v = blockIdx.x * blockDim.x + threadIdx.x; v < nv; v += step) {
    out[v] = cs->dVD->getUsed()[v];
  }
}

// A BLOCK PER VERTEX, STRIDING THE ADJACENCY, which is cuStinger's own shape.
// Its internal kernels walk a neighbour list that way — see cuStinger.cu:208,
// `for (length_t e = threadIdx.x; e < olddVD->getUsed()[v]; e += blockDim.x)`
// — and the reason matters for the measurement. An earlier version here gave
// one THREAD the whole vertex, which serialises a hub's entire neighbour list
// onto one lane while the rest of the warp idles, and makes every read
// uncoalesced, since neighbouring threads sit on different vertices rather
// than on consecutive slots of one. That charged cuStinger for a
// decomposition it does not use.
//
// cuStinger ships no algorithm library in this checkout — src/ holds the
// structure, insertions, deletions and a duplicate check — so its own kernels
// are the only reference for the idiom.
__global__ void scan_kernel(cuStinger* cs,
                            length_t const* off,
                            vertexId_t* keys,
                            vertexId_t nv)
{
  for (vertexId_t v = blockIdx.x; v < nv; v += gridDim.x) {
    auto const n   = cs->dVD->getUsed()[v];
    auto const adj = cs->dVD->getAdj()[v]->dst;
    auto const at  = off[v];
    for (length_t e = threadIdx.x; e < n; e += blockDim.x) {
      keys[at + e] = adj[e];
    }
  }
}

// The same walk with the neighbours accumulated instead of stored, so
// `walk_ms` is the traversal and `scan_ms` is the traversal plus the store.
// The checksum is what keeps the loads from being dead once nothing is
// written; the count is what `scanned_E` is checked against.
//
// @p list, when it is not null, names the vertices to visit and @p nv is how
// many of them there are. That is the query half of a mixed batch: the same
// block-per-vertex walk, over a drawn sample instead of over everything. Null
// keeps the whole-graph walk, where the block index IS the vertex.
__global__ void walk_kernel(cuStinger* cs,
                            vertexId_t nv,
                            unsigned long long* n_out,
                            unsigned long long* sum_out,
                            int32_t const* list = nullptr)
{
  unsigned long long cnt = 0, sum = 0;
  for (vertexId_t i = blockIdx.x; i < nv; i += gridDim.x) {
    auto const v   = (list == nullptr) ? i : static_cast<vertexId_t>(list[i]);
    auto const n   = cs->dVD->getUsed()[v];
    auto const adj = cs->dVD->getAdj()[v]->dst;
    for (length_t e = threadIdx.x; e < n; e += blockDim.x) {
      sum += static_cast<unsigned long long>(static_cast<uint32_t>(adj[e]));
      ++cnt;
    }
  }
  // NOTE: MODIFIED FROM THE ORIGINAL. Every one of the 32 threads per block used
  // to atomicAdd into the SAME two global words, so walk_ms timed the serialised
  // contention on n_out/sum_out rather than the traversal -- 2.49 ms against a
  // 0.056 ms store at s15. Reduce within the warp first (blockDim is 32, one warp
  // per block at every launch site below) and add once per block, which is how
  // Hornet's WalkSink counts. ORIGINAL:
  //   atomicAdd(n_out, cnt);
  //   atomicAdd(sum_out, sum);
  for (int off = 16; off > 0; off >>= 1) {
    cnt += __shfl_down_sync(0xffffffffu, cnt, off);
    sum += __shfl_down_sync(0xffffffffu, sum, off);
  }
  if ((threadIdx.x & 31u) == 0u) {
    atomicAdd(n_out, cnt);
    atomicAdd(sum_out, sum);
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
  auto const csr   = graph_src::host_csr(source);
  auto const* name = graph_src::label(source);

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

  auto const before_build = scanning::device_used_bytes();

  cuStinger custing(defaultInitAllocater, defaultUpdateAllocater);
  custing.initializeCuStinger(init);
  cudaDeviceSynchronize();

  auto const nv = static_cast<vertexId_t>(csr.num_vertices);
  auto* d_cs    = custing.devicePtr();

  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  // THE QUERY HALF OF THE BATCH, off unless --scan_ratio asks for it; see
  // scan_sample.h. The base degrees come straight from the CSR offsets, and
  // each window's from its device copy, which is the same window
  // host_stream_window returns and is read here only to bump the table.
  scanning::reject_verify_with_sampling(args.verify, args.scan_ratio);
  scanning::Sampler sampler(args.scan_ratio, static_cast<uint64_t>(args.scan_seed),
                            csr.num_vertices);
  scanning::DegreeTable degs;
  if (sampler.on()) {
    degs.init(csr.num_vertices);
    degs.seed_from_host_offsets(csr.offsets);
  }

  // Every edge handed to the structure, so the scan can be checked against the
  // input and not only against a count. The base arrives as a host CSR here,
  // so its pairs are built on the host and moved once.
  thrust::device_vector<uint64_t> given;
  if (args.verify) {
    std::vector<uint64_t> h(static_cast<size_t>(csr.num_edges));
    for (int64_t v = 0; v < csr.num_vertices; ++v) {
      for (auto i = csr.offsets[v]; i < csr.offsets[v + 1]; ++i) {
        h[i] = (static_cast<uint64_t>(static_cast<uint32_t>(v)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(csr.indices[i]));
      }
    }
    given = h;
  }

  int64_t cum = 0;
  for (auto const& sl : slices) {
    auto const win = graph_src::host_stream_window(source, sl.w);
    auto const wn  = static_cast<length_t>(win.num_edges);
    BatchUpdateData wbud(wn, true, csr.num_vertices);
    std::memcpy(wbud.getSrc(), win.h_srcs, static_cast<size_t>(wn) * sizeof(vertexId_t));
    std::memcpy(wbud.getDst(), win.h_dsts, static_cast<size_t>(wn) * sizeof(vertexId_t));
    BatchUpdate wbu(wbud);

    length_t wallocs = 0;
    auto const w0 = std::chrono::steady_clock::now();
    custing.edgeInsertions(wbu, wallocs);
    cudaDeviceSynchronize();
    auto const w1 = std::chrono::steady_clock::now();
    cum += wn;

    if (args.verify) {
      auto const at = given.size();
      std::vector<uint64_t> h(static_cast<size_t>(wn));
      for (length_t i = 0; i < wn; ++i) {
        h[i] = (static_cast<uint64_t>(static_cast<uint32_t>(win.h_srcs[i])) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(win.h_dsts[i]));
      }
      given.resize(at + static_cast<size_t>(wn));
      thrust::copy(h.begin(), h.end(), given.begin() + at);
    }

    // THE MIXED BATCH. The walk alone, over the drawn sample, with no
    // materialising pass; see scan_report.h for why that mode has no scan_ms.
    if (sampler.on()) {
      auto const dwin = graph_src::stream_window(source, sl.w);
      degs.add(dwin.d_srcs, dwin.num_edges);
      int64_t k         = 0;
      auto const* d_smp = sampler.draw(scanning::scan_ops(wn, args.scan_ratio), sl.w, &k);

      // INDEX. The degree read and the prefix sum, which cuStinger needs
      // before it can place anything and which is whole-graph for it exactly
      // as every other baseline's index pass is. See molt_scan_bench.cu.
      auto const si0 = std::chrono::steady_clock::now();
      thrust::device_vector<length_t> s_used(nv, 0);
      take_used_kernel<<<4096, 256>>>(d_cs, thrust::raw_pointer_cast(s_used.data()), nv);
      cudaDeviceSynchronize();
      auto const si1 = std::chrono::steady_clock::now();

      thrust::device_vector<unsigned long long> s_acc(2, 0ULL);
      auto* d_sacc = thrust::raw_pointer_cast(s_acc.data());
      walk_kernel<<<65535, 32>>>(d_cs, static_cast<vertexId_t>(k), d_sacc, d_sacc + 1, d_smp);
      cudaDeviceSynchronize();

      s_acc[0] = 0; s_acc[1] = 0;
      auto const sk0 = std::chrono::steady_clock::now();
      walk_kernel<<<65535, 32>>>(d_cs, static_cast<vertexId_t>(k), d_sacc, d_sacc + 1, d_smp);
      cudaDeviceSynchronize();
      auto const sk1 = std::chrono::steady_clock::now();

      scanning::emit(scanning::Scan{
        "cuStinger", name, sl.pct, sl.w, sl.n_windows,
        csr.num_vertices, csr.num_edges, wn, cum,
        std::chrono::duration<double, std::milli>(w1 - w0).count(),
        std::chrono::duration<double, std::milli>(si1 - si0).count(), -1.0,
        static_cast<int64_t>(s_acc[0]), degs.sum_over(d_smp, k),
        scanning::device_used_bytes() - before_build, -1, "dynamic; no balancer",
        std::chrono::duration<double, std::milli>(sk1 - sk0).count(),
        args.scan_ratio, k});
      continue;
    }

    // INDEX. Everything done before a neighbor is read, including the output
    // allocation, so the split matches LANCE and Hornet.
    auto const i0 = std::chrono::steady_clock::now();
    thrust::device_vector<length_t> used(nv, 0);
    take_used_kernel<<<4096, 256>>>(d_cs, thrust::raw_pointer_cast(used.data()), nv);
    thrust::device_vector<length_t> offs(nv + 1, 0);
    thrust::exclusive_scan(used.begin(), used.end(), offs.begin());
    offs[nv] = offs[nv - 1] + used[nv - 1];
    auto const n_keys = static_cast<size_t>(offs[nv]);
    thrust::device_vector<vertexId_t> keys(n_keys);
    cudaDeviceSynchronize();
    auto const i1 = std::chrono::steady_clock::now();

    // WALK. One untimed pass first so both timers see a warm structure.
    thrust::device_vector<unsigned long long> acc(2, 0ULL);
    auto* d_acc = thrust::raw_pointer_cast(acc.data());
    walk_kernel<<<65535, 32>>>(d_cs, nv, d_acc, d_acc + 1);
    cudaDeviceSynchronize();

    acc[0] = 0; acc[1] = 0;
    auto const k0 = std::chrono::steady_clock::now();
    walk_kernel<<<65535, 32>>>(d_cs, nv, d_acc, d_acc + 1);
    cudaDeviceSynchronize();
    auto const k1 = std::chrono::steady_clock::now();
    auto const walked = static_cast<int64_t>(acc[0]);

    // Untimed. The old scanned_E was offs[nv], which is the prefix sum of the
    // degrees the index pass just read, so it compared the degrees against the
    // degrees and could not see a traversal that wrote fewer keys than it
    // claimed. Prefilling with a sentinel outside the vertex range makes the
    // count come from what the scan actually wrote.
    thrust::fill(keys.begin(), keys.end(), kUnwritten);
    cudaDeviceSynchronize();

    auto const s0 = std::chrono::steady_clock::now();
    scan_kernel<<<65535, 32>>>(d_cs,
                               thrust::raw_pointer_cast(offs.data()),
                               thrust::raw_pointer_cast(keys.data()),
                               nv);
    cudaDeviceSynchronize();
    auto const s1 = std::chrono::steady_clock::now();

    auto const scanned = static_cast<int64_t>(
      thrust::count_if(keys.begin(), keys.end(), written{}));

    // Untimed. The scan wrote into `keys` at the offsets `offs` gives, so the
    // owning vertex of each key comes from a binary search over those offsets.
    int verified = -1;
    if (args.verify) {
      auto got = scanning::csr_pairs(offs.begin(), offs.size(), keys.begin(), n_keys);
      verified = scanning::equal_multiset(given, got);
    }

    scanning::emit(scanning::Scan{
      "cuStinger", name, sl.pct, sl.w, sl.n_windows,
      csr.num_vertices, csr.num_edges, wn, cum,
      std::chrono::duration<double, std::milli>(w1 - w0).count(),
      std::chrono::duration<double, std::milli>(i1 - i0).count(),
      std::chrono::duration<double, std::milli>(s1 - s0).count(),
      scanned, csr.num_edges + cum,
      scanning::device_used_bytes() - before_build, verified, "dynamic; no balancer",
      std::chrono::duration<double, std::milli>(k1 - k0).count()});
    (void)walked;
  }

  graph_src::destroy(source);
  return 0;
}
