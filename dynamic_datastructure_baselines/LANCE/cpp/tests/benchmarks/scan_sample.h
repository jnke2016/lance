/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * THE MIXED UPDATE/SCAN BATCH, shared by every baseline so that all seven
 * scan the identical vertices in the identical order.
 *
 * WHAT THE RATIO IS. PVLDB 18(3):599-612 section 5.2.5 builds a batch holding
 * both updates and queries and sweeps "three update-query ratios: 25%, 50%,
 * and 75% updates", with "edge existence check and neighborhood scan as
 * possible queries". The percentage counts OPERATIONS and never cuts into a
 * neighbour list: a scan operation is one source vertex with its whole 1-hop
 * neighbourhood read. So a window holding `window_E` insertions is paired
 * with `window_E * (100 - R) / R` scans, and at R = 25 a window of 100 edges
 * is a 400-operation batch, 100 insertions and 300 vertices scanned in full.
 *
 * WHICH VERTICES. Section 5.3: "We uniformly sample vertices for 1-hop
 * neighborhood scans", so the draw is uniform over the whole vertex set and
 * not over the endpoints of the window. A vertex the window never touched is
 * as likely to be asked for as a hub it just grew, which is the point: the
 * query stream is independent of the update stream.
 *
 * WITHOUT REPLACEMENT, AND CLAMPED. A partial Fisher-Yates over the vertex
 * array draws k distinct vertices, so no structure is asked for the same
 * neighbour list twice inside one batch and every baseline's count is a plain
 * sum over distinct vertices rather than over a multiset. The consequence is
 * that k cannot exceed |V|; when the ratio asks for more the draw is clamped
 * and `scan_V` in the row says so, which is why that column is printed rather
 * than left to be recomputed from the ratio.
 *
 * THE DRAW IS NOT std::shuffle. libstdc++ and libc++ disagree on how a
 * distribution consumes a generator, and three of these baselines are built
 * with their own toolchains, so a standard-library draw would hand different
 * vertices to different baselines and quietly compare them on different work.
 * splitmix64 below is eight lines and produces the same sequence everywhere.
 *
 * EXPECTED NEIGHBOURS COME FROM THE INPUT, NOT FROM THE STRUCTURE.
 * DegreeTable accumulates the out-degree of every vertex as the edges are
 * handed over, so `expect_E` for a sampled scan is ground truth in exactly
 * the sense `base_E + cum_E` was for a whole-graph scan. Taking it from the
 * structure's own degree array instead would compare a structure against
 * itself, which is the failure scan_report.h already warns about for counts.
 */

#ifndef IPDPS_SCAN_SAMPLE_H
#define IPDPS_SCAN_SAMPLE_H

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace scanning {

namespace detail {

// Raw CUDA rather than thrust: GPMA and LPMA are compiled behind
// legacy_thrust.h and faimGraph behind its own include order, so a thrust
// algorithm here would not survive all seven translation units. `static`
// because this header is included by every one of them.
__global__ static void degree_hist_kernel(int32_t const* srcs, int64_t n, int64_t* deg)
{
  auto const step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    atomicAdd(reinterpret_cast<unsigned long long*>(deg + srcs[i]), 1ull);
  }
}

__global__ static void degree_seed_kernel(int32_t const* offsets, int64_t n_v, int64_t* deg)
{
  auto const step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (auto v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; v < n_v; v += step) {
    deg[v] = static_cast<int64_t>(offsets[v + 1] - offsets[v]);
  }
}

__global__ static void degree_gather_kernel(int64_t const* deg,
                                            int32_t const* sample,
                                            int64_t n,
                                            unsigned long long* out)
{
  unsigned long long acc = 0;
  auto const step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
    acc += static_cast<unsigned long long>(deg[sample[i]]);
  }
  atomicAdd(out, acc);
}

inline uint64_t splitmix64(uint64_t& state)
{
  state += 0x9E3779B97F4A7C15ull;
  auto z = state;
  z      = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z      = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

}  // namespace detail

/// How many scans accompany a window of @p window_edges insertions at an
/// update share of @p update_pct percent. 0 or 100 means no queries, which is
/// the update-only protocol every figure before this one ran.
inline int64_t scan_ops(int64_t window_edges, double update_pct)
{
  if (!(update_pct > 0.0) || update_pct >= 100.0) { return 0; }
  auto const n = static_cast<double>(window_edges) * (100.0 - update_pct) / update_pct;
  return static_cast<int64_t>(n + 0.5);
}

/**
 * @brief The query half of a mixed batch: k distinct vertices, drawn uniformly.
 *
 * One instance per run. The vertex array is built once and partially shuffled
 * per window, so a window costs O(k) rather than O(|V|) and successive windows
 * see different vertices.
 */
class Sampler {
 public:
  Sampler(double update_pct, uint64_t seed, int64_t num_vertices)
    : on_(update_pct > 0.0 && update_pct < 100.0), seed_(seed), n_v_(num_vertices)
  {
  }

  bool on() const { return on_; }

  /// The sampled vertices for window @p w, on the device. The returned pointer
  /// is owned by this object and is valid until the next call.
  int32_t const* draw(int64_t k, int w, int64_t* k_out)
  {
    if (k > n_v_) { k = n_v_; }
    if (k < 0) { k = 0; }
    *k_out = k;
    if (k == 0) { return nullptr; }

    if (pool_.empty()) {
      pool_.resize(static_cast<size_t>(n_v_));
      for (int64_t v = 0; v < n_v_; ++v) { pool_[static_cast<size_t>(v)] = static_cast<int32_t>(v); }
    }

    // Partial Fisher-Yates: the first k entries become a uniform draw without
    // replacement. The pool keeps whatever order the previous window left it
    // in, which is still uniform and saves re-initialising |V| entries.
    // Spelled out rather than `auto`: the literal is unsigned long long, so
    // `auto` would deduce that and not uint64_t, and splitmix64 takes a
    // uint64_t&, which on LP64 is unsigned long.
    uint64_t state = seed_ ^ (static_cast<uint64_t>(w) * 0x9E3779B97F4A7C15ull);
    for (int64_t i = 0; i < k; ++i) {
      auto const span = static_cast<uint64_t>(n_v_ - i);
      auto const j    = i + static_cast<int64_t>(detail::splitmix64(state) % span);
      auto const t    = pool_[static_cast<size_t>(i)];
      pool_[static_cast<size_t>(i)] = pool_[static_cast<size_t>(j)];
      pool_[static_cast<size_t>(j)] = t;
    }

    if (k > cap_) {
      if (d_sample_ != nullptr) { cudaFree(d_sample_); }
      cudaMalloc(&d_sample_, static_cast<size_t>(k) * sizeof(int32_t));
      cap_ = k;
    }
    cudaMemcpy(d_sample_, pool_.data(), static_cast<size_t>(k) * sizeof(int32_t),
               cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    return d_sample_;
  }

  ~Sampler()
  {
    if (d_sample_ != nullptr) { cudaFree(d_sample_); }
  }

  Sampler(Sampler const&)            = delete;
  Sampler& operator=(Sampler const&) = delete;

 private:
  bool on_{false};
  uint64_t seed_{0};
  int64_t n_v_{0};
  std::vector<int32_t> pool_;
  int32_t* d_sample_{nullptr};
  int64_t cap_{0};
};

/**
 * @brief Out-degree per vertex, accumulated from the edges as they are handed over.
 *
 * Ground truth for how many neighbours a sampled scan must return. Only built
 * when the scan is sampled, since a whole-graph scan already has
 * `base_E + cum_E` for the same purpose.
 */
class DegreeTable {
 public:
  void init(int64_t num_vertices)
  {
    n_v_ = num_vertices;
    cudaMalloc(&d_deg_, static_cast<size_t>(n_v_) * sizeof(int64_t));
    cudaMemset(d_deg_, 0, static_cast<size_t>(n_v_) * sizeof(int64_t));
    cudaMalloc(&d_acc_, sizeof(unsigned long long));
    cudaDeviceSynchronize();
  }

  bool active() const { return d_deg_ != nullptr; }

  /// Seed from a CSR offset array on the device, which is cheaper than a
  /// histogram over the base edge list and gives the same degrees.
  void seed_from_offsets(int32_t const* d_offsets)
  {
    detail::degree_seed_kernel<<<4096, 256>>>(d_offsets, n_v_, d_deg_);
    cudaDeviceSynchronize();
  }

  /// Seed from a CSR offset array on the host, for the baselines that hold
  /// the base that way.
  void seed_from_host_offsets(int32_t const* offsets)
  {
    std::vector<int64_t> h(static_cast<size_t>(n_v_));
    for (int64_t v = 0; v < n_v_; ++v) {
      h[static_cast<size_t>(v)] = static_cast<int64_t>(offsets[v + 1] - offsets[v]);
    }
    cudaMemcpy(d_deg_, h.data(), static_cast<size_t>(n_v_) * sizeof(int64_t),
               cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
  }

  void add(int32_t const* d_srcs, int64_t n)
  {
    detail::degree_hist_kernel<<<4096, 256>>>(d_srcs, n, d_deg_);
    cudaDeviceSynchronize();
  }

  int64_t sum_over(int32_t const* d_sample, int64_t n) const
  {
    if (n <= 0) { return 0; }
    cudaMemset(d_acc_, 0, sizeof(unsigned long long));
    detail::degree_gather_kernel<<<4096, 256>>>(d_deg_, d_sample, n, d_acc_);
    unsigned long long h = 0;
    cudaMemcpy(&h, d_acc_, sizeof(h), cudaMemcpyDeviceToHost);
    return static_cast<int64_t>(h);
  }

  ~DegreeTable()
  {
    if (d_deg_ != nullptr) { cudaFree(d_deg_); }
    if (d_acc_ != nullptr) { cudaFree(d_acc_); }
  }

  DegreeTable()                              = default;
  DegreeTable(DegreeTable const&)            = delete;
  DegreeTable& operator=(DegreeTable const&) = delete;

 private:
  int64_t* d_deg_{nullptr};
  unsigned long long* d_acc_{nullptr};
  int64_t n_v_{0};
};

/// --verify compares the enumerated adjacency against the whole input edge
/// list, which a sampled scan does not produce. Rather than report a 0 that
/// looks like a wrong answer, the benchmarks refuse the combination.
inline void reject_verify_with_sampling(bool verify, double update_pct)
{
  if (verify && update_pct > 0.0 && update_pct < 100.0) {
    std::fprintf(stderr,
                 "--verify compares the whole adjacency against the input and a sampled "
                 "scan enumerates only --scan_ratio's share of it; run one or the other\n");
    std::exit(2);
  }
}

}  // namespace scanning

#endif  // IPDPS_SCAN_SAMPLE_H
