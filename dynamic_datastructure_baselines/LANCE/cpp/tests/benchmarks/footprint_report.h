/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * ONE LINE PER MEASUREMENT, THE SAME LINE FROM EVERY BASELINE.
 *
 * Each baseline's footprint benchmark is its own binary, because they cannot
 * share a translation unit: cuStinger wants C++11 and its own cub, faimGraph a
 * CUDA 7.0 async build, GPMA a relocatable-device-code link, SlabHash a global
 * KEY_TYPE. What they do share is this output, so a sweep is a concatenation
 * of their stdout and the table is built by parsing, not by hand.
 *
 * THREE BYTE COUNTS, NOT ONE, and the difference between them is the point.
 *
 *   used      what the structure says it is holding: the slots that contain a
 *             key, plus its index. The number a paper's model predicts.
 *   reserved  what the structure asked its allocator for, including the growth
 *             slack a dynamic structure keeps so that the next insertion does
 *             not have to allocate. Hornet's power-of-two block rounding and
 *             a PMA's density bound both live here and both are real cost.
 *   device    cudaMemGetInfo before and after, which is the only number the
 *             GPU agrees with. It also catches the pool allocator's own slack
 *             and any scratch the build never freed.
 *
 * A baseline that cannot honestly report `used` or `reserved` writes -1 rather
 * than a guess. `device` is always available, so the cross-baseline column is
 * always populated.
 */

#ifndef IPDPS_FOOTPRINT_REPORT_H
#define IPDPS_FOOTPRINT_REPORT_H

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace footprint {

// cudaMemGetInfo, after a device sync so that nothing is still in flight.
inline int64_t device_used_bytes()
{
  cudaDeviceSynchronize();
  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  return static_cast<int64_t>(total_b - free_b);
}

struct Record {
  char const* baseline{"?"};
  char const* graph{"?"};
  int64_t num_vertices{0};
  int64_t num_edges{0};
  double build_ms{-1.0};
  int64_t used_bytes{-1};
  int64_t reserved_bytes{-1};
  int64_t device_bytes{-1};
  char const* note{""};
};

inline void emit(Record const& r)
{
  auto const mib = [](int64_t b) { return b < 0 ? -1.0 : static_cast<double>(b) / (1024.0 * 1024.0); };
  auto const per_edge = [&](int64_t b) {
    return (b < 0 || r.num_edges == 0) ? -1.0 : static_cast<double>(b) / static_cast<double>(r.num_edges);
  };

  std::printf(
    "FOOTPRINT baseline=%s graph=\"%s\" V=%lld E=%lld build_ms=%.3f "
    "used_MiB=%.3f reserved_MiB=%.3f device_MiB=%.3f "
    "used_B_per_edge=%.3f reserved_B_per_edge=%.3f device_B_per_edge=%.3f note=\"%s\"\n",
    r.baseline,
    r.graph,
    static_cast<long long>(r.num_vertices),
    static_cast<long long>(r.num_edges),
    r.build_ms,
    mib(r.used_bytes),
    mib(r.reserved_bytes),
    mib(r.device_bytes),
    per_edge(r.used_bytes),
    per_edge(r.reserved_bytes),
    per_edge(r.device_bytes),
    r.note);
  std::fflush(stdout);
}

}  // namespace footprint

#endif  // IPDPS_FOOTPRINT_REPORT_H
