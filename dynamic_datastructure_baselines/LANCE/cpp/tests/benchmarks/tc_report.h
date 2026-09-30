/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * ONE LINE PER TRIANGLE COUNT, THE SAME LINE FROM EVERY BASELINE.
 *
 * THE PROTOCOL IS THE SCAN AND PAGERANK STUDIES', unchanged. Build the base
 * graph, insert the batch as N windows into the same structure, and after
 * every window count the triangles of the whole graph and time it. The sweep
 * is cumulative, so a run always sits on a structure every preceding window
 * has already grown. See scan_report.h for the protocol itself; only what
 * differs for triangle counting is written down here.
 *
 * TWO PHASES, THE SAME TWO. `index_ms` is whatever a structure must build
 * before the count can start — for LANCE the bucket work list, for the CSR
 * baseline the degree-ordered directed graph — and `tc_ms` is the count
 * itself. `total_ms` is their sum. A structure is never charged for a
 * conversion inside the count, and never credited for hiding one outside the
 * timer. This is the column that matters most in this study, because the
 * whole claim being tested is that a dynamic structure need not rebuild an
 * orientation it can evaluate inline, and a rebuild would land here.
 *
 * THE OUTPUT IS ONE INTEGER, WHICH MAKES THIS THE EASIEST STUDY TO CHECK AND
 * THE LEAST FORGIVING. PageRank compares float vectors within a tolerance;
 * here two implementations either agree exactly or one of them is wrong.
 * `triangles` is what the baseline returned and `ref_triangles` is what it
 * was checked against, so `ok` is an equality and not a threshold.
 *
 * WHAT `ref_triangles` IS depends on what was available, and the benchmark
 * says which in `note` rather than here: a host count at a scale where that
 * is affordable, or the other lookup modes' answers at a scale where it is
 * not. The second is weaker — three modes sharing one walk could share one
 * bug — but it is not nothing, since the three disagree about which lanes
 * probe and a mapping error shows up as a disagreement.
 *
 * `triangles` IS COMPARABLE ACROSS BASELINES, unlike `pr_ms`, because the
 * quantity is defined by the graph and not by a formulation. A row whose
 * count differs from another baseline's on the same graph is a bug in one of
 * them. `tc_ms` is comparable only in the sense that the algorithms are the
 * same shape, an intersection per edge; a structure that stores a
 * materialised orientation does strictly less work in `tc_ms` and strictly
 * more in `index_ms`, which is why both are printed and why `total_ms` is the
 * number to read.
 *
 * THE DIVISOR IS ALREADY APPLIED, and it is 1. The CSR primitive returns the
 * sum of its base-edge accumulator undivided, which is 6x the count on a
 * symmetrised graph and 1x on a DODG, and leaves the caller to divide. Every
 * baseline here divides before reporting, so `triangles` is always the
 * triangle count and never a multiple of it.
 */

#ifndef IPDPS_TC_REPORT_H
#define IPDPS_TC_REPORT_H

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace tc {

inline int64_t device_used_bytes()
{
  cudaDeviceSynchronize();
  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  return static_cast<int64_t>(total_b - free_b);
}

struct Run {
  char const* baseline{"?"};
  char const* graph{"?"};
  double pct{0.0};          // the whole stream as a percentage of the base
  int w{0};                 // window index, 0-based
  int n_windows{0};
  int64_t num_vertices{0};
  int64_t base_edges{0};
  int64_t window_edges{0};  // edges in this window
  int64_t cum_edges{0};     // batch edges inserted so far, including this one
  double insert_ms{-1.0};   // this window's insertion, so the pipeline shows
  double index_ms{-1.0};    // work needed before the count can start, 0 if none
  double tc_ms{-1.0};       // the count itself
  int64_t triangles{-1};    // what this baseline returned, divisor applied
  // What it was checked against, and -1 when nothing checked it. `note` says
  // where the reference came from; see the header.
  int64_t ref_triangles{-1};
  int64_t live_edges{-1};   // edges the structure holds, for the edge rate
  int64_t total_bytes{-1};  // resident after this window
  char const* note{""};
};

inline void emit(Run const& r)
{
  auto const mib = [](int64_t b) {
    return b < 0 ? -1.0 : static_cast<double>(b) / (1024.0 * 1024.0);
  };
  auto const total_ms =
    (r.index_ms < 0.0 || r.tc_ms < 0.0) ? -1.0 : r.index_ms + r.tc_ms;

  // Unchecked is not the same as wrong, so it reports -1 rather than 0.
  auto const ok = (r.ref_triangles < 0) ? -1 : (r.triangles == r.ref_triangles ? 1 : 0);

  // Edges touched per second: one pass over every edge, the same denominator
  // the scan study uses, so the two are readable side by side. It undercounts
  // the real work by the intersection's inner walk, which is the point —
  // there is no portable way to count that across baselines, so this is a
  // throughput over the input and not over the operations.
  auto const rate = (total_ms <= 0.0 || r.live_edges < 0)
                      ? -1.0
                      : static_cast<double>(r.live_edges) / (total_ms * 1000.0);

  std::printf(
    "TRIANGLE baseline=%s graph=\"%s\" pct=%.3f w=%d n_windows=%d "
    "V=%lld base_E=%lld window_E=%lld cum_E=%lld "
    "insert_ms=%.3f index_ms=%.3f tc_ms=%.3f total_ms=%.3f "
    "triangles=%lld ref_triangles=%lld ok=%d "
    "total_MiB=%.3f tc_Medges_per_s=%.3f note=\"%s\"\n",
    r.baseline,
    r.graph,
    r.pct,
    r.w,
    r.n_windows,
    static_cast<long long>(r.num_vertices),
    static_cast<long long>(r.base_edges),
    static_cast<long long>(r.window_edges),
    static_cast<long long>(r.cum_edges),
    r.insert_ms,
    r.index_ms,
    r.tc_ms,
    total_ms,
    static_cast<long long>(r.triangles),
    static_cast<long long>(r.ref_triangles),
    ok,
    mib(r.total_bytes),
    rate,
    r.note);
  std::fflush(stdout);
}

}  // namespace tc

#endif  // IPDPS_TC_REPORT_H
