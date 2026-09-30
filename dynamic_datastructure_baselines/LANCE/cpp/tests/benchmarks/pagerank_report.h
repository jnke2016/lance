/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * ONE LINE PER PAGERANK, THE SAME LINE FROM EVERY BASELINE.
 *
 * THE PROTOCOL IS THE SCAN STUDY'S, unchanged. Build the base graph, insert
 * the batch as N windows into the same structure, and after every window run
 * PageRank over the whole graph and time it. The sweep is cumulative, so a
 * run always sits on a structure every preceding window has already grown.
 * See scan_report.h and the scan README for the protocol itself; only what
 * differs for PageRank is written down here.
 *
 * ONE TIMED PHASE, NOT TWO. The scan study reported `walk_ms` and `scan_ms`
 * because materialising the keys was optional: a caller can walk a neighbour
 * list and accumulate without ever storing it. PageRank has no such choice,
 * it always writes its rank vector, so there is one number, `pr_ms`.
 *
 * TWO PHASES STILL, AND FOR THE SAME REASON. `index_ms` is whatever a
 * structure must build before the first iteration can start, and `pr_ms` is
 * the iterations themselves. `total_ms` is their sum. A structure is never
 * charged for a conversion inside an iteration, and never credited for
 * hiding one outside the timer.
 *
 * THE CHEAP CHECK IS `ranked_V`, the number of vertices that came back with a
 * finite, strictly positive rank, against `expect_V`. Every formulation here
 * adds a positive teleport term to every vertex, including the isolated ones,
 * so every vertex must have a rank; `ok` carries the verdict. It is also what
 * keeps the iterations off the dead-code path, since it reads the output.
 *
 * THE REAL CHECK IS `verified`, under --verify, which compares the rank
 * vector against a reference computed on the host from the same edges. A
 * count cannot do this job at all: PageRank's output is a float vector, so
 * nothing short of comparing the values catches an iteration that converged
 * to the wrong answer. `max_rel_err` reports how far off the worst vertex
 * was, so a near miss is distinguishable from a wrong answer.
 *
 * `iters` is how many iterations actually ran. It belongs next to the time,
 * because a structure that converges in fewer iterations is not faster per
 * iteration, and the two must not be confused when reading `pr_ms`.
 *
 * `pr_ms` IS NOT COMPARABLE ACROSS BASELINES, AND `recurrence` SAYS WHY.
 * Every baseline here runs the PageRank its own authors wrote, and the six
 * are six different computations: they disagree on the seed, on whether a
 * dangling vertex's rank is redistributed or dropped, on the direction the
 * edges are walked, and on what convergence means. Two of them converge to
 * different vectors on the same graph, by design. So `recurrence` names the
 * formulation on every row, `iters` says how many times it ran, and reading
 * one baseline's `pr_ms` against another's compares algorithms and not
 * structures. Within a baseline, across window sizes, it is a measurement of
 * the structure, which is what the sweep is for.
 */

#ifndef IPDPS_PAGERANK_REPORT_H
#define IPDPS_PAGERANK_REPORT_H

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace pagerank {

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
  double index_ms{-1.0};    // work needed before the first iteration, 0 if none
  double pr_ms{-1.0};       // the iterations themselves
  int iters{-1};            // iterations actually run
  int64_t ranked_vertices{-1};  // vertices with a finite, positive rank
  int64_t expect_vertices{-1};
  int64_t live_edges{-1};   // edges the structure holds, for the edge rate
  int64_t total_bytes{-1};  // resident after this window
  // -1 when the reference check did not run, otherwise whether every rank
  // matched the host reference within tolerance.
  int verified{-1};
  double max_rel_err{-1.0};  // worst relative error, -1 when not checked
  // How many iterations the host reference took, -1 when it did not run. Next
  // to `iters` because the two disagreeing is a different failure from the
  // ranks disagreeing, and without it a verified=0 cannot be told apart.
  int ref_iters{-1};
  // Which formulation ran, since each baseline runs its own. Read this before
  // reading pr_ms across rows from different baselines.
  char const* recurrence{"?"};
  char const* note{""};
};

inline void emit(Run const& r)
{
  auto const mib = [](int64_t b) {
    return b < 0 ? -1.0 : static_cast<double>(b) / (1024.0 * 1024.0);
  };
  auto const total_ms =
    (r.index_ms < 0.0 || r.pr_ms < 0.0) ? -1.0 : r.index_ms + r.pr_ms;
  auto const ok =
    (r.ranked_vertices >= 0 && r.ranked_vertices == r.expect_vertices) ? 1 : 0;

  // Edges touched per second: one pass over every edge per iteration, which
  // is what the push formulation does, so the rate is comparable with the
  // scan study's scan_Medges_per_s.
  auto const rate =
    (total_ms <= 0.0 || r.live_edges < 0 || r.iters < 1)
      ? -1.0
      : static_cast<double>(r.live_edges) * r.iters / (total_ms * 1000.0);

  std::printf(
    "PAGERANK baseline=%s graph=\"%s\" pct=%.3f w=%d n_windows=%d "
    "V=%lld base_E=%lld window_E=%lld cum_E=%lld "
    "insert_ms=%.3f index_ms=%.3f pr_ms=%.3f total_ms=%.3f iters=%d "
    "ref_iters=%d ranked_V=%lld expect_V=%lld ok=%d verified=%d max_rel_err=%.3e "
    "total_MiB=%.3f pr_Medges_per_s=%.3f recurrence=%s note=\"%s\"\n",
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
    r.pr_ms,
    total_ms,
    r.iters,
    r.ref_iters,
    static_cast<long long>(r.ranked_vertices),
    static_cast<long long>(r.expect_vertices),
    ok,
    r.verified,
    r.max_rel_err,
    mib(r.total_bytes),
    rate,
    r.recurrence,
    r.note);
  std::fflush(stdout);
}

}  // namespace pagerank

#endif  // IPDPS_PAGERANK_REPORT_H
