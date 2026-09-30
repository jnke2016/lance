/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * ONE LINE PER LOOKUP BATCH, THE SAME LINE FROM EVERY BASELINE.
 *
 * The protocol follows the scan study: build the base graph, insert one
 * percentage of it as a batch cut into N windows, and after every window ask
 * a fixed set of point queries and time them. A lookup is therefore always
 * measured against the structure every preceding window has grown, which is
 * where depth and fragmentation show up.
 *
 * WHAT A LOOKUP IS NOT, ACROSS THESE SEVEN SYSTEMS. A scan is one operation
 * every structure supports the same way. A point query is not: three of them
 * answer it with a bounded probe, two by binary search because a PMA holds
 * its keys in order, and two only by scanning a neighbour list. The
 * `mechanism` column says which, because a number without it invites the
 * reader to compare an index against the absence of one.
 *
 *   probe   LANCE and Gunrock, a hash lookup independent of degree
 *   search  GPMA and LPMA, binary search over the sorted array
 *   scan    Hornet, cuSTINGER and faimGraph, linear in the degree
 *
 * THE ANSWER IS KNOWN BEFORE THE QUERY RUNS, which is what makes the check
 * exact. graph_source draws hits from the base graph and screens misses
 * against the base and the whole batch, so no query changes its answer as
 * windows land. `wrong` counts the queries whose result disagrees with that
 * answer and `found` counts the hits reported. A row with wrong > 0 is not a
 * slow lookup, it is an incorrect one, and collect.py keeps it out of the
 * tables rather than averaging it in.
 *
 * THE CHECK IS OUTSIDE THE TIMER. The comparison is a reduction over the
 * result buffer and runs after `lookup_ms` has been taken, so it cannot be
 * mistaken for part of the query cost. What is inside the timer is the query
 * kernel and nothing else: the query set is generated once per process and
 * the result buffer is allocated once, both before the pipeline starts.
 *
 * TWO PHASES, AS IN THE SCAN STUDY. `index_ms` is whatever a structure must
 * rebuild before it can answer, and `lookup_ms` is the answering. For the
 * PMAs and the probe systems it is 0, since insertion already leaves them
 * queryable. For the sorted Hornet variant it is the per-window re-sort of
 * the touched adjacency, which is charged here rather than hidden, because an
 * insertion appends and so destroys the order a binary search needs.
 *
 * ONE UNTIMED PASS RUNS FIRST. Whichever pass goes first pays for pulling the
 * structure into L2 and for growing the RMM pool, and the scan study measured
 * that as enough to invert the ordering of two passes over the same data.
 */

#ifndef IPDPS_LOOKUP_REPORT_H
#define IPDPS_LOOKUP_REPORT_H

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace lookup {

inline int64_t device_used_bytes()
{
  cudaDeviceSynchronize();
  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  return static_cast<int64_t>(total_b - free_b);
}

struct Lookup {
  char const* baseline{"?"};
  char const* graph{"?"};
  double pct{0.0};            // the whole stream as a percentage of the base
  int w{0};                   // window index, 0-based
  int n_windows{0};
  int64_t num_vertices{0};
  int64_t base_edges{0};
  int64_t window_edges{0};
  int64_t cum_edges{0};       // batch edges inserted so far, including this one
  double insert_ms{-1.0};     // this window's insertion, so the pipeline shows
  double index_ms{-1.0};      // work needed before answering, 0 if none
  double lookup_ms{-1.0};     // the queries themselves
  int64_t num_queries{0};
  int64_t found{-1};          // queries reported present
  int64_t expect_found{-1};   // queries that are present
  int64_t wrong{-1};          // results disagreeing with the known answer
  int64_t total_bytes{-1};    // resident after this window
  char const* mix{"?"};       // hits, misses, mixed
  char const* draw{"?"};      // edge_uniform, vertex_uniform
  char const* mechanism{"?"}; // probe, search, scan
  char const* note{""};
};

inline void emit(Lookup const& r)
{
  auto const mib = [](int64_t b) {
    return b < 0 ? -1.0 : static_cast<double>(b) / (1024.0 * 1024.0);
  };
  auto const total_ms =
    (r.index_ms < 0.0 || r.lookup_ms < 0.0) ? -1.0 : r.index_ms + r.lookup_ms;
  auto const ok = (r.wrong == 0) ? 1 : 0;

  std::printf(
    "LOOKUP baseline=%s graph=\"%s\" pct=%.3f w=%d n_windows=%d "
    "V=%lld base_E=%lld window_E=%lld cum_E=%lld "
    "insert_ms=%.3f index_ms=%.3f lookup_ms=%.3f total_ms=%.3f "
    "queries=%lld found=%lld expect_found=%lld wrong=%lld ok=%d "
    "total_MiB=%.3f mix=%s draw=%s mechanism=%s "
    "lookup_Mqueries_per_s=%.3f ns_per_query=%.3f note=\"%s\"\n",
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
    r.lookup_ms,
    total_ms,
    static_cast<long long>(r.num_queries),
    static_cast<long long>(r.found),
    static_cast<long long>(r.expect_found),
    static_cast<long long>(r.wrong),
    ok,
    mib(r.total_bytes),
    r.mix,
    r.draw,
    r.mechanism,
    (r.lookup_ms <= 0.0 || r.num_queries <= 0)
      ? -1.0
      : static_cast<double>(r.num_queries) / (r.lookup_ms * 1000.0),
    // Per-query cost, which is the number the three mechanisms are actually
    // compared on: a batch time depends on how many queries were asked.
    (r.lookup_ms <= 0.0 || r.num_queries <= 0)
      ? -1.0
      : r.lookup_ms * 1.0e6 / static_cast<double>(r.num_queries),
    r.note);
  std::fflush(stdout);
}

}  // namespace lookup

#endif  // IPDPS_LOOKUP_REPORT_H
