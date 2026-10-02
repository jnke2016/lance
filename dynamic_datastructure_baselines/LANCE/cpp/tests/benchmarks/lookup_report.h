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
 * exact. graph_source draws every query and its arrival window up front, so
 * `expect_found` is read off a table rather than observed. `wrong` counts the
 * queries whose result disagrees with that answer and `found` counts the hits
 * reported. A row with wrong > 0 is not a slow lookup, it is an incorrect
 * one, and collect.py keeps it out of the tables rather than averaging it in.
 *
 * NOTE: the answer used to be one constant for the whole pipeline, because
 * hits were drawn from the base graph only. It is now a function of the
 * window, because half the queries ask about edges the pipeline itself
 * inserts and those are a legitimate miss until their window lands. That is
 * why `expect_found` rises down a column instead of repeating, and it is also
 * the only reason a dropped batch edge can be detected here at all: the old
 * query set never asked about a single inserted edge.
 *
 *   base_q   queries about the graph that was there before window 0
 *   batch_q  queries about edges the pipeline inserts, flipping from absent
 *            to present at their own window
 *   from     base, batch or both, the population axis, which is independent
 *            of mix, the answer axis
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
  int64_t base_q{-1};         // of those, drawn from the base graph
  int64_t batch_q{-1};        // of those, drawn from the insertion batch
  int64_t found{-1};          // queries reported present
  int64_t expect_found{-1};   // queries present AFTER this window, not overall
  int64_t wrong{-1};          // results disagreeing with the known answer
  int64_t total_bytes{-1};    // resident after this window
  char const* mix{"?"};       // hits, misses, mixed
  char const* draw{"?"};      // edge_uniform, vertex_uniform
  char const* from{"?"};      // base, batch, both
  char const* mechanism{"?"}; // probe, search, scan
  char const* note{""};

  // WHAT THE STREAM PUT IN THIS WINDOW, filled from graph_src::window_stats
  // by the emit overload below. Without these the two stream knobs are
  // unverifiable from the output: `hot` only changes how many edges a window
  // holds and `order` only changes whose edges they are, and a timing column
  // shows neither. `period` says hot or quiet so the reader does not have to
  // infer it, and `edges_per_src` with `top_src_share` is the burst evidence,
  // sitting just above 1 for a shuffled order and rising with hub degree for
  // a bursty one.
  double window_pct{-1.0};
  char const* period{"?"};
  int64_t distinct_srcs{-1};
  double edges_per_src{-1.0};
  double top_src_share{-1.0};

  // NOTE: added with --lookup_history, and added HERE, after everything the
  // benches pass positionally, on purpose. The seven lookup benches build
  // this struct by position, so a field inserted next to insert_ms would
  // shift every argument after it in all seven at once. These three are set
  // by name instead, the way the window_stats fields above are.
  //
  // Under `insert` they keep these defaults, which is every row measured so
  // far. Under `slide` each window expires a window's worth of the base
  // before admitting its arrivals, so delete_ms is that half and live_edges
  // is equal at every probe by construction: a probe at window 0 and a probe
  // after a full turnover see graphs of the same size sharing no edge.
  //
  // live_edges IS THE PLANNED COUNT, base + arrivals so far - expirations so
  // far, and not each structure's own counter. It is here to say what size
  // the probe ran against, which is the one thing a reader needs to know to
  // compare two probes. Whether a baseline's delete really removed what it
  // claimed is a different question, and the update study answers it with
  // every structure's own counter and its own re-probe; it is not re-answered
  // here.
  double delete_ms{-1.0};
  int64_t live_edges{-1};
  char const* history{"insert"};

  // WHAT A SLIDE COST, AND WHETHER IT WAS ONE CALL OR TWO. Same contract as
  // update_report.h, so a cell run by both studies can be compared field for
  // field: update_ms is always the whole slide, and insert_ms and delete_ms
  // are the halves where the API has two entry points and -1 where it has
  // one. The two PMAs have one, because deletion in a PMA is an update whose
  // value is the empty value, so arrivals and expirations go in together and
  // nothing inside the call separates them. That asymmetry is a result about
  // the designs rather than a limitation of this harness.
  double update_ms{-1.0};
  int fused{0};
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
    "insert_ms=%.3f delete_ms=%.3f update_ms=%.3f fused=%d "
    "index_ms=%.3f lookup_ms=%.3f total_ms=%.3f "
    "queries=%lld base_q=%lld batch_q=%lld "
    "found=%lld expect_found=%lld wrong=%lld ok=%d "
    "live_E=%lld history=%s "
    "total_MiB=%.3f mix=%s draw=%s from=%s mechanism=%s "
    "window_pct=%.3f period=%s distinct_srcs=%lld "
    "edges_per_src=%.3f top_src_share=%.4f "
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
    r.delete_ms,
    r.update_ms,
    r.fused,
    r.index_ms,
    r.lookup_ms,
    total_ms,
    static_cast<long long>(r.num_queries),
    static_cast<long long>(r.base_q),
    static_cast<long long>(r.batch_q),
    static_cast<long long>(r.found),
    static_cast<long long>(r.expect_found),
    static_cast<long long>(r.wrong),
    ok,
    static_cast<long long>(r.live_edges),
    r.history,
    mib(r.total_bytes),
    r.mix,
    r.draw,
    r.from,
    r.mechanism,
    r.window_pct,
    r.period,
    static_cast<long long>(r.distinct_srcs),
    r.edges_per_src,
    r.top_src_share,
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

// Templated on the stats type so this header stays free of graph_source and
// its rmm/raft includes. Call it with graph_src::window_stats(source, sl.w).
template <typename Stats>
inline void emit(Lookup r, Stats const& s)
{
  r.window_pct    = s.pct_of_batch;
  r.period        = s.period;
  r.distinct_srcs = s.distinct_srcs;
  r.edges_per_src = s.edges_per_src;
  r.top_src_share = s.top_src_share;
  emit(r);
}

}  // namespace lookup

#endif  // IPDPS_LOOKUP_REPORT_H
