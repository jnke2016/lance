/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * ONE LINE PER INSERTION, THE SAME LINE FROM EVERY BASELINE.
 *
 * The protocol is the same for all of them. Build the full base graph, then
 * insert one batch of edges the structure does not already hold, sized at a
 * fraction of the base edge count. Both halves are timed and measured
 * separately, because they answer different questions: the build is a bulk
 * load, the insertion is what a dynamic structure exists for.
 *
 * WHY THE BATCH IS NEW EDGES AND NOT A RE-INSERTION. Every one of these
 * systems short-circuits an edge it already holds, so re-inserting the base
 * measures duplicate detection rather than insertion. graph_source draws the
 * batch from a second generator stream and differences it against the base,
 * so the batch carries the base's degree skew without overlapping it.
 *
 * THREE MEMORY MARKS, because growth is the thing under test. `base` is what
 * the build left resident, `total` is what is resident after the insertion,
 * and their difference is what the batch cost. A structure that preallocated
 * generously shows a small delta and a large base; one sized to its edges
 * shows the opposite. Neither is better in isolation, which is why both are
 * reported rather than only the total.
 */

#ifndef IPDPS_INSERT_REPORT_H
#define IPDPS_INSERT_REPORT_H

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace insertion {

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
  double pct{0.0};          // batch size as a percentage of the base
  int64_t num_vertices{0};
  int64_t base_edges{0};
  int64_t batch_edges{0};   // edges offered to the structure
  int64_t applied_edges{-1};// edges it reports having taken, -1 if it does not say
  double build_ms{-1.0};
  double insert_ms{-1.0};
  int64_t base_bytes{-1};   // resident after the build
  int64_t total_bytes{-1};  // resident after the insertion
  char const* note{""};
};

inline void emit(Record const& r)
{
  auto const mib = [](int64_t b) {
    return b < 0 ? -1.0 : static_cast<double>(b) / (1024.0 * 1024.0);
  };
  auto const delta = (r.total_bytes < 0 || r.base_bytes < 0)
                       ? int64_t{-1}
                       : r.total_bytes - r.base_bytes;
  auto const total_edges = r.base_edges + r.batch_edges;

  std::printf(
    "INSERT baseline=%s graph=\"%s\" pct=%.3f V=%lld base_E=%lld batch_E=%lld "
    "applied_E=%lld build_ms=%.3f insert_ms=%.3f "
    "base_MiB=%.3f total_MiB=%.3f delta_MiB=%.3f "
    "total_B_per_edge=%.3f insert_Medges_per_s=%.3f note=\"%s\"\n",
    r.baseline,
    r.graph,
    r.pct,
    static_cast<long long>(r.num_vertices),
    static_cast<long long>(r.base_edges),
    static_cast<long long>(r.batch_edges),
    static_cast<long long>(r.applied_edges),
    r.build_ms,
    r.insert_ms,
    mib(r.base_bytes),
    mib(r.total_bytes),
    mib(delta),
    (r.total_bytes < 0 || total_edges == 0)
      ? -1.0
      : static_cast<double>(r.total_bytes) / static_cast<double>(total_edges),
    (r.insert_ms <= 0.0)
      ? -1.0
      : static_cast<double>(r.batch_edges) / (r.insert_ms * 1000.0),
    r.note);
  std::fflush(stdout);
}

// ONE LINE PER RUN, saying what is in the batch before anything is inserted.
//
// `--batch_gamma` changes WHICH edges the batch contains, and like the stream
// knobs it is invisible in a time, so it is reported rather than trusted.
// `top1_share` is the share of the batch whose major sits in the top 1% of
// vertices by BASE out-degree, a set fixed before the batch is drawn, so it is
// comparable across gammas and across datasets. It must rise with gamma; a run
// where it does not has not done what its flag says.
//
// Templated on the stats type so this header stays free of graph_source and
// its rmm/raft includes. Call it with graph_src::batch_stats(source).
template <typename Stats>
inline void emit_batch(char const* baseline, char const* graph, double pct, Stats const& s)
{
  std::printf("BATCH baseline=%s graph=\"%s\" pct=%.3f batch_E=%lld "
              "gamma=%.3f top1_share=%.4f top1_cutoff_deg=%lld\n",
              baseline,
              graph,
              pct,
              static_cast<long long>(s.edges),
              s.gamma,
              s.top1_share,
              static_cast<long long>(s.top1_cutoff_degree));
  std::fflush(stdout);
}

// ONE LINE PER WINDOW, for the streaming protocol.
//
// Separate from INSERT rather than folded into it, because the two answer
// different questions and must not be averaged together. INSERT is one batch
// into a freshly built structure. STREAM is the w-th of N batches into a
// structure that has already absorbed the previous w, which is where
// reserved space runs out and blocks are reallocated and copied again.
//
// `total_bytes` is the running resident figure after this window, so the
// sequence of STREAM lines for one run is the growth curve. `cum_edges` is
// how many batch edges have been inserted so far, base excluded.
struct Window {
  char const* baseline{"?"};
  char const* graph{"?"};
  double pct{0.0};           // the whole stream as a percentage of the base
  int w{0};                  // window index, 0-based
  int n_windows{0};
  double hot{0.0};           // timestamp skew the windows were cut with
  char const* order{"?"};    // arrival order the windows were cut with
  int64_t num_vertices{0};
  int64_t base_edges{0};
  int64_t window_edges{0};   // edges in this window
  int64_t cum_edges{0};      // batch edges inserted so far, including this one
  int64_t applied_edges{-1};
  double insert_ms{-1.0};
  int64_t base_bytes{-1};    // resident after the build, before any window
  int64_t total_bytes{-1};   // resident after this window
  char const* note{""};

  // WHAT THE STREAM PUT IN THIS WINDOW, filled from graph_src::window_stats
  // by the emit overload below, and reported for BOTH orders so the two are
  // read off the same columns rather than argued about. Neither knob is
  // visible in a time: `hot` only changes how many edges a window holds and
  // `order` only changes whose edges they are. `period` says hot or quiet so
  // the reader does not have to infer it from window_pct, and edges_per_src
  // with top_src_share is the burst evidence, sitting just above 1 under
  // uniform, where almost every edge brings a major of its own, and rising
  // with hub degree under bursty, where a woken hub delivers its whole
  // neighbourhood inside one window.
  double window_pct{-1.0};
  char const* period{"?"};
  int64_t distinct_srcs{-1};
  double edges_per_src{-1.0};
  double top_src_share{-1.0};
};

inline void emit(Window const& r)
{
  auto const mib = [](int64_t b) {
    return b < 0 ? -1.0 : static_cast<double>(b) / (1024.0 * 1024.0);
  };
  auto const delta = (r.total_bytes < 0 || r.base_bytes < 0)
                       ? int64_t{-1}
                       : r.total_bytes - r.base_bytes;
  auto const total_edges = r.base_edges + r.cum_edges;

  std::printf(
    "STREAM baseline=%s graph=\"%s\" pct=%.3f w=%d n_windows=%d hot=%.2f "
    "order=%s V=%lld base_E=%lld window_E=%lld cum_E=%lld applied_E=%lld "
    "insert_ms=%.3f base_MiB=%.3f total_MiB=%.3f delta_MiB=%.3f "
    "window_pct=%.3f period=%s distinct_srcs=%lld "
    "edges_per_src=%.3f top_src_share=%.4f "
    "total_B_per_edge=%.3f insert_Medges_per_s=%.3f note=\"%s\"\n",
    r.baseline,
    r.graph,
    r.pct,
    r.w,
    r.n_windows,
    r.hot,
    r.order,
    static_cast<long long>(r.num_vertices),
    static_cast<long long>(r.base_edges),
    static_cast<long long>(r.window_edges),
    static_cast<long long>(r.cum_edges),
    static_cast<long long>(r.applied_edges),
    r.insert_ms,
    mib(r.base_bytes),
    mib(r.total_bytes),
    mib(delta),
    r.window_pct,
    r.period,
    static_cast<long long>(r.distinct_srcs),
    r.edges_per_src,
    r.top_src_share,
    (r.total_bytes < 0 || total_edges == 0)
      ? -1.0
      : static_cast<double>(r.total_bytes) / static_cast<double>(total_edges),
    (r.insert_ms <= 0.0)
      ? -1.0
      : static_cast<double>(r.window_edges) / (r.insert_ms * 1000.0),
    r.note);
  std::fflush(stdout);
}

// Templated on the stats type so this header stays free of graph_source and
// its rmm/raft includes. Call it with graph_src::window_stats(source, w).
template <typename Stats>
inline void emit(Window r, Stats const& s)
{
  r.window_pct    = s.pct_of_batch;
  r.period        = s.period;
  r.distinct_srcs = s.distinct_srcs;
  r.edges_per_src = s.edges_per_src;
  r.top_src_share = s.top_src_share;
  emit(r);
}

}  // namespace insertion

#endif  // IPDPS_INSERT_REPORT_H
