/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * ONE LINE PER DELETION WINDOW, THE SAME LINE FROM EVERY BASELINE.
 *
 * The pipeline is the lookup study's, edge for edge: build the base graph,
 * cut one percentage of it into N windows, insert window w. What is added is
 * a removal, so `insert_ms` and `delete_ms` are the same window's two halves
 * and the row carries both.
 *
 * TIMED SEPARATELY, NEVER FUSED. Every published number for these systems
 * folds deletion into an "update": PVLDB 11(1):107-120 reports one figure per
 * slide of its window, and the PVLDB 18(3):599-612 survey reports one
 * throughput per batch. Both are the sum of an insert and a delete, so
 * neither says what a deletion costs. Two clocks give the isolated number and
 * their sum gives the update number, from one run, and a reader can have
 * either without the two being confused.
 *
 * THE ANSWER IS KNOWN BEFORE THE WINDOW RUNS. graph_source fixes the plan
 * before the pipeline starts: each entry is either an edge that is present
 * when its window runs or a pair screened absent from the base and the whole
 * batch, and the windows are disjoint so nothing is removed twice.
 * `expect_removed` is the count of the present ones and `removed` is what the
 * structure reported. `wrong` is the disagreement, counted outside the timer,
 * and collect keeps a row with wrong > 0 out of the tables rather than
 * averaging it in.
 *
 * WHY MISSES ARE A COLUMN AND NOT AN AFTERTHOUGHT. IPDPS 2020's dynamic graph
 * paper deletes randomly generated pairs and says of its own numbers that
 * "the true number of deleted edges is much lower than the number of randomly
 * generated edges, hence resulting in less work in general". A deletion rate
 * measured that way is partly a measure of how often the draw missed, and the
 * miss rate varies per dataset. Here it is set, stated, and checked.
 *
 * `lag` AND `from` ARE THE WORKLOAD. A window that removes what it has just
 * inserted is measuring recency: the key is where the INSERT left it, which
 * for a hash is the shortest probe in its bucket and for an adjacency list is
 * the far end. A window that removes the previous window's, or a slice of the
 * base, is not. See graph_source.h.
 *
 * `freed_GiB` IS CAPACITY, NOT ALLOCATION, and it is the column the seven
 * systems disagree on most. None of them return memory to the driver on a
 * delete. What differs is whether the freed slot comes back: LANCE claims
 * either empty value so it does, GPMA and LPMA reuse theirs while insertions
 * and deletions stay balanced, and Gunrock deliberately does not, since
 * "tombstones are disregarded in edge insertion" buys it a faster insert at
 * the cost of the space. So `total_bytes` after a delete-heavy run is a
 * result rather than a diagnostic, and it is reported next to the time.
 */

#ifndef IPDPS_DELETION_REPORT_H
#define IPDPS_DELETION_REPORT_H

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace deletion {

inline int64_t device_used_bytes()
{
  cudaDeviceSynchronize();
  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  return static_cast<int64_t>(total_b - free_b);
}

struct Deletion {
  char const* baseline{"?"};
  char const* graph{"?"};
  double pct{0.0};              // the whole stream as a percentage of the base
  int w{0};                     // pipeline window index, 0-based
  int n_windows{0};             // stream windows + lag
  int lag{0};
  int64_t num_vertices{0};
  int64_t base_edges{0};
  int64_t insert_edges{0};      // this window's insertion, 0 once draining
  int64_t delete_edges{0};      // this window's removal set, 0 during the lag
  int64_t live_edges{0};        // the structure's own count after both halves
  double insert_ms{-1.0};
  double index_ms{-1.0};        // rebuilt before a removal can be found, 0 if none
  double delete_ms{-1.0};
  int64_t removed{-1};          // what the structure reported removing
  int64_t expect_removed{-1};   // how many of the set were present
  int64_t wrong{-1};            // |removed - expect_removed|, plus any survivor
  double freed_GiB{-1.0};       // key-slot capacity handed back, not memory released
  int64_t total_bytes{-1};      // resident after this window
  char const* from{"?"};        // base, batch, mixed
  char const* mix{"?"};         // hits, misses, mixed
  char const* mechanism{"?"};   // probe, search, scan
  char const* note{""};

  // WHAT THE STREAM PUT IN THIS WINDOW, filled from graph_src::window_stats
  // by the emit overload below. Without these the two stream knobs are
  // unverifiable from the output: `hot` only changes how many edges a window
  // holds and `order` only changes whose edges they are, and a timing column
  // shows neither. `period` says hot or quiet so the reader does not have to
  // infer it, and `edges_per_src` with `top_src_share` is the burst evidence,
  // sitting just above 1 for a shuffled order and rising with hub degree for
  // a bursty one.
  int64_t window_edges{-1};
  double window_pct{-1.0};
  char const* period{"?"};
  int64_t distinct_srcs{-1};
  double edges_per_src{-1.0};
  double top_src_share{-1.0};
};

inline void emit(Deletion const& r)
{
  auto const mib = [](int64_t b) {
    return b < 0 ? -1.0 : static_cast<double>(b) / (1024.0 * 1024.0);
  };
  // The number every prior study reports, kept as a derived column so it is
  // never mistaken for a measurement of either half.
  auto const update_ms =
    (r.insert_ms < 0.0 || r.delete_ms < 0.0) ? -1.0 : r.insert_ms + r.delete_ms;
  auto const ok = (r.wrong == 0) ? 1 : 0;

  std::printf(
    "DELETION baseline=%s graph=\"%s\" pct=%.3f w=%d n_windows=%d lag=%d "
    "V=%lld base_E=%lld insert_E=%lld delete_E=%lld live_E=%lld "
    "insert_ms=%.3f index_ms=%.3f delete_ms=%.3f update_ms=%.3f "
    "removed=%lld expect_removed=%lld wrong=%lld ok=%d "
    "freed_GiB=%.6f total_MiB=%.3f from=%s mix=%s mechanism=%s "
    "window_E=%lld window_pct=%.3f period=%s distinct_srcs=%lld "
    "edges_per_src=%.3f top_src_share=%.4f "
    "delete_Medges_per_s=%.3f ns_per_delete=%.3f note=\"%s\"\n",
    r.baseline,
    r.graph,
    r.pct,
    r.w,
    r.n_windows,
    r.lag,
    static_cast<long long>(r.num_vertices),
    static_cast<long long>(r.base_edges),
    static_cast<long long>(r.insert_edges),
    static_cast<long long>(r.delete_edges),
    static_cast<long long>(r.live_edges),
    r.insert_ms,
    r.index_ms,
    r.delete_ms,
    update_ms,
    static_cast<long long>(r.removed),
    static_cast<long long>(r.expect_removed),
    static_cast<long long>(r.wrong),
    ok,
    r.freed_GiB,
    mib(r.total_bytes),
    r.from,
    r.mix,
    r.mechanism,
    static_cast<long long>(r.window_edges),
    r.window_pct,
    r.period,
    static_cast<long long>(r.distinct_srcs),
    r.edges_per_src,
    r.top_src_share,
    (r.delete_ms <= 0.0 || r.delete_edges <= 0)
      ? -1.0
      : static_cast<double>(r.delete_edges) / (r.delete_ms * 1000.0),
    // Per-edge cost, which is what the three mechanisms are compared on: a
    // window time depends on how large the window came out.
    (r.delete_ms <= 0.0 || r.delete_edges <= 0)
      ? -1.0
      : r.delete_ms * 1.0e6 / static_cast<double>(r.delete_edges),
    r.note);
  std::fflush(stdout);
}

// Templated on the stats type so this header stays free of graph_source and
// its rmm/raft includes. Call it with graph_src::window_stats(source, w).
template <typename Stats>
inline void emit(Deletion r, Stats const& s)
{
  r.window_edges  = s.edges;
  r.window_pct    = s.pct_of_batch;
  r.period        = s.period;
  r.distinct_srcs = s.distinct_srcs;
  r.edges_per_src = s.edges_per_src;
  r.top_src_share = s.top_src_share;
  emit(r);
}

}  // namespace deletion

#endif  // IPDPS_DELETION_REPORT_H
