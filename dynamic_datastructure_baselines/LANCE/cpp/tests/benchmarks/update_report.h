/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * ONE LINE PER SLIDE OF A SLIDING WINDOW, THE SAME LINE FROM EVERY BASELINE.
 *
 * This is the protocol of PVLDB 11(1):107-120 rather than this project's
 * growing-insertion one. Its Stream Setup says "we adopt a sliding window
 * setup where the window contains a fixed number of edges. Whenever the window
 * slides, we need to update the graph by deleting expired edges and inserting
 * arrived edges", so a slide removes exactly as many edges as it adds and the
 * live count never moves. `live_E` is that count and `drift` is how far it has
 * moved from the base; a row with drift != 0 is a defect, not a workload.
 *
 * WHY THIS EXISTS NEXT TO deletion_report.h. That study times an insert and a
 * delete separately and reports their SUM as `update_ms`, which is the closest
 * a two-call harness can get to a published update figure. Here the fused call
 * is timed directly where a system has one, so `update_ms` is a measurement
 * rather than a sum, and the two studies together bound whatever the fusion
 * saves or costs.
 *
 * ONLY TWO OF THE SEVEN CAN ACTUALLY FUSE, and `fused` says which.
 *
 *   fused=1   GPMA and LPMA. Neither has a delete function at all: deletion
 *             is an update whose value is the empty value, so one array of
 *             keys with 1 beside the arrivals and VALUE_NONE beside the
 *             expirations is a single update_gpma or update_rpma call. This
 *             is exactly what gpma_demo.cu does, building `step * 2` keys per
 *             slide and passing them once.
 *   fused=0   LANCE, Hornet, cuSTINGER, faimGraph and Gunrock. Each has two
 *             separate entry points, molt_insert_edges and molt_delete_edges,
 *             insert and erase, edgeInsertions and edgeDeletions,
 *             edgeInsertion and edgeDeletion, InsertEdgesBatch and
 *             DeleteEdgesBatch. There is no API that takes both, so the row
 *             reports the two calls and their sum, and `insert_ms` and
 *             `delete_ms` stay populated.
 *
 * That asymmetry is a result, not a harness limitation: a PMA pays one sort
 * and one rebalance pass for the whole slide, while every other system pays
 * two batch passes over the structure. Reporting one number for both without
 * the `fused` column would hide it.
 *
 * WHEN fused=1 THE HALVES ARE NOT SEPARABLE, so `insert_ms` and `delete_ms`
 * are -1 rather than a guess. `--fuse 0` runs the same two systems as two
 * calls so the delta is measurable instead of argued about.
 *
 * THE PLAN IS FIXED BEFORE THE PIPELINE STARTS. graph_source draws the expiry
 * set as a permutation of the base cut on the arrival windows' own
 * boundaries, so slide j removes as many base edges as it inserts and the
 * windows are disjoint. Every expiry is therefore an edge that is live when
 * its slide runs: `expect_removed` equals `delete_E`, and a `removed` below it
 * is a lost deletion rather than a draw that missed.
 *
 * freed_GiB IS CAPACITY, NOT ALLOCATION, and it matters more here than in the
 * deletion study because the live edge count is constant. None of the seven
 * returns memory to the driver on a delete, and GPMA's own discount is
 * explicit: "in the sliding window models where the numbers of insertions and
 * deletions are often equal, the lazy deletions can be performed via marking
 * the location as deleted without triggering the density maintenance and
 * recycling for new insertions". So a rising total_MiB at a constant live_E
 * is the result this protocol is built to expose, and the paper reports no
 * memory figure of any kind to compare it against.
 */

#ifndef IPDPS_UPDATE_REPORT_H
#define IPDPS_UPDATE_REPORT_H

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace update {

inline int64_t device_used_bytes()
{
  cudaDeviceSynchronize();
  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  return static_cast<int64_t>(total_b - free_b);
}

struct Update {
  char const* baseline{"?"};
  char const* graph{"?"};
  double pct{0.0};              // the whole stream as a percentage of the base
  int w{0};                     // slide index, 0-based
  int n_windows{0};
  int64_t num_vertices{0};
  int64_t base_edges{0};
  int64_t insert_edges{0};      // arrivals in this slide
  int64_t delete_edges{0};      // expirations, equal to insert_edges by plan
  int64_t live_edges{0};        // the structure's own count after the slide
  double update_ms{-1.0};       // MEASURED: the fused call, or the two summed
  double insert_ms{-1.0};       // -1 when fused, since the halves do not split
  double index_ms{-1.0};        // rebuilt before the slide can be answered
  double delete_ms{-1.0};       // -1 when fused
  int64_t removed{-1};          // what the structure reported removing
  int64_t expect_removed{-1};   // how many of the expiry set were live
  int64_t wrong{-1};            // the disagreement, plus any survivor
  double freed_GiB{-1.0};       // key-slot capacity handed back, not memory
  int64_t total_bytes{-1};      // resident after this slide
  int fused{0};                 // 1 when one call carried both halves
  char const* mechanism{"?"};   // probe, search, scan
  char const* note{""};

  // WHAT THE ARRIVAL MODEL PUT IN THIS SLIDE, filled from
  // graph_src::window_stats by the emit overload below. Without these I1 and
  // I2 are unverifiable from the output: `hot` and `shape` only change how
  // many edges a slide holds, `order` only changes whose edges they are, and
  // `gamma` only changes which edges are in the batch at all, none of which a
  // timing column shows. `edges_per_src` with `top_src_share` is the burst
  // evidence, sitting just above 1 for a shuffled order and rising with hub
  // degree for a bursty one.
  int64_t window_edges{-1};
  double window_pct{-1.0};
  char const* period{"?"};
  int64_t distinct_srcs{-1};
  double edges_per_src{-1.0};
  double top_src_share{-1.0};
};

inline void emit(Update const& r)
{
  auto const mib = [](int64_t b) {
    return b < 0 ? -1.0 : static_cast<double>(b) / (1024.0 * 1024.0);
  };
  // The invariant of the protocol, printed rather than asserted, so a
  // violation is one grep and not a reread of the harness.
  auto const drift = r.live_edges - r.base_edges;
  auto const ops   = r.insert_edges + r.delete_edges;
  auto const ok    = (r.wrong == 0 && drift == 0) ? 1 : 0;

  std::printf(
    "UPDATE baseline=%s graph=\"%s\" pct=%.3f w=%d n_windows=%d "
    "V=%lld base_E=%lld insert_E=%lld delete_E=%lld live_E=%lld drift=%lld "
    "update_ms=%.3f insert_ms=%.3f index_ms=%.3f delete_ms=%.3f "
    "removed=%lld expect_removed=%lld wrong=%lld ok=%d "
    "freed_GiB=%.6f total_MiB=%.3f fused=%d mechanism=%s "
    "window_E=%lld window_pct=%.3f period=%s distinct_srcs=%lld "
    "edges_per_src=%.3f top_src_share=%.4f "
    "update_Medges_per_s=%.3f ns_per_edge=%.3f note=\"%s\"\n",
    r.baseline,
    r.graph,
    r.pct,
    r.w,
    r.n_windows,
    static_cast<long long>(r.num_vertices),
    static_cast<long long>(r.base_edges),
    static_cast<long long>(r.insert_edges),
    static_cast<long long>(r.delete_edges),
    static_cast<long long>(r.live_edges),
    static_cast<long long>(drift),
    r.update_ms,
    r.insert_ms,
    r.index_ms,
    r.delete_ms,
    static_cast<long long>(r.removed),
    static_cast<long long>(r.expect_removed),
    static_cast<long long>(r.wrong),
    ok,
    r.freed_GiB,
    mib(r.total_bytes),
    r.fused,
    r.mechanism,
    static_cast<long long>(r.window_edges),
    r.window_pct,
    r.period,
    static_cast<long long>(r.distinct_srcs),
    r.edges_per_src,
    r.top_src_share,
    // Over BOTH halves, since that is what the call did. Dividing a fused
    // time by the arrivals alone would make a slide look twice as fast as it
    // was, which is the arithmetic this column exists to prevent.
    (r.update_ms <= 0.0 || ops <= 0) ? -1.0
                                     : static_cast<double>(ops) / (r.update_ms * 1000.0),
    (r.update_ms <= 0.0 || ops <= 0) ? -1.0
                                     : r.update_ms * 1.0e6 / static_cast<double>(ops),
    r.note);
  std::fflush(stdout);
}

// Templated on the stats type so this header stays free of graph_source and
// its rmm/raft includes. Call it with graph_src::window_stats(source, w).
template <typename Stats>
inline void emit(Update r, Stats const& s)
{
  r.window_edges  = s.edges;
  r.window_pct    = s.pct_of_batch;
  r.period        = s.period;
  r.distinct_srcs = s.distinct_srcs;
  r.edges_per_src = s.edges_per_src;
  r.top_src_share = s.top_src_share;
  emit(r);
}

}  // namespace update

#endif  // IPDPS_UPDATE_REPORT_H
