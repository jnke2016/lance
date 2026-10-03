/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * ONE LINE PER SCAN, THE SAME LINE FROM EVERY BASELINE.
 *
 * The protocol is a pipeline rather than a single measurement. Build the base
 * graph, then insert the batch as N windows into the same structure, and after
 * every window enumerate the neighbor list of every vertex and time it. The
 * sweep continues cumulatively into the next batch size, so a scan is always
 * measured against the graph every preceding window has already grown. That is
 * the point: a structure that reallocates, fragments, or gains depth as it
 * absorbs edges pays for it here and nowhere else.
 *
 * THE SCAN MUST PRODUCE SOMETHING, and what it produces is a COUNT. Every
 * baseline reports how many neighbours its traversal actually visited, in
 * `scanned_E`, checked against the edge count the structure should hold,
 * `expect_E`, with `ok` carrying the verdict. A row whose `ok` is 0 is not a
 * slow scan, it is a wrong one, and collect.py treats it as a failure rather
 * than as a measurement. The count is also what keeps the traversal off the
 * dead-code path, since every key read feeds it.
 *
 * TWO SINKS, BECAUSE MATERIALISING IS A SEPARATE COST FROM WALKING. `walk_ms`
 * times the traversal alone, with the keys counted and not stored, and
 * `scan_ms` times the same traversal writing every key into a buffer. The two
 * are not interchangeable and the paper reports both: the walk is what the
 * layout costs to read, the scan is what a caller pays to get the neighbours
 * out, and for some systems those differ by an order of magnitude for reasons
 * that belong to the API rather than the layout. See the README for Hornet,
 * where `forAllEdges` never hands the operator a position inside the neighbour
 * list, so a materialising caller has no way to avoid an atomic per edge.
 *
 * A baseline that has not yet grown a walk sink leaves `walk_ms` at -1, which
 * collect.py prints as absent rather than as zero.
 *
 * TWO PHASES, BECAUSE THEY ARE NOT THE SAME COST. `index_ms` is whatever a
 * structure must rebuild before it can enumerate, and `scan_ms` is the
 * enumeration itself; `total_ms` is their sum and is the only column every
 * baseline fills. For LANCE the index is the block list, a count pass and a
 * prefix sum over the buckets, and an insertion that spills invalidates it, so
 * it is rebuilt after every window and charged here rather than hidden. A
 * baseline that needs no such pass reports index_ms=0 and the two columns
 * coincide.
 */

#ifndef IPDPS_SCAN_REPORT_H
#define IPDPS_SCAN_REPORT_H

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

namespace scanning {

inline int64_t device_used_bytes()
{
  cudaDeviceSynchronize();
  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  return static_cast<int64_t>(total_b - free_b);
}

struct Scan {
  char const* baseline{"?"};
  char const* graph{"?"};
  double pct{0.0};           // the whole stream as a percentage of the base
  int w{0};                  // window index, 0-based
  int n_windows{0};
  int64_t num_vertices{0};
  int64_t base_edges{0};
  int64_t window_edges{0};   // edges in this window
  int64_t cum_edges{0};      // batch edges inserted so far, including this one
  double insert_ms{-1.0};    // this window's insertion, so the pipeline shows
  double index_ms{-1.0};     // work needed before enumeration, 0 if none
  double scan_ms{-1.0};      // the enumeration itself
  int64_t scanned_edges{-1}; // keys actually written out
  int64_t expect_edges{-1};  // keys the structure should hold
  int64_t total_bytes{-1};   // resident after this window
  // -1 when the edge-list check did not run, otherwise whether the keys
  // enumerated are exactly the edges that were inserted. The count check
  // above cannot see an insertion that under-reports and under-stores by the
  // same amount; this one can, because it compares against the input.
  int verified{-1};
  char const* note{""};
  // LAST ON PURPOSE, and it stays last. The five baselines that have not been
  // given a walk sink yet still build their Scan with a positional
  // initialiser, so a field inserted anywhere above would silently shift their
  // arguments by one. Appending leaves them compiling and defaulted to -1.
  double walk_ms{-1.0};  // the traversal with the keys counted, not stored

  // THE MIXED BATCH, and both are appended for the same reason walk_ms was.
  // `scan_ratio` is the update share of the batch in percent, 0 when the scan
  // was of the whole graph, and `scan_V` is how many vertices the scan
  // actually asked for. scan_V is printed rather than left to be recomputed
  // from the ratio because the draw is without replacement and is clamped at
  // the vertex count, so a row that asked for more than the graph has says so.
  double scan_ratio{0.0};
  int64_t scan_V{-1};
};

inline void emit(Scan const& r)
{
  auto const mib = [](int64_t b) {
    return b < 0 ? -1.0 : static_cast<double>(b) / (1024.0 * 1024.0);
  };
  // A MIXED BATCH RUNS THE WALK AND NOTHING ELSE, so its rows carry no
  // scan_ms and total_ms falls back to the walk. Three of the baselines
  // materialise through a whole-graph call they cannot be asked to restrict
  // to a sample, so a materialising pass would be the one column that was not
  // comparable; the walk is the measurement in that mode and this keeps
  // total_ms and the throughput meaning the same thing they always did.
  auto const sink_ms = (r.scan_ms >= 0.0) ? r.scan_ms : r.walk_ms;
  // NOTE 2026-10-02: total_ms and the throughput EXCLUDE index_ms, so they are
  // the walk alone. index_ms is a per-vertex prepass (offsets prefix scan, buffer
  // sizing, bin partition) that every baseline charges separately and that the
  // scan comparison is not about; it is still printed in its own column for the
  // record. ORIGINAL (index folded into the walk):
  //   auto const total_ms =
  //     (r.index_ms < 0.0 || sink_ms < 0.0) ? -1.0 : r.index_ms + sink_ms;
  auto const total_ms = (sink_ms < 0.0) ? -1.0 : sink_ms;
  auto const ok =
    (r.scanned_edges >= 0 && r.scanned_edges == r.expect_edges) ? 1 : 0;

  std::printf(
    "SCAN baseline=%s graph=\"%s\" pct=%.3f w=%d n_windows=%d "
    "V=%lld base_E=%lld window_E=%lld cum_E=%lld "
    "insert_ms=%.3f index_ms=%.3f walk_ms=%.3f scan_ms=%.3f total_ms=%.3f "
    "scanned_E=%lld expect_E=%lld ok=%d verified=%d total_MiB=%.3f "
    "scan_Medges_per_s=%.3f scan_ratio=%.1f scan_V=%lld note=\"%s\"\n",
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
    r.walk_ms,
    r.scan_ms,
    total_ms,
    static_cast<long long>(r.scanned_edges),
    static_cast<long long>(r.expect_edges),
    ok,
    r.verified,
    mib(r.total_bytes),
    (total_ms <= 0.0 || r.scanned_edges < 0)
      ? -1.0
      : static_cast<double>(r.scanned_edges) / (total_ms * 1000.0),
    r.scan_ratio,
    static_cast<long long>(r.scan_V),
    r.note);
  std::fflush(stdout);
}

}  // namespace scanning

#endif  // IPDPS_SCAN_REPORT_H
