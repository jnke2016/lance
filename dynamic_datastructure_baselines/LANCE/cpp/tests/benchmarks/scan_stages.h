/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * THE STAGE PLAN THE SCAN PIPELINE FOLLOWS, shared by every baseline so that
 * all of them receive the identical edges in the identical order.
 *
 * The insertion study measures one batch into a freshly built structure, one
 * cell per percentage. The scan study is a single continuous run instead: the
 * structure is built once and then grown through every percentage in turn,
 * 0.1, 1, 10, 40, 80, with each percentage cut into windows, and the whole
 * graph is scanned after every window. A measurement at 10% therefore sits on
 * a structure that already absorbed 0.1% and 1%, which is the point, since
 * depth, fragmentation and reallocation only accumulate that way.
 *
 * THE WINDOWS COME FROM THE SAME MODEL THE INSERTION STUDY USES, which is
 * graph_source's stream_init/stream_window and not an equal slicing of one
 * batch. That model follows the survey (PVLDB 18(3):599-612, section 5.2):
 * every edge carries a timestamp, the time range is cut into equal intervals,
 * and the edges in one interval form one window — so window sizes VARY, which
 * is the property an equal cut destroys.
 *
 * Having the two studies disagree on this was not harmless. Gunrock completes
 * all ten windows at scale 25, 10% under the streaming model in the insertion
 * study, and stalls at window 3 under the equally-sliced model here, at the
 * same scale, percentage, window count and load factor. Two benches that
 * claim to drive a structure the same way have to hand it the same edges.
 *
 * ONE PERCENTAGE PER PROCESS. run_scan.sh already launches a separate process
 * per percentage, because sharing one structure across the whole ladder put a
 * hub through fifty consecutive spills and LANCE aborted at
 * molt_max_levels = 11. plan() below therefore reads only the first
 * percentage it is given.
 */

#ifndef IPDPS_SCAN_STAGES_H
#define IPDPS_SCAN_STAGES_H

#include "utilities/graph_source.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace scanning {

struct Slice {
  double pct{0.0};  // the percentage this window belongs to
  int w{0};         // window index within that percentage
  int n_windows{0};
  int64_t count{0};  // edges in this window; VARIES, see the note above
};

// "0.1 1 10 40 80" or "0.1,1,10", empty for the default ladder.
inline std::vector<double> parse_pcts(char const* s)
{
  std::vector<double> out;
  if (s == nullptr || *s == '\0') { return {0.1, 1.0, 10.0, 40.0, 80.0}; }
  char const* p = s;
  while (*p != '\0') {
    while (*p == ' ' || *p == ',') { ++p; }
    if (*p == '\0') { break; }
    char* end = nullptr;
    auto const v = std::strtod(p, &end);
    if (end == p) { break; }
    if (v > 0.0) { out.push_back(v); }
    p = end;
  }
  if (out.empty()) { return {0.1, 1.0, 10.0, 40.0, 80.0}; }
  return out;
}

// Opens the stream for this process's percentage and returns one Slice per
// window. The caller takes each window's edges from graph_src::stream_window,
// so the sizes here are whatever the timestamp model produced.
inline std::vector<Slice> plan(std::vector<double> const& pcts,
                               int windows_per_stage,
                               double hot,
                               graph_src::Source* src,
                               char const* order = "uniform")
{
  std::vector<Slice> out;
  if (windows_per_stage < 1) { windows_per_stage = 1; }
  if (pcts.empty()) { return out; }

  auto const pct = pcts.front();
  auto const n   = graph_src::stream_init(
    src, pct / 100.0, windows_per_stage, hot, graph_src::parse_stream_order(order));

  for (int w = 0; w < n; ++w) {
    out.push_back(Slice{pct, w, n, graph_src::stream_window(src, w).num_edges});
  }
  return out;
}

}  // namespace scanning

#endif  // IPDPS_SCAN_STAGES_H
