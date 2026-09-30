/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The command line every baseline's benchmark accepts, so that one sweep
 * script drives all of them without a per-baseline special case.
 *
 * Hand-rolled rather than cxxopts because the baselines are built with their
 * own toolchains (cuStinger at C++11, faimGraph with its own include order)
 * and the only thing they can be relied on to have is <cstdlib>.
 *
 *   --rmat_scale N        R-MAT with 2^N vertices          (default 22)
 *   --rmat_edge_factor N  edges per vertex                 (default 16)
 *   --file PATH           read a real-world graph instead; repeatable is not
 *                         supported, the sweep script loops
 *   --device N            CUDA device ordinal              (default 0)
 *   --symmetrize          add the reverse of every edge before deduplicating
 *   --rmm_pool            LANCE only: run behind an RMM pool. Memory is then
 *                         taken from RMM's own accounting rather than from
 *                         cudaMemGetInfo, which would report the pool.
 *   --stream_windows N    stream the batch as N time-windowed batches into
 *                         the same structure instead of inserting it once
 *   --stream_hot X        timestamp skew, 0 for near-equal windows, higher
 *                         for hot and quiet periods (default 0)
 *   --profile             LANCE only: print a PROFILE line beside every
 *                         measurement saying where its bytes went
 */

#ifndef IPDPS_BENCH_ARGS_H
#define IPDPS_BENCH_ARGS_H

#include <cstdlib>
#include <cstring>

namespace bench {

struct Args {
  int rmat_scale{22};
  int rmat_edge_factor{16};
  char const* file{nullptr};
  int device{0};
  bool symmetrize{false};
  // Insertion benchmarks only: batch size as a percentage of the base edge
  // count. The structure is built from the whole base first, then one batch
  // of this size is inserted.
  double pct{1.0};

  // LANCE build flags. create_molt_graph_from_edgelist defaults
  // inline_low_degree and sector to false, but every LANCE measurement in
  // this project uses them on, matching base_fixture.hpp. They default to on
  // here for the same reason, and are settable so that the runner states the
  // configuration instead of the benchmark source implying it.
  bool inline_low_degree{true};
  bool partition{false};
  bool iceberg{false};
  bool sector{true};

  // Put an RMM pool under LANCE. Off by default: without a pool,
  // cudaMemGetInfo measures the structure, which is what the memory columns
  // report. With a pool it would measure the pool instead, so a benchmark
  // that sets this must take its memory from RMM's statistics adaptor.
  // Present so the timing can be measured with allocator cost removed.
  bool rmm_pool{false};

  // Streaming mode. At 0 the benchmark inserts the batch in one call, which
  // is the one-shot protocol. Above 0 it cuts the batch into that many
  // time windows and inserts them one after another into the same
  // structure, which is what exercises repeated growth: reserved space
  // running out, blocks being reallocated and copied, over and over. See
  // graph_source.h for the window model.
  int stream_windows{0};
  double stream_hot{0.0};

  // Structural profiling, off by default. When on, the LANCE benchmark reads
  // its pool, descriptors and growth rows after every insertion and prints a
  // PROFILE line: units per size class, height histogram, escalations, fill.
  // It runs outside the timed region, but it is a runtime flag rather than a
  // compile-time one so the same binary produces both, and off means no
  // kernel of molt_profile.h is ever launched.
  bool profile{false};

  // Scan benchmarks only: check the enumerated adjacency against the input
  // edge list itself, rather than only against the counts the structure
  // reports. Off by default because it sorts both sides.
  bool verify{false};

  // Scan benchmarks only: the cumulative ladder of batch percentages and how
  // many windows each one is cut into. One run walks the whole ladder on one
  // structure; see scan_stages.h.
  char const* pcts{nullptr};
  int windows{10};

  // LANCE scan only: enumerate from the per-vertex binned form, which needs no
  // index at all, or from the flat bucket work list, which must be rebuilt
  // after every spill. Both produce the same output. Binned by default,
  // because the list cost 46 ms against a 4 ms scan at scale 24 and bought
  // nothing measurable on R-MAT; --scan_work 1 keeps the ablation available.
  bool scan_work{false};

  // Lookup benchmarks only. The query set is the experiment rather than a
  // parameter of it: hits exercise a probe to a successful termination while
  // misses force every structure to its worst path, and drawing a query from
  // the edge list weights its vertex by degree where drawing from the vertex
  // set weights the long tail. The two draws reverse the ordering of the
  // baselines that scan a neighbour list, so both are run.
  //
  //   --lookup_mix   hits | misses | mixed        (mixed is 50/50, shuffled)
  //   --lookup_draw  edge | vertex
  //   --queries      how many, fixed rather than a fraction of the graph so
  //                  a batch time is comparable across percentages
  char const* lookup_mix{"mixed"};
  char const* lookup_draw{"edge"};
  int64_t queries{1 << 20};

  // LANCE lookup only: which decomposition answers the batch. The three are
  // not a tuning ladder, they are different trades, so "all" runs each and
  // emits a row per mode. See molt_lookup_mode_t in molt_probe.cuh.
  //
  //   thread  one thread per query, 32x the queries in flight
  //   warp    one warp per query, lowest latency for a single query
  //   level   one thread per level, four lanes per query
  char const* lookup_mode{"all"};

  // PageRank benchmarks only, and the three are not equivalent knobs.
  //
  // Each baseline runs the PageRank its own authors wrote, and they do not
  // agree on what convergence means: an L1 change over the whole vector, a
  // count of vertices whose rank moved by more than a relative amount, an L2
  // distance between successive L2-normalised vectors, or no test at all. So
  // `pr_threshold` has no shared unit and defaults to a sentinel meaning
  // "leave this baseline's shipped constant alone". Setting it overrides that
  // constant in whatever unit the baseline measures, which is useful for
  // bisecting one baseline and meaningless applied across all of them.
  //
  // `pr_delta` and `pr_max_iter` do carry across, and the runner pins both.
  // Iteration counts still differ, since the stop rules differ, which is why
  // the report prints `iters` next to the time.
  double pr_delta{0.85};
  static constexpr double pr_shipped{-1.0};
  double pr_threshold{pr_shipped};
  int pr_max_iter{50};

  // LANCE PageRank only: how many threads share a bucket in the edge walk.
  // Same shape as --lookup_mode, one row per mode, and for the same reason:
  // molt_prims.cuh says a static graph is dense multi-leaf buckets while a
  // mutated one is mostly small blocks and tombstones, and this study walks
  // the mutated case. thread and warp, not sector.
  //
  //   thread  one thread owns the whole bucket, 32 independent loads per warp
  //   warp    32 lanes on one bucket, whose 128 B coalesce into one request
  char const* pr_grain{"all"};

  // LANCE triangle count only: which probe answers the intersection. Same
  // shape as --lookup_mode, one row per mode, and the same three modes,
  // because the intersection IS a lookup — it asks whether w is a neighbour
  // of v, once per admitted candidate. The reason it is a runtime choice and
  // not a constant is that a triangle count makes those queries in a
  // different pattern from a lookup batch: they arrive grouped by base edge
  // rather than as an independent stream, and they are overwhelmingly
  // misses. Which decomposition wins under that pattern is a measurement.
  //
  //   thread  one thread per work item, 32 independent probes per warp
  //   warp    one warp per work item, 32 lanes on a single bucket compare
  //   level   four lanes per probe, so a warp holds eight of them
  //   all     run each and emit a row per mode
  char const* tc_lookup{"all"};

};

inline Args parse(int argc, char** argv)
{
  Args a{};
  for (int i = 1; i < argc; ++i) {
    auto const eq = [&](char const* k) { return std::strcmp(argv[i], k) == 0; };
    auto const val = [&]() -> char const* { return (i + 1 < argc) ? argv[++i] : ""; };
    if (eq("--rmat_scale")) {
      a.rmat_scale = std::atoi(val());
    } else if (eq("--rmat_edge_factor")) {
      a.rmat_edge_factor = std::atoi(val());
    } else if (eq("--file")) {
      a.file = val();
    } else if (eq("--device")) {
      a.device = std::atoi(val());
    } else if (eq("--symmetrize")) {
      a.symmetrize = true;
    } else if (eq("--pct")) {
      a.pct = std::atof(val());
    } else if (eq("--inline_low_degree")) {
      a.inline_low_degree = std::atoi(val()) != 0;
    } else if (eq("--partition")) {
      a.partition = std::atoi(val()) != 0;
    } else if (eq("--iceberg")) {
      a.iceberg = std::atoi(val()) != 0;
    } else if (eq("--sector")) {
      a.sector = std::atoi(val()) != 0;
    } else if (eq("--rmm_pool")) {
      a.rmm_pool = true;
    } else if (eq("--stream_windows")) {
      a.stream_windows = std::atoi(val());
    } else if (eq("--stream_hot")) {
      a.stream_hot = std::atof(val());
    } else if (eq("--profile")) {
      a.profile = true;
    } else if (eq("--verify")) {
      a.verify = true;
    } else if (eq("--lookup_mix")) {
      a.lookup_mix = val();
    } else if (eq("--lookup_draw")) {
      a.lookup_draw = val();
    } else if (eq("--queries")) {
      a.queries = std::atoll(val());
    } else if (eq("--lookup_mode")) {
      a.lookup_mode = val();
    } else if (eq("--pcts") && i + 1 < argc) {
      a.pcts = argv[++i];
    } else if (eq("--windows") && i + 1 < argc) {
      a.windows = std::atoi(argv[++i]);
    } else if (eq("--scan_work") && i + 1 < argc) {
      a.scan_work = std::atoi(argv[++i]) != 0;
    } else if (eq("--pr_delta")) {
      a.pr_delta = std::atof(val());
    } else if (eq("--pr_threshold")) {
      a.pr_threshold = std::atof(val());
    } else if (eq("--pr_max_iter")) {
      a.pr_max_iter = std::atoi(val());
    } else if (eq("--pr_grain")) {
      a.pr_grain = val();
    } else if (eq("--tc_lookup")) {
      a.tc_lookup = val();
    }
  }
  return a;
}

/// The stop constant to use: the one on the command line if there is one,
/// otherwise the one this baseline ships.
inline double pr_threshold_or(Args const& a, double shipped)
{
  return a.pr_threshold < 0.0 ? shipped : a.pr_threshold;
}

}  // namespace bench

#endif  // IPDPS_BENCH_ARGS_H
