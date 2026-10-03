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
 *   --stream_order O      uniform | bursty. uniform gives every edge its own
 *                         random timestamp, so a window is a random subset of
 *                         the batch. bursty wakes a VERTEX at a random time
 *                         and lets it bring its edges, so the edges in a
 *                         window share endpoints. Independent of --stream_hot,
 *                         which sets window SIZES rather than contents.
 *                         See graph_source.h. (default uniform)
 *   --stream_shape S      monotone | alternating. monotone is the original
 *                         --stream_hot model, one large window then steadily
 *                         smaller ones. alternating repeats hot, quiet, hot,
 *                         quiet, a hot window being (1 + hot) times a quiet
 *                         one. Identical at --stream_hot 0.
 *                         See graph_source.h. (default monotone)
 *   --batch_gamma G       how hard the batch itself leans on hubs. 1 is the
 *                         draw every measurement so far used, a vertex gains
 *                         edges in proportion to the edges it already holds.
 *                         Above 1 the selection is weighted by base
 *                         out-degree to the power G - 1, so a few hubs take
 *                         most of the batch. This changes WHICH edges are in
 *                         the batch, where --stream_order changes only when
 *                         they arrive. See graph_source.h. (default 1.0)
 *   --delete_from W       deletion benches: base | batch | mixed
 *   --delete_mix M        deletion benches: hits | misses | mixed
 *   --delete_lag N        deletion benches: window w removes window w-N's set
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

  // LANCE only: let a partitioned vertex carry more than molt_level_codes levels by
  // publishing a sentinel height and storing the true count in a uint8 side store.
  // Off by default so the structure is byte-for-byte the shipped one; on, the level
  // cap rises to molt_max_levels. See molt_graph_t::allow_deep_levels.
  bool deep_levels{false};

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

  // How hard the insertion batch leans on hubs. 1.0 is the draw every
  // measurement so far was taken with: a vertex gains new edges in
  // proportion to the edges it already holds. Above 1.0 the selection is
  // weighted by base out-degree raised to gamma - 1, so a few hubs take
  // most of the batch. See set_batch_gamma in graph_source.h.
  double batch_gamma{1.0};
  char const* stream_order{"uniform"};
  char const* stream_shape{"monotone"};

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
  // --scan_work 2 is the level-balanced WALK: a hub split by its levels, warp
  // per level and block for the one giant level; see molt_extract_prepare_levels.
  // NOTE: MODIFIED FROM THE ORIGINAL (was `bool scan_work{false};`), int so the
  // three variants 0/1/2 are distinguishable rather than collapsing to a flag.
  int scan_work{0};

  // Scan benchmarks only: the share of a batch that is updates, in percent,
  // which turns the whole-graph scan into the mixed update/scan workload of
  // PVLDB 18(3):599-612 section 5.2.5. At 0 the scan is the whole graph, which
  // is the protocol every scan measurement before this one used and is why it
  // is the default. Between 0 and 100 the window's insertions are accompanied
  // by window_E * (100 - R) / R scans of uniformly drawn vertices, and only the
  // WALK runs: a sampled materialising pass is a different question and three
  // of the baselines cannot express one. See scan_sample.h.
  double scan_ratio{0.0};

  // The draw is identical across baselines, so the seed has to be too. A flag
  // rather than a constant so a cell can be rerun on a different sample and
  // the spread across samples is measurable rather than assumed away.
  int64_t scan_seed{12345};

  // Lookup benchmarks only. The query set is the experiment rather than a
  // parameter of it: hits exercise a probe to a successful termination while
  // misses force every structure to its worst path, and drawing a query from
  // the edge list weights its vertex by degree where drawing from the vertex
  // set weights the long tail. The two draws reverse the ordering of the
  // baselines that scan a neighbour list, so both are run.
  //
  //   --lookup_mix   hits | misses | mixed        (mixed is 50/50, shuffled)
  //   --lookup_draw  edge | vertex
  //   --lookup_from  base | batch | both          (both is 50/50, shuffled)
  //   --queries      how many, fixed rather than a fraction of the graph so
  //                  a batch time is comparable across percentages
  //   --lookup_history insert | slide             (what preceded the probe)
  //
  // --lookup_from IS THE POPULATION, independent of --lookup_mix, which is
  // the answer. A `base` query asks about the graph that was there before
  // the pipeline started and a `batch` query asks about an edge the pipeline
  // itself inserts, so at mixed/both the set is four equal cells. The batch
  // cells are the ones that can catch an insertion that silently dropped an
  // edge, which a base-only set cannot see at all, and they are also where
  // --batch_gamma shows up, since an edge drawn uniformly from the batch
  // inherits whatever that batch was concentrated on.
  char const* lookup_mix{"mixed"};
  char const* lookup_draw{"edge"};
  char const* lookup_from{"both"};
  int64_t queries{1 << 20};

  // WHAT THE STRUCTURE HAS BEEN THROUGH BEFORE THE PROBE, which is the state
  // a point query actually runs against and is not a property of the query.
  //
  //   --lookup_history insert | slide
  //
  // `insert` grows the graph: window w is inserted and nothing leaves, so
  // probe cost rises with both size and history and the two cannot be told
  // apart. `slide` runs the sliding window of PVLDB 11(1):107-120 instead,
  // expiring a window's worth of the base before admitting each window, so
  // the live edge count is the same at every probe and history is the only
  // variable. A full turnover leaves a graph the same size as the one at
  // window 0 that shares not one edge with it.
  //
  // Everything a point query pays for in these designs is made by mutation:
  // probe depth and tombstones in the hashes, extra levels in LANCE, page
  // chains in faimGraph, reallocated blocks in Hornet, segment occupancy in
  // the PMAs. `insert` is the default because it is what every row already in
  // results/ was measured with.
  char const* lookup_history{"insert"};

  // LANCE lookup only: which decomposition answers the batch. The three are
  // not a tuning ladder, they are different trades, so "all" runs each and
  // emits a row per mode. See molt_lookup_mode_t in molt_probe.cuh.
  //
  //   thread  one thread per query, 32x the queries in flight
  //   warp    one warp per query, lowest latency for a single query
  //   level   one thread per level, four lanes per query
  char const* lookup_mode{"all"};

  // SLIDING-WINDOW UPDATE ONLY. --fuse 1 hands the arrivals and the
  // expirations to one call, which only GPMA and LPMA can accept, since for a
  // PMA a deletion is an update whose value is the empty value. The other five
  // have two separate entry points and ignore this. --fuse 0 runs the two
  // PMAs as two calls instead, so what the fusion is worth is measured rather
  // than argued about. See update_report.h.
  bool fuse{true};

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

  // cuStinger's triangle count only: the decomposition of the intersection,
  // which is that baseline's counterpart to --tc_lookup above. cct.cu splits
  // each (src, dest) intersection across `tpi` threads and gives each block
  // `blockdim` of them, and cuStingerAlg's own test sweeps the grid rather
  // than fixing a point, because which split wins depends on the degree
  // distribution the same way the lookup mode does for LANCE. The shifter
  // cct.cu also takes is NOT a flag: it must be log2(tpi) for the
  // shared-memory indexing to be right, so the benchmark derives it.
  //
  // THE DEFAULTS ARE MEASURED, NOT CHOSEN. All 36 points of their grid were
  // run at R-MAT scale 18, edge factor 16, and 128/1 was the fastest at
  // 1428 ms. Reporting it is what makes the comparison fair: cct.cpp takes the
  // MINIMUM over the grid rather than fixing a point, so quoting any single
  // configuration understates cuStinger, and LANCE is already reported at its
  // own best of three lookup modes. The grid's largest corner, 256/32, which
  // its authors left uncommented and which this benchmark used until the sweep
  // was run, is 1548 ms -- 7.7% slower.
  //
  // All 36 returned an identical count, so this is a performance choice only
  // and carries no correctness risk. Two caveats on reusing these numbers:
  // blockdim dominates and small values are severe (32 is 5.8x off the best),
  // and tpi's optimum FLIPS with blockdim -- monotonically worse with larger
  // tpi up to blockdim 128, but U-shaped with a minimum at tpi=8 for 192 and
  // 256. The sweep was at one scale, so a different scale may well move it.
  int tc_cus_blockdim{128};
  int tc_cus_tpi{1};

  // The grid dimension cct.cu launches with, which cct.cpp holds in arrayBlocks
  // and does NOT vary: its only live entry is 16000, and the 64000 its authors
  // tried is commented out beside it. A flag because the blockdim sweep showed
  // this family of parameters is worth more than a guess -- blockdim alone
  // spans 5.8x across their declared grid -- and because 16000 blocks is a
  // fixed launch width that stops tracking the graph once the vertex count
  // passes it, so the right value may well differ by scale.
  int tc_cus_blocks{16000};

  // Which of faimGraph's STC kernels to run: balanced, warp, warpbal, or all.
  // "all" by default and for the same reason --tc_lookup is: which wins is a
  // property of the degree distribution, so reporting one would understate
  // faimGraph exactly as reporting one of cuStingerAlg's 36 tuning points
  // understated it. STC.h's fourth kernel, NAIVE, is NOT selectable by any
  // value here: it was 91x slower than BALANCED for an identical count at
  // scale 18, so the benchmark does not offer it.
  char const* tc_fg_variant{"all"};

  // How many times faimGraph's accumulator counts each triangle. Three, not
  // cuStinger's six. A flag rather than a constant for the same reason
  // --tc_cus_divisor is: it is an empirical property of that kernel's
  // accounting and a wrong value yields a plausible number, so every row
  // prints the undivided sum beside the divided one.
  int tc_fg_divisor{3};

  // How many times cuStingerAlg's accumulator counts each triangle. A flag and
  // not a constant because it is an EMPIRICAL property of that kernel's
  // accounting, it is the single easiest thing to get wrong in this study, and
  // getting it wrong produces a plausible-looking number rather than an
  // obvious failure. Every row prints the undivided sum next to the divided
  // one so the choice can be checked against the reference rather than
  // trusted.
  int tc_cus_divisor{6};

  // cuStinger's triangle count only: audit the adjacency after every insertion
  // and dump up to this many violations, 0 to skip. Untimed and off by default.
  // The count dereferences whatever neighbour id it reads, so a malformed run
  // is an illegal access rather than a wrong answer, and cuStinger reports that
  // at the next allocation with no indication of which vertex caused it.
  int tc_cus_audit{0};

  // Deletion benchmarks only. The three are the workload rather than knobs on
  // it, and graph_source.h says why at length.
  //
  //   --delete_from  base | batch | mixed
  //       Which population is removed. A base edge sits where the BUILD put
  //       it and a batch edge where an INSERT put it, and on a real-world
  //       file only the base draw removes edges the dataset actually has.
  //   --delete_mix   hits | misses | mixed
  //       Whether the set is present, screened absent, or 50/50. Without it a
  //       deletion rate is partly a measure of how often the draw missed.
  //   --delete_lag N
  //       Window w removes what window w - N was planned to remove. 0 deletes
  //       what was just inserted, which is the best case for a hash and the
  //       worst for an adjacency list and lets nothing accumulate; 1 is the
  //       sliding window. The pipeline runs windows + N times.
  char const* delete_from{"batch"};
  char const* delete_mix{"hits"};
  int delete_lag{1};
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
    } else if (eq("--deep_levels")) {
      a.deep_levels = std::atoi(val()) != 0;
    } else if (eq("--rmm_pool")) {
      a.rmm_pool = true;
    } else if (eq("--stream_windows")) {
      a.stream_windows = std::atoi(val());
    } else if (eq("--stream_hot")) {
      a.stream_hot = std::atof(val());
    } else if (eq("--stream_shape")) {
      a.stream_shape = val();
    } else if (eq("--batch_gamma")) {
      a.batch_gamma = std::atof(val());
    } else if (eq("--stream_order")) {
      a.stream_order = val();
    } else if (eq("--profile")) {
      a.profile = true;
    } else if (eq("--verify")) {
      a.verify = true;
    } else if (eq("--lookup_mix")) {
      a.lookup_mix = val();
    } else if (eq("--lookup_draw")) {
      a.lookup_draw = val();
    } else if (eq("--lookup_from")) {
      a.lookup_from = val();
    } else if (eq("--lookup_history")) {
      a.lookup_history = val();
    } else if (eq("--queries")) {
      a.queries = std::atoll(val());
    } else if (eq("--lookup_mode")) {
      a.lookup_mode = val();
    } else if (eq("--fuse")) {
      a.fuse = std::atoi(val()) != 0;
    } else if (eq("--pcts") && i + 1 < argc) {
      a.pcts = argv[++i];
    } else if (eq("--windows") && i + 1 < argc) {
      a.windows = std::atoi(argv[++i]);
    } else if (eq("--scan_work") && i + 1 < argc) {
      // NOTE: MODIFIED FROM THE ORIGINAL (was `std::atoi(argv[++i]) != 0;`) so
      // --scan_work 2 selects the level-balanced walk rather than collapsing to 1.
      a.scan_work = std::atoi(argv[++i]);
    } else if (eq("--scan_ratio")) {
      a.scan_ratio = std::atof(val());
    } else if (eq("--scan_seed")) {
      a.scan_seed = std::atoll(val());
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
    } else if (eq("--tc_cus_blockdim")) {
      a.tc_cus_blockdim = std::atoi(val());
    } else if (eq("--tc_cus_tpi")) {
      a.tc_cus_tpi = std::atoi(val());
    } else if (eq("--tc_cus_blocks")) {
      a.tc_cus_blocks = std::atoi(val());
    } else if (eq("--tc_fg_variant")) {
      a.tc_fg_variant = val();
    } else if (eq("--tc_fg_divisor")) {
      a.tc_fg_divisor = std::atoi(val());
    } else if (eq("--tc_cus_divisor")) {
      a.tc_cus_divisor = std::atoi(val());
    } else if (eq("--tc_cus_audit")) {
      a.tc_cus_audit = std::atoi(val());
    } else if (eq("--delete_from")) {
      a.delete_from = val();
    } else if (eq("--delete_mix")) {
      a.delete_mix = val();
    } else if (eq("--delete_lag")) {
      a.delete_lag = std::atoi(val());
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
