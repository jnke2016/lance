/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * ONE EDGE LIST FOR EVERY BASELINE.
 *
 * Each dynamic graph baseline in dynamic_datastructure_baselines ships its own
 * reader: GPMA has load_data, LPMA read_edgelist, faimGraph an XML descriptor
 * plus COO/dCSR, cuStinger a graphreader, Hornet its own loader. Every one of
 * them produces a slightly different graph from the same file (some drop self
 * loops, some keep duplicates, some renumber) and NONE of them can consume an
 * R-MAT graph that was never written to disk. A footprint or insertion number
 * measured across those readers is not a comparison of data structures.
 *
 * So the graph is produced once, here, and handed to every baseline as plain
 * pointers: generated with cuGraph for R-MAT, parsed by graph_file_reader.hpp
 * for a real-world file, then in both cases put through the same canonical
 * pass (drop self loops, sort, deduplicate). What each baseline then does with
 * those edges is the thing being measured.
 *
 * Deliberately free of cuGraph, RAFT, RMM, Thrust and CUDA includes. The
 * baselines typedef vertex_t / index_t / KEY_TYPE at global scope and define
 * their own min/max macros, all of which collide with the cuGraph test
 * headers; keeping those inside graph_source.cu is what lets a baseline's own
 * translation units link against this without being ported to cuGraph.
 */

#ifndef IPDPS_GRAPH_SOURCE_H
#define IPDPS_GRAPH_SOURCE_H

#include <stdint.h>

namespace graph_src {

// Canonical edge list. Device pointers are always live; host pointers are null
// until host_edges() is called, because materializing them doubles the resident
// cost of the input and most baselines only need one side.
struct EdgeList {
  int32_t const* d_srcs{nullptr};
  int32_t const* d_dsts{nullptr};
  int32_t const* h_srcs{nullptr};
  int32_t const* h_dsts{nullptr};
  int64_t num_edges{0};
  int32_t num_vertices{0};
};

struct Source;

// R-MAT with cuGraph's parameters (a=0.57, b=c=0.19, seed 0), generated in the
// eight chunks from one RngState that cuGraph's own Rmat_Usecase uses, so the
// edge list matches the one every earlier MOLT measurement was taken on.
Source* create_rmat(int scale, int edge_factor, int device_id, bool symmetrize);

// Any of: Matrix Market, SNAP-style edge list, temporal edge list with a
// timestamp column, each optionally gzipped. The format is detected from the
// content, not the extension. See graph_file_reader.hpp.
//
// The whole file is the base graph. The insertion batch is generated on top of
// it rather than carved out of it, so a row labelled with a dataset is
// measured on that dataset and not on a subsample. See insert_batch.
Source* create_from_file(char const* path, int device_id, bool symmetrize);

void destroy(Source* src);

// Device pointers only.
EdgeList edges(Source* src);

// Same list, plus host mirrors. Costs one device-to-host copy of 8 bytes per
// edge the first time it is called.
EdgeList host_edges(Source* src);

// CSR over the same edges, built once and cached.
//
// Hornet and cuStinger both take the offsets array on the HOST (each walks
// offsets[v+1] - offsets[v] in an ordinary host loop, so a device pointer
// faults rather than running slowly), while faimGraph takes them on the
// device. Building the CSR here rather than in each benchmark is what keeps
// the degree distribution the baselines see identical; a reader that sorts
// differently produces a different adjacency order and a different block
// occupancy, which is a footprint difference that has nothing to do with the
// structure.
//
// Offsets are int32: the largest graph in this study is 2^24 * 16 edges,
// which is two orders of magnitude below the type's range, and every baseline
// declares its offset type as a 32-bit int.
struct Csr {
  int32_t const* offsets{nullptr};  // num_vertices + 1
  int32_t const* indices{nullptr};  // num_edges
  int32_t num_vertices{0};
  int64_t num_edges{0};
};

Csr host_csr(Source* src);
Csr device_csr(Source* src);

// A batch of edges that are NOT already in the base graph, sized at
// `fraction` of the base edge count (0.01 for 1%).
//
// The batch has to be genuinely new. Re-inserting edges the structure already
// holds measures the duplicate-detection path, which is a different question
// and far cheaper; every one of these systems short-circuits it.
//
// R-MAT draws the batch from a second generator stream, seed 1 against the
// base's seed 0, then differences it against the base to remove the overlap
// the two streams share. Because it is the same generator, the batch carries
// the base's degree skew: a vertex receives new edges in proportion to the
// edges it already holds, which is what makes the insertion cost
// representative. Hubs get hit, so spill, level escalation and block
// reallocation actually fire.
//
// A REAL-WORLD FILE HAS NO GENERATOR BEHIND IT, so the batch is drawn from the
// base graph's own degree distribution instead: BOTH ENDPOINTS ARE SAMPLED IN
// PROPORTION TO DEGREE, then the batch is canonicalized and differenced
// against the base exactly as the R-MAT one is. That reproduces the single
// property above, which is the property the study depends on, and it leaves
// the base as the whole file so a row labelled with a dataset is measured on
// that dataset.
//
// The draw needs no prefix sum and no alias table. A uniform index into the
// two endpoint arrays laid end to end yields a vertex with probability
// proportional to its degree, because a vertex appears there exactly once per
// incident edge.
//
// WHAT WAS WRONG BEFORE: a uniform draw over the VERTEX SET, which gives every
// vertex the same expected number of new edges. On a skewed graph almost every
// new edge then lands on a degree-1 vertex and almost none on a hub, so the
// paths this study exists to measure are never reached.
//
// WHAT THIS IS NOT: real new edges. A degree-weighted pair joins two vertices
// with no regard for locality, so the batch has the base's degree distribution
// but not its clustering or its assortativity, and on a road network the new
// edges are not geographically plausible. That does not affect what the cost
// studies measure, since insertion and scan cost depend on WHICH vertices
// receive edges rather than on whether the edge is topologically sensible. It
// does affect a study whose OUTPUT depends on topology, so a PageRank or a
// triangle count over the grown graph should be read with that in mind.
//
// Cached per Source, so the largest fraction requested is generated once and
// smaller ones are prefixes of it.
EdgeList insert_batch(Source* src, double fraction);
EdgeList host_insert_batch(Source* src, double fraction);

// HOW HARD THE BATCH LEANS ON HUBS, as one continuous knob.
//
// Both draws above give a vertex new edges in proportion to the edges it
// already holds. That is one specific workload and the paper should not be
// able to claim it is the only one, because a real burst is not spread over
// the whole degree distribution: a few vertices take almost all of it.
//
// The batch is built by taking `want` edges out of a candidate pool, and
// that selection is a uniform shuffle followed by a prefix. Replacing the
// shuffle key with
//
//     k = u^(1/w),   u uniform on (0,1],   w = (base_out_degree(major) + 1)^(gamma - 1)
//
// and keeping the `want` LARGEST keys is weighted sampling without
// replacement with weight w, by Efraimidis and Spirakis. At gamma = 1 the
// weight is 1 and the key is just u, so the selection is a uniform random
// subset, which is exactly what the shuffle already did. Raising gamma pulls
// the batch towards high-degree majors continuously, with no jump at 1, and
// it is the same selection for R-MAT and for a real-world file because both
// already produce a pool and both have a base degree.
//
// WHY A WEIGHT AND NOT A TOP-K CUTOFF. A cutoff would make the active set an
// extra parameter and would put a hard edge in the degree distribution that
// nothing in a real feed has. An exponent leaves every vertex reachable and
// degrades to the current draw at its own default, so one run of the sweep
// still reproduces every number already measured.
//
// gamma <= 1 takes the existing path untouched, so nothing already measured
// moves. Set it once, after the Source is created and before any batch is
// asked for; it is part of the cache key, so changing it later regenerates.
void set_batch_gamma(Source* src, double gamma);

// IS THE CONCENTRATION REALLY THERE. Same reason the per-window statistics
// exist: a knob that only shows up in a time cannot be checked. `top1_share`
// is the share of the batch whose major sits in the top 1% of vertices by
// BASE out-degree, a set fixed before the batch is drawn, so it is comparable
// across gammas and across datasets. It rises with gamma by construction and
// a run where it does not has not done what its flag says.
struct BatchStats {
  int64_t edges{0};
  double gamma{1.0};
  double top1_share{-1.0};
  int64_t top1_cutoff_degree{-1};
};

BatchStats batch_stats(Source* src);

// STREAMING: the insertion batch cut into consecutive time windows.
//
// The one-shot protocol above hands a structure a single batch. That is not
// how a dynamic graph is usually fed, and it never exercises the path that
// matters most for these systems: repeated growth of an already-grown
// structure, where reserved space runs out and blocks have to be reallocated
// and copied again and again.
//
// The window model follows the survey (PVLDB 18(3):599-612, section 5.2):
// every edge is given a timestamp, the time range is divided into equal
// intervals, and the edges falling in one interval form one batch. Window
// sizes therefore vary rather than being fixed, which is the point.
//
// The base graph is unchanged: it is still the whole scale/edge-factor graph
// built in one go, so these numbers sit beside the one-shot ones rather than
// needing a baseline of their own. It is the batch that is streamed.
//
// `hot` controls the timestamp distribution and so the spread of window
// sizes. At 0 timestamps are uniform and windows come out near-equal. Above
// 0 they concentrate, giving hot periods of large batches and quiet periods
// of small ones; 1.0 puts roughly three quarters of the edges in a quarter
// of the windows.
//
// HOW THE BATCH ARRIVES, which is a different question from how much of it
// arrives when. `hot` sets the SIZE of each window; this sets WHICH edges
// land in the same one, and the two are independent.
//
//   uniform  every edge gets its own independent random timestamp, so
//            sorting by it is a shuffle. A window is a uniformly random
//            subset of the batch: consecutive edges touch unrelated
//            vertices, and there are no bursts and no repeated endpoints
//            beyond chance. This is the easy case for all seven structures,
//            because the writes spread evenly over buckets and pages.
//
//   bursty   a VERTEX becomes active at a random time and takes its edges
//            with it, so an edge arrives when its EARLIER endpoint wakes up.
//            A hub that wakes early delivers its whole neighbourhood at
//            once. Consecutive edges in a window then share endpoints, which
//            is what concentrates writes on a few buckets, a few pages and a
//            few slabs, and what produces the load imbalance a shuffle hides.
//
// WHY IT IS MODELLED RATHER THAN READ. GPMA (PVLDB 11(1):107-120) takes its
// arrival order from the dataset's own time column. R-MAT has no such
// column, and neither does any edge list in this project's dataset
// directory: all seven are two columns, source and destination. So a
// correlated order has to be synthesised, and synthesising one openly is
// better than presenting the shuffle as if it were an arrival order.
//
// THE TWO KNOBS DO NOT CONTAMINATE EACH OTHER. The minimum of two uniforms
// is Beta(1,2) and would pile mass into the early windows on its own, which
// would read as a hot period that was never asked for. So the bursty
// timestamp is pushed back through that distribution's CDF before `hot` is
// applied, leaving the window sizes at `hot`=0 as even as the uniform
// order's. See stream_init.
enum class StreamOrder { uniform, bursty };

// "uniform" or "bursty"; anything else, including null, gives uniform.
StreamOrder parse_stream_order(char const* s);

// WHERE THE BUSY PERIODS SIT, which `hot` alone cannot say.
//
// `hot` sets how uneven the window sizes are. It does not say where the
// uneven part goes, and the original model could only put it in one place:
// t = u^(1+hot) pushes mass monotonically towards 0, so the windows can only
// come out large then steadily smaller. One burst followed by a decay.
//
// A real feed does not decay. It oscillates: a busy interval, an idle one,
// another busy one. `alternating` gives that by dealing the edges to windows
// in proportion to a per-window weight, 1 + hot on even windows and 1 on odd
// ones, so a hot window is (1 + hot) times a quiet one and the pattern
// repeats for as many windows as were asked for.
//
// Both shapes are kept. `monotone` is the original and stays the default, so
// nothing already measured moves, and at hot = 0 the two are identical
// because every weight is 1.
//
// The remap is monotone in t, so it composes with `order`: it moves a burst
// of correlated edges from one window to another without breaking the
// correlation that put them together.
enum class StreamShape { monotone, alternating };

// "alternating" or "monotone"; anything else, including null, gives monotone.
StreamShape parse_stream_shape(char const* s);

// Set once after the Source is created and before any stream is cut; it is
// part of the stream cache key, so changing it later recuts.
void set_stream_shape(Source* src, StreamShape shape);

// Call stream_init first; it returns the number of windows actually
// available, which can be fewer than asked for if the batch is small.
int stream_init(Source* src,
                double fraction,
                int n_windows,
                double hot,
                StreamOrder order = StreamOrder::uniform);
EdgeList stream_window(Source* src, int w);
EdgeList host_stream_window(Source* src, int w);

// WHAT A WINDOW ACTUALLY CONTAINS, so neither knob has to be taken on trust.
// Both are invisible in a timing column: a hot window is just a slow one
// unless its size is reported, and a bursty window looks exactly like a
// uniform one unless its endpoint concentration is. Computed once inside
// stream_init, outside every timer, and identical across the seven
// baselines because they all read the same stream.
struct WindowStats {
  int64_t edges{0};

  // This window's share of the whole batch. At hot = 0 every window sits
  // near 100/N; the SPREAD of this column is the hot/quiet split.
  double pct_of_batch{0.0};

  // "hot" when the window holds more than the mean window, "quiet"
  // otherwise. A plain threshold rather than a quantile, so it means the
  // same thing at every N and can be checked by hand against pct_of_batch.
  char const* period{"quiet"};

  // THE BURST EVIDENCE. distinct_srcs counts distinct majors in the window
  // and edges_per_src is edges / distinct_srcs, so a shuffled order sits
  // just above 1, because almost every edge brings a major of its own,
  // while a bursty order rises with the degree of whichever hubs woke in
  // that interval. top_src_share is the busiest major's share of the
  // window, which catches one hub dumping its whole neighbourhood even when
  // the mean barely moves.
  int64_t distinct_srcs{0};
  double edges_per_src{0.0};
  double top_src_share{0.0};
};

WindowStats window_stats(Source* src, int w);

// LOOKUP: a fixed set of point queries, "is edge (u,v) present", with the
// answer known in advance so a correctness check needs no structure to
// compare against.
//
// NOTE: the answer used to be constant across the pipeline because a hit was
// drawn from the BASE graph only, never from the batch. That made the check
// cheap but it also made it blind: not one query ever asked about an edge the
// pipeline had just inserted, so a structure that silently dropped a batch
// edge passed the correctness gate. The old rule is kept below, commented, as
// the reason the expected answer is now a function of the window.
//
//   // HITS come from the base graph, never from the batch, so that a hit is
//   // a hit at window 0 as well as at window 9. Drawing them from the batch
//   // would make the expected answer depend on which window had landed.
//
// WHERE A QUERY COMES FROM, which is now independent of what its answer is.
// A `base` query asks about the graph that was there before the pipeline
// started; a `batch` query asks about an edge the pipeline itself inserts.
// `both` is 50/50, so at mix `mixed` the set is four equal cells: base hit,
// batch hit, base miss, batch miss.
//
// THE BATCH CELL IS WHERE --batch_gamma LANDS. An edge drawn uniformly from
// the batch inherits whatever the batch draw concentrated on, so under a
// hub-weighted gamma the batch queries ask about hubs, which is exactly where
// that configuration put the insertion pressure.
//
// A BATCH MISS TAKES ITS MAJOR FROM THE BATCH, the way a base miss takes its
// major from the base, so each half's misses ask about the same class of
// vertex that half's hits do.
enum class QueryFrom { base, batch, both };

// "base" or "batch"; anything else, including nullptr, is `both`.
QueryFrom parse_query_from(char const* s);

// THE DRAW IS THE EXPERIMENT. Sampling the edge list uniformly weights a
// vertex by its degree and so concentrates on hubs; sampling the vertex set
// uniformly concentrates on the long tail, which at edge factor 16 is mostly
// degree 1. The two orderings for a baseline that scans a neighbour list are
// opposite, so both are run rather than one being chosen.
enum class QueryMix  { hits, misses, mixed };   // mixed is 50/50, interleaved
enum class QueryDraw { edge_uniform, vertex_uniform };

// Generates `n` queries and caches them. Returns the number actually
// available, which can be fewer than asked for if the graph is small.
//
// CALL IT AFTER stream_init, the way delete_init already requires, because
// the batch cells need that window cut to know when their edge arrives. With
// no cut in place the batch cells are skipped and the set falls back to
// `base`, rather than guessing an arrival.
//
// AND AFTER delete_init WHEN THE PIPELINE EXPIRES ANYTHING. A base hit is
// recorded as present at every window, which holds while nothing is deleted
// and fails the moment an expiry runs: the same pair can be drawn as a hit
// and then expired, and the per-window answer would report the resulting
// miss as `wrong`. So when an expiry plan exists the hit cells are drawn from
// the base edges that plan never takes. The exclusion is exact, not a
// rejection loop, because delete_init records the positions it will take.
// With no plan in place nothing changes and the draw is over the whole base.
int64_t query_init(Source* src,
                   QueryMix mix,
                   QueryDraw draw,
                   QueryFrom from,
                   int64_t n,
                   unsigned seed);

// The queries, as an edge list: d_srcs are the majors, d_dsts the minors.
EdgeList queries(Source* src);
EdgeList host_queries(Source* src);

// How many of the set came from each population, after any short cell. Their
// sum is the value query_init returned.
int64_t query_base_count(Source* src);
int64_t query_batch_count(Source* src);

// One byte per query, 1 where the edge is present ONCE WINDOW @p w HAS
// LANDED and 0 where it is not. A base hit is 1 at every window, a miss is 0
// at every window, and a batch hit is 0 until its own window runs and 1
// afterwards. Device memory owned by the Source and rebuilt only when @p w
// changes, so calling it once per window costs one pass over the set.
//
// Pass w = -1 for the state before any window has landed, which is the base
// graph alone.
uint8_t const* query_expected(Source* src, int w);
uint8_t const* host_query_expected(Source* src, int w);

// How many queries that window expects to be present. Precomputed on the host
// at query_init, so a bench does not need a reduction per window to report
// the number its result is checked against.
int64_t query_expected_count(Source* src, int w);

// DELETION: one set of edges to remove per window, with the answer known in
// advance exactly as the lookup query set has it.
//
// THE PIPELINE IS THE LOOKUP PIPELINE. The base graph is built, the insertion
// batch is cut into the same time windows, and window w inserts the same edges
// it would have inserted there. What is added is a second set per window, the
// edges that window removes, so the insertion side of the two studies is
// comparable row for row.
//
// LAG IS WHY THIS IS NOT INSERT-THEN-UNDO. At window w the set removed is the
// one planned for window w - lag, so at lag 0 a window deletes the edges it
// has just written and at lag 1 it deletes the previous window's. The
// difference is not cache. A key just inserted sits where the INSERT put it,
// which for a hash is the shortest probe in its bucket and for an adjacency
// list is the far end of the list, so lag 0 is the best case for one family of
// structures and the worst case for the other. Lag also decides whether the
// graph grows at all: at 0 it returns to the base after every window and no
// structure ever accumulates depth, which is the thing the window axis exists
// to show. The plan runs for stream_windows + lag windows, the last `lag` of
// which insert nothing and only drain.
//
// WHICH EDGES, AND IT MATTERS AS MUCH AS THE LAG. A base edge sits where the
// BUILD put it and a batch edge sits where an INSERT put it, which are
// different places in every one of these structures.
//
//   batch   window j removes exactly the edges insertion window j added
//   base    window j removes a slice of a shuffled permutation of the base,
//           sized like insertion window j. This is the sliding window of
//           PVLDB 11(1):107-120 section 3, which expires the oldest edges
//           while the newest arrive, and on a real-world file it is the only
//           draw that removes real edges: insert_batch synthesises its pairs
//           from the degree distribution, so the batch is not in the dataset.
//   mixed   alternating, so one window covers both populations
//
// THE MIX IS THE LOOKUP MIX. `hits` removes edges that are present, `misses`
// asks for pairs screened absent from the base and the whole batch, `mixed` is
// 50/50 interleaved. Misses are what stop a deletion number from being a
// hit-rate artifact: PVLDB's own Gunrock paper (IPDPS 2020) deletes randomly
// generated pairs and reports that "the true number of deleted edges is much
// lower than the number of randomly generated edges", so its rates are partly
// a measure of how often the draw missed.
//
// NO EDGE IS REMOVED TWICE. The windows are disjoint slices of one plan, so a
// `hits` entry is present when its window runs and absent afterwards, and the
// expected answer is fixed before the pipeline starts exactly as the lookup's
// is.
enum class DeleteFrom { base, batch, mixed };

// Call AFTER stream_init; it reuses that window cut. Returns the number of
// pipeline windows, which is stream_windows + lag.
int delete_init(Source* src, DeleteFrom from, QueryMix mix, int lag, unsigned seed);

// The edges pipeline window @p w removes, empty for w < lag. Pairs with
// delete_expected for the answers.
EdgeList delete_window(Source* src, int w);
EdgeList host_delete_window(Source* src, int w);

// One byte per edge of that window, 1 where the edge is present and the
// deletion must remove it, 0 where it is absent from the base and the batch
// and the deletion must remove nothing.
uint8_t const* delete_expected(Source* src, int w);
uint8_t const* host_delete_expected(Source* src, int w);

// How many of that window's edges are present, so a baseline that reports a
// removed count has something exact to be checked against.
int64_t delete_expected_removed(Source* src, int w);

// "rmat s22 ef16" or the file's stem, for the report line.
char const* label(Source* src);

}  // namespace graph_src

#endif  // IPDPS_GRAPH_SOURCE_H
