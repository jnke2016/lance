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
// and far cheaper; every one of these systems short-circuits it. For R-MAT the
// batch is drawn from a second generator stream, seed 1 against the base's
// seed 0, and then differenced against the base so the overlap the two
// streams share is removed. For a real-world file there is no second stream,
// so the batch is uniform random pairs over the same vertex set, differenced
// the same way.
//
// Cached per Source, so the largest fraction requested is generated once and
// smaller ones are prefixes of it.
EdgeList insert_batch(Source* src, double fraction);
EdgeList host_insert_batch(Source* src, double fraction);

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
// Call stream_init first; it returns the number of windows actually
// available, which can be fewer than asked for if the batch is small.
int  stream_init(Source* src, double fraction, int n_windows, double hot);
EdgeList stream_window(Source* src, int w);
EdgeList host_stream_window(Source* src, int w);

// LOOKUP: a fixed set of point queries, "is edge (u,v) present", with the
// answer known in advance so a correctness check needs no structure to
// compare against.
//
// WHY THE ANSWER IS CONSTANT ACROSS THE PIPELINE. A hit is drawn from the
// BASE graph and a miss is verified absent from the base AND from the whole
// insertion batch, so neither can change its answer as windows land: nothing
// is ever deleted, and the batch is the only thing inserted. One query set
// therefore has one expected answer at every window and for every baseline,
// which is what makes the check exact rather than a comparison against
// another structure's opinion.
//
// THE DRAW IS THE EXPERIMENT. Sampling the edge list uniformly weights a
// vertex by its degree and so concentrates on hubs; sampling the vertex set
// uniformly concentrates on the long tail, which at edge factor 16 is mostly
// degree 1. The two orderings for a baseline that scans a neighbour list are
// opposite, so both are run rather than one being chosen.
enum class QueryMix  { hits, misses, mixed };   // mixed is 50/50, interleaved
enum class QueryDraw { edge_uniform, vertex_uniform };

// Generates `n` queries and caches them. Returns the number actually
// available, which can be fewer than asked for if the graph is small.
int64_t query_init(Source* src,
                   QueryMix mix,
                   QueryDraw draw,
                   int64_t n,
                   unsigned seed);

// The queries, as an edge list: d_srcs are the majors, d_dsts the minors.
EdgeList queries(Source* src);
EdgeList host_queries(Source* src);

// One byte per query, 1 where the edge is present in the base graph and 0
// where it is absent from both the base and the batch. Device memory owned by
// the Source.
uint8_t const* query_expected(Source* src);
uint8_t const* host_query_expected(Source* src);

// "rmat s22 ef16" or the file's stem, for the report line.
char const* label(Source* src);

}  // namespace graph_src

#endif  // IPDPS_GRAPH_SOURCE_H
