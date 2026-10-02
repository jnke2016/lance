/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Total triangle count through an insertion pipeline, for cuStinger. See
 * tc_report.h for the protocol and the output contract, and
 * custinger_pagerank_bench.cu for the pipeline, which this file copies so the
 * two studies drive one insertion.
 *
 * THE ALGORITHM COMES FROM A SECOND REPOSITORY, exactly as PageRank's does.
 * cuStinger's own checkout holds the structure, insertions, deletions and a
 * duplicate check; the algorithms are in the companion repo cuStingerAlg,
 * which clone.log never fetched. What is taken from it here is
 * static_triangle_counting: cct.hpp declares callDeviceAllTriangles and cct.cu
 * defines it together with the intersection it is built on. Both are compiled
 * in unmodified; see the CUSTINGER_TC_BENCH block in cpp/CMakeLists.txt.
 *
 * THE STATIC COUNT, NOT THE STREAMING ONE, AND THAT IS THE DELIBERATE CHOICE.
 * cuStingerAlg ships both. src/streaming_triangle_counting/cct_upd.cu holds
 * callDeviceNewTriangles, which takes a BatchUpdate and adjusts the per-vertex
 * counts by the batch's delta, and it is the only incremental triangle counter
 * in any baseline in this project. It is not what this study measures, for two
 * reasons. The first is that it answers a different question: a delta is only a
 * count once every preceding delta in the chain is also right, so a streaming
 * row cannot be checked on its own, while a full recount can be compared to a
 * reference window by window -- which is the check that found a lookup bug in
 * LANCE. The second is that LANCE recomputes an exact total per window, so a
 * full recount is the comparable measurement and a delta is not. The streaming
 * entry point is also not declared in cct.hpp; only the test forward-declares
 * it. See the README in figure_script/triangle_count.
 *
 * THE COUNT NEEDS SORTED ADJACENCY, WHICH IS WHY THIS INSERTS DIFFERENTLY FROM
 * THE OTHER cuSTINGER BENCHES. singleIntersection in cct.cu is a merge -- it
 * walks two neighbour arrays comparing heads -- so it is only correct on sorted
 * adjacency. The other cuStinger studies call edgeInsertions, which appends at
 * d_utilized[src] and leaves the list unordered; that is harmless for a scan or
 * for PageRank and fatal here. This one calls sortDeviceBUD on the batch and
 * then edgeInsertionsSorted, which merges the sorted batch into the sorted
 * adjacency with mergeYintoX and so preserves the order the count requires.
 * The base arrives sorted already: graph_source.h sorts and deduplicates it.
 *
 * `index_ms` IS 0 AND `total_ms` IS THE COUNT ALONE. THE RULE, WHICH APPLIES TO
 * EVERY BASELINE IN THIS STUDY, IS: total_ms covers what a structure does AFTER
 * ITS INSERTION HAS COMPLETED and before the count can answer, plus the count.
 *
 * LANCE has such a step -- it builds a bucket work list once the window is in,
 * which is its index_ms -- so it is charged for it. cuStinger has no such step.
 * Once edgeInsertionsSorted returns, the adjacency is already in the form the
 * intersection needs and there is nothing further to build, so index_ms is
 * genuinely 0 rather than merely unreported.
 *
 * WHY THE SORT IS NOT CHARGED, since it plainly exists only for the count. It
 * is not a step AFTER insertion; it is inside it. sortDeviceBUD sorts the
 * BATCH, not the adjacency, and is a precondition of the merge rather than a
 * fixup of the structure; edgeInsertionsSorted then merges that sorted batch
 * into the sorted adjacency with mergeYintoX, and that merge IS the insertion.
 * There is no adjacency sort to charge instead: cuStinger.hpp declares no sort
 * method, iSortAll is only ever pointed at a flat batch CSR and never at the
 * per-vertex cusEdgeData arrays, and cct.cu sorts nothing. Once a plain append
 * scrambles a list cuStinger cannot put it back, so order exists only if every
 * insertion goes through the merge.
 *
 * Insertion is a cost every baseline pays whichever analytic runs, and this
 * study does not put any baseline's insertion in total_ms. Charging cuStinger's
 * would therefore charge the count for the structure's own bookkeeping --
 * including the LINEAR SEARCH deviceUpdatesSpace does over src's whole
 * adjacency to reject an edge already present, which the plain path pays too in
 * deviceUpdatesSweep1 and which has nothing to do with triangles.
 *
 * WHICH WAY THIS BIASES THE RESULT, stated rather than left to be found. The
 * merge is more expensive than a plain append, and that surcharge is real and
 * is incurred only because the count demands sorted adjacency. Excluding it
 * flatters cuStinger. The alternative -- charging the whole sorted insertion --
 * flatters LANCE by a larger margin, since it would hand the count the entire
 * insertion including that linear search. Separating the surcharge from the
 * insertion would need a second pass with edgeInsertions to subtract, which is
 * not done. So read cuStinger's total_ms as a LOWER bound, and read insert_ms
 * beside it: it is reported in full, and it is where the surcharge sits.
 *
 * BOTH DIRECTIONS, for the reason molt_tc_bench.cu gives at length: the loader
 * symmetrises the base, but a window is a SLICE of that list and need not hold
 * both directions of an edge, and an asymmetric structure undercounts because
 * the intersection asks whether w neighbours v. cuStinger does not symmetrise
 * on insert, so the reverse is built here and handed over with the window.
 *
 * THE BATCH IS MADE A SET ON THE HOST FIRST, and that is not belt-and-braces.
 *
 * The structure does defend itself: both insertion paths scan d_adj[src] for
 * dst before claiming a slot, and deviceRemoveInsertedDuplicates retracts the
 * extra slots when two threads of one batch insert the same edge. The EDGE SET
 * is therefore safe without any help. The SPACE ACCOUNTING is not.
 * deviceUpdatesSpace reserves room per vertex by counting the edges that are
 * neither already present nor marked as within-batch duplicates, while
 * deviceUpdatesMerge sizes its merge from the batch's own offsets; if those two
 * counts disagree, mergeYintoX writes past the reallocated run and corrupts the
 * heap. Observed as an illegal access on the SECOND window, with the first
 * window's count exactly right.
 *
 * The duplicates are of our own making, which is why removing them here is the
 * right place. The loader symmetrises the whole edge list and then splits it,
 * so a window is a slice that may already contain BOTH directions of an edge --
 * and adding the reverse of every edge, which the paragraph above explains is
 * necessary, then yields that edge two or four times. Sorting and uniquing the
 * window before handing it over removes exactly what the symmetrisation
 * introduced and hands cuStinger the simple graph its accounting assumes. Self
 * loops go too, for the same reason the loader drops them from the base.
 *
 * This is untimed. It is a property of how this harness constructs a window,
 * not work the structure would do, so charging it to cuStinger would be
 * measuring our own symmetrisation.
 *
 * THE DIVISOR IS 6, AND IT IS APPLIED HERE. devicecuStingerAllTriangles walks
 * EVERY neighbour of every vertex -- the `if (dest<src) continue` that would
 * halve it is commented out in cct.cu -- and adds |N(src) INTERSECT N(dest)| to
 * outPutTriangles[src]. Summed over vertices that is a sum over all DIRECTED
 * edges, and a triangle has three edges seen from both ends, so the sum is six
 * times the count. cuStingerAlg's own test prints the undivided sum; this
 * divides, because tc_report.h requires `triangles` to be the count itself.
 * The division is exact when the graph is simple, which is the same condition
 * the paragraph above is about.
 *
 * THE TUNING IS cuStingerAlg's OWN AND IS EXPOSED, not frozen at a guess.
 * tests/cct.cpp sweeps a grid of (blocks, block size, threads per
 * intersection) and reports the best, because the intersection's decomposition
 * matters as much here as the lookup mode does for LANCE. Because it takes the
 * MINIMUM over that grid, quoting any single point understates it, so the whole
 * grid was run here and THE DEFAULTS ARE ITS WINNER: blockdim 128, tpi 1, at
 * R-MAT scale 18 edge factor 16. Their uncommented single-run corner, 256/32,
 * is 7.7% slower. Every point returned the same count, so the choice is about
 * speed alone. --tc_cus_blockdim, --tc_cus_tpi and --tc_cus_blocks move them;
 * see bench_args.h for the grid's shape. The shifter is not a free parameter:
 * cct.cu indexes
 * its shared scratch with tx>>shifter, so shifter must be log2 of the threads
 * per intersection, and it is derived rather than passed.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/scan_stages.h"
#include "benchmarks/tc_report.h"
#include "benchmarks/tc_verify.h"
#include "utilities/graph_source.h"

#include <update.hpp>

#include <cuStinger.hpp>

#include <static_triangle_counting/cct.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace {

/// log2 of a power of two, for the shared-memory shift cct.cu derives its
/// per-intersection scratch offset from. Not a general log2: the caller has
/// already rounded to a power of two.
int shift_of(int threads_per_intersection)
{
  int s = 0;
  while ((1 << s) < threads_per_intersection) { ++s; }
  return s;
}

/// A device scratch buffer that frees itself, for the audit only. Plain cudaMalloc
/// rather than anything from rmm, because this translation unit deliberately
/// knows nothing about LANCE.
template <typename T>
struct dev_buf_t {
  T* d{nullptr};
  explicit dev_buf_t(int64_t n) { cudaMalloc(&d, sizeof(T) * static_cast<size_t>(n)); }
  ~dev_buf_t() { cudaFree(d); }
  dev_buf_t(dev_buf_t const&)            = delete;
  dev_buf_t& operator=(dev_buf_t const&) = delete;

  std::vector<T> get(int64_t n) const
  {
    std::vector<T> h(static_cast<size_t>(n));
    cudaMemcpy(h.data(), d, sizeof(T) * static_cast<size_t>(n), cudaMemcpyDeviceToHost);
    return h;
  }
};

/// What an audited vertex can be wrong about. Ordered by how badly it breaks
/// the count: the first two make it read outside the allocation, the last two
/// only make it answer wrongly.
enum : int32_t {
  audit_used_over_max = 1,  // the run claims more edges than it has room for
  audit_dest_range    = 2,  // a neighbour id outside [0, nv)
  audit_self_loop     = 3,  // a self loop, which the base never contains
  audit_unsorted      = 4,  // out of order or repeated, which breaks the merge
};

/// Check every vertex's adjacency against what callDeviceAllTriangles assumes,
/// and record the first `cap` violations with enough context to identify them.
///
/// The count reads getAdj()[src]->dst[k] for k < getUsed()[src] and then
/// immediately dereferences getAdj()[dest] for whatever it found there, so a
/// single out-of-range neighbour is an illegal access rather than a wrong
/// answer, and a single unsorted run silently defeats the merge. Both are
/// invisible from outside, which is why this looks from inside.
__global__ void audit_kernel(cuStinger* custing,
                             int32_t nv,
                             int32_t cap,
                             int32_t* n_viol,
                             int32_t* out_kind,
                             int32_t* out_v,
                             int32_t* out_k,
                             int32_t* out_val,
                             int32_t* out_prev,
                             int32_t* out_used,
                             int32_t* out_max)
{
  auto const tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= nv) { return; }

  auto const record = [&](int32_t kind, int32_t k, int32_t val, int32_t prev,
                          int32_t used, int32_t mx) {
    auto const slot = atomicAdd(n_viol, 1);
    if (slot >= cap) { return; }
    out_kind[slot] = kind;
    out_v[slot]    = tid;
    out_k[slot]    = k;
    out_val[slot]  = val;
    out_prev[slot] = prev;
    out_used[slot] = used;
    out_max[slot]  = mx;
  };

  auto const used = static_cast<int32_t>(custing->dVD->getUsed()[tid]);
  auto const mx   = static_cast<int32_t>(custing->dVD->getMax()[tid]);

  // Reported and then NOT walked: reading the run would be the very fault this
  // is trying to describe.
  if (used > mx) {
    record(audit_used_over_max, -1, -1, -1, used, mx);
    return;
  }

  auto const* dst = custing->dVD->getAdj()[tid]->dst;
  int32_t prev    = -1;
  for (int32_t k = 0; k < used; ++k) {
    auto const d = static_cast<int32_t>(dst[k]);
    if (d < 0 || d >= nv) {
      record(audit_dest_range, k, d, prev, used, mx);
    } else if (d == tid) {
      record(audit_self_loop, k, d, prev, used, mx);
    } else if (k > 0 && d <= prev) {
      record(audit_unsorted, k, d, prev, used, mx);
    }
    prev = d;
  }
}

/// Run the audit and print what it found. Returns the violation count.
int64_t audit(cuStinger& custing, int32_t nv, int w, char const* when, int32_t cap)
{
  dev_buf_t<int32_t> n_viol(1), kind(cap), v(cap), k(cap), val(cap), prev(cap), used(cap),
    mx(cap);
  cudaMemset(n_viol.d, 0, sizeof(int32_t));

  auto const block = 128;
  auto const grid  = (nv + block - 1) / block;
  audit_kernel<<<grid, block>>>(custing.devicePtr(), nv, cap, n_viol.d, kind.d, v.d, k.d,
                                val.d, prev.d, used.d, mx.d);
  auto const err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "[audit] w=%d %s: the audit itself faulted: %s\n", w, when,
                 cudaGetErrorString(err));
    return -1;
  }

  auto const total = n_viol.get(1)[0];
  if (total == 0) {
    std::fprintf(stderr, "[audit] w=%d %s: clean, %d vertices\n", w, when, nv);
    return 0;
  }

  auto const shown = (total < cap) ? total : cap;
  std::fprintf(stderr, "[audit] w=%d %s: %d violations, showing %d\n", w, when, total, shown);
  auto const hk = kind.get(shown);
  auto const hv = v.get(shown);
  auto const hkk = k.get(shown);
  auto const hval = val.get(shown);
  auto const hprev = prev.get(shown);
  auto const hused = used.get(shown);
  auto const hmx = mx.get(shown);
  char const* name[] = {"?", "used>max", "dest_out_of_range", "self_loop", "unsorted"};
  for (int32_t i = 0; i < shown; ++i) {
    std::fprintf(stderr,
                 "[audit]   %-18s v=%d k=%d dst[k]=%d dst[k-1]=%d used=%d max=%d\n",
                 name[hk[i] >= 1 && hk[i] <= 4 ? hk[i] : 0], hv[i], hkk[i], hval[i],
                 hprev[i], hused[i], hmx[i]);
  }
  std::fflush(stderr);
  return total;
}

/// Synchronise and report, naming the phase that failed.
///
/// Not optional hygiene in this benchmark. A CUDA error is sticky, so the first
/// fault makes every later call fail, and the device-to-host copy of the
/// accumulator then leaves the PREVIOUS window's counts in place -- which emits
/// a plausible, wrong, and silently repeated number. cuStinger's own wrappers
/// raise whatever they find at the next allocation, so the message names an
/// unrelated cudaFree and says nothing about which kernel was at fault. This
/// says which phase.
bool phase_ok(char const* phase, int w)
{
  auto err = cudaDeviceSynchronize();
  if (err == cudaSuccess) { err = cudaGetLastError(); }
  if (err == cudaSuccess) { return true; }
  std::fprintf(stderr, "[cuda] w=%d phase=%s: %s\n", w, phase, cudaGetErrorString(err));
  std::fflush(stderr);
  return false;
}

}  // namespace

int main(int argc, char** argv)
{
  auto const args = bench::parse(argc, argv);

  auto* source = args.file ? graph_src::create_from_file(args.file, args.device, args.symmetrize)
                           : graph_src::create_rmat(
                               args.rmat_scale, args.rmat_edge_factor, args.device, args.symmetrize);
  graph_src::set_batch_gamma(source, args.batch_gamma);
  graph_src::set_stream_shape(source, graph_src::parse_stream_shape(args.stream_shape));
  auto const csr   = graph_src::host_csr(source);
  auto const* name = graph_src::label(source);

  auto* off = const_cast<length_t*>(reinterpret_cast<length_t const*>(csr.offsets));
  auto* adj = const_cast<vertexId_t*>(reinterpret_cast<vertexId_t const*>(csr.indices));

  cuStingerInitConfig init;
  init.initState  = eInitStateCSR;
  init.maxNV      = csr.num_vertices + 1;
  init.useVWeight = false;
  init.isSemantic = false;
  init.useEWeight = false;
  init.csrNV      = static_cast<vertexId_t>(csr.num_vertices);
  init.csrNE      = static_cast<length_t>(csr.num_edges);
  init.csrOff     = off;
  init.csrAdj     = adj;
  init.csrVW      = nullptr;
  init.csrEW      = nullptr;

  auto const before_build = tc::device_used_bytes();

  cuStinger custing(defaultInitAllocater, defaultUpdateAllocater);
  custing.initializeCuStinger(init);
  cudaDeviceSynchronize();

  auto const n_v = static_cast<vertexId_t>(csr.num_vertices);

  // The per-vertex accumulator, nv + 1 as cuStingerAlg's own test sizes it, and
  // allocated once: the vertex count does not change across windows and the
  // count itself only ever writes [0, nv).
  triangle_t* d_triangles = nullptr;
  cudaMalloc(&d_triangles, sizeof(triangle_t) * (static_cast<size_t>(n_v) + 1));
  std::vector<triangle_t> h_triangles(static_cast<size_t>(n_v) + 1);

  // cct.cpp's grid, at the corner its authors left uncommented.
  auto const blocks  = args.tc_cus_blocks;
  auto const blockdim = args.tc_cus_blockdim;
  auto const tpi      = args.tc_cus_tpi;
  auto const shifter  = shift_of(tpi);
  auto const nbl      = (tpi > 0) ? (blockdim / tpi) : 1;

  auto const divisor = args.tc_cus_divisor;

  // The configuration half of the note, which does not change across windows.
  // The rest is appended per window, because the UNDIVIDED sum belongs on every
  // row: it is what makes the divisor checkable instead of merely asserted.
  // Sized for the whole string: the fixed prose alone is 222 characters, so a
  // 224-byte buffer silently truncated every tuning value off the end and the
  // rows recorded no configuration at all. Keep this ahead of the prose.
  char cfg[448];
  std::snprintf(cfg, sizeof(cfg),
                "static full recount per window (callDeviceAllTriangles); index_ms=0, "
                "nothing to build after insertion; insert_ms covers sortDeviceBUD+"
                "edgeInsertionsSorted and holds the sorted-merge surcharge, so total_ms "
                "is a lower bound; blocks=%d blockdim=%d tpi=%d shifter=%d; ref=%s",
                blocks, blockdim, tpi, shifter, args.verify ? "host" : "none");

  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  // The edge list the reference is computed from, accumulated as the windows are
  // handed over. Only materialised under --verify: it is a host copy and the
  // count over it is single-threaded. The base arrives as a host CSR here, so
  // one direction of it is enough -- reference_host symmetrises.
  std::vector<std::pair<vertexId_t, vertexId_t>> host_edges;
  if (args.verify) {
    host_edges.reserve(static_cast<size_t>(csr.num_edges));
    for (int64_t v = 0; v < csr.num_vertices; ++v) {
      for (auto i = csr.offsets[v]; i < csr.offsets[v + 1]; ++i) {
        host_edges.emplace_back(static_cast<vertexId_t>(v),
                                static_cast<vertexId_t>(csr.indices[i]));
      }
    }
  }

  int64_t cum = 0;
  for (auto const& sl : slices) {
    auto const win = graph_src::host_stream_window(source, sl.w);
    auto const wn  = static_cast<length_t>(win.num_edges);

    // The window and its reverse, as a SET: sorted, uniqued, self loops
    // dropped. Untimed; the header says why this is the harness's job.
    std::vector<std::pair<vertexId_t, vertexId_t>> batch;
    batch.reserve(static_cast<size_t>(wn) * 2);
    for (length_t i = 0; i < wn; ++i) {
      auto const u = win.h_srcs[i];
      auto const v = win.h_dsts[i];
      if (u == v) { continue; }
      batch.emplace_back(u, v);
      batch.emplace_back(v, u);
    }
    std::sort(batch.begin(), batch.end());
    batch.erase(std::unique(batch.begin(), batch.end()), batch.end());

    auto const bn = static_cast<length_t>(batch.size());
    BatchUpdateData wbud(bn, true, csr.num_vertices);
    for (length_t i = 0; i < bn; ++i) {
      wbud.getSrc()[i] = batch[static_cast<size_t>(i)].first;
      wbud.getDst()[i] = batch[static_cast<size_t>(i)].second;
    }
    BatchUpdate wbu(wbud);

    // THE INSERTION, and the batch sort the merge requires, together. Timed as
    // insert_ms and so outside total_ms; the header says why, and says which
    // way that biases the comparison.
    length_t wallocs = 0;
    auto const w0 = std::chrono::steady_clock::now();
    wbu.sortDeviceBUD(blockdim);
    if (!phase_ok("sortDeviceBUD", sl.w)) { return 1; }
    custing.edgeInsertionsSorted(wbu, wallocs);
    if (!phase_ok("edgeInsertionsSorted", sl.w)) { return 1; }
    auto const w1 = std::chrono::steady_clock::now();
    cum += bn;

    // Untimed, and off unless asked for. The count dereferences whatever it
    // finds in the adjacency, so this is what turns "illegal access somewhere"
    // into a named vertex and slot.
    if (args.tc_cus_audit > 0) { audit(custing, n_v, sl.w, "after insert", args.tc_cus_audit); }

    if (args.verify) {
      for (length_t i = 0; i < wn; ++i) {
        host_edges.emplace_back(win.h_srcs[i], win.h_dsts[i]);
      }
    }

    // ONE UNTIMED PASS FIRST, as every other study here does: the first count
    // after a window pays for pulling the grown adjacency into L2.
    cudaMemset(d_triangles, 0, sizeof(triangle_t) * (static_cast<size_t>(n_v) + 1));
    callDeviceAllTriangles(custing, d_triangles, tpi, nbl, shifter, blocks, blockdim);
    if (!phase_ok("callDeviceAllTriangles/warm", sl.w)) { return 1; }

    cudaMemset(d_triangles, 0, sizeof(triangle_t) * (static_cast<size_t>(n_v) + 1));
    auto const t0 = std::chrono::steady_clock::now();
    callDeviceAllTriangles(custing, d_triangles, tpi, nbl, shifter, blocks, blockdim);
    cudaDeviceSynchronize();
    auto const t1 = std::chrono::steady_clock::now();
    if (!phase_ok("callDeviceAllTriangles/timed", sl.w)) { return 1; }

    // Untimed from here down. The reduction is on the host because the
    // per-vertex array is what cuStingerAlg produces and summing it is the
    // caller's job, exactly as its own test does; int64 because a triangle_t is
    // int32 and six times the count overflows it long before the sum does.
    cudaMemcpy(h_triangles.data(), d_triangles,
               sizeof(triangle_t) * static_cast<size_t>(n_v), cudaMemcpyDeviceToHost);
    int64_t sum = 0;
    for (vertexId_t v = 0; v < n_v; ++v) { sum += h_triangles[static_cast<size_t>(v)]; }
    auto const triangles = (divisor > 0) ? (sum / divisor) : sum;

    int64_t ref = -1;
    if (args.verify) {
      ref = static_cast<int64_t>(tc::reference_host<vertexId_t>(host_edges, csr.num_vertices));
    }

    char note[576];
    std::snprintf(note, sizeof(note), "%s; raw=%lld divisor=%d", cfg,
                  static_cast<long long>(sum), divisor);

    tc::emit(tc::Run{"cuStinger", name, sl.pct, sl.w, sl.n_windows,
                     csr.num_vertices, csr.num_edges, wn, cum,
                     std::chrono::duration<double, std::milli>(w1 - w0).count(),
                     0.0,
                     std::chrono::duration<double, std::milli>(t1 - t0).count(),
                     triangles, ref, csr.num_edges + cum,
                     tc::device_used_bytes() - before_build, note});
  }

  cudaFree(d_triangles);
  graph_src::destroy(source);
  return 0;
}
