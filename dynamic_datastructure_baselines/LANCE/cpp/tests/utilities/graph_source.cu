/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See graph_source.h. This is the only translation unit that sees both cuGraph
 * and the baselines' pointer-only interface, and it exports nothing but plain
 * pointers so no baseline TU ever includes a cuGraph header.
 */

#include "utilities/graph_file_reader.hpp"
#include "utilities/graph_source.h"
#include "utilities/test_graphs.hpp"

#include <raft/core/handle.hpp>
#include <raft/random/rng.cuh>
#include <raft/random/rng_state.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/std/tuple>
#include <thrust/binary_search.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/transform.h>
#include <thrust/copy.h>
#include <thrust/distance.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/sequence.h>
#include <thrust/remove.h>
#include <thrust/set_operations.h>
#include <thrust/functional.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace graph_src {

namespace {

using vertex_t = int32_t;

// LARGEST EDGE COUNT A SINGLE BATCH-GENERATION PASS MAY DRAW, a bound on the
// transient scratch rather than a property of any one graph. A pass is
// canonicalized (a global sort) and differenced against the base whole, so its
// peak scratch is O(edges in the pass); the ~22 GiB block the memory tracker
// caught was one full ~1e9-edge pass. Both batch generators keep a pass under
// this: the degree-weighted draw (file graphs) oversamples at most this many
// candidates per round, and the R-MAT draw (generated graphs) cuts its
// edge_factor so one pass is about this size. The decision is purely the number
// of edges, NOT the scale, so a large real-world graph loaded from a file is
// bounded the same way a high-scale R-MAT is. 2^28 keeps the largest single
// block near 6 GiB, which fits beside the base, the structure and the
// accumulator on the devices this runs on.
constexpr size_t kMaxPassEdges = size_t{1} << 28;

/**
 * @brief Drop self loops, sort by (src, dst), drop duplicates.
 *
 * Every baseline gets this list and no other. Self loops and repeated
 * neighbours are not a property of the data structure under test, they are a
 * property of whichever reader each project happens to ship, and leaving them
 * in makes the footprint of a structure that stores them look larger than one
 * that silently drops them. MOLT cannot represent a repeated neighbour at all
 * (its index routes by disjoint key ranges), so this pass is also what makes
 * the comparison expressible.
 */
void canonicalize(raft::handle_t const& handle,
                  rmm::device_uvector<vertex_t>& srcs,
                  rmm::device_uvector<vertex_t>& dsts)
{
  auto policy = handle.get_thrust_policy();
  auto first  = thrust::make_zip_iterator(srcs.begin(), dsts.begin());

  auto const kept = static_cast<size_t>(thrust::distance(
    first,
    thrust::remove_if(policy, first, first + srcs.size(), [] __device__(auto e) {
      return cuda::std::get<0>(e) == cuda::std::get<1>(e);
    })));
  srcs.resize(kept, handle.get_stream());
  dsts.resize(kept, handle.get_stream());

  first      = thrust::make_zip_iterator(srcs.begin(), dsts.begin());
  thrust::sort(policy, first, first + srcs.size());
  auto const uniq =
    static_cast<size_t>(thrust::distance(first, thrust::unique(policy, first, first + srcs.size())));
  srcs.resize(uniq, handle.get_stream());
  dsts.resize(uniq, handle.get_stream());
  handle.sync_stream();
}

// Append the reverse of every edge. Off by default: R-MAT has never been
// symmetrized in any earlier MOLT measurement, and turning it on silently here
// would make this study's numbers incomparable with those.
void symmetrize(raft::handle_t const& handle,
                rmm::device_uvector<vertex_t>& srcs,
                rmm::device_uvector<vertex_t>& dsts)
{
  auto const n = srcs.size();
  srcs.resize(n * 2, handle.get_stream());
  dsts.resize(n * 2, handle.get_stream());
  thrust::copy(handle.get_thrust_policy(), dsts.begin(), dsts.begin() + n, srcs.begin() + n);
  thrust::copy(handle.get_thrust_policy(), srcs.begin(), srcs.begin() + n, dsts.begin() + n);
}

}  // namespace

struct Source {
  explicit Source(int device_id)
  {
    cudaSetDevice(device_id);
    handle = std::make_unique<raft::handle_t>();
  }

  std::unique_ptr<raft::handle_t> handle{};
  std::unique_ptr<rmm::device_uvector<vertex_t>> srcs{};
  std::unique_ptr<rmm::device_uvector<vertex_t>> dsts{};
  std::vector<vertex_t> h_srcs{};
  std::vector<vertex_t> h_dsts{};
  std::unique_ptr<rmm::device_uvector<vertex_t>> d_offsets{};
  std::vector<vertex_t> h_offsets{};
  vertex_t num_vertices{0};
  std::string label{};

  // insertion batch, generated once at the largest fraction asked for
  std::unique_ptr<rmm::device_uvector<vertex_t>> b_srcs{};
  std::unique_ptr<rmm::device_uvector<vertex_t>> b_dsts{};
  std::vector<vertex_t> h_b_srcs{};
  std::vector<vertex_t> h_b_dsts{};
  double batch_fraction{0.0};
  double batch_gamma{1.0};    // hub lean of the selection; 1 is the plain shuffle
  BatchStats b_stats{};       // filled by insert_batch, see graph_source.h

  // streaming: the batch permuted into timestamp order, plus the window
  // boundaries. The windows are consecutive slices of that permutation, so a
  // window costs a pointer and a count rather than a copy.
  std::unique_ptr<rmm::device_uvector<vertex_t>> s_srcs{};
  std::unique_ptr<rmm::device_uvector<vertex_t>> s_dsts{};
  std::vector<vertex_t> h_s_srcs{};
  std::vector<vertex_t> h_s_dsts{};
  std::vector<int64_t> window_begin{};   // size n_windows + 1
  double stream_fraction{-1.0};
  int stream_windows{0};
  double stream_hot{-1.0};
  StreamOrder stream_order{StreamOrder::uniform};
  StreamShape stream_shape{StreamShape::monotone};
  StreamShape s_shape_cut{StreamShape::monotone};   // the shape the current cut used
  std::vector<WindowStats> w_stats{};   // one per window, built by stream_init
  size_t scale{0};
  size_t edge_factor{0};
  bool from_rmat{false};

  // lookup: a fixed query set and its known answer. See graph_source.h.
  std::unique_ptr<rmm::device_uvector<vertex_t>> q_srcs{};
  std::unique_ptr<rmm::device_uvector<vertex_t>> q_dsts{};
  // NOTE: q_want used to BE the answer. It is now a cache of the answer at
  // one window, rematerialized from q_arrive whenever q_want_w changes, since
  // a batch query's answer depends on whether its window has landed.
  std::unique_ptr<rmm::device_uvector<uint8_t>> q_want{};
  // The first window at which the query is present: -1 for a base hit, which
  // is there before window 0 runs, the arrival window for a batch hit, and
  // kNeverArrives for a miss. Presence at window w is the single comparison
  // q_arrive[i] <= w, with no branch and no per-window storage.
  std::unique_ptr<rmm::device_uvector<int32_t>> q_arrive{};
  std::vector<vertex_t> h_q_srcs{};
  std::vector<vertex_t> h_q_dsts{};
  std::vector<uint8_t> h_q_want{};
  std::vector<int64_t> q_expect{};   // per window, the count of arrive <= w
  int64_t q_n_base{0};
  int64_t q_n_batch{0};
  int q_want_w{-2};                  // which window q_want currently holds

  // deletion: one flat plan laid out on the SAME window boundaries as the
  // stream, so plan window j is window_begin[j] .. window_begin[j+1] and
  // pipeline window w reads plan window w - lag. See graph_source.h.
  std::unique_ptr<rmm::device_uvector<vertex_t>> x_srcs{};
  std::unique_ptr<rmm::device_uvector<vertex_t>> x_dsts{};
  std::unique_ptr<rmm::device_uvector<uint8_t>> x_want{};
  std::vector<vertex_t> h_x_srcs{};
  std::vector<vertex_t> h_x_dsts{};
  std::vector<uint8_t> h_x_want{};
  std::vector<int64_t> x_removed{};  // per plan window, the count of want == 1
  int delete_lag{0};

  // WHICH BASE EDGES THE EXPIRY PLAN WILL TAKE, kept so that a query set can
  // avoid them. A base hit is recorded as present at every window, which is
  // true while nothing is deleted and false the moment an expiry runs: the
  // same pair could be drawn as a hit and then expired, and the lookup's own
  // correctness gate would report the resulting miss as `wrong`. x_expires is
  // the mask over base positions and x_safe is the complement, compacted, so
  // a draw can index it directly instead of rejecting. Both are built by
  // delete_init and are empty until it has run, which is why query_init has
  // to run after it and not before. See graph_source.h.
  std::unique_ptr<rmm::device_uvector<uint8_t>> x_expires{};
  std::unique_ptr<rmm::device_uvector<int64_t>> x_safe{};
};

namespace {

void finish(Source* src, bool do_symmetrize)
{
  auto& handle = *src->handle;
  if (do_symmetrize) { symmetrize(handle, *src->srcs, *src->dsts); }
  canonicalize(handle, *src->srcs, *src->dsts);
}

}  // namespace

Source* create_rmat(int scale, int edge_factor, int device_id, bool do_symmetrize)
{
  auto* src = new Source(device_id);
  cugraph::test::Rmat_Usecase usecase(static_cast<size_t>(scale),
                                      static_cast<size_t>(edge_factor),
                                      0.57,
                                      0.19,
                                      0.19,
                                      0 /* base_seed */,
                                      true /* undirected */,
                                      false /* scramble_vertex_ids */);

  auto [s, d, n] = usecase.construct_edgelist<vertex_t>(*src->handle);
  src->srcs = std::make_unique<rmm::device_uvector<vertex_t>>(std::move(s));
  src->dsts = std::make_unique<rmm::device_uvector<vertex_t>>(std::move(d));
  src->num_vertices = n;
  src->label        = usecase.label();
  src->scale        = static_cast<size_t>(scale);
  src->edge_factor  = static_cast<size_t>(edge_factor);
  src->from_rmat    = true;
  finish(src, do_symmetrize);
  return src;
}

Source* create_from_file(char const* path, int device_id, bool do_symmetrize)
{
  auto* src     = new Source(device_id);
  auto& handle  = *src->handle;
  auto const in = file::read(std::string{path});

  src->srcs = std::make_unique<rmm::device_uvector<vertex_t>>(in.srcs.size(), handle.get_stream());
  src->dsts = std::make_unique<rmm::device_uvector<vertex_t>>(in.dsts.size(), handle.get_stream());
  raft::update_device(src->srcs->data(), in.srcs.data(), in.srcs.size(), handle.get_stream());
  raft::update_device(src->dsts->data(), in.dsts.data(), in.dsts.size(), handle.get_stream());
  src->num_vertices = in.num_vertices;

  std::string stem{path};
  auto const slash = stem.find_last_of('/');
  if (slash != std::string::npos) { stem = stem.substr(slash + 1); }
  src->label = stem + " [" + in.format + "]";

  finish(src, do_symmetrize);
  return src;
}

void destroy(Source* src) { delete src; }

EdgeList edges(Source* src)
{
  EdgeList out;
  out.d_srcs       = src->srcs->data();
  out.d_dsts       = src->dsts->data();
  out.num_edges    = static_cast<int64_t>(src->srcs->size());
  out.num_vertices = src->num_vertices;
  return out;
}

EdgeList host_edges(Source* src)
{
  auto out = edges(src);
  if (src->h_srcs.empty()) {
    auto& handle = *src->handle;
    src->h_srcs.resize(src->srcs->size());
    src->h_dsts.resize(src->dsts->size());
    raft::update_host(
      src->h_srcs.data(), src->srcs->data(), src->srcs->size(), handle.get_stream());
    raft::update_host(
      src->h_dsts.data(), src->dsts->data(), src->dsts->size(), handle.get_stream());
    handle.sync_stream();
  }
  out.h_srcs = src->h_srcs.data();
  out.h_dsts = src->h_dsts.data();
  return out;
}

Csr device_csr(Source* src)
{
  auto& handle = *src->handle;
  if (!src->d_offsets) {
    // The list is already sorted by (src, dst), so the offsets are the lower
    // bound of each vertex id in the source column.
    src->d_offsets = std::make_unique<rmm::device_uvector<vertex_t>>(
      static_cast<size_t>(src->num_vertices) + 1, handle.get_stream());
    thrust::lower_bound(handle.get_thrust_policy(),
                        src->srcs->begin(),
                        src->srcs->end(),
                        thrust::make_counting_iterator(vertex_t{0}),
                        thrust::make_counting_iterator(src->num_vertices + 1),
                        src->d_offsets->begin());
    handle.sync_stream();
  }
  return Csr{src->d_offsets->data(),
             src->dsts->data(),
             src->num_vertices,
             static_cast<int64_t>(src->dsts->size())};
}

Csr host_csr(Source* src)
{
  auto const d = device_csr(src);
  auto const h = host_edges(src);
  if (src->h_offsets.empty()) {
    auto& handle = *src->handle;
    src->h_offsets.resize(static_cast<size_t>(src->num_vertices) + 1);
    raft::update_host(
      src->h_offsets.data(), d.offsets, src->h_offsets.size(), handle.get_stream());
    handle.sync_stream();
  }
  return Csr{src->h_offsets.data(), h.h_dsts, d.num_vertices, d.num_edges};
}

namespace {

// Remove from (bs, bd) every pair that already appears in (as, ad). Both are
// sorted by (src, dst) on entry, which canonicalize guarantees.
void difference(raft::handle_t const& handle,
                rmm::device_uvector<vertex_t> const& as,
                rmm::device_uvector<vertex_t> const& ad,
                rmm::device_uvector<vertex_t>& bs,
                rmm::device_uvector<vertex_t>& bd)
{
  auto policy = handle.get_thrust_policy();
  auto base   = thrust::make_zip_iterator(as.begin(), ad.begin());
  auto cand   = thrust::make_zip_iterator(bs.begin(), bd.begin());

  rmm::device_uvector<vertex_t> ks(bs.size(), handle.get_stream());
  rmm::device_uvector<vertex_t> kd(bd.size(), handle.get_stream());
  auto keep = thrust::make_zip_iterator(ks.begin(), kd.begin());

  auto const last = thrust::set_difference(
    policy, cand, cand + bs.size(), base, base + as.size(), keep);
  auto const n = static_cast<size_t>(thrust::distance(keep, last));
  ks.resize(n, handle.get_stream());
  kd.resize(n, handle.get_stream());
  handle.sync_stream();
  bs = std::move(ks);
  bd = std::move(kd);
}

/**
 * @brief A vertex drawn with probability proportional to its degree.
 *
 * The two endpoint arrays laid end to end contain each vertex exactly once per
 * incident edge, so a uniform index into them IS a degree-weighted vertex
 * draw. No prefix sum over degrees and no alias table, which is what makes
 * this affordable at every round of the rejection loop.
 *
 * Both arrays and not just srcs: the list is only symmetric when the caller
 * asked for it, so srcs alone weights a vertex by its out-degree. Spanning
 * both weights it by total degree either way.
 */
struct degree_draw_t {
  vertex_t const* srcs;
  vertex_t const* dsts;
  int64_t n;
  __device__ vertex_t operator()(float u) const
  {
    auto const span = 2 * n;
    auto i          = static_cast<int64_t>(u * static_cast<float>(span));
    if (i < 0) { i = 0; }
    if (i >= span) { i = span - 1; }
    return (i < n) ? srcs[i] : dsts[i - n];
  }
};

/**
 * @brief Generate `want` edges that are not in the base, both endpoints drawn
 * in proportion to degree.
 *
 * Rounds, because a degree-weighted draw collides with the base far more often
 * than the uniform one this replaced: hub-hub pairs are both drawn frequently
 * AND likely to already be edges, which is the same skew that makes the draw
 * worth doing. Each round oversamples, canonicalizes, removes anything already
 * in the base, removes anything an earlier round already accepted, and appends
 * what is left.
 *
 * THE LOOP ENDS ON LACK OF PROGRESS, NOT ON A ROUND COUNT. A round is capped
 * at kMaxPassEdges candidates so its temporaries stay bounded, which means a
 * large batch legitimately needs many rounds: 2.8 G edges, an 80% batch of
 * it-2004, cannot be reached in fewer than eleven even with nothing rejected.
 * A fixed budget would therefore fail on batch size while reporting it as
 * rejection. Stopping when a round accepts nothing separates the two, because
 * that is the condition that actually means the draw has nowhere left to go:
 * the graph is close to complete over the vertices with degree to draw them.
 *
 * Returns false rather than a short batch. A batch that silently
 * under-delivers would be reported under the percentage it failed to reach,
 * which is worse than a failure.
 */
bool generate_degree_weighted(raft::handle_t const& handle,
                              rmm::device_uvector<vertex_t> const& base_s,
                              rmm::device_uvector<vertex_t> const& base_d,
                              size_t want,
                              rmm::device_uvector<vertex_t>& bs,
                              rmm::device_uvector<vertex_t>& bd)
{
  auto const policy = handle.get_thrust_policy();
  auto const stream = handle.get_stream();
  auto const n_base = static_cast<int64_t>(base_s.size());
  if (n_base == 0 || want == 0) { return want == 0; }

  degree_draw_t const draw{base_s.data(), base_d.data(), n_base};

  for (unsigned round = 0; bs.size() < want; ++round) {
    auto const room  = want - bs.size();
    auto const trial = std::min<size_t>(room * 2 + 1024, kMaxPassEdges);
    auto const before = bs.size();

    rmm::device_uvector<float> ua(trial, stream);
    rmm::device_uvector<float> ub(trial, stream);
    raft::random::RngState rng{1u + 7919u * (round + 1u)};
    raft::random::uniform(handle, rng, ua.data(), trial, 0.0f, 1.0f);
    raft::random::uniform(handle, rng, ub.data(), trial, 0.0f, 1.0f);

    rmm::device_uvector<vertex_t> ts(trial, stream);
    rmm::device_uvector<vertex_t> td(trial, stream);
    thrust::transform(policy, ua.begin(), ua.end(), ts.begin(), draw);
    thrust::transform(policy, ub.begin(), ub.end(), td.begin(), draw);

    // Self loops and repeats out, then anything the base already holds, then
    // anything a previous round already took. The last one matters because
    // rounds are independent draws and the same pair can come up twice.
    canonicalize(handle, ts, td);
    difference(handle, base_s, base_d, ts, td);
    if (!bs.is_empty()) { difference(handle, bs, bd, ts, td); }
    if (ts.is_empty()) { return false; }

    auto const had = bs.size();
    bs.resize(had + ts.size(), stream);
    bd.resize(had + td.size(), stream);
    thrust::copy(policy, ts.begin(), ts.end(), bs.begin() + had);
    thrust::copy(policy, td.begin(), td.end(), bd.begin() + had);

    // difference needs both sides sorted by (src, dst), and the next round
    // differences against this, so the accumulator is kept sorted rather than
    // sorted on demand. Already unique: every appended pair was just proven
    // absent from it.
    auto pair = thrust::make_zip_iterator(bs.begin(), bd.begin());
    thrust::sort(policy, pair, pair + bs.size());
    handle.sync_stream();

    // A round that accepted nothing after differencing will accept nothing on
    // the next draw either, since the draw is stationary. Bail here rather
    // than spinning, and let the caller report how far it got.
    if (bs.size() == before) { return false; }
  }

  return true;
}

// Out-degree by major, one atomic per edge. Only the major is counted, since
// that is the side every selection and every window statistic is keyed on.
void out_degree(raft::handle_t const& handle,
                vertex_t const* srcs,
                int64_t n,
                rmm::device_uvector<int32_t>& deg)
{
  thrust::fill(handle.get_thrust_policy(), deg.begin(), deg.end(), 0);
  if (n <= 0) return;
  thrust::for_each(
    handle.get_thrust_policy(),
    thrust::make_counting_iterator(int64_t{0}),
    thrust::make_counting_iterator(n),
    [s = srcs, d = deg.data(), nv = static_cast<vertex_t>(deg.size())] __device__(int64_t i) {
      auto const u = s[i];
      if (u >= 0 && u < nv) { atomicAdd(d + u, 1); }
    });
}

}  // namespace

void set_batch_gamma(Source* src, double gamma)
{
  src->batch_gamma = (gamma > 0.0) ? gamma : 1.0;
}

BatchStats batch_stats(Source* src) { return src->b_stats; }

EdgeList insert_batch(Source* src, double fraction)
{
  auto& handle = *src->handle;

  if (!src->b_srcs || fraction > src->batch_fraction ||
      src->b_stats.gamma != src->batch_gamma) {
    auto const want =
      static_cast<size_t>(static_cast<double>(src->srcs->size()) * fraction);

    rmm::device_uvector<vertex_t> bs(0, handle.get_stream());
    rmm::device_uvector<vertex_t> bd(0, handle.get_stream());

    // HOW BIG A POOL THE SELECTION NEEDS. At gamma > 1 the weighted draw
    // further down has to select FROM something, so ask for more than will be
    // taken; at gamma <= 1 the prefix IS the batch and a pool is waste. The
    // cap is the base's own edge count, so at fraction 1.0 the pool equals
    // what is wanted and gamma necessarily degenerates to the shuffle: every
    // edge is in the batch, so there is nothing left to bias.
    auto const pool = (src->batch_gamma > 1.0)
                        ? std::min(want * 4 + 1024, src->srcs->size())
                        : want;

    if (src->from_rmat) {
      // Seed 1 against the base's seed 0: a different draw of the same
      // distribution, so the batch has the base's degree skew rather than a
      // uniform one, which is what makes the insertion cost representative.
      //
      // NOTE: this used to be ONE pass of seed 1, on the assumption that a
      // stream the size of the whole base always leaves enough after the
      // difference. It does not. Both streams are R-MAT with the same a, b
      // and c, so they overlap heavily, and at a large fraction the survivors
      // fall short of what was asked for. The old code took min(want, pool)
      // downstream and reported the smaller batch_E with no warning, which
      // made a short batch indistinguishable from an intended one. It now
      // loops over seeds the way the file path already loops over rounds.
      // The single pass it replaces was:
      //
      //   cugraph::test::Rmat_Usecase second(
      //     src->scale, src->edge_factor, 0.57, 0.19, 0.19, 1, true, false);
      //   auto [s, d, ignored] = second.construct_edgelist<vertex_t>(handle);
      //   bs = std::move(s);
      //   bd = std::move(d);
      //   canonicalize(handle, bs, bd);
      //   difference(handle, *src->srcs, *src->dsts, bs, bd);
      auto const policy = handle.get_thrust_policy();

      // SHARD THE PASS WHEN IT WOULD BE TOO BIG, decided on the number of edges
      // a full pass would draw -- the base's edge count -- against kMaxPassEdges,
      // never on the scale. When it exceeds the bound we cut each pass's
      // edge_factor so one pass is about kMaxPassEdges edges, which caps the
      // canonicalize/difference scratch to one shard. The same a, b, c and the
      // same seed sequence are used, so the draw is still R-MAT with the base's
      // skew; it is a DIFFERENT set of edges than one big pass would give.
      auto const full_pass_edges = src->srcs->size();
      bool const do_shard        = full_pass_edges > kMaxPassEdges;
      size_t const n_shard =
        do_shard ? (full_pass_edges + kMaxPassEdges - 1) / kMaxPassEdges : size_t{1};
      size_t const ef_pass =
        do_shard ? std::max<size_t>(size_t{1}, src->edge_factor / n_shard) : src->edge_factor;

      unsigned seed = 1;
      while (bs.size() < pool) {
        cugraph::test::Rmat_Usecase pass(
          src->scale, ef_pass, 0.57, 0.19, 0.19, seed, true, false);
        auto [s, d, ignored] = pass.construct_edgelist<vertex_t>(handle);
        rmm::device_uvector<vertex_t> ps = std::move(s);
        rmm::device_uvector<vertex_t> pd = std::move(d);
        canonicalize(handle, ps, pd);
        difference(handle, *src->srcs, *src->dsts, ps, pd);

        auto const before = bs.size();
        bs.resize(before + ps.size(), handle.get_stream());
        bd.resize(before + pd.size(), handle.get_stream());
        thrust::copy(policy, ps.begin(), ps.end(), bs.begin() + before);
        thrust::copy(policy, pd.begin(), pd.end(), bd.begin() + before);
        // FREE THE PASS BUFFERS BEFORE THE ACCUMULATOR SORT when sharding, so
        // the big transient is the accumulator's canonicalize alone rather than
        // that plus a live pass. No effect on the non-sharded path's result;
        // the pass buffers there die at scope end as before.
        if (do_shard) {
          ps.resize(0, handle.get_stream());
          ps.shrink_to_fit(handle.get_stream());
          pd.resize(0, handle.get_stream());
          pd.shrink_to_fit(handle.get_stream());
        }
        // Sorts and uniques, so a pair two passes both produced is kept once
        // and the accumulator stays a valid subtrahend for the next pass.
        canonicalize(handle, bs, bd);
        handle.sync_stream();

        if (bs.size() == before) {
          // A stationary draw that accepted nothing will accept nothing next
          // time either, so this is the end of what the generator can supply.
          std::fprintf(stderr,
                       "graph_source: the R-MAT batch draw stalled at %zu of the %zu edges a "
                       "%.3f%% batch needs on a base of %zu edges; seed %u added nothing new, so "
                       "no further seed will either\n",
                       bs.size(),
                       pool,
                       fraction * 100.0,
                       src->srcs->size(),
                       seed);
          std::abort();
        }
        ++seed;
      }
    } else {
      // A file has no second generator stream, so the batch is drawn from the
      // base's own degree distribution: both endpoints in proportion to
      // degree, which reproduces the one property the R-MAT draw above
      // supplies, namely that a vertex gains new edges in proportion to the
      // edges it already holds. The generator canonicalizes and differences
      // per round, so nothing more is needed here. See graph_source.h.
      //
      // The pool is sized above, the same way for both branches.
      if (!generate_degree_weighted(handle, *src->srcs, *src->dsts, pool, bs, bd)) {
        std::fprintf(stderr,
                     "graph_source: could only generate %zu of the %zu edges a %.3f%% batch "
                     "needs on a graph of %zu edges; the draw is rejecting almost everything, "
                     "which means the graph is close to complete\n",
                     bs.size(),
                     pool,
                     fraction * 100.0,
                     src->srcs->size());
        std::abort();
      }
    }

    // Shuffle before anyone takes a prefix of this.
    //
    // canonicalize sorts by (src, dst), so a prefix of the sorted array is
    // every edge of the lowest-numbered sources rather than a sample of the
    // graph. Measured at scale 22 before this was added: a 1% batch spanned
    // sources 7 to 22,059 and touched 19,140 distinct vertices, 0.46% of the
    // 4.2M in the graph, so every new edge piled onto a narrow contiguous
    // slice of the ID space. That is a different workload from the one
    // intended, and close to a worst case for per-vertex locking and for
    // reallocation, since the same few adjacency lists are hit over and over.
    //
    // A random permutation makes a prefix a uniform random sample of the
    // batch, which is also what the survey's model produces: it assigns each
    // edge a random timestamp and cuts the stream by time, so a batch is
    // spread across the whole vertex set.
    //
    // AND AT gamma > 1 THE SHUFFLE BECOMES A WEIGHTED DRAW. The prefix is
    // still a sample of the pool, only one that leans on hubs: see
    // set_batch_gamma in graph_source.h for the key and why it reduces to
    // this shuffle at gamma = 1. The gamma <= 1 branch is left exactly as it
    // was so that nothing already measured moves.
    if (src->batch_gamma <= 1.0) {
      rmm::device_uvector<uint32_t> key(bs.size(), handle.get_stream());
      raft::random::RngState shuffle_rng{11};
      raft::random::uniformInt(
        handle, shuffle_rng, key.data(), key.size(), uint32_t{0}, ~uint32_t{0});
      auto pair = thrust::make_zip_iterator(bs.begin(), bd.begin());
      thrust::sort_by_key(handle.get_thrust_policy(), key.begin(), key.end(), pair);
      handle.sync_stream();
    } else {
      rmm::device_uvector<int32_t> deg(static_cast<size_t>(src->num_vertices),
                                       handle.get_stream());
      out_degree(handle, src->srcs->data(), static_cast<int64_t>(src->srcs->size()), deg);

      rmm::device_uvector<float> key(bs.size(), handle.get_stream());
      raft::random::RngState shuffle_rng{11};
      raft::random::uniform(handle, shuffle_rng, key.data(), key.size(), 0.0f, 1.0f);

      thrust::for_each(handle.get_thrust_policy(),
                       thrust::make_counting_iterator(size_t{0}),
                       thrust::make_counting_iterator(bs.size()),
                       [k  = key.data(),
                        s  = bs.data(),
                        dg = deg.data(),
                        nv = static_cast<vertex_t>(src->num_vertices),
                        e  = static_cast<float>(src->batch_gamma - 1.0)] __device__(size_t i) {
                         auto const u  = s[i];
                         auto const d  = (u >= 0 && u < nv) ? dg[u] : 0;
                         auto const w  = powf(static_cast<float>(d) + 1.0f, e);
                         // raft draws on [0,1) and a zero would make every
                         // key zero regardless of weight.
                         auto const uu = fmaxf(k[i], 1.0e-7f);
                         k[i]          = powf(uu, 1.0f / w);
                       });

      // The LARGEST keys are the sample, so sort descending and let the
      // prefix below be the selection.
      auto pair = thrust::make_zip_iterator(bs.begin(), bd.begin());
      thrust::sort_by_key(
        handle.get_thrust_policy(), key.begin(), key.end(), pair, thrust::greater<float>{});
      handle.sync_stream();
    }

    src->b_srcs         = std::make_unique<rmm::device_uvector<vertex_t>>(std::move(bs));
    src->b_dsts         = std::make_unique<rmm::device_uvector<vertex_t>>(std::move(bd));
    src->batch_fraction = fraction;
    src->h_b_srcs.clear();
    src->h_b_dsts.clear();

    // DID THE LEAN ACTUALLY HAPPEN. The top 1% of vertices by BASE
    // out-degree is a set fixed before the batch is drawn, so the share of
    // the batch landing on it is comparable across gammas and across
    // datasets. Measured over the prefix this fraction asks for, which is
    // the batch the benchmark will actually insert.
    {
      auto const nv   = static_cast<size_t>(src->num_vertices);
      auto const take = std::min(want, src->b_srcs->size());

      rmm::device_uvector<int32_t> deg(nv, handle.get_stream());
      out_degree(handle, src->srcs->data(), static_cast<int64_t>(src->srcs->size()), deg);

      rmm::device_uvector<int32_t> sorted(nv, handle.get_stream());
      thrust::copy(handle.get_thrust_policy(), deg.begin(), deg.end(), sorted.begin());
      thrust::sort(
        handle.get_thrust_policy(), sorted.begin(), sorted.end(), thrust::greater<int32_t>{});

      auto const at = std::min(nv - 1, nv / 100);
      int32_t cutoff{0};
      raft::update_host(&cutoff, sorted.data() + at, 1, handle.get_stream());
      handle.sync_stream();
      if (cutoff < 1) cutoff = 1;

      auto const hits = thrust::count_if(
        handle.get_thrust_policy(),
        src->b_srcs->begin(),
        src->b_srcs->begin() + static_cast<int64_t>(take),
        [dg = deg.data(), nv = static_cast<vertex_t>(nv), cutoff] __device__(vertex_t u) {
          return u >= 0 && u < nv && dg[u] >= cutoff;
        });

      src->b_stats.edges              = static_cast<int64_t>(take);
      src->b_stats.gamma              = src->batch_gamma;
      src->b_stats.top1_cutoff_degree = cutoff;
      src->b_stats.top1_share =
        (take > 0) ? static_cast<double>(hits) / static_cast<double>(take) : 0.0;
    }
  }

  auto const want =
    static_cast<size_t>(static_cast<double>(src->srcs->size()) * fraction);

  // NOTE: the min() is kept, but a short pool is now a hard error rather than
  // a quietly smaller batch. Both draws above abort if they cannot reach the
  // pool size, so reaching here with fewer than `want` means the invariant
  // broke somewhere else and the run must not continue reporting a batch_E
  // that nobody asked for.
  if (src->b_srcs->size() < want) {
    std::fprintf(stderr,
                 "graph_source: the batch holds %zu edges but a %.3f%% batch of a %zu edge base "
                 "needs %zu; refusing to report a short batch as if it were the requested one\n",
                 src->b_srcs->size(),
                 fraction * 100.0,
                 src->srcs->size(),
                 want);
    std::abort();
  }

  EdgeList out;
  out.d_srcs       = src->b_srcs->data();
  out.d_dsts       = src->b_dsts->data();
  out.num_edges    = static_cast<int64_t>(std::min(want, src->b_srcs->size()));
  out.num_vertices = src->num_vertices;
  return out;
}

StreamOrder parse_stream_order(char const* s)
{
  return (s != nullptr && std::strcmp(s, "bursty") == 0) ? StreamOrder::bursty
                                                         : StreamOrder::uniform;
}

StreamShape parse_stream_shape(char const* s)
{
  return (s != nullptr && std::strcmp(s, "alternating") == 0) ? StreamShape::alternating
                                                             : StreamShape::monotone;
}

void set_stream_shape(Source* src, StreamShape shape) { src->stream_shape = shape; }

int stream_init(Source* src, double fraction, int n_windows, double hot, StreamOrder order)
{
  if (n_windows < 1) n_windows = 1;
  auto const shape = src->stream_shape;
  if (src->stream_fraction == fraction && src->stream_windows == n_windows &&
      src->stream_hot == hot && src->stream_order == order && src->s_shape_cut == shape) {
    return src->stream_windows;
  }

  auto& handle = *src->handle;
  auto const batch = insert_batch(src, fraction);
  auto const n     = static_cast<size_t>(batch.num_edges);

  // Give every edge a timestamp and sort by it. The timestamps themselves
  // are not kept, because only the ordering and the window boundaries
  // matter.
  //
  // `hot` bends the distribution. t = u^(1+hot) with u uniform on [0,1)
  // leaves t uniform at hot = 0 and pushes mass towards 0 as hot grows, so
  // early windows fill up and later ones thin out. That is the hot/quiet
  // split the survey generates by controlling its timestamp distribution.
  rmm::device_uvector<float> ts(n, handle.get_stream());
  raft::random::RngState rng{7};
  raft::random::uniform(handle, rng, ts.data(), n, 0.0f, 1.0f);

  // UNIFORM IS A SHUFFLE and the independent draw above already is one.
  // BURSTY REPLACES IT WITH A CORRELATED ONE, so that the edges landing in a
  // window share endpoints instead of being unrelated. See graph_source.h.
  if (order == StreamOrder::bursty) {
    // A vertex wakes at a random time and takes its edges with it, so an
    // edge arrives when its EARLIER endpoint wakes. A hub that wakes early
    // therefore delivers its whole neighbourhood in one burst, which is the
    // behaviour a shuffle cannot produce at any `hot`.
    rmm::device_uvector<float> act(static_cast<size_t>(src->num_vertices), handle.get_stream());
    raft::random::RngState rv{11};
    raft::random::uniform(handle, rv, act.data(), act.size(), 0.0f, 1.0f);

    // The jitter is what makes a burst a burst rather than an instant: a
    // hub's edges arrive close together but not all on the same tick, so
    // they can still straddle a window boundary. Small enough that the
    // correlation survives it.
    float constexpr jitter = 0.02f;

    thrust::for_each(handle.get_thrust_policy(),
                     thrust::make_counting_iterator(size_t{0}),
                     thrust::make_counting_iterator(n),
                     [a = act.data(), s = batch.d_srcs, d = batch.d_dsts, t = ts.data(), jitter,
                      nv = static_cast<vertex_t>(src->num_vertices)] __device__(size_t i) {
                       auto const u = s[i];
                       auto const v = d[i];
                       auto const au = (u >= 0 && u < nv) ? a[u] : 0.5f;
                       auto const av = (v >= 0 && v < nv) ? a[v] : 0.5f;
                       auto const m  = fminf(au, av);
                       // THE MINIMUM OF TWO UNIFORMS IS Beta(1,2), which on
                       // its own would pile mass into the early windows and
                       // read as a hot period nobody asked for. Pushing it
                       // back through that CDF, 1 - (1-m)^2, restores a
                       // uniform marginal, so the window SIZES stay even and
                       // `hot` remains the only thing that skews them.
                       auto const flat = 1.0f - (1.0f - m) * (1.0f - m);
                       t[i] = (1.0f - jitter) * flat + jitter * t[i];
                     });
  }

  if (hot > 0.0 && shape == StreamShape::monotone) {
    auto const e = 1.0f + static_cast<float>(hot);
    thrust::transform(handle.get_thrust_policy(), ts.begin(), ts.end(), ts.begin(),
                      [e] __device__(float u) { return powf(u, e); });
  } else if (hot > 0.0) {
    // ALTERNATING. Window i is given weight 1 + hot when i is even and 1
    // when it is odd, and t is pushed through the inverse CDF of those
    // weights, so an edge lands in window i with probability w_i / sum(w)
    // and inside [i/N, (i+1)/N) once it is there. The cut below is left
    // alone, since the boundaries are still the equal ones.
    //
    // Monotone in t on purpose: it relabels when a burst happens without
    // disturbing which edges travel together, so it composes with `order`.
    std::vector<float> h_cum(static_cast<size_t>(n_windows) + 1, 0.0f);
    {
      double total = 0.0;
      for (int i = 0; i < n_windows; ++i) total += (i % 2 == 0) ? (1.0 + hot) : 1.0;
      double acc = 0.0;
      for (int i = 0; i < n_windows; ++i) {
        h_cum[static_cast<size_t>(i)] = static_cast<float>(acc / total);
        acc += (i % 2 == 0) ? (1.0 + hot) : 1.0;
      }
      h_cum[static_cast<size_t>(n_windows)] = 1.0f;
    }
    rmm::device_uvector<float> cum(h_cum.size(), handle.get_stream());
    raft::update_device(cum.data(), h_cum.data(), h_cum.size(), handle.get_stream());

    thrust::transform(handle.get_thrust_policy(),
                     ts.begin(),
                     ts.end(),
                     ts.begin(),
                     [c = cum.data(), nw = n_windows] __device__(float u) {
                       // nw is a handful of windows, so a scan beats a
                       // search and needs no shared memory.
                       int i = 0;
                       while (i + 1 < nw && u >= c[i + 1]) ++i;
                       auto const lo = c[i];
                       auto const hi = c[i + 1];
                       auto const f  = (hi > lo) ? (u - lo) / (hi - lo) : 0.0f;
                       return (static_cast<float>(i) + fminf(f, 0.999999f)) /
                              static_cast<float>(nw);
                     });
  }

  rmm::device_uvector<vertex_t> ss(n, handle.get_stream());
  rmm::device_uvector<vertex_t> sd(n, handle.get_stream());
  thrust::copy(handle.get_thrust_policy(), batch.d_srcs, batch.d_srcs + n, ss.begin());
  thrust::copy(handle.get_thrust_policy(), batch.d_dsts, batch.d_dsts + n, sd.begin());
  auto zip = thrust::make_zip_iterator(ss.begin(), sd.begin());
  thrust::sort_by_key(handle.get_thrust_policy(), ts.begin(), ts.end(), zip);

  // Window w holds the edges whose timestamp lies in [w/N, (w+1)/N). Since
  // ts is now sorted, each boundary is a lower_bound.
  std::vector<int64_t> begin(static_cast<size_t>(n_windows) + 1, 0);
  rmm::device_uvector<float> cuts(static_cast<size_t>(n_windows) + 1, handle.get_stream());
  {
    std::vector<float> h_cuts(static_cast<size_t>(n_windows) + 1);
    for (int w = 0; w <= n_windows; ++w)
      h_cuts[static_cast<size_t>(w)] = static_cast<float>(w) / static_cast<float>(n_windows);
    raft::update_device(cuts.data(), h_cuts.data(), h_cuts.size(), handle.get_stream());
  }
  rmm::device_uvector<int64_t> pos(static_cast<size_t>(n_windows) + 1, handle.get_stream());
  thrust::lower_bound(handle.get_thrust_policy(), ts.begin(), ts.end(),
                      cuts.begin(), cuts.end(), pos.begin());
  raft::update_host(begin.data(), pos.data(), pos.size(), handle.get_stream());
  handle.sync_stream();
  begin.front() = 0;
  begin.back()  = static_cast<int64_t>(n);

  src->s_srcs = std::make_unique<rmm::device_uvector<vertex_t>>(std::move(ss));
  src->s_dsts = std::make_unique<rmm::device_uvector<vertex_t>>(std::move(sd));
  src->h_s_srcs.clear();
  src->h_s_dsts.clear();
  src->window_begin    = std::move(begin);
  src->stream_fraction = fraction;
  src->stream_windows  = n_windows;
  src->stream_hot      = hot;
  src->stream_order    = order;
  src->s_shape_cut     = shape;

  // WHAT EACH WINDOW ACTUALLY CONTAINS, measured once here rather than
  // asserted by the knob that produced it. See WindowStats in the header.
  // Run-length encoding a sorted copy of the window's majors gives the
  // distinct count and the largest run in one pass, and all of it is
  // outside every benchmark timer.
  src->w_stats.assign(static_cast<size_t>(n_windows), WindowStats{});
  {
    auto const policy = handle.get_thrust_policy();
    auto const mean   = (n_windows > 0) ? static_cast<double>(n) / n_windows : 0.0;

    // Sized to the LARGEST window, not to the whole batch, so the scratch
    // here cannot show up in the footprint the windows are measured against.
    size_t widest = 0;
    for (int w = 0; w < n_windows; ++w)
      widest = std::max(widest,
                        static_cast<size_t>(src->window_begin[static_cast<size_t>(w) + 1] -
                                            src->window_begin[static_cast<size_t>(w)]));

    rmm::device_uvector<vertex_t> key(widest, handle.get_stream());
    rmm::device_uvector<vertex_t> uniq(widest, handle.get_stream());
    rmm::device_uvector<int64_t> run(widest, handle.get_stream());

    for (int w = 0; w < n_windows; ++w) {
      auto const b  = src->window_begin[static_cast<size_t>(w)];
      auto const e  = src->window_begin[static_cast<size_t>(w) + 1];
      auto const cn = static_cast<size_t>(e - b);

      auto& st        = src->w_stats[static_cast<size_t>(w)];
      st.edges        = e - b;
      st.pct_of_batch = (n > 0) ? 100.0 * static_cast<double>(st.edges) / static_cast<double>(n)
                                : 0.0;
      st.period       = (static_cast<double>(st.edges) > mean) ? "hot" : "quiet";
      if (cn == 0) { continue; }

      thrust::copy(policy, src->s_srcs->begin() + b, src->s_srcs->begin() + e, key.begin());
      thrust::sort(policy, key.begin(), key.begin() + cn);
      auto const end = thrust::reduce_by_key(policy,
                                             key.begin(),
                                             key.begin() + cn,
                                             thrust::make_constant_iterator(int64_t{1}),
                                             uniq.begin(),
                                             run.begin());
      auto const nd = static_cast<int64_t>(thrust::distance(uniq.begin(), end.first));
      // thrust::reduce, not max_element: reduce returns the value on the
      // HOST, while max_element returns an iterator into device memory that
      // the host must not dereference.
      auto const top = (nd > 0) ? thrust::reduce(policy,
                                                 run.begin(),
                                                 run.begin() + nd,
                                                 int64_t{0},
                                                 thrust::maximum<int64_t>{})
                                : int64_t{0};

      st.distinct_srcs = nd;
      st.edges_per_src =
        (nd > 0) ? static_cast<double>(st.edges) / static_cast<double>(nd) : 0.0;
      st.top_src_share =
        (st.edges > 0) ? static_cast<double>(top) / static_cast<double>(st.edges) : 0.0;
    }
  }

  return n_windows;
}

WindowStats window_stats(Source* src, int w)
{
  if (w < 0 || w >= static_cast<int>(src->w_stats.size())) { return WindowStats{}; }
  return src->w_stats[static_cast<size_t>(w)];
}

EdgeList stream_window(Source* src, int w)
{
  EdgeList out;
  out.num_vertices = src->num_vertices;
  if (!src->s_srcs || w < 0 || w >= src->stream_windows) return out;
  auto const b = src->window_begin[static_cast<size_t>(w)];
  auto const e = src->window_begin[static_cast<size_t>(w) + 1];
  out.d_srcs    = src->s_srcs->data() + b;
  out.d_dsts    = src->s_dsts->data() + b;
  out.num_edges = e - b;
  return out;
}

EdgeList host_stream_window(Source* src, int w)
{
  auto out = stream_window(src, w);
  if (!src->s_srcs) return out;
  if (src->h_s_srcs.empty()) {
    auto& handle = *src->handle;
    auto const n = src->s_srcs->size();
    src->h_s_srcs.resize(n);
    src->h_s_dsts.resize(n);
    raft::update_host(src->h_s_srcs.data(), src->s_srcs->data(), n, handle.get_stream());
    raft::update_host(src->h_s_dsts.data(), src->s_dsts->data(), n, handle.get_stream());
    handle.sync_stream();
  }
  auto const b = src->window_begin[static_cast<size_t>(w)];
  out.h_srcs   = src->h_s_srcs.data() + b;
  out.h_dsts   = src->h_s_dsts.data() + b;
  return out;
}

EdgeList host_insert_batch(Source* src, double fraction)
{
  auto out = insert_batch(src, fraction);
  if (src->h_b_srcs.empty()) {
    auto& handle = *src->handle;
    src->h_b_srcs.resize(src->b_srcs->size());
    src->h_b_dsts.resize(src->b_dsts->size());
    raft::update_host(
      src->h_b_srcs.data(), src->b_srcs->data(), src->b_srcs->size(), handle.get_stream());
    raft::update_host(
      src->h_b_dsts.data(), src->b_dsts->data(), src->b_dsts->size(), handle.get_stream());
    handle.sync_stream();
  }
  out.h_srcs = src->h_b_srcs.data();
  out.h_dsts = src->h_b_dsts.data();
  return out;
}

char const* label(Source* src) { return src->label.c_str(); }

// ------------------------------------------------------------------ lookup
namespace {

__host__ __device__ inline uint64_t pack64(vertex_t s, vertex_t d)
{
  return (static_cast<uint64_t>(static_cast<uint32_t>(s)) << 32) |
         static_cast<uint64_t>(static_cast<uint32_t>(d));
}

struct pack_pair_t {
  __device__ uint64_t operator()(cuda::std::tuple<vertex_t, vertex_t> t) const
  {
    return pack64(cuda::std::get<0>(t), cuda::std::get<1>(t));
  }
};

// Uniform over [0, n) from a uniform float, which is what raft::random hands
// back. The bias of the truncation is 2^-24 of a bucket and irrelevant here.
struct to_vertex_t {
  int64_t nv;
  __device__ vertex_t operator()(float x) const
  {
    auto const i = static_cast<int64_t>(x * static_cast<float>(nv));
    return static_cast<vertex_t>((i < 0) ? 0 : ((i >= nv) ? (nv - 1) : i));
  }
};

struct to_index_t {
  int64_t n;
  __device__ int64_t operator()(float u) const
  {
    auto const i = static_cast<int64_t>(u * static_cast<float>(n));
    return (i < 0) ? 0 : ((i >= n) ? (n - 1) : i);
  }
};

// A miss never becomes present, so its arrival has to lose the comparison
// arrive <= w for every window a pipeline can reach.
constexpr int32_t k_never_arrives = 2147483647;

// Which window a stream index belongs to. The batch is stored permuted into
// stream order and window j is the half open range window_begin[j] ..
// window_begin[j+1], so the index IS the arrival time and no second lookup
// is needed. A linear scan rather than a binary search: the cut has one entry
// per window and a run has a handful, the same reason the alternating shape
// scans its own CDF.
struct window_of_t {
  int64_t const* beg;
  int nw;
  __device__ int32_t operator()(int64_t j) const
  {
    int i = 0;
    while (i + 1 < nw && j >= beg[i + 1]) { ++i; }
    return static_cast<int32_t>(i);
  }
};

}  // namespace

QueryFrom parse_query_from(char const* s)
{
  if (s == nullptr) { return QueryFrom::both; }
  if (std::strcmp(s, "base") == 0) { return QueryFrom::base; }
  if (std::strcmp(s, "batch") == 0) { return QueryFrom::batch; }
  return QueryFrom::both;
}

int64_t query_init(
  Source* src, QueryMix mix, QueryDraw draw, QueryFrom from, int64_t n_want, unsigned seed)
{
  auto& handle = *src->handle;
  auto const stream = handle.get_stream();
  auto const policy = handle.get_thrust_policy();

  if (n_want <= 0) { return 0; }

  // EVERY EDGE THE STRUCTURE WILL EVER HOLD, sorted, so a miss can be
  // verified absent from the base and from the whole batch at once. The batch
  // is the only thing inserted and nothing is deleted, so a pair absent from
  // this union is absent at every window of every percentage.
  auto const* d_bs = src->b_srcs.get();
  auto const* d_bd = src->b_dsts.get();

  auto const n_base  = static_cast<int64_t>(src->srcs->size());
  auto const n_batch = d_bs ? static_cast<int64_t>(d_bs->size()) : int64_t{0};
  rmm::device_uvector<uint64_t> ever(static_cast<size_t>(n_base + n_batch), stream);
  thrust::transform(policy,
                    thrust::make_zip_iterator(src->srcs->begin(), src->dsts->begin()),
                    thrust::make_zip_iterator(src->srcs->end(), src->dsts->end()),
                    ever.begin(),
                    pack_pair_t{});
  if (n_batch > 0) {
    thrust::transform(policy,
                      thrust::make_zip_iterator(d_bs->begin(), d_bd->begin()),
                      thrust::make_zip_iterator(d_bs->end(), d_bd->end()),
                      ever.begin() + n_base,
                      pack_pair_t{});
  }
  thrust::sort(policy, ever.begin(), ever.end());

  // THE BATCH CELLS NEED THE WINDOW CUT, so that a batch hit knows which
  // window makes it present. With no cut the whole set falls back to `base`,
  // which is the old behaviour exactly, rather than guessing an arrival.
  auto const n_plan    = src->s_srcs ? static_cast<int64_t>(src->s_srcs->size()) : int64_t{0};
  auto const nw        = src->stream_windows;
  auto const has_batch = (n_plan > 0 && nw > 0);
  if (!has_batch) { from = QueryFrom::base; }

  auto const n_hits   = (mix == QueryMix::misses) ? int64_t{0}
                        : (mix == QueryMix::hits) ? n_want
                                                  : (n_want / 2);
  auto const n_misses = n_want - n_hits;

  // FOUR CELLS, the answer axis crossed with the population axis. At mix
  // `mixed` and from `both` each is a quarter of the set, and either axis
  // alone collapses it to two cells or one.
  auto const from_batch = [from](int64_t n) {
    return (from == QueryFrom::base) ? int64_t{0} : (from == QueryFrom::batch) ? n : (n / 2);
  };
  auto const n_hits_batch   = from_batch(n_hits);
  auto const n_hits_base    = n_hits - n_hits_batch;
  auto const n_misses_batch = from_batch(n_misses);
  auto const n_misses_base  = n_misses - n_misses_batch;

  rmm::device_uvector<vertex_t> qs(static_cast<size_t>(n_want), stream);
  rmm::device_uvector<vertex_t> qd(static_cast<size_t>(n_want), stream);
  rmm::device_uvector<int32_t> arr(static_cast<size_t>(n_want), stream);

  // The cells are appended at a running cursor rather than written at fixed
  // offsets, so a miss cell that comes up short leaves no hole in the middle
  // of the set for the next cell to write past.
  int64_t have = 0;

  rmm::device_uvector<int64_t> wbeg(has_batch ? src->window_begin.size() : 0, stream);
  if (has_batch) {
    raft::update_device(wbeg.data(), src->window_begin.data(), src->window_begin.size(), stream);
  }

  // THE BATCH INDEXED BY MAJOR, built only when a vertex-uniform draw asks
  // for one and discarded with this call. The stream index rides along in
  // c_idx, so a hit reached through these offsets still knows its arrival.
  auto const need_csr =
    (draw == QueryDraw::vertex_uniform) && (n_hits_batch > 0 || n_misses_batch > 0);
  rmm::device_uvector<vertex_t> c_src(0, stream);
  rmm::device_uvector<vertex_t> c_dst(0, stream);
  rmm::device_uvector<int64_t> c_idx(0, stream);
  rmm::device_uvector<int64_t> c_off(0, stream);
  if (need_csr) {
    c_src.resize(static_cast<size_t>(n_plan), stream);
    c_dst.resize(static_cast<size_t>(n_plan), stream);
    c_idx.resize(static_cast<size_t>(n_plan), stream);
    c_off.resize(static_cast<size_t>(src->num_vertices) + 1, stream);
    thrust::copy(policy, src->s_srcs->begin(), src->s_srcs->end(), c_src.begin());
    thrust::copy(policy, src->s_dsts->begin(), src->s_dsts->end(), c_dst.begin());
    thrust::sequence(policy, c_idx.begin(), c_idx.end());
    thrust::sort_by_key(policy,
                        c_src.begin(),
                        c_src.end(),
                        thrust::make_zip_iterator(c_dst.begin(), c_idx.begin()));
    thrust::lower_bound(policy,
                        c_src.begin(),
                        c_src.end(),
                        thrust::make_counting_iterator(vertex_t{0}),
                        thrust::make_counting_iterator(src->num_vertices + 1),
                        c_off.begin());
  }

  // ONE CELL OF HITS, from the base list or from the stream-ordered batch.
  // The two differ only in which list they index and in what they record as
  // the arrival, so they share a body rather than being written twice.
  // THE BASE EDGES AN EXPIRY WILL TAKE, excluded from the hit cells. Empty
  // unless delete_init has run, in which case a base hit is drawn from the
  // complement and a hit stays a hit for the whole pipeline. Without this a
  // pair could be drawn as a base hit and then expired, and the per-window
  // answer below would call the resulting miss `wrong`.
  auto const* d_safe    = src->x_safe ? src->x_safe->data() : nullptr;
  auto const* d_expires = src->x_expires ? src->x_expires->data() : nullptr;
  auto const n_safe     = src->x_safe ? static_cast<int64_t>(src->x_safe->size()) : n_base;
  //
  // AT A COMPLETE TURNOVER THERE IS NO SUCH EDGE, and that is a property of
  // the protocol rather than a bug to work around: when the plan takes the
  // whole base, every base edge leaves at some window, so no pair drawn from
  // the base is present at every window and a base HIT cannot exist. The
  // three query sets that remain are all well defined at every window: a
  // batch hit, which the plan never touches because the plan draws only from
  // the base; a miss, which is a pair absent from the base and the whole
  // batch and so absent at every window; and any mix of those two. Raising
  // --windows does not help, since the plan's total is the stream's total
  // whatever it is cut into. Only lowering --pcts does, or asking for the
  // batch half instead.
  //
  // THE CHECK IS ON THE CELL AND NOT ON THE PLAN, because --lookup_from batch
  // and --lookup_mix misses ask for no base hit at all and have to keep
  // working at a complete turnover; keyed on the plan alone this refused them
  // too.
  if (n_hits_base > 0 && d_safe != nullptr && n_safe <= 0) {
    std::fprintf(stderr,
                 "graph_source: the expiry plan takes every one of the %zu base edges, so no "
                 "pair drawn from the base is present at every window and a base hit cannot "
                 "exist. Use --lookup_from batch, or --lookup_mix misses, or lower --pcts "
                 "below 100. Raising --windows does not help: the plan's total is the "
                 "stream's total however it is cut.\n",
                 static_cast<size_t>(n_base));
    std::abort();
  }

  auto hit_cell = [&](int64_t count, bool batch, unsigned s) {
    if (count <= 0) { return; }
    auto const nv = static_cast<int64_t>(src->num_vertices);
    auto const n_list = batch ? n_plan : n_base;

    // TWO INDEPENDENT STREAMS, sized and named rather than offset into one.
    // The vertex-uniform draw needs a second uniform per query, to pick an
    // edge within the chosen vertex, and slicing one buffer at an offset
    // that happened to be in bounds was a trap waiting for the next change.
    rmm::device_uvector<float> u_pick(static_cast<size_t>(count), stream);
    rmm::device_uvector<float> u_edge(static_cast<size_t>(count), stream);
    raft::random::RngState rng{s};
    raft::random::uniform(handle, rng, u_pick.data(), u_pick.size(), 0.0f, 1.0f);
    raft::random::uniform(handle, rng, u_edge.data(), u_edge.size(), 0.0f, 1.0f);

    rmm::device_uvector<int64_t> pick(static_cast<size_t>(count), stream);
    if (draw == QueryDraw::edge_uniform) {
      // An edge drawn uniformly weights its source by degree: hubs dominate.
      // On the batch that degree is the batch's own, so this cell inherits
      // whatever --batch_gamma concentrated the batch on.
      // On the base, the draw is over the SURVIVING positions rather than
      // over the whole list, which is one gather more and no rejection.
      auto const n_from = (!batch && d_safe != nullptr) ? n_safe : n_list;
      thrust::transform(policy, u_pick.begin(), u_pick.end(), pick.begin(), to_index_t{n_from});
      if (!batch && d_safe != nullptr) {
        thrust::transform(policy,
                          pick.begin(),
                          pick.end(),
                          pick.begin(),
                          [d_safe] __device__(int64_t k) { return d_safe[k]; });
      }
      auto const l_s = batch ? src->s_srcs->begin() : src->srcs->begin();
      auto const l_d = batch ? src->s_dsts->begin() : src->dsts->begin();
      thrust::gather(policy, pick.begin(), pick.end(), l_s, qs.begin() + have);
      thrust::gather(policy, pick.begin(), pick.end(), l_d, qd.begin() + have);
      if (batch) {
        thrust::transform(
          policy, pick.begin(), pick.end(), arr.begin() + have, window_of_t{wbeg.data(), nw});
      }
    } else {
      // A vertex drawn uniformly, then one of its own edges: the long tail
      // dominates instead. A vertex of degree 0 has no incident edge to ask
      // about, so it falls back to a uniform edge, which keeps the query set
      // full at the cost of a few degree-weighted entries.
      thrust::transform(policy, u_pick.begin(), u_pick.end(), pick.begin(), to_index_t{nv});
      // Through device_csr for the base, not src->d_offsets directly: the
      // offsets are built on first use, and a baseline that takes the edge
      // list and never asks for CSR reaches here with nothing built.
      auto const* b_off = batch ? c_off.data() : nullptr;
      auto const* v_off = batch ? nullptr : device_csr(src).offsets;
      auto const* e_s = batch ? c_src.data() : src->srcs->data();
      auto const* e_d = batch ? c_dst.data() : src->dsts->data();
      auto const* e_i = batch ? c_idx.data() : nullptr;
      auto const* r   = u_edge.data();
      thrust::for_each(policy,
                       thrust::make_counting_iterator(int64_t{0}),
                       thrust::make_counting_iterator(count),
                       [pick = pick.data(),
                        b_off,
                        v_off,
                        e_s,
                        e_d,
                        e_i,
                        r,
                        n_list,
                        beg = wbeg.data(),
                        nw,
                        skip = batch ? nullptr : d_expires,
                        safe = batch ? nullptr : d_safe,
                        n_safe,
                        out_s = qs.data() + have,
                        out_d = qd.data() + have,
                        out_a = arr.data() + have] __device__(int64_t i) {
                         auto const v  = pick[i];
                         auto const lo = b_off ? b_off[v] : static_cast<int64_t>(v_off[v]);
                         auto const hi = b_off ? b_off[v + 1] : static_cast<int64_t>(v_off[v + 1]);
                         auto const deg = hi - lo;
                         auto at =
                           (deg > 0)
                             ? (lo + static_cast<int64_t>(r[i] * static_cast<float>(deg)) % deg)
                             : (static_cast<int64_t>(r[i] * static_cast<float>(n_list)) % n_list);
                         // AN EXPIRING EDGE IS NOT A HIT. Walk this vertex's
                         // own range once for a survivor, which is bounded by
                         // its degree, and fall back to a uniform survivor
                         // anywhere when the whole vertex expires.
                         if (skip != nullptr && skip[at] != uint8_t{0}) {
                           auto found = int64_t{-1};
                           for (auto j = lo; j < hi; ++j) {
                             if (skip[j] == uint8_t{0}) { found = j; break; }
                           }
                           at = (found >= 0)
                                  ? found
                                  : safe[static_cast<int64_t>(r[i] * static_cast<float>(n_safe)) %
                                         n_safe];
                         }
                         out_s[i] = e_s[at];
                         out_d[i] = e_d[at];
                         if (e_i != nullptr) { out_a[i] = window_of_t{beg, nw}(e_i[at]); }
                       });
    }
    // A base hit is present before window 0 runs, so it arrives at -1 and
    // wins arrive <= w at every window including the state before the first.
    if (!batch) {
      thrust::fill(policy, arr.begin() + have, arr.begin() + have + count, int32_t{-1});
    }
    have += count;
  };

  // ONE CELL OF MISSES, drawn and then screened against `ever`. The major
  // follows the same draw as the hits of the same half, so each half's two
  // cells ask about the same class of vertex; only the minor is free.
  auto miss_cell = [&](int64_t count, bool batch, unsigned s) {
    if (count <= 0) { return; }
    auto const nv     = static_cast<int64_t>(src->num_vertices);
    auto const n_list = batch ? n_plan : n_base;
    auto const* l_s   = batch ? src->s_srcs->data() : src->srcs->data();

    // Oversample, screen, and keep every survivor up to the room left. R-MAT
    // at edge factor 16 fills a vanishing fraction of the pair space, so a
    // random pair collides with an existing edge rarely and one round
    // suffices; the loop exists for a dense graph, not for this one.
    int64_t got    = 0;
    unsigned round = 0;
    while (got < count && round < 8) {
      auto const room  = count - got;
      auto const trial = std::min<int64_t>(room * 2 + 1024, int64_t{1} << 26);

      rmm::device_uvector<float> ua(static_cast<size_t>(trial), stream);
      rmm::device_uvector<float> ub(static_cast<size_t>(trial), stream);
      raft::random::RngState r2{s + 7919u * (round + 1u)};
      raft::random::uniform(handle, r2, ua.data(), ua.size(), 0.0f, 1.0f);
      raft::random::uniform(handle, r2, ub.data(), ub.size(), 0.0f, 1.0f);

      rmm::device_uvector<vertex_t> t_s(static_cast<size_t>(trial), stream);
      rmm::device_uvector<vertex_t> t_d(static_cast<size_t>(trial), stream);
      if (draw == QueryDraw::edge_uniform) {
        rmm::device_uvector<int64_t> pick(static_cast<size_t>(trial), stream);
        thrust::transform(policy, ua.begin(), ua.end(), pick.begin(), to_index_t{n_list});
        thrust::gather(policy, pick.begin(), pick.end(), l_s, t_s.begin());
      } else if (!batch) {
        thrust::transform(policy, ua.begin(), ua.end(), t_s.begin(), to_vertex_t{nv});
      } else {
        // A uniform vertex, but restricted to one the batch actually touches
        // by falling back to a batch major when it touches none. Without the
        // fallback this cell would be identical to the base one, since a
        // uniform vertex id knows nothing about which half drew it.
        thrust::transform(policy, ua.begin(), ua.end(), t_s.begin(), to_vertex_t{nv});
        thrust::for_each(policy,
                         thrust::make_counting_iterator(int64_t{0}),
                         thrust::make_counting_iterator(trial),
                         [t = t_s.data(),
                          off = c_off.data(),
                          e_s = c_src.data(),
                          r   = ua.data(),
                          n_list] __device__(int64_t i) {
                           auto const v = t[i];
                           if (off[v + 1] - off[v] == 0) {
                             t[i] = e_s[static_cast<int64_t>(r[i] * static_cast<float>(n_list)) %
                                        n_list];
                           }
                         });
      }
      thrust::transform(policy, ub.begin(), ub.end(), t_d.begin(), to_vertex_t{nv});

      rmm::device_uvector<uint64_t> key(static_cast<size_t>(trial), stream);
      thrust::transform(policy,
                        thrust::make_zip_iterator(t_s.begin(), t_d.begin()),
                        thrust::make_zip_iterator(t_s.end(), t_d.end()),
                        key.begin(),
                        pack_pair_t{});
      rmm::device_uvector<uint8_t> present(static_cast<size_t>(trial), stream);
      thrust::binary_search(
        policy, ever.begin(), ever.end(), key.begin(), key.end(), present.begin());

      // A self loop is absent by construction, since canonicalize drops them,
      // but a structure may reject one rather than report it absent, so they
      // are screened out too. Compacted in place: copy_if over the zip with a
      // counting stencil, so the predicate reads the screen by index.
      rmm::device_uvector<vertex_t> k_s(static_cast<size_t>(trial), stream);
      rmm::device_uvector<vertex_t> k_d(static_cast<size_t>(trial), stream);
      auto const out_begin = thrust::make_zip_iterator(k_s.begin(), k_d.begin());
      auto const out_end   = thrust::copy_if(
        policy,
        thrust::make_zip_iterator(t_s.begin(), t_d.begin()),
        thrust::make_zip_iterator(t_s.end(), t_d.end()),
        thrust::make_counting_iterator(int64_t{0}),
        out_begin,
        [scr = present.data(), a = t_s.data(), b = t_d.data()] __device__(int64_t i) {
          return scr[i] == uint8_t{0} && a[i] != b[i];
        });
      auto const survived = static_cast<int64_t>(thrust::distance(out_begin, out_end));
      auto const take     = std::min<int64_t>(survived, room);

      thrust::copy(policy, k_s.begin(), k_s.begin() + take, qs.begin() + have);
      thrust::copy(policy, k_d.begin(), k_d.begin() + take, qd.begin() + have);
      thrust::fill(policy, arr.begin() + have, arr.begin() + have + take, k_never_arrives);
      have += take;
      got += take;
      ++round;
    }
  };

  // SEPARATE SEEDS PER CELL, so that adding a cell or changing a split does
  // not reshuffle the pairs the other cells drew. A hit cell always produces
  // exactly what it was asked for; only a miss cell can come up short, so
  // only those two are measured rather than assumed.
  hit_cell(n_hits_base, false, seed);
  hit_cell(n_hits_batch, true, seed + 15485863u);
  miss_cell(n_misses_base, false, seed);
  auto const after_base_misses = have;
  miss_cell(n_misses_batch, true, seed + 32452843u);
  auto const n_miss_batch_got = have - after_base_misses;

  // ONE SOURCE OF TRUTH FOR THE COUNT. If a miss cell came up short the set
  // is shorter than asked for, and the three buffers are trimmed to match
  // before they are stored, so queries() and the returned count can never
  // disagree. Previously the count was trimmed and the buffers were not.
  auto const n_have = have;
  if (n_have == 0) { return 0; }
  qs.resize(static_cast<size_t>(n_have), stream);
  qd.resize(static_cast<size_t>(n_have), stream);
  arr.resize(static_cast<size_t>(n_have), stream);

  // INTERLEAVED, not concatenated. A set laid out as one cell after another
  // gives every warp a uniform answer and a uniform population, which hides
  // both the divergence a mixed workload causes and the difference in probe
  // depth between a base edge and one the pipeline just wrote.
  if ((mix == QueryMix::mixed || from == QueryFrom::both) && n_have > 1) {
    rmm::device_uvector<float> ord(static_cast<size_t>(n_have), stream);
    raft::random::RngState r3{seed + 104729u};
    raft::random::uniform(handle, r3, ord.data(), ord.size(), 0.0f, 1.0f);
    thrust::sort_by_key(policy,
                        ord.begin(),
                        ord.end(),
                        thrust::make_zip_iterator(qs.begin(), qd.begin(), arr.begin()));
  }

  // HOW MANY ARE PRESENT AT EACH WINDOW, counted once here on the host so a
  // bench reports the number its result is checked against without a
  // reduction per window. Entry w is the count of arrive <= w, and entry 0 of
  // the vector is the state before any window has landed.
  std::vector<int32_t> h_arr(static_cast<size_t>(n_have));
  raft::update_host(h_arr.data(), arr.data(), static_cast<size_t>(n_have), stream);
  handle.sync_stream();
  auto const n_slots = static_cast<size_t>((nw > 0 ? nw : 0)) + 1;
  src->q_expect.assign(n_slots, 0);
  src->q_n_base  = 0;
  src->q_n_batch = 0;
  for (auto const a : h_arr) {
    if (a == k_never_arrives) {
      // A miss belongs to whichever half drew its major, which the arrival
      // cannot say, so the populations are counted from the cell sizes
      // below rather than from here.
    } else if (a < 0) {
      for (size_t k = 0; k < n_slots; ++k) { ++src->q_expect[k]; }
    } else {
      for (size_t k = static_cast<size_t>(a) + 1; k < n_slots; ++k) { ++src->q_expect[k]; }
    }
  }
  src->q_n_batch = n_hits_batch + n_miss_batch_got;
  src->q_n_base  = n_have - src->q_n_batch;

  src->q_srcs   = std::make_unique<rmm::device_uvector<vertex_t>>(std::move(qs));
  src->q_dsts   = std::make_unique<rmm::device_uvector<vertex_t>>(std::move(qd));
  src->q_arrive = std::make_unique<rmm::device_uvector<int32_t>>(std::move(arr));
  src->q_want   = std::make_unique<rmm::device_uvector<uint8_t>>(static_cast<size_t>(n_have),
                                                               stream);
  src->q_want_w = -2;
  src->h_q_srcs.clear();
  src->h_q_dsts.clear();
  src->h_q_want.clear();
  return n_have;
}

EdgeList queries(Source* src)
{
  EdgeList out;
  if (!src->q_srcs) { return out; }
  out.d_srcs      = src->q_srcs->data();
  out.d_dsts      = src->q_dsts->data();
  out.num_edges   = static_cast<int64_t>(src->q_srcs->size());
  out.num_vertices = src->num_vertices;
  return out;
}

EdgeList host_queries(Source* src)
{
  auto out = queries(src);
  if (!src->q_srcs) { return out; }
  if (src->h_q_srcs.empty()) {
    auto& handle = *src->handle;
    src->h_q_srcs.resize(src->q_srcs->size());
    src->h_q_dsts.resize(src->q_dsts->size());
    raft::update_host(
      src->h_q_srcs.data(), src->q_srcs->data(), src->q_srcs->size(), handle.get_stream());
    raft::update_host(
      src->h_q_dsts.data(), src->q_dsts->data(), src->q_dsts->size(), handle.get_stream());
    handle.sync_stream();
  }
  out.h_srcs = src->h_q_srcs.data();
  out.h_dsts = src->h_q_dsts.data();
  return out;
}

int64_t query_base_count(Source* src) { return src->q_n_base; }
int64_t query_batch_count(Source* src) { return src->q_n_batch; }

uint8_t const* query_expected(Source* src, int w)
{
  if (!src->q_arrive) { return nullptr; }
  if (src->q_want_w == w) { return src->q_want->data(); }

  auto& handle = *src->handle;
  thrust::transform(handle.get_thrust_policy(),
                    src->q_arrive->begin(),
                    src->q_arrive->end(),
                    src->q_want->begin(),
                    [w] __device__(int32_t a) {
                      return (a <= w) ? uint8_t{1} : uint8_t{0};
                    });
  handle.sync_stream();
  src->q_want_w = w;
  src->h_q_want.clear();
  return src->q_want->data();
}

uint8_t const* host_query_expected(Source* src, int w)
{
  auto const* d = query_expected(src, w);
  if (d == nullptr) { return nullptr; }
  if (src->h_q_want.empty()) {
    auto& handle = *src->handle;
    src->h_q_want.resize(src->q_want->size());
    raft::update_host(
      src->h_q_want.data(), src->q_want->data(), src->q_want->size(), handle.get_stream());
    handle.sync_stream();
  }
  return src->h_q_want.data();
}

int64_t query_expected_count(Source* src, int w)
{
  // Slot 0 is the state before any window has landed, so window w reads w+1.
  auto const k = static_cast<size_t>(w + 1);
  return (k < src->q_expect.size()) ? src->q_expect[k] : int64_t{-1};
}

// ---------------------------------------------------------------- deletion
namespace {

/// Every edge the structure will ever hold, packed and sorted, so a pair can
/// be screened absent from the base and the whole batch in one search. The
/// same union query_init builds, and for the same reason: the batch is the
/// only thing inserted, so a pair absent from it is absent at every window.
rmm::device_uvector<uint64_t> ever_present(Source* src)
{
  auto& handle      = *src->handle;
  auto const stream = handle.get_stream();
  auto const policy = handle.get_thrust_policy();

  auto const* d_bs   = src->b_srcs.get();
  auto const* d_bd   = src->b_dsts.get();
  auto const n_base  = static_cast<int64_t>(src->srcs->size());
  auto const n_batch = d_bs ? static_cast<int64_t>(d_bs->size()) : int64_t{0};

  rmm::device_uvector<uint64_t> ever(static_cast<size_t>(n_base + n_batch), stream);
  thrust::transform(policy,
                    thrust::make_zip_iterator(src->srcs->begin(), src->dsts->begin()),
                    thrust::make_zip_iterator(src->srcs->end(), src->dsts->end()),
                    ever.begin(),
                    pack_pair_t{});
  if (n_batch > 0) {
    thrust::transform(policy,
                      thrust::make_zip_iterator(d_bs->begin(), d_bd->begin()),
                      thrust::make_zip_iterator(d_bs->end(), d_bd->end()),
                      ever.begin() + n_base,
                      pack_pair_t{});
  }
  thrust::sort(policy, ever.begin(), ever.end());
  return ever;
}

/// @p n pairs that are in neither the base nor the batch, and are not self
/// loops. Oversample, screen against @p ever, keep the survivors, repeat while
/// short. The majors are drawn from the edge list so that a miss asks about the
/// same class of vertex a hit does; only the minor is free.
///
/// Returns how many were actually produced, which is fewer than @p n only on a
/// graph dense enough that random pairs keep colliding.
int64_t draw_absent(Source* src,
                    int64_t n,
                    unsigned seed,
                    rmm::device_uvector<uint64_t> const& ever,
                    rmm::device_uvector<vertex_t>& out_s,
                    rmm::device_uvector<vertex_t>& out_d)
{
  auto& handle      = *src->handle;
  auto const stream = handle.get_stream();
  auto const policy = handle.get_thrust_policy();
  if (n <= 0) { return 0; }

  auto const n_base = static_cast<int64_t>(src->srcs->size());
  auto const nv     = static_cast<int64_t>(src->num_vertices);

  int64_t have   = 0;
  unsigned round = 0;
  while (have < n && round < 8) {
    auto const room  = n - have;
    auto const trial = std::min<int64_t>(room * 2 + 1024, int64_t{1} << 26);

    rmm::device_uvector<float> ua(static_cast<size_t>(trial), stream);
    rmm::device_uvector<float> ub(static_cast<size_t>(trial), stream);
    raft::random::RngState r2{seed + 7919u * (round + 1u)};
    raft::random::uniform(handle, r2, ua.data(), ua.size(), 0.0f, 1.0f);
    raft::random::uniform(handle, r2, ub.data(), ub.size(), 0.0f, 1.0f);

    rmm::device_uvector<vertex_t> t_s(static_cast<size_t>(trial), stream);
    rmm::device_uvector<vertex_t> t_d(static_cast<size_t>(trial), stream);
    rmm::device_uvector<int64_t> pick(static_cast<size_t>(trial), stream);
    thrust::transform(policy, ua.begin(), ua.end(), pick.begin(), to_index_t{n_base});
    thrust::gather(policy, pick.begin(), pick.end(), src->srcs->begin(), t_s.begin());
    thrust::transform(policy, ub.begin(), ub.end(), t_d.begin(), to_vertex_t{nv});

    rmm::device_uvector<uint64_t> key(static_cast<size_t>(trial), stream);
    thrust::transform(policy,
                      thrust::make_zip_iterator(t_s.begin(), t_d.begin()),
                      thrust::make_zip_iterator(t_s.end(), t_d.end()),
                      key.begin(),
                      pack_pair_t{});
    rmm::device_uvector<uint8_t> present(static_cast<size_t>(trial), stream);
    thrust::binary_search(
      policy, ever.begin(), ever.end(), key.begin(), key.end(), present.begin());

    rmm::device_uvector<vertex_t> k_s(static_cast<size_t>(trial), stream);
    rmm::device_uvector<vertex_t> k_d(static_cast<size_t>(trial), stream);
    auto const out_begin = thrust::make_zip_iterator(k_s.begin(), k_d.begin());
    auto const out_end   = thrust::copy_if(
      policy,
      thrust::make_zip_iterator(t_s.begin(), t_d.begin()),
      thrust::make_zip_iterator(t_s.end(), t_d.end()),
      thrust::make_counting_iterator(int64_t{0}),
      out_begin,
      [scr = present.data(), a = t_s.data(), b = t_d.data()] __device__(int64_t i) {
        return scr[i] == uint8_t{0} && a[i] != b[i];
      });
    auto const survived = static_cast<int64_t>(thrust::distance(out_begin, out_end));
    auto const take     = std::min<int64_t>(survived, room);

    thrust::copy(policy, k_s.begin(), k_s.begin() + take, out_s.begin() + have);
    thrust::copy(policy, k_d.begin(), k_d.begin() + take, out_d.begin() + have);
    have += take;
    ++round;
  }
  return have;
}

}  // namespace

int delete_init(Source* src, DeleteFrom from, QueryMix mix, int lag, unsigned seed)
{
  auto& handle      = *src->handle;
  auto const stream = handle.get_stream();
  auto const policy = handle.get_thrust_policy();

  // The plan rides the stream's window cut, so stream_init has to have run.
  if (!src->s_srcs || src->stream_windows < 1) { return 0; }
  if (lag < 0) { lag = 0; }

  auto const n_plan = static_cast<int64_t>(src->s_srcs->size());
  auto const n_base = static_cast<int64_t>(src->srcs->size());
  if (n_plan <= 0) { return 0; }

  rmm::device_uvector<vertex_t> xs(static_cast<size_t>(n_plan), stream);
  rmm::device_uvector<vertex_t> xd(static_cast<size_t>(n_plan), stream);
  rmm::device_uvector<uint8_t> xw(static_cast<size_t>(n_plan), stream);

  // THE PRESENT HALF. Slot i takes the batch edge the stream would insert at
  // that same position, or a base edge, or alternates. The base draw reads a
  // PERMUTATION of the base rather than a prefix of it: the base list is
  // canonically sorted, so consecutive slices would delete a sorted run and
  // measure locality the workload never has. Capped at n_base, which only
  // binds if the batch is larger than the graph.
  {
    thrust::copy(policy, src->s_srcs->begin(), src->s_srcs->end(), xs.begin());
    thrust::copy(policy, src->s_dsts->begin(), src->s_dsts->end(), xd.begin());
  }
  if (from != DeleteFrom::batch) {
    rmm::device_uvector<int64_t> perm(static_cast<size_t>(n_base), stream);
    thrust::sequence(policy, perm.begin(), perm.end(), int64_t{0});
    {
      rmm::device_uvector<float> key(static_cast<size_t>(n_base), stream);
      raft::random::RngState rp{seed + 6151u};
      raft::random::uniform(handle, rp, key.data(), key.size(), 0.0f, 1.0f);
      thrust::sort_by_key(policy, key.begin(), key.end(), perm.begin());
    }
    auto const alternate = (from == DeleteFrom::mixed);
    thrust::for_each(policy,
                     thrust::make_counting_iterator(int64_t{0}),
                     thrust::make_counting_iterator(n_plan),
                     [p = perm.data(), e_s = src->srcs->data(), e_d = src->dsts->data(),
                      o_s = xs.data(), o_d = xd.data(), n_base, alternate] __device__(int64_t i) {
                       if (alternate && ((i & 1) == 0)) { return; }
                       auto const at = p[i % n_base];
                       o_s[i]        = e_s[at];
                       o_d[i]        = e_d[at];
                     });

    // THE SAME INDICES, RECORDED RATHER THAN RECOMPUTED, so a query set drawn
    // after this call can avoid asking about an edge this plan will take. The
    // mask is over base positions and the base list is canonically sorted, so
    // a position here is also a position in the CSR a vertex-uniform draw
    // walks. See the note on x_expires.
    auto expires = std::make_unique<rmm::device_uvector<uint8_t>>(
      static_cast<size_t>(n_base), stream);
    thrust::fill(policy, expires->begin(), expires->end(), uint8_t{0});
    thrust::for_each(policy,
                     thrust::make_counting_iterator(int64_t{0}),
                     thrust::make_counting_iterator(n_plan),
                     [p = perm.data(), m = expires->data(), n_base, alternate] __device__(
                       int64_t i) {
                       if (alternate && ((i & 1) == 0)) { return; }
                       m[p[i % n_base]] = uint8_t{1};
                     });

    auto safe = std::make_unique<rmm::device_uvector<int64_t>>(
      static_cast<size_t>(n_base), stream);
    auto const end = thrust::copy_if(policy,
                                     thrust::make_counting_iterator(int64_t{0}),
                                     thrust::make_counting_iterator(n_base),
                                     expires->begin(),
                                     safe->begin(),
                                     [] __device__(uint8_t m) { return m == uint8_t{0}; });
    safe->resize(static_cast<size_t>(thrust::distance(safe->begin(), end)), stream);
    handle.sync_stream();
    src->x_expires = std::move(expires);
    src->x_safe    = std::move(safe);
  }
  thrust::fill(policy, xw.begin(), xw.end(), uint8_t{1});

  // THE ABSENT HALF, overwriting slots rather than appending, so a window's
  // size is the same whatever the mix and the insert and delete volumes stay
  // matched. `misses` takes every slot, `mixed` takes every other one.
  if (mix != QueryMix::hits) {
    auto const stride = (mix == QueryMix::misses) ? int64_t{1} : int64_t{2};
    auto const n_miss = (n_plan + stride - 1) / stride;

    auto const ever = ever_present(src);
    rmm::device_uvector<vertex_t> ms(static_cast<size_t>(n_miss), stream);
    rmm::device_uvector<vertex_t> md(static_cast<size_t>(n_miss), stream);
    auto const got = draw_absent(src, n_miss, seed, ever, ms, md);

    thrust::for_each(policy,
                     thrust::make_counting_iterator(int64_t{0}),
                     thrust::make_counting_iterator(got),
                     [a = ms.data(), b = md.data(), o_s = xs.data(), o_d = xd.data(),
                      o_w = xw.data(), stride, n_plan] __device__(int64_t k) {
                       auto const i = k * stride;
                       if (i >= n_plan) { return; }
                       o_s[i] = a[k];
                       o_d[i] = b[k];
                       o_w[i] = uint8_t{0};
                     });
  }

  // How many of each plan window are present, counted once here so a
  // baseline's reported removal count has an exact number to be checked
  // against without a reduction per window at run time.
  std::vector<uint8_t> h_w(static_cast<size_t>(n_plan));
  raft::update_host(h_w.data(), xw.data(), static_cast<size_t>(n_plan), stream);
  handle.sync_stream();
  std::vector<int64_t> removed(static_cast<size_t>(src->stream_windows), 0);
  for (int j = 0; j < src->stream_windows; ++j) {
    auto const b = src->window_begin[static_cast<size_t>(j)];
    auto const e = src->window_begin[static_cast<size_t>(j) + 1];
    int64_t n    = 0;
    for (auto i = b; i < e; ++i) { n += (h_w[static_cast<size_t>(i)] != 0) ? 1 : 0; }
    removed[static_cast<size_t>(j)] = n;
  }

  src->x_srcs = std::make_unique<rmm::device_uvector<vertex_t>>(std::move(xs));
  src->x_dsts = std::make_unique<rmm::device_uvector<vertex_t>>(std::move(xd));
  src->x_want = std::make_unique<rmm::device_uvector<uint8_t>>(std::move(xw));
  src->h_x_srcs.clear();
  src->h_x_dsts.clear();
  src->h_x_want.clear();
  src->x_removed  = std::move(removed);
  src->delete_lag = lag;
  return src->stream_windows + lag;
}

namespace {

/// Pipeline window @p w reads plan window w - lag, or nothing while the lag
/// has not been made up. Returns -1 when there is nothing to delete.
int plan_window_of(Source* src, int w)
{
  if (!src->x_srcs) { return -1; }
  auto const j = w - src->delete_lag;
  return (j < 0 || j >= src->stream_windows) ? -1 : j;
}

}  // namespace

EdgeList delete_window(Source* src, int w)
{
  EdgeList out;
  out.num_vertices = src->num_vertices;
  auto const j     = plan_window_of(src, w);
  if (j < 0) { return out; }
  auto const b  = src->window_begin[static_cast<size_t>(j)];
  auto const e  = src->window_begin[static_cast<size_t>(j) + 1];
  out.d_srcs    = src->x_srcs->data() + b;
  out.d_dsts    = src->x_dsts->data() + b;
  out.num_edges = e - b;
  return out;
}

EdgeList host_delete_window(Source* src, int w)
{
  auto out     = delete_window(src, w);
  auto const j = plan_window_of(src, w);
  if (j < 0) { return out; }
  if (src->h_x_srcs.empty()) {
    auto& handle = *src->handle;
    auto const n = src->x_srcs->size();
    src->h_x_srcs.resize(n);
    src->h_x_dsts.resize(n);
    raft::update_host(src->h_x_srcs.data(), src->x_srcs->data(), n, handle.get_stream());
    raft::update_host(src->h_x_dsts.data(), src->x_dsts->data(), n, handle.get_stream());
    handle.sync_stream();
  }
  auto const b = src->window_begin[static_cast<size_t>(j)];
  out.h_srcs   = src->h_x_srcs.data() + b;
  out.h_dsts   = src->h_x_dsts.data() + b;
  return out;
}

uint8_t const* delete_expected(Source* src, int w)
{
  auto const j = plan_window_of(src, w);
  if (j < 0) { return nullptr; }
  return src->x_want->data() + src->window_begin[static_cast<size_t>(j)];
}

uint8_t const* host_delete_expected(Source* src, int w)
{
  auto const j = plan_window_of(src, w);
  if (j < 0) { return nullptr; }
  if (src->h_x_want.empty()) {
    auto& handle = *src->handle;
    auto const n = src->x_want->size();
    src->h_x_want.resize(n);
    raft::update_host(src->h_x_want.data(), src->x_want->data(), n, handle.get_stream());
    handle.sync_stream();
  }
  return src->h_x_want.data() + src->window_begin[static_cast<size_t>(j)];
}

int64_t delete_expected_removed(Source* src, int w)
{
  auto const j = plan_window_of(src, w);
  return (j < 0) ? int64_t{0} : src->x_removed[static_cast<size_t>(j)];
}

}  // namespace graph_src
