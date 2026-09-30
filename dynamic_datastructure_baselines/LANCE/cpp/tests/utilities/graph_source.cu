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
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/transform.h>
#include <thrust/copy.h>
#include <thrust/distance.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/remove.h>
#include <thrust/set_operations.h>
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
  size_t scale{0};
  size_t edge_factor{0};
  bool from_rmat{false};

  // lookup: a fixed query set and its known answer. See graph_source.h.
  std::unique_ptr<rmm::device_uvector<vertex_t>> q_srcs{};
  std::unique_ptr<rmm::device_uvector<vertex_t>> q_dsts{};
  std::unique_ptr<rmm::device_uvector<uint8_t>> q_want{};
  std::vector<vertex_t> h_q_srcs{};
  std::vector<vertex_t> h_q_dsts{};
  std::vector<uint8_t> h_q_want{};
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
 * at 2^28 candidates so its temporaries stay bounded, which means a large
 * batch legitimately needs many rounds: 2.8 G edges, an 80% batch of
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
    auto const trial = std::min<size_t>(room * 2 + 1024, size_t{1} << 28);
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

}  // namespace

EdgeList insert_batch(Source* src, double fraction)
{
  auto& handle = *src->handle;

  if (!src->b_srcs || fraction > src->batch_fraction) {
    auto const want =
      static_cast<size_t>(static_cast<double>(src->srcs->size()) * fraction);

    rmm::device_uvector<vertex_t> bs(0, handle.get_stream());
    rmm::device_uvector<vertex_t> bd(0, handle.get_stream());

    if (src->from_rmat) {
      // Seed 1 against the base's seed 0: a different draw of the same
      // distribution, so the batch has the base's degree skew rather than a
      // uniform one, which is what makes the insertion cost representative.
      cugraph::test::Rmat_Usecase second(
        src->scale, src->edge_factor, 0.57, 0.19, 0.19, 1 /* base_seed */, true, false);
      auto [s, d, ignored] = second.construct_edgelist<vertex_t>(handle);
      bs                   = std::move(s);
      bd                   = std::move(d);
      canonicalize(handle, bs, bd);
      difference(handle, *src->srcs, *src->dsts, bs, bd);
    } else {
      // A file has no second generator stream, so the batch is drawn from the
      // base's own degree distribution: both endpoints in proportion to
      // degree, which reproduces the one property the R-MAT draw above
      // supplies, namely that a vertex gains new edges in proportion to the
      // edges it already holds. The generator canonicalizes and differences
      // per round, so nothing more is needed here. See graph_source.h.
      if (!generate_degree_weighted(handle, *src->srcs, *src->dsts, want, bs, bd)) {
        std::fprintf(stderr,
                     "graph_source: could only generate %zu of the %zu edges a %.3f%% batch "
                     "needs on a graph of %zu edges; the draw is rejecting almost everything, "
                     "which means the graph is close to complete\n",
                     bs.size(),
                     want,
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
    {
      rmm::device_uvector<uint32_t> key(bs.size(), handle.get_stream());
      raft::random::RngState shuffle_rng{11};
      raft::random::uniformInt(
        handle, shuffle_rng, key.data(), key.size(), uint32_t{0}, ~uint32_t{0});
      auto pair = thrust::make_zip_iterator(bs.begin(), bd.begin());
      thrust::sort_by_key(handle.get_thrust_policy(), key.begin(), key.end(), pair);
      handle.sync_stream();
    }

    src->b_srcs         = std::make_unique<rmm::device_uvector<vertex_t>>(std::move(bs));
    src->b_dsts         = std::make_unique<rmm::device_uvector<vertex_t>>(std::move(bd));
    src->batch_fraction = fraction;
    src->h_b_srcs.clear();
    src->h_b_dsts.clear();
  }

  auto const want =
    static_cast<size_t>(static_cast<double>(src->srcs->size()) * fraction);

  EdgeList out;
  out.d_srcs       = src->b_srcs->data();
  out.d_dsts       = src->b_dsts->data();
  out.num_edges    = static_cast<int64_t>(std::min(want, src->b_srcs->size()));
  out.num_vertices = src->num_vertices;
  return out;
}

int stream_init(Source* src, double fraction, int n_windows, double hot)
{
  if (n_windows < 1) n_windows = 1;
  if (src->stream_fraction == fraction && src->stream_windows == n_windows &&
      src->stream_hot == hot) {
    return src->stream_windows;
  }

  auto& handle = *src->handle;
  auto const batch = insert_batch(src, fraction);
  auto const n     = static_cast<size_t>(batch.num_edges);

  // Give every edge a timestamp and sort by it. Sorting by a uniform random
  // key is a permutation, so this is a shuffle; the timestamps themselves
  // are not kept because only the ordering and the window boundaries matter.
  //
  // `hot` bends the distribution. t = u^(1+hot) with u uniform on [0,1)
  // leaves t uniform at hot = 0 and pushes mass towards 0 as hot grows, so
  // early windows fill up and later ones thin out. That is the hot/quiet
  // split the survey generates by controlling its timestamp distribution.
  rmm::device_uvector<float> ts(n, handle.get_stream());
  raft::random::RngState rng{7};
  raft::random::uniform(handle, rng, ts.data(), n, 0.0f, 1.0f);
  if (hot > 0.0) {
    auto const e = 1.0f + static_cast<float>(hot);
    thrust::transform(handle.get_thrust_policy(), ts.begin(), ts.end(), ts.begin(),
                      [e] __device__(float u) { return powf(u, e); });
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
  return n_windows;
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

}  // namespace

int64_t query_init(Source* src, QueryMix mix, QueryDraw draw, int64_t n_want, unsigned seed)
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

  auto const n_hits   = (mix == QueryMix::misses) ? int64_t{0}
                        : (mix == QueryMix::hits) ? n_want
                                                  : (n_want / 2);
  auto const n_misses = n_want - n_hits;

  rmm::device_uvector<vertex_t> qs(static_cast<size_t>(n_want), stream);
  rmm::device_uvector<vertex_t> qd(static_cast<size_t>(n_want), stream);
  rmm::device_uvector<uint8_t> want(static_cast<size_t>(n_want), stream);

  // TWO INDEPENDENT STREAMS, sized and named rather than offset into one. The
  // vertex-uniform hit draw needs a second uniform per query, to pick an edge
  // within the chosen vertex, and slicing one buffer at an offset that
  // happened to be in bounds was a trap waiting for the next change.
  raft::random::RngState rng{seed};
  rmm::device_uvector<float> u_pick(static_cast<size_t>(n_want), stream);
  rmm::device_uvector<float> u_edge(static_cast<size_t>(n_want), stream);
  raft::random::uniform(handle, rng, u_pick.data(), u_pick.size(), 0.0f, 1.0f);
  raft::random::uniform(handle, rng, u_edge.data(), u_edge.size(), 0.0f, 1.0f);

  // HITS come from the base graph, never from the batch, so that a hit is a
  // hit at window 0 as well as at window 9. Drawing them from the batch would
  // make the expected answer depend on which window had landed, which is a
  // different experiment and not a comparable one.
  if (n_hits > 0) {
    rmm::device_uvector<int64_t> pick(static_cast<size_t>(n_hits), stream);
    if (draw == QueryDraw::edge_uniform) {
      // An edge drawn uniformly weights its source by degree: hubs dominate.
      thrust::transform(
        policy, u_pick.begin(), u_pick.begin() + n_hits, pick.begin(), to_index_t{n_base});
      thrust::gather(policy, pick.begin(), pick.end(), src->srcs->begin(), qs.begin());
      thrust::gather(policy, pick.begin(), pick.end(), src->dsts->begin(), qd.begin());
    } else {
      // A vertex drawn uniformly, then one of its own edges: the long tail
      // dominates instead. A vertex of degree 0 has no incident edge to ask
      // about, so it falls back to a uniform edge, which keeps the query set
      // full at the cost of a few degree-weighted entries.
      auto const nv = static_cast<int64_t>(src->num_vertices);
      thrust::transform(
        policy, u_pick.begin(), u_pick.begin() + n_hits, pick.begin(), to_index_t{nv});
      // Through device_csr, not src->d_offsets directly: the offsets are built
      // on first use, and a baseline that takes the edge list and never asks
      // for CSR reaches here with nothing built.
      auto const* off  = device_csr(src).offsets;
      auto const* e_s  = src->srcs->data();
      auto const* e_d  = src->dsts->data();
      auto const* r    = u_edge.data();
      thrust::for_each(
        policy,
        thrust::make_counting_iterator(int64_t{0}),
        thrust::make_counting_iterator(n_hits),
        [pick = pick.data(), off, e_s, e_d, r, n_base, out_s = qs.data(), out_d = qd.data()]
        __device__(int64_t i) {
          auto const v   = pick[i];
          auto const lo  = static_cast<int64_t>(off[v]);
          auto const hi  = static_cast<int64_t>(off[v + 1]);
          auto const deg = hi - lo;
          auto const at  = (deg > 0)
                             ? (lo + static_cast<int64_t>(r[i] * static_cast<float>(deg)) % deg)
                             : (static_cast<int64_t>(r[i] * static_cast<float>(n_base)) % n_base);
          out_s[i] = e_s[at];
          out_d[i] = e_d[at];
        });
    }
    thrust::fill(policy, want.begin(), want.begin() + n_hits, uint8_t{1});
  }

  // MISSES are drawn and then screened against `ever`. The major follows the
  // same draw as the hits, so the two halves of a mixed set ask about the same
  // class of vertex; only the minor is free.
  int64_t have = 0;
  if (n_misses > 0) {
    auto const nv = static_cast<int64_t>(src->num_vertices);
    // Oversample, screen, and keep every survivor up to the room left. R-MAT
    // at edge factor 16 fills a vanishing fraction of the pair space, so a
    // random pair collides with an existing edge rarely and one round
    // suffices; the loop exists for a dense graph, not for this one.
    unsigned round = 0;
    while (have < n_misses && round < 8) {
      auto const room  = n_misses - have;
      auto const trial = std::min<int64_t>(room * 2 + 1024, int64_t{1} << 26);

      rmm::device_uvector<float> ua(static_cast<size_t>(trial), stream);
      rmm::device_uvector<float> ub(static_cast<size_t>(trial), stream);
      raft::random::RngState r2{seed + 7919u * (round + 1u)};
      raft::random::uniform(handle, r2, ua.data(), ua.size(), 0.0f, 1.0f);
      raft::random::uniform(handle, r2, ub.data(), ub.size(), 0.0f, 1.0f);

      rmm::device_uvector<vertex_t> t_s(static_cast<size_t>(trial), stream);
      rmm::device_uvector<vertex_t> t_d(static_cast<size_t>(trial), stream);
      if (draw == QueryDraw::edge_uniform) {
        rmm::device_uvector<int64_t> pick(static_cast<size_t>(trial), stream);
        thrust::transform(policy, ua.begin(), ua.end(), pick.begin(), to_index_t{n_base});
        thrust::gather(policy, pick.begin(), pick.end(), src->srcs->begin(), t_s.begin());
      } else {
        thrust::transform(policy, ua.begin(), ua.end(), t_s.begin(), to_vertex_t{nv});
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

      thrust::copy(policy, k_s.begin(), k_s.begin() + take, qs.begin() + n_hits + have);
      thrust::copy(policy, k_d.begin(), k_d.begin() + take, qd.begin() + n_hits + have);
      have += take;
      ++round;
    }
    thrust::fill(policy, want.begin() + n_hits, want.begin() + n_hits + have, uint8_t{0});
  }

  // ONE SOURCE OF TRUTH FOR THE COUNT. If the miss draw came up short the set
  // is shorter than asked for, and the three buffers are trimmed to match
  // before they are stored, so queries() and the returned count can never
  // disagree. Previously the count was trimmed and the buffers were not.
  auto const n_have = n_hits + have;
  if (n_have == 0) { return 0; }
  qs.resize(static_cast<size_t>(n_have), stream);
  qd.resize(static_cast<size_t>(n_have), stream);
  want.resize(static_cast<size_t>(n_have), stream);

  // INTERLEAVED, not concatenated. A mixed set laid out as all hits then all
  // misses gives every warp a uniform answer and hides the divergence a real
  // mixed workload causes, so the halves are shuffled together.
  if (mix == QueryMix::mixed && n_have > 1) {
    rmm::device_uvector<float> ord(static_cast<size_t>(n_have), stream);
    raft::random::RngState r3{seed + 104729u};
    raft::random::uniform(handle, r3, ord.data(), ord.size(), 0.0f, 1.0f);
    thrust::sort_by_key(policy,
                        ord.begin(),
                        ord.end(),
                        thrust::make_zip_iterator(qs.begin(), qd.begin(), want.begin()));
  }

  handle.sync_stream();
  src->q_srcs = std::make_unique<rmm::device_uvector<vertex_t>>(std::move(qs));
  src->q_dsts = std::make_unique<rmm::device_uvector<vertex_t>>(std::move(qd));
  src->q_want = std::make_unique<rmm::device_uvector<uint8_t>>(std::move(want));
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

uint8_t const* query_expected(Source* src)
{
  return src->q_want ? src->q_want->data() : nullptr;
}

uint8_t const* host_query_expected(Source* src)
{
  if (!src->q_want) { return nullptr; }
  if (src->h_q_want.empty()) {
    auto& handle = *src->handle;
    src->h_q_want.resize(src->q_want->size());
    raft::update_host(
      src->h_q_want.data(), src->q_want->data(), src->q_want->size(), handle.get_stream());
    handle.sync_stream();
  }
  return src->h_q_want.data();
}

}  // namespace graph_src
