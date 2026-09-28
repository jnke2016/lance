/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * PageRank on MOLT against a host oracle, for all FOUR mode combinations in one
 * run. Four paths that are never all checked together is how a flag silently
 * rots, which has happened here before: the sector rule shipped once with its
 * accuracy check disabled, so its extraction path went unverified.
 *
 * The oracle is the iteration written out on the host in double precision over
 * an adjacency the test built itself, never read back from the graph. An oracle
 * derived from the structure under test cannot catch the structure losing an
 * edge, which is the failure that matters most here.
 *
 * PUSH AND PULL READ DIFFERENT GRAPHS OF THE SAME EDGE SET. Push needs
 * out-neighbours and pull needs in-neighbours, so the pull graph is built from
 * the reversed edge list. Both must reproduce the same ranks, which is the real
 * test of the claim that direction is a property of the graph rather than of
 * the algorithm.
 */
#include "structure/detail/molt_delete.cuh"
#include "structure/detail/molt_prims.cuh"
#include "structure/detail/molt_reclaim.cuh"
#include "link_analysis/molt_pagerank.cuh"

#include <cugraph/molt_graph_functions.hpp>
#include <cugraph/molt_property.hpp>

#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/device_memory_resource.hpp>
#include <rmm/mr/owning_wrapper.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using vertex_t = int32_t;
using edge_t   = int32_t;
using result_t = double;

namespace {

int g_failures = 0;

void check(bool ok, std::string const& what)
{
  if (!ok) {
    std::printf("    FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

template <typename T>
rmm::device_uvector<T> to_device(raft::handle_t const& handle, std::vector<T> const& h)
{
  rmm::device_uvector<T> d(h.size(), handle.get_stream());
  raft::update_device(d.data(), h.data(), h.size(), handle.get_stream());
  handle.sync_stream();
  return d;
}

template <typename T>
std::vector<T> to_host(raft::handle_t const& handle, rmm::device_uvector<T> const& d)
{
  std::vector<T> h(d.size());
  raft::update_host(h.data(), d.data(), d.size(), handle.get_stream());
  handle.sync_stream();
  return h;
}

/// The same iteration molt_pagerank runs, on the host, from the edge list the
/// test generated. Double throughout, and no early exit, so it is the reference
/// rather than a second implementation racing the first to a tolerance.
std::vector<double> oracle_pagerank(size_t n,
                                    std::vector<vertex_t> const& srcs,
                                    std::vector<vertex_t> const& dsts,
                                    double alpha,
                                    double epsilon,
                                    size_t max_iter)
{
  std::vector<double> outdeg(n, 0.0);
  for (auto s : srcs) {
    outdeg[static_cast<size_t>(s)] += 1.0;
  }

  std::vector<double> pr(n, 1.0 / static_cast<double>(n));
  std::vector<double> next(n, 0.0);

  for (size_t it = 0; it < max_iter; ++it) {
    double dangling = 0.0;
    for (size_t v = 0; v < n; ++v) {
      if (outdeg[v] == 0.0) { dangling += pr[v]; }
    }
    auto const base = (dangling * alpha + (1.0 - alpha)) / static_cast<double>(n);
    std::fill(next.begin(), next.end(), base);

    for (size_t e = 0; e < srcs.size(); ++e) {
      auto const s = static_cast<size_t>(srcs[e]);
      auto const d = static_cast<size_t>(dsts[e]);
      next[d] += alpha * pr[s] / outdeg[s];
    }

    double diff = 0.0;
    for (size_t v = 0; v < n; ++v) {
      diff += std::abs(next[v] - pr[v]);
    }
    pr.swap(next);
    if (diff < epsilon) { break; }
  }
  return pr;
}

/// The same oracle with a weight per edge: outdeg becomes the sum of outgoing
/// weights, and a contribution is scaled by its own edge's weight.
std::vector<double> oracle_pagerank_weighted(size_t n,
                                             std::vector<vertex_t> const& srcs,
                                             std::vector<vertex_t> const& dsts,
                                             std::vector<float> const& weights,
                                             double alpha,
                                             double epsilon,
                                             size_t max_iter)
{
  std::vector<double> outsum(n, 0.0);
  for (size_t e = 0; e < srcs.size(); ++e) {
    outsum[static_cast<size_t>(srcs[e])] += static_cast<double>(weights[e]);
  }

  std::vector<double> pr(n, 1.0 / static_cast<double>(n));
  std::vector<double> next(n, 0.0);

  for (size_t it = 0; it < max_iter; ++it) {
    double dangling = 0.0;
    for (size_t v = 0; v < n; ++v) {
      if (outsum[v] == 0.0) { dangling += pr[v]; }
    }
    auto const base = (dangling * alpha + (1.0 - alpha)) / static_cast<double>(n);
    std::fill(next.begin(), next.end(), base);

    for (size_t e = 0; e < srcs.size(); ++e) {
      auto const s = static_cast<size_t>(srcs[e]);
      auto const d = static_cast<size_t>(dsts[e]);
      next[d] += alpha * (pr[s] / outsum[s]) * static_cast<double>(weights[e]);
    }

    double diff = 0.0;
    for (size_t v = 0; v < n; ++v) {
      diff += std::abs(next[v] - pr[v]);
    }
    pr.swap(next);
    if (diff < epsilon) { break; }
  }
  return pr;
}

cugraph::molt_graph_t<vertex_t, edge_t, false, false> build(
  raft::handle_t const& handle,
  vertex_t n,
  std::vector<vertex_t> const& srcs,
  std::vector<vertex_t> const& dsts)
{
  std::vector<vertex_t> verts(static_cast<size_t>(n));
  for (vertex_t i = 0; i < n; ++i) {
    verts[i] = i;
  }
  auto d_verts = to_device(handle, verts);
  auto d_srcs  = to_device(handle, srcs);
  auto d_dsts  = to_device(handle, dsts);

  auto [graph, map] = cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
    handle,
    std::make_optional(std::move(d_verts)),
    std::move(d_srcs),
    std::move(d_dsts),
    cugraph::graph_properties_t{false, false},
    false,
    false,
    true,   // inline_low_degree: always on, the shape most vertices actually have
    true,   // partition on
    false,
    true);
  (void)map;
  return std::move(graph);
}

/// Largest absolute difference, and the vertex it happened on, so a failure
/// says where rather than only how much.
std::pair<double, size_t> worst(std::vector<double> const& a, std::vector<double> const& b)
{
  double w   = 0.0;
  size_t at  = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    auto const d = std::abs(a[i] - b[i]);
    if (d > w) {
      w  = d;
      at = i;
    }
  }
  return {w, at};
}

}  // namespace

int main()
{
  raft::handle_t handle{};
  auto mr = rmm::mr::make_owning_wrapper<rmm::mr::pool_memory_resource>(
    std::make_shared<rmm::mr::cuda_memory_resource>(), size_t{1} << 30, size_t{8} << 30);
  rmm::mr::set_current_device_resource(mr.get());

  auto constexpr alpha   = 0.85;
  auto constexpr epsilon = 1e-10;
  auto constexpr iters   = size_t{60};

  // A graph with all three vertex shapes present at once: hubs well past the
  // 32-key single-leaf bound so they are partitioned across several levels,
  // ordinary vertices inside one leaf, and danglings with no out-edge at all.
  // Any one of the three missing from the work list changes the answer, and a
  // dangling missing changes it everywhere through the redistribution term.
  vertex_t const n = 4000;
  std::vector<vertex_t> srcs, dsts;
  {
    std::mt19937 rng(12345);
    std::uniform_int_distribution<vertex_t> pick(0, n - 1);

    for (vertex_t v = 0; v < 8; ++v) {  // hubs, multi-level
      for (int k = 0; k < 900; ++k) {
        srcs.push_back(v);
        dsts.push_back(pick(rng));
      }
    }
    for (vertex_t v = 8; v < 2000; ++v) {  // one leaf each
      auto const deg = 1 + (v % 20);
      for (int k = 0; k < deg; ++k) {
        srcs.push_back(v);
        dsts.push_back(pick(rng));
      }
    }
    // v >= 2000 are dangling: they appear as destinations only.
  }

  // The build deduplicates, so the oracle must see the same edge set the graph
  // holds. Sorting and uniquing here rather than trusting the two to agree.
  {
    std::vector<std::pair<vertex_t, vertex_t>> es;
    es.reserve(srcs.size());
    for (size_t i = 0; i < srcs.size(); ++i) {
      es.emplace_back(srcs[i], dsts[i]);
    }
    std::sort(es.begin(), es.end());
    es.erase(std::unique(es.begin(), es.end()), es.end());
    srcs.clear();
    dsts.clear();
    for (auto const& e : es) {
      srcs.push_back(e.first);
      dsts.push_back(e.second);
    }
  }

  auto const want = oracle_pagerank(
    static_cast<size_t>(n), srcs, dsts, alpha, epsilon, iters);

  std::printf("  vertices %d  edges %zu\n", n, srcs.size());

  // Push reads out-neighbours; pull reads the reversed graph, which is the same
  // edge set stored the other way round.
  auto g_out = build(handle, n, srcs, dsts);
  auto g_in  = build(handle, n, dsts, srcs);

  cugraph::detail::molt_expect_block_shaped(handle, g_out);
  cugraph::detail::molt_expect_block_shaped(handle, g_in);

  auto blocks_out = cugraph::detail::molt_make_block_list(handle, g_out);
  auto blocks_in  = cugraph::detail::molt_make_block_list(handle, g_in);

  struct mode_t {
    char const* name;
    cugraph::detail::molt_direction_t dir;
    cugraph::detail::molt_granularity_t grain;
  };
  mode_t const modes[] = {
    {"push thread", cugraph::detail::molt_direction_t::push,
     cugraph::detail::molt_granularity_t::thread},
    {"push warp  ", cugraph::detail::molt_direction_t::push,
     cugraph::detail::molt_granularity_t::warp},
    {"pull thread", cugraph::detail::molt_direction_t::pull,
     cugraph::detail::molt_granularity_t::thread},
    {"pull warp  ", cugraph::detail::molt_direction_t::pull,
     cugraph::detail::molt_granularity_t::warp},
    {"push sector", cugraph::detail::molt_direction_t::push,
     cugraph::detail::molt_granularity_t::sector},
    {"pull sector", cugraph::detail::molt_direction_t::pull,
     cugraph::detail::molt_granularity_t::sector},
  };

  for (auto const& m : modes) {
    auto const& g  = (m.dir == cugraph::detail::molt_direction_t::push) ? g_out : g_in;
    auto const& bl = (m.dir == cugraph::detail::molt_direction_t::push) ? blocks_out : blocks_in;

    rmm::device_uvector<result_t> pr(static_cast<size_t>(n), handle.get_stream());
    cugraph::detail::molt_pagerank_options_t opt{};
    opt.alpha          = alpha;
    opt.epsilon        = epsilon;
    opt.max_iterations = iters;
    opt.direction      = m.dir;
    opt.granularity    = m.grain;

    auto const r = cugraph::detail::molt_pagerank<vertex_t, edge_t, result_t, false, false>(
      handle,
      g,
      bl,
      cugraph::molt_dummy_property_view_t{},
      raft::device_span<result_t>(pr.data(), pr.size()),
      opt);
    handle.sync_stream();

    auto const got   = to_host(handle, pr);
    auto const [w, at] = worst(got, want);

    double sum = 0.0;
    for (auto x : got) {
      sum += x;
    }

    std::printf("  %s  iters %2zu  worst |diff| %.3e at v%zu  sum %.12f\n",
                m.name,
                r.iterations,
                w,
                at,
                sum);

    check(w < 1e-9,
          std::string(m.name) + ": rank differs from the oracle by " + std::to_string(w));
    check(std::abs(sum - 1.0) < 1e-9,
          std::string(m.name) + ": ranks sum to " + std::to_string(sum) + ", not 1");
  }

  // WEIGHTED, which is the only part that exercises the edge property at all.
  // Weights are attached AFTER the build by locating each edge and writing at
  // its slot, so the build, the insert and the claim never learned about
  // values; see molt_set_edge_property.
  std::vector<float> weights(srcs.size());
  {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> w(0.25f, 4.0f);
    for (auto& x : weights) {
      x = w(rng);
    }
  }

  auto const want_w = oracle_pagerank_weighted(
    static_cast<size_t>(n), srcs, dsts, weights, alpha, epsilon, iters);

  {
    cugraph::molt_edge_property_t<vertex_t, edge_t, float> prop_out(handle);
    cugraph::molt_edge_property_t<vertex_t, edge_t, float> prop_in(handle);
    prop_out.resize_to_pool(handle, g_out.pool(), 0.0f, static_cast<size_t>(n));
    prop_in.resize_to_pool(handle, g_in.pool(), 0.0f, static_cast<size_t>(n));

    auto d_s = to_device(handle, srcs);
    auto d_d = to_device(handle, dsts);
    auto d_w = to_device(handle, weights);

    auto const miss_out = cugraph::detail::molt_set_edge_property<vertex_t, edge_t, float>(
      handle,
      g_out,
      raft::device_span<vertex_t const>(d_s.data(), d_s.size()),
      raft::device_span<vertex_t const>(d_d.data(), d_d.size()),
      raft::device_span<float const>(d_w.data(), d_w.size()),
      prop_out.mutable_view());
    // The pull graph stores the edge reversed, so the major is the destination.
    auto const miss_in = cugraph::detail::molt_set_edge_property<vertex_t, edge_t, float>(
      handle,
      g_in,
      raft::device_span<vertex_t const>(d_d.data(), d_d.size()),
      raft::device_span<vertex_t const>(d_s.data(), d_s.size()),
      raft::device_span<float const>(d_w.data(), d_w.size()),
      prop_in.mutable_view());

    check(miss_out == 0, "weighted: " + std::to_string(miss_out) + " out-edges not located");
    check(miss_in == 0, "weighted: " + std::to_string(miss_in) + " in-edges not located");

    // READ BACK WHAT WAS WRITTEN, before any algorithm runs. This separates the
    // two ways weighted PageRank can be wrong: a value stored against the wrong
    // key, or a correct store that the walk reads from the wrong address. Only
    // one of those is a property bug.
    {
      rmm::device_uvector<float> got_w(srcs.size(), handle.get_stream());
      auto const back = cugraph::detail::molt_get_edge_property<vertex_t, edge_t, float>(
        handle,
        g_out,
        raft::device_span<vertex_t const>(d_s.data(), d_s.size()),
        raft::device_span<vertex_t const>(d_d.data(), d_d.size()),
        raft::device_span<float>(got_w.data(), got_w.size()),
        prop_out.view());
      auto const h = to_host(handle, got_w);
      size_t bad   = 0;
      for (size_t i = 0; i < h.size(); ++i) {
        if (h[i] != weights[i]) { ++bad; }
      }
      std::printf("  weight read-back: %zu of %zu wrong, %zu not located\n",
                  bad,
                  h.size(),
                  back);
      check(bad == 0, "weighted: " + std::to_string(bad) + " values read back wrong");
    }

    // OUT-WEIGHT SUMS, CHECKED ON THEIR OWN. Unweighted push takes these from
    // the descriptor's degree and unweighted pull scatters ones, so the weighted
    // scatter onto the MAJOR is a path no passing check has exercised yet.
    {
      std::vector<double> want_os(static_cast<size_t>(n), 0.0);
      for (size_t e = 0; e < srcs.size(); ++e) {
        want_os[static_cast<size_t>(srcs[e])] += static_cast<double>(weights[e]);
      }

      for (int which = 0; which < 2; ++which) {
        auto const pull = (which == 1);
        auto const& g   = pull ? g_in : g_out;
        auto const& bl  = pull ? blocks_in : blocks_out;
        auto const pv   = pull ? prop_in.view() : prop_out.view();

        rmm::device_uvector<double> os(static_cast<size_t>(n), handle.get_stream());
        cugraph::detail::molt_transform_reduce_e_by_endpoint<vertex_t, edge_t, double>(
          handle,
          bl,
          g.view().device_view().pool,
          g.descriptors().data(),
          pv,
          [] __device__(vertex_t, vertex_t, auto w) -> double {
            return cugraph::molt_weight_of<double>(w);
          },
          raft::device_span<double>(os.data(), os.size()),
          pull);
        handle.sync_stream();

        auto const h = to_host(handle, os);
        double w     = 0.0;
        size_t at    = 0;
        size_t bad   = 0;
        for (size_t i = 0; i < h.size(); ++i) {
          auto const d = std::abs(h[i] - want_os[i]);
          if (d > 1e-9) { ++bad; }
          if (d > w) {
            w  = d;
            at = i;
          }
        }
        // The same scatter with every weight forced to 1, which counts edges
        // instead of summing weights. If the COUNTS are right and the sums are
        // not, the walk is reading values from the wrong place; if the counts
        // are wrong too, the walk is visiting the wrong slots.
        rmm::device_uvector<double> cnt(static_cast<size_t>(n), handle.get_stream());
        cugraph::detail::molt_transform_reduce_e_by_endpoint<vertex_t, edge_t, double>(
          handle,
          bl,
          g.view().device_view().pool,
          g.descriptors().data(),
          cugraph::molt_dummy_property_view_t{},
          [] __device__(vertex_t, vertex_t, auto) -> double { return 1.0; },
          raft::device_span<double>(cnt.data(), cnt.size()),
          pull);
        handle.sync_stream();
        auto const hc = to_host(handle, cnt);

        std::vector<double> want_c(static_cast<size_t>(n), 0.0);
        for (auto s : srcs) {
          want_c[static_cast<size_t>(s)] += 1.0;
        }
        size_t bad_c = 0;
        for (size_t i = 0; i < hc.size(); ++i) {
          if (std::abs(hc[i] - want_c[i]) > 1e-9) { ++bad_c; }
        }

        std::printf("  out-weight sums %s: %zu of %zu wrong, worst %.3e at v%zu  (counts wrong: %zu)\n",
                    pull ? "pull" : "push",
                    bad,
                    h.size(),
                    w,
                    at,
                    bad_c);
        // WHICH SHAPE the wrong vertices are. There are four and each reaches
        // its blocks a different way, so the histogram says which walk is at
        // fault without another build.
        auto const locs = to_host(handle, g.descriptors());
        size_t by_shape[4] = {0, 0, 0, 0};  // inline, height-1, partitioned, tree
        auto shape_of      = [&](size_t v) -> int {
          auto const hh = cugraph::molt_height(locs[v].locator);
          if (hh == 0u) { return 0; }
          if (cugraph::molt_is_partitioned(hh)) { return 2; }
          return (hh == 1u) ? 1 : 3;
        };

        double tot_got = 0.0, tot_want = 0.0, tot_cg = 0.0, tot_cw = 0.0;
        for (size_t i = 0; i < h.size(); ++i) {
          tot_got += h[i];
          tot_want += want_os[i];
          tot_cg += hc[i];
          tot_cw += want_c[i];
          if (std::abs(h[i] - want_os[i]) > 1e-9) { ++by_shape[shape_of(i)]; }
        }
        std::printf(
          "      totals weight %.4f vs %.4f   edges %.0f vs %.0f\n"
          "      wrong by shape: inline %zu  height1 %zu  partitioned %zu  tree %zu\n",
          tot_got,
          tot_want,
          tot_cg,
          tot_cw,
          by_shape[0],
          by_shape[1],
          by_shape[2],
          by_shape[3]);

        size_t shown = 0;
        for (size_t i = 0; i < h.size() && shown < 5; ++i) {
          if (std::abs(h[i] - want_os[i]) > 1e-9) {
            char const* sn[] = {"inline", "height1", "partitioned", "tree"};
            std::printf(
              "      v%zu %-11s deg %llu  weight got %.6f want %.6f  count got %.0f want %.0f\n",
              i,
              sn[shape_of(i)],
              static_cast<unsigned long long>(cugraph::molt_degree_of(locs[i])),
              h[i],
              want_os[i],
              hc[i],
              want_c[i]);
            ++shown;
          }
        }
        check(bad == 0,
              std::string("weighted: out-weight sums ") + (pull ? "pull" : "push") + " wrong on " +
                std::to_string(bad) + " vertices");
      }
    }

    for (auto const& m : modes) {
      auto const push = (m.dir == cugraph::detail::molt_direction_t::push);
      auto const& g   = push ? g_out : g_in;
      auto const& bl  = push ? blocks_out : blocks_in;
      auto const pv   = push ? prop_out.view() : prop_in.view();

      rmm::device_uvector<result_t> pr(static_cast<size_t>(n), handle.get_stream());
      cugraph::detail::molt_pagerank_options_t opt{};
      opt.alpha          = alpha;
      opt.epsilon        = epsilon;
      opt.max_iterations = iters;
      opt.direction      = m.dir;
      opt.granularity    = m.grain;

      auto const r = cugraph::detail::molt_pagerank<vertex_t, edge_t, result_t, false, false>(
        handle,
        g,
        bl,
        pv,
        raft::device_span<result_t>(pr.data(), pr.size()),
        opt);
      handle.sync_stream();

      auto const got     = to_host(handle, pr);
      auto const [w, at] = worst(got, want_w);
      std::printf("  %s  weighted  iters %2zu  worst |diff| %.3e at v%zu\n",
                  m.name,
                  r.iterations,
                  w,
                  at);
      check(w < 1e-7,
            std::string(m.name) + " weighted: rank differs by " + std::to_string(w));
    }

    // RECLAIM WITH A PROPERTY ATTACHED, the one pass allowed to move a key and
    // therefore the only one that can unpair a value from it. Delete a slice,
    // reclaim, then recompute weighted PageRank on the survivors: if a single
    // value followed the wrong key the ranks move far more than the tolerance.
    std::vector<vertex_t> ds, dd;
    std::vector<size_t> keep;
    for (size_t i = 0; i < srcs.size(); ++i) {
      if ((i % 3) == 0) {
        ds.push_back(srcs[i]);
        dd.push_back(dsts[i]);
      } else {
        keep.push_back(i);
      }
    }

    std::vector<vertex_t> ks, kd;
    std::vector<float> kw;
    for (auto i : keep) {
      ks.push_back(srcs[i]);
      kd.push_back(dsts[i]);
      kw.push_back(weights[i]);
    }
    auto const want_after =
      oracle_pagerank_weighted(static_cast<size_t>(n), ks, kd, kw, alpha, epsilon, iters);

    auto d_ds         = to_device(handle, ds);
    auto d_dd         = to_device(handle, dd);
    auto const e_pre  = g_out.number_of_edges();
    auto const gone   = cugraph::detail::molt_delete_edges<vertex_t, edge_t, false, false>(
      handle,
      g_out,
      raft::device_span<vertex_t const>(d_ds.data(), d_ds.size()),
      raft::device_span<vertex_t const>(d_dd.data(), d_dd.size()),
      // The tree path erases by swap-with-last and also restores slot 0 as the
      // minimum, so it MOVES surviving keys. A property has to be handed in or
      // those keys keep pointing at the wrong values.
      prop_out.mutable_view());

    std::printf("  delete: removed %d of %zu  |E| %d -> %d (want %d)\n",
                static_cast<int>(gone),
                ds.size(),
                static_cast<int>(e_pre),
                static_cast<int>(g_out.number_of_edges()),
                static_cast<int>(e_pre) - static_cast<int>(ds.size()));
    check(gone == static_cast<edge_t>(ds.size()),
          "delete removed " + std::to_string(gone) + " of " + std::to_string(ds.size()));

    // SURVIVORS' VALUES, READ BACK. Separates a value that failed to follow a
    // moved key from a structural miscount, which is the same split the earlier
    // read-back made and the only way to tell them apart here.
    {
      auto d_ks = to_device(handle, ks);
      auto d_kd = to_device(handle, kd);
      rmm::device_uvector<float> got_w(ks.size(), handle.get_stream());
      auto const back = cugraph::detail::molt_get_edge_property<vertex_t, edge_t, float>(
        handle,
        g_out,
        raft::device_span<vertex_t const>(d_ks.data(), d_ks.size()),
        raft::device_span<vertex_t const>(d_kd.data(), d_kd.size()),
        raft::device_span<float>(got_w.data(), got_w.size()),
        prop_out.view());
      auto const h = to_host(handle, got_w);
      size_t bad   = 0;
      for (size_t i = 0; i < h.size(); ++i) {
        if (h[i] != kw[i]) { ++bad; }
      }
      std::printf("  survivor read-back after delete: %zu of %zu wrong, %zu not located\n",
                  bad,
                  h.size(),
                  back);

      // THE REAL PROBE on the same survivors. If the lookup finds an edge that
      // molt_locate_edge cannot, the locate is too weak; if the lookup misses it
      // too, the delete lost it and this is a structural bug rather than a
      // property one. Printed with each victim's shape and degree so one run
      // says which.
      {
        auto found = cugraph::detail::molt_lookup_edges<vertex_t, edge_t>(
          handle,
          g_out.view().device_view(),
          raft::device_span<vertex_t const>(d_ks.data(), d_ks.size()),
          raft::device_span<vertex_t const>(d_kd.data(), d_kd.size()));
        auto const hf   = to_host(handle, found);
        auto const locs = to_host(handle, g_out.descriptors());

        size_t probe_missed = 0;
        for (auto f : hf) {
          if (!f) { ++probe_missed; }
        }
        std::printf("  real probe on survivors: %zu of %zu missed\n", probe_missed, hf.size());

        size_t shown = 0;
        for (size_t i = 0; i < h.size() && shown < 10; ++i) {
          if (h[i] == kw[i]) { continue; }
          auto const v  = static_cast<size_t>(ks[i]);
          auto const hh = cugraph::molt_height(locs[v].locator);
          char const* sn = (hh == 0u)                            ? "inline"
                           : cugraph::molt_is_partitioned(hh)    ? "partitioned"
                           : (hh == 1u)                          ? "height1"
                                                                 : "tree";
          std::printf("      v%zu -> %d  %-11s h %u deg %llu  probe %s\n",
                      v,
                      static_cast<int>(kd[i]),
                      sn,
                      hh,
                      static_cast<unsigned long long>(cugraph::molt_degree_of(locs[v])),
                      hf[i] ? "FOUND" : "MISSED");
          ++shown;
        }
      }
      check(bad == 0,
            "delete: " + std::to_string(bad) + " survivor values moved away from their key");
      check(back == 0, "delete: " + std::to_string(back) + " survivors no longer located");
    }

    std::vector<vertex_t> cand;
    for (vertex_t v = 0; v < n; ++v) {
      cand.push_back(v);
    }
    auto d_cand = to_device(handle, cand);
    auto const gave = cugraph::detail::molt_reclaim_edges<vertex_t, edge_t, false, false>(
      handle,
      g_out,
      raft::device_span<vertex_t const>(d_cand.data(), d_cand.size()),
      prop_out.mutable_view());
    std::printf("  reclaim after delete: %u units returned\n", gave);

    // The shape moved, so the work list has to be rebuilt. That is the one
    // invalidation rule: a spill, a reclaim or a build, never a delete alone.
    auto blocks_after = cugraph::detail::molt_make_block_list(handle, g_out);

    rmm::device_uvector<result_t> pr(static_cast<size_t>(n), handle.get_stream());
    cugraph::detail::molt_pagerank_options_t opt{};
    opt.alpha          = alpha;
    opt.epsilon        = epsilon;
    opt.max_iterations = iters;
    opt.direction      = cugraph::detail::molt_direction_t::push;
    opt.granularity    = cugraph::detail::molt_granularity_t::thread;

    (void)cugraph::detail::molt_pagerank<vertex_t, edge_t, result_t, false, false>(
      handle,
      g_out,
      blocks_after,
      prop_out.view(),
      raft::device_span<result_t>(pr.data(), pr.size()),
      opt);
    handle.sync_stream();

    auto const got     = to_host(handle, pr);
    auto const [w, at] = worst(got, want_after);
    std::printf("  weighted after delete+reclaim  worst |diff| %.3e at v%zu\n", w, at);
    check(w < 1e-7,
          "reclaim: weighted rank differs by " + std::to_string(w) +
            ", so a value did not follow its key");
  }

  if (g_failures == 0) {
    std::printf("PASSED\n");
    return 0;
  }
  std::printf("FAILED (%d)\n", g_failures);
  return 1;
}
