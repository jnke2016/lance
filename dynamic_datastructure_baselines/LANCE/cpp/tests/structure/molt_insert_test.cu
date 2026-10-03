/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Insert: common-case append, item-13 no-op, class promotion, the first split
 * to height 2, growing a height-2 vertex in chunks, and a multi-vertex split
 * batch. Oracle is a host set; the structure is read back through
 * molt_extract_adjacency / molt_lookup, the same path a caller uses.
 */

#include "structure/detail/molt_delete.cuh"
#include "structure/detail/molt_reclaim.cuh"
#include "structure/detail/molt_probe.cuh"
#include "structure/detail/molt_repartition.cuh"

#include <cugraph/graph.hpp>
#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_graph_functions.hpp>

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

// MOLT_ICEBERG=1 reruns every case below against the second-choice placement
// rule (molt_next_bucket). See molt_probe_test.cu for why it is an environment
// variable and not a per-case argument.
bool const g_iceberg = std::getenv("MOLT_ICEBERG") != nullptr;

// MOLT_DIRECTORY=1 reruns every case against the tag directory instead of the
// in-order level walk. Every case below is then a directory test without being
// rewritten as one, which is the point: the two paths must agree on EVERY key,
// and a directory that silently drops one shows up here as a lookup miss rather
// than as a slower number.
bool const g_directory = std::getenv("MOLT_DIRECTORY") != nullptr;

// MOLT_SECTOR=1 pins each key to the 32 B sector its product names, so a probe
// fetches 32 B instead of 128 B (molt_sector_slots). It is a PLACEMENT rule, so
// every case below becomes a different layout rather than a different speed, and
// the cases that matter most are the deletes: a sector's dense prefix is what
// the stop rule rests on, and a tombstone is what can break it.
bool const g_sector = std::getenv("MOLT_SECTOR") != nullptr;

void check(bool condition, std::string const& what)
{
  if (!condition) {
    std::printf("    FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

using vertex_t = int32_t;
using edge_t   = int32_t;
using geometry = cugraph::molt_geometry_t<vertex_t, edge_t>;

// NOTE 2026-10-02: the classes named by size rather than by index, because
// MOLT_16B_LEAF inserts a 16 B class below them and shifts every index up by
// one. Every graph in this file that checks a class is built by
// make_empty_graph, which does not partition, so the smallest class on offer
// is still the 32 B one and every expectation below is unchanged in meaning.
// See molt_min_leaf_class. With the option off these are 0, 1 and 2.
static constexpr uint32_t c128 = geometry::multi_leaf_class;
static constexpr uint32_t c64  = c128 - 1;
static constexpr uint32_t c32  = c128 - 2;

template <typename T>
std::vector<T> to_host(raft::handle_t const& handle, rmm::device_uvector<T> const& d)
{
  std::vector<T> h(d.size());
  raft::update_host(h.data(), d.data(), d.size(), handle.get_stream());
  handle.sync_stream();
  return h;
}

template <typename T>
rmm::device_uvector<T> to_device(raft::handle_t const& handle, std::vector<T> const& h)
{
  rmm::device_uvector<T> d(h.size(), handle.get_stream());
  raft::update_device(d.data(), h.data(), h.size(), handle.get_stream());
  handle.sync_stream();
  return d;
}

using oracle_t = std::map<vertex_t, std::set<vertex_t>>;

cugraph::molt_graph_t<vertex_t, edge_t, false, false> make_empty_graph(raft::handle_t const& handle,
                                                                      vertex_t n,
                                                                      bool inline_low_degree = false)
{
  std::vector<vertex_t> verts(static_cast<size_t>(n));
  for (vertex_t i = 0; i < n; ++i) {
    verts[i] = i;
  }
  auto d_verts = to_device(handle, verts);
  rmm::device_uvector<vertex_t> srcs(0, handle.get_stream());
  rmm::device_uvector<vertex_t> dsts(0, handle.get_stream());

  auto [graph, map] = cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
    handle,
    std::make_optional(std::move(d_verts)),
    std::move(srcs),
    std::move(dsts),
    cugraph::graph_properties_t{false, false},
    false,
    false,
    inline_low_degree);
  (void)map;
  return std::move(graph);
}

/**
 * @brief Build a graph with `partition` on, so its high-degree vertices are
 *        hashed rather than indexed, and seed @p oracle with the same edges.
 *
 * make_empty_graph cannot stand in for this. A partitioned vertex is only ever
 * produced by the BUILD, from a degree it can see up front; inserting into an
 * empty vertex grows an indexed tree instead. So the partitioned insert path is
 * reachable only by building a hub first and mutating it, which is exactly the
 * sequence these cases exercise.
 */
cugraph::molt_graph_t<vertex_t, edge_t, false, false> make_partitioned_graph(
  raft::handle_t const& handle,
  vertex_t n,
  std::vector<vertex_t> const& srcs_in,
  std::vector<vertex_t> const& dsts_in,
  oracle_t& oracle)
{
  for (size_t i = 0; i < srcs_in.size(); ++i) {
    oracle[srcs_in[i]].insert(dsts_in[i]);
  }
  std::vector<vertex_t> srcs, dsts;
  for (auto const& [v, nbrs] : oracle) {
    for (auto k : nbrs) {
      srcs.push_back(v);
      dsts.push_back(k);
    }
  }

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
    false,
    true,
    g_iceberg,
    g_sector);
  (void)map;
  graph.set_has_directory(g_directory);
  return std::move(graph);
}

/// Erase @p srcs / @p dsts from @p graph and from @p oracle, and return how many
/// the structure says it removed.
edge_t delete_host(raft::handle_t const& handle,
                   cugraph::molt_graph_t<vertex_t, edge_t, false, false>& graph,
                   oracle_t& oracle,
                   std::vector<vertex_t> const& srcs,
                   std::vector<vertex_t> const& dsts)
{
  auto d_srcs = to_device(handle, srcs);
  auto d_dsts = to_device(handle, dsts);
  auto const n = cugraph::detail::molt_delete_edges<vertex_t, edge_t, false, false>(
    handle,
    graph,
    raft::device_span<vertex_t const>(d_srcs.data(), d_srcs.size()),
    raft::device_span<vertex_t const>(d_dsts.data(), d_dsts.size()));

  for (size_t i = 0; i < srcs.size(); ++i) {
    auto it = oracle.find(srcs[i]);
    if (it != oracle.end()) { it->second.erase(dsts[i]); }
  }
  return n;
}

/// The degree the descriptor reports for @p v, which delete has to lower or the
/// δ budget never hands the freed capacity back (molt_partition_admits).
uint64_t degree_of(raft::handle_t const& handle,
                   cugraph::molt_graph_t<vertex_t, edge_t, false, false> const& graph,
                   vertex_t v)
{
  auto const loc = to_host(handle, graph.descriptors());
  return cugraph::molt_degree_of(loc[static_cast<size_t>(v)]);
}

/// levels held by @p v, or 0 if it is not partitioned at all
uint32_t levels_of(raft::handle_t const& handle,
                   cugraph::molt_graph_t<vertex_t, edge_t, false, false> const& graph,
                   vertex_t v)
{
  auto const loc = to_host(handle, graph.descriptors());
  auto const h   = cugraph::molt_height(loc[static_cast<size_t>(v)].locator);
  if (!cugraph::molt_is_partitioned(h)) { return 0u; }
  return cugraph::molt_partition_levels(h);
}

edge_t insert_host(raft::handle_t const& handle,
                   cugraph::molt_graph_t<vertex_t, edge_t, false, false>& graph,
                   oracle_t& oracle,
                   std::vector<vertex_t> const& srcs,
                   std::vector<vertex_t> const& dsts)
{
  auto d_srcs = to_device(handle, srcs);
  auto d_dsts = to_device(handle, dsts);
  auto const n = cugraph::molt_insert_edges(
    handle,
    graph,
    raft::device_span<vertex_t const>(d_srcs.data(), d_srcs.size()),
    raft::device_span<vertex_t const>(d_dsts.data(), d_dsts.size()),
    true,
    true,
    true);

  for (size_t i = 0; i < srcs.size(); ++i) {
    oracle[srcs[i]].insert(dsts[i]);
  }
  return n;
}

/// Reclaim the tombstone waste of @p vs and return the units given back. The
/// oracle does not move: a reclaim changes where keys live, never which exist.
cugraph::molt_unit_t reclaim_host(raft::handle_t const& handle,
                                  cugraph::molt_graph_t<vertex_t, edge_t, false, false>& graph,
                                  std::vector<vertex_t> const& vs)
{
  auto d_vs = to_device(handle, vs);
  return cugraph::detail::molt_reclaim_edges<vertex_t, edge_t, false, false>(
    handle, graph, raft::device_span<vertex_t const>(d_vs.data(), d_vs.size()));
}

/**
 * @brief Probe EVERY (vertex, key) pair in a dense range and demand the lookup
 *        answer match the oracle exactly.
 *
 * This is the padding contract's test (requirement 134), and check_against_oracle
 * cannot replace it. That one goes through molt_extract_adjacency, which still
 * reads the leaf mask, so it enumerates exactly the live slots and a stale dead
 * slot is invisible to it. The lookup path no longer reads the mask at all: a
 * dead slot is kept out of a match only by holding invalid_vertex_id, so a writer
 * that sets a live count and leaves allocator residue behind shows up here, as a
 * FALSE POSITIVE on a key nobody inserted, and nowhere else.
 *
 * @p lo .. @p hi should overlap the key values other vertices hold, so that any
 * residue left in a recycled block is a value this sweep actually asks for.
 */
void check_probe_exhaustive(raft::handle_t const& handle,
                            cugraph::molt_graph_t<vertex_t, edge_t, false, false> const& graph,
                            oracle_t const& oracle,
                            vertex_t n_verts,
                            vertex_t lo,
                            vertex_t hi,
                            std::string const& label)
{
  std::vector<vertex_t> qs, qd;
  for (vertex_t v = 0; v < n_verts; ++v) {
    for (vertex_t k = lo; k < hi; ++k) {
      qs.push_back(v);
      qd.push_back(k);
    }
  }
  auto d_qs = to_device(handle, qs);
  auto d_qd = to_device(handle, qd);
  auto found = cugraph::detail::molt_lookup_edges<vertex_t, edge_t>(
    handle,
    graph.view().device_view(),
    raft::device_span<vertex_t const>(d_qs.data(), d_qs.size()),
    raft::device_span<vertex_t const>(d_qd.data(), d_qd.size()));
  auto const hf = to_host(handle, found);

  size_t false_pos = 0;
  size_t false_neg = 0;
  for (size_t i = 0; i < qs.size(); ++i) {
    auto const it   = oracle.find(qs[i]);
    bool const want = (it != oracle.end()) && (it->second.count(qd[i]) != 0);
    bool const got  = hf[i] != 0;
    if (got && !want) {
      if (false_pos < 8) {
        std::printf("      false positive: (%d, %d)\n", qs[i], qd[i]);
      }
      ++false_pos;
    }
    if (!got && want) {
      if (false_neg < 8) {
        std::printf("      false negative: (%d, %d)\n", qs[i], qd[i]);
      }
      ++false_neg;
    }
  }
  if (false_pos != 0 || false_neg != 0) {
    std::printf("    %s: %zu false positives, %zu false negatives over %zu probes\n",
                label.c_str(),
                false_pos,
                false_neg,
                qs.size());
  }
  check(false_pos == 0, label + ": no padding residue reads as a live key");
  check(false_neg == 0, label + ": every live key is reachable");
}

void check_against_oracle(raft::handle_t const& handle,
                          cugraph::molt_graph_t<vertex_t, edge_t, false, false> const& graph,
                          oracle_t const& oracle,
                          std::string const& label)
{
  auto const view = graph.view().device_view();
  auto [d_off, d_keys] =
    cugraph::detail::molt_extract_adjacency<vertex_t, edge_t>(handle, view, false);
  auto const off  = to_host(handle, d_off);
  auto const keys = to_host(handle, d_keys);

  edge_t oracle_edges = 0;
  for (auto const& [v, nbrs] : oracle) {
    oracle_edges += static_cast<edge_t>(nbrs.size());
  }

  check(graph.number_of_edges() == oracle_edges, label + ": carried edge count");
  check(static_cast<edge_t>(keys.size()) == oracle_edges, label + ": extracted edge count");

  bool rows_ok = true;
  auto const n = static_cast<vertex_t>(off.size() - 1);
  for (vertex_t v = 0; v < n && rows_ok; ++v) {
    std::vector<vertex_t> got(keys.begin() + off[v], keys.begin() + off[v + 1]);
    std::sort(got.begin(), got.end());
    auto const it = oracle.find(v);
    std::vector<vertex_t> want =
      (it == oracle.end()) ? std::vector<vertex_t>{}
                           : std::vector<vertex_t>(it->second.begin(), it->second.end());
    rows_ok = got == want;
    if (!rows_ok) {
      std::printf("    row %d: got %zu want %zu\n", v, got.size(), want.size());
      size_t gi = 0, wi = 0, shown = 0, n_miss = 0, n_extra = 0;
      while (gi < got.size() || wi < want.size()) {
        if (gi < got.size() && wi < want.size() && got[gi] == want[wi]) {
          ++gi;
          ++wi;
          continue;
        }
        if (wi < want.size() && (gi >= got.size() || got[gi] > want[wi])) {
          if (shown < 8) { std::printf("      missing %d\n", want[wi]); }
          ++n_miss;
          ++wi;
        } else {
          if (shown < 8) { std::printf("      extra %d\n", got[gi]); }
          ++n_extra;
          ++gi;
        }
        ++shown;
      }
      std::printf("      total missing %zu extra %zu\n", n_miss, n_extra);
    }
  }
  check(rows_ok, label + ": every row matches the oracle (sorted)");

  std::vector<vertex_t> qsrc, qdst;
  for (auto const& [v, nbrs] : oracle) {
    for (auto k : nbrs) {
      qsrc.push_back(v);
      qdst.push_back(k);
    }
  }
  if (!qsrc.empty()) {
    auto d_qsrc = to_device(handle, qsrc);
    auto d_qdst = to_device(handle, qdst);
    auto found  = cugraph::detail::molt_lookup_edges<vertex_t, edge_t>(
      handle,
      view,
      raft::device_span<vertex_t const>(d_qsrc.data(), d_qsrc.size()),
      raft::device_span<vertex_t const>(d_qdst.data(), d_qdst.size()));
    auto const hfound = to_host(handle, found);
    int misses        = 0;
    for (auto f : hfound) {
      if (f == 0) { ++misses; }
    }
    check(misses == 0, label + ": lookup finds every extracted key");
  }

  auto const loc = to_host(handle, graph.descriptors());
  if (!graph.inline_low_degree() && !oracle.empty() && oracle.count(0) &&
      oracle.at(0).size() <= 7) {
    check(cugraph::molt_height(loc[0].locator) == 1, label + ": degree<=7 is height 1");
    check(cugraph::molt_size_class(loc[0].locator) == c32, label + ": degree<=7 is the 32 B class");
  }
}

}  // namespace

int main()
{
  raft::handle_t handle{};
  oracle_t oracle;

  std::printf("MOLT insert\n");

  auto graph = make_empty_graph(handle, vertex_t{8});
  check(graph.number_of_edges() == 0, "empty graph has no edges");

  // 1. common case: append into an empty vertex, class 0 (item 39)
  {
    std::vector<vertex_t> srcs = {0, 0, 0};
    std::vector<vertex_t> dsts = {3, 1, 5};
    auto const n               = insert_host(handle, graph, oracle, srcs, dsts);
    check(n == 3, "three new edges apply");
    check_against_oracle(handle, graph, oracle, "after 3 inserts");
  }

  // 2. item 13: a duplicate is a no-op
  {
    std::vector<vertex_t> srcs = {0, 0};
    std::vector<vertex_t> dsts = {1, 5};
    auto const n               = insert_host(handle, graph, oracle, srcs, dsts);
    check(n == 0, "duplicates do not apply");
    check_against_oracle(handle, graph, oracle, "after duplicate insert");
  }

  // 3. fill class 0 (8 slots) then one more: promotion 32 B -> 64 B (item 34).
  // The boundary is 8/9 rather than 7/8 now that the mask word is a key slot
  // (requirement 134), so a degree-8 vertex KEEPS its 32 B leaf.
  {
    std::vector<vertex_t> srcs, dsts;
    for (vertex_t k = 0; k < 9; ++k) {
      if (oracle[0].count(k) == 0) {
        srcs.push_back(0);
        dsts.push_back(k);
      }
    }
    auto const n = insert_host(handle, graph, oracle, srcs, dsts);
    check(n == static_cast<edge_t>(srcs.size()), "class-0 fill applies");
    check(oracle[0].size() == 9, "vertex 0 now has 9 neighbours");
    auto const loc = to_host(handle, graph.descriptors());
    check(cugraph::molt_height(loc[0].locator) == 1, "9 keys still height 1");
    check(cugraph::molt_size_class(loc[0].locator) == c64, "9 keys promote to the 64 B class");
    check_against_oracle(handle, graph, oracle, "after class-1 promotion");
  }

  // 4. fill class 1 (16) then one more: promotion to class 2. A degree-16 vertex
  // now matches CSR's 64 B row exactly instead of taking a 128 B leaf.
  {
    std::vector<vertex_t> srcs, dsts;
    for (vertex_t k = 0; k < 17; ++k) {
      if (oracle[0].count(k) == 0) {
        srcs.push_back(0);
        dsts.push_back(k);
      }
    }
    insert_host(handle, graph, oracle, srcs, dsts);
    auto const loc = to_host(handle, graph.descriptors());
    check(oracle[0].size() == 17, "vertex 0 now has 17 neighbours");
    check(cugraph::molt_height(loc[0].locator) == 1, "17 keys still height 1");
    check(cugraph::molt_size_class(loc[0].locator) == c128, "17 keys promote to the 128 B class");
    check_against_oracle(handle, graph, oracle, "after class-2 promotion");
  }

  // 5. one more than 32: first split, height 2 (item 41 / 45f). This is the
  // boundary requirement 134 moved that matters most: a degree-32 vertex used to
  // need two leaves and an internal node above them, and now fits ONE leaf at
  // height 1, so the split starts at 33.
  {
    std::vector<vertex_t> srcs, dsts;
    for (vertex_t k = 0; k < 33; ++k) {
      if (oracle[0].count(k) == 0) {
        srcs.push_back(0);
        dsts.push_back(k);
      }
    }
    insert_host(handle, graph, oracle, srcs, dsts);
    auto const loc = to_host(handle, graph.descriptors());
    check(oracle[0].size() == 33, "vertex 0 now has 33 neighbours");
    check(cugraph::molt_height(loc[0].locator) == 2, "33 keys split to height 2");
    check_against_oracle(handle, graph, oracle, "after height-2 split");
  }

  // 6. more keys into the tree, and a second vertex
  {
    std::vector<vertex_t> srcs, dsts;
    for (vertex_t k = 32; k < 40; ++k) {
      srcs.push_back(0);
      dsts.push_back(k);
    }
    for (vertex_t k = 0; k < 4; ++k) {
      srcs.push_back(1);
      dsts.push_back(10 + k);
    }
    insert_host(handle, graph, oracle, srcs, dsts);
    check_against_oracle(handle, graph, oracle, "tree append plus second vertex");
  }

  // 7. grow vertex 0 in chunks of 8, well past the first split
  {
    for (vertex_t k = 40; k < 80; k += 8) {
      std::vector<vertex_t> srcs, dsts;
      for (vertex_t j = 0; j < 8; ++j) {
        srcs.push_back(0);
        dsts.push_back(k + j);
      }
      insert_host(handle, graph, oracle, srcs, dsts);
    }
    check(oracle[0].size() == 80, "vertex 0 grown to 80 neighbours");
    auto const loc = to_host(handle, graph.descriptors());
    check(cugraph::molt_height(loc[0].locator) == 2, "80 keys stay height 2");
    check_against_oracle(handle, graph, oracle, "after growing vertex 0 to 80");
  }

  // 8. six more vertices, each crossing the first split in one batch
  {
    std::vector<vertex_t> srcs, dsts;
    for (vertex_t v = 2; v < 8; ++v) {
      for (vertex_t k = 0; k < 40; ++k) {
        srcs.push_back(v);
        dsts.push_back(100 + k);
      }
    }
    insert_host(handle, graph, oracle, srcs, dsts);
    auto const loc = to_host(handle, graph.descriptors());
    for (vertex_t v = 2; v < 8; ++v) {
      check(oracle[v].size() == 40, "split batch filled a vertex");
      check(cugraph::molt_height(loc[v].locator) == 2, "40 keys split to height 2");
    }
    check_against_oracle(handle, graph, oracle, "after six-vertex split batch");
  }

  // 9. item 13 on a tall tree. Static-build a hub, insert a disjoint batch,
  // re-insert that batch: applied must be 0 (lookup follows separators;
  // extract walks every child — those two disagreed when ancestor seps
  // were left stale after 40/41).
  {
    oracle_t tall;
    vertex_t const n_base = 4096;
    vertex_t const n_add  = 4096;
    std::vector<vertex_t> srcs(static_cast<size_t>(n_base), vertex_t{0});
    std::vector<vertex_t> dsts(static_cast<size_t>(n_base));
    for (vertex_t i = 0; i < n_base; ++i) {
      dsts[static_cast<size_t>(i)] = i;
      tall[0].insert(i);
    }
    auto d_verts = to_device(handle, std::vector<vertex_t>{0});
    auto d_srcs  = to_device(handle, srcs);
    auto d_dsts  = to_device(handle, dsts);
    auto [tall_g, map] = cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
      handle,
      std::make_optional(std::move(d_verts)),
      std::move(d_srcs),
      std::move(d_dsts),
      cugraph::graph_properties_t{false, false},
      false,
      false);
    (void)map;
    std::vector<vertex_t> add_s(static_cast<size_t>(n_add), vertex_t{0});
    std::vector<vertex_t> add_d(static_cast<size_t>(n_add));
    for (vertex_t i = 0; i < n_add; ++i) {
      add_d[static_cast<size_t>(i)] = n_base + i;
    }
    auto const n1 = insert_host(handle, tall_g, tall, add_s, add_d);
    check(n1 == n_add, "tall-tree insert applies the new batch");
    auto const n2 = insert_host(handle, tall_g, tall, add_s, add_d);
    check(n2 == 0, "tall-tree re-insert applies nothing");
    check_against_oracle(handle, tall_g, tall, "after tall-tree re-insert");
  }

  // 10. item 13 on a tall tree with interleaved keys (the s25 failure mode:
  // static-build then insert into the middle of existing ranges, not 45h).
  {
    oracle_t mid;
    vertex_t const n_pairs = 32768;
    std::vector<vertex_t> srcs(static_cast<size_t>(n_pairs), vertex_t{0});
    std::vector<vertex_t> dsts(static_cast<size_t>(n_pairs));
    for (vertex_t i = 0; i < n_pairs; ++i) {
      dsts[static_cast<size_t>(i)] = 2 * i;
      mid[0].insert(2 * i);
    }
    auto d_verts = to_device(handle, std::vector<vertex_t>{0});
    auto d_srcs  = to_device(handle, srcs);
    auto d_dsts  = to_device(handle, dsts);
    auto [mid_g, map] = cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
      handle,
      std::make_optional(std::move(d_verts)),
      std::move(d_srcs),
      std::move(d_dsts),
      cugraph::graph_properties_t{false, false},
      false,
      false);
    (void)map;
    std::vector<vertex_t> add_s(static_cast<size_t>(n_pairs), vertex_t{0});
    std::vector<vertex_t> add_d(static_cast<size_t>(n_pairs));
    for (vertex_t i = 0; i < n_pairs; ++i) {
      add_d[static_cast<size_t>(i)] = 2 * i + 1;
    }
    auto const n1 = insert_host(handle, mid_g, mid, add_s, add_d);
    check(n1 == n_pairs, "interleaved insert applies the odd keys");
    {
      auto d_qsrc = to_device(handle, add_s);
      auto d_qdst = to_device(handle, add_d);
      auto found  = cugraph::detail::molt_lookup_edges<vertex_t, edge_t>(
        handle,
        mid_g.view().device_view(),
        raft::device_span<vertex_t const>(d_qsrc.data(), d_qsrc.size()),
        raft::device_span<vertex_t const>(d_qdst.data(), d_qdst.size()));
      auto const hfound = to_host(handle, found);
      int misses        = 0;
      for (size_t i = 0; i < hfound.size(); ++i) {
        if (hfound[i] == 0) {
          if (misses < 8) { std::printf("      lookup miss after first insert: %d\n", add_d[i]); }
          ++misses;
        }
      }
      auto const loc = to_host(handle, mid_g.descriptors());
      std::printf("      interleaved after first: height %u lookup-miss %d / %d\n",
                  cugraph::molt_height(loc[0].locator),
                  misses,
                  n_pairs);
    }
    auto const n2 = insert_host(handle, mid_g, mid, add_s, add_d);
    check(n2 == 0, "interleaved re-insert applies nothing");
    check_against_oracle(handle, mid_g, mid, "after interleaved re-insert");
  }

  // 11. keys below every existing separator (leftmost leaf min drops, climb)
  {
    oracle_t lo;
    vertex_t const n_base = 4096;
    vertex_t const n_add  = 4096;
    std::vector<vertex_t> srcs(static_cast<size_t>(n_base), vertex_t{0});
    std::vector<vertex_t> dsts(static_cast<size_t>(n_base));
    for (vertex_t i = 0; i < n_base; ++i) {
      dsts[static_cast<size_t>(i)] = n_add + i;
      lo[0].insert(n_add + i);
    }
    auto d_verts = to_device(handle, std::vector<vertex_t>{0});
    auto d_srcs  = to_device(handle, srcs);
    auto d_dsts  = to_device(handle, dsts);
    auto [lo_g, map] = cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
      handle,
      std::make_optional(std::move(d_verts)),
      std::move(d_srcs),
      std::move(d_dsts),
      cugraph::graph_properties_t{false, false},
      false,
      false);
    (void)map;
    std::vector<vertex_t> add_s(static_cast<size_t>(n_add), vertex_t{0});
    std::vector<vertex_t> add_d(static_cast<size_t>(n_add));
    for (vertex_t i = 0; i < n_add; ++i) {
      add_d[static_cast<size_t>(i)] = i;
    }
    auto const n1 = insert_host(handle, lo_g, lo, add_s, add_d);
    check(n1 == n_add, "below-min insert applies the new batch");
    auto const n2 = insert_host(handle, lo_g, lo, add_s, add_d);
    check(n2 == 0, "below-min re-insert applies nothing");
    check_against_oracle(handle, lo_g, lo, "after below-min re-insert");
  }

  // 12. 40 only when the sibling can take every overflow key. 31+20 live,
  // 40 new in the gap: sibling has 11 free, so this is 41, not a partial 40
  // that would drop the left leaf's large keys.
  {
    oracle_t gap;
    std::vector<vertex_t> srcs, dsts;
    for (vertex_t i = 0; i < 31; ++i) {
      srcs.push_back(0);
      dsts.push_back(i);
      gap[0].insert(i);
    }
    for (vertex_t i = 0; i < 20; ++i) {
      srcs.push_back(0);
      dsts.push_back(100 + i);
      gap[0].insert(100 + i);
    }
    auto d_verts = to_device(handle, std::vector<vertex_t>{0});
    auto d_srcs  = to_device(handle, srcs);
    auto d_dsts  = to_device(handle, dsts);
    auto [gap_g, map] = cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
      handle,
      std::make_optional(std::move(d_verts)),
      std::move(d_srcs),
      std::move(d_dsts),
      cugraph::graph_properties_t{false, false},
      false,
      false);
    (void)map;
    std::vector<vertex_t> add_s(40, vertex_t{0});
    std::vector<vertex_t> add_d(40);
    for (vertex_t i = 0; i < 40; ++i) {
      add_d[static_cast<size_t>(i)] = 31 + i;
    }
    auto const n1 = insert_host(handle, gap_g, gap, add_s, add_d);
    check(n1 == 40, "overflow-40 insert applies 40 gap keys");
    auto const n2 = insert_host(handle, gap_g, gap, add_s, add_d);
    check(n2 == 0, "overflow-40 re-insert applies nothing");
    check_against_oracle(handle, gap_g, gap, "after overflow-40 re-insert");
  }

  std::printf("MOLT insert, inline_low_degree\n");

  {
    oracle_t inl;
    auto g = make_empty_graph(handle, vertex_t{8}, true);
    check(g.inline_low_degree(), "empty graph carries the inline flag");

    auto const n1 = insert_host(handle, g, inl, {0}, {7});
    check(n1 == 1, "first neighbour applies");
    {
      auto const loc = to_host(handle, g.descriptors());
      check(cugraph::molt_degree_of(loc[0]) == 1, "degree 1 stays in lane 0");
      check(cugraph::molt_inline_key<vertex_t>(loc[0].locator, 0) == 7,
            "degree 1 lives in lane 1");
    }
    check_against_oracle(handle, g, inl, "after first inlined insert");

    auto const n_dup = insert_host(handle, g, inl, {0}, {7});
    check(n_dup == 0, "inlined duplicate does not apply");

    auto const n2 = insert_host(handle, g, inl, {0}, {3});
    check(n2 == 1, "second neighbour stays inline");
    {
      auto const loc = to_host(handle, g.descriptors());
      check(cugraph::molt_degree_of(loc[0]) == 2, "degree 2 still inline");
      auto const k0 = cugraph::molt_inline_key<vertex_t>(loc[0].locator, 0);
      auto const k1 = cugraph::molt_inline_key<vertex_t>(loc[0].locator, 1);
      check((k0 == 3 && k1 == 7) || (k0 == 7 && k1 == 3), "both keys in lane 1");
    }
    check_against_oracle(handle, g, inl, "after second inlined insert");

    auto const n3 = insert_host(handle, g, inl, {0}, {9});
    check(n3 == 1, "third neighbour promotes to a 32 B leaf");
    {
      auto const loc = to_host(handle, g.descriptors());
      check(cugraph::molt_degree_of(loc[0]) == 3, "degree 3 after promotion");
      check(cugraph::molt_height(loc[0].locator) == 1, "promoted vertex is height 1");
      check(cugraph::molt_size_class(loc[0].locator) == c32, "promoted vertex is the 32 B class");
    }
    check_against_oracle(handle, g, inl, "after inline to 32 B");

    auto const n3b = insert_host(handle, g, inl, {0}, {9});
    check(n3b == 0, "re-insert after promotion applies nothing");
    check_against_oracle(handle, g, inl, "after promotion re-insert");
  }

  {
    // empty vertex, five keys in one batch: skip inline, go straight to a leaf
    oracle_t batch;
    auto g = make_empty_graph(handle, vertex_t{4}, true);
    auto const n = insert_host(handle, g, batch, {1, 1, 1, 1, 1}, {8, 2, 5, 1, 4});
    check(n == 5, "batch of 5 applies");
    auto const loc = to_host(handle, g.descriptors());
    check(cugraph::molt_degree_of(loc[1]) == 5, "batch lands at degree 5");
    check(cugraph::molt_height(loc[1].locator) == 1, "batch of 5 is a leaf");
    check(cugraph::molt_size_class(loc[1].locator) == c32, "batch of 5 is the 32 B class");
    check_against_oracle(handle, g, batch, "after inlined empty-to-leaf batch");
  }

  {
    // build with inlining, then insert into an already-pooled vertex and
    // promote a degree-2 neighbour
    std::vector<vertex_t> const srcs{0, 0, 0, 1, 2, 2, 2, 2, 3, 3};
    std::vector<vertex_t> const dsts{3, 7, 9, 2, 0, 3, 5, 8, 1, 6};
    auto d_srcs = to_device(handle, srcs);
    auto d_dsts = to_device(handle, dsts);
    auto [g, map] = cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
      handle,
      std::nullopt,
      std::move(d_srcs),
      std::move(d_dsts),
      cugraph::graph_properties_t{false, false},
      false,
      true,
      true);
    (void)map;
    oracle_t mix;
    for (size_t i = 0; i < srcs.size(); ++i) {
      mix[srcs[i]].insert(dsts[i]);
    }
    check_against_oracle(handle, g, mix, "inlined example_0 as built");

    auto const n_pool = insert_host(handle, g, mix, {0}, {1});
    check(n_pool == 1, "insert into an already-pooled vertex applies");
    check_against_oracle(handle, g, mix, "after insert into pooled v0");

    auto const n_prom = insert_host(handle, g, mix, {3}, {4});
    check(n_prom == 1, "insert that crosses the cap promotes v3");
    {
      auto const loc = to_host(handle, g.descriptors());
      check(cugraph::molt_degree_of(loc[3]) == 3, "v3 is degree 3");
      check(cugraph::molt_height(loc[3].locator) == 1, "v3 is now a leaf");
    }
    check_against_oracle(handle, g, mix, "after promoting v3");
  }

  std::printf("MOLT insert, size classes and the height-1 degree bound\n");

  // 13. one batch that lands vertices in all three destination classes at once.
  // The reservation runs one stream per class, so a batch that uses all three is
  // the case where a mis-scanned offset shows up as two vertices sharing a block.
  {
    oracle_t mix;
    auto g = make_empty_graph(handle, vertex_t{6});
    std::vector<vertex_t> srcs, dsts;
    vertex_t const want[6] = {3, 8, 9, 16, 17, 32};  // classes 0,0,1,1,2,2
    for (vertex_t v = 0; v < 6; ++v) {
      for (vertex_t k = 0; k < want[v]; ++k) {
        srcs.push_back(v);
        dsts.push_back(1000 + k);
      }
    }
    auto const n = insert_host(handle, g, mix, srcs, dsts);
    check(n == static_cast<edge_t>(srcs.size()), "three-class batch applies every edge");
    auto const loc = to_host(handle, g.descriptors());
    uint32_t const expect[6] = {c32, c32, c64, c64, c128, c128};
    for (vertex_t v = 0; v < 6; ++v) {
      check(cugraph::molt_degree_of(loc[v]) == static_cast<uint64_t>(want[v]),
            "three-class batch degree");
      check(cugraph::molt_height(loc[v].locator) == 1, "three-class batch stays height 1");
      check(cugraph::molt_size_class(loc[v].locator) == expect[v],
            "three-class batch picks the smallest class that fits");
    }
    check_against_oracle(handle, g, mix, "after three-class batch");

    // Every vertex must own its block: promote each by one key and re-verify.
    std::vector<vertex_t> bump_s, bump_d;
    for (vertex_t v = 0; v < 6; ++v) {
      bump_s.push_back(v);
      bump_d.push_back(2000);
    }
    insert_host(handle, g, mix, bump_s, bump_d);
    check_against_oracle(handle, g, mix, "after promoting all six");
  }

  // 14. an inline vertex that crosses the leaf cap in ONE batch: the keys in
  // lane 1 have to reach the new body leaf, and the rest an overflow tree.
  {
    oracle_t inl;
    auto g = make_empty_graph(handle, vertex_t{4}, true);
    insert_host(handle, g, inl, {2, 2}, {5, 9});
    {
      auto const loc = to_host(handle, g.descriptors());
      check(cugraph::molt_degree_of(loc[2]) == 2, "two keys are inline before the jump");
    }
    std::vector<vertex_t> srcs(40, vertex_t{2}), dsts(40);
    for (vertex_t i = 0; i < 40; ++i) {
      dsts[static_cast<size_t>(i)] = 100 + i;
    }
    auto const n = insert_host(handle, g, inl, srcs, dsts);
    check(n == 40, "inline vertex crossing the cap applies every key");
    {
      auto const loc = to_host(handle, g.descriptors());
      check(cugraph::molt_degree_of(loc[2]) == 42, "inline vertex is degree 42 after the jump");
      check(cugraph::molt_height(loc[2].locator) == 2, "inline vertex crossing max_slots is tall");
    }
    check_against_oracle(handle, g, inl, "after inline vertex crossed max_slots");
    auto const n2 = insert_host(handle, g, inl, srcs, dsts);
    check(n2 == 0, "re-inserting the crossing batch applies nothing");
  }

  // 15. delete then look up at height 1. The probe now bounds itself by the
  // DEGREE rather than by the mask, which is only correct because erase is
  // swap-with-last and keeps the prefix dense (requirements 132, 133). A hole
  // would make the last live key unreachable, so check every survivor.
  {
    oracle_t d;
    auto g = make_empty_graph(handle, vertex_t{3});
    std::vector<vertex_t> srcs, dsts;
    for (vertex_t k = 0; k < 20; ++k) {
      srcs.push_back(0);
      dsts.push_back(k);
    }
    for (vertex_t k = 0; k < 5; ++k) {
      srcs.push_back(1);
      dsts.push_back(k);
    }
    insert_host(handle, g, d, srcs, dsts);

    // erase from the middle, the front and the end of each leaf
    std::vector<vertex_t> ds{0, 0, 0, 1};
    std::vector<vertex_t> dd{0, 9, 19, 2};
    auto d_ds   = to_device(handle, ds);
    auto d_dd   = to_device(handle, dd);
    auto const n_del = cugraph::detail::molt_delete_edges<vertex_t, edge_t, false, false>(
      handle,
      g,
      raft::device_span<vertex_t const>(d_ds.data(), d_ds.size()),
      raft::device_span<vertex_t const>(d_dd.data(), d_dd.size()));
    check(n_del == 4, "four height-1 deletes land");
    for (size_t i = 0; i < ds.size(); ++i) {
      d[ds[i]].erase(dd[i]);
    }
    check_against_oracle(handle, g, d, "after height-1 deletes");

    // and the deleted keys must now MISS, not just the survivors hit
    auto d_qs = to_device(handle, ds);
    auto d_qd = to_device(handle, dd);
    auto gone = cugraph::detail::molt_lookup_edges<vertex_t, edge_t>(
      handle,
      g.view().device_view(),
      raft::device_span<vertex_t const>(d_qs.data(), d_qs.size()),
      raft::device_span<vertex_t const>(d_qd.data(), d_qd.size()));
    auto const hgone = to_host(handle, gone);
    int still_there  = 0;
    for (auto f : hgone) {
      if (f != 0) { ++still_there; }
    }
    check(still_there == 0, "a deleted key is not found by the degree-bounded probe");

    // re-insert into the holes the deletes left, then look everything up again
    insert_host(handle, g, d, ds, dd);
    check_against_oracle(handle, g, d, "after refilling deleted slots");
    check_probe_exhaustive(handle, g, d, 3, 0, 40, "delete then refill");
  }

  // 16. the padding contract (requirement 134). The lookup path no longer reads
  // a leaf mask, so every dead slot must hold invalid_vertex_id or it reads as a
  // live key. Each of these kinds writes a leaf and sets a live count, and each
  // one is a separate chance to leave residue behind:
  //
  //   - promote: molt_copy_leaf into a FRESH block off the bump cursor, whose
  //     tail is whatever the allocator last left there
  //   - empty: a fresh block for a vertex that had none
  //   - inline_up: keys out of the locator into a fresh block
  //   - repack: a fresh run of overflow leaves, last one partly filled
  //
  // The sweep asks for keys that other vertices in the same batch DO hold, so
  // residue from a recycled block is a value it actually probes for.
  {
    oracle_t p;
    vertex_t const nv = 8;
    auto g            = make_empty_graph(handle, nv);

    // walk every vertex up through all three classes one key at a time, so each
    // promotion happens with a different live count and a different tail length
    for (vertex_t k = 0; k < 40; ++k) {
      std::vector<vertex_t> s, d2;
      for (vertex_t v = 0; v < nv; ++v) {
        // staggered so vertices sit in different classes at the same moment
        if (k < 4 + v * 4) {
          s.push_back(v);
          d2.push_back(100 + k);
        }
      }
      if (s.empty()) { continue; }
      insert_host(handle, g, p, s, d2);
      check_probe_exhaustive(handle, g, p, nv, 90, 150, "staggered promotion");
    }
    check_against_oracle(handle, g, p, "after staggered promotions");

    // now push one vertex tall so the overflow repack path runs, and re-sweep
    std::vector<vertex_t> big_s, big_d;
    for (vertex_t k = 0; k < 120; ++k) {
      big_s.push_back(vertex_t{0});
      big_d.push_back(500 + k);
    }
    insert_host(handle, g, p, big_s, big_d);
    {
      auto const loc = to_host(handle, g.descriptors());
      check(cugraph::molt_height(loc[0].locator) >= 2, "the repacked vertex is tall");
    }
    check_against_oracle(handle, g, p, "after the repack");
    check_probe_exhaustive(handle, g, p, nv, 480, 640, "repack tail padding");
    check_probe_exhaustive(handle, g, p, nv, 90, 150, "repack leaves others intact");
  }

  // 17. the one key the padding contract cannot answer. Dead slots hold
  // invalid_vertex_id, so a query FOR it would match padding; the probe rejects
  // it on entry instead. No edge can hold it either, so false is also correct.
  {
    oracle_t s;
    auto g = make_empty_graph(handle, vertex_t{2});
    insert_host(handle, g, s, {0, 0, 1}, {7, 8, 9});

    std::vector<vertex_t> qs{0, 1};
    std::vector<vertex_t> qd{std::numeric_limits<vertex_t>::max(),
                             std::numeric_limits<vertex_t>::max()};
    auto d_qs = to_device(handle, qs);
    auto d_qd = to_device(handle, qd);
    auto found = cugraph::detail::molt_lookup_edges<vertex_t, edge_t>(
      handle,
      g.view().device_view(),
      raft::device_span<vertex_t const>(d_qs.data(), d_qs.size()),
      raft::device_span<vertex_t const>(d_qd.data(), d_qd.size()));
    auto const hf = to_host(handle, found);
    int hits      = 0;
    for (auto f : hf) {
      if (f != 0) { ++hits; }
    }
    check(hits == 0, "the pad sentinel is never reported as an edge");
  }

  // 19. insert into a PARTITIONED vertex. Everything above grows an index; a
  // partitioned vertex has none, so the key is placed by hashing it and the
  // overflow goes into a fresh level rather than a split. The invariant under
  // test is that growing a vertex never re-addresses the keys already in it:
  // level 0's bucket count is frozen at build, so a lookup after the insert has
  // to find the build's keys at the build's addresses.
  std::printf("MOLT insert, partitioned\n");

  // 19a. one hub, a disjoint batch, then the same batch again
  {
    oracle_t o;
    vertex_t const nv   = 4;
    vertex_t const base = 3000;
    std::vector<vertex_t> s, d;
    for (vertex_t k = 0; k < base; ++k) {
      s.push_back(0);
      d.push_back(k);
    }
    auto g = make_partitioned_graph(handle, nv, s, d, o);

    check(levels_of(handle, g, 0) == 1, "hub builds partitioned, one level");
    check_against_oracle(handle, g, o, "partitioned hub as built");

    std::vector<vertex_t> as, ad;
    for (vertex_t k = base; k < base + 500; ++k) {
      as.push_back(0);
      ad.push_back(k);
    }
    auto const n1 = insert_host(handle, g, o, as, ad);
    check(n1 == 500, "partitioned insert applies every new key");
    check_against_oracle(handle, g, o, "after partitioned insert");

    auto const lv = levels_of(handle, g, 0);
    check(lv >= 1 && lv <= cugraph::molt_max_levels, "level count stays in range");
    std::printf("      hub +500: %u level(s)\n", lv);

    // Level 0's range must still be the one the BUILD used, whatever the insert
    // did to the degree. This is the assertion the whole growth record exists
    // for, and reading it back is cheaper than inferring it from a lookup miss.
    {
      auto const rows = to_host(handle, g.growth_rows());
      check(!rows.empty() &&
              rows[0].buckets == cugraph::molt_partition_buckets<vertex_t, edge_t>(base),
            "level 0 keeps the build's hash range across insert");
    }

    auto const n2 = insert_host(handle, g, o, as, ad);
    check(n2 == 0, "partitioned re-insert applies nothing");
    check_against_oracle(handle, g, o, "after partitioned re-insert");
  }

  // 19b. grow one hub in chunks, well past the first new level. Each chunk
  // re-verifies, so the first chunk that loses a key names itself.
  {
    oracle_t o;
    vertex_t const base = 2000;
    std::vector<vertex_t> s, d;
    for (vertex_t k = 0; k < base; ++k) {
      s.push_back(0);
      d.push_back(k);
    }
    auto g = make_partitioned_graph(handle, 2, s, d, o);

    for (vertex_t chunk = 0; chunk < 8; ++chunk) {
      std::vector<vertex_t> as, ad;
      for (vertex_t j = 0; j < 1000; ++j) {
        as.push_back(0);
        ad.push_back(base + chunk * 1000 + j);
      }
      auto const n = insert_host(handle, g, o, as, ad);
      check(n == 1000, "chunked partitioned insert applies its batch");
      check_against_oracle(handle, g, o, "chunk " + std::to_string(chunk));
    }
    auto const lv = levels_of(handle, g, 0);
    check(lv <= cugraph::molt_max_levels, "chunked growth respects molt_max_levels");
    std::printf("      hub 2000 -> 10000: %u level(s)\n", lv);
  }

  // 19c. a batch that mixes a partitioned major with an indexed one. Insert
  // splits the batch and routes the two halves down different pipelines, so a
  // mis-split shows up as keys applied to the wrong structure.
  {
    oracle_t o;
    std::vector<vertex_t> s, d;
    for (vertex_t k = 0; k < 3000; ++k) {
      s.push_back(0);
      d.push_back(k);
    }
    for (vertex_t k = 0; k < 5; ++k) {
      s.push_back(1);
      d.push_back(10000 + k);
    }
    auto g = make_partitioned_graph(handle, 3, s, d, o);
    check(levels_of(handle, g, 0) == 1, "mixed: v0 is partitioned");
    check(levels_of(handle, g, 1) == 0, "mixed: v1 is not partitioned");

    std::vector<vertex_t> as, ad;
    for (vertex_t k = 0; k < 400; ++k) {
      as.push_back(0);
      ad.push_back(20000 + k);
    }
    for (vertex_t k = 0; k < 40; ++k) {
      as.push_back(1);
      ad.push_back(30000 + k);
    }
    auto const n = insert_host(handle, g, o, as, ad);
    check(n == 440, "mixed batch applies both halves");
    check_against_oracle(handle, g, o, "after mixed partitioned/indexed batch");

    auto const n2 = insert_host(handle, g, o, as, ad);
    check(n2 == 0, "mixed re-insert applies nothing");
  }

  // 19d. the padding contract on a grown vertex. A new level is a fresh run of
  // blocks off the bump cursor, so its unused slots carry whatever the
  // allocator last left there; a dense sweep is the only thing that sees it.
  {
    oracle_t o;
    vertex_t const nv = 4;
    std::vector<vertex_t> s, d;
    for (vertex_t v = 0; v < nv; ++v) {
      for (vertex_t k = 0; k < 600; ++k) {
        s.push_back(v);
        d.push_back(k);
      }
    }
    auto g = make_partitioned_graph(handle, nv, s, d, o);

    std::vector<vertex_t> as, ad;
    for (vertex_t v = 0; v < nv; ++v) {
      for (vertex_t k = 600; k < 900; ++k) {
        as.push_back(v);
        ad.push_back(k);
      }
    }
    insert_host(handle, g, o, as, ad);
    check_against_oracle(handle, g, o, "partitioned sweep, extract");
    check_probe_exhaustive(handle, g, o, nv, 0, 1000, "partitioned, grown");
  }

  // 20. DELETE from a partitioned vertex. This path was refused outright until
  // the tombstone erase replaced swap-with-last, and the hazard it has to clear
  // is not "is the key gone" but "can a hole make a later probe stop early". The
  // stop rule says a bucket with room never displaced anything, which holds only
  // while a filled slot stays filled, so every case below finishes with
  // check_probe_exhaustive: that asks about EVERY key in a dense range, so a key
  // the hole has made unreachable shows up as a miss on a key the oracle holds,
  // which no extraction check would catch.
  std::printf("MOLT delete, partitioned\n");

  // 20a. delete from level 0 of a vertex the BUILD made, nothing grown yet.
  {
    oracle_t o;
    vertex_t const nv   = 3;
    vertex_t const base = 2000;
    std::vector<vertex_t> s, d;
    for (vertex_t v = 0; v < nv; ++v) {
      for (vertex_t k = 0; k < base; ++k) {
        s.push_back(v);
        d.push_back(k);
      }
    }
    auto g = make_partitioned_graph(handle, nv, s, d, o);
    check(levels_of(handle, g, 0) == 1, "20a: built hub is partitioned, one level");

    // Scattered rather than contiguous, so the holes land in unrelated buckets
    // and one of them is very likely inside a full bucket that displaced a key.
    std::vector<vertex_t> ds, dd;
    for (vertex_t k = 0; k < base; k += 7) {
      ds.push_back(0);
      dd.push_back(k);
    }
    auto const want = static_cast<edge_t>(ds.size());
    auto const n    = delete_host(handle, g, o, ds, dd);
    check(n == want, "20a: every targeted key is erased");
    check(degree_of(handle, g, 0) == static_cast<uint64_t>(base) - ds.size(),
          "20a: the degree falls by exactly the keys removed");

    check_against_oracle(handle, g, o, "20a: after level-0 deletes");
    check_probe_exhaustive(handle, g, o, nv, 0, base, "20a: level-0 deletes");

    // Erasing the same keys again must find nothing, which is the check that the
    // tombstone is a real absence and not a bucket the probe skipped.
    auto const again = delete_host(handle, g, o, ds, dd);
    check(again == 0, "20a: re-deleting an erased key removes nothing");
  }

  // 20b. delete from a vertex that spans SEVERAL levels, taking keys from the
  // build's level 0 and from every level insert added. This is the case the
  // per-level erase walk exists for: a key's level is not a function of the key,
  // so the erase has to try them in placement order.
  {
    oracle_t o;
    vertex_t const base = 1000;
    std::vector<vertex_t> s, d;
    for (vertex_t k = 0; k < base; ++k) {
      s.push_back(0);
      d.push_back(k);
    }
    auto g = make_partitioned_graph(handle, 2, s, d, o);

    vertex_t next = base;
    for (vertex_t round = 0; round < 4; ++round) {
      std::vector<vertex_t> as, ad;
      auto const add = static_cast<vertex_t>(1000 * (round + 1));
      for (vertex_t j = 0; j < add; ++j) {
        as.push_back(0);
        ad.push_back(next + j);
      }
      next += add;
      insert_host(handle, g, o, as, ad);
    }
    auto const lv = levels_of(handle, g, 0);
    check(lv >= 3, "20b: the vertex really spans several levels");
    std::printf("      20b: %u level(s) before delete\n", lv);

    // Every ninth key over the WHOLE range, so the victims are spread across
    // level 0 and every level above it.
    std::vector<vertex_t> ds, dd;
    for (vertex_t k = 0; k < next; k += 9) {
      ds.push_back(0);
      dd.push_back(k);
    }
    auto const before = degree_of(handle, g, 0);
    auto const n      = delete_host(handle, g, o, ds, dd);
    check(n == static_cast<edge_t>(ds.size()), "20b: a key is erased from whichever level holds it");
    check(degree_of(handle, g, 0) == before - ds.size(), "20b: the degree falls by the keys removed");

    check_against_oracle(handle, g, o, "20b: after multi-level deletes");
    check_probe_exhaustive(handle, g, o, 2, 0, next, "20b: multi-level deletes");
  }

  // 20c. THE LEVEL IS NO LONGER FROZEN. Delete lowers the degree, which raises
  // molt_partition_admits by exactly the keys removed, so the very next batch
  // should land in the holes rather than forcing a new level. The level count
  // not moving is the assertion; the keys being found again is the safety net.
  {
    oracle_t o;
    vertex_t const base = 1500;
    std::vector<vertex_t> s, d;
    for (vertex_t k = 0; k < base; ++k) {
      s.push_back(0);
      d.push_back(k);
    }
    auto g = make_partitioned_graph(handle, 2, s, d, o);

    std::vector<vertex_t> ds, dd;
    for (vertex_t k = 0; k < base; k += 3) {
      ds.push_back(0);
      dd.push_back(k);
    }
    delete_host(handle, g, o, ds, dd);
    auto const lv_after_del = levels_of(handle, g, 0);

    // Put the same keys back. They hash where they always did, so each one is
    // looking for the slot its own delete freed.
    auto const n = insert_host(handle, g, o, ds, dd);
    check(n == static_cast<edge_t>(ds.size()), "20c: the freed slots take the keys back");
    check(levels_of(handle, g, 0) == lv_after_del,
          "20c: refilling holes creates no new level, so the level was unfrozen");
    check(degree_of(handle, g, 0) == static_cast<uint64_t>(base),
          "20c: the degree is back where it started");

    check_against_oracle(handle, g, o, "20c: after delete then refill");
    check_probe_exhaustive(handle, g, o, 2, 0, base, "20c: delete then refill");
  }

  // 20d. empty a partitioned vertex completely, then use it again. Degree zero
  // with levels still allocated is the state nothing else reaches, and the
  // refill has to work without a build.
  {
    oracle_t o;
    vertex_t const base = 800;
    std::vector<vertex_t> s, d;
    for (vertex_t k = 0; k < base; ++k) {
      s.push_back(0);
      d.push_back(k);
    }
    for (vertex_t k = 0; k < 5; ++k) {
      s.push_back(1);
      d.push_back(k);
    }
    auto g = make_partitioned_graph(handle, 2, s, d, o);

    std::vector<vertex_t> ds, dd;
    for (vertex_t k = 0; k < base; ++k) {
      ds.push_back(0);
      dd.push_back(k);
    }
    auto const n = delete_host(handle, g, o, ds, dd);
    check(n == static_cast<edge_t>(base), "20d: every key of the vertex is erased");
    check(degree_of(handle, g, 0) == 0, "20d: an emptied partitioned vertex has degree 0");
    // check_against_oracle is skipped here on purpose: its tail asserts that a
    // vertex of degree <= 7 is height 1, which is true of a vertex the build
    // made small and false of a partitioned one delete has emptied. The probe
    // sweep below is the stronger check anyway, since it asks about every key.
    check_probe_exhaustive(handle, g, o, 2, 0, base, "20d: emptied vertex answers no to everything");

    std::vector<vertex_t> as, ad;
    for (vertex_t k = 0; k < 100; ++k) {
      as.push_back(0);
      ad.push_back(5000 + k);
    }
    auto const n2 = insert_host(handle, g, o, as, ad);
    check(n2 == 100, "20d: an emptied vertex accepts new keys");
    check_against_oracle(handle, g, o, "20d: emptied then refilled");
  }

  // 20e. a batch that deletes from a partitioned major and an indexed one at
  // once, which is where the dispatch in molt_delete_edges can go wrong quietly:
  // the two halves take different erase paths and a mis-split loses one of them.
  {
    oracle_t o;
    std::vector<vertex_t> s, d;
    for (vertex_t k = 0; k < 3000; ++k) {
      s.push_back(0);
      d.push_back(k);
    }
    for (vertex_t k = 0; k < 40; ++k) {
      s.push_back(1);
      d.push_back(10000 + k);
    }
    auto g = make_partitioned_graph(handle, 3, s, d, o);
    check(levels_of(handle, g, 0) == 1, "20e: v0 is partitioned");

    std::vector<vertex_t> ds, dd;
    for (vertex_t k = 0; k < 3000; k += 11) {
      ds.push_back(0);
      dd.push_back(k);
    }
    for (vertex_t k = 0; k < 40; k += 4) {
      ds.push_back(1);
      dd.push_back(10000 + k);
    }
    auto const n = delete_host(handle, g, o, ds, dd);
    check(n == static_cast<edge_t>(ds.size()), "20e: both halves of the batch are erased");
    check_against_oracle(handle, g, o, "20e: after mixed partitioned/indexed delete");
    check_probe_exhaustive(handle, g, o, 3, 0, 3000, "20e: mixed delete, partitioned range");
    check_probe_exhaustive(handle, g, o, 3, 10000, 10040, "20e: mixed delete, indexed range");
  }

  // 21a. THE RECLAIM'S WHOLE POINT: grow a hub to several levels, delete most of
  // it, and give the upper levels back. The oracle must be untouched by a pass
  // whose entire job is to move keys, which is the one thing nothing else in the
  // structure is allowed to do, and the vertex must come back to one level.
  {
    oracle_t o;
    std::vector<vertex_t> s, d;
    for (vertex_t k = 0; k < 400; ++k) {
      s.push_back(0);
      d.push_back(k);
    }
    auto g = make_partitioned_graph(handle, 2, s, d, o);

    // Four rounds, each doubling, which is the only way to reach depth: a spill
    // creates exactly one level per call. See molt_level_buckets.
    vertex_t next = 400;
    for (int round = 0; round < 4; ++round) {
      std::vector<vertex_t> is, id;
      auto const want = static_cast<vertex_t>(o[0].size());
      for (vertex_t k = 0; k < want; ++k) {
        is.push_back(0);
        id.push_back(next + k);
      }
      next += want;
      insert_host(handle, g, o, is, id);
    }
    auto const deep = levels_of(handle, g, 0);
    check(deep >= 3, "21a: the hub reached three levels or more");

    // ONE LEVEL IS REACHABLE ONLY WHEN THE SURVIVORS FIT `load * nb0`, and nb0
    // is frozen at the degree the BUILD saw, not the degree the inserts reached.
    // This hub was built at 400, so nb0 = 15 and level 0 holds 420 keys forever;
    // a 16x growth deleted down to 80% leaves 1280 survivors, which correctly
    // needs a second level. Keeping every twentieth key is what puts the
    // survivors inside level 0. Every twentieth rather than a prefix so the
    // holes are spread across every level rather than clustered in one.
    std::vector<vertex_t> ds, dd;
    for (vertex_t k = 0; k < next; ++k) {
      if ((k % 20) == 0) { continue; }
      ds.push_back(0);
      dd.push_back(k);
    }
    auto const gone = delete_host(handle, g, o, ds, dd);
    check(gone == static_cast<edge_t>(ds.size()), "21a: the big batch is erased");
    check(o[0].size() * 1u <= 420u, "21a: the survivors fit level 0");
    check_against_oracle(handle, g, o, "21a: after the big delete");

    auto const released = reclaim_host(handle, g, {0});
    check(released > 0, "21a: the reclaim gave units back");
    check(levels_of(handle, g, 0) == 1, "21a: the hub is back to one level");
    check(degree_of(handle, g, 0) == o[0].size(), "21a: the degree survived the move");
    check_against_oracle(handle, g, o, "21a: after the reclaim");
    check_probe_exhaustive(handle, g, o, 2, 0, next, "21a: every key after the reclaim");
  }

  // 21b. The two-level outcome, which is the branch 21a never takes: delete only
  // a little, so the survivors still outrun level 0's capacity and the remainder
  // needs a level of its own. The new level must be SIZED FROM THE REMAINDER
  // rather than floored at twice the level below, or the pass gives back most of
  // what it reclaimed; and a key that lands in it must have level 1 named in its
  // level-0 home word or a reader consulting the word skips it.
  {
    oracle_t o;
    std::vector<vertex_t> s, d;
    for (vertex_t k = 0; k < 200; ++k) {
      s.push_back(0);
      d.push_back(k);
    }
    auto g = make_partitioned_graph(handle, 2, s, d, o);

    vertex_t next = 200;
    for (int round = 0; round < 3; ++round) {
      std::vector<vertex_t> is, id;
      auto const want = static_cast<vertex_t>(o[0].size());
      for (vertex_t k = 0; k < want; ++k) {
        is.push_back(0);
        id.push_back(next + k);
      }
      next += want;
      insert_host(handle, g, o, is, id);
    }

    std::vector<vertex_t> ds, dd;
    for (vertex_t k = 0; k < next; k += 4) {
      ds.push_back(0);
      dd.push_back(k);
    }
    delete_host(handle, g, o, ds, dd);

    auto const released = reclaim_host(handle, g, {0});
    check(released > 0, "21b: the reclaim gave units back");
    // Built at 200, so nb0 = 8 and level 0 caps at 224; 1200 survivors cannot
    // fit, and the remainder takes exactly one level rather than the four the
    // vertex grew.
    check(levels_of(handle, g, 0) == 2, "21b: exactly two levels remain");
    check_against_oracle(handle, g, o, "21b: after the reclaim");
    check_probe_exhaustive(handle, g, o, 2, 0, next, "21b: every key after the reclaim");
  }

  // 21c. Insert AFTER a reclaim, which is the test that the published shape is a
  // shape the rest of the code believes. The row still pins nb0 while the level
  // count says one, so molt_partition_range has to read it rather than recompute
  // it from a degree the deletes lowered, and molt_partition_admits has to see
  // the slack the reclaim left instead of spilling a fresh level immediately.
  // The new level also comes out of the retired range, which is the only test of
  // molt_pool_t::take_retired.
  {
    oracle_t o;
    std::vector<vertex_t> s, d;
    for (vertex_t k = 0; k < 600; ++k) {
      s.push_back(0);
      d.push_back(k);
    }
    auto g = make_partitioned_graph(handle, 2, s, d, o);

    std::vector<vertex_t> is, id;
    for (vertex_t k = 600; k < 1800; ++k) {
      is.push_back(0);
      id.push_back(k);
    }
    insert_host(handle, g, o, is, id);

    std::vector<vertex_t> ds, dd;
    for (vertex_t k = 0; k < 1800; ++k) {
      if ((k % 8) == 0) { continue; }
      ds.push_back(0);
      dd.push_back(k);
    }
    delete_host(handle, g, o, ds, dd);
    reclaim_host(handle, g, {0});
    check_against_oracle(handle, g, o, "21c: after the reclaim");

    std::vector<vertex_t> rs, rd;
    for (vertex_t k = 5000; k < 5150; ++k) {
      rs.push_back(0);
      rd.push_back(k);
    }
    auto const n = insert_host(handle, g, o, rs, rd);
    check(n == 150, "21c: a reclaimed vertex accepts new keys");
    check_against_oracle(handle, g, o, "21c: after inserting into a reclaimed vertex");
    check_probe_exhaustive(handle, g, o, 2, 0, 1800, "21c: old range after reinsert");
    check_probe_exhaustive(handle, g, o, 2, 5000, 5150, "21c: new range after reinsert");
  }

  // 21d. Nothing to give back, which has to be free rather than wrong: a hub
  // that was never deleted from owns exactly the buckets its keys need, and a
  // one-level vertex has no upper level to release at all.
  {
    oracle_t o;
    std::vector<vertex_t> s, d;
    for (vertex_t k = 0; k < 500; ++k) {
      s.push_back(0);
      d.push_back(k);
    }
    auto g = make_partitioned_graph(handle, 3, s, d, o);

    check(reclaim_host(handle, g, {0, 1, 2}) == 0, "21d: a one-level hub releases nothing");
    check(levels_of(handle, g, 0) == 1, "21d: and is left alone");
    check_against_oracle(handle, g, o, "21d: untouched by a reclaim with no work");

    std::vector<vertex_t> is, id;
    for (vertex_t k = 500; k < 2000; ++k) {
      is.push_back(0);
      id.push_back(k);
    }
    insert_host(handle, g, o, is, id);
    check(reclaim_host(handle, g, {0, 1, 2}) == 0, "21d: a full hub releases nothing");
    check_against_oracle(handle, g, o, "21d: untouched by a reclaim of a full hub");
  }

  if (g_failures == 0) {
    std::printf("PASSED\n");
    return 0;
  }
  std::printf("FAILED (%d)\n", g_failures);
  return 1;
}
