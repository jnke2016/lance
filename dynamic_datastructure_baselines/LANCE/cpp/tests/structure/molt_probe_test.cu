/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Part D of docs/WT-CSR_blueprint_v1/WT-CSR_implementation, tested as Part E
 * item 4 asks: lookup of every present key and a sample of absent ones, degree
 * against the oracle, and range against the whole CSR row.
 *
 * Unlike molt_build_test.cu this reads NOTHING through a host mirror of the
 * pool. Every answer comes back through molt_probe.cuh, so what is under test is
 * the descent, the argmax over unordered separators, and the mask — the path the
 * rest of the system will use — rather than the placement arithmetic the build
 * test already covers.
 *
 * Every case here has DISTINCT keys per vertex, and the helper enforces it by
 * deduplicating its input. That is not test convenience, it is the design: an
 * index that routes by disjoint key ranges cannot separate two leaves that hold
 * the same key, so a repeated neighbour breaks the argmax (it picks the first
 * child with that separator, which need not be the one holding the key) and it
 * breaks the range filter (two children with an empty range between them). MOLT
 * treats an adjacency as a SET, which is also what makes insert idempotent
 * (item 13). The build path does not enforce it yet; see the note in Part D.
 */

#include "structure/detail/molt_build.cuh"
#include "structure/detail/molt_probe.cuh"
#include "structure/detail/molt_repartition.cuh"
#include "structure/detail/structure_utils.cuh"

#include <cugraph/graph.hpp>
#include <cugraph/molt_graph.hpp>

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {

int g_failures = 0;

// MOLT_ICEBERG=1 reruns every case below against the second-choice placement
// rule (molt_next_bucket). An environment variable rather than a per-case
// argument because the rule is graph-global and the point is to hold the oracles
// fixed while it changes: a build and a read that disagree about it do not
// answer slowly, they answer wrongly, so the whole suite is the test.
bool const g_iceberg = std::getenv("MOLT_ICEBERG") != nullptr;

void check(bool condition, std::string const& what)
{
  if (!condition) {
    std::printf("    FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

using vertex_t = int32_t;
using edge_t   = int32_t;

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

/**
 * @brief Reverse the slot order of every entry of every index node.
 *
 * Slot order is not an invariant of the structure: a split publishes its new
 * separator into whichever slot is free, so entries are unordered from the first
 * mutation onwards (decision A5 (8)). The build happens to leave them ascending,
 * which means a reader that binary-searched, or took the LAST lane whose
 * separator passed instead of the argmax, would pass every check in this file.
 * This kernel removes that accident before the mutation path exists to remove it
 * for real: the reads are run again afterwards and must give identical answers.
 *
 * Reversal rather than a shuffle because it is the maximal disorder available and
 * it breaks two assumptions at once — separators come out strictly descending,
 * and the pad slots move from a suffix to a prefix.
 */
template <typename vertex_t, typename edge_t>
__global__ static void reverse_node_entries(cugraph::molt_pool_view_t<vertex_t, edge_t> pool,
                                            cugraph::molt_unit_t internal_base,
                                            size_t num_nodes)
{
  using geometry = cugraph::molt_geometry_t<vertex_t, edge_t>;

  auto const tid  = threadIdx.x + blockIdx.x * blockDim.x;
  auto const lane = tid % raft::warp_size();
  size_t idx      = tid / raft::warp_size();

  while (idx < num_nodes) {
    auto const unit =
      internal_base + static_cast<cugraph::molt_unit_t>(geometry::node_units) * idx;

    auto* keys  = pool.node_keys(unit);
    auto* child = pool.node_child(unit);

    if (lane < geometry::fanout) {
      auto const key   = keys[lane];
      auto const value = child[lane];

      __syncwarp();

      keys[geometry::fanout - 1 - lane]  = key;
      child[geometry::fanout - 1 - lane] = value;
    }

    idx += gridDim.x * (blockDim.x / raft::warp_size());
  }
}

// the three reads, against the oracle. Called before and after the node entries
// are shuffled, because the answers must not depend on slot order.
void check_reads(raft::handle_t const& handle,
                 cugraph::molt_device_view_t<vertex_t, edge_t> const& view,
                 oracle_t const& oracle,
                 vertex_t num_vertices,
                 size_t num_edges,
                 std::string const& label,
                 bool partition = false);

void run_probe(raft::handle_t const& handle,
               std::string const& name,
               vertex_t num_vertices,
               std::vector<vertex_t> const& srcs_in,
               std::vector<vertex_t> const& dsts_in,
               bool inline_low_degree = false,
               bool partition         = false)
{
  // The oracle and the deduplication in one pass: a std::set per vertex is the
  // adjacency MOLT is able to represent.
  std::map<vertex_t, std::set<vertex_t>> oracle;
  for (size_t i = 0; i < srcs_in.size(); ++i) {
    oracle[srcs_in[i]].insert(dsts_in[i]);
  }

  std::vector<vertex_t> srcs, dsts;
  for (auto const& [v, nbrs] : oracle) {
    for (auto key : nbrs) {
      srcs.push_back(v);
      dsts.push_back(key);
    }
  }

  std::printf("  %s (V=%d, E=%zu)\n", name.c_str(), num_vertices, srcs.size());

  auto d_srcs = to_device(handle, srcs);
  auto d_dsts = to_device(handle, dsts);

  rmm::device_uvector<edge_t> compressed_offsets(0, handle.get_stream());
  rmm::device_uvector<vertex_t> minors(0, handle.get_stream());

  std::forward_as_tuple(compressed_offsets, minors, std::ignore) =
    cugraph::detail::sort_and_compress_edgelist<vertex_t, edge_t, false>(
      handle,
      std::move(d_srcs),
      std::move(d_dsts),
      vertex_t{0},
      std::optional<vertex_t>{std::nullopt},
      num_vertices,
      vertex_t{0},
      num_vertices,
      std::numeric_limits<size_t>::max());

  auto [descriptors, pool] =
    cugraph::detail::build_molt<vertex_t, edge_t>(handle,
                                                 std::move(compressed_offsets),
                                                 std::move(minors),
                                                 num_vertices,
                                                 inline_low_degree,
                                                 partition,
                                                 partition && g_iceberg);

  cugraph::molt_device_view_t<vertex_t, edge_t> view{
    raft::device_span<cugraph::molt_descriptor_t const>(descriptors.data(), descriptors.size()),
    pool.view(),
    pool.layout(),
    inline_low_degree,
    partition && g_iceberg};

  check_reads(handle, view, oracle, num_vertices, srcs.size(), "as built", partition);

  using geometry = cugraph::molt_geometry_t<vertex_t, edge_t>;

  // A partitioned vertex addresses its keys by hashing them, so it has no index
  // to shuffle and the section below has nothing to say about it.
  if (partition) { return; }

  auto const& layout   = pool.layout();
  auto const num_nodes = static_cast<size_t>(
    (layout.units[geometry::multi_leaf_class] - layout.internal_base) / geometry::node_units);

  if (num_nodes > 0) {
    raft::grid_1d_warp_t update_grid(
      num_nodes, 128, handle.get_device_properties().maxGridSize[0]);

    reverse_node_entries<vertex_t, edge_t>
      <<<update_grid.num_blocks, update_grid.block_size, 0, handle.get_stream()>>>(
        pool.view(), layout.internal_base, num_nodes);
    handle.sync_stream();

    check_reads(handle, view, oracle, num_vertices, srcs.size(), "with slots reversed");
  }
}

void check_reads(raft::handle_t const& handle,
                 cugraph::molt_device_view_t<vertex_t, edge_t> const& view,
                 oracle_t const& oracle,
                 vertex_t num_vertices,
                 size_t num_edges,
                 std::string const& label,
                 bool partition)
{
  // 1. degree, which touches no block at all (requirement 51)
  auto const degrees = to_host(
    handle, cugraph::detail::molt_compute_degrees<vertex_t, edge_t>(handle, view.descriptors));

  bool degrees_match = degrees.size() == static_cast<size_t>(num_vertices);
  for (vertex_t v = 0; v < num_vertices && degrees_match; ++v) {
    auto const it = oracle.find(v);
    degrees_match = degrees[v] == static_cast<edge_t>((it == oracle.end()) ? 0 : it->second.size());
  }
  check(degrees_match, label + ": every degree comes back from lane 0 of the descriptor");

  // 2. range, over every vertex at once, compared against the whole CSR
  //    (requirement 52, stage S8 check 3). do_expensive_check on, so each warp's
  //    written count is also compared against the degree it was given room for.
  auto [d_offsets, d_keys] =
    cugraph::detail::molt_extract_adjacency<vertex_t, edge_t>(handle, view, true);

  auto const offsets = to_host(handle, d_offsets);
  auto const keys    = to_host(handle, d_keys);

  check(offsets.size() == static_cast<size_t>(num_vertices) + 1,
        label + ": the recovered offset array has one entry per vertex plus one");
  check(keys.size() == num_edges, label + ": the descent recovers exactly the edge count");

  bool rows_match = true;
  for (vertex_t v = 0; v < num_vertices && rows_match; ++v) {
    auto const it = oracle.find(v);
    std::vector<vertex_t> const expected =
      (it == oracle.end()) ? std::vector<vertex_t>{}
                           : std::vector<vertex_t>(it->second.begin(), it->second.end());

    std::vector<vertex_t> got(keys.begin() + offsets[v], keys.begin() + offsets[v + 1]);

    // Ascending, because the walk takes the children in separator order and the
    // build packs each leaf ascending from slot 0 — neither of which is slot
    // order, which is why this still holds with the slots reversed.
    //
    // A partitioned row is the one exception: its keys come back in bucket order,
    // which is the hash, so only the CONTENTS are a claim. Sorting the row rather
    // than comparing as sets keeps every other part of the claim — a duplicate,
    // a dropped key, or a pad read as a key still fails here.
    if (partition && expected.size() > static_cast<size_t>(
                                         cugraph::molt_geometry_t<vertex_t, edge_t>::max_slots)) {
      std::sort(got.begin(), got.end());
    }

    rows_match = got == expected;
    if (!rows_match) {
      std::printf("    first mismatching row is vertex %d (%zu keys, expected %zu)\n",
                  v,
                  got.size(),
                  expected.size());
    }
  }
  check(rows_match, label + ": every adjacency row round-trips through the index descent");

  // 3. lookup: every present key, then absent ones chosen to hit each way a
  //    descent can fail — below the whole subtree, above it, and inside its range
  //    but in no leaf (requirement 50)
  std::vector<vertex_t> majors, minors_q;
  std::vector<uint8_t> expected_found;

  for (auto const& [v, nbrs] : oracle) {
    for (auto key : nbrs) {
      majors.push_back(v);
      minors_q.push_back(key);
      expected_found.push_back(1);
    }
  }

  auto const absent_probe = [&](vertex_t v, vertex_t key) {
    auto const it = oracle.find(v);
    if (it != oracle.end() && it->second.count(key) > 0) { return; }
    majors.push_back(v);
    minors_q.push_back(key);
    expected_found.push_back(0);
  };

  for (vertex_t v = 0; v < num_vertices; ++v) {
    // The one key the padding contract cannot answer from the block itself:
    // molt_slot_dead is what a dead slot holds, so asking for it must be rejected
    // before any compare (requirement 134).
    absent_probe(v, cugraph::molt_slot_dead<vertex_t>);

    auto const it = oracle.find(v);
    if (it == oracle.end() || it->second.empty()) {
      // an isolated vertex: height 0, so the probe returns before any block read
      absent_probe(v, vertex_t{0});
      absent_probe(v, vertex_t{7});
      continue;
    }

    auto const smallest = *it->second.begin();
    auto const largest  = *it->second.rbegin();

    if (smallest > 0) { absent_probe(v, smallest - 1); }  // below every separator
    absent_probe(v, largest + 1);                        // above the last leaf
    absent_probe(v, largest + 1000);

    // inside the covered range but absent: walk the row looking for a gap
    vertex_t previous = smallest;
    for (auto key : it->second) {
      if (key > previous + 1) {
        absent_probe(v, previous + 1);
        break;
      }
      previous = key;
    }
  }

  auto const d_majors   = to_device(handle, majors);
  auto const d_minors_q = to_device(handle, minors_q);

  auto const check_lookup = [&](cugraph::detail::molt_lookup_mode_t mode, char const* mode_name) {
    auto const found =
      to_host(handle,
              cugraph::detail::molt_lookup_edges<vertex_t, edge_t>(
                handle,
                view,
                raft::device_span<vertex_t const>(d_majors.data(), d_majors.size()),
                raft::device_span<vertex_t const>(d_minors_q.data(), d_minors_q.size()),
                mode));

    size_t wrong_present = 0;
    size_t wrong_absent  = 0;
    for (size_t i = 0; i < found.size(); ++i) {
      if (found[i] == expected_found[i]) { continue; }
      if (expected_found[i] == 1) {
        ++wrong_present;
      } else {
        ++wrong_absent;
      }
    }

    auto const tag = label + " [" + mode_name + "]";
    check(wrong_present == 0,
          tag + ": every present key is found (" + std::to_string(wrong_present) + " missed of " +
            std::to_string(num_edges) + ")");
    check(wrong_absent == 0,
          tag + ": no absent key is found (" + std::to_string(wrong_absent) + " false hits of " +
            std::to_string(found.size() - num_edges) + ")");
  };

  check_lookup(cugraph::detail::molt_lookup_mode_t::warp_per_query, "warp_per_query");
  check_lookup(cugraph::detail::molt_lookup_mode_t::thread_per_query, "thread_per_query");
}

// distinct keys, taken from a shuffled range so the row is not a run
std::vector<vertex_t> distinct_keys(size_t how_many, vertex_t span, uint32_t seed)
{
  std::vector<vertex_t> pool(static_cast<size_t>(span));
  std::iota(pool.begin(), pool.end(), vertex_t{0});

  std::mt19937 gen{seed};
  std::shuffle(pool.begin(), pool.end(), gen);
  pool.resize(how_many);

  return pool;
}

}  // namespace

int main()
{
  raft::handle_t handle{};

  std::printf("molt_probe\n");

  {
    // example_0: every degree is at most 7, so every vertex is one 32 B leaf and
    // the descent is a single fetch
    std::vector<vertex_t> const srcs{0, 0, 0, 1, 2, 2, 2, 2, 3, 3};
    std::vector<vertex_t> const dsts{3, 7, 9, 2, 0, 3, 5, 8, 1, 6};
    run_probe(handle, "example_0, height 1, class 0", 4, srcs, dsts);
  }

  {
    // example_0 step 3: v2 at degree 20 is a 128 B leaf, still height 1, so the
    // slot count comes from the descriptor's size class rather than from a node
    std::vector<vertex_t> srcs{0, 0, 0, 1, 3, 3};
    std::vector<vertex_t> dsts{3, 7, 9, 2, 1, 6};
    for (auto key : distinct_keys(20, 200, 11)) {
      srcs.push_back(2);
      dsts.push_back(key);
    }
    run_probe(handle, "example_0 step 3, v2 at degree 20", 4, srcs, dsts);
  }

  {
    // example_0 step 5: v2 at degree 70 is three leaves under one index node, so
    // this is the smallest case that exercises the argmax
    std::vector<vertex_t> srcs{0, 0, 0, 1, 3, 3};
    std::vector<vertex_t> dsts{3, 7, 9, 2, 1, 6};
    for (auto key : distinct_keys(70, 1000, 13)) {
      srcs.push_back(2);
      dsts.push_back(key);
    }
    run_probe(handle, "example_0 step 5, v2 at degree 70", 4, srcs, dsts);
  }

  {
    // one vertex per class and per height boundary at fanout 16: 496 = 16 * 31
    // fills one index node exactly, 497 forces a third level
    std::vector<size_t> const degrees{0, 1, 7, 8, 15, 16, 31, 32, 62, 93, 495, 496, 497, 992};
    std::vector<vertex_t> srcs, dsts;
    for (vertex_t v = 0; v < static_cast<vertex_t>(degrees.size()); ++v) {
      for (auto key : distinct_keys(degrees[v], 4000, 17 + static_cast<uint32_t>(v))) {
        srcs.push_back(v);
        dsts.push_back(key);
      }
    }
    run_probe(handle,
              "class and height boundary degrees",
              static_cast<vertex_t>(degrees.size()),
              srcs,
              dsts);
  }

  {
    std::vector<vertex_t> const srcs{4, 4, 4, 2}, dsts{9, 1, 5, 7};
    run_probe(handle, "sparse with isolated vertices", 10, srcs, dsts);
  }

  {
    // a hub of degree 40000: 1291 leaves, height 4, so the walk pushes and pops
    // twice and the stack is actually used
    std::vector<vertex_t> srcs, dsts;
    for (auto key : distinct_keys(40000, 60000, 7)) {
      srcs.push_back(0);
      dsts.push_back(key);
    }
    for (vertex_t v = 1; v < 1000; ++v) {
      for (vertex_t i = 0; i < 3; ++i) {
        srcs.push_back(v);
        dsts.push_back((v * 7 + i * 11) % 997);
      }
    }
    run_probe(handle, "one hub at height 4", 1000, srcs, dsts);
  }

  {
    std::mt19937 gen{42};
    vertex_t const num_vertices = 5000;
    std::uniform_int_distribution<vertex_t> dist{0, num_vertices - 1};
    std::vector<vertex_t> srcs, dsts;
    for (size_t i = 0; i < 200000; ++i) {
      srcs.push_back(dist(gen));
      dsts.push_back(dist(gen));
    }
    run_probe(handle, "random, deduplicated", num_vertices, srcs, dsts);
  }

  std::printf("molt_probe, inline_low_degree\n");

  {
    // v1 (d=1) and v3 (d=2) are inlined; lookup must not read lane 1 as a
    // locator, and range must emit the packed keys
    std::vector<vertex_t> const srcs{0, 0, 0, 1, 2, 2, 2, 2, 3, 3};
    std::vector<vertex_t> const dsts{3, 7, 9, 2, 0, 3, 5, 8, 1, 6};
    run_probe(handle, "example_0, degree 1 and 2 inlined", 4, srcs, dsts, true);
  }

  {
    std::vector<vertex_t> const srcs{0, 1, 1, 3, 4}, dsts{7, 2, 9, 0, 5};
    run_probe(handle, "all vertices inlined", 5, srcs, dsts, true);
  }

  {
    std::vector<vertex_t> srcs{1, 3, 3};
    std::vector<vertex_t> dsts{4, 2, 9};
    for (auto key : distinct_keys(70, 1000, 19)) {
      srcs.push_back(0);
      dsts.push_back(key);
    }
    run_probe(handle, "inlined leaves beside a height-2 hub", 208, srcs, dsts, true);
  }

  {
    std::vector<size_t> const degrees{0, 1, 7, 8, 15, 16, 31, 32, 62, 93, 495, 496, 497, 992};
    std::vector<vertex_t> srcs, dsts;
    for (vertex_t v = 0; v < static_cast<vertex_t>(degrees.size()); ++v) {
      for (auto key : distinct_keys(degrees[v], 4000, 17 + static_cast<uint32_t>(v))) {
        srcs.push_back(v);
        dsts.push_back(key);
      }
    }
    run_probe(handle,
              "class and height boundary degrees",
              static_cast<vertex_t>(degrees.size()),
              srcs,
              dsts);
  }

  {
    std::vector<vertex_t> srcs, dsts;
    for (auto key : distinct_keys(40000, 60000, 7)) {
      srcs.push_back(0);
      dsts.push_back(key);
    }
    for (vertex_t v = 1; v < 1000; ++v) {
      for (vertex_t i = 0; i < 3; ++i) {
        srcs.push_back(v);
        dsts.push_back((v * 7 + i * 11) % 997);
      }
    }
    run_probe(handle, "one hub at height 4", 1000, srcs, dsts);
  }

  std::printf("molt_probe, partition\n");

  {
    // The boundary itself. max_slots is the last degree that fits one leaf, so it
    // must still be a plain leaf, and max_slots + 1 must be the first vertex that
    // hashes — the two rows that would silently swap if the test in shape_of
    // moved above the single-leaf returns.
    auto const cap = static_cast<size_t>(cugraph::molt_geometry_t<vertex_t, edge_t>::max_slots);
    std::vector<size_t> const degrees{0, 1, 7, cap - 1, cap, cap + 1, 2 * cap, 3 * cap + 5};
    std::vector<vertex_t> srcs, dsts;
    for (vertex_t v = 0; v < static_cast<vertex_t>(degrees.size()); ++v) {
      for (auto key : distinct_keys(degrees[v], 4000, 23 + static_cast<uint32_t>(v))) {
        srcs.push_back(v);
        dsts.push_back(key);
      }
    }
    run_probe(handle,
              "the leaf/partition boundary",
              static_cast<vertex_t>(degrees.size()),
              srcs,
              dsts,
              false,
              true);
  }

  {
    std::vector<size_t> const degrees{0, 1, 7, 8, 15, 16, 31, 32, 62, 93, 495, 496, 497, 992};
    std::vector<vertex_t> srcs, dsts;
    for (vertex_t v = 0; v < static_cast<vertex_t>(degrees.size()); ++v) {
      for (auto key : distinct_keys(degrees[v], 4000, 17 + static_cast<uint32_t>(v))) {
        srcs.push_back(v);
        dsts.push_back(key);
      }
    }
    run_probe(handle,
              "class and height boundary degrees",
              static_cast<vertex_t>(degrees.size()),
              srcs,
              dsts,
              false,
              true);
  }

  {
    // Contiguous keys, which is what an unmixed hash cannot survive: 0..2999 into
    // however many buckets, so a bucket index that carried any low-bit structure
    // of the key would pile every key into a few buckets and run the cascade off
    // the tail.
    std::vector<vertex_t> srcs, dsts;
    for (vertex_t key = 0; key < 3000; ++key) {
      srcs.push_back(0);
      dsts.push_back(key);
    }
    run_probe(handle, "contiguous keys, one vertex", 1, srcs, dsts, false, true);
  }

  {
    // Sparse high keys: same count, but spread over the top of the id space, so
    // the mixer is fed large values and the multiply-high range reduction has to
    // stay inside [0, nb).
    std::vector<vertex_t> srcs, dsts;
    for (vertex_t i = 0; i < 3000; ++i) {
      srcs.push_back(0);
      dsts.push_back(static_cast<vertex_t>(1000000 + i * 1024));
    }
    run_probe(handle, "high, strided keys", 1, srcs, dsts, false, true);
  }

  {
    // Every degree across the bucket boundary and across nb reaching 32, which
    // used to be where the spill tail appeared and is now just another bucket
    // count.
    std::vector<vertex_t> srcs, dsts;
    std::vector<edge_t> degrees;
    for (edge_t d = 33; d <= 120; ++d) {
      degrees.push_back(d);
    }
    for (edge_t d = 860; d <= 910; ++d) {
      degrees.push_back(d);
    }
    for (vertex_t v = 0; v < static_cast<vertex_t>(degrees.size()); ++v) {
      for (edge_t i = 0; i < degrees[v]; ++i) {
        srcs.push_back(v);
        dsts.push_back(static_cast<vertex_t>(5 + i * 3));
      }
    }
    run_probe(handle,
              "every degree across the bucket and tail boundaries",
              static_cast<vertex_t>(degrees.size()),
              srcs,
              dsts,
              false,
              true);
  }

  {
    // The hub that pays for this: 40000 keys is height 4 unpartitioned, so it is
    // the vertex the whole change exists for, and it is also the largest cascade
    // the tail has to absorb.
    std::vector<vertex_t> srcs, dsts;
    for (auto key : distinct_keys(40000, 60000, 7)) {
      srcs.push_back(0);
      dsts.push_back(key);
    }
    for (vertex_t v = 1; v < 1000; ++v) {
      for (vertex_t i = 0; i < 3; ++i) {
        srcs.push_back(v);
        dsts.push_back((v * 7 + i * 11) % 997);
      }
    }
    run_probe(handle, "one hub, partitioned", 1000, srcs, dsts, false, true);
  }

  {
    // partition and inline together: the two flags touch opposite ends of the
    // degree range, and lane 1 is a key in one and a locator in the other.
    std::vector<vertex_t> srcs{1, 3, 3};
    std::vector<vertex_t> dsts{4, 2, 9};
    for (auto key : distinct_keys(3000, 20000, 19)) {
      srcs.push_back(0);
      dsts.push_back(key);
    }
    run_probe(handle, "inlined leaves beside a partitioned hub", 208, srcs, dsts, true, true);
  }

  {
    std::mt19937 gen{42};
    vertex_t const num_vertices = 5000;
    std::uniform_int_distribution<vertex_t> dist{0, num_vertices - 1};
    std::vector<vertex_t> srcs, dsts;
    for (size_t i = 0; i < 200000; ++i) {
      srcs.push_back(dist(gen));
      dsts.push_back(dist(gen));
    }
    run_probe(handle, "random, deduplicated, partitioned", num_vertices, srcs, dsts, false, true);
  }

  if (g_failures == 0) {
    std::printf("PASSED\n");
    return 0;
  }
  std::printf("FAILED (%d)\n", g_failures);
  return 1;
}
