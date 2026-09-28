/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Checks build_molt() against a host-computed oracle: descending from a
 * vertex's descriptor to its leaves and reading the live slots must recover that
 * vertex's sorted adjacency, at every height. Same harness as
 * build_leaves_test.cu, and the golden vector is the graph from
 * docs/WT-CSR_blueprint_v1/example/example_0.
 */

#include "structure/detail/molt_build.cuh"
#include "structure/detail/structure_utils.cuh"

#include <cugraph/graph.hpp>
#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_graph_functions.hpp>

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace {

int g_failures = 0;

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
using mask_t   = geometry::mask_t;
using child_t  = geometry::child_t;

template <typename T>
std::vector<T> to_host(raft::handle_t const& handle, rmm::device_uvector<T> const& d)
{
  std::vector<T> h(d.size());
  raft::update_host(h.data(), d.data(), d.size(), handle.get_stream());
  handle.sync_stream();
  return h;
}

// The host mirror of molt_pool_view_t: the same shift, mask and multiply-add
// over host copies of the chunks. Deliberately written out rather than shared
// with the device view, so that a wrong constant in the view cannot agree with
// itself.
struct host_pool_t {
  std::vector<std::vector<vertex_t>> chunks[cugraph::molt_num_size_classes];

  vertex_t const* at(uint32_t size_class, cugraph::molt_unit_t unit) const
  {
    auto const chunk  = unit >> geometry::chunk_shift;
    auto const offset = unit & geometry::chunk_mask;
    return chunks[size_class].at(chunk).data() + offset * geometry::words_per_unit;
  }

  // No mask() accessor: the leaf's last word is a KEY now (requirement 134), and
  // liveness is read off the keys themselves in read_leaf below.

  child_t const* child(cugraph::molt_unit_t unit) const
  {
    return reinterpret_cast<child_t const*>(at(geometry::multi_leaf_class, unit) + geometry::fanout);
  }
};

// MOLT has two sentinels with opposite comparison properties, and a dead LEAF
// slot takes this one. molt_graph.hpp has to spell the value out because it cannot
// include graph.hpp, so this is where the two spellings are checked to agree
// (requirement 134).
static_assert(cugraph::molt_slot_dead<vertex_t> == cugraph::invalid_vertex_id<vertex_t>::value);

// keys of one leaf, live slots only and in slot order
void read_leaf(host_pool_t const& pool,
               uint32_t size_class,
               cugraph::molt_unit_t unit,
               std::vector<vertex_t>& out)
{
  auto const slots = geometry::class_slots(size_class);
  auto const* keys = pool.at(size_class, unit);

  // The live count is the length of the leading run of non-pad slots. That is the
  // whole liveness record now that the mask word is gone (requirement 134), so
  // this also checks the property the lookup probe depends on: once a pad slot
  // appears, EVERY slot above it must be pad too. A live key above a pad would
  // be unreachable to any degree-bounded probe, and a stale key above a pad
  // would be a false positive.
  size_t live = 0;
  while (live < slots && keys[live] != cugraph::invalid_vertex_id<vertex_t>::value) {
    ++live;
  }
  check(live > 0, "no empty block is allocated");

  for (size_t slot = live; slot < slots; ++slot) {
    check(keys[slot] == cugraph::invalid_vertex_id<vertex_t>::value,
          "the live slots are a dense prefix: no key above a pad slot");
  }

  for (size_t slot = 0; slot < live; ++slot) {
    out.push_back(keys[slot]);
  }
}

// Descend from @p unit, which sits at @p height levels above the leaves, and
// append every key below it. The walk is the reader's walk, so it exercises the
// separators and the child pointers rather than the placement arithmetic.
void read_subtree(host_pool_t const& pool,
                  uint32_t height,
                  uint32_t leaf_class,
                  cugraph::molt_unit_t unit,
                  std::vector<vertex_t>& out)
{
  if (height == 1) {
    read_leaf(pool, leaf_class, unit, out);
    return;
  }

  auto const* keys     = pool.at(geometry::multi_leaf_class, unit);
  auto const* children = pool.child(unit);

  vertex_t previous = std::numeric_limits<vertex_t>::min();
  bool seen_pad     = false;

  for (size_t entry = 0; entry < geometry::fanout; ++entry) {
    if (keys[entry] == cugraph::molt_key_pad<vertex_t>) {
      check(children[entry] == std::numeric_limits<child_t>::max(),
            "a pad separator carries the pad child");
      seen_pad = true;
      continue;
    }

    // At build time, and only at build time, the entries are ascending and the
    // pads are a suffix; a split makes both false, which is why the reader uses
    // an argmax over ranges instead of a binary search (decision A5 (8)).
    check(!seen_pad, "live entries precede pad entries at build time");
    check(keys[entry] >= previous, "separators ascend within a node at build time");
    previous = keys[entry];

    std::vector<vertex_t> below;
    read_subtree(pool, height - 1, leaf_class, static_cast<cugraph::molt_unit_t>(children[entry]),
                 below);

    check(!below.empty() && below.front() == keys[entry],
          "a separator is its child's minimum key");

    out.insert(out.end(), below.begin(), below.end());
  }
}

void run_case(raft::handle_t const& handle,
              std::string const& name,
              vertex_t num_vertices,
              std::vector<vertex_t> const& srcs,
              std::vector<vertex_t> const& dsts,
              bool inline_low_degree = false)
{
  std::printf("  %s (V=%d, E=%zu)\n", name.c_str(), num_vertices, srcs.size());

  rmm::device_uvector<vertex_t> d_srcs(srcs.size(), handle.get_stream());
  rmm::device_uvector<vertex_t> d_dsts(dsts.size(), handle.get_stream());
  raft::update_device(d_srcs.data(), srcs.data(), srcs.size(), handle.get_stream());
  raft::update_device(d_dsts.data(), dsts.data(), dsts.size(), handle.get_stream());

  rmm::device_uvector<edge_t> offsets(0, handle.get_stream());
  rmm::device_uvector<vertex_t> minors(0, handle.get_stream());

  std::forward_as_tuple(offsets, minors, std::ignore) =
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

  auto [d_descriptors, pool] = cugraph::detail::build_molt<vertex_t, edge_t>(
    handle, std::move(offsets), std::move(minors), num_vertices, inline_low_degree);

  auto descriptors = to_host(handle, d_descriptors);

  host_pool_t host_pool{};
  for (uint32_t c = 0; c < cugraph::molt_num_size_classes; ++c) {
    for (size_t i = 0; i < pool.number_of_chunks(c); ++i) {
      host_pool.chunks[c].push_back(to_host(handle, pool.chunk(c, i)));
    }
  }

  // Oracle: sorted adjacency per vertex, on the host, from the input edge list.
  std::map<vertex_t, std::vector<vertex_t>> adjacency;
  for (size_t i = 0; i < srcs.size(); ++i) {
    adjacency[srcs[i]].push_back(dsts[i]);
  }
  for (auto& [v, nbrs] : adjacency) {
    std::sort(nbrs.begin(), nbrs.end());
  }

  check(descriptors.size() == static_cast<size_t>(num_vertices), "one descriptor per vertex");

  auto const& layout = pool.layout();
  size_t total_live  = 0;

  for (vertex_t v = 0; v < num_vertices; ++v) {
    auto const label = "vertex " + std::to_string(v);

    auto const it    = adjacency.find(v);
    auto const& nbrs = (it != adjacency.end()) ? it->second : std::vector<vertex_t>{};

    auto const expected = cugraph::molt_shape_of<vertex_t, edge_t>(
      static_cast<edge_t>(nbrs.size()), inline_low_degree);

    check(cugraph::molt_degree_of(descriptors[v]) == nbrs.size(),
          label + " degree is in lane 0");

    auto const inlined =
      inline_low_degree && !nbrs.empty() &&
      (nbrs.size() <= static_cast<size_t>(cugraph::molt_inline_cap<vertex_t>()));

    if (inlined) {
      // lane 1 is keys, not a locator. Do not call molt_height: degree-2 int32
      // puts key bits in the height field.
      auto const loc = descriptors[v].locator;
      check(cugraph::molt_inline_key<vertex_t>(loc, 0) == nbrs[0],
            label + " inlined neighbour 0");
      if (nbrs.size() == 2) {
        check(cugraph::molt_inline_key<vertex_t>(loc, 1) == nbrs[1],
              label + " inlined neighbour 1");
      }
      check(expected.num_leaves == 0, label + " inlined vertex owns no leaf");
      total_live += nbrs.size();
      continue;
    }

    auto const locator    = descriptors[v].locator;
    auto const height     = cugraph::molt_height(locator);
    auto const size_class = cugraph::molt_size_class(locator);
    auto const root       = cugraph::molt_root(locator);

    check(height == expected.height, label + " height");

    if (nbrs.empty()) {
      check(root == cugraph::molt_descriptor_t::empty_root, label + " empty root sentinel");
      continue;
    }

    // A multi-leaf vertex uses the largest class for every leaf (item 33), so
    // size_class only distinguishes the single-leaf cases.
    check(size_class == expected.size_class, label + " size class");

    if (height > 1) {
      // the root is the LAST internal node the vertex owns, and it is in the
      // 128 B class above internal_base (decision B2)
      check(root >= layout.internal_base, label + " root is above the leaf run");
      check(root < layout.units[geometry::multi_leaf_class], label + " root is inside the class");
    }

    std::vector<vertex_t> recovered;
    read_subtree(host_pool, height, size_class, root, recovered);

    check(recovered == nbrs, label + " adjacency round-trips through the tree");
    total_live += recovered.size();
  }

  check(total_live == srcs.size(), "live slots total the edge count");
}

// degrees that put a vertex in each class, on each class boundary, and at each
// height boundary for fanout 16
std::vector<size_t> const boundary_degrees{0,   1,   7,   8,   15,  16,  31,  32,
                                           62,  93,  495, 496, 497, 992, 1000};

// The public entry point, with the expensive checks on. run_case() above stops
// at build_molt, so this is what covers S0, S1 and S7: the shared validation,
// the call into sort_and_compress_edgelist, and the constructor's three
// independent edge counts (the carried scalar, the descriptor degrees, and the
// mask popcounts reached by class sweep).
void run_end_to_end(raft::handle_t const& handle,
                    std::string const& name,
                    vertex_t num_vertices,
                    std::vector<vertex_t> const& srcs,
                    std::vector<vertex_t> const& dsts,
                    bool renumber,
                    bool inline_low_degree = false)
{
  std::printf("  %s (V=%d, E=%zu, renumber=%d)\n",
              name.c_str(),
              num_vertices,
              srcs.size(),
              static_cast<int>(renumber));

  rmm::device_uvector<vertex_t> d_srcs(srcs.size(), handle.get_stream());
  rmm::device_uvector<vertex_t> d_dsts(dsts.size(), handle.get_stream());
  raft::update_device(d_srcs.data(), srcs.data(), srcs.size(), handle.get_stream());
  raft::update_device(d_dsts.data(), dsts.data(), dsts.size(), handle.get_stream());

  auto [graph, renumber_map] =
    cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
      handle,
      std::nullopt,
      std::move(d_srcs),
      std::move(d_dsts),
      cugraph::graph_properties_t{false, true},
      renumber,
      true /* do_expensive_check */,
      inline_low_degree);

  check(graph.number_of_vertices() == num_vertices, "the graph carries the vertex count");
  check(graph.number_of_edges() == static_cast<edge_t>(srcs.size()),
        "the graph carries the edge count");
  check(graph.inline_low_degree() == inline_low_degree, "the graph carries the inline flag");
  check(renumber_map.has_value() == renumber, "the renumber map is present only if renumbering");

  auto const view = graph.view();
  check(view.descriptors().size() == static_cast<size_t>(num_vertices),
        "the view exposes one descriptor per vertex");
  check(!view.local_edge_partition_segment_offsets().has_value(),
        "segment offsets are empty on MOLT");
}

}  // namespace

int main()
{
  raft::handle_t handle{};

  std::printf("build_molt\n");

  {
    // The golden vector: example_0's four-vertex graph. Every degree is at most
    // 7, so every vertex is one 32 B leaf and the tree is one level.
    std::vector<vertex_t> const srcs{0, 0, 0, 1, 2, 2, 2, 2, 3, 3};
    std::vector<vertex_t> const dsts{3, 7, 9, 2, 0, 3, 5, 8, 1, 6};
    run_case(handle, "example_0, all single 32 B leaves", 4, srcs, dsts);
  }

  {
    // example_0 step 3: v2 gains twenty neighbours, so it alone moves to 128 B
    // while the others stay at 32 B. This is the case that proves the three
    // classes are numbered independently.
    std::vector<vertex_t> srcs{0, 0, 0, 1, 3, 3};
    std::vector<vertex_t> dsts{3, 7, 9, 2, 1, 6};
    for (size_t i = 0; i < 20; ++i) {
      srcs.push_back(2);
      dsts.push_back(static_cast<vertex_t>(100 - i * 2));
    }
    run_case(handle, "example_0 step 3, v2 at degree 20", 4, srcs, dsts);
  }

  {
    // example_0 step 5: v2 at degree 70 needs three leaves and one index node,
    // so it is the smallest case with a height of 2.
    std::vector<vertex_t> srcs{0, 0, 0, 1, 3, 3};
    std::vector<vertex_t> dsts{3, 7, 9, 2, 1, 6};
    for (size_t i = 0; i < 70; ++i) {
      srcs.push_back(2);
      dsts.push_back(static_cast<vertex_t>(1000 - i * 3));
    }
    run_case(handle, "example_0 step 5, v2 at degree 70", 4, srcs, dsts);
  }

  {
    // 496 = 16 * 31 fills exactly one index node; 497 needs a second one and so
    // a third level.
    std::vector<vertex_t> srcs, dsts;
    for (vertex_t v = 0; v < static_cast<vertex_t>(boundary_degrees.size()); ++v) {
      for (size_t i = 0; i < boundary_degrees[v]; ++i) {
        srcs.push_back(v);
        dsts.push_back(static_cast<vertex_t>(100000 - i * 7));  // unsorted on purpose
      }
    }
    run_case(handle,
             "class and height boundary degrees",
             static_cast<vertex_t>(boundary_degrees.size()),
             srcs,
             dsts);
  }

  {
    std::vector<vertex_t> const srcs{}, dsts{};
    run_case(handle, "empty edge list", 8, srcs, dsts);
  }

  {
    // isolated vertices at both ends of the range
    std::vector<vertex_t> const srcs{4, 4, 4, 2}, dsts{9, 1, 5, 7};
    run_case(handle, "sparse with isolated vertices", 10, srcs, dsts);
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
    run_case(handle, "random with duplicates", num_vertices, srcs, dsts);
  }

  {
    // one hub against many leaves: 40000 neighbours is 1291 leaves, 81 nodes at
    // level 1, 6 at level 2 and 1 at level 3, so height is 4 and S6 runs three
    // levels — the only case here where a level reads minima it wrote itself
    std::mt19937 gen{7};
    vertex_t const num_vertices = 1000;
    std::uniform_int_distribution<vertex_t> dist{0, num_vertices - 1};
    std::vector<vertex_t> srcs, dsts;
    for (size_t i = 0; i < 40000; ++i) {
      srcs.push_back(0);
      dsts.push_back(dist(gen));
    }
    for (vertex_t v = 1; v < num_vertices; ++v) {
      srcs.push_back(v);
      dsts.push_back(static_cast<vertex_t>((v * 7) % num_vertices));
    }
    run_case(handle, "one hub, height 4", num_vertices, srcs, dsts);
  }

  std::printf("create_molt_graph_from_edgelist\n");

  {
    std::vector<vertex_t> const srcs{0, 0, 0, 1, 2, 2, 2, 2, 3, 3};
    std::vector<vertex_t> const dsts{3, 7, 9, 2, 0, 3, 5, 8, 1, 6};
    // 10 vertices without renumbering, because dsts reach 9 and the vertex count
    // is derived from the maximum id. Renumbering keeps only the 9 ids that
    // actually appear — 4 is absent — so vertex 4 stops being isolated and
    // becomes a real vertex.
    run_end_to_end(handle, "example_0", 10, srcs, dsts, false);
    run_end_to_end(handle, "example_0", 9, srcs, dsts, true);
  }

  {
    // a height-2 vertex alongside single-leaf ones, through the public path
    std::vector<vertex_t> srcs{1, 1, 3};
    std::vector<vertex_t> dsts{4, 9, 2};
    for (size_t i = 0; i < 70; ++i) {
      srcs.push_back(0);
      dsts.push_back(static_cast<vertex_t>(i * 3));
    }
    run_end_to_end(handle, "mixed heights", 208, srcs, dsts, false);
  }

  std::printf("build_molt, inline_low_degree\n");

  {
    // example_0 with inlining: v1 (d=1) and v3 (d=2) live in lane 1; v0 (d=3)
    // and v2 (d=4) still own a leaf. S8's popcount is short by the inlined
    // edges, which is why the public path is run with the expensive check on.
    std::vector<vertex_t> const srcs{0, 0, 0, 1, 2, 2, 2, 2, 3, 3};
    std::vector<vertex_t> const dsts{3, 7, 9, 2, 0, 3, 5, 8, 1, 6};
    run_case(handle, "example_0, degree 1 and 2 inlined", 4, srcs, dsts, true);
    run_end_to_end(handle, "example_0, inlined, expensive check", 10, srcs, dsts, false, true);
  }

  {
    // every live vertex is inlined, so the pool has no leaf of any class
    std::vector<vertex_t> const srcs{0, 1, 1, 3, 4}, dsts{7, 2, 9, 0, 5};
    run_case(handle, "all vertices inlined", 5, srcs, dsts, true);
    run_end_to_end(handle, "all vertices inlined, expensive check", 10, srcs, dsts, false, true);
  }

  {
    // inlined vertices next to a height-2 hub, so the flag does not disturb
    // placement of anything above the cap
    std::vector<vertex_t> srcs{1, 3, 3};
    std::vector<vertex_t> dsts{4, 2, 9};
    for (size_t i = 0; i < 70; ++i) {
      srcs.push_back(0);
      dsts.push_back(static_cast<vertex_t>(i * 3));
    }
    run_case(handle, "inlined leaves beside a height-2 hub", 208, srcs, dsts, true);
  }

  if (g_failures == 0) {
    std::printf("PASSED\n");
    return 0;
  }
  std::printf("FAILED (%d)\n", g_failures);
  return 1;
}
