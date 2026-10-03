/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * MOLT insert. Items 38-45j of docs/WT-CSR_blueprint_v1/WT-CSR_v1_requirements.
 *
 * 20b publish inline → 32 B as one 16 B store of both lanes
 * 20c the insert that crosses inline_cap is that promotion
 * 38  route by separators to one leaf
 * 39  room in the leaf: write a free slot; parent untouched if min unchanged
 * 45c publish a child with one store into a pad slot
 * 45f height-1 leaf full: new root, old leaf stays the body
 * 45h / 52b  leaf full: freeze the body, hang overflow leaves, no body copy
 * 45j one warp owns one source; a leaf is not split twice in one launch
 *
 * Apply writes new keys. Packed body leaves are not rewritten (52b). 40/41
 * stay a fill rule, not the insert clock.
 *
 * Sibling of nothing in cuGraph: CSR has no insert. Kernels are justified
 * under implementation_style 5.1 — a warp ballot over 31 slots, an argmax
 * descent, and a split that publishes with one store (45c).
 */

#pragma once

#include "structure/detail/molt_insert_apply.cuh"
#include "structure/detail/molt_probe.cuh"
#include "structure/detail/structure_utils.cuh"

#include <cugraph/graph.hpp>
#include <cugraph/molt_graph.hpp>
#include <cugraph/utilities/device_functors.cuh>
#include <cugraph/utilities/error.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/copy.h>
#include <thrust/distance.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <limits>

namespace cugraph {
namespace detail {

static size_t constexpr molt_insert_block_size = 128;
static constexpr int molt_path_max             = 8;

template <typename vertex_t, typename edge_t>
struct molt_mutate_view_t {
  molt_descriptor_t* descriptors{};
  molt_pool_view_t<vertex_t, edge_t> pool{};
  uint64_t* bump{};
  // Admission, one counter per class. A warp adds its worst-case need here
  // before it touches the tree; `bump` is only ever advanced by a warp whose
  // need was already counted, so the bump cannot pass `ceiling`.
  uint64_t* reserve{};
  uint64_t ceiling[molt_num_size_classes]{};
  // Lane 0 of the warp, one counter per class. molt_alloc_block adds what it
  // took so the warp can return unused reserve after the source finishes.
  uint64_t* used{};
  bool inline_low_degree{false};
  bool skip_present{false};  // do not apply an edge the graph already has
};

/// Units this source can allocate in the worst case, per class. An upper
/// bound, not an estimate: it is what admission is checked against, so a loose
/// bound only costs reserved units while a tight one corrupts the pool.
///
/// New leaves are at most one per key (plus two for a 45f leftover). A full
/// root-to-leaf cascade (41 at every level, then 45f) happens at most once per
/// existing leaf-parent, and there are at most fanout^(height-1) of those; every
/// other new leaf is one add_child, so one node. Charging both is what makes
/// a degree-513 row and a one-key row use the same formula.
template <typename vertex_t, typename edge_t>
__device__ void molt_insert_need(uint32_t height, int n_run, uint64_t* need)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const keys   = static_cast<uint64_t>(n_run < 0 ? 0 : n_run);
  auto const leaves = keys / geometry::max_slots + 3;
  auto const nodes  = static_cast<uint64_t>(height) + leaves + 4;

  // NOTE 2026-10-02: a loop over the small classes rather than need[0] and
  // need[1] by hand, and the node class named rather than written as 2. A
  // source takes at most one block from any one small class, because a vertex
  // that ends at height 1 takes exactly one leaf and that leaf is in exactly
  // one class, so the per-class charge is one block whatever the ladder is.
  // ORIGINAL:
  //   need[0] = geometry::class_units(0);
  //   need[1] = geometry::class_units(1);
  //   need[2] = (leaves + nodes) * geometry::node_units;
  for (uint32_t c = 0; c < geometry::multi_leaf_class; ++c) {
    need[c] = geometry::class_units(c);
  }
  need[geometry::multi_leaf_class] = (leaves + nodes) * geometry::node_units;
}

/// Count @p need against a class ceiling. Overshoot is handed straight back, so
/// one source that does not fit does not close the class for the rest of the
/// launch; a spurious refusal under contention only defers that source.
__device__ inline bool molt_reserve_units(uint64_t* counter, uint64_t need, uint64_t ceiling)
{
  if (need == 0) { return true; }
  auto const before = atomicAdd(counter, need);
  if (before + need <= ceiling) { return true; }
  atomicAdd(counter, uint64_t{0} - need);
  return false;
}

template <typename vertex_t, typename edge_t>
__device__ bool molt_admit_source(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                  uint32_t height,
                                  int n_run,
                                  uint32_t lane)
{
  bool ok = true;
  if (lane == 0) {
    uint64_t need[molt_num_size_classes];
    molt_insert_need<vertex_t, edge_t>(height, n_run, need);
    for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
      if (!molt_reserve_units(view.reserve + c, need[c], view.ceiling[c])) { ok = false; }
    }
  }
  return __shfl_sync(raft::warp_full_mask(), ok, 0) != 0;
}

/// Give back reserve that this source did not allocate. `used` is what
/// molt_alloc_block counted; the rest of `need` was only a ceiling hold.
__device__ inline void molt_refund_unused(uint64_t* reserve,
                                          uint64_t const* need,
                                          uint64_t const* used,
                                          uint32_t lane)
{
  if (lane != 0) { return; }
  for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
    if (need[c] > used[c]) { atomicAdd(reserve + c, used[c] - need[c]); }
  }
}

template <typename vertex_t, typename edge_t>
__device__ molt_unit_t molt_alloc_block(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                        uint32_t size_class)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const units = static_cast<uint64_t>(geometry::class_units(size_class));
  if (view.used != nullptr) { view.used[size_class] += units; }
  return static_cast<molt_unit_t>(atomicAdd(view.bump + size_class, units));
}

template <typename vertex_t, typename edge_t>
__device__ molt_unit_t molt_alloc_broadcast(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                            uint32_t size_class,
                                            uint32_t lane)
{
  molt_unit_t unit = 0;
  if (lane == 0) { unit = molt_alloc_block<vertex_t, edge_t>(view, size_class); }
  return __shfl_sync(raft::warp_full_mask(), unit, 0);
}

// odd-even transposition on 32 lanes. PAD sorts high, so live keys compact left.
// Every lane must execute every shuffle: a predicated __shfl_sync with a full
// mask is an illegal instruction on SM 12.0 (the partner-OOB lanes used to skip).
template <typename vertex_t>
__device__ vertex_t molt_warp_sort_asc(vertex_t val, uint32_t lane)
{
  auto const full = raft::warp_full_mask();
  for (int round = 0; round < raft::warp_size(); ++round) {
    int partner = (round % 2 == 0) ? (lane ^ 1) : ((lane % 2 == 0) ? lane - 1 : lane + 1);
    auto const in_range = (partner >= 0) && (partner < raft::warp_size());
    auto const src      = in_range ? partner : static_cast<int>(lane);
    auto const other    = __shfl_sync(full, val, src);
    if (in_range) {
      auto const want_swap =
        (lane < static_cast<uint32_t>(partner)) ? (val > other) : (val < other);
      if (want_swap) { val = other; }
    }
  }
  return val;
}

template <typename vertex_t, typename edge_t>
__device__ void molt_init_leaf(molt_pool_view_t<vertex_t, edge_t> const& pool,
                               uint32_t size_class,
                               molt_unit_t unit,
                               uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using mask_t   = typename geometry::mask_t;

  auto const slots = static_cast<uint32_t>(geometry::class_slots(size_class));
  if (lane < slots) { pool.leaf_keys(size_class, unit)[lane] = invalid_vertex_id<vertex_t>::value; }
  if (lane == 0) { pool.leaf_mask(size_class, unit) = mask_t{0}; }
}

template <typename vertex_t, typename edge_t>
__device__ vertex_t molt_leaf_sorted(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                     uint32_t size_class,
                                     molt_unit_t unit,
                                     uint32_t lane,
                                     int* n_out)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using mask_t   = typename geometry::mask_t;

  auto const slots = static_cast<uint32_t>(geometry::class_slots(size_class));
  auto const mask  = pool.leaf_mask(size_class, unit);
  auto const live  = (lane < slots) && (((mask >> lane) & mask_t{1}) != mask_t{0});
  auto key         = live ? pool.leaf_keys(size_class, unit)[lane] : molt_key_pad<vertex_t>;
  *n_out           = molt_live_count(mask, geometry::claim_mask);
  return molt_warp_sort_asc(key, lane);
}

template <typename vertex_t, typename edge_t>
__device__ vertex_t molt_leaf_extreme(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                      uint32_t size_class,
                                      molt_unit_t unit,
                                      uint32_t lane,
                                      bool want_max)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using mask_t   = typename geometry::mask_t;

  auto const slots = static_cast<uint32_t>(geometry::class_slots(size_class));
  auto const mask  = pool.leaf_mask(size_class, unit);
  auto const live  = (lane < slots) && (((mask >> lane) & mask_t{1}) != mask_t{0});
  auto const key   = live ? pool.leaf_keys(size_class, unit)[lane] : molt_key_pad<vertex_t>;
  if (want_max) {
    auto const dead = live ? key : std::numeric_limits<vertex_t>::min();
    return molt_warp_max(dead);
  }
  return molt_warp_min(key);
}

template <typename vertex_t, typename edge_t>
__device__ bool molt_publish_child(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                   molt_unit_t node,
                                   vertex_t sep,
                                   molt_unit_t child,
                                   uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;
  (void)child_t{};

  auto* keys      = pool.node_keys(node);
  auto* children  = pool.node_child(node);
  auto const pad  = (lane < geometry::fanout) && (keys[lane] == molt_key_pad<vertex_t>);
  auto const hits = __ballot_sync(raft::warp_full_mask(), pad);
  if (hits == 0) { return false; }
  auto const slot = static_cast<uint32_t>(__ffs(hits) - 1);
  if (lane == 0) {
    children[slot] = static_cast<child_t>(child);
    __threadfence();
    keys[slot] = sep;
  }
  __syncwarp();
  return true;
}

template <typename vertex_t, typename edge_t>
__device__ int molt_child_slot_of(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                  molt_unit_t node,
                                  molt_unit_t child,
                                  uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const hit =
    (lane < geometry::fanout) && (static_cast<molt_unit_t>(pool.node_child(node)[lane]) == child);
  auto const hits = __ballot_sync(raft::warp_full_mask(), hit);
  return (hits == 0) ? -1 : (__ffs(hits) - 1);
}

template <typename vertex_t, typename edge_t>
__device__ bool molt_node_has_pad(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                  molt_unit_t node,
                                  uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const pad =
    (lane < geometry::fanout) && (pool.node_keys(node)[lane] == molt_key_pad<vertex_t>);
  return __ballot_sync(raft::warp_full_mask(), pad) != 0;
}

template <typename vertex_t, typename edge_t>
__device__ vertex_t molt_node_min_sep(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                      molt_unit_t node,
                                      uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const k =
    (lane < geometry::fanout) ? pool.node_keys(node)[lane] : molt_key_pad<vertex_t>;
  return molt_warp_min(k);
}

// A child's separator is its subtree min. After 39/40/41 the immediate parent
// was updated and the ancestors were not, so lookup (largest sep <= key) missed
// keys extract still walked. Refresh bottom-up so the two agree.
template <typename vertex_t, typename edge_t>
__device__ void molt_refresh_child_seps(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                        molt_unit_t node,
                                        bool children_are_leaves,
                                        uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;
  auto const c   = geometry::multi_leaf_class;
  for (uint32_t s = 0; s < geometry::fanout; ++s) {
    auto const sep = pool.node_keys(node)[s];
    auto const ch  = static_cast<molt_unit_t>(pool.node_child(node)[s]);
    if (sep == molt_key_pad<vertex_t>) { continue; }
    if (ch == static_cast<molt_unit_t>(static_cast<child_t>(molt_descriptor_t::invalid_unit))) {
      continue;
    }
    auto const mn =
      children_are_leaves
        ? molt_leaf_extreme<vertex_t, edge_t>(pool, c, ch, lane, false)
        : molt_node_min_sep<vertex_t, edge_t>(pool, ch, lane);
    if (lane == 0) { pool.node_keys(node)[s] = mn; }
    __syncwarp();
  }
}

template <typename vertex_t, typename edge_t>
__device__ void molt_refresh_tree_seps(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                       molt_descriptor_t const& desc,
                                       uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;
  auto const height = molt_height(desc.locator);
  // Height 2: the leaf parent is the root. 39/40 already wrote that node's
  // seps. The missed-lookup bug is stale ANCESTORS, which start at height 3.
  if (height < 3) { return; }
  auto const root = molt_root(desc.locator);

  molt_unit_t st_u[molt_path_max];
  uint32_t st_level[molt_path_max];
  uint32_t st_slot[molt_path_max];
  int top        = 0;
  st_u[0]        = root;
  st_level[0]    = height;
  st_slot[0]     = 0;
  while (top >= 0) {
    auto const unit  = st_u[top];
    auto const level = st_level[top];
    if (level <= 2) {
      molt_refresh_child_seps<vertex_t, edge_t>(view.pool, unit, true, lane);
      --top;
      continue;
    }
    bool pushed = false;
    for (uint32_t s = st_slot[top]; s < geometry::fanout; ++s) {
      auto const sep = view.pool.node_keys(unit)[s];
      auto const ch  = static_cast<molt_unit_t>(view.pool.node_child(unit)[s]);
      if (sep == molt_key_pad<vertex_t>) { continue; }
      if (ch == static_cast<molt_unit_t>(static_cast<child_t>(molt_descriptor_t::invalid_unit))) {
        continue;
      }
      st_slot[top] = s + 1;
      ++top;
      st_u[top]     = ch;
      st_level[top] = level - 1;
      st_slot[top]  = 0;
      pushed        = true;
      break;
    }
    if (!pushed) {
      molt_refresh_child_seps<vertex_t, edge_t>(view.pool, unit, false, lane);
      --top;
    }
  }
}



template <typename vertex_t, typename edge_t>
__device__ int molt_right_sib_slot(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                   molt_unit_t node,
                                   molt_unit_t child,
                                   uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const my_slot = molt_child_slot_of<vertex_t, edge_t>(pool, node, child, lane);
  if (my_slot < 0) { return -1; }
  auto const mine = pool.node_keys(node)[my_slot];
  auto const sep =
    (lane < geometry::fanout) ? pool.node_keys(node)[lane] : molt_key_pad<vertex_t>;
  auto const eligible =
    (lane < geometry::fanout) && (sep != molt_key_pad<vertex_t>) && (sep > mine);
  auto const best    = molt_warp_min(eligible ? sep : molt_key_pad<vertex_t>);
  auto const winners = __ballot_sync(raft::warp_full_mask(), eligible && sep == best);
  return (winners == 0) ? -1 : (__ffs(winners) - 1);
}

template <typename vertex_t, typename edge_t>
__device__ int molt_left_sib_slot(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                  molt_unit_t node,
                                  molt_unit_t child,
                                  uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const my_slot = molt_child_slot_of<vertex_t, edge_t>(pool, node, child, lane);
  if (my_slot < 0) { return -1; }
  auto const mine = pool.node_keys(node)[my_slot];
  auto const sep =
    (lane < geometry::fanout) ? pool.node_keys(node)[lane] : molt_key_pad<vertex_t>;
  auto const eligible =
    (lane < geometry::fanout) && (sep != molt_key_pad<vertex_t>) && (sep < mine);
  auto const best =
    molt_warp_max(eligible ? sep : std::numeric_limits<vertex_t>::min());
  auto const winners = __ballot_sync(raft::warp_full_mask(), eligible && sep == best);
  return (winners == 0) ? -1 : (__ffs(winners) - 1);
}

template <typename vertex_t, typename edge_t>
__device__ int molt_min_child_slot(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                   molt_unit_t node,
                                   uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const sep =
    (lane < geometry::fanout) ? pool.node_keys(node)[lane] : molt_key_pad<vertex_t>;
  auto const eligible = (lane < geometry::fanout) && (sep != molt_key_pad<vertex_t>);
  auto const best     = molt_warp_min(eligible ? sep : molt_key_pad<vertex_t>);
  auto const winners  = __ballot_sync(raft::warp_full_mask(), eligible && sep == best);
  return (winners == 0) ? -1 : (__ffs(winners) - 1);
}

template <typename vertex_t, typename edge_t>
__device__ int molt_max_child_slot(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                   molt_unit_t node,
                                   uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const sep =
    (lane < geometry::fanout) ? pool.node_keys(node)[lane] : molt_key_pad<vertex_t>;
  auto const eligible = (lane < geometry::fanout) && (sep != molt_key_pad<vertex_t>);
  auto const best =
    molt_warp_max(eligible ? sep : std::numeric_limits<vertex_t>::min());
  auto const winners = __ballot_sync(raft::warp_full_mask(), eligible && sep == best);
  return (winners == 0) ? -1 : (__ffs(winners) - 1);
}

template <typename vertex_t, typename edge_t>
__device__ void molt_clear_child_slot(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                      molt_unit_t node,
                                      int slot,
                                      uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;
  if (lane == 0 && slot >= 0) {
    pool.node_keys(node)[slot]  = molt_key_pad<vertex_t>;
    pool.node_child(node)[slot] = static_cast<child_t>(molt_descriptor_t::invalid_unit);
  }
  __syncwarp();
}

template <typename vertex_t, typename edge_t>
__device__ void molt_set_child_slot(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                    molt_unit_t node,
                                    int slot,
                                    vertex_t sep,
                                    molt_unit_t child,
                                    uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;
  if (lane == 0 && slot >= 0) {
    pool.node_child(node)[slot] = static_cast<child_t>(child);
    __threadfence();
    pool.node_keys(node)[slot] = sep;
  }
  __syncwarp();
}

template <typename vertex_t, typename edge_t>
__device__ molt_unit_t molt_fill_index_node(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                            molt_unit_t const* child_units,
                                            vertex_t const* child_mins,
                                            int child_count,
                                            uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;

  auto const node = molt_alloc_broadcast<vertex_t, edge_t>(
    view, geometry::multi_leaf_class, lane);
  auto* keys     = view.pool.node_keys(node);
  auto* children = view.pool.node_child(node);
  if (lane < geometry::fanout) {
    if (static_cast<int>(lane) < child_count) {
      keys[lane]     = child_mins[lane];
      children[lane] = static_cast<child_t>(child_units[lane]);
    } else {
      keys[lane]     = molt_key_pad<vertex_t>;
      children[lane] = static_cast<child_t>(molt_descriptor_t::invalid_unit);
    }
  }
  __syncwarp();
  return node;
}

/// Append @p node's live (separator, child) pairs at @p at, in slot order.
///
/// One lane per slot: the live slots compact by ballot rank, so the node is one
/// load instead of `fanout` dependent loads walked by a single lane.
template <typename vertex_t, typename edge_t>
__device__ int molt_gather_children(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                    molt_unit_t node,
                                    molt_unit_t* units,
                                    vertex_t* mins,
                                    int at,
                                    uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;

  auto const full     = raft::warp_full_mask();
  auto const in_range = lane < geometry::fanout;
  auto const k        = in_range ? pool.node_keys(node)[lane] : molt_key_pad<vertex_t>;
  auto const u = in_range ? static_cast<molt_unit_t>(pool.node_child(node)[lane]) : molt_unit_t{0};
  auto const live =
    in_range && (k != molt_key_pad<vertex_t>) &&
    (u != static_cast<molt_unit_t>(static_cast<child_t>(molt_descriptor_t::invalid_unit)));

  auto const bits = __ballot_sync(full, live);
  auto const rank = __popc(bits & ((uint32_t{1} << lane) - uint32_t{1}));
  if (live) {
    units[at + rank] = u;
    mins[at + rank]  = k;
  }
  __syncwarp();
  return __popc(bits);
}

template <typename vertex_t, typename edge_t>
__device__ void molt_write_children(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                    molt_unit_t node,
                                    molt_unit_t const* units,
                                    vertex_t const* mins,
                                    int n,
                                    uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;

  if (lane < geometry::fanout) {
    if (static_cast<int>(lane) < n) {
      view.pool.node_keys(node)[lane]  = mins[lane];
      view.pool.node_child(node)[lane] = static_cast<child_t>(units[lane]);
    } else {
      view.pool.node_keys(node)[lane]  = molt_key_pad<vertex_t>;
      view.pool.node_child(node)[lane] = static_cast<child_t>(molt_descriptor_t::invalid_unit);
    }
  }
  __syncwarp();
}

template <typename vertex_t>
__device__ void molt_sort_pairs(molt_unit_t* units, vertex_t* mins, int n)
{
  for (int i = 1; i < n; ++i) {
    auto const u = units[i];
    auto const m = mins[i];
    int j        = i;
    while (j > 0 && mins[j - 1] > m) {
      units[j] = units[j - 1];
      mins[j]  = mins[j - 1];
      --j;
    }
    units[j] = u;
    mins[j]  = m;
  }
}

/// Descend to the leaf that owns @p key.
///
/// @p hi, when asked for, is an exclusive upper bound on the keys this leaf
/// owns: the smallest separator above @p key seen anywhere on the path. Nothing
/// in [key, hi) routes to a different leaf, so a caller with a SORTED run can
/// take the whole prefix below @p hi as one group instead of descending again
/// per key — the difference between one descent per leaf and two per key.
/// A bound that is too small only splits a group, so the loose case (key below
/// every separator, where the real bound is the second smallest) stays correct.
///
/// @p hi_above is the same bound from the levels ABOVE the leaf's parent, which
/// is what a caller needs to reach past a right sibling within that parent.
template <typename vertex_t, typename edge_t>
__device__ void molt_descend_path(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                  uint32_t height,
                                  molt_unit_t root,
                                  vertex_t key,
                                  molt_unit_t* path,
                                  uint32_t* plen,
                                  molt_unit_t* leaf,
                                  uint32_t lane,
                                  vertex_t* hi       = nullptr,
                                  vertex_t* hi_above = nullptr,
                                  bool skip_root_last = false,
                                  molt_unit_t body_base = 0,
                                  uint32_t body_n       = 0)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  path[0]    = root;
  uint32_t n = 1;
  auto unit  = root;
  auto bound = molt_key_pad<vertex_t>;
  auto above = molt_key_pad<vertex_t>;
  for (auto level = height; level > 1; --level) {
    auto separator =
      (lane < geometry::fanout) ? view.pool.node_keys(unit)[lane] : molt_key_pad<vertex_t>;
    auto const child =
      (lane < geometry::fanout) ? static_cast<molt_unit_t>(view.pool.node_child(unit)[lane])
                                : molt_descriptor_t::invalid_unit;
    if (skip_root_last && (unit == root) && (lane == geometry::fanout - 1)) {
      separator = molt_key_pad<vertex_t>;
    }
    if (skip_root_last && (level == 2) && (body_n > 0) &&
        !molt_unit_in_body<vertex_t, edge_t>(child, body_base, body_n)) {
      separator = molt_key_pad<vertex_t>;
    }
    if (hi != nullptr) {
      above           = bound;
      auto const over = (lane < geometry::fanout) && (separator != molt_key_pad<vertex_t>) &&
                        (separator > key);
      auto const next = molt_warp_min(over ? separator : molt_key_pad<vertex_t>);
      if (next < bound) { bound = next; }
    }
    auto slot = molt_select_child(separator, key, lane, geometry::fanout);
    if (slot < 0) {
      slot = molt_next_child(separator, uint32_t{0}, lane, geometry::fanout);
    }
    if (slot < 0) {
      *leaf = molt_descriptor_t::invalid_unit;
      *plen = n;
      if (hi != nullptr) { *hi = bound; }
      if (hi_above != nullptr) { *hi_above = above; }
      return;
    }
    unit = static_cast<molt_unit_t>(view.pool.node_child(unit)[slot]);
    if (n < static_cast<uint32_t>(molt_path_max)) { path[n++] = unit; }
  }
  *leaf = unit;
  *plen = n;
  if (hi != nullptr) { *hi = bound; }
  if (hi_above != nullptr) { *hi_above = above; }
}

template <typename vertex_t, typename edge_t>
__device__ void molt_touch_parent_sep(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                      molt_unit_t const* path,
                                      int pi,
                                      uint32_t lane)
{
  if (pi <= 0) { return; }
  auto const node = path[pi];
  auto const gp   = path[pi - 1];
  auto const mn   = molt_node_min_sep<vertex_t, edge_t>(view.pool, node, lane);
  auto const sl   = molt_child_slot_of<vertex_t, edge_t>(view.pool, gp, node, lane);
  if (lane == 0 && sl >= 0) { view.pool.node_keys(gp)[sl] = mn; }
  __syncwarp();
}

template <typename vertex_t, typename edge_t>
__device__ void molt_climb_mins(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                molt_unit_t const* path,
                                int pi,
                                uint32_t lane)
{
  for (int j = pi; j > 0; --j) {
    molt_touch_parent_sep<vertex_t, edge_t>(view, path, j, lane);
  }
}

template <typename vertex_t, typename edge_t>
__device__ __noinline__ molt_unit_t molt_index_2_into_3(
  molt_mutate_view_t<vertex_t, edge_t> const& view,
                                           molt_unit_t a,
                                           molt_unit_t b,
                                           vertex_t extra_sep,
                                           molt_unit_t extra_child,
                                           vertex_t* third_sep,
                                           uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto* u = view.split_units;
  auto* m = view.split_seps;
  // The gather and the sort are one answer for the warp, so one lane produces it
  // into shared and the others wait rather than each repeating it into its own
  // frame.
  int n = molt_gather_children<vertex_t, edge_t>(view.pool, a, u, m, 0, lane);
  n += molt_gather_children<vertex_t, edge_t>(view.pool, b, u, m, n, lane);
  if (lane == 0) {
    u[n] = extra_child;
    m[n] = extra_sep;
    molt_sort_pairs<vertex_t>(u, m, n + 1);
  }
  ++n;
  __syncwarp();

  auto const n0 = n / 3;
  auto const n1 = (n - n0) / 2;
  auto const n2 = n - n0 - n1;
  molt_write_children<vertex_t, edge_t>(view, a, u, m, n0, lane);
  molt_write_children<vertex_t, edge_t>(view, b, u + n0, m + n0, n1, lane);
  auto const third =
    molt_fill_index_node<vertex_t, edge_t>(view, u + n0 + n1, m + n0 + n1, n2, lane);
  *third_sep = m[n0 + n1];
  return third;
}

template <typename vertex_t, typename edge_t>
__device__ __noinline__ void molt_split_root(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                molt_descriptor_t& desc,
                                molt_unit_t root,
                                vertex_t extra_sep,
                                molt_unit_t extra_child,
                                uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto* u = view.split_units;
  auto* m = view.split_seps;
  int n = molt_gather_children<vertex_t, edge_t>(view.pool, root, u, m, 0, lane);
  if (lane == 0) {
    u[n] = extra_child;
    m[n] = extra_sep;
    molt_sort_pairs<vertex_t>(u, m, n + 1);
  }
  ++n;
  __syncwarp();

  auto const mid = n / 2;
  molt_write_children<vertex_t, edge_t>(view, root, u, m, mid, lane);
  auto const right =
    molt_fill_index_node<vertex_t, edge_t>(view, u + mid, m + mid, n - mid, lane);
  molt_unit_t top_u[2]{root, right};
  vertex_t top_m[2]{m[0], m[mid]};
  auto const new_root = molt_fill_index_node<vertex_t, edge_t>(view, top_u, top_m, 2, lane);
  auto const height   = molt_height(desc.locator);
  if (lane == 0) {
    desc.locator = molt_pack_locator(new_root, height + 1, geometry::multi_leaf_class);
  }
  __syncwarp();
}

template <typename vertex_t, typename edge_t>
__device__ __noinline__ molt_unit_t molt_split_index_two(
  molt_mutate_view_t<vertex_t, edge_t> const& view,
                                            molt_unit_t node,
                                            vertex_t extra_sep,
                                            molt_unit_t extra_child,
                                            vertex_t* right_sep,
                                            uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto* u = view.split_units;
  auto* m = view.split_seps;
  int n = molt_gather_children<vertex_t, edge_t>(view.pool, node, u, m, 0, lane);
  if (lane == 0) {
    u[n] = extra_child;
    m[n] = extra_sep;
    molt_sort_pairs<vertex_t>(u, m, n + 1);
  }
  ++n;
  __syncwarp();

  auto const mid = n / 2;
  molt_write_children<vertex_t, edge_t>(view, node, u, m, mid, lane);
  auto const right =
    molt_fill_index_node<vertex_t, edge_t>(view, u + mid, m + mid, n - mid, lane);
  *right_sep = m[mid];
  return right;
}

// 40 at the index level, into the LEFT sibling: node's smallest child crosses.
// The new child stays in node, which is sound because its separator is always
// above node's old minimum — see the note on the right sibling in molt_add_child.
template <typename vertex_t, typename edge_t>
__device__ void molt_index_borrow_left(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                       molt_unit_t gp,
                                       molt_unit_t node,
                                       molt_unit_t sib,
                                       uint32_t lane)
{
  auto const mv = molt_min_child_slot<vertex_t, edge_t>(pool, node, lane);
  if (mv < 0) { return; }
  auto const mv_sep = pool.node_keys(node)[mv];
  auto const mv_ch  = static_cast<molt_unit_t>(pool.node_child(node)[mv]);
  molt_clear_child_slot<vertex_t, edge_t>(pool, node, mv, lane);
  molt_publish_child<vertex_t, edge_t>(pool, sib, mv_sep, mv_ch, lane);
  auto const node_min = molt_node_min_sep<vertex_t, edge_t>(pool, node, lane);
  auto const sl_n     = molt_child_slot_of<vertex_t, edge_t>(pool, gp, node, lane);
  if (lane == 0 && sl_n >= 0) { pool.node_keys(gp)[sl_n] = node_min; }
  __syncwarp();
}

// 40 at the index level, into the RIGHT sibling: the boundary child crosses.
//
// The boundary is the largest of node's children AND the child being added, not
// node's largest alone. The added child usually comes from splitting node's
// RIGHTMOST child, so its separator sits above every separator in node; moving
// node's max across and keeping the new one would leave node covering keys past
// the sibling's published min. Extract walks every child and still finds those
// keys, a descent takes the largest separator <= key and lands in the sibling,
// and the two disagree — a re-insert then writes a second copy (item 13).
template <typename vertex_t, typename edge_t>
__device__ void molt_index_borrow_right(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                        molt_unit_t gp,
                                        molt_unit_t node,
                                        molt_unit_t sib,
                                        int sib_slot,
                                        vertex_t extra_sep,
                                        molt_unit_t extra_child,
                                        uint32_t lane)
{
  auto const mv = molt_max_child_slot<vertex_t, edge_t>(pool, node, lane);
  if (mv < 0) { return; }
  auto const mv_sep = pool.node_keys(node)[mv];

  if (extra_sep > mv_sep) {
    molt_publish_child<vertex_t, edge_t>(pool, sib, extra_sep, extra_child, lane);
  } else {
    auto const mv_ch = static_cast<molt_unit_t>(pool.node_child(node)[mv]);
    molt_clear_child_slot<vertex_t, edge_t>(pool, node, mv, lane);
    molt_publish_child<vertex_t, edge_t>(pool, sib, mv_sep, mv_ch, lane);
    molt_publish_child<vertex_t, edge_t>(pool, node, extra_sep, extra_child, lane);
  }

  auto const sib_min = molt_node_min_sep<vertex_t, edge_t>(pool, sib, lane);
  if (lane == 0) { pool.node_keys(gp)[sib_slot] = sib_min; }
  __syncwarp();
}

// 45c, then 40 on the parent, then 41, then 45f at the root.
// noinline: 2-into-3's gather arrays must not land on the 45f (height-1) frame.
template <typename vertex_t, typename edge_t>
__device__ __noinline__ void molt_add_child(molt_mutate_view_t<vertex_t, edge_t> const& view,
                               molt_descriptor_t& desc,
                               molt_unit_t* path,
                               int pi,
                               vertex_t sep,
                               molt_unit_t child,
                               uint32_t lane)
{
  auto extra_sep   = sep;
  auto extra_child = child;

  for (int climb = 0; climb < molt_path_max; ++climb) {
    auto const node = path[pi];
    if (molt_publish_child<vertex_t, edge_t>(view.pool, node, extra_sep, extra_child, lane)) {
      molt_climb_mins<vertex_t, edge_t>(view, path, pi, lane);
      return;
    }

    if (pi == 0) {
      molt_split_root<vertex_t, edge_t>(view, desc, node, extra_sep, extra_child, lane);
      return;
    }

    auto const gp         = path[pi - 1];
    auto const right_slot = molt_right_sib_slot<vertex_t, edge_t>(view.pool, gp, node, lane);
    auto const left_slot  = molt_left_sib_slot<vertex_t, edge_t>(view.pool, gp, node, lane);
    auto const right_sib  = (right_slot >= 0)
                              ? static_cast<molt_unit_t>(view.pool.node_child(gp)[right_slot])
                              : molt_descriptor_t::invalid_unit;
    auto const left_sib   = (left_slot >= 0)
                              ? static_cast<molt_unit_t>(view.pool.node_child(gp)[left_slot])
                              : molt_descriptor_t::invalid_unit;
    auto const right_pad  = (right_sib != molt_descriptor_t::invalid_unit) &&
                           molt_node_has_pad<vertex_t, edge_t>(view.pool, right_sib, lane);
    auto const left_pad   = (left_sib != molt_descriptor_t::invalid_unit) &&
                           molt_node_has_pad<vertex_t, edge_t>(view.pool, left_sib, lane);

    if (right_pad) {
      // takes the new child too, so nothing is left to publish
      molt_index_borrow_right<vertex_t, edge_t>(
        view.pool, gp, node, right_sib, right_slot, extra_sep, extra_child, lane);
      molt_climb_mins<vertex_t, edge_t>(view, path, pi, lane);
      return;
    }
    if (left_pad) {
      molt_index_borrow_left<vertex_t, edge_t>(view.pool, gp, node, left_sib, lane);
      molt_climb_mins<vertex_t, edge_t>(view, path, pi - 1, lane);
      continue;
    }

    auto const sib = (right_sib != molt_descriptor_t::invalid_unit) ? right_sib : left_sib;

    if (sib != molt_descriptor_t::invalid_unit) {
      vertex_t third_sep{};
      auto const third = molt_index_2_into_3<vertex_t, edge_t>(
        view, node, sib, extra_sep, extra_child, &third_sep, lane);
      auto const sl_n  = molt_child_slot_of<vertex_t, edge_t>(view.pool, gp, node, lane);
      auto const sl_s  = molt_child_slot_of<vertex_t, edge_t>(view.pool, gp, sib, lane);
      auto const min_n = molt_node_min_sep<vertex_t, edge_t>(view.pool, node, lane);
      auto const min_s = molt_node_min_sep<vertex_t, edge_t>(view.pool, sib, lane);
      if (lane == 0) {
        if (sl_n >= 0) { view.pool.node_keys(gp)[sl_n] = min_n; }
        if (sl_s >= 0) { view.pool.node_keys(gp)[sl_s] = min_s; }
      }
      __syncwarp();
      extra_sep   = third_sep;
      extra_child = third;
      molt_climb_mins<vertex_t, edge_t>(view, path, pi - 1, lane);
      --pi;
      continue;
    }

    vertex_t right_sep{};
    extra_child =
      molt_split_index_two<vertex_t, edge_t>(view, node, extra_sep, extra_child, &right_sep, lane);
    extra_sep = right_sep;
    molt_touch_parent_sep<vertex_t, edge_t>(view, path, pi, lane);
    --pi;
  }
}

/// Publish a whole leaf from one ascending key per lane: one warp-wide store for
/// the keys and one for the mask.
template <typename vertex_t, typename edge_t>
__device__ void molt_store_leaf_sorted(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                       uint32_t size_class,
                                       molt_unit_t unit,
                                       vertex_t sorted,
                                       int n,
                                       uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using mask_t   = typename geometry::mask_t;

  auto const slots = static_cast<uint32_t>(geometry::class_slots(size_class));
  if (lane < slots) {
    pool.leaf_keys(size_class, unit)[lane] =
      (static_cast<int>(lane) < n) ? sorted : invalid_vertex_id<vertex_t>::value;
  }
  if (lane == 0) { pool.leaf_mask(size_class, unit) = molt_mask_partial_mask<mask_t>(n); }
  __syncwarp();
}

template <typename vertex_t>
__device__ vertex_t molt_merge3_next(vertex_t a_sorted,
                                     int n_a,
                                     int* oa,
                                     vertex_t b_sorted,
                                     int n_b,
                                     int* ob,
                                     vertex_t const* incoming,
                                     int n_in,
                                     int* ni,
                                     uint32_t lane)
{
  auto const full = raft::warp_full_mask();
  auto const a_src = (*oa < n_a) ? *oa : 0;
  auto const b_src = (*ob < n_b) ? *ob : 0;
  auto const av_sh = __shfl_sync(full, a_sorted, a_src);
  auto const bv_sh = __shfl_sync(full, b_sorted, b_src);
  auto const av    = (*oa < n_a) ? av_sh : molt_key_pad<vertex_t>;
  auto const bv    = (*ob < n_b) ? bv_sh : molt_key_pad<vertex_t>;
  auto const cv    = (*ni < n_in) ? incoming[*ni] : molt_key_pad<vertex_t>;

  if (av == molt_key_pad<vertex_t> && bv == molt_key_pad<vertex_t> &&
      cv == molt_key_pad<vertex_t>) {
    return molt_key_pad<vertex_t>;
  }

  if (av != molt_key_pad<vertex_t> && av == cv) {
    ++(*oa);
    ++(*ni);
    if (bv == av) { ++(*ob); }
    return av;
  }
  if (bv != molt_key_pad<vertex_t> && bv == cv) {
    ++(*ob);
    ++(*ni);
    return bv;
  }
  if (av != molt_key_pad<vertex_t> && av == bv) {
    ++(*oa);
    ++(*ob);
    return av;
  }

  auto pick = av;
  int src   = 0;
  if (bv < pick) {
    pick = bv;
    src  = 1;
  }
  if (cv < pick) {
    pick = cv;
    src  = 2;
  }
  if (src == 0) {
    ++(*oa);
  } else if (src == 1) {
    ++(*ob);
  } else {
    ++(*ni);
  }
  return pick;
}

template <typename vertex_t, typename edge_t>
__device__ void molt_write_leaf_merge3(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                       molt_unit_t unit,
                                       vertex_t a_sorted,
                                       int n_a,
                                       int* oa,
                                       vertex_t b_sorted,
                                       int n_b,
                                       int* ob,
                                       vertex_t const* incoming,
                                       int n_in,
                                       int* ni,
                                       int want,
                                       vertex_t* min_out,
                                       uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const c     = geometry::multi_leaf_class;
  auto const slots = static_cast<int>(geometry::class_slots(c));
  if (want > slots) { want = slots; }

  // The merge is sequential, but its OUTPUT need not be: lane s keeps the s-th
  // key in a register and the leaf lands in one warp-wide store. Writing slot by
  // slot from lane 0 was `want` dependent global stores plus a tail fill, all
  // with 31 lanes idle, and the R-MAT build leaves nodes packed — so almost every
  // insert comes through here.
  vertex_t first = molt_key_pad<vertex_t>;
  vertex_t mine  = molt_key_pad<vertex_t>;
  int live       = 0;
  for (int s = 0; s < want; ++s) {
    auto const pick = molt_merge3_next(a_sorted, n_a, oa, b_sorted, n_b, ob, incoming, n_in, ni, lane);
    if (pick == molt_key_pad<vertex_t>) { break; }
    if (s == 0) { first = pick; }
    if (static_cast<int>(lane) == s) { mine = pick; }
    ++live;
  }
  molt_store_leaf_sorted<vertex_t, edge_t>(view.pool, c, unit, mine, live, lane);
  *min_out = first;
}

template <typename vertex_t, typename edge_t>
__device__ molt_unit_t molt_take_leaf_merge3(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                             vertex_t a_sorted,
                                             int n_a,
                                             int* oa,
                                             vertex_t b_sorted,
                                             int n_b,
                                             int* ob,
                                             vertex_t const* incoming,
                                             int n_in,
                                             int* ni,
                                             int want,
                                             vertex_t* min_out,
                                             uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  if (want <= 0) { return molt_descriptor_t::invalid_unit; }
  auto const unit = molt_alloc_broadcast<vertex_t, edge_t>(
    view, geometry::multi_leaf_class, lane);
  molt_write_leaf_merge3<vertex_t, edge_t>(
    view, unit, a_sorted, n_a, oa, b_sorted, n_b, ob, incoming, n_in, ni, want, min_out, lane);
  return unit;
}

template <typename vertex_t, typename edge_t>
__device__ int molt_count_new_in_leaf(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                      uint32_t size_class,
                                      molt_unit_t unit,
                                      vertex_t const* keys,
                                      int n,
                                      uint32_t lane,
                                      bool skip_present)
{
  if (!skip_present) { return n; }
  int u = 0;
  for (int i = 0; i < n; ++i) {
    if (!molt_leaf_has_key<vertex_t, edge_t>(pool, size_class, unit, keys[i], lane)) { ++u; }
  }
  return u;
}

template <typename vertex_t, typename edge_t>
__device__ int molt_append_into_leaf(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                     molt_unit_t parent,
                                     molt_unit_t leaf,
                                     vertex_t const* keys,
                                     int n,
                                     uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using mask_t   = typename geometry::mask_t;

  auto const c     = geometry::multi_leaf_class;
  auto const slots = static_cast<uint32_t>(geometry::class_slots(c));
  auto const full  = raft::warp_full_mask();
  auto& mask       = view.pool.leaf_mask(c, leaf);
  auto* leaf_keys  = view.pool.leaf_keys(c, leaf);

  // One lane per slot, so the leaf is one load and a free slot is a rank in a
  // ballot. Lane 0 walking 31 slots per key was O(n * slots) dependent loads on
  // a single lane, which is most of the append cost on a dense row.
  auto const m         = mask;
  auto const in_range  = lane < slots;
  auto live_lane       = in_range && (((m >> lane) & mask_t{1}) != mask_t{0});
  vertex_t slot_key    = live_lane ? leaf_keys[lane] : molt_key_pad<vertex_t>;
  auto const free_bits = __ballot_sync(full, in_range && !live_lane);
  auto const free_cnt  = __popc(free_bits);
  auto const my_rank   = (in_range && !live_lane)
                           ? __popc(free_bits & ((uint32_t{1} << lane) - uint32_t{1}))
                           : -1;

  int used   = 0;
  int placed = 0;
  if (!view.skip_present) {
    // The caller promises the run is new and unique, so the whole prefix that
    // fits goes in at once: every lane that owns one of the first `take` free
    // slots stores its key, and no lane looks at another key.
    placed = (n < free_cnt) ? n : free_cnt;
    used   = placed;
    if (my_rank >= 0 && my_rank < placed) { leaf_keys[lane] = keys[my_rank]; }
  } else {
    for (int i = 0; i < n; ++i) {
      auto const k = keys[i];
      if (__ballot_sync(full, live_lane && slot_key == k) != 0) {
        used = i + 1;
        continue;
      }
      if (placed >= free_cnt) { break; }
      if (my_rank == placed) {
        leaf_keys[lane] = k;
        slot_key        = k;
        live_lane       = true;
      }
      ++placed;
      used = i + 1;
    }
  }
  if (placed > 0) {
    auto const added = __ballot_sync(full, my_rank >= 0 && my_rank < placed);
    if (lane == 0) { mask = static_cast<mask_t>(m | static_cast<mask_t>(added)); }
  }
  __syncwarp();

  int pslot = -1;
  if (parent != molt_descriptor_t::invalid_unit) {
    pslot = molt_child_slot_of<vertex_t, edge_t>(view.pool, parent, leaf, lane);
  }
  auto const mn = molt_leaf_extreme<vertex_t, edge_t>(view.pool, c, leaf, lane, false);
  if (lane == 0 && pslot >= 0) { view.pool.node_keys(parent)[pslot] = mn; }
  __syncwarp();
  return used;
}

template <typename vertex_t, typename edge_t>
__device__ void molt_put_one_in_leaf(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                     uint32_t size_class,
                                     molt_unit_t unit,
                                     vertex_t key,
                                     uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using mask_t   = typename geometry::mask_t;

  if (lane == 0) {
    auto m            = pool.leaf_mask(size_class, unit);
    auto const slot   = molt_first_free_slot(m, geometry::claim_mask);
    pool.leaf_keys(size_class, unit)[slot] = key;
    m |= static_cast<mask_t>(mask_t{1} << slot);
    pool.leaf_mask(size_class, unit) = m;
  }
  __syncwarp();
}

/// Put @p n keys, the k-th held by lane k, into @p unit's free slots at once.
/// Returns the smallest key placed, or PAD when none was.
///
/// The alternative is one molt_put_one_in_leaf per key, and each of those is a
/// read-modify-write of the mask on lane 0 — up to 31 dependent round trips to
/// place what fits in a single warp store.
template <typename vertex_t, typename edge_t>
__device__ vertex_t molt_place_lane_keys(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                         uint32_t size_class,
                                         molt_unit_t unit,
                                         vertex_t mine,
                                         int n,
                                         uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using mask_t   = typename geometry::mask_t;

  auto const full     = raft::warp_full_mask();
  if (n <= 0) { return molt_key_pad<vertex_t>; }

  auto const slots    = static_cast<uint32_t>(geometry::class_slots(size_class));
  auto const m        = pool.leaf_mask(size_class, unit);
  auto const in_range = lane < slots;
  auto const live     = in_range && (((m >> lane) & mask_t{1}) != mask_t{0});
  auto const free_bits = __ballot_sync(full, in_range && !live);
  auto const rank =
    (in_range && !live) ? __popc(free_bits & ((uint32_t{1} << lane) - uint32_t{1})) : -1;

  auto const takes = (rank >= 0) && (rank < n);
  auto const key   = __shfl_sync(full, mine, takes ? static_cast<uint32_t>(rank) : uint32_t{0});
  if (takes) { pool.leaf_keys(size_class, unit)[lane] = key; }
  auto const added = __ballot_sync(full, takes);
  if (lane == 0) {
    pool.leaf_mask(size_class, unit) = static_cast<mask_t>(m | static_cast<mask_t>(added));
  }
  __syncwarp();

  auto const placed = (lane < static_cast<uint32_t>(n)) ? mine : molt_key_pad<vertex_t>;
  return molt_warp_min(placed);
}

template <typename vertex_t, typename edge_t>
__device__ void molt_append_right_from_merge(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                             molt_descriptor_t& desc,
                                             vertex_t a_sorted,
                                             int n_a,
                                             int oa,
                                             vertex_t b_sorted,
                                             int n_b,
                                             int ob,
                                             vertex_t const* incoming,
                                             int n_in,
                                             int ni,
                                             uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const slots = static_cast<int>(geometry::class_slots(geometry::multi_leaf_class));

  while (true) {
    int toa = oa;
    int tob = ob;
    int tni = ni;
    auto const peek =
      molt_merge3_next(a_sorted, n_a, &toa, b_sorted, n_b, &tob, incoming, n_in, &tni, lane);
    if (peek == molt_key_pad<vertex_t>) { break; }

    vertex_t mn{};
    auto const unit = molt_take_leaf_merge3<vertex_t, edge_t>(
      view, a_sorted, n_a, &oa, b_sorted, n_b, &ob, incoming, n_in, &ni, slots, &mn, lane);
    if (unit == molt_descriptor_t::invalid_unit || mn == molt_key_pad<vertex_t>) { break; }

    auto const height = molt_height(desc.locator);
    auto const root   = molt_root(desc.locator);
    auto const ov     = molt_has_overflow(desc.locator);
    auto const body   = ov ? molt_body_of_warp(view.pool, desc, lane) : molt_body_t{};
    molt_unit_t path[molt_path_max];
    uint32_t plen = 0;
    molt_unit_t leaf{};
    molt_descend_path<vertex_t, edge_t>(view,
                                       height,
                                       root,
                                       mn,
                                       path,
                                       &plen,
                                       &leaf,
                                       lane,
                                       nullptr,
                                       nullptr,
                                       ov,
                                       body.base,
                                       body.n);
    auto const pi = (plen >= 2) ? static_cast<int>(plen) - 2 : 0;
    molt_add_child<vertex_t, edge_t>(view, desc, path, pi, mn, unit, lane);
  }
}

template <typename vertex_t, typename edge_t>
__device__ int molt_append_right_array(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                       molt_descriptor_t& desc,
                                       vertex_t const* keys,
                                       int n,
                                       uint32_t lane)
{
  vertex_t none = molt_key_pad<vertex_t>;
  int oa        = 0;
  int ob        = 0;
  int ni        = 0;
  molt_append_right_from_merge<vertex_t, edge_t>(
    view, desc, none, 0, oa, none, 0, ob, keys, n, ni, lane);
  return n;
}

template <typename vertex_t, typename edge_t>
__device__ int molt_borrow_right(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                 molt_unit_t parent,
                                 molt_unit_t leaf,
                                 molt_unit_t sib,
                                 vertex_t a_sorted,
                                 int n_a,
                                 vertex_t const* keys,
                                 int n,
                                 int give,
                                 uint32_t lane)
{
  using geometry   = molt_geometry_t<vertex_t, edge_t>;
  auto const c     = geometry::multi_leaf_class;
  auto const slots = static_cast<int>(geometry::class_slots(c));

  int oa = 0;
  int ob = 0;
  int ni = 0;
  vertex_t none = molt_key_pad<vertex_t>;

  vertex_t kept = molt_key_pad<vertex_t>;
  for (int s = 0; s < slots; ++s) {
    auto const pick =
      molt_merge3_next(a_sorted, n_a, &oa, none, 0, &ob, keys, n, &ni, lane);
    if (pick == molt_key_pad<vertex_t>) { break; }
    if (static_cast<int>(lane) == s) { kept = pick; }
  }
  kept = molt_warp_sort_asc(kept, lane);
  auto n_kept = 0;
  {
    auto const live = (lane < static_cast<uint32_t>(slots)) && (kept != molt_key_pad<vertex_t>);
    n_kept          = __popc(__ballot_sync(raft::warp_full_mask(), live));
  }
  molt_store_leaf_sorted<vertex_t, edge_t>(view.pool, c, leaf, kept, n_kept, lane);

  auto sib_min = molt_leaf_extreme<vertex_t, edge_t>(view.pool, c, sib, lane, false);
  {
    vertex_t given = molt_key_pad<vertex_t>;
    int n_given    = 0;
    for (int g = 0; g < give; ++g) {
      auto const pick =
        molt_merge3_next(a_sorted, n_a, &oa, none, 0, &ob, keys, n, &ni, lane);
      if (pick == molt_key_pad<vertex_t>) { break; }
      if (static_cast<int>(lane) == g) { given = pick; }
      ++n_given;
    }
    auto const low =
      molt_place_lane_keys<vertex_t, edge_t>(view.pool, c, sib, given, n_given, lane);
    if (low < sib_min) { sib_min = low; }
  }

  auto const leaf_slot = molt_child_slot_of<vertex_t, edge_t>(view.pool, parent, leaf, lane);
  auto const sib_slot  = molt_child_slot_of<vertex_t, edge_t>(view.pool, parent, sib, lane);
  auto const leaf_min  = molt_leaf_extreme<vertex_t, edge_t>(view.pool, c, leaf, lane, false);
  if (lane == 0) {
    if (leaf_slot >= 0) { view.pool.node_keys(parent)[leaf_slot] = leaf_min; }
    if (sib_slot >= 0) { view.pool.node_keys(parent)[sib_slot] = sib_min; }
  }
  __syncwarp();
  return ni;
}

template <typename vertex_t, typename edge_t>
__device__ int molt_split_leaves_2_into_3(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                          molt_descriptor_t& desc,
                                          molt_unit_t const* path,
                                          uint32_t plen,
                                          molt_unit_t leaf_a,
                                          molt_unit_t leaf_b,
                                          vertex_t const* keys,
                                          int n,
                                          uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const c   = geometry::multi_leaf_class;
  auto const slots =
    static_cast<int>(geometry::class_slots(c));

  int n_a = 0;
  int n_b = 0;
  auto const a_sorted = molt_leaf_sorted<vertex_t, edge_t>(view.pool, c, leaf_a, lane, &n_a);
  auto const b_sorted = molt_leaf_sorted<vertex_t, edge_t>(view.pool, c, leaf_b, lane, &n_b);

  int uniq = 0;
  for (int i = 0; i < n; ++i) {
    if (!view.skip_present) {
      ++uniq;
      continue;
    }
    auto const in_a = molt_leaf_has_key<vertex_t, edge_t>(view.pool, c, leaf_a, keys[i], lane);
    auto const in_b = molt_leaf_has_key<vertex_t, edge_t>(view.pool, c, leaf_b, keys[i], lane);
    if (!in_a && !in_b) { ++uniq; }
  }
  auto const n_tot = n_a + n_b + uniq;
  auto const take  = (n_tot < 3 * slots) ? n_tot : (3 * slots);
  auto const n0    = take / 3;
  auto const n1    = (take - n0) / 2;
  auto const n2    = take - n0 - n1;

  int oa = 0;
  int ob = 0;
  int ni = 0;
  vertex_t m0{}, m1{}, m2{};
  molt_write_leaf_merge3<vertex_t, edge_t>(
    view, leaf_a, a_sorted, n_a, &oa, b_sorted, n_b, &ob, keys, n, &ni, n0, &m0, lane);
  molt_write_leaf_merge3<vertex_t, edge_t>(
    view, leaf_b, a_sorted, n_a, &oa, b_sorted, n_b, &ob, keys, n, &ni, n1, &m1, lane);
  auto const u2 = molt_take_leaf_merge3<vertex_t, edge_t>(
    view, a_sorted, n_a, &oa, b_sorted, n_b, &ob, keys, n, &ni, n2, &m2, lane);

  auto const parent = path[plen - 2];
  auto const sl_a   = molt_child_slot_of<vertex_t, edge_t>(view.pool, parent, leaf_a, lane);
  auto const sl_b   = molt_child_slot_of<vertex_t, edge_t>(view.pool, parent, leaf_b, lane);
  molt_set_child_slot<vertex_t, edge_t>(view.pool, parent, sl_a, m0, leaf_a, lane);
  molt_set_child_slot<vertex_t, edge_t>(view.pool, parent, sl_b, m1, leaf_b, lane);

  molt_unit_t upath[molt_path_max];
  for (uint32_t p = 0; p < plen; ++p) { upath[p] = path[p]; }
  auto const pi = static_cast<int>(plen) - 2;
  molt_add_child<vertex_t, edge_t>(view, desc, upath, pi, m2, u2, lane);
  // Union may exceed 3*31. The smallest 93 are in a, b, u2; the rest of the
  // merge (original keys included) must become new leaves to the right of u2,
  // not disappear when a and b were overwritten.
  molt_append_right_from_merge<vertex_t, edge_t>(
    view, desc, a_sorted, n_a, oa, b_sorted, n_b, ob, keys, n, ni, lane);
  return n;
}

/// 52b–52d: first overflow freezes the consecutive body and reserves the last
/// root slot for (body_n, leaf_base). Later overflow leaves hang off the index;
/// the packed body is not rewritten.
template <typename vertex_t, typename edge_t>
__device__ void molt_freeze_body(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                 molt_descriptor_t& desc,
                                 uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;

  if (molt_has_overflow(desc.locator)) { return; }
  auto height = molt_height(desc.locator);
  if (height < 2) { return; }

  auto root = molt_root(desc.locator);
  auto const last_k = view.pool.node_keys(root)[geometry::fanout - 1];
  if (last_k != molt_key_pad<vertex_t>) {
    auto const mn = molt_node_min_sep<vertex_t, edge_t>(view.pool, root, lane);
    molt_unit_t kids_u[1]{root};
    vertex_t kids_m[1]{mn};
    auto const new_root =
      molt_fill_index_node<vertex_t, edge_t>(view, kids_u, kids_m, 1, lane);
    height += 1;
    if (lane == 0) {
      desc.locator = molt_pack_locator(new_root, height, geometry::multi_leaf_class);
    }
    __syncwarp();
    root = new_root;
  }

  auto const body = molt_leaf_span_warp<vertex_t, edge_t>(view.pool, desc.locator, lane);
  if (lane == 0) {
    view.pool.node_child(root)[geometry::fanout - 1] = static_cast<child_t>(body.base);
    view.pool.node_keys(root)[geometry::fanout - 1]  = static_cast<vertex_t>(body.n);
    desc.locator = molt_pack_locator(root, height, molt_overflow_size_class);
  }
  __syncwarp();
}

template <typename vertex_t, typename edge_t>
__device__ __noinline__ int molt_place_in_leaf(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                  molt_descriptor_t& desc,
                                  molt_unit_t const* path,
                                  uint32_t plen,
                                  molt_unit_t leaf,
                                  vertex_t const* keys,
                                  int n,
                                  uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  if (leaf == molt_descriptor_t::invalid_unit || plen < 2 || n <= 0) { return 0; }

  auto const parent = path[plen - 2];
  auto const pi     = static_cast<int>(plen) - 2;
  auto const c      = geometry::multi_leaf_class;
  auto const slots  = static_cast<int>(geometry::class_slots(c));
  auto const mask   = view.pool.leaf_mask(c, leaf);
  auto const live   = molt_live_count(mask, geometry::claim_mask);
  auto const uniq   = molt_count_new_in_leaf<vertex_t, edge_t>(
    view.pool, c, leaf, keys, n, lane, view.skip_present);
  if (uniq == 0) { return n; }

  if (live + uniq <= slots) {
    auto const adv =
      molt_append_into_leaf<vertex_t, edge_t>(view, parent, leaf, keys, n, lane);
    molt_climb_mins<vertex_t, edge_t>(view, path, pi, lane);
    return adv;
  }

  auto const used39 =
    molt_append_into_leaf<vertex_t, edge_t>(view, parent, leaf, keys, n, lane);
  if (used39 == n) {
    molt_climb_mins<vertex_t, edge_t>(view, path, pi, lane);
    return n;
  }

  keys += used39;
  n -= used39;

  // 52b / 45h: the packed leaf stays. Remaining keys become overflow leaves.
  molt_freeze_body<vertex_t, edge_t>(view, desc, lane);
  molt_append_right_array<vertex_t, edge_t>(view, desc, keys, n, lane);
  molt_climb_mins<vertex_t, edge_t>(view, path, pi, lane);
  return used39 + n;
}

template <typename vertex_t, typename edge_t>
__device__ __noinline__ edge_t molt_flush_leaf_run(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                      molt_descriptor_t& desc,
                                      uint32_t height,
                                      molt_unit_t const* path,
                                      uint32_t plen,
                                      molt_unit_t leaf,
                                      vertex_t const* keys,
                                      int n_run,
                                      uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const c = geometry::multi_leaf_class;

  // Without skip_present every key counts, so the count pass has no answer to
  // find. Descending for it would double the tree traffic of the whole insert.
  int applied = n_run;
  if (view.skip_present) {
    applied = 0;
    for (int k = 0; k < n_run; ++k) {
      molt_unit_t p0[molt_path_max];
      uint32_t l0 = 0;
      molt_unit_t lf0{};
      auto const ov   = molt_has_overflow(desc.locator);
      auto const body = ov ? molt_body_of_warp(view.pool, desc, lane) : molt_body_t{};
      molt_descend_path<vertex_t, edge_t>(view,
                                         height,
                                         molt_root(desc.locator),
                                         keys[k],
                                         p0,
                                         &l0,
                                         &lf0,
                                         lane,
                                         nullptr,
                                         nullptr,
                                         ov,
                                         body.base,
                                         body.n);
      if (!molt_leaf_has_key<vertex_t, edge_t>(view.pool, c, lf0, keys[k], lane)) { ++applied; }
    }
    if (applied == 0) { return edge_t{0}; }
  }

  int i = 0;
  while (i < n_run) {
    height = molt_height(desc.locator);
    auto const root = molt_root(desc.locator);
    molt_unit_t cur_path[molt_path_max];
    uint32_t cur_plen = 0;
    molt_unit_t cur_leaf{};
    vertex_t cur_hi{};
    auto const ov   = molt_has_overflow(desc.locator);
    auto const body = ov ? molt_body_of_warp(view.pool, desc, lane) : molt_body_t{};
    molt_descend_path<vertex_t, edge_t>(view,
                                       height,
                                       root,
                                       keys[i],
                                       cur_path,
                                       &cur_plen,
                                       &cur_leaf,
                                       lane,
                                       &cur_hi,
                                       nullptr,
                                       ov,
                                       body.base,
                                       body.n);
    if (view.skip_present &&
        molt_leaf_has_key<vertex_t, edge_t>(view.pool, c, cur_leaf, keys[i], lane)) {
      ++i;
      continue;
    }
    // keys is sorted, so the run below this leaf's bound is its group. No
    // descent per key: that was ~2 dependent node fetches per edge inserted.
    int j = i + 1;
    while (j < n_run && keys[j] < cur_hi) { ++j; }
    auto const adv = molt_place_in_leaf<vertex_t, edge_t>(
      view, desc, cur_path, cur_plen, cur_leaf, keys + i, j - i, lane);
    i += (adv > 0) ? adv : 1;
  }
  (void)path;
  (void)plen;
  (void)leaf;
  return static_cast<edge_t>(applied);
}

template <typename vertex_t, typename edge_t>
__device__ __noinline__ edge_t molt_place_short_union(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                                      molt_descriptor_t& desc,
                                                      uint32_t height,
                                                      uint64_t locator,
                                                      vertex_t old_sorted,
                                                      int n_old,
                                                      vertex_t const* new_keys,
                                                      int n_new,
                                                      int applied,
                                                      uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const n_total = n_old + applied;
  if (n_total <= static_cast<int>(geometry::class_slots(geometry::multi_leaf_class)) &&
      molt_shape_of<vertex_t, edge_t>(static_cast<edge_t>(n_total)).height == 1) {
    auto const shape = molt_shape_of<vertex_t, edge_t>(static_cast<edge_t>(n_total));
    auto const c     = static_cast<uint32_t>(shape.size_class);
    auto const slots = static_cast<int>(geometry::class_slots(c));
    auto const unit  = molt_alloc_broadcast<vertex_t, edge_t>(view, c, lane);
    int oa = 0, ob = 0, ni = 0;
    vertex_t none = molt_key_pad<vertex_t>;
    vertex_t mine = molt_key_pad<vertex_t>;
    int live      = 0;
    for (int s = 0; s < slots; ++s) {
      auto const pick =
        molt_merge3_next(old_sorted, n_old, &oa, none, 0, &ob, new_keys, n_new, &ni, lane);
      if (pick == molt_key_pad<vertex_t>) { break; }
      if (static_cast<int>(lane) == s) { mine = pick; }
      ++live;
    }
    molt_store_leaf_sorted<vertex_t, edge_t>(view.pool, c, unit, mine, live, lane);
    if (lane == 0) {
      desc.locator = molt_pack_locator(unit, 1, c);
      // Out of lane 1 and into a block, so the tag goes.
      molt_clear_inline(desc);
      molt_add_degree(desc, static_cast<uint64_t>(applied));
    }
    __syncwarp();
    return static_cast<edge_t>(applied);
  }

  // 45f + 52b: keep the live class-2 leaf as the body. Do not merge-rewrite it.
  // New keys hang as overflow. Inline / class-0/1 promotion still builds a
  // first leaf from the union prefix — that leaf did not exist yet.
  vertex_t mn{};
  auto const reuse  = (height == 1) && (molt_size_class(locator) == geometry::multi_leaf_class);
  molt_unit_t leaf  = reuse ? molt_root(locator) : molt_descriptor_t::invalid_unit;
  if (reuse) {
    mn = molt_leaf_extreme<vertex_t, edge_t>(
      view.pool, geometry::multi_leaf_class, leaf, lane, false);
  } else {
    int oa = 0, ob = 0, ni = 0;
    vertex_t none = molt_key_pad<vertex_t>;
    auto const slots2 = static_cast<int>(geometry::class_slots(geometry::multi_leaf_class));
    leaf = molt_take_leaf_merge3<vertex_t, edge_t>(
      view, old_sorted, n_old, &oa, none, 0, &ob, new_keys, n_new, &ni, slots2, &mn, lane);
    molt_unit_t kids_u[1]{leaf};
    vertex_t kids_m[1]{mn};
    auto const root =
      molt_fill_index_node<vertex_t, edge_t>(view, kids_u, kids_m, 1, lane);
    if (lane == 0) {
      desc.locator = molt_pack_locator(root, 2, geometry::multi_leaf_class);
    }
    __syncwarp();
    molt_freeze_body<vertex_t, edge_t>(view, desc, lane);
    molt_append_right_from_merge<vertex_t, edge_t>(
      view, desc, old_sorted, n_old, oa, none, 0, ob, new_keys, n_new, ni, lane);
    if (lane == 0) { molt_add_degree(desc, static_cast<uint64_t>(applied)); }
    __syncwarp();
    return static_cast<edge_t>(applied);
  }

  molt_unit_t kids_u[1]{leaf};
  vertex_t kids_m[1]{mn};
  auto const root =
    molt_fill_index_node<vertex_t, edge_t>(view, kids_u, kids_m, 1, lane);
  if (lane == 0) {
    desc.locator = molt_pack_locator(root, 2, geometry::multi_leaf_class);
  }
  __syncwarp();
  molt_freeze_body<vertex_t, edge_t>(view, desc, lane);
  molt_append_right_array<vertex_t, edge_t>(view, desc, new_keys, n_new, lane);
  if (lane == 0) { molt_add_degree(desc, static_cast<uint64_t>(applied)); }
  __syncwarp();
  return static_cast<edge_t>(applied);
}

template <typename vertex_t>
__device__ int molt_count_new_against_old(vertex_t old_sorted,
                                          int n_old,
                                          vertex_t const* new_keys,
                                          int n_new,
                                          uint32_t lane,
                                          bool skip_present)
{
  if (!skip_present) { return n_new; }
  int applied = 0;
  for (int i = 0; i < n_new; ++i) {
    auto const mine = (lane < static_cast<uint32_t>(n_old)) && (old_sorted == new_keys[i]);
    if (__ballot_sync(raft::warp_full_mask(), mine) == 0) { ++applied; }
  }
  return applied;
}

// 20c: stay in lane 1 while degree <= cap; the insert that crosses allocates
// a leaf and publishes {new_degree, locator} as one 16 B store (20b).
template <typename vertex_t, typename edge_t>
__device__ __noinline__ edge_t molt_insert_inline(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                                  vertex_t v,
                                                  vertex_t const* new_keys,
                                                  int n_new,
                                                  uint32_t lane)
{
  auto& live         = view.descriptors[v];
  auto const n_old   = static_cast<int>(molt_degree_of(live));
  auto const loc     = live.locator;
  auto const cap     = static_cast<int>(molt_inline_cap<vertex_t>());

  vertex_t old_sorted = (lane < static_cast<uint32_t>(n_old))
                          ? molt_inline_key<vertex_t>(loc, lane)
                          : molt_key_pad<vertex_t>;
  old_sorted          = molt_warp_sort_asc(old_sorted, lane);

  auto const applied =
    molt_count_new_against_old(old_sorted, n_old, new_keys, n_new, lane, view.skip_present);
  if (applied == 0) { return edge_t{0}; }

  auto const n_total = n_old + applied;
  if (n_total <= cap) {
    int oa = 0, ob = 0, ni = 0;
    vertex_t none = molt_key_pad<vertex_t>;
    vertex_t k0   = vertex_t{0};
    vertex_t k1   = vertex_t{0};
    int live_n    = 0;
    for (int s = 0; s < cap; ++s) {
      auto const pick =
        molt_merge3_next(old_sorted, n_old, &oa, none, 0, &ob, new_keys, n_new, &ni, lane);
      if (pick == molt_key_pad<vertex_t>) { break; }
      if (lane == 0) {
        if (s == 0) {
          k0 = pick;
        } else {
          k1 = pick;
        }
      }
      ++live_n;
    }
    if (lane == 0) {
      molt_publish_descriptor(
        live,
        molt_descriptor_t{molt_inline_degree(static_cast<uint64_t>(live_n)),
                          molt_pack_inline(k0, k1)});
    }
    __syncwarp();
    return static_cast<edge_t>(applied);
  }

  // Allocate and fill first; the live descriptor still says inline. Only the
  // 16 B store below publishes the locator (20b).
  molt_descriptor_t local{
    static_cast<uint64_t>(n_old),
    molt_pack_locator(molt_descriptor_t::empty_root, 0, 0)};
  auto const got = molt_place_short_union<vertex_t, edge_t>(
    view, local, 0, local.locator, old_sorted, n_old, new_keys, n_new, applied, lane);
  if (lane == 0) { molt_publish_descriptor(live, local); }
  __syncwarp();
  return got;
}

template <typename vertex_t, typename edge_t>
__device__ __noinline__ edge_t molt_insert_short(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                    vertex_t v,
                                    vertex_t const* new_keys,
                                    int n_new,
                                    uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using mask_t   = typename geometry::mask_t;

  auto& desc         = view.descriptors[v];
  auto const locator = desc.locator;
  auto const height  = molt_height(locator);

  vertex_t old_sorted = molt_key_pad<vertex_t>;
  int n_old           = 0;

  if (height == 1) {
    auto const c     = molt_size_class(locator);
    auto const unit  = molt_root(locator);
    auto const slots = static_cast<uint32_t>(geometry::class_slots(c));
    auto const mask  = view.pool.leaf_mask(c, unit);
    auto const live  = (lane < slots) && (((mask >> lane) & mask_t{1}) != mask_t{0});
    old_sorted       = live ? view.pool.leaf_keys(c, unit)[lane] : molt_key_pad<vertex_t>;
    old_sorted       = molt_warp_sort_asc(old_sorted, lane);
    n_old            = molt_live_count(mask, geometry::claim_mask);
  }

  auto const applied =
    molt_count_new_against_old(old_sorted, n_old, new_keys, n_new, lane, view.skip_present);
  if (applied == 0) { return edge_t{0}; }

  if (height == 1 && molt_size_class(locator) == geometry::multi_leaf_class &&
      n_old + applied <= static_cast<int>(geometry::class_slots(geometry::multi_leaf_class))) {
    molt_append_into_leaf<vertex_t, edge_t>(
      view, molt_descriptor_t::invalid_unit, molt_root(locator), new_keys, n_new, lane);
    if (lane == 0) { molt_add_degree(desc, static_cast<uint64_t>(applied)); }
    __syncwarp();
    return static_cast<edge_t>(applied);
  }

  return molt_place_short_union<vertex_t, edge_t>(
    view, desc, height, locator, old_sorted, n_old, new_keys, n_new, applied, lane);
}

template <typename vertex_t, typename edge_t>
__device__ __noinline__ edge_t molt_insert_tall(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                                vertex_t v,
                                                vertex_t const* new_keys,
                                                int n_new,
                                                uint32_t lane)
{
  auto& desc     = view.descriptors[v];
  auto const height = molt_height(desc.locator);
  auto const applied = molt_flush_leaf_run<vertex_t, edge_t>(
    view,
    desc,
    height,
    nullptr,
    0,
    molt_descriptor_t::invalid_unit,
    new_keys,
    n_new,
    lane);
  if (lane == 0) { molt_add_degree(desc, static_cast<uint64_t>(applied)); }
  __syncwarp();
  return applied;
}

template <typename vertex_t, typename edge_t>
__device__ edge_t molt_insert_vertex(molt_mutate_view_t<vertex_t, edge_t> const& view,
                                     vertex_t v,
                                     vertex_t const* new_keys,
                                     int n_new,
                                     uint32_t lane)
{
  auto const d = molt_degree_of(view.descriptors[v]);
  // The tag, or an empty vertex that has nothing yet. Both go to the inline
  // path: one already lives in lane 1, the other is about to. A vertex that
  // delete shrank still owns its block, carries no tag, and must be inserted
  // into that block rather than over its locator.
  if (view.inline_low_degree &&
      (molt_is_inline_desc(view.descriptors[v]) || (d == 0))) {
    return molt_insert_inline<vertex_t, edge_t>(view, v, new_keys, n_new, lane);
  }

  auto const height = molt_height(view.descriptors[v].locator);
  if (height <= 1) {
    return molt_insert_short<vertex_t, edge_t>(view, v, new_keys, n_new, lane);
  }
  return molt_insert_tall<vertex_t, edge_t>(view, v, new_keys, n_new, lane);
}

template <typename vertex_t, typename edge_t>
__global__ static void molt_insert_kernel(molt_mutate_view_t<vertex_t, edge_t> view,
                                          raft::device_span<vertex_t const> sources,
                                          raft::device_span<edge_t const> run_offsets,
                                          raft::device_span<vertex_t const> minors,
                                          raft::device_span<uint32_t const> active,
                                          raft::device_span<edge_t> applied,
                                          raft::device_span<uint8_t> deferred)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = static_cast<uint32_t>(tid % raft::warp_size());
  size_t idx      = tid / raft::warp_size();

  static constexpr uint32_t scratch_n = geometry::fanout * 2 + 1;
  static constexpr uint32_t warps     = molt_insert_block_size / 32;
  __shared__ molt_unit_t s_units[warps * scratch_n];
  __shared__ vertex_t s_seps[warps * scratch_n];
  {
    auto const w     = static_cast<uint32_t>(threadIdx.x) / 32u;
    view.split_units = s_units + w * scratch_n;
    view.split_seps  = s_seps + w * scratch_n;
  }

  // run_offsets is indexed by run, not by vertex: sources[pos] owns
  // minors[run_offsets[pos], run_offsets[pos + 1]).
  while (idx < active.size()) {
    auto const pos   = active[idx];
    auto const v     = sources[pos];
    auto const first = run_offsets[pos];
    auto const n     = static_cast<int>(run_offsets[pos + 1] - first);

    if (n > 0) {
      auto const height = molt_height(view.descriptors[v].locator);
      uint64_t need[molt_num_size_classes]{};
      uint64_t used[molt_num_size_classes]{};
      auto local = view;
      local.used = used;
      if (lane == 0) { molt_insert_need<vertex_t, edge_t>(height, n, need); }
      if (molt_admit_source<vertex_t, edge_t>(local, height, n, lane)) {
        auto const got =
          molt_insert_vertex<vertex_t, edge_t>(local, v, minors.data() + first, n, lane);
        molt_refund_unused(local.reserve, need, used, lane);
        if (lane == 0) { applied[pos] = got; }
      } else if (lane == 0) {
        deferred[pos] = uint8_t{1};
      }
    }

    idx += gridDim.x * (blockDim.x / raft::warp_size());
  }
}

}  // namespace detail
}  // namespace cugraph
