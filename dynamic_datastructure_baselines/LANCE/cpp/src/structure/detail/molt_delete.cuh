/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Batch delete. Locate then erase, one thread per SOURCE VERTEX, which is what
 * makes it race-free without a latch: the sort and run-length encoding the
 * caller already performs gives exactly one owner per vertex, and two vertices
 * never share a block. Same ownership argument as the insert pipeline's
 * plan/place/publish (requirements 132, 140).
 *
 * Erase is SWAP-WITH-LAST rather than hole punching, so a leaf's live slots stay
 * a dense prefix and nothing ever has to be compacted later. That density is a
 * CONTRACT, not an accident: the probe's live bound and every count-from-degree
 * shortcut depend on it (requirement 133).
 *
 * SCOPE, stated rather than discovered: this deletes edges. It does not shrink a
 * vertex's size class, collapse a tree whose leaves have emptied, or return a
 * block to the pool — those are the collector of requirement 49n, which is not
 * built. A vertex that loses every edge keeps its block and reports degree 0,
 * which every reader already handles correctly.
 */
#pragma once

#include "structure/detail/molt_build.cuh"  // molt_cas_slot, shared with placement
#include "structure/detail/molt_probe.cuh"

#include <cugraph/graph.hpp>  // invalid_vertex_id, used by the erase sentinel
#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_property.hpp>

#include <raft/core/device_span.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/copy.h>
#include <thrust/distance.h>
#include <thrust/fill.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/functional.h>
#include <thrust/transform.h>
#include <thrust/for_each.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <limits>

namespace cugraph {
namespace detail {

static size_t constexpr molt_delete_block_size = 128;

/// Where a key lives. `slot` indexes keys within the block, not within a sector.
struct molt_site_t {
  molt_unit_t unit{};
  uint32_t size_class{};
  uint32_t slot{};
  bool found{false};
};

// ---------------------------------------------------------------------------
// locate
// ---------------------------------------------------------------------------

/// The slot holding @p key in a leaf, or -1. A full scan, so it makes no
/// assumption about where in the block a key sits. No liveness test: a dead slot
/// holds molt_key_pad, and callers never delete that (requirement 134).
template <typename vertex_t, typename edge_t>
__device__ int molt_leaf_find_slot(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                   uint32_t c,
                                   molt_unit_t unit,
                                   vertex_t key)
{
  using geometry   = molt_geometry_t<vertex_t, edge_t>;
  auto const slots = static_cast<uint32_t>(geometry::class_slots(c));
  auto const* keys = pool.leaf_keys(c, unit);

  for (uint32_t i = 0; i < slots; ++i) {
    if (keys[i] == key) { return static_cast<int>(i); }
  }
  return -1;
}

/// The overflow tree's copy of molt_ov_has_key, reporting the site.
template <typename vertex_t, typename edge_t>
__device__ molt_site_t molt_ov_locate(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                      molt_unit_t ov_root,
                                      uint32_t ov_h,
                                      vertex_t key)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  molt_site_t site{};
  if (ov_root == molt_descriptor_t::invalid_unit || ov_h == 0) { return site; }

  auto unit = ov_root;
  for (auto level = ov_h; level > 1; --level) {
    auto const slot = molt_ov_select<vertex_t, edge_t>(pool, unit, key);
    if (slot < 0) { return site; }
    unit = static_cast<molt_unit_t>(pool.node_child(unit)[slot]);
  }

  auto const at =
    molt_leaf_find_slot<vertex_t, edge_t>(pool, geometry::multi_leaf_class, unit, key);
  if (at < 0) { return site; }
  return molt_site_t{unit, geometry::multi_leaf_class, static_cast<uint32_t>(at), true};
}

/**
 * @brief Where is (@p v, @p key)? The descent of molt_lookup_thread, reporting a site.
 *
 * Deliberately a sibling of molt_lookup_thread rather than a refactor of it. The
 * search ORDER has to be identical — body leaf first, then the overflow tree, or
 * a delete could miss a key a lookup finds — but making lookup compute and
 * return a slot would put stores on the hottest path in the structure to serve
 * its coldest caller. If one of the two changes, change both; the tests below
 * check them against each other on the same edges.
 */
template <typename vertex_t, typename edge_t>
__device__ molt_site_t molt_locate_thread(molt_device_view_t<vertex_t, edge_t> const& view,
                                          vertex_t v,
                                          vertex_t key)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  molt_site_t site{};

  auto const locator = view.descriptors[v].locator;
  auto const height  = molt_height(locator);
  if (height == 0) { return site; }

  if (height == 1) {
    auto const c    = molt_size_class(locator);
    auto const unit = molt_root(locator);
    auto const at   = molt_leaf_find_slot<vertex_t, edge_t>(view.pool, c, unit, key);
    if (at < 0) { return site; }
    return molt_site_t{unit, c, static_cast<uint32_t>(at), true};
  }

  auto unit           = molt_root(locator);
  auto const overflow = molt_has_overflow(locator);
  auto const root     = unit;
  auto const last     = geometry::fanout - 1;
  auto const base =
    overflow ? static_cast<molt_unit_t>(view.pool.node_child(root)[last]) : molt_unit_t{0};
  auto const body_n =
    overflow ? molt_unpack_body_n(view.pool.node_keys(root)[last]) : uint32_t{0};

  for (auto level = height; level > 1; --level) {
    auto const* keys = view.pool.node_keys(unit);
    auto const* chs  = view.pool.node_child(unit);

    int slot      = -1;
    vertex_t best = vertex_t{};
    auto const n  = (overflow && (unit == root))
                     ? (geometry::fanout - molt_overflow_run_slot_back)
                     : geometry::fanout;
    for (size_t i = 0; i < n; ++i) {
      auto const separator = keys[i];
      auto const child     = static_cast<molt_unit_t>(chs[i]);
      if (overflow && (level == 2) &&
          !molt_unit_in_body<vertex_t, edge_t>(child, base, body_n)) {
        continue;
      }
      if ((separator <= key) && ((slot < 0) || (separator > best))) {
        best = separator;
        slot = static_cast<int>(i);
      }
    }

    if (slot < 0) {
      if (!overflow) { return site; }
      unit = molt_descriptor_t::invalid_unit;
      break;
    }
    unit = static_cast<molt_unit_t>(view.pool.node_child(unit)[slot]);
  }

  if (unit != molt_descriptor_t::invalid_unit) {
    auto const at = molt_leaf_find_slot<vertex_t, edge_t>(
      view.pool, geometry::multi_leaf_class, unit, key);
    if (at >= 0) {
      return molt_site_t{unit, geometry::multi_leaf_class, static_cast<uint32_t>(at), true};
    }
  }
  if (!overflow) { return site; }

  return molt_ov_locate<vertex_t, edge_t>(
    view.pool,
    molt_ov_root_of<vertex_t, edge_t>(view.pool, root),
    molt_ov_height_of<vertex_t, edge_t>(view.pool, root),
    key);
}

// ---------------------------------------------------------------------------
// erase
// ---------------------------------------------------------------------------

/**
 * @brief Erase from a PACKED leaf: swap-with-last, then restore slot 0 as the min.
 *
 * Swap-with-last rather than hole punching, so the prefix stays dense and there
 * is never compaction debt to service (requirement 132).
 *
 * The slot-0 restore is not decoration. `molt_plan_one` reads `leaf_keys(...)[0]`
 * as `tail_min` to decide which new keys belong in this leaf, and
 * `molt_build_ov` writes a child's separator from it; swap-with-last can put an
 * arbitrary key there, and a separator that is not a lower bound turns a later
 * lookup into a silent false negative rather than a wrong answer. At height 1 the
 * same slot is what `molt_h1_min_swap` maintains for a future promotion, so
 * doing it unconditionally is both correct and one rule instead of two.
 */
template <typename vertex_t, typename edge_t, typename EdgeValueView = molt_dummy_property_view_t>
__device__ void molt_leaf_erase_packed(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                       uint32_t c,
                                       molt_unit_t unit,
                                       uint32_t slot,
                                       EdgeValueView ev = EdgeValueView{})
{
  auto* keys = pool.leaf_keys(c, unit);

  // The live count comes from the keys now, not a mask word: it is the index of
  // the first pad slot, which is exact because this same routine is what keeps
  // the prefix dense (requirements 132, 134).
  auto const live = molt_leaf_live<vertex_t, edge_t>(pool, c, unit);
  auto const last = live - 1;  // dense prefix, so the top live slot is live - 1

  // The value moves with the key, for the same reason molt_leaf_min_to_slot0
  // swaps its own: this path is swap-with-last, so an edge property attached to
  // the key now at `slot` would otherwise still be the erased edge's.
  if (slot != last) {
    keys[slot] = keys[last];
    if (ev.present()) { ev.set(c, unit, slot, ev.get(c, unit, last)); }
  }
  // This store IS the bookkeeping now. It used to be a redundant tidy-up beside
  // the mask update; with the mask gone, padding the vacated slot is the only
  // record that the leaf shrank.
  keys[last] = invalid_vertex_id<vertex_t>::value;

  if (last > 1) { molt_leaf_min_to_slot0<vertex_t, edge_t, EdgeValueView>(pool, c, unit, last, ev); }
}

// ---------------------------------------------------------------------------
// the batch
// ---------------------------------------------------------------------------

/**
 * @brief Delete one vertex's run of keys. One thread owns the vertex.
 *
 * Serial within the run on purpose: two deletes from the same leaf both move its
 * last live key, so they have to be ordered, and the run-length encoding has
 * already given this thread exclusive ownership of every block the vertex owns.
 * No atomics and no latch (requirement 132).
 *
 * @return how many of the run's keys were present and are now gone.
 */
template <typename vertex_t, typename edge_t, typename EdgeValueView = molt_dummy_property_view_t>
__device__ uint32_t molt_delete_run(molt_device_view_t<vertex_t, edge_t> const& view,
                                    molt_descriptor_t* descriptors,
                                    vertex_t v,
                                    vertex_t const* keys,
                                    uint32_t n,
                                    EdgeValueView ev = EdgeValueView{})
{
  auto& desc      = descriptors[v];
  uint32_t erased = 0;

  // NOT OURS IF IT IS HASHED. A partitioned vertex has no index to descend, so
  // this would read separators out of key slots; molt_partition_delete_kernel
  // owns it instead. The two kernels are handed the same source list and each
  // steps over what it does not own, so this guard is what makes the split
  // disjoint rather than merely conventional, and it is why adding their counts
  // cannot double count.
  if (molt_is_partitioned(molt_height(desc.locator))) { return 0u; }

  for (uint32_t i = 0; i < n; ++i) {
    auto const key = keys[i];

    // Inline vertices carry their neighbours in lane 1 and own no block, so the
    // erase is a rewrite of the descriptor rather than of a leaf (items 19-23).
    if (view.is_inline(v)) {
      auto const d  = molt_degree_of(desc);
      auto const k0 = molt_inline_key<vertex_t>(desc.locator, 0);
      auto const k1 = (d == 2) ? molt_inline_key<vertex_t>(desc.locator, 1) : vertex_t{};
      if (k0 == key) {
        desc.locator = (d == 2) ? molt_pack_inline<vertex_t>(k1) : uint64_t{0};
        // Still inline at one key left; at zero it owns nothing and the tag
        // goes with the keys, which is what molt_inline_degree(0) would not do.
        desc.degree = (d == 2) ? molt_inline_degree(d - 1) : uint64_t{0};
        // Erasing the FIRST of two inline keys promotes the second into slot 0,
        // which moves a key and therefore has to move its value. The same rule
        // as swap-with-last below, in the one shape that has no block at all.
        if ((d == 2) && ev.present()) {
          ev.set(molt_inline_block, static_cast<molt_unit_t>(v), 0,
                 ev.get(molt_inline_block, static_cast<molt_unit_t>(v), 1));
        }
        ++erased;
      } else if ((d == 2) && (k1 == key)) {
        desc.locator = molt_pack_inline<vertex_t>(k0);
        desc.degree  = molt_inline_degree(d - 1);
        ++erased;
      }
      continue;
    }

    auto const site = molt_locate_thread<vertex_t, edge_t>(view, v, key);
    if (!site.found) { continue; }

    molt_leaf_erase_packed<vertex_t, edge_t, EdgeValueView>(
      view.pool, site.size_class, site.unit, site.slot, ev);

    // Erase is swap-with-last, so it moves the leaf's last live key over the
    // hole. That keeps the prefix dense (requirement 132) at the cost of any
    // order the leaf's slots were in, which no reader depends on.
    desc.degree = molt_degree_of(desc) - 1;
    ++erased;
  }

  return erased;
}

template <typename vertex_t, typename edge_t, typename EdgeValueView = molt_dummy_property_view_t>
__global__ static void molt_delete_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                          molt_descriptor_t* descriptors,
                                          vertex_t const* sources,
                                          edge_t const* run_off,
                                          vertex_t const* minors,
                                          uint32_t* erased,
                                          uint32_t n_src,
                                          EdgeValueView ev = EdgeValueView{})
{
  auto const s = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  if (s >= n_src) { return; }

  auto const first = run_off[s];
  auto const n     = static_cast<uint32_t>(run_off[s + 1] - first);
  erased[s]        = molt_delete_run<vertex_t, edge_t, EdgeValueView>(
    view, descriptors, sources[s], minors + first, n, ev);
}

/**
 * @brief Delete a batch of edges. Returns how many were present and are now gone.
 *
 * The shape is the insert pipeline's, and for the same two reasons: sorting by
 * major groups a vertex's keys into one run so one thread can own it, and the
 * unique pass means a duplicate in the input cannot decrement a degree twice.
 *
 * A mixed insert/delete batch must run **delete first**, so that insert computes
 * its slack against post-delete counts rather than against counts it is about to
 * invalidate (requirement 132).
 */
/**
 * @brief Erase @p key from one level. A TOMBSTONE: nothing moves.
 *
 * The tree path erases by swap-with-last, which is why delete refused a
 * partitioned graph for so long: the key swapped into the hole belongs to
 * whichever bucket ITS hash names, so moving it puts it where no reader looks.
 * Here the slot is simply returned to the dead marker, and three things make
 * that enough.
 *
 * A HOLE IS AUTOMATICALLY REUSABLE. molt_claim_in_level finds a free slot by
 * looking for that same marker, so the next key hashing here takes it. There is
 * nothing to publish and no free list to maintain.
 *
 * A HOLE MUST NOT LET A LATER PROBE STOP EARLY, which is the one real hazard.
 * The stop rule reads "a bucket with room never displaced anything", and that
 * is true only while a filled slot stays filled. So if the bucket was FULL
 * before the clear it may have pushed keys past itself, and the displacement
 * bit is set to say so; molt_walk_stops and molt_bucket_probe_sectored both
 * honour it and keep walking. Fullness is read from the same 128 B this scan
 * already has, so the rule costs nothing.
 *
 * THE WHOLE BUCKET IS SCANNED rather than the key's own sector. The deleter can
 * afford it — the line is already in registers — and it means the erase does
 * not have to reason about which sector a key was displaced into, so it finds
 * everything a reader could find and a little more.
 */
template <typename vertex_t, typename edge_t>
__device__ inline bool molt_erase_in_level(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                           molt_unit_t base,
                                           molt_unit_t nb,
                                           uint64_t h,
                                           vertex_t key,
                                           bool iceberg,
                                           molt_overflow_view_t ov,
                                           bool sector)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr cls    = geometry::multi_leaf_class;
  auto constexpr slots  = static_cast<uint32_t>(geometry::class_slots(cls));
  auto constexpr stride = static_cast<molt_unit_t>(geometry::class_units(cls));

  // A LAP, matching the reader rather than insert's window: a key the build
  // cascaded may sit further round than four buckets, and an erase that gave up
  // first would leave an edge the graph still answers yes to.
  auto const steps   = molt_walk_steps(nb + 1, nb, iceberg);
  auto const sectors = molt_bucket_sectors<vertex_t, edge_t>(sector);
  auto const width   = slots / sectors;
  auto const first   = molt_sector_of_product<vertex_t, edge_t>(h, sectors);

  auto b = molt_bucket_of_product(h, nb);
  for (molt_unit_t step = 0; step < steps; ++step) {
    auto const unit = base + stride * b;
    auto* keys      = pool.leaf_keys(cls, unit);

    auto const i    = molt_overflow_index<vertex_t, edge_t>(unit);
    auto const disp = ov.covers(i) && (((ov.at(i) >> molt_overflow_displaced) & 1u) != 0u);

    // SECTOR BY SECTOR FROM THE KEY'S OWN, exactly the order and the extent
    // molt_bucket_probe_sectored uses, which is what makes the erase find
    // precisely what a reader finds and cost what a reader costs. Scanning the
    // whole 128 B instead was four times the work per bucket.
    auto s = first;
    for (uint32_t t = 0; t < sectors; ++t) {
      auto* sk  = keys + s * width;
      int at    = -1;
      bool room = false;
      for (uint32_t j = 0; j < width; ++j) {
        auto const k = sk[j];
        if (k == key) {
          at = static_cast<int>(j);
        } else if (k == molt_slot_dead<vertex_t>) {
          room = true;
        }
      }

      if (at >= 0) {
        // MARK ONLY IF THIS SECTOR WAS FULL, which is the precise version of the
        // rule rather than the blanket one. A key is displaced past a sector only
        // if that sector was full, so a hole in a sector that had room cannot
        // hide anything and needs no bit. Marking every bucket a delete touched
        // was correct but self-defeating: it stripped those buckets of their
        // early exit, so each later erase walked further, and the cost per
        // deleted key climbed as the graph emptied.
        if (!room) {
          molt_overflow_mark(ov, i, molt_overflow_displaced);
        }
        molt_cas_slot<vertex_t>(sk + at, key, molt_slot_dead<vertex_t>);
        return true;
      }

      // A sector with room ends the search here, on the same terms the reader
      // ends it: nothing was displaced past a sector that had space, unless the
      // bucket carries the bit saying otherwise.
      if (room && !disp) { return false; }
      s = (s + 1u < sectors) ? (s + 1u) : 0u;
    }

    b = molt_next_bucket(b, nb, h, step, iceberg);
  }
  return false;
}

/**
 * @brief Find @p key's slot without touching anything.
 *
 * The read-only half of the erase, so that a per-edge launch can search in
 * parallel without threads observing each other's holes. Reports the unit and
 * slot it found, and through @p mark whether that key's SECTOR was full, which
 * is the condition under which the hole about to be made could hide a key
 * displaced past it. The caller writes; see molt_partition_clear_kernel.
 *
 * Walks exactly what a reader walks: a lap of each level, sectors from the key's
 * own, stopping where the stop rule lets a probe stop, so it finds precisely
 * what a lookup would find.
 */
template <typename vertex_t, typename edge_t>
__device__ inline bool molt_find_in_level(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                          molt_unit_t base,
                                          molt_unit_t nb,
                                          uint64_t h,
                                          vertex_t key,
                                          bool iceberg,
                                          molt_overflow_view_t const& ov,
                                          bool sector,
                                          molt_unit_t* unit_out,
                                          int32_t* slot_out,
                                          bool* mark_out)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr cls    = geometry::multi_leaf_class;
  auto constexpr slots  = static_cast<uint32_t>(geometry::class_slots(cls));
  auto constexpr stride = static_cast<molt_unit_t>(geometry::class_units(cls));

  auto const steps   = molt_walk_steps(nb + 1, nb, iceberg);
  auto const sectors = molt_bucket_sectors<vertex_t, edge_t>(sector);
  auto const width   = slots / sectors;
  auto const first   = molt_sector_of_product<vertex_t, edge_t>(h, sectors);

  auto b = molt_bucket_of_product(h, nb);
  for (molt_unit_t step = 0; step < steps; ++step) {
    auto const unit = base + stride * b;
    auto const* keys = pool.leaf_keys(cls, unit);

    auto const i    = molt_overflow_index<vertex_t, edge_t>(unit);
    auto const disp = ov.covers(i) && (((ov.at(i) >> molt_overflow_displaced) & 1u) != 0u);

    auto s = first;
    for (uint32_t t = 0; t < sectors; ++t) {
      auto const* sk = keys + s * width;
      int at         = -1;
      bool room      = false;
      for (uint32_t j = 0; j < width; ++j) {
        auto const k = sk[j];
        if (k == key) {
          at = static_cast<int>(j);
        } else if (k == molt_slot_dead<vertex_t>) {
          room = true;
        }
      }

      if (at >= 0) {
        *unit_out = unit;
        *slot_out = static_cast<int32_t>(s * width + static_cast<uint32_t>(at));
        *mark_out = !room;
        return true;
      }
      if (room && !disp) { return false; }
      s = (s + 1u < sectors) ? (s + 1u) : 0u;
    }

    b = molt_next_bucket(b, nb, h, step, iceberg);
  }
  return false;
}

/// molt_find_in_level across every level of @p v, in placement order.
template <typename vertex_t, typename edge_t>
__device__ inline bool molt_partition_find(molt_device_view_t<vertex_t, edge_t> const& view,
                                           molt_descriptor_t const& desc,
                                           uint64_t v,
                                           vertex_t key,
                                           molt_unit_t* unit_out,
                                           int32_t* slot_out,
                                           bool* mark_out)
{
  auto const loc    = desc.locator;
  auto const levels = molt_partition_levels(molt_height(loc));
  auto const nb0 =
    molt_partition_range<vertex_t, edge_t>(loc, molt_degree_of(desc));

  auto const base0 =
    (levels > 1u)
      ? static_cast<molt_unit_t>(
          view.growth.level_at(static_cast<uint64_t>(molt_root(loc)), 0).base)
      : molt_root(loc);

  auto h = molt_key_product<vertex_t>(key);
  if (molt_find_in_level<vertex_t, edge_t>(view.pool,
                                           base0,
                                           nb0,
                                           h,
                                           key,
                                           view.iceberg,
                                           view.ov,
                                           view.sector,
                                           unit_out,
                                           slot_out,
                                           mark_out)) {
    return true;
  }

  for (uint32_t l = 1; l < levels; ++l) {
    h              = molt_next_level_product(h);
    auto const lvl = view.growth.level_at(static_cast<uint64_t>(molt_root(loc)), l);
    if (molt_find_in_level<vertex_t, edge_t>(view.pool,
                                             lvl.base,
                                             lvl.buckets,
                                             h,
                                             key,
                                             view.iceberg,
                                             view.ov,
                                             view.sector,
                                             unit_out,
                                             slot_out,
                                             mark_out)) {
      return true;
    }
  }
  return false;
}

/// Erase @p key from wherever in @p v it is. Level 0 first, then each level
/// above with its own product, which is the order placement used and the order
/// a probe uses.
template <typename vertex_t, typename edge_t>
__device__ inline bool molt_partition_erase(molt_device_view_t<vertex_t, edge_t> const& view,
                                            molt_descriptor_t const& desc,
                                            uint64_t v,
                                            vertex_t key)
{
  auto const loc    = desc.locator;
  auto const levels = molt_partition_levels(molt_height(loc));
  auto const degree = molt_degree_of(desc);
  auto const nb0 =
    molt_partition_range<vertex_t, edge_t>(loc, degree);

  auto const base0 =
    (levels > 1u)
      ? static_cast<molt_unit_t>(
          view.growth.level_at(static_cast<uint64_t>(molt_root(loc)), 0).base)
      : molt_root(loc);

  auto h = molt_key_product<vertex_t>(key);
  if (molt_erase_in_level<vertex_t, edge_t>(
        view.pool, base0, nb0, h, key, view.iceberg, view.ov, view.sector)) {
    return true;
  }

  for (uint32_t l = 1; l < levels; ++l) {
    h              = molt_next_level_product(h);
    auto const lvl = view.growth.level_at(static_cast<uint64_t>(molt_root(loc)), l);
    if (molt_erase_in_level<vertex_t, edge_t>(
          view.pool, lvl.base, lvl.buckets, h, key, view.iceberg, view.ov, view.sector)) {
      return true;
    }
  }
  return false;
}

/**
 * @brief The level-0 home bucket of each (major, minor), as a unit index.
 *
 * The grouping key for the batched erase. A unit belongs to exactly one vertex,
 * so sorting by it groups by vertex as well, and one sort replaces the two the
 * obvious (major, bucket) pair would need. A non-partitioned or absent major
 * gets the sentinel so it sorts to the end and the grouped pass skips it.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_delete_home_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                               molt_descriptor_t const* descriptors,
                                               raft::device_span<vertex_t const> majors,
                                               raft::device_span<vertex_t const> minors,
                                               molt_unit_t* home)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr stride = static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));

  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto i = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; i < majors.size();
       i += step) {
    auto const v    = static_cast<uint64_t>(majors[i]);
    auto const desc = descriptors[v];
    auto const h    = molt_height(desc.locator);

    if (!molt_is_partitioned(h)) {
      home[i] = std::numeric_limits<molt_unit_t>::max();
      continue;
    }

    auto const nb0 =
      molt_partition_range<vertex_t, edge_t>(desc.locator, molt_degree_of(desc));
    auto const p = molt_key_product<vertex_t>(minors[i]);
    home[i]      = molt_root(desc.locator) + stride * molt_bucket_of_product(p, nb0);
  }
}

/**
 * @brief Erase a whole group of keys from the ONE bucket they share.
 *
 * The batched half of delete. Every key in a group has the same level-0 home
 * bucket, so the bucket is read once for the group instead of once per key, and
 * at 80% of rmat s23 a group holds about 22 victims. A probe ends at its first
 * bucket 97.5% of the time, so this settles the large majority of a bulk delete.
 *
 * WHAT IT DELIBERATELY DOES NOT DO. It never walks. A key not in its home bucket
 * is left for the per-key pass, flagged through @p missed, because the walk is
 * where the levels and the stop rule live and duplicating that here would mean
 * two copies of the subtlest code in the structure. So this is an accelerator
 * over a mechanism that is already correct, not a replacement for it.
 *
 * One thread per group, so the bucket has a single writer and the clear needs no
 * compare-and-swap; and the sector fullness test that decides whether to mark
 * displacement is read from the copy this thread already holds.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_delete_grouped_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                  molt_descriptor_t* descriptors,
                                                  molt_unit_t const* home,
                                                  uint32_t const* group_off,
                                                  vertex_t const* majors,
                                                  vertex_t const* minors,
                                                  uint8_t* missed,
                                                  uint32_t* erased,
                                                  uint32_t n_groups)
{
  using geometry       = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr cls   = geometry::multi_leaf_class;
  auto constexpr slots = static_cast<uint32_t>(geometry::class_slots(cls));

  auto const sectors = molt_bucket_sectors<vertex_t, edge_t>(view.sector);
  auto const width   = slots / sectors;

  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto g = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; g < n_groups;
       g += step) {
    auto const first = group_off[g];
    auto const last  = group_off[g + 1];
    auto const unit  = home[first];

    // The sentinel group is every non-partitioned major; the per-key pass owns
    // them, so flag and move on.
    if (unit == std::numeric_limits<molt_unit_t>::max()) {
      for (auto i = first; i < last; ++i) {
        missed[i] = 1;
      }
      continue;
    }

    auto* keys      = view.pool.leaf_keys(cls, unit);
    uint32_t n_gone = 0;

    for (auto i = first; i < last; ++i) {
      auto const key = minors[i];

      int at    = -1;
      bool room = false;
      uint32_t s_at = 0;
      for (uint32_t s = 0; s < sectors && at < 0; ++s) {
        auto const* sk = keys + s * width;
        bool s_room    = false;
        for (uint32_t j = 0; j < width; ++j) {
          auto const k = sk[j];
          if (k == key) {
            at   = static_cast<int>(s * width + j);
            s_at = s;
          } else if (k == molt_slot_dead<vertex_t>) {
            s_room = true;
          }
        }
        if (at >= 0) { room = s_room; }
      }

      if (at < 0) {
        missed[i] = 1;
        continue;
      }

      // Same rule as the per-key erase: a hole in a sector that was FULL can
      // hide a key displaced past it, and only then is the bit needed.
      if (!room) {
        molt_overflow_mark(
          view.ov, molt_overflow_index<vertex_t, edge_t>(unit), molt_overflow_displaced);
      }
      keys[at] = molt_slot_dead<vertex_t>;
      ++n_gone;
    }

    // ONE ATOMIC PER GROUP, not per key. A group is one bucket and a bucket
    // belongs to one vertex, so the only contention is between a vertex's own
    // buckets, of which it has few; the per-key alternative would serialise a
    // hub's whole batch on one word.
    if (n_gone != 0) {
      auto* d = reinterpret_cast<unsigned long long*>(&descriptors[majors[first]].degree);
      atomicAdd(d, ~static_cast<unsigned long long>(n_gone) + 1ull);
    }
    erased[g] = n_gone;
  }
}

/**
 * @brief One thread per EDGE, which is the whole of the fix.
 *
 * The per-source form below gave a thread a vertex's entire run and looped it
 * serially, so on a power-law graph one thread walked the top vertex's millions
 * of victims while the machine idled. Profiled at 80% of rmat s20 that kernel
 * was 265 ms of 640 ms, 41% in a single launch, while the sort pipeline I first
 * blamed came to about 5%. Insert never had the problem because
 * molt_partition_try_kernel has always been per edge, and it costs 7 ms for the
 * same 12.9M keys.
 *
 * The degree cannot be updated here, because a hub's keys are spread over
 * thousands of threads and an atomic per key would serialise them again. Each
 * thread records only whether its own key went, and the caller turns those flags
 * into one count per source with a segmented reduction over the sorted majors.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_partition_locate_kernel(
  molt_device_view_t<vertex_t, edge_t> view,
  molt_descriptor_t const* descriptors,
  raft::device_span<vertex_t const> majors,
  raft::device_span<vertex_t const> minors,
  molt_unit_t* unit_out,
  int32_t* slot_out,
  uint8_t* mark_out,
  uint8_t* removed)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto i = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; i < majors.size();
       i += step) {
    slot_out[i] = -1;
    mark_out[i] = 0;
    removed[i]  = 0;

    auto const v    = static_cast<uint64_t>(majors[i]);
    auto const desc = descriptors[v];
    if (!molt_is_partitioned(molt_height(desc.locator))) { continue; }

    molt_unit_t unit = 0;
    int32_t slot     = -1;
    bool mark        = false;
    if (molt_partition_find<vertex_t, edge_t>(view, desc, v, minors[i], &unit, &slot, &mark)) {
      unit_out[i] = unit;
      slot_out[i] = slot;
      mark_out[i] = mark ? uint8_t{1} : uint8_t{0};
      removed[i]  = 1;
    }
  }
}

/**
 * @brief Apply what the search found. Separate kernel, and that is the point.
 *
 * ONE THREAD PER EDGE RACES IF IT SEARCHES AND MUTATES IN THE SAME PASS. Two
 * threads erasing different keys from one bucket would see each other's fresh
 * holes: the "this sector has room" test would read a hole as space and skip the
 * displacement mark, and the early exit would conclude absent on a key still
 * sitting further along. Measured as 13 failures in the insert test the moment
 * the per-source loop was parallelised.
 *
 * So the search above runs read-only against an unmutated structure, where no
 * thread can observe another, and this pass does nothing but write. The writes
 * cannot conflict either: a key occupies exactly one slot, so every store here
 * has a distinct address, and the displacement bit is an atomic OR.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_partition_clear_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                   size_t n,
                                                   molt_unit_t const* unit_in,
                                                   int32_t const* slot_in,
                                                   uint8_t const* mark_in)
{
  using geometry     = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr cls = geometry::multi_leaf_class;

  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto i = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; i < n; i += step) {
    auto const slot = slot_in[i];
    if (slot < 0) { continue; }

    auto const unit = unit_in[i];
    if (mark_in[i] != 0) {
      molt_overflow_mark(
        view.ov, molt_overflow_index<vertex_t, edge_t>(unit), molt_overflow_displaced);
    }
    view.pool.leaf_keys(cls, unit)[slot] = molt_slot_dead<vertex_t>;
  }
}

/// Lower each source's degree by the count the reduction produced. One thread
/// per DISTINCT source, so no atomic is needed even for a hub.
template <typename vertex_t, typename edge_t>
__global__ static void molt_partition_degree_drop_kernel(molt_descriptor_t* descriptors,
                                                         vertex_t const* sources,
                                                         uint32_t const* counts,
                                                         uint32_t n_src)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto s = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; s < n_src;
       s += step) {
    auto const n = counts[s];
    if (n != 0) {
      molt_add_degree(descriptors[sources[s]], ~static_cast<uint64_t>(n) + 1ull);
    }
  }
}

/// One thread per source, which is what keeps the degree update free of
/// atomics: a source belongs to exactly one thread, so its run is erased and
/// its degree adjusted once. SUPERSEDED for partitioned vertices by
/// molt_partition_delete_edge_kernel; kept because the tree path's runs are
/// bounded by a leaf and do not suffer the imbalance.
template <typename vertex_t, typename edge_t>
__global__ static void molt_partition_delete_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                    molt_descriptor_t* descriptors,
                                                    vertex_t const* sources,
                                                    edge_t const* run_off,
                                                    vertex_t const* minors,
                                                    uint32_t* erased,
                                                    uint32_t n_src)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto s = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; s < n_src;
       s += step) {
    auto const v    = static_cast<uint64_t>(sources[s]);
    auto const desc = descriptors[v];

    if (!molt_is_partitioned(molt_height(desc.locator))) {
      erased[s] = 0;
      continue;
    }

    uint32_t n = 0;
    for (auto i = run_off[s]; i < run_off[s + 1]; ++i) {
      if (molt_partition_erase<vertex_t, edge_t>(view, desc, v, minors[i])) { ++n; }
    }

    // The degree is the live key count and nothing else, so lowering it is what
    // hands the removed capacity back to molt_partition_admits. No level needs
    // to be told it is writable again.
    if (n != 0) { molt_add_degree(descriptors[v], ~static_cast<uint64_t>(n) + 1ull); }
    erased[s] = n;
  }
}

template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          typename EdgeValueView = molt_dummy_property_view_t>
edge_t molt_delete_edges(raft::handle_t const& handle,
                         molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>& graph,
                         raft::device_span<vertex_t const> majors,
                         raft::device_span<vertex_t const> minors_in,
                         EdgeValueView ev = EdgeValueView{})
{
  CUGRAPH_EXPECTS(majors.size() == minors_in.size(),
                  "Invalid input argument: majors.size() != minors.size().");

  // A PARTITIONED GRAPH IS NO LONGER REFUSED. It used to be, because erase is
  // swap-with-last and the key swapped into the hole belongs to whichever bucket
  // ITS hash names, so the swap moved it out of the bucket a reader computes and
  // lost the edge silently. The partitioned path below erases by tombstone
  // instead, so nothing moves; see molt_erase_in_level for why a hole cannot
  // make a later probe stop early.

  if (majors.size() == 0) { return edge_t{0}; }

  // THE DISPLACEMENT RECORD HAS TO EXIST BEFORE THE FIRST TOMBSTONE, and it is
  // the one thing delete cannot do without. A hole is safe only because the
  // bucket it was punched in carries a bit saying it displaced something, and
  // molt_overflow_mark writes nothing when no word covers the bucket, so a
  // delete into a graph that insert never grew would silently drop the record
  // and let a later probe stop at the hole. Insert allocates these lazily at its
  // first spill (see molt_insert_partitioned); a graph straight from the build
  // has none, which is exactly the case 20a in molt_insert_test.cu exercises.
  //
  // Sized the same way insert sizes it: one word per bucket of the multi-leaf
  // class, which is 2 B per 128 B, and zero-filled because a zero word means
  // "nothing displaced, nothing named".
  if (graph.has_partitioned()) {
    using geometry        = molt_geometry_t<vertex_t, edge_t>;
    auto constexpr stride = static_cast<size_t>(geometry::class_units(geometry::multi_leaf_class));
    auto const want =
      static_cast<size_t>(graph.pool().layout().units[geometry::multi_leaf_class]) / stride + 1;
    auto& w = graph.overflow_words();
    if (w.size() < want) {
      auto const was = w.size();
      w.resize(want, handle.get_stream());
      thrust::fill(handle.get_thrust_policy(), w.begin() + was, w.end(), uint16_t{0});
    }
  }

  auto const n = majors.size();
  rmm::device_uvector<vertex_t> src(n, handle.get_stream());
  rmm::device_uvector<vertex_t> dst(n, handle.get_stream());
  thrust::copy(handle.get_thrust_policy(), majors.begin(), majors.end(), src.begin());
  thrust::copy(handle.get_thrust_policy(), minors_in.begin(), minors_in.end(), dst.begin());

  auto zip = thrust::make_zip_iterator(src.begin(), dst.begin());
  thrust::sort(handle.get_thrust_policy(), zip, zip + static_cast<ptrdiff_t>(n));
  auto const uniq_end = thrust::unique(handle.get_thrust_policy(), zip, zip + static_cast<ptrdiff_t>(n));
  auto n_uniq         = static_cast<size_t>(thrust::distance(zip, uniq_end));

  // THE GROUPED PASS, when --batch_delete is on. It clears every key that sits
  // in its own level-0 home bucket, reading that bucket once for the whole
  // group, and hands whatever it could not settle to the per-key pass below by
  // shrinking (src, dst) to just those. So what follows is unchanged code
  // running on a smaller list, which is why turning the flag on cannot change
  // the answer — only how much of the work the cheap pass absorbs.
  edge_t grouped_removed = 0;
  if (graph.has_batch_delete() && graph.has_partitioned() && n_uniq > 0) {
    auto const stream = handle.get_stream();
    auto const policy = handle.get_thrust_policy();
    auto const view0  = graph.view().device_view();

    rmm::device_uvector<molt_unit_t> home(n_uniq, stream);
    {
      auto const grid = raft::grid_1d_thread_t(
        n_uniq, molt_delete_block_size, handle.get_device_properties().maxGridSize[0]);
      molt_delete_home_kernel<vertex_t, edge_t>
        <<<grid.num_blocks, grid.block_size, 0, stream>>>(
          view0,
          graph.descriptors().data(),
          raft::device_span<vertex_t const>(src.data(), n_uniq),
          raft::device_span<vertex_t const>(dst.data(), n_uniq),
          home.data());
    }

    // Sort by the home unit, which groups by vertex too since a unit belongs to
    // one vertex. src and dst ride along so a group can name its own vertex.
    auto pay = thrust::make_zip_iterator(src.begin(), dst.begin());
    thrust::sort_by_key(policy, home.begin(), home.end(), pay);

    rmm::device_uvector<molt_unit_t> g_unit(n_uniq, stream);
    rmm::device_uvector<uint32_t> g_len(n_uniq, stream);
    auto const g_end = thrust::reduce_by_key(policy,
                                             home.begin(),
                                             home.end(),
                                             thrust::make_constant_iterator(uint32_t{1}),
                                             g_unit.begin(),
                                             g_len.begin());
    auto const n_groups = static_cast<size_t>(thrust::distance(g_unit.begin(), g_end.first));

    rmm::device_uvector<uint32_t> g_off(n_groups + 1, stream);
    g_off.set_element_to_zero_async(0, stream);
    thrust::inclusive_scan(policy, g_len.begin(), g_len.begin() + n_groups, g_off.begin() + 1);

    rmm::device_uvector<uint8_t> missed(n_uniq, stream);
    thrust::fill(policy, missed.begin(), missed.end(), uint8_t{0});
    rmm::device_uvector<uint32_t> g_erased(n_groups, stream);
    thrust::fill(policy, g_erased.begin(), g_erased.end(), uint32_t{0});

    {
      auto const grid = raft::grid_1d_thread_t(
        n_groups, molt_delete_block_size, handle.get_device_properties().maxGridSize[0]);
      molt_delete_grouped_kernel<vertex_t, edge_t>
        <<<grid.num_blocks, grid.block_size, 0, stream>>>(
          view0,
          graph.descriptors().data(),
          home.data(),
          g_off.data(),
          src.data(),
          dst.data(),
          missed.data(),
          g_erased.data(),
          static_cast<uint32_t>(n_groups));
    }

    grouped_removed = static_cast<edge_t>(
      thrust::reduce(policy, g_erased.begin(), g_erased.end(), uint64_t{0}));

    // Keep only what the grouped pass could not settle, and re-sort it by major
    // so the per-key pass below sees the run-per-vertex layout it expects.
    rmm::device_uvector<vertex_t> rs(n_uniq, stream);
    rmm::device_uvector<vertex_t> rd(n_uniq, stream);
    auto const keep_end = thrust::copy_if(policy,
                                          thrust::make_zip_iterator(src.begin(), dst.begin()),
                                          thrust::make_zip_iterator(src.begin(), dst.begin()) +
                                            static_cast<ptrdiff_t>(n_uniq),
                                          missed.begin(),
                                          thrust::make_zip_iterator(rs.begin(), rd.begin()),
                                          [] __device__(uint8_t f) { return f != 0; });
    auto const n_left =
      static_cast<size_t>(thrust::distance(thrust::make_zip_iterator(rs.begin(), rd.begin()), keep_end));

    thrust::copy(policy, rs.begin(), rs.begin() + static_cast<ptrdiff_t>(n_left), src.begin());
    thrust::copy(policy, rd.begin(), rd.begin() + static_cast<ptrdiff_t>(n_left), dst.begin());
    n_uniq = n_left;

    if (n_uniq > 0) {
      auto z = thrust::make_zip_iterator(src.begin(), dst.begin());
      thrust::sort(policy, z, z + static_cast<ptrdiff_t>(n_uniq));
    }
  }

  if (n_uniq == 0) {
    graph.add_number_of_edges(-grouped_removed);
    return grouped_removed;
  }

  rmm::device_uvector<vertex_t> sources(n_uniq, handle.get_stream());
  rmm::device_uvector<edge_t> run_off(n_uniq + 1, handle.get_stream());
  auto const run_end = thrust::reduce_by_key(handle.get_thrust_policy(),
                                             src.begin(),
                                             src.begin() + static_cast<ptrdiff_t>(n_uniq),
                                             thrust::make_constant_iterator(edge_t{1}),
                                             sources.begin(),
                                             run_off.begin() + 1);
  auto const n_src = static_cast<size_t>(thrust::distance(sources.begin(), run_end.first));
  run_off.set_element_to_zero_async(0, handle.get_stream());
  thrust::inclusive_scan(handle.get_thrust_policy(),
                         run_off.begin() + 1,
                         run_off.begin() + 1 + static_cast<ptrdiff_t>(n_src),
                         run_off.begin() + 1);

  rmm::device_uvector<uint32_t> erased(n_src, handle.get_stream());

  auto const view = graph.view().device_view();
  auto const grid = raft::grid_1d_thread_t(
    n_src, molt_delete_block_size, handle.get_device_properties().maxGridSize[0]);

  // BOTH KERNELS RUN ON A MIXED GRAPH, and sending the whole batch to one of
  // them is wrong in a way that only a mixed graph exposes: a partitioned vertex
  // has no index for the tree erase to walk, and an indexed one has no levels
  // for the hashed erase to probe, so each kernel skips what it does not own.
  // Dispatching everything to the partitioned kernel left every low-degree
  // source untouched, which on rmat is most of them — measured as a delete that
  // removed 894 of 955 keys. Insert splits its batch for the same reason.
  //
  // Each kernel is given the whole source list and steps over the sources it
  // does not own, which costs one descriptor read per skipped source and avoids
  // building two lists and two run-offset arrays.
  if (graph.has_partitioned()) {
    // PER EDGE, then one count per source. `src` is already sorted and unique,
    // so the reduction below is a segmented sum over contiguous runs and lands
    // exactly one value per distinct source, in the same order as `sources`.
    auto const stream = handle.get_stream();
    auto const policy = handle.get_thrust_policy();

    rmm::device_uvector<uint8_t> removed(n_uniq, stream);
    {
      rmm::device_uvector<molt_unit_t> at_unit(n_uniq, stream);
      rmm::device_uvector<int32_t> at_slot(n_uniq, stream);
      rmm::device_uvector<uint8_t> at_mark(n_uniq, stream);

      auto const egrid = raft::grid_1d_thread_t(
        n_uniq, molt_delete_block_size, handle.get_device_properties().maxGridSize[0]);

      // Search, then write. Two launches rather than one, because a thread that
      // both searches and mutates can see another thread's hole.
      molt_partition_locate_kernel<vertex_t, edge_t>
        <<<egrid.num_blocks, egrid.block_size, 0, stream>>>(
          view,
          graph.descriptors().data(),
          raft::device_span<vertex_t const>(src.data(), n_uniq),
          raft::device_span<vertex_t const>(dst.data(), n_uniq),
          at_unit.data(),
          at_slot.data(),
          at_mark.data(),
          removed.data());

      molt_partition_clear_kernel<vertex_t, edge_t>
        <<<egrid.num_blocks, egrid.block_size, 0, stream>>>(
          view, n_uniq, at_unit.data(), at_slot.data(), at_mark.data());
    }

    rmm::device_uvector<vertex_t> hit_src(n_src, stream);
    thrust::reduce_by_key(policy,
                          src.begin(),
                          src.begin() + static_cast<ptrdiff_t>(n_uniq),
                          thrust::make_transform_iterator(
                            removed.begin(), [] __device__(uint8_t f) -> uint32_t { return f; }),
                          hit_src.begin(),
                          erased.begin());

    molt_partition_degree_drop_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        graph.descriptors().data(),
        hit_src.data(),
        erased.data(),
        static_cast<uint32_t>(n_src));

    rmm::device_uvector<uint32_t> erased_tree(n_src, handle.get_stream());
    molt_delete_kernel<vertex_t, edge_t, EdgeValueView>
      <<<grid.num_blocks, grid.block_size, 0, handle.get_stream()>>>(
        view,
        graph.descriptors().data(),
        sources.data(),
        run_off.data(),
        dst.data(),
        erased_tree.data(),
        static_cast<uint32_t>(n_src),
        ev);

    // A source is owned by exactly one of the two, so the counts never overlap
    // and adding them is the total rather than a double count.
    thrust::transform(handle.get_thrust_policy(),
                      erased.begin(),
                      erased.end(),
                      erased_tree.begin(),
                      erased.begin(),
                      thrust::plus<uint32_t>{});
  } else {
    molt_delete_kernel<vertex_t, edge_t, EdgeValueView>
      <<<grid.num_blocks, grid.block_size, 0, handle.get_stream()>>>(
        view,
        graph.descriptors().data(),
        sources.data(),
        run_off.data(),
        dst.data(),
        erased.data(),
        static_cast<uint32_t>(n_src),
        ev);
  }

  auto const total = grouped_removed + static_cast<edge_t>(thrust::reduce(
    handle.get_thrust_policy(), erased.begin(), erased.end(), uint64_t{0}));

  graph.add_number_of_edges(-total);
  return total;
}

}  // namespace detail
}  // namespace cugraph
