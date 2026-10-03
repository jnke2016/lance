/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Tombstone reclaim, and THE ONE PLACE IN THE STRUCTURE THAT MOVES A KEY. Delete
 * erases by tombstone so that nothing is ever displaced behind a reader's back
 * (molt_erase_in_level), which is what makes it correct and fast, and which
 * leaves a vertex that lost most of its edges still owning every bucket it grew.
 * At 80% deleted that is five levels of mostly dead slots: memory the vertex will
 * never use and a level count every lookup still pays. This returns it.
 *
 * CALLED, NEVER TRIGGERED. It is a maintenance pass the caller asks for, which
 * is the only reason it may move anything at all — the no-displacement rule holds
 * everywhere a query or a mutation can observe it.
 *
 * WHAT IT IS NOT is a compaction. Compaction slides survivors down inside a row
 * and works because a CSR row is addressed by offset; a MOLT bucket is addressed
 * by hash, so sliding a key inside its bucket frees nothing and sliding it into
 * another bucket makes it unfindable. So this re-places rather than compacts, and
 * it re-places as little as it can:
 *
 *  - LEVEL 0 IS REUSED AS IT STANDS, same base and same bucket count. The range
 *    is what addresses the keys, so keeping it means every level-0 survivor stays
 *    in the exact slot it already occupies. Not one of them is read or written.
 *  - THE UPPER LEVELS ARE THE PRIZE. molt_level_buckets floors each level at
 *    twice the one below, so a five-level vertex owns at least 31*nb0 buckets and
 *    level 0 is 3.2% of them. Releasing levels 1 and up is therefore 96.8% of the
 *    footprint, and level 0's own bytes are not worth an allocation to shrink.
 *  - THE SURVIVORS ABOVE LEVEL 0 MOVE DOWN into level 0's slack, and only the
 *    remainder that does not fit gets a level of its own.
 *
 * So the vertex ends at one level, or two when its survivors still outrun level
 * 0's capacity, and never more: one level sized from a degree holds that degree
 * by the same counting argument the build uses.
 *
 * THE SCAN IS THE COST AND IT IS FIXED. Finding the survivors means reading every
 * bucket of every level whatever the plan, so the read traffic is the same for
 * every variant of this and the only thing a design can change is how many keys
 * it writes. This writes the fewest that exist: the upper survivors, once.
 */
#pragma once

#include "structure/detail/molt_build.cuh"  // molt_claim_in_level
// molt_partition_pad_kernel and molt_advance_bump_kernel: a reclaimed level is
// reserved and zeroed exactly the way a grown one is, so it reuses both rather
// than restating them.
#include "structure/detail/molt_insert_partition.cuh"
#include "structure/detail/molt_probe.cuh"

#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_property.hpp>

#include <raft/core/device_span.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/distance.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/unique.h>

#include <vector>

namespace cugraph {
namespace detail {

auto constexpr molt_reclaim_block_size = 256;

/**
 * @brief Buckets a reclaimed level gets, which is the growth rule WITHOUT the floor.
 *
 * molt_level_buckets takes `max(demand, 2 * prev)`, and the floor is there to keep
 * the level count logarithmic when a vertex grows blind: a level that doubles
 * capacity doubles the batch size that fits before the next spill. A reclaim is
 * not blind. It knows the exact remainder, so the floor would hand a hub twice
 * `nb0` buckets to hold a handful of keys and give back much of what the pass
 * came to reclaim.
 *
 * THE SLACK MULTIPLIER STAYS. Sizing at the bare remainder is the smallest level
 * that still leaves every bucket non-full, so the reader's stop rule survives,
 * but it drives molt_partition_admits to zero and the next insert on the vertex
 * spills immediately. In a dynamic workload that is the wrong trade for twice a
 * remainder, and keeping the same slack growth uses means a reclaimed vertex is
 * indistinguishable from a grown one.
 */
template <typename vertex_t, typename edge_t>
__host__ __device__ inline molt_unit_t molt_reclaim_buckets(uint64_t remainder, bool iceberg)
{
  return molt_partition_buckets<vertex_t, edge_t>(remainder * molt_level_slack(iceberg));
}

/// Live slots of one bucket, warp-wide: one lane per slot, one ballot.
template <typename vertex_t, typename edge_t>
__device__ __forceinline__ uint32_t molt_reclaim_live_mask(
  molt_pool_view_t<vertex_t, edge_t> const& pool, molt_unit_t unit, uint32_t lane)
{
  using geometry   = molt_geometry_t<vertex_t, edge_t>;
  auto const slots = static_cast<uint32_t>(geometry::max_slots);

  auto const mine = (lane < slots) ? pool.leaf_keys(geometry::multi_leaf_class, unit)[lane]
                                   : molt_slot_dead<vertex_t>;
  return __ballot_sync(raft::warp_full_mask(), (lane < slots) && molt_slot_live<vertex_t>(mine));
}

/**
 * @brief Count level 0's live slots, one warp per level-0 bucket.
 *
 * THE CHEAP HALF OF THE PLAN, and the reason no counting pass over the upper
 * levels is needed. What the move below has to know is how many keys level 0 can
 * still take, which is `load * nb0` minus what it already holds — and level 0 is
 * 3.2% of a five-level vertex's buckets, so reading it is nearly free. With that
 * count the remainder closes in the caller:
 *
 *     fit = load * nb0 - live0            room level 0 has for newcomers
 *     r   = max(0, degree - live0 - fit)  survivors that will not fit
 *
 * which collapses to `max(0, degree - load * nb0)` in the ordinary case. So the
 * new level is sized before a single upper bucket is read, and the move is one
 * pass rather than two over the 96.8% that costs anything.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_reclaim_count_kernel(molt_pool_view_t<vertex_t, edge_t> pool,
                                                 raft::device_span<uint32_t const> owner,
                                                 raft::device_span<uint32_t const> bucket_off,
                                                 raft::device_span<molt_unit_t const> base0,
                                                 uint32_t* live0)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr stride = static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));

  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = static_cast<uint32_t>(tid % raft::warp_size());
  auto const step = static_cast<size_t>(gridDim.x) * (blockDim.x / raft::warp_size());

  for (auto idx = tid / raft::warp_size(); idx < owner.size(); idx += step) {
    auto const s    = owner[idx];
    auto const rank = static_cast<molt_unit_t>(idx - bucket_off[s]);
    auto const mask = molt_reclaim_live_mask<vertex_t, edge_t>(pool, base0[s] + stride * rank, lane);

    // ONE ATOMIC PER BUCKET, not per live slot. A vertex owns few level-0
    // buckets, so the only contention is a hub against itself, and it is the
    // same aggregation molt_emit_leaf_run uses.
    if (lane == 0) { atomicAdd(live0 + s, static_cast<uint32_t>(__popc(mask))); }
  }
}

/**
 * @brief Move every survivor above level 0 down, one warp per upper bucket.
 *
 * ONE PASS, READ ONCE, WRITE ONCE. The warp reads its bucket's 128 B with one
 * lane per slot, ballots which slots are live, and every live lane claims its key
 * into level 0 or into the new level. No harvest buffer exists: a key goes from
 * the slot it is being evicted from straight into the slot it will live in, so
 * the pass costs the scan plus one write per surviving key.
 *
 * THE RANK IS WHAT ENFORCES THE BUDGET. Level 0 may take `load` keys per bucket
 * it owns and not one more, because a bucket packed past that has no non-full
 * sector and the reader's stop rule stops concluding — the same failure
 * molt_partition_admits returning unlimited produced, measured at 5.32 buckets
 * per level against 1.00. So the warp takes one atomic for its whole live cohort,
 * turns it into a rank per key, and a key admits to level 0 only while its rank
 * is inside `room`. Everything past that goes up.
 *
 * BOTH CLAIMS ARE PROOFS, not attempts, on the counting argument the build uses.
 * Level 0 receives at most `room` keys and ends at `load * nb0` of `slots * nb0`
 * slots; the new level was sized from the exact remainder. A full lap over a run
 * with strictly more free slots than keys cannot fail, so the window is the run.
 *
 * THE WORD IS REWRITTEN, NOT INHERITED. A key that lands in the new level has to
 * name level 1 in its level-0 home word or a reader consulting the word skips the
 * only level holding it. The retired bucket's own word is cleared in the same
 * breath, so a later level taking that range over the free list does not inherit
 * a displacement bit that would cost it its early exit forever.
 */
template <typename vertex_t, typename edge_t, typename EdgeValueView>
__global__ static void molt_reclaim_move_kernel(molt_pool_view_t<vertex_t, edge_t> pool,
                                                molt_growth_view_t growth,
                                                molt_descriptor_t const* descriptors,
                                                raft::device_span<vertex_t const> sel,
                                                raft::device_span<uint32_t const> owner,
                                                raft::device_span<uint32_t const> bucket_off,
                                                raft::device_span<uint32_t const> old_levels,
                                                raft::device_span<molt_unit_t const> base0,
                                                raft::device_span<molt_unit_t const> nb0,
                                                raft::device_span<molt_unit_t const> new_base,
                                                raft::device_span<molt_unit_t const> new_nb,
                                                raft::device_span<uint32_t const> room,
                                                uint32_t* moved,
                                                uint32_t* escaped,
                                                bool iceberg,
                                                bool sector,
                                                molt_overflow_view_t ov,
                                                EdgeValueView edge_value)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr cls    = geometry::multi_leaf_class;
  auto constexpr stride = static_cast<molt_unit_t>(geometry::class_units(cls));

  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = static_cast<uint32_t>(tid % raft::warp_size());
  auto const step = static_cast<size_t>(gridDim.x) * (blockDim.x / raft::warp_size());

  for (auto idx = tid / raft::warp_size(); idx < owner.size(); idx += step) {
    auto const s = owner[idx];
    auto rank    = static_cast<molt_unit_t>(idx - bucket_off[s]);

    // Which level this work item's bucket belongs to. The level count is at most
    // molt_max_levels and this runs once per bucket rather than once per key, so
    // walking the row beats materialising a level id per bucket.
    auto const r      = static_cast<uint64_t>(molt_root(descriptors[sel[s]].locator));
    auto const levels = old_levels[s];
    molt_level_t lvl{};
    for (uint32_t l = 1; l < levels; ++l) {
      lvl = growth.level_at(r, l);
      if (rank < lvl.buckets) { break; }
      rank -= lvl.buckets;
    }

    auto const unit  = lvl.base + stride * rank;
    auto const mask  = molt_reclaim_live_mask<vertex_t, edge_t>(pool, unit, lane);
    auto const live  = static_cast<uint32_t>(__popc(mask));
    auto const below = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));

    uint32_t first = 0;
    if (lane == 0) { first = (live != 0) ? atomicAdd(moved + s, live) : 0u; }
    first = __shfl_sync(raft::warp_full_mask(), first, 0);

    // The word for a bucket about to be retired, cleared with an atomicAnd
    // because molt_overflow_mark arbitrates a PAIR of words with one 32-bit
    // atomicOr and a plain store here would clobber the neighbour's bits.
    if ((lane == 0) && ov.present()) {
      auto const w = molt_overflow_index<vertex_t, edge_t>(unit);
      if (ov.covers(w)) {
        atomicAnd(reinterpret_cast<unsigned int*>(ov.words + (w & ~uint64_t{1})),
                  (w & uint64_t{1}) ? 0x0000ffffu : 0xffff0000u);
      }
    }

    if (((mask >> lane) & 1u) == 0u) { continue; }

    auto const key = pool.leaf_keys(cls, unit)[lane];
    auto const h0  = molt_key_product<vertex_t>(key);

    // THE VALUE TRAVELS WITH THE KEY, and this is the only place in the
    // structure where it has to. An edge property lives at the key's own
    // (unit, slot), so relocating a key without its value would silently
    // re-pair every moved edge with a stranger's weight. Read before the claim,
    // because the claim may write into the very bucket being drained.
    auto const val = edge_value.present() ? edge_value.get(cls, unit, lane)
                                          : decltype(edge_value.get(cls, unit, lane)){};

    molt_unit_t to_unit = 0;
    uint32_t to_slot    = 0;

    if (first + below < room[s]) {
      if (!molt_claim_in_level<vertex_t, edge_t>(
            pool, base0[s], nb0[s], h0, key, nb0[s] + 1, iceberg, ov, sector, &to_unit,
            &to_slot)) {
        atomicAdd(escaped, 1u);
      } else if (edge_value.present()) {
        edge_value.set(cls, to_unit, to_slot, val);
      }
      continue;
    }

    auto const h1 = molt_next_level_product(h0);
    if (!molt_claim_in_level<vertex_t, edge_t>(
          pool, new_base[s], new_nb[s], h1, key, new_nb[s] + 1, iceberg, ov, sector, &to_unit,
          &to_slot)) {
      atomicAdd(escaped, 1u);
      continue;
    }
    if (edge_value.present()) { edge_value.set(cls, to_unit, to_slot, val); }
    molt_overflow_mark(ov, molt_overflow_home_index<vertex_t, edge_t>(base0[s], nb0[s], h0), 1u);
  }
}

/**
 * @brief Publish the reclaimed shape: rewrite the row, then lower the level count.
 *
 * THE MIRROR OF molt_partition_publish_kernel AND THE SAME ORDER, for the same
 * reason. The level count is what makes a reader look at the row at all, so the
 * row is written first and the count moves last behind a fence. Reversing it
 * would let a reader see one level while slot 0 still described something else.
 *
 * Slot 0 is left exactly as it is, which is the whole of "level 0 is reused as it
 * stands": the base and the bucket count that address every survivor already in
 * it are the ones staying. The row itself is KEPT even when the vertex falls back
 * to one level, because `nb0` no longer follows from the degree and
 * molt_partition_range reads it from here; dropping it would recompute a smaller
 * range and re-address the keys the reclaim just proved were fine, which is the
 * trap delete already fell into (molt_insert_test.cu case 20a).
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_reclaim_publish_kernel(molt_descriptor_t* descriptors,
                                                   molt_level_t* growth_rows,
                                                   uint32_t stride,
                                                   raft::device_span<vertex_t const> sel,
                                                   raft::device_span<molt_unit_t const> new_base,
                                                   raft::device_span<molt_unit_t const> new_nb)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto s = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; s < sel.size();
       s += step) {
    auto const v   = static_cast<uint64_t>(sel[s]);
    auto& desc     = descriptors[v];
    auto const loc = desc.locator;
    auto const head = static_cast<uint64_t>(molt_root(loc));
    auto const row  = head * stride;

    auto const levels = (new_nb[s] != 0) ? 2u : 1u;
    if (levels == 2u) {
      growth_rows[row + 1] = molt_level_t{static_cast<uint32_t>(new_base[s]),
                                          static_cast<uint32_t>(new_nb[s])};
    } else {
      growth_rows[row + 1] = molt_level_t{};
    }

    // Everything the vertex used to name, including the continuation in the last
    // slot. A reader never looks past its level count, so this is hygiene rather
    // than correctness, but a dangling continuation is the kind of thing that
    // reads as a bug forever afterwards.
    for (uint32_t i = 2; i < molt_row_slots; ++i) {
      growth_rows[row + i] = molt_level_t{};
    }

    __threadfence();
      // nb0 CARRIED THROUGH. A repack that drops it resets level 0's bucket
      // count to zero and every partitioned address is then recomputed from a
      // degree that has moved; see molt_partition_range.
    // BACK TO A BASE UNIT WHEN THE ROW GOES AWAY. `root` names the row only
    // while the vertex has more than one level; collapsed to one it names
    // level 0's block again, which is what slot 0 of the row it is giving up
    // has been holding all along.
    auto const new_root = (levels == 1u)
                            ? static_cast<molt_unit_t>(growth_rows[row].base)
                            : static_cast<molt_unit_t>(head);
    desc.locator        = molt_pack_locator(new_root,
                                     molt_partitioned_height_for(levels),
                                     molt_size_class(loc),
                                     molt_nb0_of(loc));
  }
}

template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          typename EdgeValueView>
molt_unit_t molt_reclaim_small(raft::handle_t const& handle,
                               molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>& graph,
                               raft::device_span<vertex_t const> vertices,
                               EdgeValueView edge_value);

/**
 * @brief Shrink a SINGLE-LEAF vertex that delete emptied out, one thread each.
 *
 * THE OTHER HALF OF RECLAIM, and it is about a different shape entirely. The
 * level collapse above frees the upper levels of a partitioned hub; this frees
 * what a small vertex over-owns after erases, which on a real graph is the long
 * tail rather than the head. Three demotions, in order of how much they win:
 *
 *  - DEGREE 0. The block goes back and nothing moves. A vertex that lost every
 *    edge kept its block forever before this.
 *  - DEGREE 1 OR 2. The keys go into the descriptor and the block goes back, so
 *    the vertex costs no memory traffic at all to read afterwards, not merely
 *    less. This is the best of the three and the reason the whole pass is worth
 *    running on the tail.
 *  - A SMALLER CLASS FITS. A vertex that fell from 30 edges to 5 holds 128 B
 *    where 32 B would do, so the keys move down a class and 96 B goes back.
 *
 * GATED ON inline_low_degree, all three, and not because the first and third
 * need it: the footprint comparison in the paper is run with the flag both ways,
 * so the with-inline column must be the only one whose shapes can change. Off,
 * this pass does nothing and the numbers stay the ones the build produced.
 *
 * Moving keys is allowed here for the same reason it is allowed above: reclaim
 * is called, never triggered. @p ev carries an edge property so a value follows
 * its key, which for the inline demotion means crossing from a pool slot into
 * the property's inline side.
 */
template <typename vertex_t, typename edge_t, typename EdgeValueView>
__global__ static void molt_reclaim_small_kernel(molt_pool_view_t<vertex_t, edge_t> pool,
                                                 molt_descriptor_t* descriptors,
                                                 raft::device_span<vertex_t const> sel,
                                                 raft::device_span<uint8_t const> action,
                                                 raft::device_span<molt_unit_t const> to_unit,
                                                 raft::device_span<uint8_t const> to_class,
                                                 EdgeValueView ev)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto i = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; i < sel.size();
       i += step) {
    auto const act = action[i];
    if (act == 0u) { continue; }

    auto const v   = static_cast<uint64_t>(sel[i]);
    auto& desc     = descriptors[v];
    auto const loc = desc.locator;
    auto const cls = molt_size_class(loc);
    auto const old = molt_root(loc);

    // The live keys, and their values, read before anything is published. A
    // single leaf holds at most geometry::max_slots of them.
    vertex_t keys[geometry::max_slots];
    typename EdgeValueView::value_type vals[geometry::max_slots];
    uint32_t n = 0;
    {
      auto const slots = static_cast<uint32_t>(geometry::class_slots(cls));
      auto const* src  = pool.leaf_keys(cls, old);
      for (uint32_t s = 0; s < slots; ++s) {
        if (!molt_slot_live<vertex_t>(src[s])) { continue; }
        keys[n] = src[s];
        if (ev.present()) { vals[n] = ev.get(cls, old, s); }
        ++n;
      }
    }

    if (act == 1u) {  // empty: the block goes back and the vertex owns nothing
      __threadfence();
      desc.locator = uint64_t{0};
      // Owns neither a block nor keys, so it is not inline either.
      molt_clear_inline(desc);
      continue;
    }

    if (act == 2u) {  // inline: the keys move into the descriptor
      if (ev.present()) {
        for (uint32_t s = 0; s < n; ++s) {
          ev.set(molt_inline_block, static_cast<molt_unit_t>(v), s, vals[s]);
        }
      }
      __threadfence();
      // Exactly the two forms molt_delete_run leaves behind, so an inline vertex
      // this pass creates is indistinguishable from one the build created. That
      // includes lane 0's tag: this is the ONE place a vertex crosses from
      // owning a block to living in lane 1, so it is the one place the tag is
      // set on a descriptor that did not already carry it.
      desc.locator = (n > 1) ? molt_pack_inline<vertex_t>(keys[0], keys[1])
                             : molt_pack_inline<vertex_t>(keys[0]);
      desc.degree  = molt_inline_degree(static_cast<uint64_t>(n));
      continue;
    }

    // act == 3: a smaller class. Fill the new block, pad the rest, then publish.
    auto const nc    = static_cast<uint32_t>(to_class[i]);
    auto const nu    = to_unit[i];
    auto const nslot = static_cast<uint32_t>(geometry::class_slots(nc));
    auto* dst        = pool.leaf_keys(nc, nu);
    for (uint32_t s = 0; s < nslot; ++s) {
      dst[s] = (s < n) ? keys[s] : molt_slot_dead<vertex_t>;
      if (ev.present() && (s < n)) { ev.set(nc, nu, s, vals[s]); }
    }
    __threadfence();
    desc.locator = molt_pack_locator(nu, 1u, nc);
  }
}

/**
 * @brief Give back the buckets deletes left behind, and return the units released.
 *
 * @p vertices are the candidates, ordinarily the majors a delete batch touched.
 * Duplicates are fine. A vertex is skipped unless it is partitioned, has more
 * than one level, and would actually end up owning fewer buckets — so calling
 * this on a graph nothing was deleted from costs the selection pass and nothing
 * else.
 *
 * The return value is UNITS, 32 B each, of pool capacity handed to the free list.
 * It is capacity rather than a smaller allocation: chunks are never unmapped, so
 * what this buys is that the next level comes out of the retired range instead of
 * pushing the high-water mark up again (molt_pool_t::retire_units).
 */
template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          typename EdgeValueView = molt_dummy_property_view_t>
molt_unit_t molt_reclaim_edges(raft::handle_t const& handle,
                               molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>& graph,
                               raft::device_span<vertex_t const> vertices,
                               EdgeValueView edge_value = EdgeValueView{})
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr cls    = static_cast<uint32_t>(geometry::multi_leaf_class);
  auto constexpr units  = static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));

  if (!graph.has_partitioned() || (vertices.size() == 0)) { return molt_unit_t{0}; }

  auto const stream  = handle.get_stream();
  auto const policy  = handle.get_thrust_policy();
  auto const iceberg = graph.has_iceberg();
  auto const sector  = graph.has_sector();

  // A vertex with one level has no row, and the reclaim reads the row to find
  // the levels it is releasing, so an untouched graph stops here.
  if (graph.growth_rows().size() == 0) { return molt_unit_t{0}; }

  // 1. Select, in one predicate over the VERTEX SPACE rather than over the
  //    candidate list. The candidates are ordinarily the majors of a delete
  //    batch, so the list is as long as the batch is: 104.9M entries at 80% of
  //    rmat s23, and deduplicating it by sorting cost two buffers of 400 MiB to
  //    reclaim 428 MiB, which is a pass that nearly pays for itself in peak
  //    memory. A byte per vertex is bounded by V instead, 8.4 MiB at the same
  //    scale, and it drops the sort entirely.
  //
  //    Selection is FUSED INTO THE SAME PASS because the waste test needs no
  //    scan: the degree is in the descriptor and the bucket counts are in the
  //    row, so "would this vertex end up owning fewer buckets" is closed form.
  //    See molt_reclaim_buckets for why `want` omits the doubling floor.
  auto const n_verts = graph.descriptors().size();
  rmm::device_uvector<vertex_t> sel(0, stream);
  size_t n_sel = 0;
  {
    rmm::device_uvector<uint8_t> touched(n_verts, stream);
    thrust::fill(policy, touched.begin(), touched.end(), uint8_t{0});
    {
      auto* t = touched.data();
      thrust::for_each(policy, vertices.begin(), vertices.end(), [t] __device__(vertex_t v) {
        t[static_cast<uint64_t>(v)] = uint8_t{1};
      });
    }

    auto const* desc  = graph.descriptors().data();
    auto const growth = graph.growth_view();
    auto const* t     = touched.data();

    auto const wasteful = [desc, growth, t, iceberg] __device__(size_t i) {
      if (t[i] == 0u) { return false; }

      auto constexpr cap_per = molt_bucket_load<vertex_t, edge_t>();
      auto const v           = static_cast<uint64_t>(i);
      auto const h           = molt_height(desc[v].locator);
      if (!molt_is_partitioned(h)) { return false; }
      auto const row    = static_cast<uint64_t>(molt_root(desc[v].locator));
      auto const levels = growth.levels_at(h, row);
      if (levels < 2u) { return false; }

      auto const degree = molt_degree_of(desc[v]);
      // Lane 1, not the row: see molt_partition_range. The row's slot 0 is a
      // copy and the two must not be allowed to drift.
      auto const nb0 = molt_partition_range<vertex_t, edge_t>(desc[v].locator, degree);

      molt_unit_t upper = 0;
      for (uint32_t l = 1; l < levels; ++l) {
        upper += growth.level_at(row, l).buckets;
      }

      auto const cap  = static_cast<uint64_t>(nb0) * cap_per;
      auto const rest = (degree > cap) ? (degree - cap) : uint64_t{0};
      auto const want =
        (rest != 0) ? molt_reclaim_buckets<vertex_t, edge_t>(rest, iceberg) : molt_unit_t{0};
      return want < upper;
    };

    // Counted before it is written so the output holds exactly the selection,
    // rather than one entry per vertex thrown away afterwards.
    n_sel = static_cast<size_t>(thrust::count_if(policy,
                                                 thrust::make_counting_iterator(size_t{0}),
                                                 thrust::make_counting_iterator(n_verts),
                                                 wasteful));
    if (n_sel == 0) { return molt_unit_t{0}; }

    sel.resize(n_sel, stream);
    thrust::copy_if(policy,
                    thrust::make_counting_iterator(size_t{0}),
                    thrust::make_counting_iterator(n_verts),
                    sel.begin(),
                    wasteful);
  }

  // 3. The per-vertex plan, read once from the row so no kernel re-reads it.
  rmm::device_uvector<uint32_t> old_levels(n_sel, stream);
  rmm::device_uvector<molt_unit_t> base0(n_sel, stream);
  rmm::device_uvector<molt_unit_t> nb0(n_sel, stream);
  rmm::device_uvector<uint32_t> upper_blocks(n_sel, stream);
  rmm::device_uvector<uint64_t> degree(n_sel, stream);
  {
    auto const* desc  = graph.descriptors().data();
    auto const growth = graph.growth_view();
    auto const* s     = sel.data();
    auto* lv          = old_levels.data();
    auto* b0          = base0.data();
    auto* n0          = nb0.data();
    auto* ub          = upper_blocks.data();
    auto* dg          = degree.data();

    thrust::for_each(policy,
                     thrust::make_counting_iterator(size_t{0}),
                     thrust::make_counting_iterator(n_sel),
                     [desc, growth, s, lv, b0, n0, ub, dg] __device__(size_t i) {
                       auto const v   = static_cast<uint64_t>(s[i]);
                       auto const row = static_cast<uint64_t>(molt_root(desc[v].locator));
                       auto const levels =
                         growth.levels_at(molt_height(desc[v].locator), row);
                       auto const l0     = molt_level_t{
                         growth.level_at(row, 0).base,
                         static_cast<uint32_t>(molt_partition_range<vertex_t, edge_t>(
                           desc[v].locator, molt_degree_of(desc[v])))};

                       molt_unit_t upper = 0;
                       for (uint32_t l = 1; l < levels; ++l) {
                         upper += growth.level_at(row, l).buckets;
                       }

                       lv[i] = levels;
                       b0[i] = l0.base;
                       n0[i] = l0.buckets;
                       ub[i] = static_cast<uint32_t>(upper);
                       dg[i] = molt_degree_of(desc[v]);
                     });
  }

  // 4. Level 0's live count, and from it the room and the remainder.
  rmm::device_uvector<uint32_t> live0(n_sel, stream);
  thrust::fill(policy, live0.begin(), live0.end(), uint32_t{0});
  {
    rmm::device_uvector<uint32_t> off(n_sel, stream);
    thrust::exclusive_scan(policy, nb0.begin(), nb0.end(), off.begin());
    auto const n_blocks =
      static_cast<size_t>(thrust::reduce(policy, nb0.begin(), nb0.end(), molt_unit_t{0}));

    rmm::device_uvector<uint32_t> owner(n_blocks, stream);
    thrust::upper_bound(policy,
                        off.begin(),
                        off.end(),
                        thrust::make_counting_iterator(uint32_t{0}),
                        thrust::make_counting_iterator(static_cast<uint32_t>(n_blocks)),
                        owner.begin());
    thrust::transform(
      policy, owner.begin(), owner.end(), owner.begin(), [] __device__(uint32_t u) {
        return u - 1u;
      });

    auto const grid = raft::grid_1d_warp_t(
      n_blocks, molt_reclaim_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_reclaim_count_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        graph.pool().view(),
        raft::device_span<uint32_t const>(owner.data(), owner.size()),
        raft::device_span<uint32_t const>(off.data(), off.size()),
        raft::device_span<molt_unit_t const>(base0.data(), base0.size()),
        live0.data());
  }

  rmm::device_uvector<uint32_t> room(n_sel, stream);
  rmm::device_uvector<molt_unit_t> new_nb(n_sel, stream);
  {
    auto const* n0 = nb0.data();
    auto const* dg = degree.data();
    auto const* l0 = live0.data();

    thrust::transform(policy,
                      thrust::make_counting_iterator(size_t{0}),
                      thrust::make_counting_iterator(n_sel),
                      room.begin(),
                      [n0, l0] __device__(size_t i) -> uint32_t {
                        auto constexpr cap_per = molt_bucket_load<vertex_t, edge_t>();
                        auto const cap         = static_cast<uint64_t>(n0[i]) * cap_per;
                        return (cap > l0[i]) ? static_cast<uint32_t>(cap - l0[i]) : 0u;
                      });

    auto const* rm = room.data();
    thrust::transform(policy,
                      thrust::make_counting_iterator(size_t{0}),
                      thrust::make_counting_iterator(n_sel),
                      new_nb.begin(),
                      [dg, l0, rm, iceberg] __device__(size_t i) -> molt_unit_t {
                        // SATURATING, because the alternative is not a wrong
                        // count but a wrong ALLOCATION: this subtraction is
                        // unsigned, and a live count that exceeded the degree
                        // once underflowed to 2^64 and asked the pool for
                        // gigabytes on a scale-16 graph.
                        auto const up   = (dg[i] > l0[i]) ? (dg[i] - l0[i]) : uint64_t{0};
                        auto const rest = (up > rm[i]) ? (up - rm[i]) : uint64_t{0};
                        return (rest != 0) ? molt_reclaim_buckets<vertex_t, edge_t>(rest, iceberg)
                                           : molt_unit_t{0};
                      });
  }

  // 5. Reserve and pad the new levels, BEFORE the move reads a single upper
  //    bucket and before anything is retired, so the move never writes into a
  //    range it is also reading and the reservation cannot be handed the very
  //    range this pass is about to give back.
  rmm::device_uvector<molt_unit_t> new_base(n_sel, stream);
  thrust::fill(policy, new_base.begin(), new_base.end(), molt_unit_t{0});
  {
    rmm::device_uvector<uint32_t> off(n_sel, stream);
    thrust::exclusive_scan(policy, new_nb.begin(), new_nb.end(), off.begin());
    auto const n_blocks =
      static_cast<uint64_t>(thrust::reduce(policy, new_nb.begin(), new_nb.end(), molt_unit_t{0}));

    if (n_blocks != 0) {
      auto& pool       = graph.pool();
      molt_unit_t base = 0;
      if (!pool.take_retired(cls, static_cast<molt_unit_t>(n_blocks * units), &base)) {
        pool.publish_bump(handle);
        pool.ensure_units(handle, cls, static_cast<molt_unit_t>(n_blocks * units));
        pool.publish_bump(handle);
        base = static_cast<molt_unit_t>(pool.host_bump(cls));
        molt_advance_bump_kernel<<<1, 1, 0, stream>>>(pool.bump().data(), cls, n_blocks * units);
        // The kernel moved the DEVICE cursor; the host mirror is what the next
        // batch publishes back over it. Without this the following insert hands
        // the units just reserved here out a second time, and its writes land in
        // a block this pass has already given to a live vertex.
        pool.harvest_bump(handle);
      }

      CUGRAPH_EXPECTS(base + n_blocks * units <= std::numeric_limits<uint32_t>::max(),
                      "MOLT reclaim: the pool has grown past the unit index a growth row can "
                      "store, so the reclaimed level could not be addressed.");

      thrust::transform(policy,
                        off.begin(),
                        off.end(),
                        new_nb.begin(),
                        new_base.begin(),
                        [base] __device__(uint32_t o, molt_unit_t nb) -> molt_unit_t {
                          auto constexpr w = static_cast<molt_unit_t>(
                            molt_geometry_t<vertex_t, edge_t>::class_units(
                              molt_geometry_t<vertex_t, edge_t>::multi_leaf_class));
                          return (nb != 0) ? (base + w * static_cast<molt_unit_t>(o))
                                           : molt_unit_t{0};
                        });

      rmm::device_uvector<uint32_t> owner(n_blocks, stream);
      thrust::upper_bound(policy,
                          off.begin(),
                          off.end(),
                          thrust::make_counting_iterator(uint32_t{0}),
                          thrust::make_counting_iterator(static_cast<uint32_t>(n_blocks)),
                          owner.begin());
      thrust::transform(
        policy, owner.begin(), owner.end(), owner.begin(), [] __device__(uint32_t u) {
          return u - 1u;
        });

      auto const grid = raft::grid_1d_warp_t(
        n_blocks, molt_reclaim_block_size, handle.get_device_properties().maxGridSize[0]);
      molt_partition_pad_kernel<vertex_t, edge_t>
        <<<grid.num_blocks, grid.block_size, 0, stream>>>(
          graph.pool().view(),
          raft::device_span<uint32_t const>(owner.data(), owner.size()),
          raft::device_span<uint32_t const>(off.data(), off.size()),
          raft::device_span<molt_unit_t const>(new_base.data(), new_base.size()));
    }
  }

  // 6. The move. One warp per upper bucket, read once, write once.
  {
    rmm::device_uvector<uint32_t> off(n_sel, stream);
    thrust::exclusive_scan(policy, upper_blocks.begin(), upper_blocks.end(), off.begin());
    auto const n_blocks = static_cast<size_t>(
      thrust::reduce(policy, upper_blocks.begin(), upper_blocks.end(), uint32_t{0}));

    rmm::device_uvector<uint32_t> owner(n_blocks, stream);
    thrust::upper_bound(policy,
                        off.begin(),
                        off.end(),
                        thrust::make_counting_iterator(uint32_t{0}),
                        thrust::make_counting_iterator(static_cast<uint32_t>(n_blocks)),
                        owner.begin());
    thrust::transform(
      policy, owner.begin(), owner.end(), owner.begin(), [] __device__(uint32_t u) {
        return u - 1u;
      });

    rmm::device_uvector<uint32_t> moved(n_sel, stream);
    thrust::fill(policy, moved.begin(), moved.end(), uint32_t{0});
    rmm::device_scalar<uint32_t> escaped(0, stream);

    auto const grid = raft::grid_1d_warp_t(
      n_blocks, molt_reclaim_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_reclaim_move_kernel<vertex_t, edge_t, EdgeValueView>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        graph.pool().view(),
        graph.growth_view(),
        graph.descriptors().data(),
        raft::device_span<vertex_t const>(sel.data(), n_sel),
        raft::device_span<uint32_t const>(owner.data(), owner.size()),
        raft::device_span<uint32_t const>(off.data(), off.size()),
        raft::device_span<uint32_t const>(old_levels.data(), old_levels.size()),
        raft::device_span<molt_unit_t const>(base0.data(), base0.size()),
        raft::device_span<molt_unit_t const>(nb0.data(), nb0.size()),
        raft::device_span<molt_unit_t const>(new_base.data(), new_base.size()),
        raft::device_span<molt_unit_t const>(new_nb.data(), new_nb.size()),
        raft::device_span<uint32_t const>(room.data(), room.size()),
        moved.data(),
        escaped.data(),
        iceberg,
        sector,
        graph.view().device_view().ov,
        edge_value);

    CUGRAPH_EXPECTS(escaped.value(stream) == 0u,
                    "MOLT reclaim: a survivor did not fit the level sized for it, so the "
                    "remainder and the level geometry disagree.");
  }

  // 7. Collect the ranges being released BEFORE the row stops naming them, then
  //    publish the new shape. The copy to host is the one synchronisation in the
  //    pass and it is what the free list needs: reservations are decided on the
  //    host, so that is where a retired range has to land.
  std::vector<molt_unit_t> h_base(n_sel * molt_max_levels);
  std::vector<molt_unit_t> h_nb(n_sel * molt_max_levels);
  std::vector<uint32_t> h_levels(n_sel);
  {
    rmm::device_uvector<molt_unit_t> old_base(n_sel * molt_max_levels, stream);
    rmm::device_uvector<molt_unit_t> old_nb(n_sel * molt_max_levels, stream);
    thrust::fill(policy, old_nb.begin(), old_nb.end(), molt_unit_t{0});

    auto const growth = graph.growth_view();
    auto const* s     = sel.data();
    auto const* lv    = old_levels.data();
    auto* ob          = old_base.data();
    auto* on          = old_nb.data();
    thrust::for_each(policy,
                     thrust::make_counting_iterator(size_t{0}),
                     thrust::make_counting_iterator(n_sel),
                     [growth, desc2 = graph.descriptors().data(), s, lv, ob, on] __device__(
                       size_t i) {
                       auto const row =
                         static_cast<uint64_t>(molt_root(desc2[static_cast<uint64_t>(s[i])].locator));
                       for (uint32_t l = 1; l < lv[i]; ++l) {
                         auto const lvl                 = growth.level_at(row, l);
                         ob[i * molt_max_levels + l - 1] = lvl.base;
                         on[i * molt_max_levels + l - 1] = lvl.buckets;
                       }
                     });

    raft::update_host(h_base.data(), old_base.data(), old_base.size(), stream);
    raft::update_host(h_nb.data(), old_nb.data(), old_nb.size(), stream);
    raft::update_host(h_levels.data(), old_levels.data(), n_sel, stream);
    handle.sync_stream();
  }

  {
    auto const grid = raft::grid_1d_thread_t(
      n_sel, molt_reclaim_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_reclaim_publish_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        graph.descriptors().data(),
        graph.growth_rows().data(),
        molt_row_slots,
        raft::device_span<vertex_t const>(sel.data(), n_sel),
        raft::device_span<molt_unit_t const>(new_base.data(), new_base.size()),
        raft::device_span<molt_unit_t const>(new_nb.data(), new_nb.size()));
  }
  handle.sync_stream();

  molt_unit_t released = 0;
  for (size_t i = 0; i < n_sel; ++i) {
    for (uint32_t l = 1; l < h_levels[i]; ++l) {
      auto const n = h_nb[i * molt_max_levels + l - 1];
      if (n == 0) { continue; }
      graph.pool().retire_units(cls, h_base[i * molt_max_levels + l - 1], n * units);
      released += n * units;
    }
  }

  released += molt_reclaim_small<vertex_t, edge_t, store_transposed, multi_gpu, EdgeValueView>(
    handle, graph, vertices, edge_value);
  return released;
}

/**
 * @brief The single-leaf demotions. See molt_reclaim_small_kernel for the three.
 *
 * Separate entry so the level collapse and the tail shrink can be measured apart
 * and so a caller that only wants one is not paying for the other. Called by
 * molt_reclaim_edges, which is the one a user reaches for.
 */
template <typename vertex_t,
          typename edge_t,
          bool store_transposed,
          bool multi_gpu,
          typename EdgeValueView>
molt_unit_t molt_reclaim_small(raft::handle_t const& handle,
                               molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>& graph,
                               raft::device_span<vertex_t const> vertices,
                               EdgeValueView edge_value)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  // OFF WITHOUT THE FLAG, deliberately: the paper's footprint comparison runs
  // the build both ways, so only the with-inline column may change shape.
  if (!graph.inline_low_degree() || (vertices.size() == 0)) { return molt_unit_t{0}; }

  auto const stream  = handle.get_stream();
  auto const policy  = handle.get_thrust_policy();
  auto const n_verts = graph.descriptors().size();

  // 1. Select, and decide which of the three demotions each vertex gets. Same
  //    byte-per-vertex pass the level collapse uses, for the same reason.
  rmm::device_uvector<vertex_t> sel(0, stream);
  rmm::device_uvector<uint8_t> action(0, stream);
  size_t n_sel = 0;
  {
    rmm::device_uvector<uint8_t> want(n_verts, stream);
    thrust::fill(policy, want.begin(), want.end(), uint8_t{0});

    auto const* desc = graph.descriptors().data();
    {
      auto* w = want.data();
      thrust::for_each(policy, vertices.begin(), vertices.end(), [w, desc] __device__(vertex_t v) {
        auto const vv  = static_cast<uint64_t>(v);
        auto const loc = desc[vv].locator;
        // Single leaf only. A partitioned vertex is the level collapse's, and an
        // already-inline vertex owns no block to give back.
        if (molt_height(loc) != 1u) { return; }

        auto const d   = molt_degree_of(desc[vv]);
        auto const cur = molt_size_class(loc);
        if (d == 0) {
          w[vv] = 1u;
        } else if (d <= static_cast<uint64_t>(molt_inline_cap<vertex_t>())) {
          w[vv] = 2u;
        } else {
          for (uint32_t c = 0; c < cur; ++c) {
            if (d <= static_cast<uint64_t>(molt_geometry_t<vertex_t, edge_t>::class_slots(c))) {
              w[vv] = 3u;
              break;
            }
          }
        }
      });
    }

    auto const* wp  = want.data();
    auto const hits = [wp] __device__(size_t v) -> bool { return wp[v] != 0u; };
    n_sel           = static_cast<size_t>(thrust::count_if(policy,
                                                 thrust::make_counting_iterator(size_t{0}),
                                                 thrust::make_counting_iterator(n_verts),
                                                 hits));
    if (n_sel == 0) { return molt_unit_t{0}; }

    sel.resize(n_sel, stream);
    thrust::copy_if(policy,
                    thrust::make_counting_iterator(size_t{0}),
                    thrust::make_counting_iterator(n_verts),
                    sel.begin(),
                    hits);
    action.resize(n_sel, stream);
    thrust::transform(
      policy, sel.begin(), sel.end(), action.begin(), [wp] __device__(vertex_t v) -> uint8_t {
        return wp[static_cast<uint64_t>(v)];
      });
  }

  // 2. Record what each vertex is giving back, BEFORE the locator stops naming
  //    it, and reserve the smaller blocks the third demotion needs. One
  //    contiguous run per target class, sliced by an exclusive scan, which is
  //    the shape insert's level reservation already uses.
  rmm::device_uvector<molt_unit_t> old_unit(n_sel, stream);
  rmm::device_uvector<uint8_t> old_class(n_sel, stream);
  rmm::device_uvector<uint8_t> to_class(n_sel, stream);
  rmm::device_uvector<molt_unit_t> to_unit(n_sel, stream);
  thrust::fill(policy, to_unit.begin(), to_unit.end(), molt_unit_t{0});
  {
    auto const* desc = graph.descriptors().data();
    auto const* a    = action.data();
    auto* ou         = old_unit.data();
    auto* oc         = old_class.data();
    auto* tc         = to_class.data();
    thrust::for_each(policy,
                     thrust::make_counting_iterator(size_t{0}),
                     thrust::make_counting_iterator(n_sel),
                     [desc, s = sel.data(), a, ou, oc, tc] __device__(size_t i) {
                       auto const v   = static_cast<uint64_t>(s[i]);
                       auto const loc = desc[v].locator;
                       ou[i]          = molt_root(loc);
                       oc[i]          = static_cast<uint8_t>(molt_size_class(loc));
                       tc[i]          = oc[i];
                       if (a[i] != 3u) { return; }

                       auto const d = molt_degree_of(desc[v]);
                       for (uint32_t c = 0; c < molt_size_class(loc); ++c) {
                         if (d <=
                             static_cast<uint64_t>(molt_geometry_t<vertex_t, edge_t>::class_slots(c))) {
                           tc[i] = static_cast<uint8_t>(c);
                           break;
                         }
                       }
                     });

    for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
      rmm::device_uvector<uint32_t> need(n_sel, stream);
      auto const* a2 = action.data();
      auto const* t2 = to_class.data();
      thrust::transform(policy,
                        thrust::make_counting_iterator(size_t{0}),
                        thrust::make_counting_iterator(n_sel),
                        need.begin(),
                        [a2, t2, c] __device__(size_t i) -> uint32_t {
                          return ((a2[i] == 3u) && (t2[i] == static_cast<uint8_t>(c))) ? 1u : 0u;
                        });
      auto const n_new =
        static_cast<uint64_t>(thrust::reduce(policy, need.begin(), need.end(), uint32_t{0}));
      if (n_new == 0) { continue; }

      rmm::device_uvector<uint32_t> off(n_sel, stream);
      thrust::exclusive_scan(policy, need.begin(), need.end(), off.begin());

      auto const w = static_cast<molt_unit_t>(geometry::class_units(c));
      auto& pool   = graph.pool();
      molt_unit_t base = 0;
      if (!pool.take_retired(c, static_cast<molt_unit_t>(n_new * w), &base)) {
        pool.publish_bump(handle);
        pool.ensure_units(handle, c, static_cast<molt_unit_t>(n_new * w));
        pool.publish_bump(handle);
        base = static_cast<molt_unit_t>(pool.host_bump(c));
        molt_advance_bump_kernel<<<1, 1, 0, stream>>>(pool.bump().data(), c, n_new * w);
        pool.harvest_bump(handle);
      }

      auto const* nd = need.data();
      auto const* o  = off.data();
      auto* tu       = to_unit.data();
      thrust::for_each(policy,
                       thrust::make_counting_iterator(size_t{0}),
                       thrust::make_counting_iterator(n_sel),
                       [nd, o, tu, base, w] __device__(size_t i) {
                         if (nd[i] != 0u) { tu[i] = base + w * static_cast<molt_unit_t>(o[i]); }
                       });
    }
  }

  // 3. Apply, then retire. The kernel publishes each locator last, so a reader
  //    never follows a descriptor into a block that is already on the free list.
  {
    auto const grid = raft::grid_1d_thread_t(
      n_sel, molt_reclaim_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_reclaim_small_kernel<vertex_t, edge_t, EdgeValueView>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        graph.pool().view(),
        graph.descriptors().data(),
        raft::device_span<vertex_t const>(sel.data(), n_sel),
        raft::device_span<uint8_t const>(action.data(), action.size()),
        raft::device_span<molt_unit_t const>(to_unit.data(), to_unit.size()),
        raft::device_span<uint8_t const>(to_class.data(), to_class.size()),
        edge_value);
  }

  std::vector<molt_unit_t> h_unit(n_sel);
  std::vector<uint8_t> h_class(n_sel), h_act(n_sel);
  raft::update_host(h_unit.data(), old_unit.data(), n_sel, stream);
  raft::update_host(h_class.data(), old_class.data(), n_sel, stream);
  raft::update_host(h_act.data(), action.data(), n_sel, stream);
  handle.sync_stream();

  molt_unit_t released = 0;
  for (size_t i = 0; i < n_sel; ++i) {
    if (h_act[i] == 0u) { continue; }
    auto const w = static_cast<molt_unit_t>(geometry::class_units(h_class[i]));
    graph.pool().retire_units(h_class[i], h_unit[i], w);
    released += w;
  }
  return released;
}

}  // namespace detail
}  // namespace cugraph
