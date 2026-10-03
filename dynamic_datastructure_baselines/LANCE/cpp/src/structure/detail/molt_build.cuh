/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * MOLT construction from a compressed adjacency. NOT a sibling of
 * sort_and_build_leaves() in leaf_utils.cuh: that one sorts and then compresses
 * itself, while this one is handed the output of sort_and_compress_edgelist()
 * and starts from there. Stages S2-S6 of
 * docs/WT-CSR_blueprint_v1/WT-CSR_implementation.
 *
 * This is about three times the length of sort_and_build_leaves(), which
 * implementation_style 17 says has to be accounted for against the four ways a
 * stage gets long. It is none of them, and the extra volume is in four places:
 * five prefix scans instead of one, because the three size classes number their
 * units independently and the internal nodes need a fourth ordering; two kernels
 * where WT-CSR has none, for the reason given at each; a level loop with the
 * per-vertex state that carrying minima bottom-up requires; and the pool ceiling
 * check, which has no WT-CSR counterpart because WT-CSR has no pool.
 *
 * Specifically not present: no offset computation that structure_utils.cuh or
 * misc_utils.cuh already has, no kernel where a thrust call and a functor would
 * do, no intermediate array an iterator could have produced, and no case
 * analysis that molt_geometry_t already resolves.
 */

#pragma once

#include <cugraph/graph.hpp>
#include <cugraph/molt_graph.hpp>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/misc_utils.cuh>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/std/algorithm>

#include <thrust/copy.h>
#include <thrust/distance.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/transform.h>
#include <thrust/transform_scan.h>
#include <thrust/tuple.h>

#include <limits>
#include <tuple>
#include <utility>
#include <vector>

namespace cugraph {
namespace detail {

// one warp per leaf, and one per index node; see the launches for why
static size_t constexpr molt_fill_leaves_block_size = 128;
static size_t constexpr molt_build_level_block_size = 128;

// ---------------------------------------------------------------------------
// S2. per-vertex shape
// ---------------------------------------------------------------------------

// shape of vertex @p v, from its degree alone (item 36). The entry at
// @p num_vertices is the padding slot that turns an exclusive scan into a
// (num_vertices + 1) offset array, exactly as leaf_count_t does for WT-CSR.
template <typename vertex_t, typename edge_t>
struct molt_shape_field_t {
  raft::device_span<edge_t const> offsets{};
  vertex_t num_vertices{};
  bool inline_low_degree{false};
  bool partition{false};

  __device__ thrust::tuple<edge_t, edge_t, uint8_t, uint8_t> operator()(vertex_t v) const
  {
    if (v == num_vertices) {
      return thrust::make_tuple(edge_t{0}, edge_t{0}, uint8_t{0}, uint8_t{0});
    }

    auto const shape =
      molt_shape_of<vertex_t, edge_t>(offsets[v + 1] - offsets[v], inline_low_degree, partition);

    // molt_shape_t counts in molt_unit_t because ONE vertex may need more leaves
    // than 32 bits can express. Stored per vertex it narrows safely: a vertex's
    // leaf count is at most its degree, and every degree fits in edge_t. The
    // unit indices these feed do NOT narrow — see leaf_unit below.
    return thrust::make_tuple(static_cast<edge_t>(shape.num_leaves),
                              static_cast<edge_t>(shape.num_internal),
                              shape.height,
                              shape.size_class);
  }
};

// how many blocks of class @p size_class vertex v contributes. Zero for every
// other class, which is what makes the three class scans independent, and zero
// for a degree-0 vertex in every class, since its num_leaves is 0 (item 33).
template <typename vertex_t, typename edge_t>
struct molt_class_block_count_t {
  raft::device_span<edge_t const> num_leaves{};
  raft::device_span<uint8_t const> size_class{};
  vertex_t num_vertices{};
  uint32_t size_class_wanted{};

  __device__ edge_t operator()(vertex_t v) const
  {
    if (v == num_vertices) { return edge_t{0}; }
    return (size_class[v] == size_class_wanted) ? num_leaves[v] : edge_t{0};
  }
};

// ---------------------------------------------------------------------------
// S3. placement, and S4. descriptors
// ---------------------------------------------------------------------------

// the (leaf, internal) unit pair of vertex @p v, from its rank inside its own
// class. Both are molt_unit_t and neither narrows: a unit index counts BLOCKS,
// and decayed fill can push the block count above the edge count, so edge_t is
// the wrong width here even though it was the right one for the shape (A3).
// NOTE 2026-10-02: one array of spans indexed by class, where this was three
// named spans and a chain of ternaries. The chain also had a latent property
// worth not keeping: it treated every class above 1 as class 2, so a fourth
// class would have been read out of the wrong array rather than caught.
// ORIGINAL:
//   raft::device_span<edge_t const> rank_class_0, rank_class_1, rank_class_2;
//   auto const rank = (c == 0) ? rank_class_0[v] : ((c == 1) ? rank_class_1[v]
//                                                            : rank_class_2[v]);
template <typename vertex_t, typename edge_t>
struct molt_unit_pair_t {
  raft::device_span<edge_t const> rank_class[molt_num_size_classes]{};
  raft::device_span<edge_t const> rank_internal{};
  raft::device_span<uint8_t const> size_class{};
  molt_class_layout_t layout{};

  __device__ thrust::tuple<molt_unit_t, molt_unit_t> operator()(vertex_t v) const
  {
    auto const c    = static_cast<uint32_t>(size_class[v]);
    auto const rank = rank_class[c][v];

    return thrust::make_tuple(
      molt_leaf_unit<vertex_t, edge_t>(c, static_cast<molt_unit_t>(rank)),
      molt_internal_unit<vertex_t, edge_t>(layout, static_cast<molt_unit_t>(rank_internal[v])));
  }
};

// the 16 B descriptor of vertex @p v: degree in lane 0, and root, height and
// size_class packed together in lane 1 because they always change together
// (decision A4). Nothing is read back from the pool to build it — the root is
// arithmetic on the vertex's own ranks (item 36).
template <typename vertex_t, typename edge_t>
struct molt_descriptor_of_t {
  raft::device_span<edge_t const> offsets{};
  raft::device_span<vertex_t const> minors{};
  raft::device_span<edge_t const> num_internal{};
  raft::device_span<uint8_t const> height{};
  raft::device_span<uint8_t const> size_class{};
  raft::device_span<molt_unit_t const> leaf_unit{};
  raft::device_span<molt_unit_t const> internal_unit{};
  bool inline_low_degree{false};

  __device__ molt_descriptor_t operator()(vertex_t v) const
  {
    auto const d = offsets[v + 1] - offsets[v];
    if (inline_low_degree && (d > edge_t{0}) &&
        (static_cast<uint64_t>(d) <= static_cast<uint64_t>(molt_inline_cap<vertex_t>()))) {
      auto const k1 = (d == edge_t{2}) ? minors[offsets[v] + 1] : vertex_t{0};
      // Lane 1 is keys from here on, and lane 0's top bit is what says so.
      return molt_descriptor_t{molt_inline_degree(static_cast<uint64_t>(d)),
                               molt_pack_inline(minors[offsets[v]], k1)};
    }

    auto const h = static_cast<uint32_t>(height[v]);

    // LEVEL 0'S BUCKET COUNT IS WRITTEN HERE AND NEVER RECOMPUTED. This is the
    // only moment the degree and the range agree: every mutation afterwards
    // moves the degree and leaves the range where the build put it. Stored in
    // lane 1 so no growth row and no index array are needed to remember it;
    // see molt_descriptor_t and molt_partition_range.
    auto const nb0 = molt_is_partitioned(h)
                       ? molt_partition_buckets<vertex_t, edge_t>(static_cast<uint64_t>(d))
                       : molt_unit_t{0};

    return molt_pack_descriptor(
      molt_root_unit<vertex_t, edge_t>(
        h, leaf_unit[v], internal_unit[v], static_cast<molt_unit_t>(num_internal[v])),
      h,
      static_cast<uint32_t>(size_class[v]),
      static_cast<uint64_t>(d),
      molt_nb0_field(nb0));
  }
};

// ---------------------------------------------------------------------------
// S6 state. Three functors rather than three __device__ lambdas, because a
// lambda in a transform_exclusive_scan needs its return type proclaimed and a
// functor states it once (see graph_view_impl.cuh:357 for the lambda form).
// ---------------------------------------------------------------------------

// internal nodes of the @p i th ACTIVE vertex; the entry at active.size() pads
// the scan into an offset array
template <typename vertex_t, typename edge_t>
struct molt_active_internal_count_t {
  raft::device_span<vertex_t const> active{};
  raft::device_span<edge_t const> num_internal{};

  __device__ edge_t operator()(size_t i) const
  {
    return (i == active.size()) ? edge_t{0} : num_internal[active[i]];
  }
};

// nodes the next level up needs. One node left means that node is the root, so
// the vertex is finished and contributes nothing to any further level (item 24).
template <typename edge_t>
struct molt_level_count_t {
  raft::device_span<edge_t const> child_count{};
  edge_t fanout{};

  __device__ edge_t operator()(size_t i) const
  {
    return (child_count[i] > edge_t{1}) ? molt_ceil_div(child_count[i], fanout) : edge_t{0};
  }
};

// The height that bounds the level loop, with the partitioned marker mapped out
// (requirement 136). 31 is a flag on the height field, not a tree 31 levels
// deep, so reducing it as one would run 30 empty levels over any graph that
// partitioned anything.
//
// A functor and not a __device__ lambda, for the reason given above: a
// transform_reduce queries its operator's return type in host code, and a lambda
// cannot answer.
struct molt_index_height_t {
  __device__ uint8_t operator()(uint8_t h) const
  {
    return molt_is_partitioned(static_cast<uint32_t>(h)) ? uint8_t{0} : h;
  }
};

// the level just written becomes the level below. `child_base` takes the OLD
// `emitted`, so the two must move together in one pass or the second would read
// the first's result.
template <typename edge_t>
struct molt_level_advance_t {
  raft::device_span<edge_t> emitted{};
  raft::device_span<edge_t> child_base{};
  raft::device_span<edge_t> child_count{};
  raft::device_span<edge_t> child_min_base{};
  raft::device_span<edge_t const> level_count{};
  raft::device_span<edge_t const> level_min_base{};

  __device__ void operator()(size_t i) const
  {
    if (level_count[i] == edge_t{0}) { return; }

    child_base[i] = emitted[i];
    emitted[i] += level_count[i];
    child_count[i]    = level_count[i];
    child_min_base[i] = level_min_base[i];
  }
};

// ---------------------------------------------------------------------------
// S5. leaves
// ---------------------------------------------------------------------------

/**
 * @brief Fill every leaf of every vertex, one warp per leaf.
 *
 * Diverges from step 4 of sort_and_build_leaves() (leaf_utils.cuh:203), which
 * writes the same thing with a thrust::scatter through a transform_iterator.
 * That is not available here: the destination is a set of independently
 * allocated chunks rather than one array (item 31), so there is no flat output
 * iterator to scatter into. The address of a slot is a table load, and a table
 * load belongs on the device side of the launch.
 *
 * A warp per leaf then follows from the store rather than from the arithmetic: a
 * whole block is 1 to 4 sectors written by consecutive lanes, so the warp emits
 * one coalesced store and the mask lands in the same transaction as the keys.
 *
 * FIXME: a class-0 leaf uses 7 of 32 lanes, so the small classes launch more
 * warps than they occupy. Two ways out, neither taken: give each warp
 * 32 / class_slots(c) leaves of one class, which the per-class chunk lists
 * already make contiguous; or go one thread per EDGE, which needs an
 * owner-per-edge array of size E that sort_and_compress_edgelist does not
 * return. Idle lanes cost occupancy but no traffic, so this is a scheduling
 * loss, not a bandwidth one.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_fill_leaves(molt_pool_view_t<vertex_t, edge_t> pool,
                                       raft::device_span<edge_t const> offsets,
                                       raft::device_span<vertex_t const> minors,
                                       raft::device_span<vertex_t const> leaf_owners,
                                       raft::device_span<edge_t const> leaf_offsets,
                                       raft::device_span<molt_unit_t const> leaf_unit,
                                       raft::device_span<uint8_t const> size_class,
                                       raft::device_span<uint8_t const> height,
                                       raft::device_span<vertex_t> leaf_min)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using mask_t   = typename geometry::mask_t;

  // size_t, NOT unsigned: one warp per leaf over the 134 M single-edge rows of a
  // scale-27 graph is 2^25 blocks, and blockIdx.x * blockDim.x then reaches 2^32
  // and wraps, so the last leaves are filled as if they were the first
  auto const tid     = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane_id = tid % raft::warp_size();
  size_t idx         = tid / raft::warp_size();

  while (idx < leaf_owners.size()) {
    auto const v = leaf_owners[idx];
    auto const c = static_cast<uint32_t>(size_class[v]);

    auto const slots = static_cast<edge_t>(geometry::class_slots(c));
    auto const rank  = static_cast<edge_t>(idx) - leaf_offsets[v];

    // Requirement 136: a partitioned vertex's blocks are a hash table, so which
    // keys land here is not a function of `rank` and cannot be sliced off the
    // adjacency. This pass only ESTABLISHES THE PADDING, which is what makes the
    // CAS in molt_place_partitioned able to claim a slot by finding a pad in it,
    // and what makes an unclaimed slot read as absent afterwards. The keys arrive
    // in a second launch, because every block of the vertex has to be padded
    // before any thread may claim a slot in any of them.
    if (molt_is_partitioned(static_cast<uint32_t>(height[v]))) {
      auto* keys = pool.leaf_keys(c, leaf_unit[v] + static_cast<molt_unit_t>(
                                                     geometry::class_units(c)) *
                                                     static_cast<molt_unit_t>(rank));
      for (edge_t slot = lane_id; slot < slots; slot += raft::warp_size()) {
        keys[slot] = invalid_vertex_id<vertex_t>::value;
      }
      // No index above it, so nothing consumes a minimum. Pad rather than leave
      // it undefined: leaf_min is sized for every leaf and S6 reads the array.
      if (lane_id == 0) { leaf_min[idx] = molt_key_pad<vertex_t>; }

      idx += gridDim.x * (blockDim.x / raft::warp_size());
      continue;
    }

    auto const first = offsets[v] + rank * slots;
    auto const live  = cuda::std::min(slots, offsets[v + 1] - first);

    auto const unit = leaf_unit[v] + static_cast<molt_unit_t>(geometry::class_units(c)) *
                                       static_cast<molt_unit_t>(rank);
    auto* keys = pool.leaf_keys(c, unit);

    // Dead slots hold invalid_vertex_id rather than being left undefined. This
    // was belt-and-braces when a mask word decided liveness; with the mask gone
    // it IS the liveness record, and the probe's correctness rests on it
    // (requirement 134, the WT-CSR rule, leaf_utils.cuh:208).
    for (edge_t slot = lane_id; slot < slots; slot += raft::warp_size()) {
      keys[slot] = (slot < live) ? minors[first + slot] : invalid_vertex_id<vertex_t>::value;
    }

    if (lane_id == 0) {
      // No mask to write: `live` is recoverable as the first pad slot, and the
      // loop above has just established it.
      // The build hands each leaf an ascending run, so slot 0 is its minimum.
      leaf_min[idx] = minors[first];
    }

    idx += gridDim.x * (blockDim.x / raft::warp_size());
  }
}

// ---------------------------------------------------------------------------
// S5b. hashed placement (requirement 136)
// ---------------------------------------------------------------------------

/// atomicCAS on one leaf slot, for either instantiation. CUDA offers 32-bit and
/// 64-bit CAS but not a signed 64-bit one, so the wide case goes through
/// unsigned long long; both are one instruction and neither reinterprets memory
/// the rest of the structure reads differently.
template <typename vertex_t>
__device__ __forceinline__ vertex_t molt_cas_slot(vertex_t* p, vertex_t expected, vertex_t desired)
{
  if constexpr (sizeof(vertex_t) == 4) {
    return static_cast<vertex_t>(atomicCAS(reinterpret_cast<unsigned int*>(p),
                                           static_cast<unsigned int>(expected),
                                           static_cast<unsigned int>(desired)));
  } else {
    return static_cast<vertex_t>(atomicCAS(reinterpret_cast<unsigned long long*>(p),
                                           static_cast<unsigned long long>(expected),
                                           static_cast<unsigned long long>(desired)));
  }
}

/**
 * @brief Claim a slot for @p key inside ONE level, cascading forward. Placed?
 *
 * The single source of truth for the invariant every partitioned read rests on,
 * which is why build and insert both go through it rather than each having a copy:
 *
 *     a key is displaced past a bucket ONLY IF that bucket is full
 *
 * Claiming the LOWEST free slot is what gives it. A thread scans a bucket from
 * slot 0 and takes the first pad it can win, so it only moves on after failing
 * every slot — which means all of them were live at that moment, and a slot that
 * is live never becomes a pad again, since delete refuses a partitioned graph. So
 * the bucket is full, and a reader that stops at the first non-full bucket cannot
 * miss a key pushed through it. The argument holds under concurrency without a
 * lock, which is why CAS is enough and no counting pass is needed.
 *
 * It also gives the DENSE PREFIX that molt_bucket_probe_thread reads fullness from
 * in one compare: slots fill from the bottom, so the live set is [0, k) and
 * testing the last slot answers "full?".
 *
 * @p window bounds the walk, and the two callers want different bounds for a
 * reason — see molt_level_window.
 *
 * @p iceberg replaces the FIRST forward step with an independent second bucket;
 * everything above still holds, because the invariant is about the bucket a key
 * was pushed out of and not about which bucket it is pushed into. See
 * molt_next_bucket, and note that the reader walks the identical sequence
 * through the same helper.
 */
template <typename vertex_t, typename edge_t>
__device__ inline bool molt_claim_in_level(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                           molt_unit_t base,
                                           molt_unit_t nb,
                                           uint64_t h,
                                           vertex_t key,
                                           molt_unit_t window,
                                           bool iceberg            = false,
                                           molt_overflow_view_t ov = {},
                                           bool sector             = false,
                                           molt_unit_t* at_unit    = nullptr,
                                           uint32_t* at_slot       = nullptr)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr cls    = geometry::multi_leaf_class;
  auto constexpr slots  = static_cast<uint32_t>(geometry::class_slots(cls));
  auto constexpr stride = static_cast<molt_unit_t>(geometry::class_units(cls));

  auto const steps = molt_walk_steps(window, nb, iceberg);

  // WHERE INSIDE THE BUCKET THE SCAN STARTS, and it is the whole of the sector
  // rule. Off, `first` is 0 and this is the original claim-the-lowest-free-slot,
  // which is what makes a bucket's live slots a dense prefix. On, it starts at
  // the sector the key's product names and wraps through the bucket, so a key
  // is in its own sector unless that sector was full, and the reader can fetch
  // 32 B instead of 128 B. The wrap is what keeps the bucket's capacity intact:
  // a key leaves the bucket only when all `slots` are taken, exactly as before.
  auto const sectors = molt_bucket_sectors<vertex_t, edge_t>(sector);
  auto const first   = molt_sector_of_product<vertex_t, edge_t>(h, sectors) * (slots / sectors);

  auto b = molt_bucket_of_product(h, nb);
  for (molt_unit_t step = 0; step < steps; ++step) {
    auto const unit = base + stride * b;
    auto* keys      = pool.leaf_keys(cls, unit);
    for (uint32_t i = 0; i < slots; ++i) {
      auto const slot = (first + i < slots) ? (first + i) : (first + i - slots);

      // EITHER EMPTY VALUE IS FREE, and the CAS is against whichever one was
      // read rather than against molt_slot_dead. A slot a delete erased holds
      // molt_slot_erased, so testing only for the never-occupied value would
      // have walked straight past every hole and left deleted capacity
      // unusable. Claiming the lowest free slot still leaves the last slot of a
      // sector untouched until the sector is genuinely full, which is the
      // property the reader's stop rule rests on: reusing a hole lower down
      // cannot disturb it.
      auto const was = keys[slot];
      if (molt_slot_live<vertex_t>(was)) { continue; }

      if (molt_cas_slot<vertex_t>(keys + slot, was, key) == was) {
        // WHERE THE KEY LANDED, for a caller that has to put something else at
        // the same address. That is an edge property, whose value pool is shaped
        // like the key pool so the value of this key belongs at this very
        // (unit, slot); see molt_edge_property_t. Optional because only the
        // reclaim's move needs it today, and a null pair costs one branch the
        // predicate hides.
        if (at_unit != nullptr) { *at_unit = unit; }
        if (at_slot != nullptr) { *at_slot = slot; }
        return true;
      }
    }

    // Every slot was live, so this key is about to be displaced PAST this
    // bucket, and NOTHING IS RECORDED. The reader re-derives the fact from the
    // bucket being full, which it can because a live slot never becomes the
    // never-occupied value again: a delete writes molt_slot_erased, which is
    // empty but does not end a scan. molt_overflow_displaced was the recorded
    // form of the same fact, needed only while a hole was indistinguishable
    // from an untouched slot.
    b = molt_next_bucket(b, nb, h, step, iceberg);
  }
  return false;
}

/**
 * @brief Place every key of every partitioned vertex into the bucket it hashes to.
 *
 * The write side of requirement 136. The invariant it establishes, and the reason
 * claiming the lowest free slot is what establishes it, is on molt_claim_in_level.
 *
 * REUSES THE LEAF WORK LIST rather than building an edge one. Warp `idx` already
 * owns block `rank` of vertex v from S5, so it takes keys [rank*slots,
 * (rank+1)*slots) of v's adjacency — one key per lane, `slots` keys per warp.
 * That is perfectly balanced across a 10^6-degree hub without an owner-per-edge
 * array, which at E = 268 M would have cost a gigabyte to avoid a load imbalance
 * this indexing does not have.
 *
 * @p escaped counts keys the cascade could not place inside the vertex's run.
 * With a cyclic walk that is unreachable by counting, not by probability — see
 * molt_partition_buckets — so it stays as an assertion on the invariant rather
 * than as a case with a handler.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_place_partitioned(molt_pool_view_t<vertex_t, edge_t> pool,
                                              raft::device_span<edge_t const> offsets,
                                              raft::device_span<vertex_t const> minors,
                                              raft::device_span<vertex_t const> leaf_owners,
                                              raft::device_span<edge_t const> leaf_offsets,
                                              raft::device_span<molt_unit_t const> leaf_unit,
                                              raft::device_span<uint8_t const> height,
                                              uint32_t* escaped,
                                              bool iceberg = false,
                                              bool sector  = false)
{
  using geometry       = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr cls   = geometry::multi_leaf_class;
  auto constexpr slots = static_cast<edge_t>(geometry::class_slots(cls));

  auto const tid     = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane_id = static_cast<edge_t>(tid % raft::warp_size());
  size_t idx         = tid / raft::warp_size();

  while (idx < leaf_owners.size()) {
    auto const v = leaf_owners[idx];

    if (!molt_is_partitioned(static_cast<uint32_t>(height[v]))) {
      idx += gridDim.x * (blockDim.x / raft::warp_size());
      continue;
    }

    auto const rank = static_cast<edge_t>(idx) - leaf_offsets[v];
    auto const key_at = offsets[v] + rank * slots + lane_id;

    // The last warp of a vertex is partial whenever the degree is not a multiple
    // of `slots`, and `key_at >= offsets[v+1]` is what covers it.
    if (key_at < offsets[v + 1]) {
      auto const key    = minors[key_at];
      auto const degree = static_cast<uint64_t>(offsets[v + 1] - offsets[v]);
      auto const nb     = molt_partition_buckets<vertex_t, edge_t>(degree);
      auto const base   = leaf_unit[v];

      // The window is the whole run, which makes this a proof rather than an
      // attempt: a slot this thread finds occupied stays occupied, so a lap that
      // failed everywhere would mean all 32*nb slots hold a key, and the run has
      // strictly more slots than the vertex has keys. So the call cannot return
      // false, and `escaped` is an assertion on that rather than a case with a
      // handler. Under iceberg the lap is one step longer and molt_walk_steps is
      // what supplies it, so the proof is unchanged.
      if (!molt_claim_in_level<vertex_t, edge_t>(
            pool, base, nb, molt_key_product<vertex_t>(key), key, nb + 1, iceberg, {}, sector)) {
        atomicAdd(escaped, 1u);
      }
    }

    idx += gridDim.x * (blockDim.x / raft::warp_size());
  }
}

// ---------------------------------------------------------------------------
// S6. index nodes, one level at a time
// ---------------------------------------------------------------------------

/**
 * @brief Emit one level of index nodes, one warp per node.
 *
 * Bottom-up: the level being built reads the minimum key of each node of the
 * level below, which is why S5 records `leaf_min` and why every level here
 * records the minima it consumed into @p next_min. Nothing re-reads the pool to
 * find a child's key, so a level costs one write per node and no gather.
 *
 * The work list is the vertex's WHOLE internal range, expanded once, and each
 * level claims a window of it: warp `w` owns node `k = w - internal_offsets[i]`
 * of active vertex `i`, and skips unless `k` falls in
 * `[emitted[i], emitted[i] + level_count[i])`. So the launch is the same size at
 * every level and no per-level compaction — and therefore no per-level
 * synchronisation — is needed. Levels above a vertex's height contribute
 * nothing because its `level_count` has already reached 0.
 *
 * Because a level's nodes are written at increasing `k`, the last node of the
 * last level sits highest in the vertex's internal range, which is exactly what
 * molt_root_unit() assumes and what S4 already recorded in the descriptor.
 *
 * @p cur_is_leaf_level distinguishes the one level whose children are leaves: it
 * is the only case where a child unit comes from the vertex's own size class
 * rather than from the 128 B internal run.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_build_level(molt_pool_view_t<vertex_t, edge_t> pool,
                                       raft::device_span<vertex_t const> active,
                                       raft::device_span<edge_t const> node_owners,
                                       raft::device_span<edge_t const> internal_offsets,
                                       raft::device_span<molt_unit_t const> leaf_unit,
                                       raft::device_span<molt_unit_t const> internal_unit,
                                       raft::device_span<edge_t const> emitted,
                                       raft::device_span<edge_t const> child_base,
                                       raft::device_span<edge_t const> child_count,
                                       raft::device_span<edge_t const> child_min_base,
                                       raft::device_span<edge_t const> level_count,
                                       raft::device_span<edge_t const> level_min_base,
                                       raft::device_span<vertex_t const> cur_min,
                                       raft::device_span<vertex_t> next_min,
                                       bool cur_is_leaf_level)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;

  auto constexpr fanout     = static_cast<edge_t>(geometry::fanout);
  auto constexpr node_units = static_cast<molt_unit_t>(geometry::node_units);

  // a multi-leaf vertex uses class 2 for every leaf (item 33), so the child
  // stride below the bottom level is that class's, not the vertex's
  auto constexpr leaf_units =
    static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));

  auto const tid     = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane_id = static_cast<edge_t>(tid % raft::warp_size());
  size_t idx         = tid / raft::warp_size();

  while (idx < node_owners.size()) {
    auto const i = node_owners[idx];
    auto const k = static_cast<edge_t>(idx) - internal_offsets[i];
    auto const j = k - emitted[i];

    if (j >= edge_t{0} && j < level_count[i]) {
      auto const v    = active[i];
      auto const unit = internal_unit[v] + node_units * static_cast<molt_unit_t>(k);

      auto* keys  = pool.node_keys(unit);
      auto* child = pool.node_child(unit);

      auto const first = j * fanout;
      auto const live  = cuda::std::min(fanout, child_count[i] - first);

      for (edge_t entry = lane_id; entry < fanout; entry += raft::warp_size()) {
        if (entry < live) {
          auto const c = first + entry;  // child's index within its own level

          keys[entry]  = cur_min[child_min_base[i] + c];
          child[entry] = static_cast<child_t>(
            cur_is_leaf_level ? leaf_unit[v] + leaf_units * static_cast<molt_unit_t>(c)
                              : internal_unit[v] +
                                  node_units * static_cast<molt_unit_t>(child_base[i] + c));
        } else {
          // An unused separator takes max(), NOT invalid_vertex_id: the descent
          // picks the largest separator <= key, and -1 would win it and select a
          // child that does not exist (decision A5 (8), implementation_style
          // 11.5). All-ones is the matching child sentinel, and it is
          // unreachable because the pad key is never selected.
          keys[entry]  = molt_key_pad<vertex_t>;
          child[entry] = std::numeric_limits<child_t>::max();
        }
      }

      if (lane_id == 0) {
        next_min[level_min_base[i] + j] = cur_min[child_min_base[i] + first];
      }
    }

    idx += gridDim.x * (blockDim.x / raft::warp_size());
  }
}

/**
 * @brief Build a MOLT graph from a compressed adjacency.
 *
 * Takes the output of detail::sort_and_compress_edgelist() and consumes it, so
 * the pool never coexists with the edge list it was built from. Both outputs are
 * used and neither is optional: @p offsets supplies every degree and every
 * edge's rank within its vertex, and @p minors is the array the leaves are
 * filled from.
 *
 * Stages, matching docs/WT-CSR_blueprint_v1/WT-CSR_implementation:
 *
 *   S2  shape per vertex, a pure function of its degree
 *   S3  a rank per vertex within its own size class, then its unit
 *   S4  descriptors, arithmetic only
 *   S5  leaves
 *   S6  index nodes, bottom-up, one launch per level
 *
 * @return `(descriptors, pool)`. `descriptors[v]` locates vertex v; the pool
 * holds every leaf and index node, numbered per class (decision B2).
 */
template <typename vertex_t, typename edge_t>
std::tuple<rmm::device_uvector<molt_descriptor_t>, molt_pool_t<vertex_t, edge_t>> build_molt(
  raft::handle_t const& handle,
  rmm::device_uvector<edge_t>&& offsets,
  rmm::device_uvector<vertex_t>&& minors,
  vertex_t num_vertices,
  bool inline_low_degree = false,
  bool partition         = false,
  bool iceberg           = false,
  bool sector            = false)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const num_majors = static_cast<size_t>(num_vertices);

  CUGRAPH_EXPECTS(offsets.size() == num_majors + 1,
                  "Invalid input argument: offsets.size() != num_vertices + 1.");

  raft::device_span<edge_t const> offsets_view(offsets.data(), offsets.size());

  // 1. S2. shape per vertex. One transform into four arrays rather than four
  //    transforms, because molt_shape_of walks the level chain and there is no
  //    reason to walk it four times.
  rmm::device_uvector<edge_t> num_leaves(num_majors + 1, handle.get_stream());
  rmm::device_uvector<edge_t> num_internal(num_majors + 1, handle.get_stream());
  rmm::device_uvector<uint8_t> height(num_majors + 1, handle.get_stream());
  rmm::device_uvector<uint8_t> size_class(num_majors + 1, handle.get_stream());

  thrust::transform(handle.get_thrust_policy(),
                    thrust::make_counting_iterator(vertex_t{0}),
                    thrust::make_counting_iterator(num_vertices + 1),
                    thrust::make_zip_iterator(num_leaves.begin(),
                                              num_internal.begin(),
                                              height.begin(),
                                              size_class.begin()),
                    molt_shape_field_t<vertex_t, edge_t>{
                      offsets_view, num_vertices, inline_low_degree, partition});

  raft::device_span<edge_t const> num_leaves_view(num_leaves.data(), num_leaves.size());
  raft::device_span<edge_t const> num_internal_view(num_internal.data(), num_internal.size());
  raft::device_span<uint8_t const> size_class_view(size_class.data(), size_class.size());

  // 2. S3. one rank per vertex per class, plus the internal-node rank. Sibling
  //    of compute_leaf_offsets() (leaf_utils.cuh:117), which is this scan for the
  //    single-block-size case; the classes have independent unit numbering
  //    (decision B2), so they need independent scans. Consolidation: none in the
  //    useful direction — WT-CSR could call the one-class case, but that would
  //    make the baseline depend on the thing it measures
  //    (implementation_style 11.7).
  //
  //    The entry at num_vertices holds each class's total, which is what makes a
  //    scan of num_vertices + 1 the right length: the same padding trick
  //    leaf_count_t uses, and it saves a separate reduction per class.
  auto const scan_last = thrust::make_counting_iterator(num_vertices + 1);

  // NOTE 2026-10-02: one vector of scans rather than three named ones and a
  // pointer table over them. The loop below was already written over
  // molt_num_size_classes; only the declarations counted the ladder.
  // ORIGINAL: rank_class_0 / rank_class_1 / rank_class_2, and
  //   rmm::device_uvector<edge_t>* const ranks[...] = {&rank_class_0, ...};
  std::vector<rmm::device_uvector<edge_t>> rank_class;
  rank_class.reserve(molt_num_size_classes);
  for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
    rank_class.emplace_back(num_majors + 1, handle.get_stream());
  }

  rmm::device_uvector<edge_t> rank_internal(num_majors + 1, handle.get_stream());
  rmm::device_uvector<edge_t> leaf_offsets(num_majors + 1, handle.get_stream());

  for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
    thrust::transform_exclusive_scan(
      handle.get_thrust_policy(),
      thrust::make_counting_iterator(vertex_t{0}),
      scan_last,
      rank_class[c].begin(),
      molt_class_block_count_t<vertex_t, edge_t>{num_leaves_view, size_class_view, num_vertices, c},
      edge_t{0},
      thrust::plus<edge_t>{});
  }

  thrust::exclusive_scan(handle.get_thrust_policy(),
                         num_internal.begin(),
                         num_internal.end(),
                         rank_internal.begin(),
                         edge_t{0});

  // leaves of every class, in vertex order. This one is not a class rank: it is
  // the S5 work list, and it doubles as the base of each vertex's run in
  // `leaf_min`, which S6 reads as its bottom level.
  thrust::exclusive_scan(handle.get_thrust_policy(),
                         num_leaves.begin(),
                         num_leaves.end(),
                         leaf_offsets.begin(),
                         edge_t{0});

  // 3. the class layout, which needs the totals on the HOST because they are
  //    allocation sizes. The one unavoidable synchronisation in the build,
  //    and the same one expand_sparse_offsets() performs for the same reason
  //    (misc_utils.cuh:103). Batched into a single copy so it costs one bubble
  //    rather than one per class.
  //
  // NOTE 2026-10-02: totals indexed BY CLASS, with the internal-node total
  // last, which is what molt_class_layout now takes. The old order was
  // (128 B, internal, 64 B, 32 B), a positional convention that had to be
  // read off the call to be understood and could not express a fourth class.
  // ORIGINAL: edge_t totals[4], filled from rank_class_2 / rank_internal /
  // rank_class_1 / rank_class_0 in that order.
  edge_t totals[molt_num_size_classes]{};
  edge_t total_internal{};
  for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
    raft::update_host(&totals[c], rank_class[c].data() + num_majors, 1, handle.get_stream());
  }
  raft::update_host(&total_internal, rank_internal.data() + num_majors, 1, handle.get_stream());
  handle.sync_stream();

  molt_unit_t leaves_by_class[molt_num_size_classes]{};
  for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
    leaves_by_class[c] = static_cast<molt_unit_t>(totals[c]);
  }

  auto const layout = molt_class_layout<vertex_t, edge_t>(
    leaves_by_class, static_cast<molt_unit_t>(total_internal));

  // The allocator's one runtime obligation: a unit index is stored in an index
  // node's child field and in a descriptor's root field, and the narrower of the
  // two is the ceiling. Checked per class because each class numbers its own
  // units from 0, so it is three separate ceilings, not one
  // (molt_pool_limits_t, requirements 49h).
  auto constexpr max_unit = molt_pool_limits_t<vertex_t, edge_t>::max_unit;
  for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
    CUGRAPH_EXPECTS(layout.units[c] <= max_unit,
                    "Invalid input argument: the graph needs more pool units than a unit index "
                    "can address for this instantiation.");
  }

  // 4. S3, second half. Rank to unit, both members at once because a descriptor
  //    needs both and neither is worth a second pass.
  rmm::device_uvector<molt_unit_t> leaf_unit(num_majors, handle.get_stream());
  rmm::device_uvector<molt_unit_t> internal_unit(num_majors, handle.get_stream());

  // NOTE 2026-10-02: the functor is filled field by field rather than built
  // from a positional brace list, because its class spans are now an array and
  // a nested brace list would have to name exactly as many elements as the
  // ladder has. ORIGINAL: three spans passed positionally.
  molt_unit_pair_t<vertex_t, edge_t> unit_pair{};
  for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
    unit_pair.rank_class[c] =
      raft::device_span<edge_t const>(rank_class[c].data(), rank_class[c].size());
  }
  unit_pair.rank_internal =
    raft::device_span<edge_t const>(rank_internal.data(), rank_internal.size());
  unit_pair.size_class = size_class_view;
  unit_pair.layout     = layout;

  thrust::transform(handle.get_thrust_policy(),
                    thrust::make_counting_iterator(vertex_t{0}),
                    thrust::make_counting_iterator(num_vertices),
                    thrust::make_zip_iterator(leaf_unit.begin(), internal_unit.begin()),
                    unit_pair);

  for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
    rank_class[c].resize(0, handle.get_stream());
    rank_class[c].shrink_to_fit(handle.get_stream());
  }

  raft::device_span<molt_unit_t const> leaf_unit_view(leaf_unit.data(), leaf_unit.size());
  raft::device_span<molt_unit_t const> internal_unit_view(internal_unit.data(),
                                                          internal_unit.size());

  // 5. S4. descriptors
  rmm::device_uvector<molt_descriptor_t> descriptors(num_majors, handle.get_stream());

  thrust::transform(handle.get_thrust_policy(),
                    thrust::make_counting_iterator(vertex_t{0}),
                    thrust::make_counting_iterator(num_vertices),
                    descriptors.begin(),
                    molt_descriptor_of_t<vertex_t, edge_t>{
                      offsets_view,
                      raft::device_span<vertex_t const>(minors.data(), minors.size()),
                      num_internal_view,
                      raft::device_span<uint8_t const>(height.data(), height.size()),
                      size_class_view,
                      leaf_unit_view,
                      internal_unit_view,
                      inline_low_degree});

  // 6. the pool. Allocated after the counts and never resized, since a static
  //    build knows exactly what it needs (decision A8).
  molt_pool_t<vertex_t, edge_t> pool(handle, layout);
  auto pool_view = pool.view();

  // 7. S5. leaves. The owner of each leaf, and one minimum key per leaf for S6
  //    to consume as its bottom level.
  raft::device_span<edge_t const> leaf_offsets_view(leaf_offsets.data(), leaf_offsets.size());

  auto leaf_owners = expand_sparse_offsets(leaf_offsets_view, vertex_t{0}, handle.get_stream());
  auto const num_leaves_total = leaf_owners.size();

  rmm::device_uvector<vertex_t> leaf_min(num_leaves_total, handle.get_stream());

  raft::device_span<uint8_t const> height_view(height.data(), height.size());

  if (num_leaves_total > 0) {
    raft::grid_1d_warp_t update_grid(num_leaves_total,
                                     molt_fill_leaves_block_size,
                                     handle.get_device_properties().maxGridSize[0]);

    molt_fill_leaves<vertex_t, edge_t>
      <<<update_grid.num_blocks, update_grid.block_size, 0, handle.get_stream()>>>(
        pool_view,
        offsets_view,
        raft::device_span<vertex_t const>(minors.data(), minors.size()),
        raft::device_span<vertex_t const>(leaf_owners.data(), leaf_owners.size()),
        leaf_offsets_view,
        leaf_unit_view,
        size_class_view,
        height_view,
        raft::device_span<vertex_t>(leaf_min.data(), leaf_min.size()));

    // S5b. Requirement 136. A SECOND launch over the same work list, and the
    // separation is not incidental: a thread claims a slot by finding a pad in
    // it, so every block of a vertex must already be padded before any thread may
    // claim anything in any of them. Within one launch there is no such ordering.
    if (partition) {
      rmm::device_uvector<uint32_t> escaped(1, handle.get_stream());
      RAFT_CUDA_TRY(cudaMemsetAsync(escaped.data(), 0, sizeof(uint32_t), handle.get_stream()));

      molt_place_partitioned<vertex_t, edge_t>
        <<<update_grid.num_blocks, update_grid.block_size, 0, handle.get_stream()>>>(
          pool_view,
          offsets_view,
          raft::device_span<vertex_t const>(minors.data(), minors.size()),
          raft::device_span<vertex_t const>(leaf_owners.data(), leaf_owners.size()),
          leaf_offsets_view,
          leaf_unit_view,
          height_view,
          escaped.data(),
          iceberg,
          sector);
      RAFT_CHECK_CUDA(handle.get_stream());

      uint32_t host_escaped = 0;
      raft::update_host(&host_escaped, escaped.data(), 1, handle.get_stream());
      handle.sync_stream();

      // Loud rather than silent. An escaped key is a key the structure would
      // report absent, and there is no correct-but-slower reading of it — so this
      // fails the build instead of degrading the graph. The cyclic cascade makes
      // it unreachable unless a run holds fewer slots than its vertex has keys,
      // which would be a geometry bug, so this reads as an assertion.
      CUGRAPH_EXPECTS(host_escaped == 0,
                      "MOLT partitioned build: a key could not be placed anywhere in its "
                      "vertex's run, so the run is smaller than the vertex's degree. Check "
                      "molt_bucket_load against molt_partition_buckets.");
    }
  }

  // The edge list is consumed here rather than at the return, so the level loop
  // below never holds the pool and the adjacency at the same time (style 2.2).
  minors.resize(0, handle.get_stream());
  minors.shrink_to_fit(handle.get_stream());
  offsets.resize(0, handle.get_stream());
  offsets.shrink_to_fit(handle.get_stream());

  // 8. S6. index nodes. Only vertices taller than one level have any, and there
  //    are few of them, so the levels run over a compacted list. thrust::copy_if
  //    reports its own output size, which is the only place the active count is
  //    needed.
  rmm::device_uvector<vertex_t> active(num_majors, handle.get_stream());

  // `num_internal > 0`, not `height > 1`, and requirement 136 is why. A
  // partitioned vertex carries height 31 as a marker but owns no index nodes, so
  // the old predicate would enlist it for a level loop with no work — and would
  // drag `max_height` up to 31, running 30 empty levels over every graph that
  // partitioned anything. The node count is the honest test: it is exactly "does
  // this vertex have index nodes to build", and it excludes height 1 identically.
  auto active_last = thrust::copy_if(
    handle.get_thrust_policy(),
    thrust::make_counting_iterator(vertex_t{0}),
    thrust::make_counting_iterator(num_vertices),
    active.begin(),
    [num_internal = num_internal_view] __device__(vertex_t v) {
      return num_internal[v] > edge_t{0};
    });

  active.resize(static_cast<size_t>(thrust::distance(active.begin(), active_last)),
                handle.get_stream());

  if (active.size() > 0) {
    auto const n_active = active.size();

    // Per-vertex level state, all indexed by position in `active`:
    //
    //   emitted         internal nodes of this vertex already written, which is
    //                   also the vertex-relative index of the next one
    //   child_base      vertex-relative index of the first node of the level
    //                   BELOW; unused while that level is the leaves
    //   child_count     nodes in the level below
    //   child_min_base  where that level's minima start in `cur_min`
    //   level_count     nodes this level will emit, 0 once the vertex is done
    //   level_min_base  where this level's minima go in `next_min`
    rmm::device_uvector<edge_t> emitted(n_active, handle.get_stream());
    rmm::device_uvector<edge_t> child_base(n_active, handle.get_stream());
    rmm::device_uvector<edge_t> child_count(n_active, handle.get_stream());
    rmm::device_uvector<edge_t> child_min_base(n_active, handle.get_stream());
    rmm::device_uvector<edge_t> level_count(n_active, handle.get_stream());
    rmm::device_uvector<edge_t> level_min_base(n_active, handle.get_stream());
    rmm::device_uvector<edge_t> internal_offsets(n_active + 1, handle.get_stream());

    thrust::fill(handle.get_thrust_policy(), emitted.begin(), emitted.end(), edge_t{0});
    thrust::fill(handle.get_thrust_policy(), child_base.begin(), child_base.end(), edge_t{0});

    // the bottom level is the leaves, so it is the vertex's leaf run in
    // `leaf_min`, indexed exactly as S5 wrote it
    thrust::gather(handle.get_thrust_policy(),
                   active.begin(),
                   active.end(),
                   num_leaves.begin(),
                   child_count.begin());
    thrust::gather(handle.get_thrust_policy(),
                   active.begin(),
                   active.end(),
                   leaf_offsets.begin(),
                   child_min_base.begin());

    // the whole internal range of every active vertex, expanded once. Every
    // level indexes into this same list, which is what removes the per-level
    // compaction and its synchronisation.
    thrust::transform_exclusive_scan(
      handle.get_thrust_policy(),
      thrust::make_counting_iterator(size_t{0}),
      thrust::make_counting_iterator(n_active + 1),
      internal_offsets.begin(),
      molt_active_internal_count_t<vertex_t, edge_t>{
        raft::device_span<vertex_t const>(active.data(), active.size()), num_internal_view},
      edge_t{0},
      thrust::plus<edge_t>{});

    auto node_owners = expand_sparse_offsets(
      raft::device_span<edge_t const>(internal_offsets.data(), internal_offsets.size()),
      edge_t{0},
      handle.get_stream());

    // Minima ping-pong between two buffers. `leaf_min` is the first and is large
    // enough for every level, since ceil(L / fanout) <= L. The second holds one
    // level, which is at most one node per fanout leaves plus one per vertex,
    // because each vertex rounds up independently.
    rmm::device_uvector<vertex_t> other_min(
      num_leaves_total / static_cast<size_t>(geometry::fanout) + n_active + 1,
      handle.get_stream());

    auto* cur_min  = &leaf_min;
    auto* next_min = &other_min;

    // The tallest tree bounds the loop, and the descriptor's height field bounds
    // that (molt_descriptor_t::max_height_needed, so at most 20 iterations). A
    // vertex whose level_count has reached 0 contributes nothing to the remaining
    // iterations, so an overestimate costs empty warps and not correctness.
    //
    // thrust::reduce returns to the host and therefore synchronises. It buys the
    // loop bound, which is worth one bubble: the alternative is a host read of
    // the active count after every level, which is up to 20 of them.
    // The partitioned marker is not a height and must not bound this loop; see
    // molt_index_height_t (requirement 136).
    auto const max_height = thrust::transform_reduce(handle.get_thrust_policy(),
                                                     height.begin(),
                                                     height.end(),
                                                     molt_index_height_t{},
                                                     uint8_t{0},
                                                     thrust::maximum<uint8_t>{});

    raft::grid_1d_warp_t update_grid(node_owners.size(),
                                     molt_build_level_block_size,
                                     handle.get_device_properties().maxGridSize[0]);

    for (uint32_t level = 1; level < static_cast<uint32_t>(max_height); ++level) {
      // nodes this level emits, and where their minima go
      thrust::transform(handle.get_thrust_policy(),
                        thrust::make_counting_iterator(size_t{0}),
                        thrust::make_counting_iterator(n_active),
                        level_count.begin(),
                        molt_level_count_t<edge_t>{
                          raft::device_span<edge_t const>(child_count.data(), child_count.size()),
                          static_cast<edge_t>(geometry::fanout)});

      thrust::exclusive_scan(handle.get_thrust_policy(),
                             level_count.begin(),
                             level_count.end(),
                             level_min_base.begin(),
                             edge_t{0});

      molt_build_level<vertex_t, edge_t>
        <<<update_grid.num_blocks, update_grid.block_size, 0, handle.get_stream()>>>(
          pool_view,
          raft::device_span<vertex_t const>(active.data(), active.size()),
          raft::device_span<edge_t const>(node_owners.data(), node_owners.size()),
          raft::device_span<edge_t const>(internal_offsets.data(), internal_offsets.size()),
          leaf_unit_view,
          internal_unit_view,
          raft::device_span<edge_t const>(emitted.data(), emitted.size()),
          raft::device_span<edge_t const>(child_base.data(), child_base.size()),
          raft::device_span<edge_t const>(child_count.data(), child_count.size()),
          raft::device_span<edge_t const>(child_min_base.data(), child_min_base.size()),
          raft::device_span<edge_t const>(level_count.data(), level_count.size()),
          raft::device_span<edge_t const>(level_min_base.data(), level_min_base.size()),
          raft::device_span<vertex_t const>(cur_min->data(), cur_min->size()),
          raft::device_span<vertex_t>(next_min->data(), next_min->size()),
          level == 1);

      thrust::for_each(
        handle.get_thrust_policy(),
        thrust::make_counting_iterator(size_t{0}),
        thrust::make_counting_iterator(n_active),
        molt_level_advance_t<edge_t>{
          raft::device_span<edge_t>(emitted.data(), emitted.size()),
          raft::device_span<edge_t>(child_base.data(), child_base.size()),
          raft::device_span<edge_t>(child_count.data(), child_count.size()),
          raft::device_span<edge_t>(child_min_base.data(), child_min_base.size()),
          raft::device_span<edge_t const>(level_count.data(), level_count.size()),
          raft::device_span<edge_t const>(level_min_base.data(), level_min_base.size())});

      std::swap(cur_min, next_min);
    }
  }

  return std::make_tuple(std::move(descriptors), std::move(pool));
}

}  // namespace detail
}  // namespace cugraph
