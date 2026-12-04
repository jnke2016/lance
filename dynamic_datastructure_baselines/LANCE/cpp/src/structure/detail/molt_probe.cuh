/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The MOLT read path: the three operations of requirements 50-52, warp
 * cooperative, plus the batch launches the tests and the checkers need. Part D
 * of docs/WT-CSR_blueprint_v1/WT-CSR_implementation.
 *
 *   molt_lookup   is one key present?      h fetches down the index (50, 50b)
 *   molt_degree   how many neighbours?     the descriptor, nothing else (51)
 *   molt_range    every neighbour          consecutive leaf run (52)
 *
 * The walks are fixed, not a flag. Lookup descends the index. Scan walks the
 * consecutive leaf run (body_run). Lookup used to offer a body search and it
 * lost to the descent on every graph and both metrics (50b). C6 is a claim
 * about the SCAN.
 *
 * The three device functions are the API the rest of the system calls; the host
 * wrappers at the bottom exist because a test needs a launch, and because
 * molt_extract_adjacency() is the oracle stage S8 check 3 is written against.
 *
 * PRECONDITION on the warp-cooperative forms — molt_lookup, molt_range and
 * molt_emit_leaf — every lane of the warp must call them with the SAME v. A
 * single thread calling molt_lookup deadlocks on the first __ballot_sync. Same
 * contract as the per_v_transform_reduce_e warp kernels, and the reason is the
 * same: a block compare is a warp instruction.
 *
 * TWO DECOMPOSITIONS PER OPERATION, and the batch wrappers choose. Benchmarking
 * against CSR showed the warp-cooperative form losing 3-11x on a batch of
 * lookups for a reason that has nothing to do with the structure: a warp per
 * query caps the queries in flight at the warp count, which is 32x below the
 * thread count. So molt_lookup_thread and molt_emit_leaf_thread answer the same
 * questions with one thread and serial register compares, the dependent-fetch
 * count per query unchanged, and molt_lookup_mode_t selects. Neither form is
 * redundant: the warp version is still the lowest-latency way to answer ONE
 * query, which is what a latency-bound traversal wants. Range has one
 * decomposition (binned); see molt_range_thread_class.
 */

#pragma once

#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_property.hpp>
#include <cugraph/utilities/error.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/std/algorithm>

#include <thrust/distance.h>
#include <thrust/equal.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/partition.h>
#include <thrust/transform.h>
#include <thrust/transform_scan.h>
#include <thrust/tuple.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <tuple>

namespace cugraph {
namespace detail {

static size_t constexpr molt_probe_block_size = 128;

/**
 * @brief Transaction tallies for the partitioned read path. Off by default.
 *
 * What it answers, and none of it is inferable from a clock: how many BUCKETS a
 * level walks before it concludes, how many LEVELS a query visits, and what
 * fraction of the buckets read were FULL — the last being the one that decides
 * whether the walk is the common case or the exception, which matters most for
 * an absent key, since a present one stops the moment it is found.
 *
 * A translation unit opts in by defining MOLT_PROBE_COUNT before including this
 * header; every other TU gets empty inline functions and identical codegen. It
 * is header-only rather than an exported service because this build has no
 * separable compilation, so a `__device__` global cannot be linked across
 * modules: the counters live in whichever TU asked for them and only that TU can
 * read them back. That is why the harness compiles the probe itself instead of
 * calling into the library.
 *
 * ANY TIMING TAKEN WITH THIS ENABLED IS MEANINGLESS. Every bucket read becomes a
 * global atomic, so what remains valid is the transaction COUNT and nothing
 * about how long it took.
 *
 * The thread path only. It is the path the lookup benchmarks measure, and the
 * warp form answers the same question with a different lane assignment, so
 * instrumenting both would tally the same structure twice.
 */
#ifdef MOLT_PROBE_COUNT
namespace molt_count {

// Saturating caps, so a pathological tail lands in the last bin instead of off
// the end of the array.
enum : uint32_t { walk_cap = 8, level_cap = 12 };

/// [found in this level][buckets the level walked], saturating at @p walk_cap.
__device__ unsigned long long walk[2][walk_cap + 1];
/// Level indices actually probed. The sum over this is levels-per-query, and the
/// shape of it is the depth distribution a tiled read path would bin on.
__device__ unsigned long long level[level_cap + 1];
/// Bucket probe outcomes, indexed `molt_bucket_* + 1`: full, miss_stop, hit.
__device__ unsigned long long bucket[3];
/// [key present] over queries that reached the partitioned path.
__device__ unsigned long long query[2];

}  // namespace molt_count

__device__ __forceinline__ void molt_count_bucket(int r)
{
  atomicAdd(&molt_count::bucket[r + 1], 1ull);
}

__device__ __forceinline__ void molt_count_walk(bool hit, uint32_t n)
{
  auto const i = (n > molt_count::walk_cap) ? molt_count::walk_cap : n;
  atomicAdd(&molt_count::walk[hit ? 1 : 0][i], 1ull);
}

__device__ __forceinline__ void molt_count_level(uint32_t i)
{
  atomicAdd(&molt_count::level[(i > molt_count::level_cap) ? molt_count::level_cap : i], 1ull);
}

__device__ __forceinline__ void molt_count_query(bool hit)
{
  atomicAdd(&molt_count::query[hit ? 1 : 0], 1ull);
}
#else
__device__ __forceinline__ void molt_count_bucket(int) {}
__device__ __forceinline__ void molt_count_walk(bool, uint32_t) {}
__device__ __forceinline__ void molt_count_level(uint32_t) {}
__device__ __forceinline__ void molt_count_query(bool) {}
#endif

/**
 * @brief How a batch of lookups is spread over the machine.
 *
 * Not a tuning knob with an obvious default: the two decompositions are good at
 * different things and the measurement says so. See molt_lookup_thread.
 *
 *   warp_per_query    31 idle lanes, one instruction per block compare, the
 *                     lowest latency for a single query
 *   thread_per_query  32x the queries in flight, serial compares in registers
 */
enum class molt_lookup_mode_t {
  warp_per_query,
  thread_per_query,
  level_per_thread,
  // THE FOURTH PATH. Unlike level_per_thread, which allocates a fixed tile of
  // four threads to EVERY query regardless of degree, these two build a work
  // list of (query, level) items and launch one thread per item, so the launch
  // is sized to the actual level work rather than to queries x 4. Two submodes:
  //   true_level_uncapped: one thread per level, no cap. A query with L levels
  //                        emits L items; a batch with S total levels launches S
  //                        threads (processed in occupancy waves).
  //   true_level_capped:   like level_per_thread's ceiling (<= molt_lookup_tile
  //                        threads/query, striding past the cap) but packed, so a
  //                        one-level query emits one item, not four.
  true_level_uncapped,
  true_level_capped
};

/**
 * @brief Lanes per query in the level_per_thread lookup: ONE THREAD PER LEVEL.
 *
 * THE WORK ID IS (query, level) AND IT IS COMPUTED, NOT LOOKED UP. Thread t owns
 * work id t, so `q = t / tile` and `l = t % tile` with no prefix sum, no work
 * list and no binning. A lookup batch is consumed exactly once, so a pass to
 * build a list of (query, level) pairs would have to read every query's
 * descriptor just to learn its level count — the same random 16 B read the
 * lookup itself makes — and could never amortise it. The scan is the opposite
 * case and does materialise its list; see molt_extract_adjacency.
 *
 * FOUR, so a warp holds 8 queries and still issues 32 independent requests.
 * That is the same memory-level parallelism thread-per-query has, which is what
 * warp-per-bucket gave away in PageRank by putting one request in flight per
 * warp. Idle lanes on a shallow vertex cost nothing measurable here: the kernel
 * this replaces runs at 8.5% of SM throughput, so there is no issue slot being
 * competed for. Levels past the tile take a second round on the same lanes.
 */
inline constexpr uint32_t molt_lookup_tile = 4;

/**
 * @brief Largest leaf size class the binned range hands to a single thread.
 *
 * Scan is always this split: short rows to one thread, the rest to a warp.
 * `thread_class` is the cut. Class 0 is 7 keys at (v32,e32), class 1 is 15,
 * class 2 is 31.
 *
 *   0  thread gets 7-key leaves only; warp gets 15, 31, and taller.
 *   1  thread gets 7- and 15-key leaves; warp gets 31-key and taller.
 *   2  production. Thread gets every height-1 leaf (7/15/31); warp gets height >= 2 only.
 *
 * MOLT_BENCH, body-run, R-MAT s27: 37.7 / 33.6 / 32.5 ms for 0 / 1 / 2. 2 is
 * usually fastest. 1 is about 3% behind on that row. 0 is the conservative
 * 7-key-only cut. Uniform d16 is the case 2 exists for (degree 16 is a class-2
 * leaf): 3.8 ms vs 17 ms for 0 and 1.
 *
 * NOTE: warp_per_vertex (one warp per row, no partition) was dropped. On a
 * height-1 row a warp of 32 lanes emitting 7-15 keys leaves most lanes idle.
 * Same sweep, R-MAT s27: all-warp 144 ms vs binned 32 ms. The large bin of
 * this split still uses a warp; what went away is launching that for every
 * vertex.
 */
static uint32_t constexpr molt_range_thread_class = 2;

/**
 * @brief Blocks for a warp-per-item kernel, sized to the DEVICE and not the work.
 *
 * Deliberately not `raft::grid_1d_warp_t`, which is what the build stages use.
 * That helper sizes the grid to the work, and at a warp per item it therefore
 * launches one block per four items — 2.1 M blocks for 8.4 M lookups, against the
 * 32 k a thread-per-query CSR kernel launches for the same queries. The
 * grid-stride loop in each kernel below already handles a grid smaller than the
 * work, so the only thing the large grid buys is block scheduling.
 *
 * Measured, not assumed: capping at 8 blocks per SM raised lookup throughput
 * from 980 to 4 000-6 000 M queries/s on every graph in MOLT_BENCH, a 4-6x
 * difference from this one line. The remaining gap to CSR is the warp-per-query
 * decomposition itself, which is a different fix (see the bench's header).
 *
 * FOR UNIFORM WORK PER ITEM ONLY, and the range kernel is the counter-example
 * that fixes the rule. A lookup costs the same everywhere, so a warp taking many
 * of them serially loses nothing. A range does not: a warp that lands on hubs
 * becomes a straggler, and capping the grid took the R-MAT scale 22 scan from
 * 6.2 ms to 8.3 ms while improving scale 16. So the large-bin range launch
 * keeps the work-sized grid and lets the scheduler spread the hubs.
 */
inline size_t molt_probe_num_blocks(raft::handle_t const& handle, size_t num_items)
{
  auto const warps_per_block = molt_probe_block_size / raft::warp_size();
  auto const work_blocks     = (num_items + warps_per_block - 1) / warps_per_block;
  auto const device_blocks =
    static_cast<size_t>(handle.get_device_properties().multiProcessorCount) * 8;

  return std::min(work_blocks, device_blocks);
}

// ---------------------------------------------------------------------------
// warp primitives
// ---------------------------------------------------------------------------

// FIXME: __reduce_max_sync / __reduce_min_sync (SM 80) would do each of these in
// one instruction, but only for 32-bit unsigned operands, so they cover
// (v32,e32) and not (v64,e64). A butterfly is five shuffles either way and is
// entirely in registers behind a 400-cycle node fetch, which is the trade
// decision A5 (8) already accepted for unordered separators. Revisit only if
// profiling_requirements P14 shows the descent is instruction bound.
template <typename T>
__device__ T molt_warp_max(T value)
{
  for (int offset = raft::warp_size() / 2; offset > 0; offset /= 2) {
    value = cuda::std::max(value, __shfl_xor_sync(raft::warp_full_mask(), value, offset));
  }
  return value;
}

template <typename T>
__device__ T molt_warp_min(T value)
{
  for (int offset = raft::warp_size() / 2; offset > 0; offset /= 2) {
    value = cuda::std::min(value, __shfl_xor_sync(raft::warp_full_mask(), value, offset));
  }
  return value;
}

/**
 * @brief Exclusive prefix sum of @p value across the warp; @p total gets the sum.
 *
 * The body emit needs every leaf's output offset BEFORE it writes any of them,
 * because an offset that depends on the previous leaf's popcount is a
 * loop-carried dependency and serialises the run (see molt_range). Five shuffles
 * buy that, in registers, once per 32 leaves.
 */
__device__ inline uint32_t molt_warp_exclusive_scan(uint32_t value,
                                                    uint32_t lane,
                                                    uint32_t* total)
{
  auto const full = raft::warp_full_mask();

  auto sum = value;
  for (int offset = 1; offset < raft::warp_size(); offset <<= 1) {
    auto const other = __shfl_up_sync(full, sum, offset);
    if (lane >= static_cast<uint32_t>(offset)) { sum += other; }
  }

  *total = __shfl_sync(full, sum, raft::warp_size() - 1);
  return sum - value;
}

/**
 * @brief The slot of the child that owns @p key, or -1 if @p key is below the node.
 *
 * An ARGMAX, not a "last lane that passed". Separators are unordered in slot
 * order after a split (decision A5 (8)), so the child is the lane holding the
 * LARGEST separator <= key, which has nothing to do with its position.
 *
 * @p separator is this lane's separator, already in a register; the caller holds
 * the whole node so that a walk reads it once instead of once per child.
 *
 * No sentinel test appears here and that is the point of the pad being max()
 * rather than invalid_vertex_id (A5 (7)): `separator <= key` is false for a pad
 * on its own, so the hottest predicate in the structure carries no special case.
 */
template <typename vertex_t>
__device__ int molt_select_child(vertex_t separator, vertex_t key, uint32_t lane, size_t fanout)
{
  auto const eligible = (lane < fanout) && (separator <= key);
  auto const best     = molt_warp_max(eligible ? separator : std::numeric_limits<vertex_t>::min());
  auto const winners  = __ballot_sync(raft::warp_full_mask(), eligible && separator == best);

  return (winners == 0) ? -1 : (__ffs(winners) - 1);
}

/**
 * @brief The slot of the live child with the smallest separator not in @p visited.
 *
 * Called `fanout` times to walk a node's children in ASCENDING key order, which
 * slot order does not supply (item 5, 45a). The alternative the requirements
 * name is an in-register bitonic sort of the <=16 live separators; a selection
 * loop is used instead because it needs no exchange network, reuses the reducer
 * the descent already has, and its cost is the same order behind one node fetch.
 *
 * @p visited also makes EQUAL separators safe: two children can share a
 * separator when one key is repeated across a leaf boundary, and marking the
 * chosen slot is what stops the walk from returning the same child forever.
 */
template <typename vertex_t>
__device__ int molt_next_child(vertex_t separator, uint32_t visited, uint32_t lane, size_t fanout)
{
  auto const eligible = (lane < fanout) && (separator != molt_key_pad<vertex_t>) &&
                        !((visited >> lane) & uint32_t{1});
  auto const best    = molt_warp_min(eligible ? separator : molt_key_pad<vertex_t>);
  auto const winners = __ballot_sync(raft::warp_full_mask(), eligible && separator == best);

  return (winners == 0) ? -1 : (__ffs(winners) - 1);
}

// ---------------------------------------------------------------------------
// body run (50, 52-52e)
// ---------------------------------------------------------------------------

// The consecutive 128 B leaf interval of a height >= 2 vertex. Recovered from
// the frozen root slot when size_class == 3, otherwise from the min child unit
// down to the leaves (52a / 52d). Address min, not separator min: after a
// shuffle of node slots the children are the same units in a different order.
struct molt_body_t {
  molt_unit_t base{};
  uint32_t n{};
};

template <typename vertex_t, typename edge_t>
__device__ molt_unit_t molt_body_end(molt_unit_t base, uint32_t body_n)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  return base + static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class)) *
                  static_cast<molt_unit_t>(body_n);
}

template <typename vertex_t, typename edge_t>
__device__ bool molt_child_is_pad(typename molt_geometry_t<vertex_t, edge_t>::child_t child)
{
  using child_t = typename molt_geometry_t<vertex_t, edge_t>::child_t;
  return child == std::numeric_limits<child_t>::max();
}

template <typename vertex_t, typename edge_t>
__device__ bool molt_unit_in_body(molt_unit_t unit, molt_unit_t base, uint32_t body_n)
{
  return (unit >= base) && (unit < molt_body_end<vertex_t, edge_t>(base, body_n));
}

template <typename vertex_t, typename edge_t>
__device__ molt_unit_t molt_min_child_unit_warp(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                               molt_unit_t unit,
                                               uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const u   = (lane < geometry::fanout) ? static_cast<molt_unit_t>(pool.node_child(unit)[lane])
                                             : std::numeric_limits<molt_unit_t>::max();
  return molt_warp_min(u);
}

template <typename vertex_t, typename edge_t>
__device__ uint32_t molt_intact_body_n(uint64_t degree)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  return static_cast<uint32_t>((degree + geometry::max_slots - 1) / geometry::max_slots);
}

/// Min leaf unit and leaf count over the whole index, not one subtree.
/// molt_body_of_warp's intact path walks only the min-child spine, so at
/// height >= 3 `base` is one subtree and `n = ceil(degree/31)` is the whole
/// vertex — the frozen interval then covers the wrong units.
template <typename vertex_t, typename edge_t>
__device__ molt_body_t molt_leaf_span_warp(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                          uint64_t locator,
                                          uint32_t lane)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  using child_t         = typename geometry::child_t;
  auto constexpr fanout = geometry::fanout;
  auto const height     = molt_height(locator);

  molt_unit_t stack_unit[molt_descriptor_t::max_height_needed];
  uint32_t stack_slot[molt_descriptor_t::max_height_needed];

  int top       = 0;
  auto level    = height;
  stack_unit[0] = molt_root(locator);
  stack_slot[0] = 0;

  child_t child{};
  bool reload = true;
  molt_unit_t base = std::numeric_limits<molt_unit_t>::max();
  uint32_t n       = 0;

  while (true) {
    if (reload) {
      auto const unit = stack_unit[top];
      child =
        (lane < fanout) ? pool.node_child(unit)[lane] : std::numeric_limits<child_t>::max();
      reload = false;
    }

    auto const slot = static_cast<int>(stack_slot[top]++);
    if (slot >= static_cast<int>(fanout)) {
      if (top == 0) { break; }
      --top;
      ++level;
      reload = true;
      continue;
    }

    auto const u = static_cast<molt_unit_t>(__shfl_sync(raft::warp_full_mask(), child, slot));
    if (molt_child_is_pad<vertex_t, edge_t>(static_cast<child_t>(u))) { continue; }

    if (level == 2) {
      if (lane == 0) {
        if (u < base) { base = u; }
        ++n;
      }
    } else {
      ++top;
      --level;
      stack_unit[top] = u;
      stack_slot[top] = 0;
      reload          = true;
    }
  }
  base = __shfl_sync(raft::warp_full_mask(), base, 0);
  n    = __shfl_sync(raft::warp_full_mask(), n, 0);
  if (n == 0) { return molt_body_t{}; }
  return molt_body_t{base, n};
}

/**
 * @brief One-thread twin of molt_leaf_span_warp, for the per-vertex plan.
 *
 * Exists because `molt_intact_body_n` cannot be used once DELETE exists. That
 * function reads the leaf count off the degree, which is only the same number
 * while every leaf but the last is full — true of anything build produces, and
 * false the moment a key is erased from a height >= 2 vertex. Feeding a plan the
 * smaller count freezes a body run that does not cover the vertex's own leaves,
 * and the leaves outside it are then neither in the body nor in the overflow
 * tree: read as absent, still counted in the degree.
 *
 * Counts what is actually there instead: every non-pad child at level 2, plus
 * their minimum unit. One node read per index node, and the index of a height-2
 * vertex is one node.
 */
template <typename vertex_t, typename edge_t>
__device__ molt_body_t molt_leaf_span_thread(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                             uint64_t locator,
                                             uint32_t skip_back = 0)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  using child_t         = typename geometry::child_t;
  auto constexpr fanout = static_cast<uint32_t>(geometry::fanout);

  molt_unit_t stack_unit[molt_descriptor_t::max_height_needed];
  uint32_t stack_slot[molt_descriptor_t::max_height_needed];

  int top       = 0;
  auto level    = molt_height(locator);
  stack_unit[0] = molt_root(locator);
  stack_slot[0] = 0;

  auto base = std::numeric_limits<molt_unit_t>::max();
  uint32_t n = 0;

  while (true) {
    auto const unit  = stack_unit[top];
    auto const slot  = stack_slot[top]++;
    auto const limit = (top == 0) ? (fanout - skip_back) : fanout;
    if (slot >= limit) {
      if (top == 0) { break; }
      --top;
      ++level;
      continue;
    }

    auto const child = pool.node_child(unit)[slot];
    if (molt_child_is_pad<vertex_t, edge_t>(static_cast<child_t>(child))) { continue; }
    auto const u = static_cast<molt_unit_t>(child);

    if (level == 2) {
      if (u < base) { base = u; }
      ++n;
    } else {
      ++top;
      --level;
      stack_unit[top] = u;
      stack_slot[top] = 0;
    }
  }

  if (n == 0) { return molt_body_t{}; }
  return molt_body_t{base, n};
}

// 52a / 52d. Warp-cooperative; there is no one-thread form because the only
// caller left is molt_range, and lookup no longer needs the body at all (50b).
template <typename vertex_t, typename edge_t>
__device__ molt_body_t molt_body_of_warp(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                        molt_descriptor_t desc,
                                        uint32_t lane)
{
  using geometry     = molt_geometry_t<vertex_t, edge_t>;
  auto const locator = desc.locator;

  if (molt_has_overflow(locator)) {
    auto const root = molt_root(locator);
    molt_unit_t base{};
    uint32_t n{};
    if (lane == 0) {
      base = static_cast<molt_unit_t>(pool.node_child(root)[geometry::fanout - 1]);
      n    = molt_unpack_body_n(pool.node_keys(root)[geometry::fanout - 1]);
    }
    base = __shfl_sync(raft::warp_full_mask(), base, 0);
    n    = __shfl_sync(raft::warp_full_mask(), n, 0);
    return molt_body_t{base, n};
  }

  auto unit = molt_root(locator);
  for (auto level = molt_height(locator); level > 2; --level) {
    unit = molt_min_child_unit_warp<vertex_t, edge_t>(pool, unit, lane);
  }
  return molt_body_t{molt_min_child_unit_warp<vertex_t, edge_t>(pool, unit, lane),
                     molt_intact_body_n<vertex_t, edge_t>(molt_degree_of(desc))};
}

template <typename vertex_t, typename edge_t>
__device__ molt_body_t molt_overflow_run_of(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                           molt_unit_t root)
{
  using geometry  = molt_geometry_t<vertex_t, edge_t>;
  auto const slot = geometry::fanout - molt_overflow_run_slot_back;
  return molt_body_t{static_cast<molt_unit_t>(pool.node_child(root)[slot]),
                     molt_unpack_ov_height(pool.node_keys(root)[geometry::fanout - 1])};
}

template <typename vertex_t, typename edge_t>
__device__ molt_unit_t molt_ov_root_of(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                      molt_unit_t root)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  return static_cast<molt_unit_t>(
    pool.node_child(root)[geometry::fanout - molt_overflow_run_slot_back]);
}

template <typename vertex_t, typename edge_t>
__device__ uint32_t molt_ov_height_of(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                     molt_unit_t root)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  return molt_unpack_ov_height(pool.node_keys(root)[geometry::fanout - 1]);
}

/**
 * @brief Key @p j of a 16 B chunk, WITHOUT taking the chunk's address.
 *
 * Not a convenience. `reinterpret_cast<vertex_t const*>(&chunk)` — the obvious
 * way to index a uint4 — takes the address of a local, which forces nvcc to give
 * it a stack home: the profiler showed `STL.64 [R1] .. [R1+0x78]`, a 128 B local
 * buffer, 4.19M local stores per launch in EVERY family (the count is identical
 * across graphs, which is what marks it as a fixed per-thread spill rather than
 * data), and 12-17% of all warp stall cycles in `lg_throttle` waiting on the
 * load/store unit those spills were saturating. The loaded leaf was being
 * written to local memory and read back before a single key was compared.
 *
 * Selecting a member instead keeps the chunk in registers. @p j is a
 * compile-time constant at every call site (the loops are `#pragma unroll`), so
 * the ternary chain folds to nothing.
 */
template <typename vertex_t>
__device__ __forceinline__ vertex_t molt_chunk_key(uint4 const& c, uint32_t j)
{
  if constexpr (sizeof(vertex_t) == 4) {
    auto const w = (j == 0) ? c.x : (j == 1) ? c.y : (j == 2) ? c.z : c.w;
    return static_cast<vertex_t>(w);
  } else {
    auto const lo = (j == 0) ? c.x : c.z;
    auto const hi = (j == 0) ? c.y : c.w;
    return static_cast<vertex_t>((static_cast<uint64_t>(hi) << 32) |
                                 static_cast<uint64_t>(lo));
  }
}

/**
 * @brief The slot of the largest separator <= @p key among the first @p n, or -1.
 *
 * The descent's inner loop, and by static instruction count the largest single
 * cost in a lookup above height 1: it runs `fanout` times per level, and a
 * height-2 vertex pays it before the leaf probe has even started. Scalar, it was
 * 16 separate 4 B loads and a two-condition data-dependent branch per slot —
 * more instructions than CSR spends on the WHOLE lookup.
 *
 * Vectorized on the same three grounds as the leaf probe (item 133), and the
 * ground rules are the same too:
 *
 *  - **16 B at a time.** A node is 128 B and its separators are the first 64 B,
 *    so `n / per_vec` whole chunks are always inside the node. The remainder is
 *    scanned scalar rather than over-read, because the slots past @p n on the
 *    ROOT of an overflow vertex are the reserved body and overflow-run slots
 *    (item 41), which hold a live key and a packed count — not pad, so
 *    `sep <= key` would not reject them and a match there is a wrong descent.
 *
 *  - **Branchless.** `best`/`slot` update by predicated move, so there is no
 *    branch in the chain and no early exit to mispredict. There is nothing to
 *    exit early ON: this is a maximum over the eligible slots, not a search.
 *
 * No pad test, matching the descent this replaces. `molt_key_pad` is
 * `numeric_limits<vertex_t>::max()`, so `sep <= key` already rejects a pad slot
 * for every key except max() itself, which is not a vertex id.
 */
template <typename vertex_t>
__device__ int molt_sep_select(vertex_t const* ks, uint32_t n, vertex_t key)
{
  auto constexpr per_vec = static_cast<uint32_t>(sizeof(uint4) / sizeof(vertex_t));

  int slot      = -1;
  vertex_t best = vertex_t{};

  auto const n_vec   = (n / per_vec) * per_vec;
  auto const* vecs   = reinterpret_cast<uint4 const*>(ks);
  for (uint32_t base = 0; base < n_vec; base += per_vec) {
    auto const chunk = vecs[base / per_vec];
#pragma unroll
    for (uint32_t j = 0; j < per_vec; ++j) {
      auto const sep = molt_chunk_key<vertex_t>(chunk, j);
      if ((sep <= key) && ((slot < 0) || (sep > best))) {
        best = sep;
        slot = static_cast<int>(base + j);
      }
    }
  }
  for (uint32_t i = n_vec; i < n; ++i) {
    auto const sep = ks[i];
    if ((sep <= key) && ((slot < 0) || (sep > best))) {
      best = sep;
      slot = static_cast<int>(i);
    }
  }
  return slot;
}

template <typename vertex_t, typename edge_t>
__device__ int molt_ov_select(molt_pool_view_t<vertex_t, edge_t> const& pool,
                              molt_unit_t node,
                              vertex_t key)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  return molt_sep_select<vertex_t>(pool.node_keys(node), geometry::fanout, key);
}

/**
 * @brief One lane per slot, one ballot.
 *
 * No mask, by the padding contract (requirement 134): every dead slot in
 * [0, class_slots) holds `molt_key_pad` = numeric_limits<vertex_t>::max(), which
 * is not a vertex id, so a dead slot cannot match any key a caller may legally
 * ask for. `lane < slots` already keeps the mask word itself out of the ballot.
 *
 * This is what the earlier note here got backwards. It argued the mask AND was
 * free because "the mask shares the block with the keys, so there was no traffic
 * to save" — true about traffic, and beside the point. `leaf_mask` calls
 * `at(size_class, unit)` independently of `leaf_keys`, so the cost was never the
 * bytes; it was a duplicated `chunk_bases` indirection and a second dependent
 * load that every compare waited behind. Profiled at 12.1-12.5% of all warp
 * stall cycles on the height >= 2 families, with the live-mask line at 48 stall
 * samples per instruction, the worst ratio in the kernel.
 */
template <typename vertex_t, typename edge_t>
__device__ bool molt_leaf_has_key(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                 uint32_t size_class,
                                 molt_unit_t unit,
                                 vertex_t key,
                                 uint32_t lane)
{
  using geometry   = molt_geometry_t<vertex_t, edge_t>;
  auto const slots = static_cast<uint32_t>(geometry::class_slots(size_class));
  auto const hit   = (lane < slots) && (pool.leaf_keys(size_class, unit)[lane] == key);
  return __ballot_sync(raft::warp_full_mask(), hit) != 0;
}

/**
 * @brief molt_leaf_has_key when the caller already KNOWS the live count.
 *
 * One load instead of two. The mask is not read at all, for the bound or for the
 * AND, because with @p n_live exact and the prefix dense (requirement 132: erase
 * is swap-with-last) the mask is exactly `partial_mask(n_live)` — so `lane <
 * n_live` is the AND, already computed, in a register.
 *
 * This is the objection in molt_leaf_has_key's comment answered rather than
 * ignored: what cost 5-21% there was making the BOUND depend on a mask load, so
 * the key load's predicate waited on it. A count the caller already holds adds
 * no dependency, and removes the mask load outright.
 *
 * @p n_live must be the exact live count, and callers must clamp it to the
 * class's slot count so a corrupt descriptor cannot read outside the block.
 */
template <typename vertex_t, typename edge_t>
__device__ bool molt_leaf_has_key_n(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                    uint32_t size_class,
                                    molt_unit_t unit,
                                    vertex_t key,
                                    uint32_t lane,
                                    uint32_t n_live)
{
  auto const hit = (lane < n_live) && (pool.leaf_keys(size_class, unit)[lane] == key);
  return __ballot_sync(raft::warp_full_mask(), hit) != 0;
}

/**
 * @brief The packed leaf probe: live prefix only, vectorized, branchless.
 *
 * Item 133. The obvious loop — every slot of the class, a mask test per slot,
 * an early exit — is wrong on all three counts, and the deficit against CSR is
 * instruction count rather than bytes, so all three are worth fixing:
 *
 *  - **Bound by the leaf, not the class.** `molt_live_span` is one past the
 *    highest live slot, so a degree-9 vertex costs 9 compares in a 31-slot
 *    class-2 leaf, not 31. This is the big one: `molt_shape_of` puts a vertex in
 *    the smallest class that fits, but a class-2 leaf holds anything from 16 to
 *    31 keys, and every multi-leaf vertex's tail leaf is partly empty.
 *
 *  - **One AND, not one test per slot.** Matches accumulate into a bit vector
 *    and meet the mask once at the end. Correct with holes, since a match in a
 *    dead slot is a bit the AND drops, and it removes a shift and a test from
 *    the inner loop.
 *
 *  - **16 B at a time.** Every class is a whole number of 16 B chunks and a
 *    block is 32 B aligned, so the chunk holding the last live slot lies wholly
 *    inside the block: the tail is safe to over-read with no bound test, and
 *    over-read words are either dead slots or the mask word, both of which the
 *    AND discards.
 *
 * The early exit stays, but PER CHUNK rather than per slot — one branch every
 * four keys. Dropping it entirely was tried and it costs 10-15% of batch
 * throughput on the large R-MAT families, where leaves are full so the live
 * bound saves nothing and half the queries hit: without the exit a hit scans
 * the whole prefix instead of stopping. At chunk granularity the branch is out
 * of the compare chain and still cuts a hit short (item 133).
 *
 * Correct whatever order the slots are in, since it scans the whole live prefix
 * and never assumes anything about where a key sits.
 */
template <typename vertex_t, typename edge_t>
__device__ bool molt_leaf_scan_thread(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                      uint32_t size_class,
                                      molt_unit_t unit,
                                      vertex_t key,
                                      uint32_t n)
{
  auto constexpr per_vec = static_cast<uint32_t>(sizeof(uint4) / sizeof(vertex_t));
  auto const* vecs = reinterpret_cast<uint4 const*>(pool.leaf_keys(size_class, unit));

  // No liveness AND, and no tail mask either. Dead slots hold molt_key_pad, which
  // the caller has already rejected as a query, so a match in one is impossible
  // rather than merely discarded. And every class is a whole number of 16 B
  // chunks now that the mask word is gone (8/16/32 keys, or 4/8/16 for a 64-bit
  // vertex_t), so the last chunk ends exactly on the last slot and there is
  // nothing past it to exclude — the static_assert in molt_geometry_t is what
  // holds that (requirement 134).
  for (uint32_t base = 0; base < n; base += per_vec) {
    auto const chunk = vecs[base / per_vec];

    bool hit = false;
#pragma unroll
    for (uint32_t j = 0; j < per_vec; ++j) {
      hit |= (molt_chunk_key<vertex_t>(chunk, j) == key);
    }
    if (hit) { return true; }
  }
  return false;
}

/**
 * @brief The mask-free leaf probe: whole class, pad-safe, no dependent load.
 *
 * Requirement 134. This used to derive both its loop bound and its liveness AND
 * from the mask word, which cost 12.1-12.5% of all warp stall cycles on the
 * height >= 2 families. Not because of the bytes — the mask shares the block
 * with the keys — but because `leaf_mask` re-runs `at(size_class, unit)`, so it
 * is a duplicated `chunk_bases` indirection plus a dependent load, and every key
 * compare stalls behind it. The live-mask line profiled at 48 stall samples per
 * instruction, the worst ratio anywhere in the lookup.
 *
 * Both uses go away without either becoming a runtime test:
 *
 *  - **The bound is the class**, a compile-time constant per size class, so the
 *    trip count is known at issue and the loop unrolls. Dead slots cost compares
 *    that the load latency hides: the kernel runs at 3.8% SM throughput with 84%
 *    of its cycles stalled on memory, so the ALU those compares use is idle
 *    anyway. Trading arithmetic for one fewer dependent round trip is the whole
 *    point.
 *
 *  - **`live` is the class's slot mask**, not the leaf's. `partial_mask(slots)`
 *    is a shift and a subtract on a constant, not a load. It exists only to drop
 *    the tail chunk's overshoot: `slots` is 7, 15 or 31, none divisible by the
 *    four keys in a 16 B chunk, so the last chunk reaches one word past the last
 *    slot and that word is the mask. Without this AND a mask word that happened
 *    to equal the key would read as a hit.
 *
 * Liveness itself comes from the padding contract instead: every dead slot holds
 * `molt_key_pad` = numeric_limits<vertex_t>::max(), which is not a vertex id, so
 * it cannot match any key a caller may legally ask for. Callers must reject that
 * one value, which `molt_lookup_thread` and `molt_lookup` do on entry.
 */
template <typename vertex_t, typename edge_t>
__device__ bool molt_leaf_has_key_thread(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                        uint32_t size_class,
                                        molt_unit_t unit,
                                        vertex_t key)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const slots = static_cast<uint32_t>(geometry::class_slots(size_class));

  return molt_leaf_scan_thread<vertex_t, edge_t>(pool, size_class, unit, key, slots);
}

/**
 * @brief molt_leaf_has_key_thread when the caller already KNOWS the live count.
 *
 * The mask load disappears, both as the bound and as the AND. Erase is
 * swap-with-last so a leaf's live slots are a dense prefix (requirement 132),
 * which makes the mask exactly `partial_mask(n_live)` — computable in one shift
 * and one subtract instead of a load that the whole compare chain waits on.
 *
 * That dependency is what made the mask-derived bound a loss on full leaves: at
 * class 2 with 31 live keys the bound saves no compares at all and the load is
 * pure latency. A count the caller is already holding has neither problem, and
 * at height 1 the caller always is holding one — the leaf IS the vertex, so its
 * live count is the degree, in a register from the descriptor read that started
 * the lookup (requirement 133).
 *
 * @p n_live is clamped to the class here, so a corrupt degree cannot read
 * outside the block.
 */
template <typename vertex_t, typename edge_t>
__device__ bool molt_leaf_has_key_thread_n(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                           uint32_t size_class,
                                           molt_unit_t unit,
                                           vertex_t key,
                                           uint32_t n_live)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const slots = static_cast<uint32_t>(geometry::class_slots(size_class));
  auto const n     = (n_live < slots) ? n_live : slots;

  return molt_leaf_scan_thread<vertex_t, edge_t>(pool, size_class, unit, key, n);
}

/**
 * @brief What a bucket probe found. Three answers, because two would cost bytes.
 *
 * Requirement 136. `molt_bucket_miss_stop` is the whole reason a hashed lookup
 * beats a descent on a MISS as well as on a hit: it means "this key is not in
 * this vertex", proved from one block, with no further load. `molt_bucket_full`
 * means the answer is not yet known and placement may have pushed the key
 * forward. Collapsing the two into `false` would force every miss to walk the
 * cascade to the end of the run.
 */
enum : int {
  molt_bucket_miss_stop = 0,
  molt_bucket_hit       = 1,
  molt_bucket_full      = -1,
};

/**
 * @brief Probe one bucket: is the key here, and if not, could it have moved on?
 *
 * Byte for byte and instruction for instruction the height >= 2 leaf scan of
 * requirement 134, plus ONE compare. That is the budget this had to come in
 * under, and the way it does is worth stating because the obvious implementation
 * misses it by 32x.
 *
 * The obvious way to ask "is this bucket full" is to test every slot against
 * `molt_slot_dead`, which doubles the compares in the inner loop. Unnecessary:
 * placement claims the LOWEST free slot (molt_place_partitioned), so a bucket's
 * live slots are a dense prefix exactly as requirement 132 makes them elsewhere,
 * and therefore
 *
 *     bucket is full  <=>  the LAST slot is not a pad
 *
 * One compare on one word. And it is not even an extra load: the last slot lives
 * in the final 16 B chunk, which the scan has already pulled into a register by
 * the time it can conclude there was no hit. `last` carries it out of the
 * unrolled loop, and since only the final iteration's value is read the compiler
 * drops the earlier assignments entirely.
 *
 * The early exit on a hit stays per chunk, for the reason it does in
 * molt_leaf_scan_thread: one branch every four keys, out of the compare chain.
 * On that path `last` is never read, so a hit costs nothing for the fullness
 * machinery at all.
 */
template <typename vertex_t, typename edge_t>
__device__ __forceinline__ int molt_bucket_probe_thread(
  molt_pool_view_t<vertex_t, edge_t> const& pool,
  molt_unit_t unit,
  vertex_t key)
{
  using geometry         = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr per_vec = static_cast<uint32_t>(sizeof(uint4) / sizeof(vertex_t));
  auto constexpr slots   = static_cast<uint32_t>(geometry::max_slots);

  auto const* vecs =
    reinterpret_cast<uint4 const*>(pool.leaf_keys(geometry::multi_leaf_class, unit));

  vertex_t last = vertex_t{};

#pragma unroll
  for (uint32_t base = 0; base < slots; base += per_vec) {
    auto const chunk = vecs[base / per_vec];

    bool hit = false;
#pragma unroll
    for (uint32_t j = 0; j < per_vec; ++j) {
      hit |= (molt_chunk_key<vertex_t>(chunk, j) == key);
    }
    if (hit) { return molt_bucket_hit; }

    last = molt_chunk_key<vertex_t>(chunk, per_vec - 1);
  }

  return (last == molt_slot_dead<vertex_t>) ? molt_bucket_miss_stop : molt_bucket_full;
}

/**
 * @brief molt_bucket_probe_thread for ONE 32 B sector of the bucket.
 *
 * The whole point of the sector rule: this asks the memory system for 32 B
 * instead of 128 B, because placement has pinned the key to the sector its
 * product names (molt_sector_slots). Measured at s24 the kernel is bound by the
 * rate at which it asks for sectors rather than by bandwidth, so a quarter of
 * the requests is the lever.
 *
 * SAME THREE-WAY ANSWER, one level down. Within a sector the live slots are a
 * dense prefix, because molt_claim_in_level still takes the lowest free slot
 * from the sector's start, so "the last slot of the sector is a pad" is exactly
 * the old fullness test restricted to the sector. A sector with room therefore
 * proves the key was never displaced past it, which is the stop rule that lets
 * the walk end, and a full sector means the answer is not yet known.
 */
template <typename vertex_t, typename edge_t>
__device__ __forceinline__ int molt_sector_probe_thread(
  molt_pool_view_t<vertex_t, edge_t> const& pool,
  molt_unit_t unit,
  uint32_t sector,
  uint32_t sector_slots,
  vertex_t key)
{
  using geometry         = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr per_vec = static_cast<uint32_t>(sizeof(uint4) / sizeof(vertex_t));

  auto const* keys  = pool.leaf_keys(geometry::multi_leaf_class, unit) + sector * sector_slots;
  auto const* vecs  = reinterpret_cast<uint4 const*>(keys);

  vertex_t last = vertex_t{};

  for (uint32_t base = 0; base < sector_slots; base += per_vec) {
    auto const chunk = vecs[base / per_vec];

    bool hit = false;
#pragma unroll
    for (uint32_t j = 0; j < per_vec; ++j) {
      hit |= (molt_chunk_key<vertex_t>(chunk, j) == key);
    }
    if (hit) { return molt_bucket_hit; }

    last = molt_chunk_key<vertex_t>(chunk, per_vec - 1);
  }

  return (last == molt_slot_dead<vertex_t>) ? molt_bucket_miss_stop : molt_bucket_full;
}

/**
 * @brief The bucket probe the sector rule turns into: start at the key's sector
 * and take the next only if that one was full.
 *
 * Reduces to molt_bucket_probe_thread when the flag is off, because
 * molt_bucket_sectors answers 1 and the single "sector" is the whole bucket.
 */
template <typename vertex_t, typename edge_t>
__device__ __forceinline__ int molt_bucket_probe_sectored(
  molt_pool_view_t<vertex_t, edge_t> const& pool,
  molt_unit_t unit,
  uint64_t h,
  vertex_t key,
  bool sector,
  molt_overflow_view_t const& ov = {})
{
  if (!sector) { return molt_bucket_probe_thread<vertex_t, edge_t>(pool, unit, key); }

  using geometry       = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr slots = static_cast<uint32_t>(geometry::max_slots);
  auto const sectors   = molt_bucket_sectors<vertex_t, edge_t>(true);
  auto const width     = slots / sectors;

  // STOPPING AT THE FIRST SECTOR WITH ROOM IS SAFE, and it is the two empty
  // values that make it so. molt_sector_probe_thread reports miss_stop on the
  // never-occupied value alone, and a delete writes the erased value instead, so
  // a hole punched in sector 2 does not end the scan and a key displaced into
  // sector 3 is still found. This used to need molt_overflow_displaced, a sticky
  // bit placement set so the reader could be told to distrust its own stop rule;
  // separating the two empty states restores the rule and removes the bucket
  // read the bit cost every probe.
  auto s = molt_sector_of_product<vertex_t, edge_t>(h, sectors);
  for (uint32_t k = 0; k < sectors; ++k) {
    auto const r = molt_sector_probe_thread<vertex_t, edge_t>(pool, unit, s, width, key);
    if (r == molt_bucket_hit) { return molt_bucket_hit; }
    if (r == molt_bucket_miss_stop) { return molt_bucket_miss_stop; }
    s = (s + 1u < sectors) ? (s + 1u) : 0u;
  }

  // Every sector was full, so the walk is not finished here.
  return molt_bucket_full;
}

/**
 * @brief molt_bucket_probe_thread for a warp that has one lane per slot.
 *
 * Two ballots over one coalesced block read. The second is the fullness test and
 * it reuses the key the first already loaded, so the warp form pays one extra
 * ballot rather than an extra access — the same shape as the thread form paying
 * one extra compare.
 */
template <typename vertex_t, typename edge_t>
__device__ __forceinline__ int molt_bucket_probe_warp(
  molt_pool_view_t<vertex_t, edge_t> const& pool,
  molt_unit_t unit,
  vertex_t key,
  uint32_t lane)
{
  using geometry   = molt_geometry_t<vertex_t, edge_t>;
  auto const slots = static_cast<uint32_t>(geometry::max_slots);

  auto const mine = (lane < slots) ? pool.leaf_keys(geometry::multi_leaf_class, unit)[lane]
                                   : molt_slot_dead<vertex_t>;

  if (__ballot_sync(raft::warp_full_mask(), (lane < slots) && (mine == key)) != 0) {
    return molt_bucket_hit;
  }

  // The dense prefix again: the bucket is full exactly when its last slot is
  // live, and that lane is already holding the word.
  auto const dead_tail =
    __ballot_sync(raft::warp_full_mask(),
                  (lane == slots - 1) && (mine == molt_slot_dead<vertex_t>)) != 0;

  return dead_tail ? molt_bucket_miss_stop : molt_bucket_full;
}

/**
 * @brief Is @p key in this partitioned vertex? The whole hashed lookup.
 *
 * Requirement 136, and the shape of it is the point: there is no loop over
 * levels and no dependent address arithmetic. `base` comes from the descriptor,
 * `b` comes from the key, and the block address is one multiply-add on both — so
 * the ONE load this issues does not wait for any other load. That is the
 * difference from the descent, where each node read supplies the address of the
 * next and the chain is `height` deep.
 *
 * The cascade is forward and contiguous, which is why it stays cheap when it
 * happens at all (14-20% of misses at δ = 1/8): bucket b+1 is the next 128 B of
 * the same allocation, so a second probe is a neighbouring block rather than
 * another random address, and it is very often already in flight.
 *
 * Terminates for two independent reasons, and both matter because one is about
 * correctness and the other about the answer. It stops at `n_blocks` so it cannot
 * read past the vertex; and it stops at the first bucket with a pad slot, which
 * is sound because placement only ever moves a key forward PAST full buckets, so
 * a bucket that is not full proves nothing was displaced through it.
 */
/**
 * One stop rule, and what it rests on: only a bucket with a pad slot proves
 * absence, because placement moves a key forward only past FULL buckets, so a
 * bucket that is not full never displaced anything. That rule needs every slot
 * ever filled to stay filled.
 *
 * LEVELS. A vertex insert has grown carries `levels` hash tables instead of one,
 * and this walks them in order. What it must NOT do is chain them: level `i+1`'s
 * bucket comes from the KEY, so every level's address is known before any block
 * is touched and the reads are independent. Chaining through the previous level's
 * bucket would cost a round trip per level and rebuild exactly the dependent
 * chain deleting the descent removed.
 *
 * The loop still exits early on a hit, so the independence buys pipelining rather
 * than a single round trip, and a MISS is the case that pays: it reads one bucket
 * per level. That is the read amplification levels cost, it is bounded by
 * molt_max_levels, and molt_level_buckets is what keeps the count logarithmic in
 * keys inserted rather than linear in batches.
 */
/**
 * @brief What one level's HOME bucket said, and enough to resume the walk.
 *
 * The split exists so a caller holding several levels can ISSUE all of their
 * home buckets before TESTING any — see molt_device_view_t::mlp. Everything
 * here is the first iteration of the walk and nothing more, so the two paths
 * cannot disagree about the rules.
 */
struct molt_level_home_t {
  int r{};             ///< molt_bucket_hit / miss_stop / full
  molt_unit_t b{};     ///< the bucket it read, where a resume continues from
  bool stop{};         ///< absence PROVED here, by a pad slot
};

/**
 * @brief May the walk stop here? "This bucket was never full", and nothing else.
 *
 * The rule infers displacement from fullness, which is sound because a slot that
 * a key has occupied never returns to the never-occupied value: delete writes
 * molt_slot_erased, which is empty to a claim but is not what miss_stop is
 * reported on. So a bucket reporting miss_stop still proves it was never full
 * and therefore never pushed a key onward, delete or no delete.
 *
 * It used to be a CONJUNCTION with molt_overflow_displaced, a sticky bit
 * placement set on any bucket it cascaded past, because a hole and an untouched
 * slot were the same value and the argument above was false. The bit had to be
 * conjoined rather than trusted alone, since the build cascades through the same
 * molt_claim_in_level with no word to write to. Both the bit and the bucket read
 * it needed are gone.
 */
template <typename vertex_t, typename edge_t>
__device__ __forceinline__ bool molt_walk_stops(molt_overflow_view_t const& ov,
                                                molt_unit_t unit,
                                                int r)
{
  return r == molt_bucket_miss_stop;
}

/// The level set off the key's LEVEL 0 home bucket, or 0 when no word covers it.
/// Bit 0 is never consulted, so 0 is unambiguously "unknown" rather than "level
/// 0 only"; see molt_partition_upper_thread on why that is the safe encoding.
template <typename vertex_t, typename edge_t>
__device__ __forceinline__ molt_level_mask_t molt_overflow_levels(molt_overflow_view_t const& ov,
                                                                  molt_unit_t base,
                                                                  molt_unit_t nb,
                                                                  uint64_t h)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr stride = static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));

  auto const i = molt_overflow_index<vertex_t, edge_t>(base + stride * molt_bucket_of_product(h, nb));
  if (!ov.covers(i)) { return molt_level_mask_t{0}; }

  auto const w = static_cast<molt_level_mask_t>(ov.at(i)) & molt_level_set_mask;
  return (w == molt_level_mask_t{0}) ? molt_level_mask_t{0} : (w | molt_level_mask_t{1});
}

/// The one load whose address needs nothing but the key: level @p base's home
/// bucket for @p h. Issues a single 128 B leaf read and applies the stop rule.
template <typename vertex_t, typename edge_t>
__device__ __forceinline__ molt_level_home_t molt_level_home_thread(
  molt_pool_view_t<vertex_t, edge_t> const& pool,
  molt_unit_t base,
  molt_unit_t nb,
  uint64_t h,
  vertex_t key,
  molt_overflow_view_t const& ov = {},
  bool sector                    = false)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr stride = static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));

  auto const b    = molt_bucket_of_product(h, nb);
  auto const unit = base + stride * b;

  auto const r = molt_bucket_probe_sectored<vertex_t, edge_t>(pool, unit, h, key, sector, ov);
  molt_count_bucket(r);

  return molt_level_home_t{r, b, molt_walk_stops<vertex_t, edge_t>(ov, unit, r)};
}

/// The rest of the level's walk, given what its home bucket already said.
/// Returns without a further load in the common case, which is why the caller
/// may issue the home probes of several levels first and lose nothing.
template <typename vertex_t, typename edge_t>
__device__ inline bool molt_level_resume_thread(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                                molt_unit_t base,
                                                molt_unit_t nb,
                                                uint64_t h,
                                                vertex_t key,
                                                bool iceberg,
                                                molt_level_home_t home,
                                                molt_overflow_view_t const& ov = {},
                                                bool sector                    = false)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr stride = static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));

  if (home.r == molt_bucket_hit) {
    molt_count_walk(true, 1u);
    return true;
  }
  if (home.stop) {
    molt_count_walk(false, 1u);
    return false;
  }

  auto const steps = molt_walk_steps(nb + 1, nb, iceberg);

  // Exactly the sequence placement took, through the same molt_next_bucket: the
  // forward cascade, or the alternate bucket first under iceberg. The bound is the
  // run length, which a correct structure never reaches: the run holds more slots
  // than the vertex has keys, so some bucket is not full and the walk stops there.
  auto b = molt_next_bucket(home.b, nb, h, molt_unit_t{0}, iceberg);
  for (molt_unit_t step = 1; step < steps; ++step) {
    auto const unit = base + stride * b;
    auto const r    = molt_bucket_probe_sectored<vertex_t, edge_t>(pool, unit, h, key, sector, ov);
    molt_count_bucket(r);
    if (r == molt_bucket_hit) {
      molt_count_walk(true, static_cast<uint32_t>(step) + 1u);
      return true;
    }
    if (molt_walk_stops<vertex_t, edge_t>(ov, unit, r)) {
      molt_count_walk(false, static_cast<uint32_t>(step) + 1u);
      return false;
    }
    b = molt_next_bucket(b, nb, h, step, iceberg);
  }
  molt_count_walk(false, static_cast<uint32_t>(steps));
  return false;
}

/**
 * One level's walk. Answers only "is @p key in THIS level", which is what makes
 * the level loop above it a plain OR: the pad-slot stop rule proves absence
 * within the level it is read from and says nothing about any other, so a level
 * that rejects is finished rather than decided.
 */
template <typename vertex_t, typename edge_t>
__device__ inline bool molt_level_has_key_thread(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                                 molt_unit_t base,
                                                 molt_unit_t nb,
                                                 uint64_t h,
                                                 vertex_t key,
                                                 bool iceberg,
                                                 molt_overflow_view_t const& ov = {},
                                                 bool sector                    = false)
{
  auto const home = molt_level_home_thread<vertex_t, edge_t>(pool, base, nb, h, key, ov, sector);
  return molt_level_resume_thread<vertex_t, edge_t>(
    pool, base, nb, h, key, iceberg, home, ov, sector);
}

template <typename vertex_t, typename edge_t>
__device__ inline bool molt_level_has_key_warp(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                               molt_unit_t base,
                                               molt_unit_t nb,
                                               uint64_t h,
                                               vertex_t key,
                                               uint32_t lane,
                                               bool iceberg,
                                               molt_overflow_view_t const& ov = {})
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr stride = static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));

  auto const steps = molt_walk_steps(nb + 1, nb, iceberg);

  auto b = molt_bucket_of_product(h, nb);
  for (molt_unit_t step = 0; step < steps; ++step) {
    auto const unit = base + stride * b;
    auto const r    = molt_bucket_probe_warp<vertex_t, edge_t>(pool, unit, key, lane);
    if (r == molt_bucket_hit) { return true; }
    if (molt_walk_stops<vertex_t, edge_t>(ov, unit, r)) { return false; }
    b = molt_next_bucket(b, nb, h, step, iceberg);
  }
  return false;
}

/// Level `i`'s product from level `i-1`'s. One multiply, and it decorrelates:
/// reusing one product across levels would make two keys that collide at level 0
/// collide at every level, which turns one unlucky pair into a cascade at every
/// level it is chased through.
__host__ __device__ __forceinline__ uint64_t molt_next_level_product(uint64_t h)
{
  return h * 0x9e3779b97f4a7c15ull;
}

/// Levels 1 and up, and DELIBERATELY NOT INLINED. A vertex reaches this only if
/// insert grew it, so on an unmutated graph the code is unreachable — but inlined
/// it still costs, because its live growth pointers raise the register footprint of
/// the fast path and cut occupancy in a kernel that is latency-bound. Out of line,
/// the common query pays a call that is never made.
template <typename vertex_t, typename edge_t>
__device__ __noinline__ bool molt_partition_upper_thread(
  molt_pool_view_t<vertex_t, edge_t> const& pool,
  molt_growth_view_t const& growth,
  uint64_t r,
  uint64_t h,
  uint32_t levels,
  vertex_t key,
  bool iceberg,
  molt_overflow_view_t const& ov = {},
  molt_level_mask_t named        = molt_level_mask_t{0},
  bool sector                    = false)
{
  // `named` is the level set off the key's level-0 home bucket, and zero means
  // "no word was available", which is the fallback that keeps this correct on a
  // graph whose words lag the pool. A named set is a SUPERSET of the levels that
  // can hold the key, so skipping the rest is exact rather than probabilistic.
  //
  // TWO LEVELS PER ITERATION, AND THE ORDER OF THE TWO LOADS IS THE POINT. The
  // loop this replaced read a level, tested it, then read the next, so a
  // five-level vertex spent five DEPENDENT trips to read five buckets whose
  // addresses were all known before the first one issued. Nothing chains them:
  // level i's address needs only the key and the row. Issuing a pair before
  // testing either halves the chain, and the answer cannot change with the
  // order, since a key the graph holds once is in exactly one level.
  //
  // The row arrives as the caller's `root`, so there is no lookup at all.

  for (uint32_t i = 1; i < levels; i += 2) {
    h              = molt_next_level_product(h);
    auto const h_a = h;
    auto const ok_a = (named == 0u) || (((named >> i) & 1u) != 0u);

    auto const j    = i + 1;
    auto const has_b = (j < levels);
    auto h_b        = h_a;
    auto ok_b       = false;
    if (has_b) {
      h    = molt_next_level_product(h);
      h_b  = h;
      ok_b = (named == 0u) || (((named >> j) & 1u) != 0u);
    }

    auto const lvl_a = ok_a ? growth.level_at(r, i) : molt_level_t{};
    auto const lvl_b = ok_b ? growth.level_at(r, j) : molt_level_t{};

    // Both home buckets in flight before either is tested.
    auto home_a = molt_level_home_t{molt_bucket_miss_stop, 0, true};
    auto home_b = molt_level_home_t{molt_bucket_miss_stop, 0, true};
    if (ok_a) {
      molt_count_level(i);
      home_a = molt_level_home_thread<vertex_t, edge_t>(
        pool, lvl_a.base, lvl_a.buckets, h_a, key, ov, sector);
    }
    if (ok_b) {
      molt_count_level(j);
      home_b = molt_level_home_thread<vertex_t, edge_t>(
        pool, lvl_b.base, lvl_b.buckets, h_b, key, ov, sector);
    }

    if (ok_a && molt_level_resume_thread<vertex_t, edge_t>(
                  pool, lvl_a.base, lvl_a.buckets, h_a, key, iceberg, home_a, ov, sector)) {
      return true;
    }
    if (ok_b && molt_level_resume_thread<vertex_t, edge_t>(
                  pool, lvl_b.base, lvl_b.buckets, h_b, key, iceberg, home_b, ov, sector)) {
      return true;
    }
  }
  return false;
}

template <typename vertex_t, typename edge_t>
__device__ __noinline__ bool molt_partition_upper_warp(
  molt_pool_view_t<vertex_t, edge_t> const& pool,
  molt_growth_view_t const& growth,
  uint64_t r,
  uint64_t h,
  uint32_t levels,
  vertex_t key,
  uint32_t lane,
  bool iceberg,
  molt_overflow_view_t const& ov = {},
  molt_level_mask_t named        = molt_level_mask_t{0})
{
  for (uint32_t i = 1; i < levels; ++i) {
    h = molt_next_level_product(h);
    if ((named != molt_level_mask_t{0}) && ((named >> i) & molt_level_mask_t{1}) == molt_level_mask_t{0}) { continue; }
    auto const lvl = growth.level_at(r, i);
    if (molt_level_has_key_warp<vertex_t, edge_t>(
          pool, lvl.base, lvl.buckets, h, key, lane, iceberg, ov)) {
      return true;
    }
  }
  return false;
}

template <typename vertex_t, typename edge_t>
__device__ inline bool molt_partition_has_key_thread(
  molt_pool_view_t<vertex_t, edge_t> const& pool,
  molt_growth_view_t const& growth,
  molt_overflow_view_t const& ov,
  uint64_t row,
  molt_unit_t base,
  molt_unit_t nb,
  uint32_t levels,
  vertex_t key,
  bool iceberg = false,
  bool sector  = false)
{
  auto const h = molt_key_product<vertex_t>(key);

  // Level 0 first, and its read is the one that cannot be avoided: its bucket
  // address needs no dependent load, and it answers every query on a key the
  // build placed. The overflow word is indexed off that same bucket, so it
  // arrives WITH it rather than after it, and its level set is what replaces the
  // in-order walk over levels 1..L.
  molt_count_level(0u);
  if (molt_level_has_key_thread<vertex_t, edge_t>(pool, base, nb, h, key, iceberg, ov, sector)) {
    molt_count_query(true);
    return true;
  }
  if (levels == 1u) {
    molt_count_query(false);
    return false;
  }

  // LEVEL 0 CANNOT PROVE GLOBAL ABSENCE, and it is worth saying why, because the
  // argument that it can is nearly right. Within a level, a key is displaced
  // past a bucket only if that bucket is full, so a walk that stops on a
  // non-full bucket has proved absence FROM THAT LEVEL. Lifting that to "and
  // therefore from every level above" requires escalation to imply fullness, and
  // it does not: molt_partition_admits sends a key past the δ budget straight to
  // a new level without level 0 being consulted at all. So a key can sit in
  // level 3 whose level-0 home bucket has free slots, and short-circuiting here
  // loses it. Measured as every upper-level key going missing at once.
  //
  // The overflow word is what carries the escalation record instead, below.
  auto const named = molt_overflow_levels<vertex_t, edge_t>(ov, base, nb, h);

  // Nothing ever left through this bucket, so the key is not above level 0
  // either. A negative answer in one bucket read, where the in-order walk had to
  // read every level to prove the same thing.
  if (named == 1u) {
    molt_count_query(false);
    return false;
  }

  auto const found = molt_partition_upper_thread<vertex_t, edge_t>(
    pool, growth, row, h, levels, key, iceberg, ov, named, sector);
  molt_count_query(found);
  return found;
}

template <typename vertex_t, typename edge_t>
__device__ inline bool molt_partition_has_key_warp(
  molt_pool_view_t<vertex_t, edge_t> const& pool,
  molt_growth_view_t const& growth,
  molt_overflow_view_t const& ov,
  uint64_t row,
  molt_unit_t base,
  molt_unit_t nb,
  uint32_t levels,
  vertex_t key,
  uint32_t lane,
  bool iceberg = false)
{
  auto const h = molt_key_product<vertex_t>(key);

  if (molt_level_has_key_warp<vertex_t, edge_t>(pool, base, nb, h, key, lane, iceberg, ov)) {
    return true;
  }
  if (levels == 1u) { return false; }

  auto const named = molt_overflow_levels<vertex_t, edge_t>(ov, base, nb, h);
  if (named == 1u) { return false; }

  return molt_partition_upper_warp<vertex_t, edge_t>(
    pool, growth, row, h, levels, key, lane, iceberg, ov, named);
}

/// The smallest live key of a leaf, whatever order its slots are in. A leaf's
/// slot 0 is not its minimum after a delete has swapped the last live key into
/// slot 0's place, so every bound that used to read `leaf_keys(...)[0]` comes
/// here instead (item 132).
template <typename vertex_t, typename edge_t>
__device__ vertex_t molt_leaf_min_live(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                      uint32_t c,
                                      molt_unit_t unit)
{
  using geometry   = molt_geometry_t<vertex_t, edge_t>;
  auto const slots = static_cast<uint32_t>(geometry::class_slots(c));
  auto const* keys = pool.leaf_keys(c, unit);

  // Stops at the first dead slot rather than testing a mask bit, which the dense
  // prefix makes equivalent (requirements 132, 134). It must STOP rather than
  // skip-and-continue: a dead slot holds molt_slot_dead, which is -1 for a signed
  // vertex_t and so compares BELOW every real key. Folding it into the minimum
  // would return -1 for any leaf that is not completely full, and a separator
  // that is not a lower bound turns a later lookup into a silent false negative
  // (item 132). An empty leaf still answers molt_key_pad, as the masked version
  // did, so callers that use it as an over-large bound are unaffected.
  // SKIPS a dead slot rather than stopping at it, because the sector rule can
  // leave a hole before live keys further into the bucket. It must still never
  // FOLD an empty slot into the minimum: BOTH empty values are negative for a
  // signed vertex_t and compare below every real key, so a separator taken from
  // one would not be a lower bound and a later lookup would miss silently. Hence
  // molt_slot_live, which is the test that knows there are two of them.
  auto best = molt_key_pad<vertex_t>;
  for (uint32_t i = 0; i < slots; ++i) {
    if (!molt_slot_live<vertex_t>(keys[i])) { continue; }
    if (keys[i] < best) { best = keys[i]; }
  }
  return best;
}

/// The largest live key of a leaf, the counterpart of molt_leaf_min_live and
/// read the same way, by skipping both empty values rather than stopping at one.
///
/// The minimum is what a SEPARATOR needs, because a separator has to be a lower
/// bound on the subtree below it. The maximum is what an in-place APPEND needs:
/// a leaf that is only ever extended above its own maximum stays sorted, and a
/// repack that later splits it can take slot 0 of each half as that half's
/// separator and get disjoint ranges. Appending merely above the MINIMUM keeps
/// the leaf's separator honest while letting the leaf itself fall out of order,
/// which is invisible while the overflow is a single leaf and becomes a silent
/// false negative the moment a split gives it a sibling.
///
/// An empty leaf answers molt_key_pad, the same as the minimum does, which for
/// this caller is the safe direction: it admits nothing and routes everything
/// through the repack.
template <typename vertex_t, typename edge_t>
__device__ vertex_t molt_leaf_max_live(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                       uint32_t c,
                                       molt_unit_t unit)
{
  using geometry   = molt_geometry_t<vertex_t, edge_t>;
  auto const slots = static_cast<uint32_t>(geometry::class_slots(c));
  auto const* keys = pool.leaf_keys(c, unit);

  bool any     = false;
  vertex_t max = vertex_t{};
  for (uint32_t i = 0; i < slots; ++i) {
    if (!molt_slot_live<vertex_t>(keys[i])) { continue; }
    if (!any || (keys[i] > max)) {
      max = keys[i];
      any = true;
    }
  }
  return any ? max : molt_key_pad<vertex_t>;
}

/**
 * @brief Fill slots [@p n, class_slots) with the pad key.
 *
 * The padding contract, requirement 134: the lookup probe no longer reads a
 * mask, so a dead slot is only excluded from a match by holding `molt_key_pad`.
 * Leaving one undefined is a silent false positive, so liveness moves from a
 * read-path test to a write-path invariant.
 *
 * Every writer that establishes a leaf's live count calls this, and it is called
 * from inside the mask setters rather than beside them so that no future caller
 * can update one and forget the other. The loop is empty for a full leaf, which
 * is the common case, and at most 31 stores otherwise.
 */
template <typename vertex_t, typename edge_t>
__device__ void molt_pad_leaf_tail(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                   uint32_t c,
                                   molt_unit_t unit,
                                   uint32_t n)
{
  using geometry   = molt_geometry_t<vertex_t, edge_t>;
  auto const slots = static_cast<uint32_t>(geometry::class_slots(c));
  auto* keys       = pool.leaf_keys(c, unit);
  for (uint32_t i = n; i < slots; ++i) {
    keys[i] = molt_slot_dead<vertex_t>;
  }
}

/**
 * @brief A leaf's live count: the index of its first pad slot.
 *
 * This is what replaced the mask word (requirement 134). It is exact, not an
 * estimate, and it needs no bitmap because two contracts hold together:
 *
 *  - the live slots are a DENSE PREFIX, because erase is swap-with-last
 *    (requirement 132), so there are no holes to skip; and
 *  - every dead slot holds `molt_key_pad`, because every writer pads
 *    (requirement 134), so the prefix ends at the first one.
 *
 * Which makes the old molt_live_count, molt_live_span and molt_first_free_slot
 * all the same number as this: the count, one past the highest live slot, and the
 * lowest free slot coincide exactly when the prefix is dense.
 *
 * Costs a scan of at most 32 words the caller has almost always just touched,
 * against the single word load it replaces. That trade is why this is used on the
 * insert and delete paths, which are per-vertex, and NOT on the lookup path,
 * which is per-query and gets the degree from the descriptor instead.
 */
template <typename vertex_t, typename edge_t>
__device__ uint32_t molt_leaf_live(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                   uint32_t c,
                                   molt_unit_t unit)
{
  using geometry   = molt_geometry_t<vertex_t, edge_t>;
  auto const slots = static_cast<uint32_t>(geometry::class_slots(c));
  auto const* keys = pool.leaf_keys(c, unit);

  // COUNTED, not stopped at the first pad, and that is what the sector rule
  // costs here. With a key pinned to its sector the live slots are a dense
  // prefix of each SECTOR rather than of the bucket, so a hole appears wherever
  // a sector is short and the first pad is no longer the end of the data. The
  // count is the same number either way; only the short circuit is gone, and it
  // was over at most 32 words the caller has just touched.
  uint32_t n = 0;
  for (uint32_t i = 0; i < slots; ++i) {
    if (molt_slot_live<vertex_t>(keys[i])) { ++n; }
  }
  return n;
}

/// molt_leaf_live for a warp that already has one lane per slot. One ballot and
/// a popcount instead of a serial scan; correct for a full leaf, where the
/// ballot is all ones (requirement 134).
template <typename vertex_t, typename edge_t>
__device__ uint32_t molt_leaf_live_warp(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                        uint32_t c,
                                        molt_unit_t unit,
                                        uint32_t lane)
{
  using geometry   = molt_geometry_t<vertex_t, edge_t>;
  auto const slots = static_cast<uint32_t>(geometry::class_slots(c));
  auto const alive =
    (lane < slots) && molt_slot_live<vertex_t>(pool.leaf_keys(c, unit)[lane]);
  return static_cast<uint32_t>(__popc(__ballot_sync(raft::warp_full_mask(), alive)));
}

/// Put the leaf's minimum live key in slot 0, so a parent can take a separator
/// from it. The single-thread counterpart of molt_h1_min_swap, for the moment a
/// leaf stops being a height-1 root and its slot 0 starts being read (item 132).
template <typename vertex_t, typename edge_t, typename EdgeValueView = molt_dummy_property_view_t>
__device__ void molt_leaf_min_to_slot0(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                       uint32_t c,
                                       molt_unit_t unit,
                                       uint32_t live,
                                       EdgeValueView ev = EdgeValueView{})
{
  auto* keys = pool.leaf_keys(c, unit);
  uint32_t at = 0;
  for (uint32_t i = 1; i < live; ++i) {
    if (keys[i] < keys[at]) { at = i; }
  }
  if (at != 0) {
    auto const tmp = keys[0];
    keys[0]        = keys[at];
    keys[at]       = tmp;

    // THE VALUE FOLLOWS THE KEY. This swap exists to keep slot 0 the minimum,
    // which separators depend on, and it MOVES a key: without the matching swap
    // an edge property would silently re-pair two edges. Found by weighted
    // PageRank drifting 3e-4 after a delete that relocated nothing at all;
    // see molt_edge_property_t.
    if (ev.present()) {
      auto const v0 = ev.get(c, unit, 0);
      ev.set(c, unit, 0, ev.get(c, unit, at));
      ev.set(c, unit, at, v0);
    }
  }
}

template <typename vertex_t, typename edge_t>
__device__ bool molt_ov_has_key(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                molt_unit_t ov_root,
                                uint32_t ov_h,
                                vertex_t key)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  if (ov_root == molt_descriptor_t::invalid_unit || ov_h == 0) { return false; }
  auto unit = ov_root;
  for (auto level = ov_h; level > 1; --level) {
    auto const slot = molt_ov_select<vertex_t, edge_t>(pool, unit, key);
    if (slot < 0) { return false; }
    unit = static_cast<molt_unit_t>(pool.node_child(unit)[slot]);
  }
  // An overflow leaf is a multi-leaf-class leaf like any other, so it takes the
  // capacity bound and the padding contract (requirement 134).
  return molt_leaf_has_key_thread_n<vertex_t, edge_t>(
    pool,
    geometry::multi_leaf_class,
    unit,
    key,
    static_cast<uint32_t>(geometry::max_slots));
}

template <typename vertex_t, typename edge_t>
__device__ bool molt_ov_has_key_warp(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                     molt_unit_t ov_root,
                                     uint32_t ov_h,
                                     vertex_t key,
                                     uint32_t lane)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  if (ov_root == molt_descriptor_t::invalid_unit || ov_h == 0) { return false; }
  auto unit = ov_root;
  for (auto level = ov_h; level > 1; --level) {
    auto separator = (lane < geometry::fanout) ? pool.node_keys(unit)[lane]
                                              : molt_key_pad<vertex_t>;
    auto const slot = molt_select_child(separator, key, lane, geometry::fanout);
    if (slot < 0) { return false; }
    unit = static_cast<molt_unit_t>(pool.node_child(unit)[slot]);
  }
  return molt_leaf_has_key<vertex_t, edge_t>(pool, geometry::multi_leaf_class, unit, key, lane);
}

/// @p store false walks without writing, for a scan benchmark that wants the
/// traversal alone; see the note above molt_range. The count is unaffected,
/// and so is the traffic: liveness is the key itself (requirement 134), so
/// every key load still feeds the ballot that produces the count and nothing
/// the walk reads becomes dead.
template <typename vertex_t, typename edge_t>
__device__ edge_t molt_emit_leaf(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                 uint32_t size_class,
                                 molt_unit_t unit,
                                 raft::device_span<vertex_t> out,
                                 edge_t at,
                                 uint32_t lane,
                                 bool store = true);

// Overflow leaves: index children whose units sit outside the frozen body
// (52e). The reserved root slot is not a child. Height 2 is one node; taller
// trees walk every leaf-level index node. Few leaves, no descent of the body.
//
// The children of a node are taken in ASCENDING SEPARATOR ORDER, by molt_next_child
// rather than by slot index, because slot order is not key order (items 5, 45a).
// The two coincide in anything the build writes, which is why walking slots looked
// correct: the build fills a node's slots left to right in ascending separator
// order. Nothing keeps them that way. `molt_add_child` takes the first FREE slot,
// so one insert that splits a leaf already puts a smaller separator to the right
// of a larger one, and after that a slot-order walk emits the row out of order
// while still emitting every key exactly once — a wrong ANSWER that no count
// check can see, since the count is right. `molt_extract_adjacency` is the CSR
// round-trip, and a CSR row is ascending.
//
// Cost: molt_next_child is a warp min-reduce over separators the node fetch has
// already brought in, called once per child instead of a slot increment. It is
// arithmetic behind a load that has to happen either way, and it buys the
// ordering guarantee for the whole walk.
template <typename vertex_t, typename edge_t>
__device__ edge_t molt_emit_overflow(molt_device_view_t<vertex_t, edge_t> const& view,
                                     uint64_t locator,
                                     molt_unit_t base,
                                     uint32_t body_n,
                                     raft::device_span<vertex_t> out,
                                     edge_t at,
                                     uint32_t lane,
                                     bool only_outside_body = true,
                                     bool store             = true)
{
  using geometry    = molt_geometry_t<vertex_t, edge_t>;
  using child_t     = typename geometry::child_t;
  auto constexpr fanout = geometry::fanout;
  auto const cls        = geometry::multi_leaf_class;
  auto const height     = molt_height(locator);
  auto const skip_last  = molt_has_overflow(locator);

  molt_unit_t stack_unit[molt_descriptor_t::max_height_needed];
  uint32_t stack_seen[molt_descriptor_t::max_height_needed];

  int top       = 0;
  auto level    = height;
  stack_unit[0] = molt_root(locator);
  stack_seen[0] = 0;

  child_t child{};
  vertex_t separator{};
  bool reload = true;
  edge_t count = at;

  while (true) {
    if (reload) {
      auto const unit = stack_unit[top];
      child =
        (lane < fanout) ? view.pool.node_child(unit)[lane] : std::numeric_limits<child_t>::max();
      separator = (lane < fanout) ? view.pool.node_keys(unit)[lane] : molt_key_pad<vertex_t>;
      // The reserved root slot holds the frozen body descriptor, not a
      // separator. Padding the lane's copy is how it stays out of the selection
      // without a special case inside the loop.
      if (skip_last && (top == 0) && (lane == fanout - 1)) {
        separator = molt_key_pad<vertex_t>;
      }
      reload = false;
    }

    auto const slot = molt_next_child(separator, stack_seen[top], lane, fanout);
    if (slot < 0) {
      if (top == 0) { break; }
      --top;
      ++level;
      reload = true;
      continue;
    }
    stack_seen[top] |= uint32_t{1} << static_cast<uint32_t>(slot);

    auto const u = static_cast<molt_unit_t>(__shfl_sync(raft::warp_full_mask(), child, slot));
    if (molt_child_is_pad<vertex_t, edge_t>(static_cast<child_t>(u))) { continue; }

    if (level == 2) {
      // only_outside_body: the frozen consecutive run is emitted separately.
      // Insert does not keep leaves consecutive, so the non-overflow caller
      // walks every child (insert: "Extract walks every child").
      if (!only_outside_body || !molt_unit_in_body<vertex_t, edge_t>(u, base, body_n)) {
        count = molt_emit_leaf(view.pool, cls, u, out, count, lane, store);
      }
    } else {
      ++top;
      --level;
      stack_unit[top] = u;
      stack_seen[top] = 0;
      reload          = true;
    }
  }

  return count;
}

/// 52e / 50: a miss in the body leaf checks overflow leaves, not a second
/// descent. Overflow children sit in the index outside the frozen body run.
template <typename vertex_t, typename edge_t>
__device__ bool molt_overflow_has_key(molt_device_view_t<vertex_t, edge_t> const& view,
                                      uint64_t locator,
                                      molt_unit_t base,
                                      uint32_t body_n,
                                      vertex_t key,
                                      uint32_t lane,
                                      bool only_outside_body = true)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  using child_t         = typename geometry::child_t;
  auto constexpr fanout = geometry::fanout;
  auto const cls        = geometry::multi_leaf_class;
  auto const height     = molt_height(locator);
  auto const skip_last  = molt_has_overflow(locator);

  molt_unit_t stack_unit[molt_descriptor_t::max_height_needed];
  uint32_t stack_slot[molt_descriptor_t::max_height_needed];

  int top       = 0;
  auto level    = height;
  stack_unit[0] = molt_root(locator);
  stack_slot[0] = 0;

  child_t child{};
  bool reload = true;

  while (true) {
    if (reload) {
      auto const unit = stack_unit[top];
      child =
        (lane < fanout) ? view.pool.node_child(unit)[lane] : std::numeric_limits<child_t>::max();
      reload = false;
    }

    auto const slot = static_cast<int>(stack_slot[top]++);
    if (slot >= static_cast<int>(fanout)) {
      if (top == 0) { break; }
      --top;
      ++level;
      reload = true;
      continue;
    }
    if (skip_last && (top == 0) && (slot == static_cast<int>(fanout - 1))) { continue; }

    auto const u = static_cast<molt_unit_t>(__shfl_sync(raft::warp_full_mask(), child, slot));
    if (molt_child_is_pad<vertex_t, edge_t>(static_cast<child_t>(u))) { continue; }

    if (level == 2) {
      if ((!only_outside_body || !molt_unit_in_body<vertex_t, edge_t>(u, base, body_n)) &&
          molt_leaf_has_key<vertex_t, edge_t>(view.pool, cls, u, key, lane)) {
        return true;
      }
    } else {
      ++top;
      --level;
      stack_unit[top] = u;
      stack_slot[top] = 0;
      reload          = true;
    }
  }
  return false;
}

template <typename vertex_t, typename edge_t>
__device__ bool molt_overflow_has_key_thread(molt_device_view_t<vertex_t, edge_t> const& view,
                                             uint64_t locator,
                                             molt_unit_t base,
                                             uint32_t body_n,
                                             vertex_t key,
                                             bool only_outside_body = true)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  using child_t         = typename geometry::child_t;
  auto constexpr fanout = geometry::fanout;
  auto const cls        = geometry::multi_leaf_class;
  auto const height     = molt_height(locator);
  auto const skip_last  = molt_has_overflow(locator);

  molt_unit_t stack_unit[molt_descriptor_t::max_height_needed];
  uint32_t stack_slot[molt_descriptor_t::max_height_needed];

  int top           = 0;
  auto level        = height;
  stack_unit[0]     = molt_root(locator);
  stack_slot[0]     = 0;

  while (true) {
    auto const unit = stack_unit[top];
    auto const slot = static_cast<int>(stack_slot[top]++);
    if (slot >= static_cast<int>(fanout)) {
      if (top == 0) { break; }
      --top;
      ++level;
      continue;
    }
    if (skip_last && (top == 0) && (slot == static_cast<int>(fanout - 1))) { continue; }

    auto const u = static_cast<molt_unit_t>(view.pool.node_child(unit)[slot]);
    if (molt_child_is_pad<vertex_t, edge_t>(static_cast<child_t>(u))) { continue; }

    if (level == 2) {
      if ((!only_outside_body || !molt_unit_in_body<vertex_t, edge_t>(u, base, body_n)) &&
          molt_leaf_has_key_thread_n<vertex_t, edge_t>(
            view.pool, cls, u, key, static_cast<uint32_t>(geometry::max_slots))) {
        return true;
      }
    } else {
      ++top;
      --level;
      stack_unit[top] = u;
      stack_slot[top] = 0;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// the three reads
// ---------------------------------------------------------------------------

/**
 * @brief Is @p key a neighbour of @p v? (requirement 50).
 *
 * Inline and height 1 are one compare on a descriptor or one leaf ballot. Above
 * that this DESCENDS THE INDEX. Scan walks the body; lookup does not, because
 * searching the body was measured against the descent and lost everywhere (50b).
 * Two reasons, both structural rather than incidental:
 * finding `base` costs a traversal of its own, so a body search pays the descent
 * AND a search on top of it, and a 128 B node carries 16 separators where a 32 B
 * leaf minimum carries one, so the index is simply the denser thing to fetch.
 * Do not reintroduce it here; the numbers are in requirement 50b.
 *
 * The leaf's slot count comes from the descriptor only at height 1; above that a
 * vertex uses the largest class throughout (item 33), so it is a constant.
 *
 * On the claim bit, because it looks like an omission and is not: leaf_mask() is
 * the raw word and bit `claim_bit` may be set by a concurrent splitter, but
 * `lane < slots` bounds the ballot to lanes below it, so that bit of `hit` is
 * always clear and cannot survive the and. The guard is already there for
 * addressing reasons; do not simplify it away (decision A6, Part F 5).
 */
/**
 * @p has_levels is GRAPH-GLOBAL and therefore a constant the caller can supply as
 * a literal. Doing so is worth real time rather than being tidiness: it reaches
 * the partitioned probe as a runtime bool otherwise, so the compiler emits the
 * whole level walk on a query that cannot take it, and the live registers cut
 * occupancy in a kernel that is latency-bound. Measured at 13 ns per query on the
 * warp form, against a 340 ns query.
 *
 * `iceberg` is graph-global too but is deliberately NOT hoisted with it, and is
 * read off the view instead. It buys nothing: the level walk's cost is live
 * growth pointers, while iceberg only selects between two ways of computing the
 * next bucket index — one of which the loop was already computing as a select.
 * So it adds no load and no register, and a second template flag would double the
 * instantiations of both lookup kernels to compile out one arithmetic select.
 * Promote it if measurement disagrees; molt_dispatch_flags is where.
 *
 * The batch launch passes the literal through the kernel's template argument;
 * the three-argument overload below reads the view for callers where one query's
 * cost does not matter.
 */
template <typename vertex_t, typename edge_t>
__device__ bool molt_lookup(molt_device_view_t<vertex_t, edge_t> const& view,
                            vertex_t v,
                            vertex_t key,
                            bool has_levels)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const lane = static_cast<uint32_t>(threadIdx.x % raft::warp_size());

  // See molt_lookup_thread: BOTH empty values have to be rejected before any
  // leaf compare, or a query for one would match the emptiness itself
  // (requirement 134).
  if (!molt_slot_live<vertex_t>(key)) { return false; }

  auto const desc = view.descriptors[v];

  if (view.is_inline(v)) {
    auto const loc = desc.locator;
    auto const d   = molt_degree_of(desc);
    auto const hit = (molt_inline_key<vertex_t>(loc, 0) == key) ||
                     ((d == 2) && (molt_inline_key<vertex_t>(loc, 1) == key));
    return hit;
  }

  auto const locator = desc.locator;
  auto const height  = molt_height(locator);
  if (height == 0) { return false; }

  if (height == 1) {
    // The degree is the leaf's live count at height 1, and it is already in a
    // register: one load instead of two, no mask (requirement 133).
    return molt_leaf_has_key_n(view.pool,
                               molt_size_class(locator),
                               molt_root(locator),
                               key,
                               lane,
                               static_cast<uint32_t>(molt_degree_of(desc)));
  }

  // Requirement 136; see molt_lookup_thread for why the test sits here.
  if (molt_is_partitioned(height)) {
    auto const root   = molt_root(locator);
    auto const levels = has_levels ? view.growth.levels_at(height, root) : uint32_t{1};
    auto const nb     = molt_partition_range<vertex_t, edge_t>(locator, molt_degree_of(desc));
    auto const base0 = (levels > 1u)
                         ? static_cast<molt_unit_t>(view.growth.level_at(root, 0).base)
                         : root;
    return molt_partition_has_key_warp<vertex_t, edge_t>(view.pool,
                                                        view.growth,
                                                        view.ov,
                                                        static_cast<uint64_t>(root),
                                                        base0,
                                                        nb,
                                                        levels,
                                                        key,
                                                        lane,
                                                        view.iceberg);
  }

  auto unit = molt_root(locator);
  auto const overflow = molt_has_overflow(locator);
  auto const root     = unit;
  auto const body =
    overflow ? molt_body_of_warp(view.pool, view.descriptors[v], lane) : molt_body_t{};

  for (auto level = height; level > 1; --level) {
    auto separator = (lane < geometry::fanout) ? view.pool.node_keys(unit)[lane]
                                              : molt_key_pad<vertex_t>;
    // Only the bottom level of an overflow vertex reads a child (45e), so on
    // every other level this load is not issued at all rather than issued and
    // discarded.
    auto const filter = overflow && (level == 2);
    // 52d: last two root slots are (overflow run) and (body_n, leaf_base).
    if (overflow && (unit == root) && (lane >= geometry::fanout - molt_overflow_run_slot_back)) {
      separator = molt_key_pad<vertex_t>;
    }
    // Overflow children must not steal the body range (45e). Descent stays
    // in the frozen run; a miss then checks overflow (50 / 52e).
    if (filter) {
      auto const child =
        (lane < geometry::fanout) ? static_cast<molt_unit_t>(view.pool.node_child(unit)[lane])
                                  : molt_descriptor_t::invalid_unit;
      if (!molt_unit_in_body<vertex_t, edge_t>(child, body.base, body.n)) {
        separator = molt_key_pad<vertex_t>;
      }
    }
    auto const slot = molt_select_child(separator, key, lane, geometry::fanout);

    if (slot < 0) {
      if (!overflow) { return false; }
      unit = molt_descriptor_t::invalid_unit;
      break;
    }

    unit = static_cast<molt_unit_t>(view.pool.node_child(unit)[slot]);
  }

  if (unit != molt_descriptor_t::invalid_unit &&
      molt_leaf_has_key(view.pool, geometry::multi_leaf_class, unit, key, lane)) {
    return true;
  }
  if (!overflow) { return false; }
  return molt_ov_has_key_warp<vertex_t, edge_t>(
    view.pool,
    molt_ov_root_of<vertex_t, edge_t>(view.pool, root),
    molt_ov_height_of<vertex_t, edge_t>(view.pool, root),
    key,
    lane);
}

/// Reads the graph-global flag for a caller that is not the batch launch. See the
/// four-argument form for why the batch launch does not use this.
template <typename vertex_t, typename edge_t>
__device__ __forceinline__ bool molt_lookup(molt_device_view_t<vertex_t, edge_t> const& view,
                                            vertex_t v,
                                            vertex_t key)
{
  return molt_lookup(view, v, key, view.growth.rows != nullptr);
}

/**
 * @brief molt_lookup, one thread per query.
 *
 * Same descent and answer as molt_lookup. The warp form is still the right
 * choice for a single latency-bound probe; this form is the one the batch
 * launch uses. Selected with molt_lookup_mode_t.
 */
template <typename vertex_t, typename edge_t>
__device__ bool molt_lookup_thread(molt_device_view_t<vertex_t, edge_t> const& view,
                                   vertex_t v,
                                   vertex_t key,
                                   bool has_levels)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  // THE TWO KEYS THE PADDING CONTRACT CANNOT ANSWER: an empty slot holds
  // molt_slot_dead or molt_slot_erased, so asking for either would match the
  // emptiness. Neither is a vertex id, so no edge can hold them and false is the
  // true answer (requirement 134). Two compares against constants, off the
  // critical path.
  if (!molt_slot_live<vertex_t>(key)) { return false; }

  auto const desc = view.descriptors[v];

  if (view.is_inline(v)) {
    auto const loc = desc.locator;
    auto const d   = molt_degree_of(desc);
    return (molt_inline_key<vertex_t>(loc, 0) == key) ||
           ((d == 2) && (molt_inline_key<vertex_t>(loc, 1) == key));
  }

  auto const locator = desc.locator;
  auto const height  = molt_height(locator);
  if (height == 0) { return false; }

  if (height == 1) {
    // The leaf IS the vertex, so its live count is the degree — already loaded,
    // same 16 B descriptor line as the locator. No mask load, and no dependent
    // load anywhere in the probe (requirement 133).
    auto const cls = molt_size_class(locator);
    auto const n   = static_cast<uint32_t>(molt_degree_of(desc));

    return molt_leaf_has_key_thread_n<vertex_t, edge_t>(
      view.pool, cls, molt_root(locator), key, n);
  }

  // Requirement 136. Placed HERE, between the height-1 return and the descent,
  // and not with the other height tests above: a height-0 or height-1 vertex has
  // already returned, so those paths pay nothing for this branch, and the only
  // callers that reach it are exactly the ones that would otherwise descend.
  if (molt_is_partitioned(height)) {
    auto const root   = molt_root(locator);
    auto const levels = has_levels ? view.growth.levels_at(height, root) : uint32_t{1};
    auto const nb     = molt_partition_range<vertex_t, edge_t>(locator, molt_degree_of(desc));
    auto const base0 = (levels > 1u)
                         ? static_cast<molt_unit_t>(view.growth.level_at(root, 0).base)
                         : root;
    return molt_partition_has_key_thread<vertex_t, edge_t>(view.pool,
                                                           view.growth,
                                                           view.ov,
                                                           static_cast<uint64_t>(root),
                                                           base0,
                                                           nb,
                                                           levels,
                                                           key,
                                                           view.iceberg,
                                                           view.sector);
  }

  auto unit = molt_root(locator);
  auto const overflow = molt_has_overflow(locator);
  auto const root     = unit;
  auto const last     = geometry::fanout - 1;
  auto const base =
    overflow ? static_cast<molt_unit_t>(view.pool.node_child(root)[last]) : molt_unit_t{0};
  auto const body_n =
    overflow ? molt_unpack_body_n(view.pool.node_keys(root)[last]) : uint32_t{0};

  for (auto level = height; level > 1; --level) {
    auto const keys = view.pool.node_keys(unit);
    auto const chs  = view.pool.node_child(unit);

    // Both loop-invariant per level. They used to be re-evaluated per slot,
    // `fanout` times, to answer the same question.
    auto const n = (overflow && (unit == root))
                     ? (geometry::fanout - molt_overflow_run_slot_back)
                     : geometry::fanout;
    auto const filter = overflow && (level == 2);

    int slot = -1;
    if (!filter) {
      slot = molt_sep_select<vertex_t>(keys, n, key);
    } else {
      // The one case that has to look at the children as well as the
      // separators: at the bottom level of an overflow vertex the body run and
      // the overflow tree share a node, and only the body's children are
      // reachable from here (item 41).
      vertex_t best = vertex_t{};
      for (uint32_t i = 0; i < n; ++i) {
        if (!molt_unit_in_body<vertex_t, edge_t>(
              static_cast<molt_unit_t>(chs[i]), base, body_n)) {
          continue;
        }
        auto const separator = keys[i];
        if ((separator <= key) && ((slot < 0) || (separator > best))) {
          best = separator;
          slot = static_cast<int>(i);
        }
      }
    }

    if (slot < 0) {
      if (!overflow) { return false; }
      unit = molt_descriptor_t::invalid_unit;
      break;
    }

    unit = static_cast<molt_unit_t>(chs[slot]);
  }

  // The capacity, not a live count: at height >= 2 the per-leaf count is not
  // derivable from the degree, so the probe relies on the padding contract to
  // reject a dead slot instead (requirement 134).
  if (unit != molt_descriptor_t::invalid_unit &&
      molt_leaf_has_key_thread_n<vertex_t, edge_t>(view.pool,
                                                   geometry::multi_leaf_class,
                                                   unit,
                                                   key,
                                                   static_cast<uint32_t>(geometry::max_slots))) {
    return true;
  }
  if (!overflow) { return false; }
  return molt_ov_has_key<vertex_t, edge_t>(
    view.pool,
    molt_ov_root_of<vertex_t, edge_t>(view.pool, root),
    molt_ov_height_of<vertex_t, edge_t>(view.pool, root),
    key);
}

/// Reads the graph-global flag, as the warp form's three-argument overload does.
template <typename vertex_t, typename edge_t>
__device__ __forceinline__ bool molt_lookup_thread(
  molt_device_view_t<vertex_t, edge_t> const& view, vertex_t v, vertex_t key)
{
  return molt_lookup_thread(view, v, key, view.growth.rows != nullptr);
}

/// the degree, from lane 0 of the descriptor and nothing else (requirement 51).
/// Ties CSR's offsets[v+1] - offsets[v], and unlike the other two it needs no
/// warp: every lane computes the same answer from the same load
template <typename vertex_t, typename edge_t>
__device__ edge_t molt_degree(molt_device_view_t<vertex_t, edge_t> const& view, vertex_t v)
{
  return view.degree(v);
}

/**
 * @brief Append the live keys of one leaf at @p at, returning the new count.
 *
 * The whole block is one warp-wide load — a class-2 leaf is exactly 31 keys plus
 * the mask word, so 32 lanes cover it — and the mask turns dead slots into
 * nothing at all rather than into a compare (item 57).
 *
 * Output order inside a leaf is SLOT order, which is ascending at build and is
 * not promised afterwards: ordering lives between leaves, in the separators, and
 * never inside one (item 5). A caller that needs a globally sorted row after
 * mutation sorts each leaf's <=31 keys, which is why leaf granularity is the
 * unit every algorithm in section 9 works in.
 */
template <typename vertex_t, typename edge_t>
__device__ edge_t molt_emit_leaf(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                 uint32_t size_class,
                                 molt_unit_t unit,
                                 raft::device_span<vertex_t> out,
                                 edge_t at,
                                 uint32_t lane,
                                 bool store)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const slots = static_cast<uint32_t>(geometry::class_slots(size_class));

  // Liveness is the key itself, not a mask bit: this lane's slot is live exactly
  // when it does not hold the pad sentinel (requirement 134). The key load moves
  // above the ballot as a result, which is strictly better ordering — it no
  // longer waits on a separate mask load to know whether to issue.
  auto const mine   = (lane < slots) ? pool.leaf_keys(size_class, unit)[lane]
                                     : molt_slot_dead<vertex_t>;
  auto const live   = (lane < slots) && molt_slot_live<vertex_t>(mine);
  auto const ballot = __ballot_sync(raft::warp_full_mask(), live);

  if (live && store) {
    auto const rank = __popc(ballot & ~(raft::warp_full_mask() << lane));
    out[at + rank]  = mine;
  }

  return at + static_cast<edge_t>(__popc(ballot));
}

template <typename vertex_t, typename edge_t>
__device__ edge_t molt_emit_ov(molt_pool_view_t<vertex_t, edge_t> const& pool,
                               molt_unit_t unit,
                               uint32_t ov_h,
                               raft::device_span<vertex_t> out,
                               edge_t at,
                               uint32_t lane,
                               bool store = true)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  if (ov_h <= 1) {
    return molt_emit_leaf(pool, geometry::multi_leaf_class, unit, out, at, lane, store);
  }
  auto const* ks = pool.node_keys(unit);
  auto const* ch = pool.node_child(unit);
  for (uint32_t i = 0; i < geometry::fanout; ++i) {
    if (ks[i] == molt_key_pad<vertex_t>) { continue; }
    at = molt_emit_ov<vertex_t, edge_t>(
      pool, static_cast<molt_unit_t>(ch[i]), ov_h - 1, out, at, lane, store);
  }
  return at;
}

/**
 * @brief molt_emit_leaf at a KNOWN offset, with the live COUNT already in hand.
 *
 * Two things removed against molt_emit_leaf, and both are why the body run pays.
 * There is no return value, so the caller does not chain leaf i+1's offset onto
 * leaf i's popcount — with the offsets precomputed the reads of a whole run are
 * independent and the hardware keeps them in flight. And the count arrives by
 * shuffle from the lane that already derived it, so a leaf costs one coalesced
 * key load and one predicated store, with no __ballot_sync per leaf.
 *
 * Simpler than the mask version it replaces, not just different: with the live
 * slots a dense prefix (requirement 132) a lane's output rank IS its lane, so the
 * popcount of the mask bits below the lane is gone too (requirement 134).
 */
template <typename vertex_t, typename edge_t>
__device__ void molt_emit_leaf_run(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                   uint32_t size_class,
                                   molt_unit_t unit,
                                   uint32_t n_live,
                                   raft::device_span<vertex_t> out,
                                   edge_t at,
                                   uint32_t lane,
                                   bool store = true)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const slots = static_cast<uint32_t>(geometry::class_slots(size_class));
  if (lane >= slots) { return; }

  // A BALLOT RATHER THAN "lane < n_live", which is what the sector rule takes
  // back. With a key pinned to its sector the live slots are a dense prefix of
  // each sector and not of the bucket, so a lane's output rank is no longer its
  // lane index: it is how many live slots sit below it. One ballot and a
  // popcount per leaf, which is exactly the mask-era cost this had dropped.
  // `n_live` stays in the signature because the caller's exclusive scan is
  // built from it and the two must agree.
  auto const mine  = pool.leaf_keys(size_class, unit)[lane];
  auto const alive = molt_slot_live<vertex_t>(mine);
  auto const mask  = __ballot_sync(raft::warp_full_mask(), alive);
  if (!alive) { return; }

  auto const rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
  if (rank >= n_live) { return; }

  // The ballot above is what keeps the key load alive when the store is off:
  // it is a warp intrinsic, so the load that feeds it is never dead.
  if (store) { out[at + static_cast<edge_t>(rank)] = mine; }
}

/**
 * @brief molt_emit_leaf for ONE THREAD, for a vertex that is a single leaf.
 *
 * The small-degree half of the range decomposition. A warp emitting a degree-3
 * vertex leaves 29 lanes idle and still pulls the block's one 32 B sector, so the
 * warp buys nothing; the measured scan gap against CSR is 4-7x at average degree
 * 15 and only 1.45x at degree 8192, which is that waste and nothing else.
 *
 * Only correct for height 1 — there is no descent here — which is exactly the
 * predicate the caller bins on. Output is slot order, the same as the warp
 * version, so a row extracted through either path is byte-identical.
 */
template <typename vertex_t, typename edge_t>
__device__ edge_t molt_emit_leaf_thread(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                        uint32_t size_class,
                                        molt_unit_t unit,
                                        raft::device_span<vertex_t> out,
                                        bool store = true)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const slots = static_cast<uint32_t>(geometry::class_slots(size_class));
  auto const keys  = pool.leaf_keys(size_class, unit);

  // Stops at the first pad rather than testing a mask bit per slot: the live
  // slots are a dense prefix (requirements 132, 134), so this both reads fewer
  // slots than the class and needs no second load.
  // The loop condition is the key itself, so turning the store off leaves the
  // load and the trip count exactly as they were.
  edge_t count = 0;
  for (uint32_t i = 0; i < slots; ++i) {
    if (keys[i] == molt_slot_dead<vertex_t>) { break; }
    if (store) { out[count] = keys[i]; }
    ++count;
  }

  return count;
}

/**
 * @brief Emit a CONSECUTIVE run of @p n multi-leaf-class blocks, one warp.
 *
 * Factored out of molt_range because requirement 136 gave it a second caller
 * with the same shape and a different provenance. The frozen overflow body is a
 * consecutive run recovered from a reserved root slot; a partitioned vertex's
 * buckets are a consecutive run whose length is arithmetic on the degree. Once
 * both are (base, n) there is one loop, not two.
 *
 * 32 leaves per round. The counts come back in ONE dependent step, the prefix
 * sum turns them into 32 output offsets, and only then are the keys read — so
 * the 32 key loads of a round depend on nothing but arithmetic on `base`. A
 * leaf-at-a-time loop that chained the offset onto the previous popcount would
 * serialise the whole run and give the sibling-pointer latency this structure
 * exists to avoid (52, 54, C6).
 *
 * Each lane derives its leaf's count by scanning to the first pad slot instead
 * of loading one mask word (requirement 134). That reads the leaf's own keys,
 * which is more words but not more round trips: they are the 128 B block the emit
 * below is about to read anyway, so the counting step doubles as its prefetch,
 * and the scan stops at the first pad. The run must NOT be assumed dense across
 * leaves — delete shrinks whichever leaf held the key, interior ones included,
 * and a partitioned run is not dense by construction since a bucket carries
 * whatever hashed to it.
 */
template <typename vertex_t, typename edge_t>
__device__ inline edge_t molt_emit_run_warp(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                            molt_unit_t base,
                                            uint32_t n,
                                            raft::device_span<vertex_t> out,
                                            edge_t at,
                                            uint32_t lane,
                                            bool store = true)
{
  using geometry    = molt_geometry_t<vertex_t, edge_t>;
  auto const cls    = geometry::multi_leaf_class;
  auto const stride = static_cast<molt_unit_t>(geometry::class_units(cls));
  auto const ways   = static_cast<uint32_t>(raft::warp_size());

  edge_t count = at;
  for (uint32_t first = 0; first < n; first += ways) {
    auto const leaf = first + lane;
    auto const mine =
      (leaf < n) ? molt_leaf_live<vertex_t, edge_t>(pool, cls, base + stride * leaf) : uint32_t{0};

    uint32_t total = 0;
    auto const at_j = molt_warp_exclusive_scan(mine, lane, &total);

    auto const round = cuda::std::min(ways, n - first);
    for (uint32_t j = 0; j < round; ++j) {
      molt_emit_leaf_run(pool,
                         cls,
                         base + stride * static_cast<molt_unit_t>(first + j),
                         __shfl_sync(raft::warp_full_mask(), mine, j),
                         out,
                         count + static_cast<edge_t>(__shfl_sync(raft::warp_full_mask(), at_j, j)),
                         lane,
                         store);
    }

    count += static_cast<edge_t>(total);
  }

  return count;
}

/**
 * @brief Every neighbour of @p v (requirement 52).
 *
 * Height 1 is one leaf. Height >= 2 with a frozen overflow body is still the
 * consecutive run plus overflow children. After insert the leaves are not a
 * consecutive interval (reused left leaf, bump-allocated siblings), so the
 * intact path walks every index child. Lookup already descends the index.
 *
 * A PARTITIONED vertex (requirement 136) is the easiest case in this function
 * rather than a new hard one, and that is the second dividend of hashing. Its
 * buckets are one consecutive run, its length is arithmetic on the degree, and so
 * the scan needs no traversal at all — where the indexed intact path has to walk
 * every index child to find out where its leaves are.
 *
 * ORDER, and it is the one thing a partitioned row gives up: keys come out in
 * BUCKET order, which is hash order, not ascending. Every other path in this
 * file emits a row ascending at build (molt_emit_leaf), and molt_extract_adjacency
 * documents that as the CSR round-trip contract — so a caller comparing a
 * partitioned row against CSR must sort it first. Nothing on the lookup path
 * cares, because a probe computes where to look rather than assuming an order.
 *
 * @p out must have room for `degree(v)` keys. Returns how many were written,
 * which is the number the caller should compare against the degree.
 *
 * @p store false walks the same storage and returns the same count without
 * writing, which is how the scan benchmark times the traversal alone rather
 * than the traversal plus a materialisation policy. It is a runtime flag and
 * not a template parameter on purpose: the value is warp-uniform and sits
 * behind a 128 B load, so the branch is free, while a second instantiation of
 * this whole chain is not. With @p store false @p out is never indexed and may
 * be empty.
 */
template <typename vertex_t, typename edge_t>
__device__ edge_t molt_range(molt_device_view_t<vertex_t, edge_t> const& view,
                             vertex_t v,
                             raft::device_span<vertex_t> out,
                             bool store = true)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const lane = static_cast<uint32_t>(threadIdx.x % raft::warp_size());

  if (view.is_inline(v)) {
    if (lane == 0 && store) {
      auto const loc = view.descriptors[v].locator;
      out[0]         = molt_inline_key<vertex_t>(loc, 0);
      if (molt_degree_of(view.descriptors[v]) == 2) { out[1] = molt_inline_key<vertex_t>(loc, 1); }
    }
    return static_cast<edge_t>(molt_degree_of(view.descriptors[v]));
  }

  auto const locator = view.descriptors[v].locator;
  auto const height  = molt_height(locator);

  if (height == 0) { return edge_t{0}; }
  if (height == 1) {
    return molt_emit_leaf(
      view.pool, molt_size_class(locator), molt_root(locator), out, edge_t{0}, lane, store);
  }

  // Requirement 136. One contiguous run per level, and every run's base and
  // length is known before any block is read, so the level loop costs bandwidth
  // rather than round trips. An ungrown vertex is one run and never reads
  // `growth`, which is the case an unmutated graph is entirely made of.
  if (molt_is_partitioned(height)) {
    auto const degree = molt_degree_of(view.descriptors[v]);
    auto const root   = molt_root(locator);
    auto const levels = view.growth.levels_at(height, root);
    auto const nb =
      molt_partition_range<vertex_t, edge_t>(locator, degree);

    auto const base0 = (levels > 1u)
                         ? static_cast<molt_unit_t>(view.growth.level_at(root, 0).base)
                         : root;

    auto count = molt_emit_run_warp<vertex_t, edge_t>(
      view.pool, base0, static_cast<uint32_t>(nb), out, edge_t{0}, lane, store);

    for (uint32_t i = 1; i < levels; ++i) {
      auto const lvl = view.growth.level_at(root, i);
      count          = molt_emit_run_warp<vertex_t, edge_t>(
        view.pool, lvl.base, static_cast<uint32_t>(lvl.buckets), out, count, lane, store);
    }
    return count;
  }

  using mask_t = typename geometry::mask_t;

  if (!molt_has_overflow(locator)) {
    return molt_emit_overflow(
      view, locator, molt_unit_t{0}, uint32_t{0}, out, edge_t{0}, lane, false, store);
  }

  auto const body = molt_body_of_warp(view.pool, view.descriptors[v], lane);

  edge_t count = molt_emit_run_warp<vertex_t, edge_t>(
    view.pool, body.base, body.n, out, edge_t{0}, lane, store);

  auto const root = molt_root(locator);
  return molt_emit_ov<vertex_t, edge_t>(
    view.pool,
    molt_ov_root_of<vertex_t, edge_t>(view.pool, root),
    molt_ov_height_of<vertex_t, edge_t>(view.pool, root),
    out,
    count,
    lane,
    store);
}

// ---------------------------------------------------------------------------
// batch launches
// ---------------------------------------------------------------------------

// Lane 0 of a descriptor, which is the vertex's degree and nothing else, or 0 at
// the padding entry so that an exclusive scan of num_vertices + 1 of these is
// the offset array. Same padding trick as molt_shape_field_t (molt_build.cuh)
// and leaf_count_t (leaf_utils.cuh). Also the functor the molt_graph_t
// constructor's edge-count check uses, which is why it is here and not in an
// anonymous namespace.
template <typename vertex_t, typename edge_t>
struct molt_degree_t {
  raft::device_span<molt_descriptor_t const> descriptors{};

  __device__ edge_t operator()(size_t v) const
  {
    return (v < descriptors.size()) ? static_cast<edge_t>(molt_degree_of(descriptors[v]))
                                    : edge_t{0};
  }
};

// one warp per query, grid stride. A query is a whole warp because a block
// compare is a warp instruction (requirement 55: a key-by-key port of anything
// here serialises the structure's advantage away).
template <typename vertex_t, typename edge_t, bool has_levels>
__global__ static void molt_lookup_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                          raft::device_span<vertex_t const> majors,
                                          raft::device_span<vertex_t const> minors,
                                          raft::device_span<uint8_t> found)
{
  // size_t, NOT unsigned: a warp per vertex over 2^27 vertices is 2^25 blocks, so
  // blockIdx.x * blockDim.x reaches 2^32 and wraps, and the last blocks then
  // rewrite the rows of the first. Measured as ~4 M vertices scanned to the wrong
  // degree on the scale-27 hub before this cast existed.
  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = static_cast<uint32_t>(tid % raft::warp_size());
  size_t idx      = tid / raft::warp_size();

  while (idx < majors.size()) {
    auto const hit = molt_lookup(view, majors[idx], minors[idx], has_levels);
    if (lane == 0) { found[idx] = hit ? uint8_t{1} : uint8_t{0}; }

    idx += gridDim.x * (blockDim.x / raft::warp_size());
  }
}

// one thread per query, grid stride, CSR-shaped grid. The counterpart of
// molt_lookup_kernel; see molt_lookup_thread for why both exist
template <typename vertex_t, typename edge_t, bool has_levels>
__global__ static void molt_lookup_thread_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                 raft::device_span<vertex_t const> majors,
                                                 raft::device_span<vertex_t const> minors,
                                                 raft::device_span<uint8_t> found)
{
  size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;

  while (idx < majors.size()) {
    found[idx] = molt_lookup_thread(view, majors[idx], minors[idx], has_levels)
                   ? uint8_t{1}
                   : uint8_t{0};
    idx += static_cast<size_t>(gridDim.x) * blockDim.x;
  }
}

/// v's slice of a CSR-shaped key buffer, from the offsets either side of it.
template <typename vertex_t, typename edge_t>
__device__ inline raft::device_span<vertex_t> molt_row_of(
  raft::device_span<edge_t const> offsets, raft::device_span<vertex_t> keys, size_t v)
{
  auto const first = offsets[v];
  return raft::device_span<vertex_t>(keys.data() + first,
                                     static_cast<size_t>(offsets[v + 1] - first));
}

// one warp per vertex over a LIST of vertices, for the large bin of the range
// decomposition. Same body as molt_range_kernel with the vertex indirected
template <typename vertex_t, typename edge_t>
__global__ static void molt_range_warp_bin_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                  raft::device_span<vertex_t const> vertices,
                                                  raft::device_span<edge_t const> offsets,
                                                  raft::device_span<vertex_t> keys,
                                                  raft::device_span<edge_t> counts,
                                                  bool store = true)
{
  // size_t, NOT unsigned: a warp per vertex over 2^27 vertices is 2^25 blocks, so
  // blockIdx.x * blockDim.x reaches 2^32 and wraps, and the last blocks then
  // rewrite the rows of the first. Measured as ~4 M vertices scanned to the wrong
  // degree on the scale-27 hub before this cast existed.
  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = static_cast<uint32_t>(tid % raft::warp_size());
  size_t idx      = tid / raft::warp_size();

  while (idx < vertices.size()) {
    auto const v = vertices[idx];
    // The row is derived from the offsets only when it will be written. A walk
    // reads neither `offsets` nor `keys`, so the pass is the traversal alone.
    auto const row = store ? molt_row_of<vertex_t, edge_t>(offsets, keys, v)
                           : raft::device_span<vertex_t>{};

    auto const written = molt_range(view, v, row, store);

    if (lane == 0) { counts[v] = written; }

    idx += gridDim.x * (blockDim.x / raft::warp_size());
  }
}

// one thread per vertex over a LIST of vertices, for the small bin: height 0 or a
// single leaf of a class the caller decided is not worth a warp
template <typename vertex_t, typename edge_t>
__global__ static void molt_range_thread_bin_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                    raft::device_span<vertex_t const> vertices,
                                                    raft::device_span<edge_t const> offsets,
                                                    raft::device_span<vertex_t> keys,
                                                    raft::device_span<edge_t> counts,
                                                    bool store = true)
{
  size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;

  while (idx < vertices.size()) {
    auto const v = vertices[idx];

    if (view.is_inline(v)) {
      auto const loc = view.descriptors[v].locator;
      if (store) {
        auto const first = offsets[v];
        keys[first]      = molt_inline_key<vertex_t>(loc, 0);
        if (molt_degree_of(view.descriptors[v]) == 2) {
          keys[first + 1] = molt_inline_key<vertex_t>(loc, 1);
        }
      }
      counts[v] = static_cast<edge_t>(molt_degree_of(view.descriptors[v]));
    } else {
      auto const locator = view.descriptors[v].locator;
      auto const row     = store ? molt_row_of<vertex_t, edge_t>(offsets, keys, v)
                                 : raft::device_span<vertex_t>{};
      counts[v]          = (molt_height(locator) == 0)
                             ? edge_t{0}
                             : molt_emit_leaf_thread(view.pool,
                                              molt_size_class(locator),
                                              molt_root(locator),
                                              row,
                                              store);
    }

    idx += static_cast<size_t>(gridDim.x) * blockDim.x;
  }
}

// one warp per vertex, each writing its own row of a CSR-shaped output
template <typename vertex_t, typename edge_t>
__global__ static void molt_range_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                         raft::device_span<edge_t const> offsets,
                                         raft::device_span<vertex_t> keys,
                                         raft::device_span<edge_t> counts,
                                         bool store = true)
{
  // size_t, NOT unsigned: a warp per vertex over 2^27 vertices is 2^25 blocks, so
  // blockIdx.x * blockDim.x reaches 2^32 and wraps, and the last blocks then
  // rewrite the rows of the first. Measured as ~4 M vertices scanned to the wrong
  // degree on the scale-27 hub before this cast existed.
  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = static_cast<uint32_t>(tid % raft::warp_size());
  size_t idx      = tid / raft::warp_size();

  while (idx < counts.size()) {
    auto const v   = static_cast<vertex_t>(idx);
    auto const row = store ? molt_row_of<vertex_t, edge_t>(offsets, keys, idx)
                           : raft::device_span<vertex_t>{};

    auto const written = molt_range(view, v, row, store);

    if (lane == 0) { counts[idx] = written; }

    idx += gridDim.x * (blockDim.x / raft::warp_size());
  }
}

/// Turns a runtime bool into the matching compile-time one and calls @p f with
/// it. Four lines rather than two copies of a launch.
template <typename f_t>
void molt_dispatch_flags(bool a, f_t f)
{
  if (a) {
    f(std::true_type{});
  } else {
    f(std::false_type{});
  }
}


/**
 * @brief One thread per LEVEL of one query. See molt_lookup_tile.
 *
 * WHY THE LEVELS AND NOT THE BUCKETS. Within a level there is nothing to split:
 * the counter build reports 1.00 buckets per level and `walk found 1 100%`, so
 * the home bucket answers and a second probe is the exception. ACROSS levels
 * there is everything to split, because the addresses are independent — level
 * i's bucket needs only the key's product advanced i times, which is register
 * work — while the serial walk turns them into a dependent chain. At four
 * levels the counter measures `levels/q 4.00` with every level at 100%, so an
 * absent query pays the full depth in sequence.
 *
 * NO EARLY EXIT BETWEEN LANES, deliberately. A lane that would be skipped has
 * already issued its load by the time another lane hits, and the overflow
 * word's level set names every level at depth anyway (nb0 is pinned at build,
 * so a vertex built at degree 112 funnels every later key through 4 words and
 * every bit ends up set), so there is nothing a skip would have saved.
 *
 * Every lane runs to the same ballot, including lanes past the end of the
 * batch, because __ballot_sync needs the whole warp to arrive.
 */
template <typename vertex_t, typename edge_t, bool has_levels>
__global__ static void molt_lookup_level_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                raft::device_span<vertex_t const> majors,
                                                raft::device_span<vertex_t const> minors,
                                                raft::device_span<uint8_t> found)
{
  using geometry      = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr tile = molt_lookup_tile;

  auto const gtid = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const q    = gtid / tile;
  auto const l    = static_cast<uint32_t>(gtid % tile);

  // The tile's four lanes are contiguous in the warp, so its slice of the
  // ballot is a nibble at a fixed offset.
  auto const lane      = static_cast<uint32_t>(threadIdx.x % raft::warp_size());
  auto const tile_base = lane & ~(tile - 1u);
  auto const tile_mask = ((1u << tile) - 1u) << tile_base;

  auto const active = q < majors.size();
  bool hit          = false;

  if (active) {
    auto const v   = majors[q];
    auto const key = minors[q];

    if ((v >= 0) && (static_cast<size_t>(v) < view.descriptors.size())) {
      // ONE BROADCAST. All four lanes read the same descriptor, so the tile pays
      // what a single thread pays and every lane then knows the shape without
      // being told.
      auto const desc    = view.descriptors[v];
      auto const locator = desc.locator;
      auto const degree  = molt_degree_of(desc);

      if (view.is_inline(v)) {
        if (l == 0) {
          hit = (molt_inline_key<vertex_t>(locator, 0) == key) ||
                ((degree == 2) && (molt_inline_key<vertex_t>(locator, 1) == key));
        }
      } else {
        auto const height = molt_height(locator);
        if (height == 1) {
          // The one shape where splitting the SLOTS is free: the leaf is the
          // vertex, its live count is the degree, and four lanes stride it.
          auto const cls   = molt_size_class(locator);
          auto const n     = static_cast<uint32_t>(degree);
          auto const* keys = view.pool.leaf_keys(cls, molt_root(locator));
          for (uint32_t s = l; s < n; s += tile) {
            if (keys[s] == key) { hit = true; }
          }
        } else if (molt_is_partitioned(height)) {
          auto const root   = static_cast<uint64_t>(molt_root(locator));
          auto const levels = has_levels ? view.growth.levels_at(height, root) : uint32_t{1};
          auto const nb0    = molt_partition_range<vertex_t, edge_t>(locator, degree);

          // This lane's level product, reached the way placement reached it.
          // Register work only, so all four addresses exist before any load.
          auto h = molt_key_product<vertex_t>(key);
          for (uint32_t i = 0; i < l; ++i) { h = molt_next_level_product(h); }

          for (uint32_t r = 0; (r * tile + l) < levels; ++r) {
            auto const li = r * tile + l;

            molt_unit_t base{};
            molt_unit_t nb{};
            if (li == 0) {
              base = (levels > 1u)
                       ? static_cast<molt_unit_t>(view.growth.level_at(root, 0).base)
                       : molt_root(locator);
              nb   = nb0;
            } else {
              auto const lv = view.growth.level_at(root, li);
              base          = lv.base;
              nb            = lv.buckets;
            }

            if (molt_level_has_key_thread<vertex_t, edge_t>(
                  view.pool, base, nb, h, key, view.iceberg, view.ov, view.sector)) {
              hit = true;
              break;
            }

            // Forward by a whole tile, so the next round lands on this lane's
            // next level rather than on its neighbour's.
            for (uint32_t i = 0; i < tile; ++i) { h = molt_next_level_product(h); }
          }
        } else if (l == 0) {
          // A tree still descends, and the descent is inherently serial, so one
          // lane takes it and the other three sit out.
          hit = molt_lookup_thread<vertex_t, edge_t>(view, v, key, has_levels);
        }
      }
    }
  }

  auto const any = __ballot_sync(raft::warp_full_mask(), hit) & tile_mask;
  if (active && (l == 0)) { found[q] = (any != 0u) ? uint8_t{1} : uint8_t{0}; }
}

/// How many work-list items a query emits for the true-level modes. One for
/// every non-partitioned shape (inline, height-1 leaf, tree, or an out-of-range
/// vertex), which a single thread settles with molt_lookup_thread; for a
/// partitioned hub it is the level count, or that count clamped to
/// molt_lookup_tile under the capped submode. The counting range runs to n+1 so
/// the exclusive scan produces the n+1 offsets in one pass, exactly as
/// molt_extract_prepare does; the i == n cell returns 0.
template <typename vertex_t, typename edge_t>
struct molt_query_items_t {
  molt_device_view_t<vertex_t, edge_t> view;
  raft::device_span<vertex_t const> majors;
  bool capped;

  __device__ edge_t operator()(size_t q) const
  {
    if (q >= majors.size()) { return edge_t{0}; }
    auto const v = majors[q];
    uint32_t items = 1u;
    if ((v >= 0) && (static_cast<size_t>(v) < view.descriptors.size())) {
      if (!view.is_inline(v)) {
        auto const loc    = view.descriptors[v].locator;
        auto const height = molt_height(loc);
        if (molt_is_partitioned(height)) {
          auto const root     = static_cast<uint64_t>(molt_root(loc));
          auto const has_lv   = view.growth.rows != nullptr;
          auto const levels   = has_lv ? view.growth.levels_at(height, root) : uint32_t{1};
          auto const nonzero  = levels < 1u ? 1u : levels;
          items = capped ? (nonzero < molt_lookup_tile ? nonzero : molt_lookup_tile) : nonzero;
        }
      }
    }
    return static_cast<edge_t>(items);
  }
};

/// Scatters the query index into each of its work-list slots: query q owns
/// item_q[offsets[q] .. offsets[q+1]). The per-item level index is then
/// t - offsets[q] in the probe kernel, so no second array is materialised.
template <typename vertex_t, typename edge_t>
__global__ static void molt_worklist_fill_kernel(raft::device_span<edge_t const> offsets,
                                                 raft::device_span<edge_t> item_q)
{
  auto const q = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  if (q + 1 >= offsets.size()) { return; }
  for (edge_t t = offsets[q]; t < offsets[q + 1]; ++t) {
    item_q[static_cast<size_t>(t)] = static_cast<edge_t>(q);
  }
}

/// One thread per work-list item. A non-partitioned query has a single item and
/// takes the ordinary serial probe; a partitioned query's items fan its levels
/// out across threads. @p capped strides the level space by molt_lookup_tile the
/// way molt_lookup_level_kernel does; uncapped gives every level its own thread
/// and never loops. found is pre-zeroed, so a thread only ever writes 1, which
/// makes the several threads of one query race on the same benign value.
template <typename vertex_t, typename edge_t, bool has_levels, bool capped>
__global__ static void molt_lookup_worklist_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                   raft::device_span<vertex_t const> majors,
                                                   raft::device_span<vertex_t const> minors,
                                                   raft::device_span<uint8_t> found,
                                                   raft::device_span<edge_t const> item_q,
                                                   raft::device_span<edge_t const> offsets)
{
  // The total item count lives in the last offset, on the device, so the launch
  // never had to read it back to the host. A grid-stride loop lets a fixed grid
  // cover any total: no host sync sizes it, and a batch heavier than the launch
  // just costs each thread an extra trip.
  auto const total  = static_cast<size_t>(offsets[offsets.size() - 1]);
  auto const stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  for (size_t t = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; t < total;
       t += stride) {
    auto const q = static_cast<size_t>(item_q[t]);
    auto const l = static_cast<uint32_t>(static_cast<edge_t>(t) - offsets[q]);

    auto const v   = majors[q];
    auto const key = minors[q];
    if ((v < 0) || (static_cast<size_t>(v) >= view.descriptors.size())) { continue; }

    auto const desc = view.descriptors[v];
    bool part       = false;
    uint32_t height = 0u;
    if (!view.is_inline(v)) {
      height = molt_height(desc.locator);
      part   = molt_is_partitioned(height);
    }

    if (!part) {
      // One item for this query; the serial probe answers every non-partitioned
      // shape, including an inline, a height-1 leaf, and a tree descent.
      if ((l == 0u) && molt_lookup_thread<vertex_t, edge_t>(view, v, key, has_levels)) {
        found[q] = uint8_t{1};
      }
      continue;
    }

    auto const loc    = desc.locator;
    auto const root   = static_cast<uint64_t>(molt_root(loc));
    auto const degree = molt_degree_of(desc);
    auto const levels = has_levels ? view.growth.levels_at(height, root) : uint32_t{1};
    auto const nb0    = molt_partition_range<vertex_t, edge_t>(loc, degree);

    // This thread's starting level product, advanced the way placement advanced it.
    auto h = molt_key_product<vertex_t>(key);
    for (uint32_t i = 0; i < l; ++i) { h = molt_next_level_product(h); }

    for (uint32_t li = l; li < levels;) {
      molt_unit_t base{};
      molt_unit_t nb{};
      if (li == 0u) {
        base = (levels > 1u) ? static_cast<molt_unit_t>(view.growth.level_at(root, 0).base)
                             : molt_root(loc);
        nb   = nb0;
      } else {
        auto const lv = view.growth.level_at(root, li);
        base          = lv.base;
        nb            = lv.buckets;
      }

      if (molt_level_has_key_thread<vertex_t, edge_t>(
            view.pool, base, nb, h, key, view.iceberg, view.ov, view.sector)) {
        found[q] = uint8_t{1};
        break;
      }

      if constexpr (capped) {
        for (uint32_t i = 0; i < molt_lookup_tile; ++i) { h = molt_next_level_product(h); }
        li += molt_lookup_tile;
      } else {
        break;  // uncapped: one level, one thread
      }
    }
  }
}

/// is edgelist[i] present? One entry per query
template <typename vertex_t, typename edge_t>
rmm::device_uvector<uint8_t> molt_lookup_edges(
  raft::handle_t const& handle,
  molt_device_view_t<vertex_t, edge_t> view,
  raft::device_span<vertex_t const> majors,
  raft::device_span<vertex_t const> minors,
  molt_lookup_mode_t mode = molt_lookup_mode_t::thread_per_query)
{
  CUGRAPH_EXPECTS(majors.size() == minors.size(),
                  "Invalid input argument: majors.size() != minors.size().");

  rmm::device_uvector<uint8_t> found(majors.size(), handle.get_stream());
  if (majors.size() == 0) { return found; }

  auto found_view = raft::device_span<uint8_t>(found.data(), found.size());

  // The graph-global flag becomes a TEMPLATE ARGUMENT here, which is the only
  // place that can do it: it is constant for the whole launch, and handing it to
  // the kernel as a value instead costs 13 ns of a 340 ns query because the
  // compiler then has to emit the level walk for queries that cannot take it.
  // Two instantiations, and an unmutated graph — the common case — gets the one
  // with that path compiled out.
  auto const has_levels = view.growth.rows != nullptr;

  if (mode == molt_lookup_mode_t::level_per_thread) {
    // tile lanes per query, so the launch is scaled by the tile rather than by
    // anything data dependent. See molt_lookup_tile.
    auto const total = majors.size() * molt_lookup_tile;
    auto const grid  = raft::grid_1d_thread_t(
      total, molt_probe_block_size, handle.get_device_properties().maxGridSize[0]);
    auto const launch = [&](auto l) {
      molt_lookup_level_kernel<vertex_t, edge_t, decltype(l)::value>
        <<<grid.num_blocks, grid.block_size, 0, handle.get_stream()>>>(
          view, majors, minors, found_view);
    };
    molt_dispatch_flags(has_levels, launch);
  } else if ((mode == molt_lookup_mode_t::true_level_uncapped) ||
             (mode == molt_lookup_mode_t::true_level_capped)) {
    // THE WORK-LIST PATH. Count each query's items, scan to offsets, scatter the
    // owning query into every slot, then launch one thread per item. The build
    // is per query-set and cannot be amortised across calls the way PageRank's
    // bucket list is, so it is timed inside the same call the caller measures.
    auto const capped = (mode == molt_lookup_mode_t::true_level_capped);
    auto const stream = handle.get_stream();
    auto const n      = majors.size();

    // Optional split timing: MOLT_TL_TIMING=1 prints the build and probe halves
    // separately, so the probe-only cost can be compared against the other modes
    // (whose lookup_ms is already probe-only). Off by default.
    bool const tl_timing = (std::getenv("MOLT_TL_TIMING") != nullptr);
    cudaEvent_t ev_begin{}, ev_built{}, ev_done{};
    if (tl_timing) {
      cudaEventCreate(&ev_begin);
      cudaEventCreate(&ev_built);
      cudaEventCreate(&ev_done);
      cudaEventRecord(ev_begin, stream);
    }

    thrust::fill(handle.get_thrust_policy(), found.begin(), found.end(), uint8_t{0});

    rmm::device_uvector<edge_t> offsets(n + 1, stream);
    thrust::transform_exclusive_scan(handle.get_thrust_policy(),
                                     thrust::make_counting_iterator(size_t{0}),
                                     thrust::make_counting_iterator(n + 1),
                                     offsets.begin(),
                                     molt_query_items_t<vertex_t, edge_t>{view, majors, capped},
                                     edge_t{0},
                                     thrust::plus<edge_t>{});

    // NO HOST READ OF THE TOTAL. item_q is sized to a cheap upper bound — the cap
    // for the capped submode, molt_max_levels for the uncapped — so the whole
    // build (zero, scan, scatter) and the probe all pipeline on the stream and
    // the caller's single sync is the only one. The probe's grid-stride loop
    // reads the real total from offsets[n] on the device.
    auto const bound    = capped ? molt_lookup_tile : molt_max_levels;
    auto const cap_items = n * static_cast<size_t>(bound);
    rmm::device_uvector<edge_t> item_q(cap_items, stream);
    auto const offsets_view = raft::device_span<edge_t const>(offsets.data(), offsets.size());
    auto const item_q_view  = raft::device_span<edge_t>(item_q.data(), item_q.size());

    auto const fill_grid = raft::grid_1d_thread_t(
      n, molt_probe_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_worklist_fill_kernel<vertex_t, edge_t>
      <<<fill_grid.num_blocks, fill_grid.block_size, 0, stream>>>(offsets_view, item_q_view);

    auto const item_q_const = raft::device_span<edge_t const>(item_q.data(), item_q.size());
    // A fixed grid sized to queries x tile; the grid-stride loop covers any total.
    auto const grid = raft::grid_1d_thread_t(
      n * molt_lookup_tile, molt_probe_block_size,
      handle.get_device_properties().maxGridSize[0]);
    if (tl_timing) { cudaEventRecord(ev_built, stream); }
    auto const launch = [&](auto l) {
      if (capped) {
        molt_lookup_worklist_kernel<vertex_t, edge_t, decltype(l)::value, true>
          <<<grid.num_blocks, grid.block_size, 0, stream>>>(
            view, majors, minors, found_view, item_q_const, offsets_view);
      } else {
        molt_lookup_worklist_kernel<vertex_t, edge_t, decltype(l)::value, false>
          <<<grid.num_blocks, grid.block_size, 0, stream>>>(
            view, majors, minors, found_view, item_q_const, offsets_view);
      }
    };
    molt_dispatch_flags(has_levels, launch);
    if (tl_timing) {
      cudaEventRecord(ev_done, stream);
      cudaEventSynchronize(ev_done);
      float build_ms = 0.f, probe_ms = 0.f;
      cudaEventElapsedTime(&build_ms, ev_begin, ev_built);
      cudaEventElapsedTime(&probe_ms, ev_built, ev_done);
      edge_t total_dbg{0};
      raft::update_host(&total_dbg, offsets.data() + n, 1, stream);
      handle.sync_stream();
      std::printf("TLTIME mode=%s build_ms=%.4f probe_ms=%.4f items=%lld\n",
                  capped ? "cap" : "uncap", build_ms, probe_ms,
                  static_cast<long long>(total_dbg));
      std::fflush(stdout);
      cudaEventDestroy(ev_begin);
      cudaEventDestroy(ev_built);
      cudaEventDestroy(ev_done);
    }
  } else if (mode == molt_lookup_mode_t::warp_per_query) {
    auto const blocks = molt_probe_num_blocks(handle, majors.size());
    auto const launch = [&](auto l) {
      molt_lookup_kernel<vertex_t, edge_t, decltype(l)::value>
        <<<blocks, molt_probe_block_size, 0, handle.get_stream()>>>(
          view, majors, minors, found_view);
    };
    molt_dispatch_flags(has_levels, launch);
  } else {
    auto const thread_grid = raft::grid_1d_thread_t(
      majors.size(), molt_probe_block_size, handle.get_device_properties().maxGridSize[0]);
    auto const launch = [&](auto l) {
      molt_lookup_thread_kernel<vertex_t, edge_t, decltype(l)::value>
        <<<thread_grid.num_blocks, thread_grid.block_size, 0, handle.get_stream()>>>(
          view, majors, minors, found_view);
    };
    molt_dispatch_flags(has_levels, launch);
  }

  return found;
}

/// the degree of every vertex, which is a pass over the descriptors and no more.
/// Sibling of graph_view_t::compute_out_degrees(), which subtracts adjacent
/// offsets; here the answer is stored, so there is nothing to subtract
template <typename vertex_t, typename edge_t>
rmm::device_uvector<edge_t> molt_compute_degrees(
  raft::handle_t const& handle, raft::device_span<molt_descriptor_t const> descriptors)
{
  rmm::device_uvector<edge_t> degrees(descriptors.size(), handle.get_stream());

  thrust::transform(handle.get_thrust_policy(),
                    thrust::make_counting_iterator(size_t{0}),
                    thrust::make_counting_iterator(descriptors.size()),
                    degrees.begin(),
                    molt_degree_t<vertex_t, edge_t>{descriptors});

  return degrees;
}

/**
 * @brief The whole structure back as a CSR, recovered by DESCENT.
 *
 * The oracle of stage S8 check 3: offsets come from the descriptors and the keys
 * come from molt_range, so a build that placed a vertex's leaves at the wrong
 * units, or wrote a separator that does not match its child, produces a row that
 * does not match CSR's. It goes through the read path on purpose — a checker that
 * walked the pool directly would test the placement arithmetic twice and the
 * reader not at all.
 *
 * Order within a row is ascending at build, and between-leaf ascending only
 * after mutation; see molt_emit_leaf.
 *
 * @p do_expensive_check compares what each warp wrote against the degree it was
 * given room for. Cheap in work and one synchronisation, which is why it is a
 * flag rather than always on.
 *
 * @p store false is the WALK: the same two kernels over the same buckets, with
 * no key written and no key buffer allocated, so the returned `keys` is empty.
 * It exists so a benchmark can time the traversal without also timing a
 * materialisation policy, and it is only honest as a measurement because the
 * count still comes out right — pass @p counts_out to get it and check it.
 */
/// is this vertex small enough to give one thread?
/// Height 0 goes here too: it writes nothing and a warp would be pure overhead

template <typename vertex_t, typename edge_t>
struct molt_range_is_small_t {
  raft::device_span<molt_descriptor_t const> descriptors{};
  uint32_t thread_class{};
  bool inline_low_degree{false};

  __device__ bool operator()(vertex_t v) const
  {
    auto const d = molt_degree_of(descriptors[v]);
    // The tag decides which branch of the range kernel this vertex takes, and
    // getting it wrong hands a packed key to the pool as a unit index. See the
    // note above molt_degree_of.
    if (inline_low_degree && molt_is_inline_desc(descriptors[v])) { return true; }

    auto const locator = descriptors[v].locator;
    auto const height  = molt_height(locator);

    return (height == 0) || ((height == 1) && (molt_size_class(locator) <= thread_class));
  }
};

/**
 * @brief Everything molt_extract_launch needs, and everything it must not pay for.
 *
 * SPLIT OUT SO THE SCAN CAN BE TIMED ON ITS OWN. The offsets prefix scan, the
 * host read that sizes the key buffer, its allocation, and the partition into
 * the thread and warp bins are all per-VERTEX work done before a single bucket
 * is read. Hornet reports the same class of work as `index_ms`, so leaving it
 * inside LANCE's scan compared a traversal against a traversal plus a prepass.
 *
 * One plan serves BOTH sinks: the walk and the materialising pass launch from
 * the same offsets and the same bins, so the only difference between their two
 * timings is the store.
 */
template <typename vertex_t, typename edge_t>
struct molt_extract_plan_t {
  rmm::device_uvector<edge_t> offsets;
  rmm::device_uvector<vertex_t> keys;
  rmm::device_uvector<edge_t> counts;
  rmm::device_uvector<vertex_t> small;
  rmm::device_uvector<vertex_t> large;
  size_t num_small{0};
  size_t num_large{0};

  explicit molt_extract_plan_t(rmm::cuda_stream_view stream)
    : offsets(0, stream), keys(0, stream), counts(0, stream), small(0, stream), large(0, stream)
  {
  }
};

template <typename vertex_t, typename edge_t>
molt_extract_plan_t<vertex_t, edge_t> molt_extract_prepare(
  raft::handle_t const& handle,
  molt_device_view_t<vertex_t, edge_t> view,
  bool store            = true,
  uint32_t thread_class = molt_range_thread_class)
{
  auto const num_vertices = view.descriptors.size();

  molt_extract_plan_t<vertex_t, edge_t> plan(handle.get_stream());
  plan.offsets.resize(num_vertices + 1, handle.get_stream());

  thrust::transform_exclusive_scan(handle.get_thrust_policy(),
                                   thrust::make_counting_iterator(size_t{0}),
                                   thrust::make_counting_iterator(num_vertices + 1),
                                   plan.offsets.begin(),
                                   molt_degree_t<vertex_t, edge_t>{view.descriptors},
                                   edge_t{0},
                                   thrust::plus<edge_t>{});

  // the output size has to reach the host to be allocated, exactly as
  // expand_sparse_offsets() does for the same reason (misc_utils.cuh:103). A
  // plan built for a walk alone allocates no key buffer and so does not need
  // the size on the host either.
  edge_t num_edges{0};
  if (store) {
    raft::update_host(&num_edges, plan.offsets.data() + num_vertices, 1, handle.get_stream());
    handle.sync_stream();
  }

  plan.keys.resize(static_cast<size_t>(num_edges), handle.get_stream());
  plan.counts.resize(num_vertices, handle.get_stream());

  if (num_vertices > 0) {
    // One partition pass, then a launch per bin. The alternative is one launch
    // that filters on the descriptor and lets the wrong-bin warps exit, which
    // costs no memory but spends block scheduling on them — and block scheduling
    // is the thing molt_probe_num_blocks just showed to be worth 6x.
    plan.small.resize(num_vertices, handle.get_stream());
    plan.large.resize(num_vertices, handle.get_stream());

    auto const ends = thrust::partition_copy(
      handle.get_thrust_policy(),
      thrust::make_counting_iterator(vertex_t{0}),
      thrust::make_counting_iterator(static_cast<vertex_t>(num_vertices)),
      plan.small.begin(),
      plan.large.begin(),
      molt_range_is_small_t<vertex_t, edge_t>{
        view.descriptors, thread_class, view.inline_low_degree});

    plan.num_small = static_cast<size_t>(thrust::distance(plan.small.begin(), ends.first));
    plan.num_large = static_cast<size_t>(thrust::distance(plan.large.begin(), ends.second));
  }

  return plan;
}

/// The two bin kernels and nothing else. @p store false walks without writing;
/// the counts come out the same either way, which is what makes the walk
/// checkable rather than merely fast.
template <typename vertex_t, typename edge_t>
void molt_extract_launch(raft::handle_t const& handle,
                         molt_device_view_t<vertex_t, edge_t> view,
                         molt_extract_plan_t<vertex_t, edge_t>& plan,
                         bool store = true)
{
  auto const offsets_view =
    raft::device_span<edge_t const>(plan.offsets.data(), plan.offsets.size());
  auto const keys_view   = raft::device_span<vertex_t>(plan.keys.data(), plan.keys.size());
  auto const counts_view = raft::device_span<edge_t>(plan.counts.data(), plan.counts.size());

  if (plan.num_small > 0) {
    auto const grid = raft::grid_1d_thread_t(
      plan.num_small, molt_probe_block_size, handle.get_device_properties().maxGridSize[0]);

    molt_range_thread_bin_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, handle.get_stream()>>>(
        view,
        raft::device_span<vertex_t const>(plan.small.data(), plan.num_small),
        offsets_view,
        keys_view,
        counts_view,
        store);
  }

  if (plan.num_large > 0) {
    raft::grid_1d_warp_t grid(
      plan.num_large, molt_probe_block_size, handle.get_device_properties().maxGridSize[0]);

    molt_range_warp_bin_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, handle.get_stream()>>>(
        view,
        raft::device_span<vertex_t const>(plan.large.data(), plan.num_large),
        offsets_view,
        keys_view,
        counts_view,
        store);
  }
}

// ---------------------------------------------------------------------------
// THE LEVEL-BALANCED SCAN (--scan_work 2). WALK ONLY.
//
// A THIRD GRANULARITY, between the per-vertex bins (scan_work 0) and the
// per-bucket work list (scan_work 1). The per-vertex warp bin hands a whole
// multi-level hub to ONE warp, so that warp runs at the hub's full trip count
// while the grid waits; the per-bucket list fixes that but pays an index whose
// size is the bucket count. This path splits a hub by its LEVELS instead: a
// vertex with L levels becomes L independent work items, each a contiguous run
// whose (base, nb) the growth row already holds — no pointer chase, and the
// index is O(levels) rather than O(buckets).
//
// GRANULARITY IS PICKED FROM THE LEVEL'S nb, exactly the design the measurement
// pointed at. The smallest level is already a full 128 B bucket (warp-sized), so
// there is no thread tier here — a thread streaming one bucket's 32 slots would
// only lose the coalesced warp load. The tiers are therefore WARP per level
// (the common case, coalesced) and BLOCK per level (the one giant level of a
// super-hub, split across the block's warps so even it cannot straggle).
//
// WALK ONLY, on purpose. The user's figure plots the traversal, not the
// materialisation, so this path never writes keys: each work item counts the
// live keys of its run and atomicAdds them into counts[v]. That makes the start
// offset a non-problem (no reserve-then-write across levels) and keeps the
// comparison honest against scan_work 0's store-off walk and Hornet's WalkSink.
// Vertices that are not multi-level partitioned (inline, height 0/1, a
// single-level partitioned vertex, a tree) are not split at all: they go to the
// same per-vertex thread and warp bins scan_work 0 uses, store off.
// ---------------------------------------------------------------------------

/// A level, big enough that even a warp straggles, is handed to a whole block.
/// Buckets, not keys: a warp clears 32 buckets a round, so this is eight rounds.
static uint32_t constexpr molt_level_block_buckets = 256;

/// Multi-level partitioned? Those are the only vertices worth splitting by level
/// — every other shape is one run or tiny, and goes to the per-vertex bins.
template <typename vertex_t, typename edge_t>
struct molt_is_level_t {
  raft::device_span<molt_descriptor_t const> descriptors{};
  molt_growth_view_t growth{};

  __device__ bool operator()(vertex_t v) const
  {
    auto const loc = descriptors[v].locator;
    auto const h   = molt_height(loc);
    if (!molt_is_partitioned(h)) { return false; }
    return growth.levels_at(h, molt_root(loc)) > 1u;
  }
};

/// Level count of the j-th level vertex, 0 at the padding entry so an exclusive
/// scan of num_level + 1 of these names where each vertex's entries begin.
template <typename vertex_t, typename edge_t>
struct molt_level_entries_count_t {
  raft::device_span<molt_descriptor_t const> descriptors{};
  molt_growth_view_t growth{};
  raft::device_span<vertex_t const> level_vertices{};

  __device__ edge_t operator()(size_t j) const
  {
    if (j >= level_vertices.size()) { return edge_t{0}; }
    auto const loc = descriptors[level_vertices[j]].locator;
    return static_cast<edge_t>(growth.levels_at(molt_height(loc), molt_root(loc)));
  }
};

/// A level entry is a warp entry unless its run is big enough to earn a block.
struct molt_level_is_warp_t {
  uint32_t block_buckets{molt_level_block_buckets};

  template <typename tuple_t>
  __device__ bool operator()(tuple_t const& t) const
  {
    return thrust::get<2>(t) <= block_buckets;
  }
};

/// One thread per level vertex, writing that vertex's (owner, base, nb) run for
/// every level it owns. The decomposition is molt_range's, lifted out of the
/// walk so the levels become independent work items instead of a serial loop in
/// one warp. levels > 1 here by construction, so level 0's base is the row's.
template <typename vertex_t, typename edge_t>
__global__ static void molt_fill_level_entries_kernel(
  molt_device_view_t<vertex_t, edge_t> view,
  raft::device_span<vertex_t const> level_vertices,
  raft::device_span<edge_t const> entry_off,
  raft::device_span<vertex_t> owner,
  raft::device_span<molt_unit_t> base,
  raft::device_span<uint32_t> nb)
{
  size_t j = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  if (j >= level_vertices.size()) { return; }

  auto const v       = level_vertices[j];
  auto const locator = view.descriptors[v].locator;
  auto const root    = molt_root(locator);
  auto const degree  = molt_degree_of(view.descriptors[v]);
  auto const levels  = view.growth.levels_at(molt_height(locator), root);
  auto const off     = static_cast<size_t>(entry_off[j]);

  owner[off] = v;
  base[off]  = static_cast<molt_unit_t>(view.growth.level_at(root, 0).base);
  nb[off]    = static_cast<uint32_t>(molt_partition_range<vertex_t, edge_t>(locator, degree));

  for (uint32_t i = 1; i < levels; ++i) {
    auto const lvl   = view.growth.level_at(root, i);
    owner[off + i]   = v;
    base[off + i]    = static_cast<molt_unit_t>(lvl.base);
    nb[off + i]      = static_cast<uint32_t>(lvl.buckets);
  }
}

/// One WARP per level entry, store off: count the run and fold it into counts[v].
template <typename vertex_t, typename edge_t>
__global__ static void molt_level_warp_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                              raft::device_span<vertex_t const> owner,
                                              raft::device_span<molt_unit_t const> base,
                                              raft::device_span<uint32_t const> nb,
                                              raft::device_span<edge_t> counts)
{
  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = static_cast<uint32_t>(tid % raft::warp_size());
  size_t idx      = tid / raft::warp_size();

  while (idx < owner.size()) {
    auto const written = molt_emit_run_warp<vertex_t, edge_t>(
      view.pool, base[idx], nb[idx], raft::device_span<vertex_t>{}, edge_t{0}, lane, false);
    if (lane == 0) { atomicAdd(&counts[owner[idx]], written); }
    idx += gridDim.x * (blockDim.x / raft::warp_size());
  }
}

/// One BLOCK per level entry, store off: the block's warps split the run so the
/// one giant level of a super-hub is shared rather than straggling on one warp.
template <typename vertex_t, typename edge_t>
__global__ static void molt_level_block_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                               raft::device_span<vertex_t const> owner,
                                               raft::device_span<molt_unit_t const> base,
                                               raft::device_span<uint32_t const> nb,
                                               raft::device_span<edge_t> counts)
{
  using geometry      = molt_geometry_t<vertex_t, edge_t>;
  auto const stride   = static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));
  auto const lane     = static_cast<uint32_t>(threadIdx.x % raft::warp_size());
  auto const warp_id  = static_cast<uint32_t>(threadIdx.x / raft::warp_size());
  auto const warps    = static_cast<uint32_t>(blockDim.x / raft::warp_size());

  for (size_t e = blockIdx.x; e < owner.size(); e += gridDim.x) {
    auto const v     = owner[e];
    auto const b     = base[e];
    auto const n     = nb[e];
    auto const chunk = (n + warps - 1u) / warps;
    auto const start = warp_id * chunk;
    if (start >= n) { continue; }

    auto const cnt     = cuda::std::min(chunk, n - start);
    auto const written = molt_emit_run_warp<vertex_t, edge_t>(
      view.pool,
      b + stride * static_cast<molt_unit_t>(start),
      cnt,
      raft::device_span<vertex_t>{},
      edge_t{0},
      lane,
      false);
    if (lane == 0) { atomicAdd(&counts[v], written); }
  }
}

/// Everything molt_extract_launch_levels needs, built once per window.
template <typename vertex_t, typename edge_t>
struct molt_level_plan_t {
  rmm::device_uvector<edge_t> counts;      // per-vertex degree, the walk's output
  rmm::device_uvector<vertex_t> small;     // inline / height 0/1 small class
  rmm::device_uvector<vertex_t> other;     // the rest, one warp per vertex
  rmm::device_uvector<vertex_t> lv_owner;  // level entries, warp bin then block bin
  rmm::device_uvector<molt_unit_t> lv_base;
  rmm::device_uvector<uint32_t> lv_nb;
  size_t num_small{0};
  size_t num_other{0};
  size_t num_warp_levels{0};
  size_t num_block_levels{0};

  explicit molt_level_plan_t(rmm::cuda_stream_view stream)
    : counts(0, stream),
      small(0, stream),
      other(0, stream),
      lv_owner(0, stream),
      lv_base(0, stream),
      lv_nb(0, stream)
  {
  }
};

template <typename vertex_t, typename edge_t>
molt_level_plan_t<vertex_t, edge_t> molt_extract_prepare_levels(
  raft::handle_t const& handle, molt_device_view_t<vertex_t, edge_t> view)
{
  auto const policy       = handle.get_thrust_policy();
  auto const stream       = handle.get_stream();
  auto const num_vertices = view.descriptors.size();

  molt_level_plan_t<vertex_t, edge_t> plan(stream);
  plan.counts.resize(num_vertices, stream);
  if (num_vertices == 0) { return plan; }

  // Bin 1: the per-vertex split scan_work 0 uses, small (thread) vs the rest.
  plan.small.resize(num_vertices, stream);
  rmm::device_uvector<vertex_t> rest(num_vertices, stream);
  auto const e1 = thrust::partition_copy(
    policy,
    thrust::make_counting_iterator(vertex_t{0}),
    thrust::make_counting_iterator(static_cast<vertex_t>(num_vertices)),
    plan.small.begin(),
    rest.begin(),
    molt_range_is_small_t<vertex_t, edge_t>{
      view.descriptors, molt_range_thread_class, view.inline_low_degree});
  plan.num_small       = static_cast<size_t>(thrust::distance(plan.small.begin(), e1.first));
  auto const num_rest  = static_cast<size_t>(thrust::distance(rest.begin(), e1.second));

  // Bin 2: of the rest, the multi-level partitioned vertices are split by level;
  // everything else stays one warp per vertex.
  rmm::device_uvector<vertex_t> level_vertices(num_rest, stream);
  plan.other.resize(num_rest, stream);
  auto const e2 = thrust::partition_copy(
    policy,
    rest.begin(),
    rest.begin() + num_rest,
    level_vertices.begin(),
    plan.other.begin(),
    molt_is_level_t<vertex_t, edge_t>{view.descriptors, view.growth});
  auto const num_level = static_cast<size_t>(thrust::distance(level_vertices.begin(), e2.first));
  plan.num_other       = static_cast<size_t>(thrust::distance(plan.other.begin(), e2.second));

  if (num_level == 0) { return plan; }

  // One entry per level: count, scan, fill. The scan's last slot is the total.
  rmm::device_uvector<edge_t> entry_off(num_level + 1, stream);
  thrust::transform_exclusive_scan(
    policy,
    thrust::make_counting_iterator(size_t{0}),
    thrust::make_counting_iterator(num_level + 1),
    entry_off.begin(),
    molt_level_entries_count_t<vertex_t, edge_t>{
      view.descriptors, view.growth,
      raft::device_span<vertex_t const>(level_vertices.data(), num_level)},
    edge_t{0},
    thrust::plus<edge_t>{});

  edge_t total{0};
  raft::update_host(&total, entry_off.data() + num_level, 1, stream);
  handle.sync_stream();
  auto const num_entries = static_cast<size_t>(total);
  if (num_entries == 0) { return plan; }

  plan.lv_owner.resize(num_entries, stream);
  plan.lv_base.resize(num_entries, stream);
  plan.lv_nb.resize(num_entries, stream);

  {
    auto const grid = raft::grid_1d_thread_t(
      num_level, molt_probe_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_fill_level_entries_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        view,
        raft::device_span<vertex_t const>(level_vertices.data(), num_level),
        raft::device_span<edge_t const>(entry_off.data(), num_level),
        raft::device_span<vertex_t>(plan.lv_owner.data(), num_entries),
        raft::device_span<molt_unit_t>(plan.lv_base.data(), num_entries),
        raft::device_span<uint32_t>(plan.lv_nb.data(), num_entries));
    RAFT_CHECK_CUDA(stream);
  }

  // Warp entries first, block entries after, so one array feeds both launches.
  auto const zip = thrust::make_zip_iterator(
    plan.lv_owner.begin(), plan.lv_base.begin(), plan.lv_nb.begin());
  auto const split =
    thrust::partition(policy, zip, zip + num_entries, molt_level_is_warp_t{molt_level_block_buckets});
  plan.num_warp_levels  = static_cast<size_t>(thrust::distance(zip, split));
  plan.num_block_levels = num_entries - plan.num_warp_levels;

  return plan;
}

/// The four bins, store off. counts is zeroed first because the level bins
/// atomicAdd into it while the per-vertex bins assign; the vertex sets are
/// disjoint, so the zero is the only coordination needed.
template <typename vertex_t, typename edge_t>
void molt_extract_launch_levels(raft::handle_t const& handle,
                                molt_device_view_t<vertex_t, edge_t> view,
                                molt_level_plan_t<vertex_t, edge_t>& plan)
{
  auto const stream = handle.get_stream();
  thrust::fill(handle.get_thrust_policy(), plan.counts.begin(), plan.counts.end(), edge_t{0});

  auto const counts_view = raft::device_span<edge_t>(plan.counts.data(), plan.counts.size());
  auto const no_off      = raft::device_span<edge_t const>{};
  auto const no_keys     = raft::device_span<vertex_t>{};
  auto const max_grid    = handle.get_device_properties().maxGridSize[0];

  if (plan.num_small > 0) {
    auto const grid = raft::grid_1d_thread_t(plan.num_small, molt_probe_block_size, max_grid);
    molt_range_thread_bin_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        view,
        raft::device_span<vertex_t const>(plan.small.data(), plan.num_small),
        no_off,
        no_keys,
        counts_view,
        false);
  }

  if (plan.num_other > 0) {
    raft::grid_1d_warp_t grid(plan.num_other, molt_probe_block_size, max_grid);
    molt_range_warp_bin_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        view,
        raft::device_span<vertex_t const>(plan.other.data(), plan.num_other),
        no_off,
        no_keys,
        counts_view,
        false);
  }

  if (plan.num_warp_levels > 0) {
    raft::grid_1d_warp_t grid(plan.num_warp_levels, molt_probe_block_size, max_grid);
    molt_level_warp_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        view,
        raft::device_span<vertex_t const>(plan.lv_owner.data(), plan.num_warp_levels),
        raft::device_span<molt_unit_t const>(plan.lv_base.data(), plan.num_warp_levels),
        raft::device_span<uint32_t const>(plan.lv_nb.data(), plan.num_warp_levels),
        counts_view);
  }

  if (plan.num_block_levels > 0) {
    auto const n_blocks = static_cast<unsigned>(
      cuda::std::min<size_t>(plan.num_block_levels, static_cast<size_t>(max_grid)));
    molt_level_block_kernel<vertex_t, edge_t>
      <<<n_blocks, molt_probe_block_size, 0, stream>>>(
        view,
        raft::device_span<vertex_t const>(plan.lv_owner.data() + plan.num_warp_levels,
                                          plan.num_block_levels),
        raft::device_span<molt_unit_t const>(plan.lv_base.data() + plan.num_warp_levels,
                                             plan.num_block_levels),
        raft::device_span<uint32_t const>(plan.lv_nb.data() + plan.num_warp_levels,
                                          plan.num_block_levels),
        counts_view);
  }
  RAFT_CHECK_CUDA(stream);
}

template <typename vertex_t, typename edge_t>
std::tuple<rmm::device_uvector<edge_t>, rmm::device_uvector<vertex_t>> molt_extract_adjacency(
  raft::handle_t const& handle,
  molt_device_view_t<vertex_t, edge_t> view,
  bool do_expensive_check                 = false,
  uint32_t thread_class                   = molt_range_thread_class,
  bool store                              = true,
  rmm::device_uvector<edge_t>* counts_out = nullptr)
{
  auto plan = molt_extract_prepare<vertex_t, edge_t>(handle, view, store, thread_class);
  molt_extract_launch<vertex_t, edge_t>(handle, view, plan, store);

  auto offsets = std::move(plan.offsets);
  auto keys    = std::move(plan.keys);
  auto counts  = std::move(plan.counts);

  if (do_expensive_check) {
    auto degrees = molt_compute_degrees<vertex_t, edge_t>(handle, view.descriptors);

    CUGRAPH_EXPECTS(thrust::equal(handle.get_thrust_policy(),
                                  counts.begin(),
                                  counts.end(),
                                  degrees.begin()),
                    "Invalid input argument: the body-run range recovered a different number of "
                    "neighbours than the descriptor's degree.");
  }

  if (counts_out != nullptr) { *counts_out = std::move(counts); }

  return std::make_tuple(std::move(offsets), std::move(keys));
}

}  // namespace detail
}  // namespace cugraph
