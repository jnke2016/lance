/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The MOLT primitive layer, shaped after cuGraph's prims so an algorithm written
 * against one reads like the other, and built on MOLT's own unit of work.
 *
 * THE WORK LIST IS OVER BUCKETS, and that single choice is what makes the
 * parallelism even. Every work item is one bucket: a fixed 128 B read at an
 * address computed by arithmetic, costing the same whoever owns it. A vertex's
 * degree changes only how many work items it contributes, never how large any
 * one of them is, so a hub with a million neighbours and a vertex with thirty
 * are indistinguishable to the scheduler. There is nothing uneven left to
 * correct, which is why this needs no degree bucketing, no per-row work
 * assignment and no owner search: a bucket belongs to exactly one vertex, so the
 * owner arrives WITH the work item rather than being looked up. The only
 * variance left is how many of a bucket's slots hold live keys, and that changes
 * the atomics a thread issues, not the memory it touches.
 *
 * FOUR WAYS TO RUN THE SAME WALK, two axes, both runtime flags, because which
 * wins is a measurement rather than a belief.
 *
 *  - PUSH vs PULL. The two differ in exactly one place: where the result lands.
 *    Push accumulates into the MINOR, a different vertex for every slot, so it
 *    is one atomic per edge. Pull accumulates into the MAJOR, which is the same
 *    vertex for every slot in the bucket, so the contributions are summed in
 *    registers and it is one atomic per BUCKET. Everything before the reduction
 *    is byte-identical.
 *
 *    Which direction you get is a property of the graph, not of this code: MOLT
 *    stores major to minors, so building from the reversed edge list gives
 *    in-neighbours and pull reads it. No transpose is ever materialised here.
 *
 *  - THREAD vs WARP per bucket. Warp form is one lane per slot, one coalesced
 *    128 B read, and a ballot. Thread form gives one thread the whole bucket, so
 *    a warp has 32 INDEPENDENT buckets in flight instead of one. The lookup path
 *    already measured that requests per warp, not bytes and not dependent trips,
 *    is what bounds this structure, so the thread form is expected to win. It
 *    costs nothing on the pull side either: a thread owning the whole bucket
 *    sums its slots in registers and still issues exactly one atomic per bucket,
 *    the same count the warp ballot achieves.
 *
 * SCOPE, stated rather than discovered: the work list assumes every vertex is
 * either a single leaf or partitioned, which is what `partition` on and
 * `inline_low_degree` off produce. A tree-shaped vertex has its leaves scattered
 * behind an index and would need a descent per work item, and a vertex with its
 * keys inline in the descriptor owns no block at all. Both are rejected up front
 * rather than silently skipped.
 */
#pragma once

#include "structure/detail/molt_delete.cuh"  // molt_partition_find, the read-only locate
#include "structure/detail/molt_probe.cuh"

#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_property.hpp>
#include <cugraph/utilities/error.hpp>

#include <raft/core/device_span.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <thrust/binary_search.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

namespace cugraph {
namespace detail {

auto constexpr molt_prim_block_size = 256;

/**
 * @brief Blocks to launch: sized to the WORK, or sized to the MACHINE.
 *
 * Every kernel here already has a grid-stride loop, and until now it was dead
 * code: launching `ceil(n / block)` blocks gives one thread per work item and
 * the loop body runs exactly once. That ties the grid to the job count rather
 * than to the device, which at s25 is 116,060 blocks for the scheduler to push
 * through, and it caps each thread at ONE outstanding bucket.
 *
 * THE POINT IS NOT FEWER LAUNCHES, IT IS MORE LOADS IN FLIGHT. The walk runs at
 * 441 GB/s of ~1792 GB/s peak, so it is latency-bound and not bandwidth-bound:
 * the machine is waiting, not saturated. A thread handed several buckets can
 * have several independent 128 B loads outstanding, which multiplies the same
 * memory-level parallelism that already makes thread-per-bucket beat
 * warp-per-bucket by 2.3x at s25.
 *
 * Occupancy-derived rather than a guessed constant, because the right number of
 * resident blocks depends on this kernel's register pressure and only the
 * driver knows it. Capped by the work, so a small graph still launches only
 * what it needs and this changes nothing below about 385K buckets.
 */
template <typename Kernel>
inline int molt_grid_blocks(raft::handle_t const& handle,
                            Kernel kernel,
                            int block_size,
                            size_t n,
                            bool persist)
{
  auto const need =
    static_cast<size_t>((n + static_cast<size_t>(block_size) - 1) / static_cast<size_t>(block_size));
  if (!persist) {
    return static_cast<int>(
      std::min(need, static_cast<size_t>(handle.get_device_properties().maxGridSize[0])));
  }

  int per_sm = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, block_size, 0) !=
      cudaSuccess) {
    per_sm = 0;
  }
  auto const resident = static_cast<size_t>(per_sm) *
                        static_cast<size_t>(handle.get_device_properties().multiProcessorCount);
  if (resident == 0) { return static_cast<int>(need); }
  return static_cast<int>(std::min(need, resident));
}

/// Which endpoint the reduction lands on. Names the axis rather than a bool, so
/// a call site says what it means.
enum class molt_direction_t { push, pull };

/**
 * @brief How many threads share a bucket. THREE POINTS ON ONE AXIS, and the
 *        middle one exists because the two ends fail for opposite reasons.
 *
 *  - warp:   32 lanes, one slot each. The bucket's 128 B coalesce into a SINGLE
 *            request, so a warp has one load outstanding. Measured 2.3x slower
 *            than thread at s25, which is the cost of that.
 *  - thread: one thread owns the whole bucket. A warp then covers 32 unrelated
 *            buckets and has 32 independent requests outstanding, which is why
 *            it wins despite issuing far more of them.
 *  - sector: FOUR THREADS PER BUCKET, one 32 B sector each, which is the same
 *            unit the sector placement rule already uses. Still 32 requests in
 *            flight per warp, but 4x the threads for the same work, and on pull
 *            the four partial sums combine with a 4-lane shuffle rather than
 *            four atomics, so the atomic count per bucket is unchanged.
 *
 * The right point differs by workload, so it stays a runtime choice: a static
 * graph is dense multi-leaf buckets while a mutated one is mostly small blocks
 * and tombstones, and those do not want the same shape.
 */
enum class molt_granularity_t { thread, warp, sector };

/**
 * @brief The flat list of buckets, built once and reused by every pass.
 *
 * BUILT ONCE ON PURPOSE. PageRank runs this walk twenty times over an unchanging
 * shape, so deriving the owner map per iteration would cost more than the walk.
 * The list is invalidated by anything that changes the shape, which is an insert
 * that spills, a reclaim, or a build, and not by a delete or by any number of
 * value updates.
 *
 * Three arrays rather than a struct of three fields, because every kernel reads
 * them in different combinations and a struct would pull all three lines.
 */
template <typename vertex_t, typename edge_t>
struct molt_block_list_t {
  rmm::device_uvector<vertex_t> owner;
  rmm::device_uvector<molt_unit_t> unit;
  rmm::device_uvector<uint8_t> size_class;

  explicit molt_block_list_t(rmm::cuda_stream_view stream)
    : owner(0, stream), unit(0, stream), size_class(0, stream)
  {
  }

  size_t size() const { return owner.size(); }
};

/**
 * @brief The leaf units of a TREE-SHAPED vertex, one warp, or just a count.
 *
 * WHY THIS EXISTS AT ALL. Three of the four vertex shapes give their blocks up
 * to arithmetic: an inline vertex has none, a height-1 vertex is one leaf at the
 * root, and a partitioned vertex's buckets are contiguous runs whose bases and
 * lengths are in the growth row. A tree's leaves are none of that. Insert does
 * not keep them consecutive, so they have to be found by walking the index.
 *
 * AND WHY IT IS PAID ONCE. Walking an index per work item would put back exactly
 * the per-vertex descent the bucket list exists to avoid. So the walk happens
 * here, at list construction, and writes the units down; every pass afterwards
 * reads a flat array and cannot tell a tree's leaf from a hub's bucket.
 *
 * The skeleton is molt_emit_overflow's, with the leaf units recorded instead of
 * the keys emitted. @p out null means count only, which is what the sizing pass
 * needs before it can allocate.
 */
template <typename vertex_t, typename edge_t>
__device__ inline uint32_t molt_tree_leaf_units(molt_device_view_t<vertex_t, edge_t> const& view,
                                                uint64_t locator,
                                                molt_unit_t base,
                                                uint32_t body_n,
                                                bool only_outside_body,
                                                molt_unit_t* out,
                                                uint32_t lane)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  using child_t         = typename geometry::child_t;
  auto constexpr fanout = geometry::fanout;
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
  bool reload    = true;
  uint32_t count = 0;

  while (true) {
    if (reload) {
      auto const unit = stack_unit[top];
      child =
        (lane < fanout) ? view.pool.node_child(unit)[lane] : std::numeric_limits<child_t>::max();
      separator = (lane < fanout) ? view.pool.node_keys(unit)[lane] : molt_key_pad<vertex_t>;
      if (skip_last && (top == 0) && (lane == fanout - 1)) { separator = molt_key_pad<vertex_t>; }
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
      if (!only_outside_body || !molt_unit_in_body<vertex_t, edge_t>(u, base, body_n)) {
        if (out != nullptr) { out[count] = u; }
        ++count;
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

/**
 * @brief The leaf units of an OVERFLOW tree, which is a different tree.
 *
 * A vertex carrying a frozen body has TWO structures: the consecutive run
 * recovered from the reserved root slot, and a separate overflow tree rooted at
 * molt_ov_root_of with its own height. Walking the main index for these instead
 * returned INDEX NODES as leaves, and reading a node's separators as neighbour
 * keys produced vertex ids far outside the graph, which the push scatter turned
 * into an illegal address that killed the whole sweep. Mirrors molt_emit_ov,
 * recording units where that emits keys.
 */
template <typename vertex_t, typename edge_t>
__device__ inline uint32_t molt_ov_leaf_units(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                              molt_unit_t unit,
                                              uint32_t ov_h,
                                              molt_unit_t* out,
                                              uint32_t at)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  if (ov_h <= 1) {
    if (out != nullptr) { out[at] = unit; }
    return at + 1;
  }

  auto const* ks = pool.node_keys(unit);
  auto const* ch = pool.node_child(unit);
  for (uint32_t i = 0; i < geometry::fanout; ++i) {
    if (ks[i] == molt_key_pad<vertex_t>) { continue; }
    at = molt_ov_leaf_units<vertex_t, edge_t>(
      pool, static_cast<molt_unit_t>(ch[i]), ov_h - 1, out, at);
  }
  return at;
}

/**
 * @brief Blocks @p v owns, and the units they sit at when @p out is given.
 *
 * ONE FUNCTION FOR ALL FOUR SHAPES, so the sizing pass and the filling pass
 * cannot disagree about what a vertex contributes. It mirrors molt_range's
 * case split exactly, because the set of shapes is the structure's and not this
 * file's to reinterpret.
 */
template <typename vertex_t, typename edge_t>
__device__ inline uint32_t molt_vertex_blocks(molt_device_view_t<vertex_t, edge_t> const& view,
                                              uint64_t v,
                                              molt_unit_t* out_unit,
                                              uint8_t* out_class,
                                              uint32_t lane)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr cls    = static_cast<uint8_t>(geometry::multi_leaf_class);
  auto constexpr stride = static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));

  auto const desc = view.descriptors[v];
  auto const loc  = desc.locator;
  auto const h    = molt_height(loc);

  // Inline: no block, one virtual work item carrying the keys in the descriptor.
  if (view.is_inline(static_cast<vertex_t>(v))) {
    if (out_unit != nullptr) {
      // The VERTEX ID, not a unit: an inline vertex owns no unit, and this is
      // what molt_edge_property_view_t indexes its inline values by.
      out_unit[0]  = static_cast<molt_unit_t>(v);
      out_class[0] = molt_inline_block;
    }
    return 1u;
  }
  if (h == 0u) { return 0u; }

  if (h == 1u) {
    if (out_unit != nullptr) {
      out_unit[0]  = molt_root(loc);
      out_class[0] = static_cast<uint8_t>(molt_size_class(loc));
    }
    return 1u;
  }

  if (molt_is_partitioned(h)) {
    auto const levels = molt_partition_levels(h);
    auto const nb0    = molt_partition_range<vertex_t, edge_t>(loc, molt_degree_of(desc));

    auto const root  = static_cast<uint64_t>(molt_root(loc));
    auto const base0 = (levels > 1u)
                         ? static_cast<molt_unit_t>(view.growth.level_at(root, 0).base)
                         : molt_root(loc);

    uint32_t n = 0;
    for (molt_unit_t b = 0; b < nb0; ++b, ++n) {
      if (out_unit != nullptr) {
        out_unit[n]  = base0 + stride * b;
        out_class[n] = cls;
      }
    }
    for (uint32_t l = 1; l < levels; ++l) {
      auto const lvl = view.growth.level_at(root, l);
      for (molt_unit_t b = 0; b < lvl.buckets; ++b, ++n) {
        if (out_unit != nullptr) {
          out_unit[n]  = lvl.base + stride * b;
          out_class[n] = cls;
        }
      }
    }
    return n;
  }

  // A tree. The frozen body, when there is one, is a consecutive run recovered
  // from the reserved root slot; everything else is behind the index.
  if (!molt_has_overflow(loc)) {
    auto const n = molt_tree_leaf_units<vertex_t, edge_t>(
      view, loc, molt_unit_t{0}, uint32_t{0}, false, out_unit, lane);
    if (out_unit != nullptr) {
      for (uint32_t i = 0; i < n; ++i) {
        out_class[i] = cls;
      }
    }
    return n;
  }

  // Body run, then the SEPARATE overflow tree. Exactly what molt_range does for
  // this shape; see molt_ov_leaf_units for what walking the main index cost.
  auto const body = molt_body_of_warp(view.pool, desc, lane);
  uint32_t n      = 0;
  for (uint32_t b = 0; b < body.n; ++b, ++n) {
    if (out_unit != nullptr) { out_unit[n] = body.base + stride * static_cast<molt_unit_t>(b); }
  }

  auto const root = molt_root(loc);
  n               = molt_ov_leaf_units<vertex_t, edge_t>(
    view.pool,
    molt_ov_root_of<vertex_t, edge_t>(view.pool, root),
    molt_ov_height_of<vertex_t, edge_t>(view.pool, root),
    out_unit,
    n);

  if (out_unit != nullptr) {
    for (uint32_t i = 0; i < n; ++i) {
      out_class[i] = cls;
    }
  }
  return n;
}

/// One warp per vertex, counting or filling. Warp rather than thread because
/// molt_tree_leaf_units is a warp-wide walk; every other shape ignores the lane
/// and only lane 0's result is kept.
template <typename vertex_t, typename edge_t>
__global__ static void molt_block_count_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                               size_t n_verts,
                                               uint32_t* per_v)
{
  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = static_cast<uint32_t>(tid % raft::warp_size());
  auto const step = static_cast<size_t>(gridDim.x) * (blockDim.x / raft::warp_size());

  for (auto v = tid / raft::warp_size(); v < n_verts; v += step) {
    auto const n = molt_vertex_blocks<vertex_t, edge_t>(view, v, nullptr, nullptr, lane);
    if (lane == 0) { per_v[v] = n; }
  }
}

template <typename vertex_t, typename edge_t>
__global__ static void molt_block_fill_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                              size_t n_verts,
                                              uint32_t const* off,
                                              vertex_t* owner,
                                              molt_unit_t* unit,
                                              uint8_t* size_class)
{
  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = static_cast<uint32_t>(tid % raft::warp_size());
  auto const step = static_cast<size_t>(gridDim.x) * (blockDim.x / raft::warp_size());

  for (auto v = tid / raft::warp_size(); v < n_verts; v += step) {
    auto const at = off[v];
    auto const n  = molt_vertex_blocks<vertex_t, edge_t>(
      view, v, unit + at, size_class + at, lane);
    if (lane == 0) {
      for (uint32_t i = 0; i < n; ++i) {
        owner[at + i] = static_cast<vertex_t>(v);
      }
    }
  }
}

/**
 * @brief Enumerate every block in the graph, once, whatever shape holds it.
 *
 * Two warp-per-vertex passes, count then fill, because a tree's leaf count is
 * only known by walking its index and the offsets have to exist before the units
 * can be written. Every other shape answers both passes from arithmetic.
 */


/// Is this vertex's block list recoverable by ARITHMETIC from its descriptor?
/// True for every shape but a tree, whose leaves are only reachable by a walk
/// that needs a whole warp. See molt_block_offsets.
template <typename vertex_t, typename edge_t>
__host__ __device__ inline bool molt_blocks_are_arithmetic(molt_descriptor_t const& desc,
                                                           bool inline_low_degree)
{
  auto const h = molt_height(desc.locator);
  if (inline_low_degree && molt_is_inline_desc(desc)) { return true; }
  return (h == 0u) || (h == 1u) || molt_is_partitioned(h);
}

/**
 * @brief Blocks vertex @p v owns, by arithmetic, for a caller with ONE thread.
 *
 * Deliberately not molt_vertex_blocks, which is warp-cooperative because it can
 * walk a tree. Every other shape needs no cooperation at all: inline and height
 * 1 own one block, and a partitioned vertex's count is the sum of its levels'
 * bucket counts, which are sitting in the growth row. Returns 0 for a tree, and
 * the caller is expected to have excluded those.
 */
template <typename vertex_t, typename edge_t>
__device__ inline uint32_t molt_vertex_blocks_arith(
  molt_device_view_t<vertex_t, edge_t> const& view, uint64_t v)
{
  auto const desc = view.descriptors[v];
  auto const loc  = desc.locator;
  auto const h    = molt_height(loc);

  if (view.is_inline(static_cast<vertex_t>(v))) { return 1u; }
  if (h == 0u) { return 0u; }
  if (h == 1u) { return 1u; }

  if (molt_is_partitioned(h)) {
    auto const levels = molt_partition_levels(h);
    auto const root   = static_cast<uint64_t>(molt_root(loc));
    uint32_t n = static_cast<uint32_t>(molt_partition_range<vertex_t, edge_t>(
      loc, molt_degree_of(desc)));
    for (uint32_t l = 1; l < levels; ++l) { n += view.growth.level_at(root, l).buckets; }
    return n;
  }
  return 0u;
}

/// The @p k-th block of a partitioned vertex, found by walking its levels.
/// At most molt_max_levels iterations and no dependent load past the row, which
/// is what lets a thread recover its own work item with no owner array.
template <typename vertex_t, typename edge_t>
__device__ inline molt_unit_t molt_partition_block_at(
  molt_device_view_t<vertex_t, edge_t> const& view, molt_descriptor_t const& desc, uint32_t k)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr stride = static_cast<molt_unit_t>(
    geometry::class_units(geometry::multi_leaf_class));

  auto const loc    = desc.locator;
  auto const levels = molt_partition_levels(molt_height(loc));
  auto const root   = static_cast<uint64_t>(molt_root(loc));

  auto const nb0 = static_cast<uint32_t>(
    molt_partition_range<vertex_t, edge_t>(loc, molt_degree_of(desc)));
  if (k < nb0) {
    auto const base0 = (levels > 1u)
                         ? static_cast<molt_unit_t>(view.growth.level_at(root, 0).base)
                         : molt_root(loc);
    return base0 + stride * static_cast<molt_unit_t>(k);
  }

  auto rest = k - nb0;
  for (uint32_t l = 1; l < levels; ++l) {
    auto const lvl = view.growth.level_at(root, l);
    if (rest < lvl.buckets) { return lvl.base + stride * static_cast<molt_unit_t>(rest); }
    rest -= lvl.buckets;
  }
  return molt_descriptor_t::invalid_unit;
}

template <typename vertex_t, typename edge_t>
__global__ static void molt_block_count_arith_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                     raft::device_span<uint32_t> per_v)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto v = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; v < per_v.size();
       v += step) {
    per_v[v] = molt_blocks_are_arithmetic<vertex_t, edge_t>(view.descriptors[v],
                                                            view.inline_low_degree)
                 ? molt_vertex_blocks_arith<vertex_t, edge_t>(view, v)
                 : 0u;
  }
}

/// The tree-shaped vertices' counts, one warp each, over a COMPACTED list.
template <typename vertex_t, typename edge_t>
__global__ static void molt_block_count_tree_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                    raft::device_span<vertex_t const> trees,
                                                    raft::device_span<uint32_t> per_v)
{
  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = static_cast<uint32_t>(tid % raft::warp_size());
  auto idx        = tid / raft::warp_size();
  auto const step = static_cast<size_t>(gridDim.x) * (blockDim.x / raft::warp_size());

  while (idx < trees.size()) {
    auto const v = static_cast<uint64_t>(trees[idx]);
    auto const n = molt_vertex_blocks<vertex_t, edge_t>(view, v, nullptr, nullptr, lane);
    if (lane == 0) { per_v[v] = n; }
    idx += step;
  }
}

/**
 * @brief Blocks-per-vertex, exclusively scanned. NO OWNER ARRAY.
 *
 * WHY THIS REPLACES molt_make_block_list FOR THE SCAN. That builds three arrays
 * of one entry per BLOCK, at one warp per vertex across two passes, and at
 * scale 22 that measured 11.5 ms to describe 3.85 M blocks — ten times the
 * scan it was meant to accelerate. The waste is the decomposition: 4.19 M
 * vertices, almost all owning exactly one block, so 31 lanes of every warp sit
 * idle. It is the straggler problem the work list exists to remove,
 * reintroduced in the work list's own construction.
 *
 * The insert path already answers this. molt_place_kernel maps a global work id
 * to its owner by BINARY SEARCH over the per-source offsets and keeps no owner
 * array at all, on the argument that an owner-per-edge array would have cost a
 * gigabyte at E = 268 M to avoid an imbalance the indexing does not have. The
 * same argument applies here, so this returns only the offsets and the scan
 * recovers its own vertex.
 *
 * TREES STILL NEED A WARP, so they are compacted out and counted separately.
 * They are rare — a vertex only becomes one by growing past a single leaf
 * without being partitioned — so a warp per tree costs nothing, while a warp
 * per vertex costs everything.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::tuple<rmm::device_uvector<uint32_t>, rmm::device_uvector<vertex_t>> molt_block_offsets(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph)
{
  auto const stream = handle.get_stream();
  auto const policy = handle.get_thrust_policy();
  auto const view   = graph.view().device_view();
  auto const n      = view.descriptors.size();

  rmm::device_uvector<uint32_t> off(n + 1, stream);
  rmm::device_uvector<vertex_t> trees(0, stream);
  if (n == 0) {
    off.set_element_to_zero_async(0, stream);
    return std::make_tuple(std::move(off), std::move(trees));
  }

  rmm::device_uvector<uint32_t> per_v(n, stream);
  {
    auto const grid = raft::grid_1d_thread_t(
      n, molt_prim_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_block_count_arith_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        view, raft::device_span<uint32_t>(per_v.data(), per_v.size()));
    RAFT_CHECK_CUDA(stream);
  }

  // The tree-shaped minority, compacted so the warp-per-vertex pass is over
  // them and not over the graph.
  {
    auto const* d   = view.descriptors.data();
    auto const inl  = view.inline_low_degree;
    trees.resize(n, stream);
    auto const last = thrust::copy_if(
      policy,
      thrust::make_counting_iterator(vertex_t{0}),
      thrust::make_counting_iterator(static_cast<vertex_t>(n)),
      trees.begin(),
      [d, inl] __device__(vertex_t v) {
        return !molt_blocks_are_arithmetic<vertex_t, edge_t>(d[v], inl);
      });
    trees.resize(static_cast<size_t>(thrust::distance(trees.begin(), last)), stream);
  }

  if (trees.size() > 0) {
    auto const grid = raft::grid_1d_warp_t(
      trees.size(), molt_prim_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_block_count_tree_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        view,
        raft::device_span<vertex_t const>(trees.data(), trees.size()),
        raft::device_span<uint32_t>(per_v.data(), per_v.size()));
    RAFT_CHECK_CUDA(stream);
  }

  off.set_element_to_zero_async(0, stream);
  thrust::inclusive_scan(policy, per_v.begin(), per_v.end(), off.begin() + 1);
  return std::make_tuple(std::move(off), std::move(trees));
}

/**
 * @brief The scan, one thread per block, owner recovered by binary search.
 *
 * Same output and same atomic-cursor contract as molt_scan_work_kernel, with
 * the owner array replaced by about 22 in-cache compare steps. Tree-shaped
 * vertices are skipped here and handled by the warp pass, because their k-th
 * leaf is only reachable by a walk.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_scan_search_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                               raft::device_span<uint32_t const> block_off,
                                               raft::device_span<edge_t const> offsets,
                                               raft::device_span<edge_t> cursor,
                                               raft::device_span<vertex_t> keys_out,
                                               uint32_t n_work)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto w = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; w < n_work;
       w += step) {
    // The largest v with block_off[v] <= w. Exactly molt_place_kernel's search.
    uint32_t lo = 0;
    uint32_t hi = static_cast<uint32_t>(block_off.size() - 1);
    while (lo + 1 < hi) {
      auto const mid = (lo + hi) >> 1;
      if (block_off[mid] <= static_cast<uint32_t>(w)) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    auto const v = static_cast<uint64_t>(lo);
    auto const k = static_cast<uint32_t>(w) - block_off[lo];

    auto const desc = view.descriptors[v];
    if (!molt_blocks_are_arithmetic<vertex_t, edge_t>(desc, view.inline_low_degree)) { continue; }

    vertex_t mine[geometry::max_slots];
    uint32_t cnt = 0;

    if (view.is_inline(static_cast<vertex_t>(v))) {
      auto const d = static_cast<uint32_t>(molt_degree_of(desc));
      for (uint32_t i = 0; (i < d) && (i < molt_inline_cap<vertex_t>()); ++i) {
        mine[cnt++] = molt_inline_key<vertex_t>(desc.locator, i);
      }
    } else {
      auto const h = molt_height(desc.locator);
      molt_unit_t unit{};
      uint32_t cls{};
      if (h == 1u) {
        unit = molt_root(desc.locator);
        cls  = molt_size_class(desc.locator);
      } else {
        unit = molt_partition_block_at<vertex_t, edge_t>(view, desc, k);
        cls  = geometry::multi_leaf_class;
      }
      if (unit == molt_descriptor_t::invalid_unit) { continue; }

      auto const slots = static_cast<uint32_t>(geometry::class_slots(cls));
      auto const* kp   = view.pool.leaf_keys(cls, unit);
      auto const lim   = (h == 1u) ? static_cast<uint32_t>(molt_degree_of(desc)) : slots;
      for (uint32_t s = 0; s < lim; ++s) {
        auto const key = kp[s];
        if (key == molt_key_pad<vertex_t> || key == molt_slot_dead<vertex_t>) { continue; }
        mine[cnt++] = key;
      }
    }

    if (cnt == 0) { continue; }
    auto const at = offsets[v] + atomicAdd(&cursor[v], static_cast<edge_t>(cnt));
    for (uint32_t i = 0; i < cnt; ++i) { keys_out[static_cast<size_t>(at) + i] = mine[i]; }
  }
}

/// The tree-shaped vertices' keys, one warp each, over the compacted list.
template <typename vertex_t, typename edge_t>
__global__ static void molt_scan_tree_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                             raft::device_span<vertex_t const> trees,
                                             raft::device_span<edge_t const> offsets,
                                             raft::device_span<edge_t> cursor,
                                             raft::device_span<vertex_t> keys_out)
{
  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = static_cast<uint32_t>(tid % raft::warp_size());
  auto idx        = tid / raft::warp_size();
  auto const step = static_cast<size_t>(gridDim.x) * (blockDim.x / raft::warp_size());

  while (idx < trees.size()) {
    auto const v     = trees[idx];
    auto const first = offsets[v];
    auto const room  = static_cast<size_t>(offsets[v + 1] - first);
    auto const n =
      molt_range(view, v, raft::device_span<vertex_t>(keys_out.data() + first, room));
    if (lane == 0) { cursor[v] = static_cast<edge_t>(n); }
    idx += step;
  }
}


/**
 * @brief Fill the block list from the offsets, one thread per BLOCK.
 *
 * The array form is what the PageRank kernels consume, so this produces exactly
 * the same three arrays molt_make_block_list does — it just derives each work
 * item's owner by binary search instead of enumerating per vertex with a warp.
 * At scale 22 the warp-per-vertex build measured 11.5 ms to describe 3.85 M
 * blocks, because 4.19 M vertices almost all own one block and 31 lanes of
 * every warp idle; the offsets pass plus this fill is about 0.3 ms.
 *
 * Trees are skipped and filled by the warp pass, since their k-th leaf is only
 * reachable by a walk.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_block_fill_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                              raft::device_span<uint32_t const> block_off,
                                              raft::device_span<vertex_t> owner,
                                              raft::device_span<molt_unit_t> unit,
                                              raft::device_span<uint8_t> size_class,
                                              uint32_t n_work)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto w = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; w < n_work;
       w += step) {
    uint32_t lo = 0;
    uint32_t hi = static_cast<uint32_t>(block_off.size() - 1);
    while (lo + 1 < hi) {
      auto const mid = (lo + hi) >> 1;
      if (block_off[mid] <= static_cast<uint32_t>(w)) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    auto const v    = static_cast<uint64_t>(lo);
    auto const k    = static_cast<uint32_t>(w) - block_off[lo];
    auto const desc = view.descriptors[v];
    if (!molt_blocks_are_arithmetic<vertex_t, edge_t>(desc, view.inline_low_degree)) { continue; }

    owner[w] = static_cast<vertex_t>(v);
    if (view.is_inline(static_cast<vertex_t>(v))) {
      // The VERTEX ID, not a unit, and the inline sentinel for the class: an
      // inline vertex owns no block and its values live in their own array.
      unit[w]       = static_cast<molt_unit_t>(v);
      size_class[w] = molt_inline_block;
      continue;
    }

    auto const h = molt_height(desc.locator);
    if (h == 1u) {
      unit[w]       = molt_root(desc.locator);
      size_class[w] = static_cast<uint8_t>(molt_size_class(desc.locator));
    } else {
      unit[w]       = molt_partition_block_at<vertex_t, edge_t>(view, desc, k);
      size_class[w] = static_cast<uint8_t>(geometry::multi_leaf_class);
    }
  }
}

/// The tree-shaped vertices' blocks, one warp each, into their own slice.
template <typename vertex_t, typename edge_t>
__global__ static void molt_block_fill_tree_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                   raft::device_span<vertex_t const> trees,
                                                   raft::device_span<uint32_t const> block_off,
                                                   raft::device_span<vertex_t> owner,
                                                   raft::device_span<molt_unit_t> unit,
                                                   raft::device_span<uint8_t> size_class)
{
  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = static_cast<uint32_t>(tid % raft::warp_size());
  auto idx        = tid / raft::warp_size();
  auto const step = static_cast<size_t>(gridDim.x) * (blockDim.x / raft::warp_size());

  while (idx < trees.size()) {
    auto const v   = static_cast<uint64_t>(trees[idx]);
    auto const at  = block_off[v];
    auto const n   = molt_vertex_blocks<vertex_t, edge_t>(
      view, v, unit.data() + at, size_class.data() + at, lane);
    if (lane == 0) {
      for (uint32_t i = 0; i < n; ++i) { owner[at + i] = static_cast<vertex_t>(v); }
    }
    idx += step;
  }
}

/**
 * @brief molt_make_block_list's output, built from the offsets instead.
 *
 * Same arrays, same order, same consumers. See molt_block_fill_kernel for why
 * the warp-per-vertex enumeration is the expensive way to produce them.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
molt_block_list_t<vertex_t, edge_t> molt_make_block_list_fast(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph)
{
  auto const stream = handle.get_stream();
  molt_block_list_t<vertex_t, edge_t> list(stream);

  auto t        = molt_block_offsets<vertex_t, edge_t, store_transposed, multi_gpu>(handle, graph);
  auto& off     = std::get<0>(t);
  auto& trees   = std::get<1>(t);
  auto const n  = graph.descriptors().size();
  if (n == 0) { return list; }

  uint32_t n_work = 0;
  raft::update_host(&n_work, off.data() + n, 1, stream);
  handle.sync_stream();
  if (n_work == 0) { return list; }

  list.owner.resize(n_work, stream);
  list.unit.resize(n_work, stream);
  list.size_class.resize(n_work, stream);

  auto const view = graph.view().device_view();
  {
    auto const grid = raft::grid_1d_thread_t(
      n_work, molt_prim_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_block_fill_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        view,
        raft::device_span<uint32_t const>(off.data(), off.size()),
        raft::device_span<vertex_t>(list.owner.data(), list.owner.size()),
        raft::device_span<molt_unit_t>(list.unit.data(), list.unit.size()),
        raft::device_span<uint8_t>(list.size_class.data(), list.size_class.size()),
        n_work);
    RAFT_CHECK_CUDA(stream);
  }
  if (trees.size() > 0) {
    auto const grid = raft::grid_1d_warp_t(
      trees.size(), molt_prim_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_block_fill_tree_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        view,
        raft::device_span<vertex_t const>(trees.data(), trees.size()),
        raft::device_span<uint32_t const>(off.data(), off.size()),
        raft::device_span<vertex_t>(list.owner.data(), list.owner.size()),
        raft::device_span<molt_unit_t>(list.unit.data(), list.unit.size()),
        raft::device_span<uint8_t>(list.size_class.data(), list.size_class.size()));
    RAFT_CHECK_CUDA(stream);
  }

  return list;
}

/**
 * @brief The scan as one thread per BLOCK, from a materialised work list.
 *
 * THE OTHER HALF OF THE GRANULARITY QUESTION, and it lands the opposite way
 * from the lookup. A scan has no early exit: every block of every vertex must
 * be read, so the work is known up front and uniform, and the right map is a
 * flat thread-to-work-id. That is worth a count pass and a prefix sum here
 * because the list is a property of the SHAPE rather than of the call — it is
 * valid until an insert changes the shape, so PageRank reuses it across all of
 * its iterations. The lookup cannot amortise anything that way, which is why it
 * computes its work id instead; see molt_lookup_tile.
 *
 * WHAT THIS BUYS over the per-vertex bins it replaces: the bins hand a whole
 * vertex to one thread or one warp, so a hub and a degree-2 vertex land in the
 * same warp and the warp runs at the hub's trip count. A block is a block, so
 * every thread here does the same bounded amount of work whatever it belongs
 * to, and no vertex can straggle.
 *
 * THE OUTPUT CURSOR IS AN ATOMIC PER VERTEX, and that is the one thing this
 * gives up. A vertex's blocks no longer write in block order, so the keys of a
 * row come out in an order that depends on arrival. Nothing downstream depends
 * on it — the extract check sorts both sides, and a hash-placed row was never
 * in key order anyway — but it is not bit-reproducible run to run.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_scan_work_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                             raft::device_span<vertex_t const> owner,
                                             raft::device_span<molt_unit_t const> unit,
                                             raft::device_span<uint8_t const> size_class,
                                             raft::device_span<edge_t const> offsets,
                                             raft::device_span<edge_t> cursor,
                                             raft::device_span<vertex_t> keys_out)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto w = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; w < owner.size();
       w += step) {
    auto const v   = owner[w];
    auto const cls = size_class[w];
    auto const u   = unit[w];

    vertex_t mine[geometry::max_slots];
    uint32_t n = 0;

    if (cls == molt_inline_block) {
      // No block at all: the keys are lane 1 of the descriptor, and `unit` is
      // the vertex id rather than a unit. See molt_vertex_blocks.
      auto const desc = view.descriptors[v];
      auto const d    = static_cast<uint32_t>(molt_degree_of(desc));
      for (uint32_t i = 0; (i < d) && (i < molt_inline_cap<vertex_t>()); ++i) {
        mine[n++] = molt_inline_key<vertex_t>(desc.locator, i);
      }
    } else {
      auto const slots = static_cast<uint32_t>(geometry::class_slots(cls));
      auto const* k    = view.pool.leaf_keys(cls, u);
      for (uint32_t s = 0; s < slots; ++s) {
        auto const key = k[s];
        if (key == molt_key_pad<vertex_t> || key == molt_slot_dead<vertex_t>) { continue; }
        mine[n++] = key;
      }
    }

    if (n == 0) { continue; }

    // One atomic per BLOCK, not per key, which is what keeps this off the edge
    // count: a 128 B bucket contributes up to 32 keys for one atomic.
    auto const at = offsets[v] + atomicAdd(&cursor[v], static_cast<edge_t>(n));
    for (uint32_t i = 0; i < n; ++i) {
      keys_out[static_cast<size_t>(at) + i] = mine[i];
    }
  }
}

/**
 * @brief molt_extract_adjacency's work-list form. Same output, different map.
 *
 * Returns the same (offsets, keys) pair the binned form does, and the counts it
 * recovered per vertex so a caller can assert them against the degrees exactly
 * as the binned form's `counts` allows.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::tuple<rmm::device_uvector<edge_t>, rmm::device_uvector<vertex_t>, rmm::device_uvector<edge_t>>
molt_extract_adjacency_work(raft::handle_t const& handle,
                            molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph,
                            molt_block_list_t<vertex_t, edge_t> const& list)
{
  auto const stream = handle.get_stream();
  auto const policy = handle.get_thrust_policy();
  auto const view   = graph.view().device_view();
  auto const n      = view.descriptors.size();

  rmm::device_uvector<edge_t> offsets(n + 1, stream);
  thrust::transform_exclusive_scan(policy,
                                   thrust::make_counting_iterator(size_t{0}),
                                   thrust::make_counting_iterator(n + 1),
                                   offsets.begin(),
                                   molt_degree_t<vertex_t, edge_t>{view.descriptors},
                                   edge_t{0},
                                   thrust::plus<edge_t>{});

  edge_t n_edges{0};
  raft::update_host(&n_edges, offsets.data() + n, 1, stream);
  handle.sync_stream();

  rmm::device_uvector<vertex_t> keys(static_cast<size_t>(n_edges), stream);
  rmm::device_uvector<edge_t> cursor(n, stream);
  thrust::fill(policy, cursor.begin(), cursor.end(), edge_t{0});

  if (list.size() > 0) {
    auto const grid = raft::grid_1d_thread_t(
      list.size(), molt_prim_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_scan_work_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        view,
        raft::device_span<vertex_t const>(list.owner.data(), list.owner.size()),
        raft::device_span<molt_unit_t const>(list.unit.data(), list.unit.size()),
        raft::device_span<uint8_t const>(list.size_class.data(), list.size_class.size()),
        raft::device_span<edge_t const>(offsets.data(), offsets.size()),
        raft::device_span<edge_t>(cursor.data(), cursor.size()),
        raft::device_span<vertex_t>(keys.data(), keys.size()));
    RAFT_CHECK_CUDA(stream);
  }

  return std::make_tuple(std::move(offsets), std::move(keys), std::move(cursor));
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
molt_block_list_t<vertex_t, edge_t> molt_make_block_list(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph)
{
  auto const stream = handle.get_stream();
  auto const policy = handle.get_thrust_policy();
  auto const n      = graph.descriptors().size();

  molt_block_list_t<vertex_t, edge_t> list(stream);

  auto const view = graph.view().device_view();
  auto const grid = raft::grid_1d_warp_t(
    n, molt_prim_block_size, handle.get_device_properties().maxGridSize[0]);

  rmm::device_uvector<uint32_t> per_v(n + 1, stream);
  per_v.set_element_to_zero_async(n, stream);
  molt_block_count_kernel<vertex_t, edge_t>
    <<<grid.num_blocks, grid.block_size, 0, stream>>>(view, n, per_v.data());

  rmm::device_uvector<uint32_t> off(n + 1, stream);
  thrust::exclusive_scan(policy, per_v.begin(), per_v.end(), off.begin());
  auto const n_blocks = static_cast<size_t>(off.element(n, stream));
  if (n_blocks == 0) { return list; }

  list.owner.resize(n_blocks, stream);
  list.unit.resize(n_blocks, stream);
  list.size_class.resize(n_blocks, stream);

  molt_block_fill_kernel<vertex_t, edge_t><<<grid.num_blocks, grid.block_size, 0, stream>>>(
    view, n, off.data(), list.owner.data(), list.unit.data(), list.size_class.data());

  return list;
}

/**
 * @brief One thread per bucket. The maximum-throughput form.
 *
 * A thread owns all of its bucket's slots, so the 32 threads of a warp have 32
 * independent buckets outstanding. That is the property the lookup path found to
 * matter, and it is the reason this form exists next to the warp one rather than
 * instead of it.
 *
 * On PULL the accumulation target is the bucket's owner, one vertex for the
 * whole bucket, so the thread sums in a register and issues a single atomic. On
 * PUSH the target is a different vertex per slot and no such aggregation is
 * possible, which is the entire cost difference between the directions.
 */
/// A minor outside [0, n) would have the push scatter write past the output. The
/// walk should never produce one, so this counts as well as skips: silently
/// dropping it would hide a structural bug, and writing it corrupts memory.
template <typename vertex_t,
          typename edge_t,
          typename T,
          typename SrcValueView,
          typename EdgeValueView,
          typename EdgeOp,
          molt_direction_t dir>
__global__ static void molt_reduce_e_thread_kernel(molt_pool_view_t<vertex_t, edge_t> pool,
                                                   molt_descriptor_t const* descriptors,
                                                   raft::device_span<vertex_t const> owner,
                                                   raft::device_span<molt_unit_t const> unit,
                                                   raft::device_span<uint8_t const> size_class,
                                                   SrcValueView src_value,
                                                   EdgeValueView edge_value,
                                                   EdgeOp e_op,
                                                   T* out,
                                                   uint64_t n_out,
                                                   uint32_t* stray)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto i = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; i < owner.size();
       i += step) {
    // TWO CLASS VALUES, NOT ONE, and conflating them cost a silent wrong answer.
    // `cls` addresses the POOL and must be a real class, so the inline sentinel
    // is remapped to 0 for it. `vcls` addresses the PROPERTY and must keep the
    // sentinel, because an inline vertex's values live in their own array rather
    // than in the class-0 buffer. Passing the remapped value to the property
    // read every inline edge's weight out of class 0: counts stayed exact and
    // only the weighted sums moved, which is why it survived the unweighted
    // checks.
    auto const major  = owner[i];
    auto const raw    = size_class[i];
    auto const is_inl = (raw == molt_inline_block);
    auto const cls    = is_inl ? 0u : static_cast<uint32_t>(raw);
    auto const vcls   = static_cast<uint32_t>(raw);
    auto const u      = unit[i];

    // An inline vertex keeps its one or two keys in the descriptor, so the
    // "bucket" is two registers and the pool is never touched. Folded in here
    // rather than given its own pass because inline vertices are most of a real
    // graph and a second launch over them would be the imbalance back again.
    auto const loc   = is_inl ? descriptors[major].locator : uint64_t{0};
    auto const n_inl = is_inl ? static_cast<uint32_t>(molt_degree_of(descriptors[major])) : 0u;
    auto const slots = is_inl ? n_inl : static_cast<uint32_t>(geometry::class_slots(cls));
    auto const* keys = is_inl ? nullptr : pool.leaf_keys(cls, u);

    // The major's value is read ONCE for the whole bucket on push, where it is
    // the source for every slot. On pull it varies per slot and is read inside.
    auto const major_val = (dir == molt_direction_t::push)
                             ? src_value.get(static_cast<uint64_t>(major))
                             : decltype(src_value.get(uint64_t{0})){};

    T acc{};
    for (uint32_t s = 0; s < slots; ++s) {
      auto const minor = is_inl ? molt_inline_key<vertex_t>(loc, s) : keys[s];
      if (minor == molt_slot_dead<vertex_t>) { continue; }

      if (dir == molt_direction_t::push) {
        // major is the source, minor the destination.
        auto const c = e_op(major, minor, major_val, edge_value.get(vcls, u, s));
        auto const d = static_cast<uint64_t>(minor);
        if (d < n_out) {
          atomicAdd(out + d, c);
        } else {
          atomicAdd(stray, 1u);
        }
      } else {
        // The graph holds in-neighbours: major is the destination, minor the
        // source, so the endpoint value comes from the minor and the whole
        // bucket reduces onto one vertex.
        acc += e_op(minor,
                    major,
                    src_value.get(static_cast<uint64_t>(minor)),
                    edge_value.get(vcls, u, s));
      }
    }

    if (dir == molt_direction_t::pull) { atomicAdd(out + static_cast<uint64_t>(major), acc); }
  }
}

/**
 * @brief One warp per bucket, one lane per slot.
 *
 * The coalesced form: a single 128 B request serves the whole warp. On pull the
 * warp reduces with shuffles and lane 0 issues the one atomic, which is the same
 * atomic count the thread form reaches by summing in a register.
 */
template <typename vertex_t,
          typename edge_t,
          typename T,
          typename SrcValueView,
          typename EdgeValueView,
          typename EdgeOp,
          molt_direction_t dir>
__global__ static void molt_reduce_e_warp_kernel(molt_pool_view_t<vertex_t, edge_t> pool,
                                                 molt_descriptor_t const* descriptors,
                                                 raft::device_span<vertex_t const> owner,
                                                 raft::device_span<molt_unit_t const> unit,
                                                 raft::device_span<uint8_t const> size_class,
                                                 SrcValueView src_value,
                                                 EdgeValueView edge_value,
                                                 EdgeOp e_op,
                                                 T* out,
                                                 uint64_t n_out,
                                                 uint32_t* stray)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = static_cast<uint32_t>(tid % raft::warp_size());
  auto const step = static_cast<size_t>(gridDim.x) * (blockDim.x / raft::warp_size());

  for (auto i = tid / raft::warp_size(); i < owner.size(); i += step) {
    // TWO CLASS VALUES, NOT ONE, and conflating them cost a silent wrong answer.
    // `cls` addresses the POOL and must be a real class, so the inline sentinel
    // is remapped to 0 for it. `vcls` addresses the PROPERTY and must keep the
    // sentinel, because an inline vertex's values live in their own array rather
    // than in the class-0 buffer. Passing the remapped value to the property
    // read every inline edge's weight out of class 0: counts stayed exact and
    // only the weighted sums moved, which is why it survived the unweighted
    // checks.
    auto const major  = owner[i];
    auto const raw    = size_class[i];
    auto const is_inl = (raw == molt_inline_block);
    auto const cls    = is_inl ? 0u : static_cast<uint32_t>(raw);
    auto const vcls   = static_cast<uint32_t>(raw);
    auto const u      = unit[i];
    auto const slots  = is_inl
                         ? static_cast<uint32_t>(molt_degree_of(descriptors[major]))
                         : static_cast<uint32_t>(geometry::class_slots(cls));

    auto const minor = (lane >= slots) ? molt_slot_dead<vertex_t>
                       : is_inl
                         ? molt_inline_key<vertex_t>(descriptors[major].locator, lane)
                         : pool.leaf_keys(cls, u)[lane];
    auto const live = (lane < slots) && (minor != molt_slot_dead<vertex_t>);

    T acc{};
    if (live) {
      if (dir == molt_direction_t::push) {
        acc          = e_op(major,
                   minor,
                   src_value.get(static_cast<uint64_t>(major)),
                   edge_value.get(vcls, u, lane));
        auto const d = static_cast<uint64_t>(minor);
        if (d < n_out) {
          atomicAdd(out + d, acc);
        } else {
          atomicAdd(stray, 1u);
        }
      } else {
        acc = e_op(minor,
                   major,
                   src_value.get(static_cast<uint64_t>(minor)),
                   edge_value.get(vcls, u, lane));
      }
    }

    if (dir == molt_direction_t::pull) {
      for (uint32_t o = raft::warp_size() / 2; o > 0; o >>= 1) {
        acc += __shfl_down_sync(raft::warp_full_mask(), acc, o);
      }
      if (lane == 0) { atomicAdd(out + static_cast<uint64_t>(major), acc); }
    }
  }
}

/**
 * @brief Four threads per bucket, one 32 B sector each.
 *
 * THE QUAD IS CONSECUTIVE LANES, which is what makes the pull reduction cheap:
 * work item `i` owns bucket `i / 4` and sector `i % 4`, so the four threads of
 * a bucket are lanes 4k..4k+3 of one warp and combine with a width-4 shuffle.
 * One atomic per bucket, the same as the thread form, rather than four.
 *
 * A block smaller than the multi-leaf class has fewer than four sectors, and an
 * inline "bucket" has none at all. Those are handled by the quad's first lane
 * taking the whole thing and the other three retiring, which wastes threads but
 * no memory traffic: the small blocks are 32 or 64 B and the sectors the idle
 * lanes would have read do not exist.
 */
template <typename vertex_t,
          typename edge_t,
          typename T,
          typename SrcValueView,
          typename EdgeValueView,
          typename EdgeOp,
          molt_direction_t dir>
__global__ static void molt_reduce_e_sector_kernel(molt_pool_view_t<vertex_t, edge_t> pool,
                                                   molt_descriptor_t const* descriptors,
                                                   raft::device_span<vertex_t const> owner,
                                                   raft::device_span<molt_unit_t const> unit,
                                                   raft::device_span<uint8_t const> size_class,
                                                   SrcValueView src_value,
                                                   EdgeValueView edge_value,
                                                   EdgeOp e_op,
                                                   T* out,
                                                   uint64_t n_out,
                                                   uint32_t* stray)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr per_sec = static_cast<uint32_t>(32 / sizeof(vertex_t));  // slots in 32 B

  auto const total = owner.size() * 4;
  auto const step  = static_cast<size_t>(gridDim.x) * blockDim.x;

  for (auto i = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; i < total; i += step) {
    auto const b   = i >> 2;
    auto const sec = static_cast<uint32_t>(i & 3);

    auto const major  = owner[b];
    auto const raw    = size_class[b];
    auto const is_inl = (raw == molt_inline_block);
    auto const cls    = is_inl ? 0u : static_cast<uint32_t>(raw);
    auto const vcls   = static_cast<uint32_t>(raw);
    auto const u      = unit[b];

    auto const slots = is_inl ? static_cast<uint32_t>(molt_degree_of(descriptors[major]))
                              : static_cast<uint32_t>(geometry::class_slots(cls));
    auto const n_sec = is_inl ? 1u : ((slots + per_sec - 1) / per_sec);

    auto const lo = sec * per_sec;
    auto const hi = (lo + per_sec < slots) ? (lo + per_sec) : slots;

    T acc{};
    if (sec < n_sec) {
      auto const loc   = is_inl ? descriptors[major].locator : uint64_t{0};
      auto const* keys = is_inl ? nullptr : pool.leaf_keys(cls, u);
      auto const first = is_inl ? 0u : lo;
      auto const last  = is_inl ? slots : hi;

      auto const major_val = (dir == molt_direction_t::push)
                               ? src_value.get(static_cast<uint64_t>(major))
                               : decltype(src_value.get(uint64_t{0})){};

      for (uint32_t s = first; s < last; ++s) {
        auto const minor = is_inl ? molt_inline_key<vertex_t>(loc, s) : keys[s];
        if (minor == molt_slot_dead<vertex_t>) { continue; }

        if (dir == molt_direction_t::push) {
          auto const c = e_op(major, minor, major_val, edge_value.get(vcls, u, s));
          auto const d = static_cast<uint64_t>(minor);
          if (d < n_out) {
            atomicAdd(out + d, c);
          } else {
            atomicAdd(stray, 1u);
          }
        } else {
          acc += e_op(minor,
                      major,
                      src_value.get(static_cast<uint64_t>(minor)),
                      edge_value.get(vcls, u, s));
        }
      }
    }

    if (dir == molt_direction_t::pull) {
      // Width 4, so the reduction stays inside the bucket's own quad and never
      // mixes two buckets' partial sums.
      acc += __shfl_down_sync(raft::warp_full_mask(), acc, 2, 4);
      acc += __shfl_down_sync(raft::warp_full_mask(), acc, 1, 4);
      if (sec == 0) { atomicAdd(out + static_cast<uint64_t>(major), acc); }
    }
  }
}

/**
 * @brief cuGraph's per_v_transform_reduce_{outgoing,incoming}_e, one entry.
 *
 * @p e_op takes (src, dst, src_value, edge_value) and returns the contribution,
 * matching cuGraph's argument order minus the destination value, which no
 * algorithm on this path uses and which would otherwise cost a scattered load
 * per edge to supply.
 *
 * @p init is written to every vertex before the walk, exactly as cuGraph's is
 * folded in per vertex, so the result is `init` plus the sum of what arrived.
 * The reduction is plus: it is the one PageRank needs, and min or max would be
 * the same two kernels with a different atomic.
 */
template <typename vertex_t,
          typename edge_t,
          typename T,
          typename SrcValueView,
          typename EdgeValueView,
          typename EdgeOp>
void molt_per_v_transform_reduce_e(raft::handle_t const& handle,
                                   molt_block_list_t<vertex_t, edge_t> const& blocks,
                                   molt_pool_view_t<vertex_t, edge_t> const& pool,
                                   molt_descriptor_t const* descriptors,
                                   SrcValueView src_value,
                                   EdgeValueView edge_value,
                                   EdgeOp e_op,
                                   T init,
                                   raft::device_span<T> out,
                                   molt_direction_t dir,
                                   molt_granularity_t grain,
                                   size_t* stray_out = nullptr,
                                   bool persist      = false)
{
  auto const stream = handle.get_stream();
  thrust::fill(handle.get_thrust_policy(), out.begin(), out.end(), init);
  if (blocks.size() == 0) { return; }

  rmm::device_scalar<uint32_t> stray(0, stream);

  auto const o = raft::device_span<vertex_t const>(blocks.owner.data(), blocks.owner.size());
  auto const u = raft::device_span<molt_unit_t const>(blocks.unit.data(), blocks.unit.size());
  auto const c =
    raft::device_span<uint8_t const>(blocks.size_class.data(), blocks.size_class.size());

  if (grain == molt_granularity_t::sector) {
    // Four work items per bucket, so the grid is sized to 4x the block count.
    if (dir == molt_direction_t::push) {
      auto k = molt_reduce_e_sector_kernel<vertex_t, edge_t, T, SrcValueView, EdgeValueView,
                                           EdgeOp, molt_direction_t::push>;
      auto const nb = molt_grid_blocks(handle, k, molt_prim_block_size, blocks.size() * 4, persist);
      k<<<nb, molt_prim_block_size, 0, stream>>>(
        pool, descriptors, o, u, c, src_value, edge_value, e_op, out.data(), out.size(), stray.data());
    } else {
      auto k = molt_reduce_e_sector_kernel<vertex_t, edge_t, T, SrcValueView, EdgeValueView,
                                           EdgeOp, molt_direction_t::pull>;
      auto const nb = molt_grid_blocks(handle, k, molt_prim_block_size, blocks.size() * 4, persist);
      k<<<nb, molt_prim_block_size, 0, stream>>>(
        pool, descriptors, o, u, c, src_value, edge_value, e_op, out.data(), out.size(), stray.data());
    }
  } else if (grain == molt_granularity_t::thread) {
    if (dir == molt_direction_t::push) {
      auto k = molt_reduce_e_thread_kernel<vertex_t,
                                  edge_t,
                                  T,
                                  SrcValueView,
                                  EdgeValueView,
                                  EdgeOp,
                                  molt_direction_t::push>;
      auto const nb = molt_grid_blocks(
        handle, k, molt_prim_block_size, blocks.size(), persist);
      k<<<nb, molt_prim_block_size, 0, stream>>>(
        pool, descriptors, o, u, c, src_value, edge_value, e_op, out.data(), out.size(), stray.data());
    } else {
      auto k = molt_reduce_e_thread_kernel<vertex_t,
                                  edge_t,
                                  T,
                                  SrcValueView,
                                  EdgeValueView,
                                  EdgeOp,
                                  molt_direction_t::pull>;
      auto const nb = molt_grid_blocks(
        handle, k, molt_prim_block_size, blocks.size(), persist);
      k<<<nb, molt_prim_block_size, 0, stream>>>(
        pool, descriptors, o, u, c, src_value, edge_value, e_op, out.data(), out.size(), stray.data());
    }
  } else {
    auto const grid = raft::grid_1d_warp_t(
      blocks.size(), molt_prim_block_size, handle.get_device_properties().maxGridSize[0]);
    if (dir == molt_direction_t::push) {
      molt_reduce_e_warp_kernel<vertex_t,
                                edge_t,
                                T,
                                SrcValueView,
                                EdgeValueView,
                                EdgeOp,
                                molt_direction_t::push>
        <<<grid.num_blocks, grid.block_size, 0, stream>>>(
          pool, descriptors, o, u, c, src_value, edge_value, e_op, out.data(), out.size(), stray.data());
    } else {
      molt_reduce_e_warp_kernel<vertex_t,
                                edge_t,
                                T,
                                SrcValueView,
                                EdgeValueView,
                                EdgeOp,
                                molt_direction_t::pull>
        <<<grid.num_blocks, grid.block_size, 0, stream>>>(
          pool, descriptors, o, u, c, src_value, edge_value, e_op, out.data(), out.size(), stray.data());
    }
  }

  if (stray_out != nullptr) { *stray_out = static_cast<size_t>(stray.value(stream)); }
}

/**
 * @brief cuGraph's transform_reduce_e, over the same work list.
 *
 * Global rather than per vertex, so there is no direction to choose: it is the
 * same walk with a block reduction instead of a scatter. This is what supplies
 * the out-degree sums that PageRank needs when the graph is stored as
 * in-neighbours and the descriptor's degree is therefore the in-degree.
 */
template <typename vertex_t,
          typename edge_t,
          typename T,
          typename EdgeValueView,
          typename EdgeOp>
__global__ static void molt_scatter_e_kernel(molt_pool_view_t<vertex_t, edge_t> pool,
                                             molt_descriptor_t const* descriptors,
                                             raft::device_span<vertex_t const> owner,
                                             raft::device_span<molt_unit_t const> unit,
                                             raft::device_span<uint8_t const> size_class,
                                             EdgeValueView edge_value,
                                             EdgeOp e_op,
                                             T* out,
                                             bool onto_minor)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto i = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; i < owner.size();
       i += step) {
    // TWO CLASS VALUES, NOT ONE, and conflating them cost a silent wrong answer.
    // `cls` addresses the POOL and must be a real class, so the inline sentinel
    // is remapped to 0 for it. `vcls` addresses the PROPERTY and must keep the
    // sentinel, because an inline vertex's values live in their own array rather
    // than in the class-0 buffer. Passing the remapped value to the property
    // read every inline edge's weight out of class 0: counts stayed exact and
    // only the weighted sums moved, which is why it survived the unweighted
    // checks.
    auto const major  = owner[i];
    auto const raw    = size_class[i];
    auto const is_inl = (raw == molt_inline_block);
    auto const cls    = is_inl ? 0u : static_cast<uint32_t>(raw);
    auto const vcls   = static_cast<uint32_t>(raw);
    auto const u      = unit[i];
    auto const loc    = is_inl ? descriptors[major].locator : uint64_t{0};
    auto const slots  = is_inl
                         ? static_cast<uint32_t>(molt_degree_of(descriptors[major]))
                         : static_cast<uint32_t>(geometry::class_slots(cls));
    auto const* keys  = is_inl ? nullptr : pool.leaf_keys(cls, u);

    T acc{};
    for (uint32_t s = 0; s < slots; ++s) {
      auto const minor = is_inl ? molt_inline_key<vertex_t>(loc, s) : keys[s];
      if (minor == molt_slot_dead<vertex_t>) { continue; }

      auto const c = e_op(major, minor, edge_value.get(vcls, u, s));
      if (onto_minor) {
        atomicAdd(out + static_cast<uint64_t>(minor), c);
      } else {
        acc += c;
      }
    }
    if (!onto_minor) { atomicAdd(out + static_cast<uint64_t>(major), acc); }
  }
}

/// Per-vertex sum of @p e_op over the edges leaving (@p onto_minor false) or
/// arriving at (@p onto_minor true) each vertex. One thread per bucket, and the
/// same aggregation rule as the reduction above.
template <typename vertex_t,
          typename edge_t,
          typename T,
          typename EdgeValueView,
          typename EdgeOp>
void molt_transform_reduce_e_by_endpoint(raft::handle_t const& handle,
                                         molt_block_list_t<vertex_t, edge_t> const& blocks,
                                         molt_pool_view_t<vertex_t, edge_t> const& pool,
                                         molt_descriptor_t const* descriptors,
                                         EdgeValueView edge_value,
                                         EdgeOp e_op,
                                         raft::device_span<T> out,
                                         bool onto_minor)
{
  thrust::fill(handle.get_thrust_policy(), out.begin(), out.end(), T{});
  if (blocks.size() == 0) { return; }

  auto const grid = raft::grid_1d_thread_t(
    blocks.size(), molt_prim_block_size, handle.get_device_properties().maxGridSize[0]);
  molt_scatter_e_kernel<vertex_t, edge_t, T, EdgeValueView, EdgeOp>
    <<<grid.num_blocks, grid.block_size, 0, handle.get_stream()>>>(
      pool,
      descriptors,
      raft::device_span<vertex_t const>(blocks.owner.data(), blocks.owner.size()),
      raft::device_span<molt_unit_t const>(blocks.unit.data(), blocks.unit.size()),
      raft::device_span<uint8_t const>(blocks.size_class.data(), blocks.size_class.size()),
      edge_value,
      e_op,
      out.data(),
      onto_minor);
}

// ---------------------------------------------------------------------------
// writing an edge property
// ---------------------------------------------------------------------------

/**
 * @brief Where @p key sits in @p v's storage, or false if it is not there.
 *
 * READ ONLY AND EXACTLY WHERE THE READER WOULD LOOK, which is the point: a value
 * has to land in the slot the key occupies, and the only way to be sure of that
 * without duplicating the placement rules is to find the key the way a lookup
 * finds it and take the address it stops at.
 */
template <typename vertex_t, typename edge_t>
__device__ inline bool molt_locate_edge(molt_device_view_t<vertex_t, edge_t> const& view,
                                        molt_descriptor_t const& desc,
                                        uint64_t v,
                                        vertex_t key,
                                        uint32_t* cls_out,
                                        molt_unit_t* unit_out,
                                        uint32_t* slot_out)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const h = molt_height(desc.locator);

  // Inline: the keys are in the descriptor, so the address is the vertex and the
  // position among its at most two keys.
  if (view.is_inline(static_cast<vertex_t>(v))) {
    auto const d = molt_degree_of(desc);
    for (uint32_t s = 0; s < static_cast<uint32_t>(d) && s < 2u; ++s) {
      if (molt_inline_key<vertex_t>(desc.locator, s) == key) {
        *cls_out  = molt_inline_block;
        *unit_out = static_cast<molt_unit_t>(v);
        *slot_out = s;
        return true;
      }
    }
    return false;
  }
  if (h == 0u) { return false; }

  // One leaf, so the scan is the whole of it. A height-1 vertex is not hashed,
  // so there is no home bucket and no stop rule to respect.
  if (!molt_is_partitioned(h)) {
    auto const cls   = molt_size_class(desc.locator);
    auto const unit  = molt_root(desc.locator);
    auto const slots = static_cast<uint32_t>(geometry::class_slots(cls));
    auto const* keys = view.pool.leaf_keys(cls, unit);
    for (uint32_t s = 0; s < slots; ++s) {
      if (keys[s] == key) {
        *cls_out  = cls;
        *unit_out = unit;
        *slot_out = s;
        return true;
      }
    }
    return false;
  }

  int32_t slot = -1;
  bool mark    = false;
  if (!molt_partition_find<vertex_t, edge_t>(view, desc, v, key, unit_out, &slot, &mark)) {
    return false;
  }
  *cls_out  = static_cast<uint32_t>(geometry::multi_leaf_class);
  *slot_out = static_cast<uint32_t>(slot);
  return true;
}

template <typename vertex_t, typename edge_t, typename T, typename EdgeValueView>
__global__ static void molt_set_edge_property_kernel(
  molt_device_view_t<vertex_t, edge_t> view,
  molt_descriptor_t const* descriptors,
  raft::device_span<vertex_t const> majors,
  raft::device_span<vertex_t const> minors,
  T const* values,
  EdgeValueView edge_value,
  uint32_t* missing)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto i = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; i < majors.size();
       i += step) {
    auto const v = static_cast<uint64_t>(majors[i]);

    uint32_t cls     = 0;
    molt_unit_t unit = 0;
    uint32_t slot    = 0;
    if (molt_locate_edge<vertex_t, edge_t>(
          view, descriptors[v], v, minors[i], &cls, &unit, &slot)) {
      edge_value.set(cls, unit, slot, values[i]);
    } else {
      atomicAdd(missing, 1u);
    }
  }
}

/**
 * @brief Attach @p values to the edges (@p majors, @p minors).
 *
 * ONE PROBE PER EDGE, and that is why the build, the insert and the claim did
 * not have to change to gain edge properties. The alternative was to thread a
 * value through every writer that places a key, which is four call sites in
 * three files and a new way for a value to be silently dropped. Here the
 * placement rules stay in one place and the value follows the key by being
 * addressed the same way the key was found.
 *
 * It is a BATCH operation, not a per-iteration one: attach weights once after a
 * build or an insert, then run as many algorithms over them as you like. The
 * cost is a lookup batch, which this structure already does in milliseconds.
 *
 * The one writer that still has to know about values is molt_reclaim_edges,
 * because it relocates keys, and it takes the same view.
 */
template <typename vertex_t,
          typename edge_t,
          typename T,
          bool store_transposed,
          bool multi_gpu,
          typename EdgeValueView>
size_t molt_set_edge_property(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph,
  raft::device_span<vertex_t const> majors,
  raft::device_span<vertex_t const> minors,
  raft::device_span<T const> values,
  EdgeValueView edge_value)
{
  CUGRAPH_EXPECTS(majors.size() == minors.size() && majors.size() == values.size(),
                  "MOLT set_edge_property: majors, minors and values must agree in size.");
  if (majors.size() == 0) { return 0; }

  rmm::device_scalar<uint32_t> missing(0, handle.get_stream());
  auto const grid = raft::grid_1d_thread_t(
    majors.size(), molt_prim_block_size, handle.get_device_properties().maxGridSize[0]);
  molt_set_edge_property_kernel<vertex_t, edge_t, T, EdgeValueView>
    <<<grid.num_blocks, grid.block_size, 0, handle.get_stream()>>>(
      graph.view().device_view(),
      graph.descriptors().data(),
      majors,
      minors,
      values.data(),
      edge_value,
      missing.data());

  return static_cast<size_t>(missing.value(handle.get_stream()));
}

template <typename vertex_t, typename edge_t, typename T, typename EdgeValueView>
__global__ static void molt_get_edge_property_kernel(
  molt_device_view_t<vertex_t, edge_t> view,
  molt_descriptor_t const* descriptors,
  raft::device_span<vertex_t const> majors,
  raft::device_span<vertex_t const> minors,
  T* out,
  EdgeValueView edge_value,
  uint32_t* missing)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto i = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; i < majors.size();
       i += step) {
    auto const v = static_cast<uint64_t>(majors[i]);

    uint32_t cls     = 0;
    molt_unit_t unit = 0;
    uint32_t slot    = 0;
    if (molt_locate_edge<vertex_t, edge_t>(
          view, descriptors[v], v, minors[i], &cls, &unit, &slot)) {
      out[i] = edge_value.get(cls, unit, slot);
    } else {
      atomicAdd(missing, 1u);
    }
  }
}

/// The value attached to each of (@p majors, @p minors), found the same way
/// molt_set_edge_property put it there. Exists so a test can separate a bad
/// store from a bad read without going through an algorithm.
template <typename vertex_t,
          typename edge_t,
          typename T,
          bool store_transposed,
          bool multi_gpu,
          typename EdgeValueView>
size_t molt_get_edge_property(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph,
  raft::device_span<vertex_t const> majors,
  raft::device_span<vertex_t const> minors,
  raft::device_span<T> values,
  EdgeValueView edge_value)
{
  if (majors.size() == 0) { return 0; }

  rmm::device_scalar<uint32_t> missing(0, handle.get_stream());
  auto const grid = raft::grid_1d_thread_t(
    majors.size(), molt_prim_block_size, handle.get_device_properties().maxGridSize[0]);
  molt_get_edge_property_kernel<vertex_t, edge_t, T, EdgeValueView>
    <<<grid.num_blocks, grid.block_size, 0, handle.get_stream()>>>(
      graph.view().device_view(),
      graph.descriptors().data(),
      majors,
      minors,
      values.data(),
      edge_value,
      missing.data());

  return static_cast<size_t>(missing.value(handle.get_stream()));
}

// ---------------------------------------------------------------------------
// the vertex-side reductions, which are thrust and nothing else
// ---------------------------------------------------------------------------

template <typename T, typename InputIterator, typename VertexOp>
T molt_transform_reduce_v(raft::handle_t const& handle,
                          InputIterator first,
                          size_t n,
                          VertexOp v_op,
                          T init)
{
  return thrust::transform_reduce(handle.get_thrust_policy(),
                                  first,
                                  first + static_cast<ptrdiff_t>(n),
                                  v_op,
                                  init,
                                  thrust::plus<T>{});
}

template <typename T, typename InputIterator>
T molt_reduce_v(raft::handle_t const& handle, InputIterator first, size_t n, T init)
{
  return thrust::reduce(
    handle.get_thrust_policy(), first, first + static_cast<ptrdiff_t>(n), init);
}

template <typename InputIterator, typename Predicate>
size_t molt_count_if_v(raft::handle_t const& handle,
                       InputIterator first,
                       size_t n,
                       Predicate pred)
{
  return static_cast<size_t>(thrust::count_if(
    handle.get_thrust_policy(), first, first + static_cast<ptrdiff_t>(n), pred));
}

/// EVERY SHAPE IS SUPPORTED NOW, so this rejects nothing and is kept only as the
/// place a future shape would be caught. It used to demand a single leaf or a
/// partitioned vertex, which quietly meant PageRank could not run on a graph
/// that inserts had mutated: a vertex grown past one leaf becomes an indexed
/// tree, and a tree's leaves are not a contiguous run. molt_vertex_blocks walks
/// the index once at list construction instead, and inline vertices ride along
/// as a virtual block reading the descriptor.
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
void molt_expect_block_shaped(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph)
{
  auto const* desc = graph.descriptors().data();
  auto const bad   = thrust::count_if(
    handle.get_thrust_policy(),
    thrust::make_counting_iterator(size_t{0}),
    thrust::make_counting_iterator(graph.descriptors().size()),
    [desc] __device__(size_t v) -> bool {
      auto const h = molt_height(desc[v].locator);
      return h > molt_descriptor_t::max_height_needed && !molt_is_partitioned(h);
    });

  CUGRAPH_EXPECTS(bad == 0, "MOLT prims: a vertex is taller than the walk's stack.");
}

}  // namespace detail
}  // namespace cugraph
