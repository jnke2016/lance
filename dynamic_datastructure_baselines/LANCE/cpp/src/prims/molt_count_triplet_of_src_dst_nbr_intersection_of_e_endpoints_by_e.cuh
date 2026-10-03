/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// molt_count_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e
// ----------------------------------------------------------------------------
// MOLT counterpart of `count_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e`
// in its base_edge_only mode: for every base edge (v0, v1) of the graph and
// every common neighbor w of v0 and v1, add 1 once, on the base edge. Summing
// those additions gives the total triangle count, discovered once per triangle.
//
// Differences vs the CSR primitive, all of them forced by the storage:
//   * The edge iterator is the bucket work list. `owner[i]` is a base edge's
//     source and every live slot of bucket `i` is a destination, so
//     molt_block_list_t already enumerates every edge and no separate (src, dst)
//     array is materialized. Its per-vertex offsets double as the neighborhood
//     iterator for the intersection, which is why molt_tc_index_t keeps the
//     offsets that molt_make_block_list computes and throws away.
//   * The intersection is a probe, not a merge. MOLT maintains no order a merge
//     could walk, so one side's keys are hashed into the other through the same
//     lookup a point query uses. The walked side is always the base edge's
//     source, which the orientation below makes the lower-degree endpoint for
//     free.
//   * There is no per-edge accumulator. The CSR primitive keeps one because it
//     is shared with the per-edge edge_triangle_count; total count needs only
//     the sum, so each thread accumulates in a register and issues one atomic
//     per work item. An edge's address here is (class, unit, slot) rather than a
//     linear offset, so the buffer would also have to be per class.
//
// THE ORIENTATION IS A PREDICATE, NOT A GRAPH AND NOT A MASK, and that is the
// whole reason this works on a mutating structure. The CSR path materializes a
// degree-ordered directed graph, or attaches a bool edge mask built by
// compute_out_degrees + update_edge_src/dst_property + transform_e. Both are
// derived from degrees, so an insertion invalidates them and they have to be
// rebuilt every batch. MOLT holds the degree in lane 0 of the descriptor, so the
// orientation is one comparison evaluated during the walk, against the degrees
// the graph has at that moment rather than a snapshot.
//
// Correctness does not depend on the order being by degree. Any total order on
// vertices gives each triangle exactly one orientation, which is why the CSR
// predicate breaks ties on vertex id; degree order is chosen to bound the walked
// side, not to make the count right. So a stale degree order would cost balance
// and never correctness, and here the order is never stale anyway.
//
// TWO GATES, AND BOTH ARE REQUIRED. The graph is stored symmetric, so an
// undirected edge appears twice and a triangle is reachable from all six of its
// directed edges. Gate 1 admits a base edge (u, v) only when ord(u) < ord(v),
// which leaves each undirected edge once. Gate 2 admits a discovered common
// neighbor w only when ord(v) < ord(w). For a triangle ordered
// ord(u) < ord(v) < ord(w), gate 1 admits the base edges (u, v), (u, w) and
// (v, w), and gate 2 then keeps only (u, v) finding w, since (u, w) would need
// ord(w) < ord(v) and (v, w) would need ord(w) < ord(u). Exactly one discovery
// per triangle, so the returned sum is the triangle count and the caller's
// divisor is 1, matching the CSR path run on a materialized DODG. Gate 1 alone
// would leave each triangle found from all three of its edges, and the sum would
// be 3T rather than T.
//
// Gate 2 is applied before the probe rather than after it. It is a 16 B
// descriptor read against a 128 B bucket read, and it rejects the keys of the
// walked side that sit below the base edge in the order, which is most of them
// for a low-degree source.
//
// Self-loops need no mask. A base edge with u == v fails gate 1's strict
// comparison, exactly as the CSR predicate's strict orientation test drops them.
//
// Performance shape:
//   * The walked side is read symmetric, so the traversal covers the whole
//     neighborhood where a materialized DODG would hold half of it. The probes
//     are DODG-equivalent, because gate 2 admits only keys above the base edge
//     in the order. So this pays about twice the read traffic of the CSR path on
//     a DODG and the same number of probes, and buys an orientation that costs
//     nothing to maintain across a batch.
//   * One atomic per work item, and one probe per admitted (v, w) candidate.
//     The atomic count is independent of the lookup mode.
//
// THE LOOKUP MODE IS A RUNTIME CHOICE, all three of molt_lookup_mode_t, because
// which one wins is a measurement. thread_per_query keeps 32 probes in flight
// per warp, warp_per_query spends the warp on one bucket compare, and
// level_per_thread gives four lanes to a query so a warp holds eight. See the
// note above each kernel for why the three need three different thread mappings
// rather than one kernel with a switch.

#include "structure/detail/molt_prims.cuh"
#include "structure/detail/molt_probe.cuh"

#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_property.hpp>
#include <cugraph/utilities/error.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

namespace cugraph {

namespace detail {

// ----------------------------------------------------------------------------
// The index
// ----------------------------------------------------------------------------

/**
 * @brief The bucket work list, plus the per-vertex offsets into it.
 *
 * molt_make_block_list computes those offsets to place each vertex's entries and
 * then discards them, because a reduction over edges never needs to go from a
 * vertex back to its own blocks. An intersection does: the walked side is a
 * whole neighborhood, and `[off[v], off[v + 1])` names its buckets without a
 * descent and without a case analysis, because molt_vertex_blocks already did
 * that analysis when the list was filled. Keeping the array is 4 B per vertex
 * and removes the only per-work-item walk this primitive would otherwise need.
 *
 * Invalidated by whatever invalidates the block list, which is a build, a
 * reclaim, or an insertion that spills, and not by a delete.
 */
template <typename vertex_t, typename edge_t>
struct molt_tc_index_t {
  molt_block_list_t<vertex_t, edge_t> blocks;
  rmm::device_uvector<uint32_t> off;

  explicit molt_tc_index_t(rmm::cuda_stream_view stream) : blocks(stream), off(0, stream) {}

  size_t size() const { return blocks.size(); }
};

/**
 * @brief Build the work list and keep its offsets.
 *
 * MODIFIED COPY of molt_make_block_list_fast in
 * structure/detail/molt_prims.cuh, which is unchanged and still the right call
 * for every caller that does not need the offsets. The one difference is the
 * last line: that function lets `off` go out of scope, this one moves it into
 * the returned index. Everything else — molt_block_offsets, the thread-per-block
 * fill with the owner recovered by binary search, the warp pass over the
 * compacted tree list — is the original and must stay in step with it.
 *
 * Copied rather than shared because the two differ only in a return type, and
 * changing the original's would touch every PageRank caller.
 *
 * Not the warp-per-vertex molt_make_block_list, which computes the same offsets
 * and would have been the obvious thing to adapt: at scale 22 it measured
 * 11.5 ms against about 0.3 ms here, because almost every vertex owns one block
 * and 31 lanes of each warp idle.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
molt_tc_index_t<vertex_t, edge_t> molt_make_tc_index(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph)
{
  auto const stream = handle.get_stream();
  auto const max_grid = handle.get_device_properties().maxGridSize[0];

  molt_tc_index_t<vertex_t, edge_t> index(stream);

  auto t       = molt_block_offsets<vertex_t, edge_t, store_transposed, multi_gpu>(handle, graph);
  auto& off    = std::get<0>(t);
  auto& trees  = std::get<1>(t);
  auto const n = graph.descriptors().size();
  if (n == 0) {
    index.off = std::move(off);
    return index;
  }

  uint32_t n_work = 0;
  raft::update_host(&n_work, off.data() + n, 1, stream);
  handle.sync_stream();
  if (n_work == 0) {
    index.off = std::move(off);
    return index;
  }

  index.blocks.owner.resize(n_work, stream);
  index.blocks.unit.resize(n_work, stream);
  index.blocks.size_class.resize(n_work, stream);

  auto const view = graph.view().device_view();
  {
    auto const grid = raft::grid_1d_thread_t(n_work, molt_prim_block_size, max_grid);
    molt_block_fill_kernel<vertex_t, edge_t><<<grid.num_blocks, grid.block_size, 0, stream>>>(
      view,
      raft::device_span<uint32_t const>(off.data(), off.size()),
      raft::device_span<vertex_t>(index.blocks.owner.data(), index.blocks.owner.size()),
      raft::device_span<molt_unit_t>(index.blocks.unit.data(), index.blocks.unit.size()),
      raft::device_span<uint8_t>(index.blocks.size_class.data(), index.blocks.size_class.size()),
      n_work);
    RAFT_CHECK_CUDA(stream);
  }
  if (trees.size() > 0) {
    auto const grid = raft::grid_1d_warp_t(trees.size(), molt_prim_block_size, max_grid);
    molt_block_fill_tree_kernel<vertex_t, edge_t><<<grid.num_blocks, grid.block_size, 0, stream>>>(
      view,
      raft::device_span<vertex_t const>(trees.data(), trees.size()),
      raft::device_span<uint32_t const>(off.data(), off.size()),
      raft::device_span<vertex_t>(index.blocks.owner.data(), index.blocks.owner.size()),
      raft::device_span<molt_unit_t>(index.blocks.unit.data(), index.blocks.unit.size()),
      raft::device_span<uint8_t>(index.blocks.size_class.data(), index.blocks.size_class.size()));
    RAFT_CHECK_CUDA(stream);
  }

  index.off = std::move(off);
  return index;
}

// ----------------------------------------------------------------------------
// The orientation, and one bucket's keys
// ----------------------------------------------------------------------------

/// Does @p a precede @p b in the degree order? The CSR predicate verbatim:
/// lower out-degree first, ties broken by vertex id so that the relation is a
/// total order rather than a partial one. Strict, so a == b is false and a
/// self-loop is dropped by the caller without a mask.
///
/// The degrees come in as uint64_t rather than as edge_t because the two ways
/// of reading one disagree: molt_degree_of unpacks lane 0 and returns the raw
/// field, while molt_device_view_t::degree narrows it to edge_t. A degree is
/// non-negative either way, so widening both is lossless and it keeps the
/// predicate from having to be instantiated per pair of sources.
template <typename vertex_t>
__device__ __forceinline__ bool molt_dodg_before(uint64_t deg_a,
                                                 vertex_t a,
                                                 uint64_t deg_b,
                                                 vertex_t b)
{
  return (deg_a < deg_b) || ((deg_a == deg_b) && (a < b));
}

/**
 * @brief One entry of the work list, resolved to the keys it holds.
 *
 * The shapes differ in where the keys live but not in how they read, so this is
 * what keeps the outer base-edge loop and the inner neighborhood walk from
 * disagreeing about what a bucket is. An inline vertex owns no unit: its entry
 * carries the VERTEX ID in `unit`, which is what molt_edge_property_view_t
 * indexes inline values by, and its keys come out of the descriptor.
 *
 * Liveness is the key itself. Requirement 134 removed the mask word, so a
 * reader tests the key against both sentinels rather than consulting a mask,
 * exactly as molt_scan_search_kernel does. The bound on the scan is the class's
 * slot count above height 1 and the DEGREE at height 1, which is that kernel's
 * `lim` and is copied here for the same reason: only a partitioned bucket is
 * guaranteed to have had every slot written.
 */
template <typename vertex_t>
struct molt_tc_bucket_t {
  vertex_t const* keys;  ///< null when the keys are inline
  uint64_t locator;      ///< the inline keys' home, unused otherwise
  uint32_t slots;
  bool is_inline;

  __device__ __forceinline__ vertex_t key(uint32_t s) const
  {
    return is_inline ? molt_inline_key<vertex_t>(locator, s) : keys[s];
  }

  /// Is slot @p s a real neighbor? Every sentinel, per requirement 134, which is
  /// the index pad and BOTH empty values: a partitioned bucket holds
  /// molt_slot_erased wherever a delete has been, and counting one as a neighbor
  /// would put a non-vertex into a triplet.
  __device__ __forceinline__ bool live(vertex_t k) const
  {
    return (k != molt_key_pad<vertex_t>) && molt_slot_live<vertex_t>(k);
  }
};

template <typename vertex_t, typename edge_t>
__device__ __forceinline__ molt_tc_bucket_t<vertex_t> molt_tc_bucket_at(
  molt_device_view_t<vertex_t, edge_t> const& view,
  molt_descriptor_t const& desc,
  molt_unit_t unit,
  uint8_t size_class)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  molt_tc_bucket_t<vertex_t> b{};
  b.keys      = nullptr;
  b.locator   = 0;
  b.slots     = 0;
  b.is_inline = (size_class == molt_inline_block);

  if (b.is_inline) {
    b.locator = desc.locator;
    auto const d = static_cast<uint32_t>(molt_degree_of(desc));
    auto const c = molt_inline_cap<vertex_t>();
    b.slots      = (d < c) ? d : c;
    return b;
  }
  // A partitioned vertex can name a bucket that was never allocated; the fill
  // kernel stores the sentinel rather than skipping the entry, so the work list
  // has holes and every consumer has to tolerate them.
  if (unit == molt_descriptor_t::invalid_unit) { return b; }

  auto const cls = static_cast<uint32_t>(size_class);
  b.keys         = view.pool.leaf_keys(cls, unit);
  b.slots        = static_cast<uint32_t>(geometry::class_slots(cls));
  if (molt_height(desc.locator) == 1u) {
    auto const d = static_cast<uint32_t>(molt_degree_of(desc));
    if (d < b.slots) { b.slots = d; }
  }
  return b;
}

// ----------------------------------------------------------------------------
// The counting operators
// ----------------------------------------------------------------------------

// TOTAL triangle counting op: one unit charged to the base edge per common
// neighbor, nothing to the supporting edges. Each triangle therefore costs a
// single discovery with no (v0, w) / (v1, w) scatter, and the sum over base
// edges is the triangle count. The CSR primitive plugs the same choice in as
// total_count_triplet_op_t; it is a struct here for the same reason, so that a
// per-edge variant can be added without touching the walk.
template <typename vertex_t, typename edge_t>
struct molt_total_count_triplet_op_t {
  __device__ __forceinline__ uint64_t operator()(vertex_t /*v0*/,
                                                 vertex_t /*v1*/,
                                                 vertex_t /*w*/) const
  {
    return uint64_t{1};
  }
};

// ----------------------------------------------------------------------------
// The level-parallel probe, as something a kernel of our own can call
// ----------------------------------------------------------------------------

/**
 * @brief MODIFIED COPY of the body of molt_lookup_level_kernel, from
 * structure/detail/molt_probe.cuh. That kernel is unchanged.
 *
 * WHY A COPY. The other two lookup modes are already device functions —
 * molt_lookup and molt_lookup_thread — so a kernel of ours simply calls them.
 * The third exists only as a kernel, because its unit of work is (query, level)
 * rather than a query, and that mapping is welded to `gtid` at the top of the
 * launch. There is nothing to call, so taking the mode means reproducing it.
 *
 * WHAT CHANGED, and it is only the boundary:
 *   * The thread-to-work mapping moved out to the caller. The original derives
 *     `q`, `l` and `tile_mask` from `gtid` and reads (v, key) from the batch;
 *     here all five arrive as arguments, because our caller has already spent
 *     the warp on a work item and is handing the tile one candidate out of a
 *     bucket rather than one entry of a query array.
 *   * A dead-key guard on entry. The original never needs one: a lookup batch is
 *     a real edge list, so no query is ever molt_slot_dead. We need it, because
 *     passing the dead value is how a caller retires a tile that has no
 *     candidate left while still bringing it to the ballot.
 *   * It returns the tile's answer instead of storing it, so the caller decides
 *     what a hit means.
 * The probe itself — the descriptor broadcast, the four shapes, the level
 * products advanced a tile at a time — is the original line for line, and has
 * to stay that way.
 *
 * PRECONDITION: EVERY LANE OF THE WARP MUST CALL THIS, the same requirement the
 * original satisfies by running its out-of-range lanes to the end. The answer
 * comes out of a warp-wide __ballot_sync, so a lane that skips the call hangs
 * the warp. @p active marks the lanes whose (v, key) is real; an inactive lane
 * still has to arrive. Inside the call the lanes may diverge freely, and do:
 * nothing between here and the ballot is warp-collective.
 */
template <typename vertex_t, typename edge_t, bool has_levels>
__device__ inline bool molt_tc_lookup_level_tile(molt_device_view_t<vertex_t, edge_t> const& view,
                                                 vertex_t v,
                                                 vertex_t key,
                                                 uint32_t l,
                                                 uint32_t tile_mask,
                                                 bool active)
{
  auto constexpr tile = molt_lookup_tile;

  bool hit = false;

  if (active && molt_slot_live<vertex_t>(key)) {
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
              base = (levels > 1u) ? static_cast<molt_unit_t>(view.growth.level_at(root, 0).base)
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

  return (__ballot_sync(raft::warp_full_mask(), hit) & tile_mask) != 0u;
}

// ----------------------------------------------------------------------------
// The walk
// ----------------------------------------------------------------------------

/// The three arrays of the work list plus the offsets, as spans, so that the
/// kernels below take one argument instead of four and the walk can be written
/// once. Trivially copyable, so it goes to the device by value.
template <typename vertex_t, typename edge_t>
struct molt_tc_index_view_t {
  raft::device_span<uint32_t const> off;
  raft::device_span<vertex_t const> owner;
  raft::device_span<molt_unit_t const> unit;
  raft::device_span<uint8_t const> size_class;
};

template <typename vertex_t, typename edge_t>
molt_tc_index_view_t<vertex_t, edge_t> molt_tc_index_view(
  molt_tc_index_t<vertex_t, edge_t> const& index)
{
  return molt_tc_index_view_t<vertex_t, edge_t>{
    raft::device_span<uint32_t const>(index.off.data(), index.off.size()),
    raft::device_span<vertex_t const>(index.blocks.owner.data(), index.blocks.owner.size()),
    raft::device_span<molt_unit_t const>(index.blocks.unit.data(), index.blocks.unit.size()),
    raft::device_span<uint8_t const>(index.blocks.size_class.data(),
                                     index.blocks.size_class.size())};
}

/**
 * @brief One work item's triangles, with the probe left open.
 *
 * WHY THE THREAD AND WARP MODES SHARE THIS AND THE LEVEL MODE DOES NOT. Both of
 * the first two probe with a call that answers for one (v, w): the thread form
 * answers for the calling thread, the warp form answers for the calling warp,
 * and in each the caller's unit of work makes exactly one query at a time. The
 * loop nest is therefore identical and only the call inside it differs, which is
 * what @p probe is. The level form breaks the assumption: it answers for a
 * QUARTER of a warp, so eight candidates are in flight at once and the innermost
 * loop is strided rather than serial. That is a different nest, and it is
 * written out separately below.
 *
 * UNIFORMITY. With the warp-collective probe every lane of the warp calls this
 * with the same @p w, so every bound and every branch here is warp-uniform and
 * all 32 lanes reach each probe together, which is what molt_lookup requires.
 * Nothing in this function may become data dependent per lane.
 *
 * The nest is: the base edges of this bucket, then for each admitted one, the
 * whole neighborhood of the bucket's owner.
 */
template <typename vertex_t, typename edge_t, typename probe_t, typename op_t>
__device__ uint64_t molt_tc_count_work_item(molt_device_view_t<vertex_t, edge_t> const& view,
                                            molt_tc_index_view_t<vertex_t, edge_t> const& index,
                                            size_t w,
                                            probe_t probe,
                                            op_t op)
{
  auto const u      = index.owner[w];
  auto const desc_u = view.descriptors[u];
  auto const deg_u  = molt_degree_of(desc_u);

  auto const base = molt_tc_bucket_at<vertex_t, edge_t>(view, desc_u, index.unit[w], index.size_class[w]);

  auto const lo = index.off[u];
  auto const hi = index.off[u + 1];

  uint64_t acc = 0;

  for (uint32_t s = 0; s < base.slots; ++s) {
    auto const v = base.key(s);
    if (!base.live(v)) { continue; }

    // GATE 1. Each undirected edge survives in one direction only. A self-loop
    // fails the strict comparison and needs no mask.
    auto const deg_v = view.degree(v);
    if (!molt_dodg_before(deg_u, u, deg_v, v)) { continue; }

    // N(u), which gate 1 has just made the smaller of the two endpoints.
    for (uint32_t b = lo; b < hi; ++b) {
      auto const nbr =
        molt_tc_bucket_at<vertex_t, edge_t>(view, desc_u, index.unit[b], index.size_class[b]);

      for (uint32_t t = 0; t < nbr.slots; ++t) {
        auto const c = nbr.key(t);
        if (!nbr.live(c)) { continue; }

        // GATE 2, BEFORE THE PROBE. A 16 B descriptor read to avoid a 128 B
        // bucket read, and it rejects most of a low-degree owner's keys. It also
        // subsumes c == u and c == v, both of which fail the strict comparison.
        if (!molt_dodg_before(deg_v, v, view.degree(c), c)) { continue; }

        if (probe(v, c)) { acc += op(u, v, c); }
      }
    }
  }

  return acc;
}

/// Sum @p acc across the warp into lane 0 and add it once. One atomic per warp
/// rather than per thread; the walk above already reduced a whole work item
/// into a register, so this is the only global traffic the count produces.
__device__ __forceinline__ void molt_tc_warp_accumulate(uint64_t acc, unsigned long long* total)
{
  for (uint32_t d = raft::warp_size() / 2; d > 0; d >>= 1) {
    acc += __shfl_down_sync(raft::warp_full_mask(), acc, d);
  }
  if ((threadIdx.x % raft::warp_size()) == 0 && acc != 0) {
    atomicAdd(total, static_cast<unsigned long long>(acc));
  }
}

/**
 * @brief The live keys the work list enumerates, summed. A DIAGNOSTIC.
 *
 * The walk below can only discover a triangle whose edges it enumerates, so
 * the enumeration has to reach every neighbour the probe would find. This
 * returns what it actually reaches, and the caller compares it against the sum
 * of the descriptors' degrees. They must be equal. When they are not, a
 * triangle count that is slightly low is explained by the walk missing edges
 * rather than by the probe, the gates or the orientation, and those have very
 * different fixes.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_tc_enumerated_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                 molt_tc_index_view_t<vertex_t, edge_t> index,
                                                 size_t n_work,
                                                 unsigned long long* total)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;

  uint64_t acc = 0;
  for (auto w = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; w < n_work; w += step) {
    auto const u = index.owner[w];
    auto const b = molt_tc_bucket_at<vertex_t, edge_t>(
      view, view.descriptors[u], index.unit[w], index.size_class[w]);
    for (uint32_t s = 0; s < b.slots; ++s) {
      if (b.live(b.key(s))) { ++acc; }
    }
  }

  molt_tc_warp_accumulate(acc, total);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
uint64_t molt_tc_enumerated_edges(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph,
  molt_tc_index_t<vertex_t, edge_t> const& index)
{
  auto const stream = handle.get_stream();
  auto const n_work = index.size();
  if (n_work == 0) { return uint64_t{0}; }

  rmm::device_scalar<unsigned long long> total(0, stream);
  auto const grid = raft::grid_1d_thread_t(
    n_work, molt_probe_block_size, handle.get_device_properties().maxGridSize[0]);
  molt_tc_enumerated_kernel<vertex_t, edge_t>
    <<<grid.num_blocks, grid.block_size, 0, stream>>>(
      graph.view().device_view(), molt_tc_index_view(index), n_work, total.data());
  RAFT_CHECK_CUDA(stream);

  return static_cast<uint64_t>(total.value(stream));
}

/**
 * @brief Edges the walk enumerates but the probe cannot find. A DIAGNOSTIC.
 *
 * The intersection is an enumeration on one side and a probe on the other, and
 * it is only correct if the two agree about what the graph contains. The graph
 * is symmetric, so for every (u, v) the walk enumerates, a probe of v for u
 * MUST succeed. This counts the ones that do not.
 *
 * A non-zero answer localises a wrong triangle count to the probe, with the
 * enumeration and the orientation exonerated, and it does so without needing a
 * triangle anywhere in the picture.
 */
template <typename vertex_t, typename edge_t, bool has_levels>
__global__ static void molt_tc_probe_miss_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                 molt_tc_index_view_t<vertex_t, edge_t> index,
                                                 size_t n_work,
                                                 unsigned long long* total)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;

  uint64_t acc = 0;
  for (auto w = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; w < n_work; w += step) {
    auto const u = index.owner[w];
    auto const b = molt_tc_bucket_at<vertex_t, edge_t>(
      view, view.descriptors[u], index.unit[w], index.size_class[w]);
    for (uint32_t s = 0; s < b.slots; ++s) {
      auto const v = b.key(s);
      if (!b.live(v)) { continue; }
      if (molt_lookup_thread<vertex_t, edge_t>(view, v, u, has_levels)) { continue; }
      ++acc;
    }
  }

  molt_tc_warp_accumulate(acc, total);
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
uint64_t molt_tc_probe_misses(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph,
  molt_tc_index_t<vertex_t, edge_t> const& index)
{
  auto const stream = handle.get_stream();
  auto const n_work = index.size();
  if (n_work == 0) { return uint64_t{0}; }

  auto const view = graph.view().device_view();
  rmm::device_scalar<unsigned long long> total(0, stream);
  auto const grid = raft::grid_1d_thread_t(
    n_work, molt_probe_block_size, handle.get_device_properties().maxGridSize[0]);
  molt_dispatch_flags(view.growth.rows != nullptr, [&](auto l) {
    molt_tc_probe_miss_kernel<vertex_t, edge_t, decltype(l)::value>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        view, molt_tc_index_view(index), n_work, total.data());
  });
  RAFT_CHECK_CUDA(stream);

  return static_cast<uint64_t>(total.value(stream));
}

/// One edge the walk found and the probe did not, with the shape of the vertex
/// whose lookup failed. A DIAGNOSTIC; see molt_tc_probe_miss_kernel.
struct molt_tc_miss_t {
  int64_t v;        ///< the vertex whose adjacency was probed
  int64_t key;      ///< the key that is present but was not found
  uint64_t degree;  ///< v's degree
  uint32_t height;
  uint32_t size_class;
  uint32_t levels;      ///< partitioned only
  uint32_t nb0;         ///< partitioned only: level 0's bucket count
  uint64_t root;
  uint32_t is_inline;
  uint32_t is_partitioned;
  uint32_t has_overflow;
  uint32_t slot;  ///< which slot of u's bucket held it
};

template <typename vertex_t, typename edge_t, bool has_levels>
__global__ static void molt_tc_miss_dump_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                molt_tc_index_view_t<vertex_t, edge_t> index,
                                                size_t n_work,
                                                molt_tc_miss_t* out,
                                                uint32_t cap,
                                                unsigned int* n_out)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;

  for (auto w = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; w < n_work; w += step) {
    auto const u = index.owner[w];
    auto const b = molt_tc_bucket_at<vertex_t, edge_t>(
      view, view.descriptors[u], index.unit[w], index.size_class[w]);
    for (uint32_t s = 0; s < b.slots; ++s) {
      auto const v = b.key(s);
      if (!b.live(v)) { continue; }
      if (molt_lookup_thread<vertex_t, edge_t>(view, v, u, has_levels)) { continue; }

      auto const at = atomicAdd(n_out, 1u);
      if (at >= cap) { continue; }

      auto const desc    = view.descriptors[v];
      auto const locator = desc.locator;
      auto const degree  = molt_degree_of(desc);
      auto const height  = molt_height(locator);
      auto const part    = molt_is_partitioned(height);

      molt_tc_miss_t r{};
      r.v              = static_cast<int64_t>(v);
      r.key            = static_cast<int64_t>(u);
      r.degree         = degree;
      r.height         = height;
      r.size_class     = molt_size_class(locator);
      r.levels         = part ? view.growth.levels_at(
                           height, static_cast<uint64_t>(molt_root(locator)))
                              : 0u;
      r.nb0            = part ? static_cast<uint32_t>(
                       molt_partition_range<vertex_t, edge_t>(locator, degree))
                              : 0u;
      r.root           = static_cast<uint64_t>(molt_root(locator));
      r.is_inline      = view.is_inline(v) ? 1u : 0u;
      r.is_partitioned = part ? 1u : 0u;
      r.has_overflow   = molt_has_overflow(locator) ? 1u : 0u;
      r.slot           = s;
      out[at]          = r;
    }
  }
}

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
std::vector<molt_tc_miss_t> molt_tc_miss_dump(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph,
  molt_tc_index_t<vertex_t, edge_t> const& index,
  uint32_t cap)
{
  auto const stream = handle.get_stream();
  auto const n_work = index.size();
  std::vector<molt_tc_miss_t> host;
  if (n_work == 0) { return host; }

  auto const view = graph.view().device_view();
  rmm::device_uvector<molt_tc_miss_t> out(cap, stream);
  rmm::device_scalar<unsigned int> n_out(0, stream);

  auto const grid = raft::grid_1d_thread_t(
    n_work, molt_probe_block_size, handle.get_device_properties().maxGridSize[0]);
  molt_dispatch_flags(view.growth.rows != nullptr, [&](auto l) {
    molt_tc_miss_dump_kernel<vertex_t, edge_t, decltype(l)::value>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        view, molt_tc_index_view(index), n_work, out.data(), cap, n_out.data());
  });
  RAFT_CHECK_CUDA(stream);

  auto n = static_cast<size_t>(n_out.value(stream));
  if (n > cap) { n = cap; }
  host.resize(n);
  if (n > 0) { raft::update_host(host.data(), out.data(), n, stream); }
  handle.sync_stream();
  return host;
}

// ----------------------------------------------------------------------------
// The kernels, one per lookup mode
// ----------------------------------------------------------------------------

/// ONE THREAD PER WORK ITEM. 32 independent probes in flight per warp, each a
/// serial descent in registers. The mode the batch lookup launch defaults to,
/// and the one a grid-stride loop helps most, since a thread holding several
/// buckets has several independent 128 B loads outstanding.
template <typename vertex_t, typename edge_t, bool has_levels>
__global__ static void molt_tc_thread_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                             molt_tc_index_view_t<vertex_t, edge_t> index,
                                             size_t n_work,
                                             unsigned long long* total)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;

  uint64_t acc = 0;
  for (auto w = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; w < n_work; w += step) {
    acc += molt_tc_count_work_item(
      view,
      index,
      w,
      [&view](vertex_t a, vertex_t k) {
        return molt_lookup_thread<vertex_t, edge_t>(view, a, k, has_levels);
      },
      molt_total_count_triplet_op_t<vertex_t, edge_t>{});
  }

  molt_tc_warp_accumulate(acc, total);
}

/// ONE WARP PER WORK ITEM. The warp spends all 32 lanes on a single bucket
/// compare, which is the lowest latency available for one probe and the highest
/// cost in lanes. Every lane runs the identical walk so that all 32 arrive at
/// each molt_lookup together; see molt_tc_count_work_item on uniformity.
template <typename vertex_t, typename edge_t, bool has_levels>
__global__ static void molt_tc_warp_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                           molt_tc_index_view_t<vertex_t, edge_t> index,
                                           size_t n_work,
                                           unsigned long long* total)
{
  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const step = static_cast<size_t>(gridDim.x) * (blockDim.x / raft::warp_size());

  uint64_t acc = 0;
  for (auto w = tid / raft::warp_size(); w < n_work; w += step) {
    auto const mine = molt_tc_count_work_item(
      view,
      index,
      w,
      [&view](vertex_t a, vertex_t k) {
        return molt_lookup<vertex_t, edge_t>(view, a, k, has_levels);
      },
      molt_total_count_triplet_op_t<vertex_t, edge_t>{});
    // Every lane computed the same answer, so only one may keep it.
    if ((threadIdx.x % raft::warp_size()) == 0) { acc += mine; }
  }

  molt_tc_warp_accumulate(acc, total);
}

/// ONE WARP PER WORK ITEM, EIGHT CANDIDATES AT A TIME. molt_lookup_tile lanes go
/// to a query, so the warp holds warp_size / tile of them and the innermost loop
/// is strided by that instead of serial.
///
/// THE LOOP BOUNDS STAY WARP-UNIFORM, which is the whole constraint. Every tile
/// works inside the same work item, the same base edge and the same neighbor
/// bucket, so all three loops are driven by values every lane agrees on, and the
/// strided one runs ceil(slots / tiles) rounds for everybody. A tile with no
/// candidate in its round, or one whose candidate fails gate 2, passes
/// molt_slot_dead and inactive and still arrives at the ballot.
template <typename vertex_t, typename edge_t, bool has_levels>
__global__ static void molt_tc_level_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                            molt_tc_index_view_t<vertex_t, edge_t> index,
                                            size_t n_work,
                                            unsigned long long* total)
{
  auto constexpr tile  = molt_lookup_tile;
  auto const tiles     = static_cast<uint32_t>(raft::warp_size()) / tile;
  auto const lane      = static_cast<uint32_t>(threadIdx.x % raft::warp_size());
  auto const l         = lane % tile;
  auto const my_tile   = lane / tile;
  auto const tile_mask = ((1u << tile) - 1u) << (my_tile * tile);

  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const step = static_cast<size_t>(gridDim.x) * (blockDim.x / raft::warp_size());

  auto const op = molt_total_count_triplet_op_t<vertex_t, edge_t>{};

  uint64_t acc = 0;
  for (auto w = tid / raft::warp_size(); w < n_work; w += step) {
    auto const u      = index.owner[w];
    auto const desc_u = view.descriptors[u];
    auto const deg_u  = molt_degree_of(desc_u);

    auto const base =
      molt_tc_bucket_at<vertex_t, edge_t>(view, desc_u, index.unit[w], index.size_class[w]);

    auto const lo = index.off[u];
    auto const hi = index.off[u + 1];

    for (uint32_t s = 0; s < base.slots; ++s) {
      auto const v = base.key(s);
      if (!base.live(v)) { continue; }

      auto const deg_v = view.degree(v);
      if (!molt_dodg_before(deg_u, u, deg_v, v)) { continue; }  // gate 1

      for (uint32_t b = lo; b < hi; ++b) {
        auto const nbr =
          molt_tc_bucket_at<vertex_t, edge_t>(view, desc_u, index.unit[b], index.size_class[b]);

        for (uint32_t t0 = 0; t0 < nbr.slots; t0 += tiles) {
          auto const t = t0 + my_tile;

          auto c      = molt_slot_dead<vertex_t>;
          bool active = false;
          if (t < nbr.slots) {
            auto const k = nbr.key(t);
            if (nbr.live(k) && molt_dodg_before(deg_v, v, view.degree(k), k)) {  // gate 2
              c      = k;
              active = true;
            }
          }

          auto const hit =
            molt_tc_lookup_level_tile<vertex_t, edge_t, has_levels>(view, v, c, l, tile_mask, active);

          // The tile's answer belongs to the tile, so one lane of it records.
          if (active && (l == 0) && hit) { acc += op(u, v, c); }
        }
      }
    }
  }

  molt_tc_warp_accumulate(acc, total);
}

// ----------------------------------------------------------------------------
// The entry point
// ----------------------------------------------------------------------------

/**
 * @brief For every base edge and every common neighbor of its endpoints, add
 * one; return the sum.
 *
 * The MOLT counterpart of
 * count_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e with
 * base_edge_only set, reduced to a scalar rather than left in an edge property.
 * Both gates are applied here, so the result is the triangle count itself and
 * the caller's divisor is 1, matching the CSR path run on a materialized DODG.
 *
 * @param index  Built by molt_make_tc_index, and valid only as long as the
 *               shape is: a build, a reclaim or an insertion that spills
 *               invalidates it. Passed in rather than built here because a
 *               dynamic benchmark rebuilds it once per window and then counts,
 *               and the two costs are reported separately.
 * @param mode   Which of the three probes to use. A runtime choice on purpose:
 *               the three differ only in how many lanes go to one query, and
 *               which wins is a property of the graph, not of the algorithm.
 * @return The total triangle count.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
uint64_t molt_count_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph,
  molt_tc_index_t<vertex_t, edge_t> const& index,
  molt_lookup_mode_t mode = molt_lookup_mode_t::thread_per_query)
{
  auto const stream = handle.get_stream();
  auto const n_work = index.size();
  if (n_work == 0) { return uint64_t{0}; }

  auto const view      = graph.view().device_view();
  auto const index_v   = molt_tc_index_view(index);
  auto const max_grid  = handle.get_device_properties().maxGridSize[0];

  rmm::device_scalar<unsigned long long> total(0, stream);

  // Graph-global, so it becomes a template argument here for the same reason
  // the batch lookup launch does it: as a runtime bool the compiler emits the
  // level walk for queries that cannot take it, and the live registers cost
  // occupancy in a kernel that is latency-bound. See molt_lookup.
  auto const has_levels = view.growth.rows != nullptr;

  if (mode == molt_lookup_mode_t::level_per_thread) {
    auto const grid = raft::grid_1d_warp_t(n_work, molt_probe_block_size, max_grid);
    molt_dispatch_flags(has_levels, [&](auto l) {
      molt_tc_level_kernel<vertex_t, edge_t, decltype(l)::value>
        <<<grid.num_blocks, grid.block_size, 0, stream>>>(view, index_v, n_work, total.data());
    });
  } else if (mode == molt_lookup_mode_t::warp_per_query) {
    auto const grid = raft::grid_1d_warp_t(n_work, molt_probe_block_size, max_grid);
    molt_dispatch_flags(has_levels, [&](auto l) {
      molt_tc_warp_kernel<vertex_t, edge_t, decltype(l)::value>
        <<<grid.num_blocks, grid.block_size, 0, stream>>>(view, index_v, n_work, total.data());
    });
  } else {
    auto const grid = raft::grid_1d_thread_t(n_work, molt_probe_block_size, max_grid);
    molt_dispatch_flags(has_levels, [&](auto l) {
      molt_tc_thread_kernel<vertex_t, edge_t, decltype(l)::value>
        <<<grid.num_blocks, grid.block_size, 0, stream>>>(view, index_v, n_work, total.data());
    });
  }
  RAFT_CHECK_CUDA(stream);

  return static_cast<uint64_t>(total.value(stream));
}

}  // namespace detail

}  // namespace cugraph
