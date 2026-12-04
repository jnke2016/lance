/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Insert into a PARTITIONED vertex (requirement 136 phase 2). A sibling of
 * molt_insert.cuh rather than a branch inside it, because the two share no step:
 * an indexed vertex grows by repacking leaves and rebuilding index nodes, and a
 * partitioned one has no index to rebuild and may not move a key that is already
 * placed.
 *
 * The whole design follows from that one prohibition. A key that does not fit
 * goes to a NEW LEVEL, addressed from the key by its own hash, and the levels
 * already there are left untouched. Nothing is rehashed, nothing is copied, and
 * insert stays a CAS — which is the cost Hornet pays instead, copying the whole
 * adjacency into a doubled block on every growth event.
 */
#pragma once

#include "structure/detail/molt_build.cuh"
#include "structure/detail/molt_insert.cuh"
#include "structure/detail/molt_insert_trace.cuh"
#include "structure/detail/molt_probe.cuh"

#include <cugraph/molt_graph.hpp>
#include <cugraph/utilities/error.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/util/cuda_utils.cuh>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/distance.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

namespace cugraph {
namespace detail {

/// Named rather than a lambda because thrust::transform_reduce asks its operator
/// for a return type in HOST code, which a device lambda cannot answer.
template <typename vertex_t>
struct molt_partition_level_t {
  molt_descriptor_t const* descriptors{};
  molt_growth_view_t growth{};

  __device__ uint32_t operator()(vertex_t v) const
  {
    auto const loc = descriptors[v].locator;
    return growth.levels_at(molt_height(loc), static_cast<uint64_t>(molt_root(loc)));
  }
};

/// Splits a batch by which write path its major needs. True side first, so
/// thrust::stable_partition leaves the indexed edges where the existing pipeline
/// already expects to find them and the partitioned ones in a suffix.
template <typename vertex_t>
struct molt_indexed_major_t {
  molt_descriptor_t const* descriptors{};

  template <typename tuple_t>
  __device__ bool operator()(tuple_t t) const
  {
    auto const v = static_cast<uint64_t>(thrust::get<0>(t));
    return !molt_is_partitioned(molt_height(descriptors[v].locator));
  }
};

/**
 * @brief Try to place each key in the levels its vertex already has. Placed?
 *
 * One thread per key, and the key's vertex is `majors[i]` because the batch was
 * sorted — no owner array and no search. What each thread does is exactly what a
 * reader would do, in the same order, through the same molt_claim_in_level, which
 * is the only way the two can be guaranteed to agree about where a key lives.
 *
 * Level 0 first, and that is required rather than an optimisation: delete frees
 * slots there, and skipping level 0 would drift a vertex permanently into higher
 * levels while holes sat unused below.
 *
 * @p rank is the key's position within its own vertex's run, and it is here to
 * enforce molt_partition_admits: a vertex may take only as many keys as keep it
 * at `load` keys per bucket it owns, across every level. Keys past that skip the
 * existing levels entirely and go to the spill list, which for a vertex with one
 * level is also what creates the level whose row pins the range for good.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_partition_try_kernel(molt_pool_view_t<vertex_t, edge_t> pool,
                                                 molt_descriptor_t const* descriptors,
                                                 molt_growth_view_t growth,
                                                 raft::device_span<vertex_t const> majors,
                                                 raft::device_span<vertex_t const> minors,
                                                 raft::device_span<uint32_t const> rank,
                                                 raft::device_span<uint8_t> placed,
                                                 bool iceberg,
                                                 molt_overflow_view_t ov,
                                                 bool sector,
                                                 molt_unit_t window)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto i = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; i < majors.size();
       i += step) {
    auto const v      = static_cast<uint64_t>(majors[i]);
    auto const desc   = descriptors[v];
    auto const loc    = desc.locator;
    auto const root   = static_cast<uint64_t>(molt_root(loc));
    auto const levels = growth.levels_at(molt_height(loc), root);
    auto const degree = molt_degree_of(desc);
    auto const key    = minors[i];

    auto const h0   = molt_key_product<vertex_t>(key);
    // `root` is the growth row above one level, and level 0's block is slot 0
    // of that row. At one level there is no row and it is the block itself.
    auto const base0 = (levels > 1u)
                         ? static_cast<molt_unit_t>(growth.level_at(root, 0).base)
                         : molt_root(loc);
    auto const nb0 = molt_partition_range<vertex_t, edge_t>(loc, degree);

    auto h  = h0;
    auto ok = false;

    // The budget governs EVERY level, not just level 0. A key past it skips the
    // levels that exist and goes to the spill list even where a level would have
    // taken it, because the slot it would have taken is the one that lets a
    // reader conclude in one bucket: see molt_partition_admits.
    if (rank[i] < molt_partition_admits<vertex_t, edge_t>(growth, v, loc, degree, levels)) {
      ok = molt_claim_in_level<vertex_t, edge_t>(
        pool, base0, nb0, h, key, window, iceberg, ov, sector);

      for (uint32_t l = 1; (l < levels) && !ok; ++l) {
        auto const lvl = growth.level_at(root, l);
        h              = molt_next_level_product(h);
        ok = molt_claim_in_level<vertex_t, edge_t>(
          pool, lvl.base, lvl.buckets, h, key, window, iceberg, ov, sector);

        // The key came to rest above level 0, so its level-0 home bucket records
        // which level. LEVEL 0's HOME, not the bucket the key gave up on: the
        // reader only ever knows the home, and the two differ whenever the key
        // cascaded within level 0 before spilling.
        if (ok) {
          molt_overflow_mark(
            ov, molt_overflow_home_index<vertex_t, edge_t>(base0, nb0, h0), l);
        }
      }
    }

    placed[i] = ok ? uint8_t{1} : uint8_t{0};
  }
}

/**
 * @brief Pad a new level's blocks, one warp per block.
 *
 * Must complete before the level is published: molt_claim_in_level finds a free
 * slot by finding the pad in it, and a reader that reached an unpadded block would
 * scan uninitialised memory. @p owner maps a block of the flat work list to the
 * source that owns it, so a vertex whose new level is thousands of blocks is
 * spread over thousands of warps rather than one.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_partition_pad_kernel(molt_pool_view_t<vertex_t, edge_t> pool,
                                                 raft::device_span<uint32_t const> owner,
                                                 raft::device_span<uint32_t const> block_offsets,
                                                 raft::device_span<molt_unit_t const> level_base)
{
  using geometry       = molt_geometry_t<vertex_t, edge_t>;
  auto constexpr cls   = geometry::multi_leaf_class;
  auto constexpr slots = static_cast<uint32_t>(geometry::class_slots(cls));
  auto constexpr units = static_cast<molt_unit_t>(geometry::class_units(cls));

  auto const tid  = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane = static_cast<uint32_t>(tid % raft::warp_size());
  auto const step = static_cast<size_t>(gridDim.x) * (blockDim.x / raft::warp_size());

  for (auto idx = tid / raft::warp_size(); idx < owner.size(); idx += step) {
    auto const s    = owner[idx];
    auto const rank = static_cast<molt_unit_t>(idx - block_offsets[s]);
    auto* keys      = pool.leaf_keys(cls, level_base[s] + units * rank);

    for (auto slot = lane; slot < slots; slot += raft::warp_size()) {
      keys[slot] = molt_slot_dead<vertex_t>;
    }
  }
}

/**
 * @brief Publish a new level: write its growth row, then bump the level count.
 *
 * ORDER MATTERS HERE. The blocks are padded before this runs, and the row is
 * written before the descriptor's level count, because the level count is what
 * makes a reader look at the row at all. Reversing either lets a reader follow a
 * row that names uninitialised blocks.
 *
 * A VERTEX GROWING ITS SECOND LEVEL WRITES SLOT 0 HERE, and this is the only
 * place level 0's range is ever frozen. It must run before the degrees move,
 * because the range to freeze is the one the build derived from the degree the
 * build saw. The keys this batch put into level 0 are inside that same range by
 * construction — molt_partition_admits is what guarantees it — so the freeze is
 * exact rather than a rounding of what just happened.
 *
 * @p new_row is the row this source was given, and it means one of two things:
 * the vertex's FIRST row when it had none, or a CONTINUATION when the level being
 * added is the first of a new group. The two cannot coincide — a vertex getting
 * its first row is adding level 1, which is inside the first group — so one index
 * per source is enough.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_partition_publish_kernel(
  molt_descriptor_t* descriptors,
  molt_level_t* growth_rows,
  uint32_t stride,
  uint8_t* deep,
  raft::device_span<vertex_t const> sources,
  raft::device_span<uint32_t const> new_row,
  raft::device_span<molt_unit_t const> level_base,
  raft::device_span<molt_unit_t const> level_buckets)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto s = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; s < sources.size();
       s += step) {
    auto const v   = static_cast<uint64_t>(sources[s]);
    auto& desc     = descriptors[v];
    auto const loc = desc.locator;
    // The reader must see the SAME store, so a vertex already in the elsewhere
    // range reads its current count out of deep rather than from the sentinel.
    auto const levels =
      molt_growth_view_t{growth_rows, stride, deep}.levels_at(
        molt_height(loc), static_cast<uint64_t>(molt_root(loc)));

    // THE HEAD ROW, which this spill creates when the vertex had one level and
    // otherwise already names through `root`. It is what goes back into the
    // locator at the end, so the walk below keeps its own cursor.
    auto const head = (levels == 1u) ? static_cast<uint64_t>(new_row[s])
                                     : static_cast<uint64_t>(molt_root(loc));
    auto row        = head;
    if (levels == 1u) {
      // FROM THE DESCRIPTOR, NOT FROM THE DEGREE. The count the build chose is
      // in lane 1 and never moves; recomputing `ceil(degree / load)` here was
      // right only on the first spill, because by the second the degree has
      // already grown and the row would then disagree with the addresses every
      // reader computes from lane 1. See molt_partition_range.
      growth_rows[row * stride] =
        molt_level_t{static_cast<uint32_t>(molt_root(loc)),
                     static_cast<uint32_t>(molt_partition_range<vertex_t, edge_t>(
                       loc, molt_degree_of(desc)))};
    }

    // Walk to the group holding level `levels`, hanging a continuation off the
    // last row if that level starts one.
    auto slot = levels;
    if (molt_row_levels == 1u && levels == 1u) {
      // molt_row_slots == 2: the head row (new_row[s]) names only level 0, so
      // level 1 opens a SECOND, also-newly-allocated row at new_row[s] + 1. The
      // general walk below assumes the head has room for level 1 (row_levels >= 2)
      // and links the single new row as new_row[s]; here the head itself is new, so
      // the continuation target is new_row[s] + 1 instead. A continuation stores
      // `1 + row`, hence the extra + 1u on top of the row index.
      auto const cont = static_cast<uint64_t>(new_row[s]) + 1u;
      growth_rows[row * stride + molt_row_levels].base = static_cast<uint32_t>(cont + 1u);
      row                                              = cont;
      slot                                             = 0;
    } else {
      while (slot >= molt_row_levels) {
        if (slot == molt_row_levels) {
          growth_rows[row * stride + molt_row_levels].base = new_row[s] + 1u;
          row                                              = new_row[s];
          slot                                             = 0;
          break;
        }
        row = static_cast<uint64_t>(growth_rows[row * stride + molt_row_levels].base) - 1u;
        slot -= molt_row_levels;
      }
    }
    growth_rows[row * stride + slot] = molt_level_t{static_cast<uint32_t>(level_base[s]),
                                                    static_cast<uint32_t>(level_buckets[s])};

    // THE COUNT, AND WHERE IT IS WRITTEN. A count the height field can carry goes
    // straight into it; one past molt_max_inline_levels goes to the side store and
    // the field carries the sentinel instead. The store is written BEFORE the
    // descriptor, for the same reason the row is: the sentinel is what sends a
    // reader to the byte, so a reader that sees the sentinel must already be able
    // to read the count. `deep` is non-null exactly when the graph allows deep
    // levels, and `head` keys it — the head row, which the locator below publishes
    // as `root` for any multi-level vertex.
    auto const new_levels = levels + 1u;
    uint32_t code;
    if (deep != nullptr && new_levels > molt_max_inline_levels) {
      deep[head] = static_cast<uint8_t>(new_levels);
      code       = molt_levels_elsewhere;
    } else {
      code = new_levels;
    }

    __threadfence();
      // nb0 CARRIED THROUGH. A repack that drops it resets level 0's bucket
      // count to zero and every partitioned address is then recomputed from a
      // degree that has moved; see molt_partition_range.
    // `root` STOPS BEING A UNIT HERE for a vertex crossing from one level to
    // two: it becomes the row, and level 0's block lives on in slot 0 of it.
    desc.locator = molt_pack_locator(static_cast<molt_unit_t>(head),
                                     molt_partitioned_height_for(code),
                                     molt_size_class(loc),
                                     molt_nb0_of(loc));
  }
}

/**
 * @brief Place the keys that did not fit into the new level. One thread per key.
 *
 * The window is the whole run, which makes this a proof rather than an attempt, by
 * the same counting argument the build uses: the level was sized from the exact
 * demand, so it holds strictly more slots than the keys about to enter it, and a
 * full lap must find one of them.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_partition_spill_kernel(molt_pool_view_t<vertex_t, edge_t> pool,
                                                   molt_descriptor_t const* descriptors,
                                                   molt_growth_view_t growth,
                                                   raft::device_span<vertex_t const> majors,
                                                   raft::device_span<vertex_t const> minors,
                                                   uint32_t* escaped,
                                                   bool iceberg,
                                                   bool sector,
                                                   molt_overflow_view_t ov)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto i = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; i < majors.size();
       i += step) {
    auto const v      = static_cast<uint64_t>(majors[i]);
    auto const row    = static_cast<uint64_t>(molt_root(descriptors[v].locator));
    auto const levels = growth.levels_at(molt_height(descriptors[v].locator), row);
    auto const lvl    = growth.level_at(row, levels - 1u);
    auto const key = minors[i];

    // The level's own product, reached the same way a reader reaches it.
    auto const h0 = molt_key_product<vertex_t>(key);
    auto h        = h0;
    for (uint32_t l = 1; l < levels; ++l) {
      h = molt_next_level_product(h);
    }

    // The only claim site with an UNBOUNDED window, and it was the most
    // expensive phase of insert for it — see molt_level_slack. The window cannot
    // shrink while a level is sized from exact demand, because then no bound
    // guarantees a fit. What @p iceberg does here is make the FIRST step of that
    // walk an independent bucket rather than the neighbour of a bucket that was
    // full, so the walk usually ends at step two and the window stays a proof
    // rather than a cost.
    if (!molt_claim_in_level<vertex_t, edge_t>(
          pool, lvl.base, lvl.buckets, h, key, lvl.buckets + 1, iceberg, ov, sector)) {
      atomicAdd(escaped, 1u);
    } else {
      auto const desc = descriptors[v];
      molt_overflow_mark(ov,
                         molt_overflow_home_index<vertex_t, edge_t>(
                           molt_root(desc.locator),
                           molt_partition_range<vertex_t, edge_t>(desc.locator,
                                                                 molt_degree_of(desc)),
                           h0),
                         levels - 1u);
    }
  }
}

/// Every key of a partitioned source is applied — either into a level that was
/// already there or into the one just created — so the degree rises by the run
/// length and needs no per-key bookkeeping.
template <typename vertex_t, typename edge_t>
__global__ static void molt_partition_degree_kernel(molt_descriptor_t* descriptors,
                                                    raft::device_span<vertex_t const> sources,
                                                    raft::device_span<edge_t const> counts)
{
  auto const step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (auto s = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x; s < sources.size();
       s += step) {
    molt_add_degree(descriptors[sources[s]], static_cast<uint64_t>(counts[s]));
  }
}

/**
 * @brief Apply a batch to the partitioned vertices of @p graph. Edges applied.
 *
 * @p majors must be sorted, free of duplicates, and hold only vertices whose
 * height carries the partitioned marker; @p minors is the matching key per edge.
 * Duplicates against keys the graph ALREADY holds must also have been removed
 * before this is called — a second copy of a key would make scan double-emit and
 * delete remove only one of them, and this cannot detect it, since a hash table
 * has room for both.
 */
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
edge_t molt_insert_partitioned(raft::handle_t const& handle,
                               molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>& graph,
                               raft::device_span<vertex_t const> majors,
                               raft::device_span<vertex_t const> minors)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto const n = majors.size();
  if (n == 0) { return edge_t{0}; }

  auto const stream  = handle.get_stream();
  auto const policy  = handle.get_thrust_policy();
  auto const iceberg = graph.has_iceberg();
  auto const sector  = graph.has_sector();

  // molt_level_window, or a whole lap when --cyclic is on: see
  // molt_graph_t::has_cyclic for what that trades. The lap bound is expressed as
  // a window larger than any level, and molt_walk_steps clamps it to the level's
  // own lap, so one value is right for every level.
  auto const window =
    graph.has_cyclic() ? std::numeric_limits<molt_unit_t>::max() : molt_level_window;
  auto const n_verts = graph.descriptors().size();
  auto& pool         = graph.pool();

  // The overflow words, sized to the buckets that exist. Called again after the
  // pool grows, because a new level's buckets need words before anything is
  // placed in them. Growing by resize rather than reallocate-and-refill is what
  // keeps this out of the "rebuild" category: the existing words are copied
  // forward untouched and nothing is re-derived from the keys.
  auto const size_overflow = [&]() {
    if (!graph.has_directory()) { return; }
    using geometry        = molt_geometry_t<vertex_t, edge_t>;
    auto constexpr stride = static_cast<size_t>(geometry::class_units(geometry::multi_leaf_class));
    auto const want =
      static_cast<size_t>(pool.layout().units[geometry::multi_leaf_class]) / stride + 1;
    auto& w = graph.overflow_words();
    if (w.size() >= want) { return; }
    auto const was = w.size();
    w.resize(want, stream);
    thrust::fill(policy, w.begin() + was, w.end(), molt_overflow_word_t{0});
  };
  size_overflow();

  molt_insert_trace_t ptrace{};
  ptrace.start(handle);

  // 1. Try the levels that already exist. Most of a small batch ends here: a
  //    vertex may fill its levels up to `load` keys per bucket it owns, and one
  //    that has only level 0 only up to the top of its degree step
  //    (molt_partition_admits), which is what keeps its range derivable and its
  //    row unallocated.
  //
  //    `rank` is the key's index within its own vertex's run, and majors is sorted,
  //    so a scan by key gives it in one pass with no search.
  rmm::device_uvector<uint32_t> rank(n, stream);
  thrust::exclusive_scan_by_key(policy,
                                majors.begin(),
                                majors.end(),
                                thrust::make_constant_iterator(uint32_t{1}),
                                rank.begin());
  ptrace.mark(handle, "p-rank");

  rmm::device_uvector<uint8_t> placed(n, stream);
  {
    auto const grid = raft::grid_1d_thread_t(
      n, molt_insert_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_partition_try_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        pool.view(),
        graph.descriptors().data(),
        graph.growth_view(),
        majors,
        minors,
        raft::device_span<uint32_t const>(rank.data(), rank.size()),
        raft::device_span<uint8_t>(placed.data(), placed.size()),
        iceberg,
        graph.overflow_view(),
        sector,
        window);
  }
  ptrace.mark(handle, "p-try");

  // 2. Compact what did not fit. Order is preserved, so the spill list is still
  //    sorted by vertex and reduce_by_key still gives per-vertex demand.
  rmm::device_uvector<vertex_t> spill_major(n, stream);
  rmm::device_uvector<vertex_t> spill_minor(n, stream);
  auto const spill_end = thrust::copy_if(
    policy,
    thrust::make_zip_iterator(majors.begin(), minors.begin()),
    thrust::make_zip_iterator(majors.end(), minors.end()),
    placed.begin(),
    thrust::make_zip_iterator(spill_major.begin(), spill_minor.begin()),
    [] __device__(uint8_t p) { return p == uint8_t{0}; });
  auto const n_spill = static_cast<size_t>(
    thrust::distance(thrust::make_zip_iterator(spill_major.begin(), spill_minor.begin()),
                     spill_end));
  ptrace.mark(handle, "p-compact");

  auto const applied = static_cast<edge_t>(n);

  // 3. Every vertex this batch touches, and how many keys it took.
  rmm::device_uvector<vertex_t> touched(n, stream);
  rmm::device_uvector<edge_t> took(n, stream);
  size_t n_touched = 0;
  {
    auto const end = thrust::reduce_by_key(policy,
                                           majors.begin(),
                                           majors.end(),
                                           thrust::make_constant_iterator(edge_t{1}),
                                           touched.begin(),
                                           took.begin());
    n_touched      = static_cast<size_t>(thrust::distance(touched.begin(), end.first));
  }
  ptrace.mark(handle, "p-touched");

  // 4. Degrees, LAST, because the publish step freezes a range that the build
  //    derived from the degree the build saw.
  auto const bump_degrees = [&]() {
    auto const grid = raft::grid_1d_thread_t(
      n_touched, molt_insert_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_partition_degree_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        graph.descriptors().data(),
        raft::device_span<vertex_t const>(touched.data(), n_touched),
        raft::device_span<edge_t const>(took.data(), n_touched));
  };

  if (n_spill == 0) {
    bump_degrees();
    ptrace.mark(handle, "p-degree");

    return applied;
  }

  // 5. Per-vertex demand, which is what the new level is sized from. Exact, not a
  //    ratio: the batch is known up front, which the open-addressing literature's
  //    model does not allow and which is worth exploiting.
  rmm::device_uvector<vertex_t> sources(n_spill, stream);
  rmm::device_uvector<edge_t> demand(n_spill, stream);
  size_t n_src = 0;
  {
    auto const end = thrust::reduce_by_key(policy,
                                           spill_major.begin(),
                                           spill_major.begin() + n_spill,
                                           thrust::make_constant_iterator(edge_t{1}),
                                           sources.begin(),
                                           demand.begin());
    n_src          = static_cast<size_t>(thrust::distance(sources.begin(), end.first));
    sources.resize(n_src, stream);
    demand.resize(n_src, stream);
  }
  ptrace.mark(handle, "p-demand");

  // 6. The new level's geometry, and the ceiling check. molt_max_levels is a real
  //    bound rather than a hope because molt_level_buckets doubles capacity per
  //    level, so reaching the twelfth takes 2048x the vertex's degree.
  rmm::device_uvector<molt_unit_t> level_buckets(n_src, stream);
  rmm::device_uvector<uint32_t> level_blocks(n_src, stream);
  uint32_t deepest = 0;
  {
    auto const* desc  = graph.descriptors().data();
    auto const growth = graph.growth_view();
    auto const* src   = sources.data();
    auto const* dem   = demand.data();

    thrust::transform(policy,
                      thrust::make_counting_iterator(size_t{0}),
                      thrust::make_counting_iterator(n_src),
                      level_buckets.begin(),
                      [desc, growth, src, dem, iceberg] __device__(size_t s) -> molt_unit_t {
                        auto const v   = static_cast<uint64_t>(src[s]);
                        auto const row = static_cast<uint64_t>(molt_root(desc[v].locator));
                        auto const levels =
                          growth.levels_at(molt_height(desc[v].locator), row);
                        // Level 1 doubles against nothing; see molt_level_buckets.
                        auto const prev = (levels == 1u)
                                            ? molt_unit_t{0}
                                            : growth.level_at(row, levels - 1u).buckets;
                        return molt_level_buckets<vertex_t, edge_t>(
                          static_cast<uint64_t>(dem[s]), prev, iceberg);
                      });

    thrust::transform(policy,
                      level_buckets.begin(),
                      level_buckets.end(),
                      level_blocks.begin(),
                      [] __device__(molt_unit_t nb) { return static_cast<uint32_t>(nb); });

    deepest = thrust::transform_reduce(policy,
                                       sources.begin(),
                                       sources.end(),
                                       molt_partition_level_t<vertex_t>{desc, growth},
                                       uint32_t{0},
                                       thrust::maximum<uint32_t>{});
    // Two caps, one picked at runtime. Without deep levels the height field is the
    // only record of the count, so the bound is the eleven codes it carries. With
    // deep levels the count moves to the side store and the bound becomes
    // molt_max_levels, which molt_level_buckets makes a real ceiling rather than a
    // hope: it doubles capacity per level, so the sixteenth takes 2^15x the degree.
    if (graph.allow_deep_levels()) {
      CUGRAPH_EXPECTS(deepest + 1 <= molt_max_levels,
                      "MOLT insert: a partitioned vertex would need more than "
                      "molt_max_levels levels, the ceiling the overflow word can express.");
    } else {
      CUGRAPH_EXPECTS(deepest + 1 <= molt_level_codes,
                      "MOLT insert: a partitioned vertex would need more levels than the "
                      "height field can encode; set allow_deep_levels to raise the cap.");
    }
  }
  ptrace.mark(handle, "p-geometry");

  // 7. Reserve the blocks from the same bump allocator every other size-class-2
  //    allocation comes from, and hand each source its base.
  rmm::device_uvector<uint32_t> block_offsets(n_src, stream);
  thrust::exclusive_scan(
    policy, level_blocks.begin(), level_blocks.end(), block_offsets.begin());
  auto const n_blocks = static_cast<uint64_t>(
    thrust::reduce(policy, level_blocks.begin(), level_blocks.end(), uint32_t{0}));

  auto constexpr cls   = static_cast<uint32_t>(geometry::multi_leaf_class);
  auto constexpr units = static_cast<molt_unit_t>(geometry::class_units(cls));

  // A RECLAIMED RANGE BEFORE A FRESH ONE, which is the whole reason the reclaim
  // has anything to give back to. A retired range is a run of this same class,
  // so it is already the shape this reservation wants, and taking it is what
  // stops the high-water mark from ratcheting up once per insert/delete cycle.
  // Nothing else changes: the base is sliced per source below either way.
  molt_unit_t base = 0;
  if (!pool.take_retired(cls, static_cast<molt_unit_t>(n_blocks * units), &base)) {
    pool.publish_bump(handle);
    pool.ensure_units(handle, cls, static_cast<molt_unit_t>(n_blocks * units));
    pool.publish_bump(handle);
    base = static_cast<molt_unit_t>(pool.host_bump(cls));
    molt_advance_bump_kernel<<<1, 1, 0, stream>>>(pool.bump().data(), cls, n_blocks * units);
  }

  // molt_level_t stores a unit index in 32 bits, which is the whole pool at
  // (v32,e32) and 128 GiB of it at (v64,e64). Checking the top of this allocation
  // covers every base the row is about to hold, level 0's included: the bump only
  // moves up, so no existing root can be above it.
  CUGRAPH_EXPECTS(base + n_blocks * units <= std::numeric_limits<uint32_t>::max(),
                  "MOLT insert: the pool has grown past the unit index a growth row can "
                  "store, so a new level could not be addressed.");

  rmm::device_uvector<molt_unit_t> level_base(n_src, stream);
  thrust::transform(policy,
                    block_offsets.begin(),
                    block_offsets.end(),
                    level_base.begin(),
                    [base, units] __device__(uint32_t o) {
                      return base + units * static_cast<molt_unit_t>(o);
                    });
  ptrace.mark(handle, "p-reserve");

  // 8. Pad every new block. Flat work list, one warp per block, so a hub's new
  //    level does not serialise onto one warp.
  {
    rmm::device_uvector<uint32_t> owner(n_blocks, stream);
    thrust::upper_bound(policy,
                        block_offsets.begin(),
                        block_offsets.end(),
                        thrust::make_counting_iterator(uint32_t{0}),
                        thrust::make_counting_iterator(static_cast<uint32_t>(n_blocks)),
                        owner.begin());
    thrust::transform(policy, owner.begin(), owner.end(), owner.begin(), [] __device__(uint32_t u) {
      return u - 1u;
    });

    auto const grid = raft::grid_1d_warp_t(
      n_blocks, molt_insert_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_partition_pad_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        pool.view(),
        raft::device_span<uint32_t const>(owner.data(), owner.size()),
        raft::device_span<uint32_t const>(block_offsets.data(), block_offsets.size()),
        raft::device_span<molt_unit_t const>(level_base.data(), level_base.size()));
  }
  ptrace.mark(handle, "p-pad");

  // 9. Give each source the row it needs. A source needs one in exactly two
  //    cases, and they cannot both apply: it has no row yet, meaning it is adding
  //    level 1, or the level it is adding starts a new group and so needs a
  //    continuation. Everything else writes into a row that already exists.
  //
  //    A row is created NOWHERE ELSE, which is what makes "a row exists iff
  //    levels > 1" hold — the equivalence every read of a single-level vertex
  //    relies on to skip the growth arrays entirely. Both arrays appear here
  //    rather than on first mutation, so a batch that only fills level 0
  //    allocates nothing at all.
  rmm::device_uvector<uint32_t> new_row(n_src, stream);
  {
    auto const* desc      = graph.descriptors().data();
    auto const growth     = graph.growth_view();
    auto const n_existing = static_cast<uint32_t>(graph.growth_rows().size() / molt_row_slots);

    rmm::device_uvector<uint32_t> need(n_src, stream);
    thrust::transform(policy,
                      sources.begin(),
                      sources.end(),
                      need.begin(),
                      [desc, growth] __device__(vertex_t v) -> uint32_t {
                        // A row exists exactly when the vertex has more than one
                        // level, which is the equivalence that let the index
                        // array go. One level means this spill creates the row.
                        auto const levels = growth.levels_at(
                          molt_height(desc[v].locator),
                          static_cast<uint64_t>(molt_root(desc[v].locator)));
                        if (levels == 1u) {
                          // molt_row_slots == 2 (row_levels == 1): the head row
                          // names only level 0, so the first spill must ALSO
                          // allocate the continuation row that holds level 1. For
                          // row_levels >= 2 the head still has room for level 1 and
                          // one row is enough.
                          if (molt_row_levels == 1u) { return 2u; }
                          return 1u;
                        }
                        return (levels % molt_row_levels == 0u) ? 1u : 0u;
                      });
    auto const n_new =
      static_cast<uint32_t>(thrust::reduce(policy, need.begin(), need.end(), uint32_t{0}));

    if (n_new > 0) {
      thrust::exclusive_scan(policy, need.begin(), need.end(), new_row.begin());

      auto const was = graph.growth_rows().size();
      graph.growth_rows().resize(was + static_cast<size_t>(n_new) * molt_row_slots, stream);
      thrust::fill(
        policy, graph.growth_rows().begin() + was, graph.growth_rows().end(), molt_level_t{});

      // The row index only becomes reachable when publish writes it into the
      // locator, which happens after the row itself is written.
      auto* row = new_row.data();
      thrust::for_each(policy,
                       thrust::make_counting_iterator(size_t{0}),
                       thrust::make_counting_iterator(n_src),
                       [row, n_existing] __device__(size_t s) { row[s] += n_existing; });
    }
  }
  ptrace.mark(handle, "p-rows");

  // 9b. Grow the level-count side store to cover every row that now exists, before
  //     publish can write a sentinel into one. Keyed by growth row, it must be at
  //     least as large as the row array; resize keeps the counts already stored and
  //     the fill zeroes only the new tail. A graph that does not allow deep levels
  //     never enters here, so the store stays empty and publish is handed nullptr.
  //     See molt_growth_view_t::deep.
  if (graph.allow_deep_levels()) {
    auto const n_rows = graph.growth_rows().size() / molt_row_slots;
    auto const have   = graph.deep_levels().size();
    if (have < n_rows) {
      graph.deep_levels().resize(n_rows, stream);
      thrust::fill(
        policy, graph.deep_levels().begin() + have, graph.deep_levels().end(), uint8_t{0});
    }
  }

  // 10. Publish the level and the level count, then place. Publishing first is what
  //     lets the spill kernel find its own level the same way a reader will.
  {
    auto const grid = raft::grid_1d_thread_t(
      n_src, molt_insert_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_partition_publish_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        graph.descriptors().data(),
        graph.growth_rows().data(),
        molt_row_slots,
        graph.deep_levels().size() == 0 ? nullptr : graph.deep_levels().data(),
        raft::device_span<vertex_t const>(sources.data(), sources.size()),
        raft::device_span<uint32_t const>(new_row.data(), new_row.size()),
        raft::device_span<molt_unit_t const>(level_base.data(), level_base.size()),
        raft::device_span<molt_unit_t const>(level_buckets.data(), level_buckets.size()));
  }
  size_overflow();
  ptrace.mark(handle, "p-publish");

  {
    rmm::device_scalar<uint32_t> escaped(0, stream);
    auto const grid = raft::grid_1d_thread_t(
      n_spill, molt_insert_block_size, handle.get_device_properties().maxGridSize[0]);
    molt_partition_spill_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, stream>>>(
        pool.view(),
        graph.descriptors().data(),
        graph.growth_view(),
        raft::device_span<vertex_t const>(spill_major.data(), n_spill),
        raft::device_span<vertex_t const>(spill_minor.data(), n_spill),
        escaped.data(),
        iceberg,
        sector,
        graph.overflow_view());
    CUGRAPH_EXPECTS(escaped.value(stream) == 0u,
                    "MOLT insert: a key did not fit the level sized for it, which means the "
                    "demand count and the level geometry disagree.");
  }

  ptrace.mark(handle, "p-spill");

  // After the harvest, because that is when the layout reflects the units the
  // new levels took. The words therefore lag the pool by one batch, which
  // molt_walk_stops is built to tolerate; see molt_overflow_view_t.
  pool.harvest_bump(handle);
  size_overflow();
  bump_degrees();
  ptrace.mark(handle, "p-degree");


  return applied;
}

}  // namespace detail
}  // namespace cugraph
