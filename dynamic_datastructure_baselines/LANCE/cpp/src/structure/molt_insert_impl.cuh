/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Host wrapper for MOLT insert. Sort and unique with thrust; the kernel in
 * molt_insert.cuh is the warp-cooperative rest (implementation_style 4, 5).
 */
#pragma once

#include "structure/detail/molt_insert.cuh"
#include "structure/detail/molt_insert_partition.cuh"
#include "structure/detail/molt_probe.cuh"
#include "structure/detail/structure_utils.cuh"

#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_graph_functions.hpp>
#include <cugraph/utilities/device_functors.cuh>
#include <cugraph/utilities/error.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/distance.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/partition.h>
#include <thrust/reduce.h>
#include <thrust/remove.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>
#include <thrust/tuple.h>
#include <thrust/unique.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace cugraph {

namespace detail {

// NOTE 2026-10-02: where each class's blocks start, and how wide one is, for
// every class at once.
//
// The placement transform below used to carry this as eight separate captures,
// p0/p1/p2, b0/b1/b2 and u0/u1, which is the ladder written out by hand inside
// a device lambda. One POD keeps the lambda a loop over num_size_classes.
// At namespace scope rather than inside the function because an extended
// device lambda must not capture a local class type.
struct molt_class_bases_t {
  uint32_t const* off[molt_num_size_classes]{};  // this source's rank inside its class
  molt_unit_t base[molt_num_size_classes]{};     // the class bump before this launch
  molt_unit_t units[molt_num_size_classes]{};    // units in one block of the class
};

}  // namespace detail

template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
edge_t molt_insert_edges(raft::handle_t const& handle,
                         molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu>& graph,
                         raft::device_span<vertex_t const> srcs,
                         raft::device_span<vertex_t const> dsts,
                         bool do_expensive_check,
                         bool unique_pairs,   // keep one copy of each (src, dst) in the batch
                         bool skip_present)   // do not apply an edge the graph already has
{
  static_assert(!multi_gpu, "MOLT insert is single-GPU.");

  using geometry = molt_geometry_t<vertex_t, edge_t>;

  CUGRAPH_EXPECTS(srcs.size() == dsts.size(),
                  "Invalid input argument: srcs.size() != dsts.size().");

  // Requirement 136 phase 2. A partitioned major cannot take the ordinary
  // first-free-slot path — that would put the key where no reader computes to
  // look — so the batch is SPLIT below and its partitioned suffix goes to
  // molt_insert_partitioned, which places by the same hash the reader uses.
  auto const partitioned = graph.has_partitioned();

  // Dedup against the graph is what @p skip_present asks for, and a partitioned
  // major needs it more than an ordinary one: a hash table has room for a second
  // copy of a key, so nothing downstream would notice one — scan would emit the
  // key twice and delete would remove only one. That is why the flag now
  // defaults to true. It is still a flag: a caller holding a batch it knows is
  // disjoint should not pay a lookup per key to rediscover that, and forcing the
  // pass on here also made the apply clock incomparable to Hornet, whose own
  // graph-level dedup is a separate opt-in preprocess step.
  auto const dedup = skip_present;

  auto const n_in = srcs.size();
  if (n_in == 0) { return edge_t{0}; }

  auto const n_verts = static_cast<vertex_t>(graph.descriptors().size());

  detail::molt_insert_trace_t trace{};
  trace.start(handle);

  // 1. majors / minors, then sort. Unique only if unique_pairs.
  rmm::device_uvector<vertex_t> majors(n_in, handle.get_stream());
  rmm::device_uvector<vertex_t> minors(n_in, handle.get_stream());
  if constexpr (store_transposed) {
    thrust::copy(handle.get_thrust_policy(), dsts.data(), dsts.data() + n_in, majors.begin());
    thrust::copy(handle.get_thrust_policy(), srcs.data(), srcs.data() + n_in, minors.begin());
  } else {
    thrust::copy(handle.get_thrust_policy(), srcs.data(), srcs.data() + n_in, majors.begin());
    thrust::copy(handle.get_thrust_policy(), dsts.data(), dsts.data() + n_in, minors.begin());
  }

  auto zip = thrust::make_zip_iterator(majors.begin(), minors.begin());
  thrust::sort(handle.get_thrust_policy(), zip, zip + static_cast<ptrdiff_t>(n_in));
  auto n_unique = n_in;
  if (unique_pairs) {
    auto const unique_end =
      thrust::unique(handle.get_thrust_policy(), zip, zip + static_cast<ptrdiff_t>(n_in));
    n_unique = static_cast<size_t>(thrust::distance(zip, unique_end));
    majors.resize(n_unique, handle.get_stream());
    minors.resize(n_unique, handle.get_stream());
  }

  trace.mark(handle, "sort");

  if (do_expensive_check) {
    auto const oob = thrust::count_if(
      handle.get_thrust_policy(),
      majors.begin(),
      majors.end(),
      detail::check_out_of_range_t<vertex_t>{vertex_t{0}, n_verts});
    CUGRAPH_EXPECTS(oob == 0, "Invalid input argument: a source vertex is out of range.");
  }

  // 2. run-length the sorted majors into the sources that actually received a
  // key plus where each run starts in minors. One warp per source (45j).
  //
  // Every pass here is O(batch). A |V|+1 offset array is the wrong shape for
  // insert: it makes a batch of k edges cost O(|V| log k), so the apply clock
  // reads the vertex count instead of the batch.
  rmm::device_uvector<vertex_t> sources(n_unique, handle.get_stream());
  rmm::device_uvector<edge_t> run_offsets(n_unique + 1, handle.get_stream());
  auto const run_end = thrust::reduce_by_key(handle.get_thrust_policy(),
                                             majors.begin(),
                                             majors.begin() + static_cast<ptrdiff_t>(n_unique),
                                             thrust::make_constant_iterator(edge_t{1}),
                                             sources.begin(),
                                             run_offsets.begin() + 1);
  auto n_src = static_cast<size_t>(thrust::distance(sources.begin(), run_end.first));
  sources.resize(n_src, handle.get_stream());
  run_offsets.resize(n_src + 1, handle.get_stream());
  run_offsets.set_element_to_zero_async(0, handle.get_stream());
  thrust::inclusive_scan(handle.get_thrust_policy(),
                         run_offsets.begin() + 1,
                         run_offsets.end(),
                         run_offsets.begin() + 1);

  trace.mark(handle, "run-length");

  if (n_src == 0) { return edge_t{0}; }

  if (dedup) {
    auto found = detail::molt_lookup_edges(
      handle,
      graph.view().device_view(),
      raft::device_span<vertex_t const>(majors.data(), majors.size()),
      raft::device_span<vertex_t const>(minors.data(), minors.size()));
    auto zip = thrust::make_zip_iterator(majors.begin(), minors.begin());
    auto const keep_end =
      thrust::remove_if(handle.get_thrust_policy(),
                        zip,
                        zip + static_cast<ptrdiff_t>(n_unique),
                        found.begin(),
                        [] __device__(uint8_t f) { return f != uint8_t{0}; });
    n_unique = static_cast<size_t>(thrust::distance(zip, keep_end));
    majors.resize(n_unique, handle.get_stream());
    minors.resize(n_unique, handle.get_stream());
    if (n_unique == 0) { return edge_t{0}; }
    auto const run_end = thrust::reduce_by_key(handle.get_thrust_policy(),
                                               majors.begin(),
                                               majors.begin() + static_cast<ptrdiff_t>(n_unique),
                                               thrust::make_constant_iterator(edge_t{1}),
                                               sources.begin(),
                                               run_offsets.begin() + 1);
    n_src = static_cast<size_t>(thrust::distance(sources.begin(), run_end.first));
    sources.resize(n_src, handle.get_stream());
    run_offsets.resize(n_src + 1, handle.get_stream());
    run_offsets.set_element_to_zero_async(0, handle.get_stream());
    thrust::inclusive_scan(handle.get_thrust_policy(),
                           run_offsets.begin() + 1,
                           run_offsets.end(),
                           run_offsets.begin() + 1);
    trace.mark(handle, "dedup");
  }

  // Split by write path, partitioned majors into the suffix, then apply that
  // suffix and let the rest of this function see only what is left. The run-length
  // has to be redone because the batch it described just got shorter.
  edge_t applied_part = 0;
  if (partitioned) {
    auto zip = thrust::make_zip_iterator(majors.begin(), minors.begin());
    auto const cut =
      thrust::stable_partition(handle.get_thrust_policy(),
                               zip,
                               zip + static_cast<ptrdiff_t>(n_unique),
                               detail::molt_indexed_major_t<vertex_t>{graph.descriptors().data()});
    auto const n_idx = static_cast<size_t>(thrust::distance(zip, cut));
    trace.mark(handle, "split");

    if (n_idx < n_unique) {
      applied_part = detail::molt_insert_partitioned(
        handle,
        graph,
        raft::device_span<vertex_t const>(majors.data() + n_idx, n_unique - n_idx),
        raft::device_span<vertex_t const>(minors.data() + n_idx, n_unique - n_idx));
    }
    trace.mark(handle, "partitioned");

    n_unique = n_idx;
    majors.resize(n_unique, handle.get_stream());
    minors.resize(n_unique, handle.get_stream());

    if (n_unique == 0) {
      graph.add_number_of_edges(applied_part);
      return applied_part;
    }

    auto const run_end = thrust::reduce_by_key(handle.get_thrust_policy(),
                                               majors.begin(),
                                               majors.begin() + static_cast<ptrdiff_t>(n_unique),
                                               thrust::make_constant_iterator(edge_t{1}),
                                               sources.begin(),
                                               run_offsets.begin() + 1);
    n_src = static_cast<size_t>(thrust::distance(sources.begin(), run_end.first));
    sources.resize(n_src, handle.get_stream());
    run_offsets.resize(n_src + 1, handle.get_stream());
    run_offsets.set_element_to_zero_async(0, handle.get_stream());
    thrust::inclusive_scan(handle.get_thrust_policy(),
                           run_offsets.begin() + 1,
                           run_offsets.end(),
                           run_offsets.begin() + 1);
  }

  auto& pool = graph.pool();
  pool.publish_bump(handle);

  rmm::device_uvector<detail::molt_apply_rec_t<vertex_t, edge_t>> recs(n_src,
                                                                      handle.get_stream());
  {
    auto const grid = raft::grid_1d_thread_t(
      n_src, detail::molt_insert_block_size, handle.get_device_properties().maxGridSize[0]);
    detail::molt_plan_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, handle.get_stream()>>>(
        pool.view(),
        graph.descriptors().data(),
        sources.data(),
        run_offsets.data(),
        minors.data(),
        recs.data(),
        static_cast<uint32_t>(n_src),
        graph.inline_low_degree(),
        // NOTE 2026-10-02: added. Only molt_class_for reads it, and only to
        // decide whether the 16 B class is on offer; see molt_min_leaf_class.
        graph.has_partitioned());
  }

  // Reservation, one stream per size class. A vertex that ends at height 1 takes
  // its leaf from the smallest class its degree fits, exactly as build would for
  // the same degree (item 34); everything else — overflow leaves, index nodes,
  // and any body leaf that became a tree child — is the largest class, because a
  // vertex above height 1 is one class throughout (item 33). Reserving 128 B for
  // all of it, which is what this did, wasted 56% of a class-1 root leaf and 75%
  // of a class-0 one on every insert that promoted or created a vertex.
  rmm::device_uvector<uint32_t> n_units(n_src, handle.get_stream());
  // NOTE 2026-10-02: one more initializer under MOLT_16B_LEAF, for the same
  // reason as molt_pool_t's chunk_bases_: device_uvector has no default
  // constructor, so the array has to name every element.
  // ORIGINAL: three initializers.
  rmm::device_uvector<uint32_t> off_c[molt_num_size_classes]{
    rmm::device_uvector<uint32_t>(n_src, handle.get_stream()),
    rmm::device_uvector<uint32_t>(n_src, handle.get_stream()),
#ifdef MOLT_16B_LEAF
    rmm::device_uvector<uint32_t>(n_src, handle.get_stream()),
#endif
    rmm::device_uvector<uint32_t>(n_src, handle.get_stream())};
  rmm::device_uvector<uint32_t> root_off(n_src, handle.get_stream());
  molt_unit_t base_c[molt_num_size_classes]{};
  uint64_t total_c[molt_num_size_classes]{};

  // The small classes first: one block each, and nothing else lives there.
  for (uint32_t c = 0; c + 1 < molt_num_size_classes; ++c) {
    thrust::transform(handle.get_thrust_policy(),
                      recs.begin(),
                      recs.end(),
                      n_units.begin(),
                      [c] __device__(
                        detail::molt_apply_rec_t<vertex_t, edge_t> const& r) -> uint32_t {
                        return detail::molt_takes_small_leaf(r, c) ? 1u : 0u;
                      });
    thrust::exclusive_scan(
      handle.get_thrust_policy(), n_units.begin(), n_units.end(), off_c[c].begin());
    total_c[c] = static_cast<uint64_t>(thrust::reduce(
      handle.get_thrust_policy(), n_units.begin(), n_units.end(), uint32_t{0}));
    auto const need = total_c[c] * static_cast<uint64_t>(geometry::class_units(c));
    pool.ensure_units(handle, c, static_cast<molt_unit_t>(need));
  }

  // Then the largest class: leaves this vertex does not take from a small class,
  // followed by its index nodes.
  auto const cls2 = static_cast<uint32_t>(molt_num_size_classes - 1);
    thrust::transform(
    handle.get_thrust_policy(),
    recs.begin(),
    recs.end(),
    n_units.begin(),
    // NOTE 2026-10-02: a loop over every small class rather than classes 0 and
    // 1 written out. `cls2` is already the top class by name, so this is the
    // last place in the reservation that counted the ladder.
    // ORIGINAL: (molt_takes_small_leaf(r, 0u) || molt_takes_small_leaf(r, 1u))
    [cls2] __device__(detail::molt_apply_rec_t<vertex_t, edge_t> const& r) -> uint32_t {
      for (uint32_t c = 0; c < cls2; ++c) {
        if (detail::molt_takes_small_leaf(r, c)) { return 0u; }
      }
      return r.n_leaves;
    });
  thrust::exclusive_scan(
    handle.get_thrust_policy(), n_units.begin(), n_units.end(), off_c[cls2].begin());
  auto const total_leaves2 = static_cast<uint64_t>(
    thrust::reduce(handle.get_thrust_policy(), n_units.begin(), n_units.end(), uint32_t{0}));
  thrust::transform(handle.get_thrust_policy(),
                    recs.begin(),
                    recs.end(),
                    n_units.begin(),
                    [] __device__(detail::molt_apply_rec_t<vertex_t, edge_t> const& r) {
                      return r.n_roots;
                    });
  thrust::exclusive_scan(
    handle.get_thrust_policy(), n_units.begin(), n_units.end(), root_off.begin());
  auto const total_roots = static_cast<uint64_t>(
    thrust::reduce(handle.get_thrust_policy(), n_units.begin(), n_units.end(), uint32_t{0}));
  total_c[cls2] = total_leaves2 + total_roots;
  pool.ensure_units(
    handle,
    cls2,
    static_cast<molt_unit_t>(total_c[cls2] * static_cast<uint64_t>(geometry::class_units(cls2))));

  pool.publish_bump(handle);
  for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
    base_c[c] = static_cast<molt_unit_t>(pool.host_bump(c));
  }

  rmm::device_uvector<molt_unit_t> leaf0(n_src, handle.get_stream());
  rmm::device_uvector<molt_unit_t> root0(n_src, handle.get_stream());
  auto const stride = static_cast<molt_unit_t>(geometry::class_units(cls2));
  {
    // NOTE 2026-10-02: one POD and one loop, where this was eight captures and
    // two hand-written class tests. Same arithmetic per class as before:
    // base + one block's units * this source's rank in the class.
    // ORIGINAL: u0/u1, b0/b1/b2, p0/p1/p2, and
    //   if (molt_takes_small_leaf(r, 0u)) return b0 + u0 * p0[s];
    //   if (molt_takes_small_leaf(r, 1u)) return b1 + u1 * p1[s];
    //   return b2 + stride * p2[s];
    detail::molt_class_bases_t cb{};
    for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
      cb.off[c]   = off_c[c].data();
      cb.base[c]  = base_c[c];
      cb.units[c] = static_cast<molt_unit_t>(geometry::class_units(c));
    }
    auto const b2     = base_c[cls2];
    auto const* r_ptr = recs.data();
    thrust::transform(handle.get_thrust_policy(),
                      thrust::make_counting_iterator(uint32_t{0}),
                      thrust::make_counting_iterator(static_cast<uint32_t>(n_src)),
                      leaf0.begin(),
                      [cb, cls2, stride, r_ptr] __device__(uint32_t s) -> molt_unit_t {
                        auto const& r = r_ptr[s];
                        for (uint32_t c = 0; c < cls2; ++c) {
                          if (detail::molt_takes_small_leaf(r, c)) {
                            return cb.base[c] +
                                   cb.units[c] * static_cast<molt_unit_t>(cb.off[c][s]);
                          }
                        }
                        return cb.base[cls2] +
                               stride * static_cast<molt_unit_t>(cb.off[cls2][s]);
                      });
    thrust::transform(handle.get_thrust_policy(),
                      root_off.begin(),
                      root_off.end(),
                      root0.begin(),
                      [b2, stride, total_leaves2] __device__(uint32_t o) {
                        return b2 + stride * static_cast<molt_unit_t>(total_leaves2 + o);
                      });
  }

  for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
    auto const units = total_c[c] * static_cast<uint64_t>(geometry::class_units(c));
    if (units > 0) {
      detail::molt_advance_bump_kernel<<<1, 1, 0, handle.get_stream()>>>(
        pool.bump().data(), c, units);
    }
  }

  trace.mark(handle, "plan");

  {
    auto const grid = raft::grid_1d_thread_t(
      n_unique, detail::molt_insert_block_size, handle.get_device_properties().maxGridSize[0]);
    detail::molt_place_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, handle.get_stream()>>>(
        pool.view(),
        run_offsets.data(),
        minors.data(),
        recs.data(),
        leaf0.data(),
        static_cast<uint32_t>(n_src),
        n_unique);
  }
  trace.mark(handle, "place");

  {
    auto const grid = raft::grid_1d_thread_t(
      n_src, detail::molt_insert_block_size, handle.get_device_properties().maxGridSize[0]);
    detail::molt_publish_kernel<vertex_t, edge_t>
      <<<grid.num_blocks, grid.block_size, 0, handle.get_stream()>>>(
        pool.view(),
        graph.descriptors().data(),
        sources.data(),
        run_offsets.data(),
        minors.data(),
        recs.data(),
        leaf0.data(),
        root0.data(),
        static_cast<uint32_t>(n_src));
  }
  pool.harvest_bump(handle);
  trace.mark(handle, "publish");

  auto const n_applied = static_cast<edge_t>(n_unique) + applied_part;

  graph.add_number_of_edges(n_applied);

  if (do_expensive_check) {
    auto const degree_sum = thrust::transform_reduce(
      handle.get_thrust_policy(),
      thrust::make_counting_iterator(size_t{0}),
      thrust::make_counting_iterator(static_cast<size_t>(n_verts)),
      detail::molt_degree_t<vertex_t, edge_t>{raft::device_span<molt_descriptor_t const>(
        graph.descriptors().data(), graph.descriptors().size())},
      edge_t{0},
      thrust::plus<edge_t>{});
    CUGRAPH_EXPECTS(degree_sum == graph.number_of_edges(),
                    "Invalid input argument: descriptor degrees do not match number_of_edges.");
  }

  return n_applied;
}

}  // namespace cugraph
