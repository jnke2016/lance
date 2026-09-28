/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// count_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e
// ----------------------------------------------------------------------------
// Specialized variant of
// `transform_reduce_triplet_of_dst_nbr_intersection_of_e_endpoints_by_e` for the
// constant +1 counting case (per-edge triangle count via nbr intersection):
// for every directed edge (src, dst) in `graph_view` and every common neighbor
// `w` of src and dst (under the attached edge mask, if any), this function adds
// 1 to each of:
//   counts[edge_offset(src, dst)]
//   counts[edge_offset(src, w)]
//   counts[edge_offset(dst, w)]
//
// Differences vs the general triplet primitive:
//   * Op is hard-coded to return (1, 1) per w; no edge or endpoint properties
//     are read, so all property wrappers are dummies.
//   * Caller owns the per-edge counts buffer (one pointer per local edge
//     partition). The triplet primitive's `external_accumulators` hook
//     short-circuits the materialize+scatter step for the (v0, w) leg, which
//     is always local. (v0, v1) and (v1, w) — local in single-GPU, partly
//     remote in multi-GPU — still flow through the triplet primitive's normal
//     shuffle path; this wrapper scatters them back into `counts` after.
//
// Performance shape:
//   * SG: all three
//     legs are direct atomics into the caller's counts; no triple
//     materialization.
//   * MG: (v0, w) is a direct local atomic; (v0, v1) per-broadcast-pair partial
//     and (v1, w) remote contributions are materialized by the triplet
//     primitive, shuffled to each edge's owner, reduced, and finally scattered
//     into `counts` by this wrapper via a (src, dst) -> local edge offset
//     lookup.
//
// FIXME (perf): the triplet primitive's per-pair (v0, v1) atomic is still done
// per triangle, not once per pair. If profiling shows it becomes a bottleneck
// on dense-core counting workloads, revise to the "explorer-compact" trick
// (thread-local count per pair + 1 atomic at end of walk).

#include "prims/detail/compact_csr_build_for_triplet.cuh"
#include "prims/transform_reduce_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e.cuh"

#include <cugraph/edge_partition_device_view.cuh>
#include <cugraph/edge_partition_edge_property_device_view.cuh>
#include <cugraph/edge_src_dst_property.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/mask_utils.cuh>
#include <cugraph/utilities/triplet_debug.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/atomic>
#include <cuda/std/optional>
#include <cuda/std/tuple>
#include <thrust/binary_search.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cugraph {

namespace detail {

// 10-ary op required by the triplet primitive's API. Constant +1 per common neighbor; no
// endpoint or edge properties consulted, and the canonical-offset args are unused (init writes
// always land at iter offsets which are also DODG-canonical for the all-edges path).
// Per-EDGE triangle counting op: for every common neighbor w of (v0, v1), add 1
// to all three edges of the triangle -- the base (v0, v1) and both supporting
// edges (v0, w) and (v1, w). Yields the per-edge triangle count.
template <typename vertex_t, typename edge_t>
struct constant_count_triplet_op_t {
  template <typename SrcProp, typename DstProp, typename EProp0, typename EProp1>
  __device__ cuda::std::tuple<edge_t, edge_t> operator()(
    vertex_t /*src*/,
    vertex_t /*dst*/,
    SrcProp /*src_prop*/,
    DstProp /*dst_prop*/,
    vertex_t /*w*/,
    EProp0 /*v0_w_prop*/,
    EProp1 /*v1_w_prop*/,
    edge_t /*v0_v1_canonical_off*/,
    edge_t /*v0_w_canonical_off*/,
    edge_t /*v1_w_canonical_off*/) const
  {
    return cuda::std::make_tuple(edge_t{1}, edge_t{1});
  }
};

// TOTAL triangle counting op: add 1 only to the base (v0, v1) edge per common
// neighbor w and 0 to the supporting edges. The primitive skips the identity
// (0) supporting contributions, so each triangle costs a single base-edge atomic
// with no (v0, w)/(v1, w) scatter -- Polak-equivalent counting work. Summing the
// per-edge counts gives the total triangle count (once per base edge). Same
// triplet-primitive plumbing, different plugged-in operator.
template <typename vertex_t, typename edge_t>
struct total_count_triplet_op_t {
  template <typename SrcProp, typename DstProp, typename EProp0, typename EProp1>
  __device__ cuda::std::tuple<edge_t, edge_t> operator()(
    vertex_t /*src*/,
    vertex_t /*dst*/,
    SrcProp /*src_prop*/,
    DstProp /*dst_prop*/,
    vertex_t /*w*/,
    EProp0 /*v0_w_prop*/,
    EProp1 /*v1_w_prop*/,
    edge_t /*v0_v1_canonical_off*/,
    edge_t /*v0_w_canonical_off*/,
    edge_t /*v1_w_canonical_off*/) const
  {
    return cuda::std::make_tuple(edge_t{1}, edge_t{0});
  }
};

// Scatter the materialized (src, dst, value) triples returned by the triplet
// primitive into the caller's per-partition counts. For each triple:
//   1) find the owning local edge partition (vertex -> partition via the major
//      range lasts);
//   2) within that partition, binary-search the dst inside row(src) to obtain
//      the local CSR edge offset;
//   3) atomic-add value to counts[partition][edge_offset].
//
// Skips triples whose (src, dst) does not exist as an edge in the local CSR.
// That can happen for dst neighbors of a `w` lookup that lie outside the
// active edge set (e.g. masked out by self-loop filtering).
template <typename GraphViewType>
void scatter_triples_into_counts(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  rmm::device_uvector<typename GraphViewType::vertex_type> const& srcs,
  rmm::device_uvector<typename GraphViewType::vertex_type> const& dsts,
  rmm::device_uvector<typename GraphViewType::edge_type> const& vals,
  std::vector<typename GraphViewType::edge_type*> const& counts)
{
  using vertex_t = typename GraphViewType::vertex_type;
  using edge_t   = typename GraphViewType::edge_type;

  auto num = srcs.size();
  if (num == 0) return;

  auto const num_partitions = graph_view.number_of_local_edge_partitions();

  // For each partition: capture the offsets/indices pointers and the major
  // range (to convert global src -> local row index).
  // For simplicity we serialize per-partition scatters: the number of triples
  // is usually small relative to total edges, and avoiding a global
  // (src, dst)->(partition, offset) map keeps the code path tight.
  for (size_t i = 0; i < num_partitions; ++i) {
    auto edge_partition =
      edge_partition_device_view_t<vertex_t, edge_t, GraphViewType::is_multi_gpu>(
        graph_view.local_edge_partition_view(i));
    auto offsets_ptr     = edge_partition.offsets();
    auto indices_ptr     = edge_partition.indices();
    auto major_first     = edge_partition.major_range_first();
    auto major_last      = edge_partition.major_range_last();
    edge_t* part_counts  = counts[i];

    thrust::for_each(
      handle.get_thrust_policy(),
      thrust::make_counting_iterator(size_t{0}),
      thrust::make_counting_iterator(num),
      [srcs_p     = srcs.data(),
       dsts_p     = dsts.data(),
       vals_p    = vals.data(),
       edge_partition,
       part_counts] __device__(size_t k) {
        auto s = srcs_p[k];
        if (s < edge_partition.major_range_first() || s >= edge_partition.major_range_last()) return;

        // DCSR-aware row lookup: hypersparse majors are NOT at (s - major_first) in offsets[].
        edge_t row_begin, row_end;
        if (edge_partition.major_hypersparse_first() &&
            s >= *(edge_partition.major_hypersparse_first())) {
          auto hypersparse_idx = edge_partition.major_hypersparse_idx_from_major_nocheck(s);
          if (!hypersparse_idx) return;  // vertex not in hypersparse set
          auto major_idx = (*(edge_partition.major_hypersparse_first()) -
                            edge_partition.major_range_first()) +
                           *hypersparse_idx;
          row_begin = edge_partition.local_offset(major_idx);
          row_end   = edge_partition.local_offset(major_idx + 1);
        } else {
          auto major_idx = edge_partition.major_offset_from_major_nocheck(s);
          row_begin = edge_partition.local_offset(major_idx);
          row_end   = edge_partition.local_offset(major_idx + 1);
        }

        auto d = dsts_p[k];
        auto indices_ptr = edge_partition.indices();
        auto it =
          thrust::lower_bound(thrust::seq, indices_ptr + row_begin, indices_ptr + row_end, d);
        if (it == indices_ptr + row_end || *it != d) return;
        auto edge_off = static_cast<edge_t>(it - indices_ptr);
        cuda::atomic_ref<edge_t, cuda::thread_scope_device> ref(part_counts[edge_off]);
        ref.fetch_add(vals_p[k], cuda::memory_order_relaxed);
      });
  }
}

}  // namespace detail

/**
 * @brief Per-edge triangle count via neighbor intersection (counting specialization of
 *        `transform_reduce_triplet_of_dst_nbr_intersection_of_e_endpoints_by_e`).
 *
 * For each directed edge (src, dst) in @p graph_view and each common neighbor w of src and dst,
 * atomically adds 1 to `counts[edge_offset(src, dst)]`, `counts[edge_offset(src, w)]`, and
 * `counts[edge_offset(dst, w)]`. Single-GPU and multi-GPU are both supported; the wrapper relies on
 * the triplet primitive's `external_accumulators` hook (a cuGraph-side extension) to avoid the
 * stream-compact + scatter round trip for the (v0, w) leg, and on a small post-shuffle scatter to
 * route the (v0, v1) and (v1, w) contributions back into @p counts in multi-GPU.
 *
 * @tparam GraphViewType Type of the passed non-owning graph object.
 * @param handle RAFT handle.
 * @param graph_view Non-owning graph object (must not be storage-transposed).
 * @param counts In-out per-edge counters. One pointer per local edge partition; each pointer must
 *               address a buffer sized to
 *               `graph_view.local_edge_partition_view(i).number_of_edges()` and zero-initialized
 *               (or pre-loaded with a baseline to add to).
 * @param do_expensive_check Run expensive input checks if true.
 * @param base_edge_only When true, count only the base (v0, v1) edge per triangle
 *                       discovery (total-count mode); when false, count all three
 *                       triangle edges (per-edge mode).
 */
template <typename GraphViewType>
void count_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  std::vector<typename GraphViewType::edge_type*> counts,
  bool do_expensive_check = false,
  bool base_edge_only     = false)
{
  using vertex_t = typename GraphViewType::vertex_type;
  using edge_t   = typename GraphViewType::edge_type;

  static_assert(!GraphViewType::is_storage_transposed,
                "count_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e requires "
                "non-transposed storage.");
  CUGRAPH_EXPECTS(counts.size() == graph_view.number_of_local_edge_partitions(),
                  "counts must have one pointer per local edge partition.");

  auto src_dummy_view  = edge_src_dummy_property_t{}.view();
  auto dst_dummy_view  = edge_dst_dummy_property_t{}.view();
  auto edge_dummy_view = edge_dummy_property_t{}.view();

  // Two interchangeable counting operators plugged into the same triplet
  // primitive: per-edge count (all 3 triangle edges) vs. total count (base edge
  // only). Selected at runtime by `base_edge_only`.
  detail::constant_count_triplet_op_t<vertex_t, edge_t> count_op{};
  detail::total_count_triplet_op_t<vertex_t, edge_t> total_op{};

  // Runtime toggle for the MG dense-remote-accumulator optimization. Default off (materializing
  // path). Set TRIPLET_DENSE_REMOTE=1 to route the remote (v1, w) leg through the gather-sized
  // dense accumulator instead of materializing/sorting/shuffling match-count-sized buffers. The
  // primitive gates this on multi_gpu internally, so SG is unaffected.
  const char* _triplet_dense_env = std::getenv("TRIPLET_DENSE_REMOTE");
  bool const use_dense_remote =
    (_triplet_dense_env != nullptr) && (_triplet_dense_env[0] == '1');

  // Generic invoker so both operator types share every primitive call path. The
  // return type (materialized (src, dst, value) triples) does not depend on the
  // operator type, so a single ternary can pick the operator per call site.
  auto invoke_triplet = [&](auto const& gview, auto const& the_op, std::vector<edge_t*> accs) {
    using GV = std::remove_cv_t<std::remove_reference_t<decltype(gview)>>;
    return detail::transform_reduce_triplet_of_minor_nbr_intersection_of_e_endpoints_by_e<
      GV,
      decltype(src_dummy_view),
      decltype(dst_dummy_view),
      decltype(edge_dummy_view),
      std::remove_cv_t<std::remove_reference_t<decltype(the_op)>>,
      edge_t>(handle,
              gview,
              src_dummy_view,
              dst_dummy_view,
              edge_dummy_view,
              the_op,
              edge_t{0},
              std::make_optional(std::move(accs)),
              do_expensive_check,
              detail::identity_write_slot_canonicalizer_t{},
              use_dense_remote,
              /*lean=*/base_edge_only);
  };

  // ----------------------------------------------------------------------------
  // Adaptive-compaction decision
  // ----------------------------------------------------------------------------
  // When the attached edge mask is heavy (few edges live), per-element mask checks
  // in the inner streaming kernels dominate. Build a compact CSR up-front so the
  // kernels can run mask-free. Skip compaction when the mask is absent or light
  // (where the setup cost would outweigh the per-element-check savings).
  //
  // The 0.5 threshold matches the K-truss peel's existing `compaction_threshold`
  // (k_truss_impl.cuh line 613) for cuGraph-internal consistency.
  //
  // TODO: expose a runtime knob (env var `COUNT_TRIPLET_COMPACT`, parsed once at the
  // top of this wrapper) with modes {"adaptive" (default), "off", "force",
  // "threshold=<float>"} for A/B benchmarking. This lets us:
  //   (1) demonstrate the speedup compaction contributes vs. the upstream
  //       no-compaction baseline,
  //   (2) sweep the threshold value to validate the 0.5 choice across configs,
  //   (3) bisect future perf regressions by toggling compaction off in isolation.
  // Implementation pattern: mirror `KTRUSS_BINNED_EXPLORER` in k_truss_impl.cuh.
  constexpr double compaction_threshold = 0.5;

  auto edge_mask_view = graph_view.edge_mask_view();

  bool const _dbg = cugraph::detail::triplet_debug_enabled();

  bool do_compaction = false;
  size_t total_edges = 0;
  size_t total_live  = 0;
  if (_dbg) handle.get_stream().synchronize();
  auto _t_count_decision_start =
    _dbg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (edge_mask_view) {
    for (size_t i = 0; i < graph_view.number_of_local_edge_partitions(); ++i) {
      auto ep      = edge_partition_device_view_t<vertex_t, edge_t, GraphViewType::is_multi_gpu>(
        graph_view.local_edge_partition_view(i));
      auto ep_mask = detail::edge_partition_edge_property_device_view_t<
        edge_t, uint32_t const*, bool>(*edge_mask_view, i);
      total_edges += static_cast<size_t>(ep.number_of_edges());
      total_live +=
        detail::count_set_bits(handle, ep_mask.value_first(), ep.number_of_edges());
    }
    auto const live_fraction =
      total_edges > 0 ? static_cast<double>(total_live) / static_cast<double>(total_edges) : 1.0;
    do_compaction = (live_fraction < compaction_threshold);
    if (_dbg) {
      handle.get_stream().synchronize();
      auto _t_count_decision_end = std::chrono::steady_clock::now();
      fprintf(stderr,
              "    [init] live_edge_count_for_compaction: %.3f ms (edges=%zu live=%zu live_frac=%.3f compact=%s)\n",
              std::chrono::duration<double, std::milli>(_t_count_decision_end - _t_count_decision_start)
                .count(),
              total_edges,
              total_live,
              live_fraction,
              do_compaction ? "yes" : "no");
    }
  } else if (_dbg) {
    handle.get_stream().synchronize();
    auto _t_count_decision_end = std::chrono::steady_clock::now();
    fprintf(stderr,
            "    [init] live_edge_count_for_compaction: %.3f ms (no mask attached, compact=no)\n",
            std::chrono::duration<double, std::milli>(_t_count_decision_end - _t_count_decision_start)
              .count());
  }

  // Both the all-edges and caller-edges overloads of `transform_reduce_triplet_...by_e` resolve to 9
  // required arguments (caller-edges has `do_expensive_check` defaulted, matching all-edges' arity),
  // and template-argument deduction has no `requires` clauses or SFINAE filters to pick between them.
  // We bind to the all-edges overload here by specifying its template parameters explicitly.
  int _ct_rank = 0;
  if constexpr (GraphViewType::is_multi_gpu) { _ct_rank = handle.get_comms().get_rank(); }
  cugraph::detail::mem_track("count_triplet: before triplet primitive", _ct_rank);
  if (!do_compaction) {
    if (_dbg) handle.get_stream().synchronize();
    auto _t_triplet_start =
      _dbg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto [out_srcs, out_dsts, out_vals] =
      base_edge_only ? invoke_triplet(graph_view, total_op, counts)
                     : invoke_triplet(graph_view, count_op, counts);
    cugraph::detail::mem_track("count_triplet: after triplet primitive (no-compact)", _ct_rank);
    if (_dbg) {
      handle.get_stream().synchronize();
      auto _t_triplet_end = std::chrono::steady_clock::now();
      fprintf(stderr,
              "    [init] triplet_primitive (no-compact): %.3f ms\n",
              std::chrono::duration<double, std::milli>(_t_triplet_end - _t_triplet_start).count());
    }
    if constexpr (GraphViewType::is_multi_gpu) {
      if (_dbg) handle.get_stream().synchronize();
      auto _t_scatter_start =
        _dbg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      detail::scatter_triples_into_counts<GraphViewType>(handle, graph_view, out_srcs, out_dsts,
                                                         out_vals, counts);
      if (_dbg) {
        handle.get_stream().synchronize();
        auto _t_scatter_end = std::chrono::steady_clock::now();
        fprintf(stderr,
                "    [init] scatter_results (MG): %.3f ms\n",
                std::chrono::duration<double, std::milli>(_t_scatter_end - _t_scatter_start).count());
      }
    }
    return;
  }

  // Compaction path. Currently SG-only; MG falls back to the no-compaction path above. The MG
  // synthetic-graph_view construction is implementable (the existing `partition_t<vertex_t>`
  // public constructor takes `vertex_partition_range_offsets` + the (major, minor) comm sizes &
  // ranks, all obtainable today via `graph_view.vertex_partition_range_offsets()` and
  // `handle.get_subcomm(...)`) but requires per-partition compact-CSR builds + per-rank
  // accumulator wiring; deferred until there is an MG K-truss/edge_triangle_count workload.
  // TODO(MG compaction): mirror the SG branch below for MG using the partition_t public ctor.
  if constexpr (GraphViewType::is_multi_gpu) {
    auto [out_srcs, out_dsts, out_vals] =
      base_edge_only ? invoke_triplet(graph_view, total_op, counts)
                     : invoke_triplet(graph_view, count_op, counts);
    detail::scatter_triples_into_counts<GraphViewType>(handle, graph_view, out_srcs, out_dsts,
                                                       out_vals, counts);
    return;
  } else {
    // SG compaction: build compact CSR; construct a synthetic compact graph_view that aliases
    // the compact buffers and carries no mask; call triplet primitive on it with an external
    // accumulator sized to the compact edge count; scatter compact_counts back to caller's
    // counts via c_map.

    auto edge_partition = edge_partition_device_view_t<vertex_t, edge_t, false>(
      graph_view.local_edge_partition_view(size_t{0}));
    auto edge_partition_e_mask = std::make_optional<
      detail::edge_partition_edge_property_device_view_t<edge_t, uint32_t const*, bool>>(
      *edge_mask_view, 0);
    uint32_t const* mask_ptr = (*edge_partition_e_mask).value_first();

    if (_dbg) handle.get_stream().synchronize();
    auto _t_compact_build_start =
      _dbg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto compact = detail::build_compact_csr_per_partition<vertex_t, edge_t, false>(
      handle, edge_partition, mask_ptr);
    if (_dbg) {
      handle.get_stream().synchronize();
      auto _t_compact_build_end = std::chrono::steady_clock::now();
      fprintf(stderr,
              "    [init] compact_csr_build: %.3f ms\n",
              std::chrono::duration<double, std::milli>(_t_compact_build_end - _t_compact_build_start)
                .count());
    }

    rmm::device_uvector<edge_t> compact_counts(static_cast<size_t>(compact.num_compact),
                                                handle.get_stream());
    thrust::fill(handle.get_thrust_policy(),
                 compact_counts.begin(), compact_counts.end(), edge_t{0});

    {
      // Synthetic compact graph_view (SG): same vertex space, compact CSR, no edge mask attached.
      graph_view_t<vertex_t, edge_t, false, false> compact_view(
        raft::device_span<edge_t const>(compact.offsets.data(), compact.offsets.size()),
        raft::device_span<vertex_t const>(compact.indices.data(), compact.indices.size()),
        graph_view_meta_t<vertex_t, edge_t, false, false>{
          graph_view.number_of_vertices(),
          compact.num_compact,
          graph_properties_t{graph_view.is_symmetric(), graph_view.is_multigraph()},
          std::nullopt,   // segment_offsets — stale after compaction
          std::nullopt}); // hypersparse_degree_offsets — stale after compaction

      std::vector<edge_t*> compact_accs{compact_counts.data()};

      if (_dbg) handle.get_stream().synchronize();
      auto _t_triplet_c_start =
        _dbg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      auto [out_srcs, out_dsts, out_vals] =
        base_edge_only ? invoke_triplet(compact_view, total_op, compact_accs)
                       : invoke_triplet(compact_view, count_op, compact_accs);
      if (_dbg) {
        handle.get_stream().synchronize();
        auto _t_triplet_c_end = std::chrono::steady_clock::now();
        fprintf(stderr,
                "    [init] triplet_primitive (compact): %.3f ms\n",
                std::chrono::duration<double, std::milli>(_t_triplet_c_end - _t_triplet_c_start)
                  .count());
      }
      static_cast<void>(out_srcs);
      static_cast<void>(out_dsts);
      static_cast<void>(out_vals);
    }

    if (_dbg) handle.get_stream().synchronize();
    auto _t_scatter_start =
      _dbg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    detail::scatter_compact_counts_to_original<edge_t>(
      handle, compact_counts.data(), compact.c_map.data(), compact.num_compact, counts[0]);
    if (_dbg) {
      handle.get_stream().synchronize();
      auto _t_scatter_end = std::chrono::steady_clock::now();
      fprintf(stderr,
              "    [init] scatter_compact_to_original: %.3f ms\n",
              std::chrono::duration<double, std::milli>(_t_scatter_end - _t_scatter_start).count());
    }
  }
}

}  // namespace cugraph
