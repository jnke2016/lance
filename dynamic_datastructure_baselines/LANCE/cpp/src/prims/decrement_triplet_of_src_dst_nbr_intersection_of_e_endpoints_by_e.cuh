/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// Per-edge triangle-count decrement primitive for K-truss peeling.
//
// Given:
//   * a graph view with `weak_edges_mask` (undirected, live-edges mask) attached,
//   * a caller-supplied sorted list of weak DODG edges (the edges being peeled this iteration),
//   * a per-CSR-edge triangle-count buffer keyed by DODG-canonical edge offset,
//   * the DODG ownership state (out_degrees + CSR offsets/indices) and a packed
//     `weak_bitmask` indexed by DODG edge offset,
// for each triangle T containing at least one weak edge, find T from each of its weak edges
// (the underlying triplet primitive walks N(v0) ∩ N(v1) under `weak_edges_mask`), apply the
// ownership rule so exactly one weak edge per triangle does the decrement, and atomically
// decrement `counts[(v0, v1)]`, `counts[(v0, w)]`, `counts[(v1, w)]` at the DODG-canonical
// slots via the triplet primitive's `WriteSlotCanonicalizer` hook.

#include "prims/count_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e.cuh"  // for detail::scatter_triples_into_counts
#include "prims/detail/compact_csr_build_for_triplet.cuh"
#include "prims/kv_store.cuh"
#include "prims/transform_reduce_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e.cuh"
#include "utilities/collect_comm.cuh"

#include <cugraph/edge_partition_device_view.cuh>
#include <cugraph/edge_partition_edge_property_device_view.cuh>
#include <cugraph/edge_src_dst_property.hpp>
#include <cugraph/graph_view.hpp>
#include <cugraph/shuffle_functions.hpp>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/mask_utils.cuh>
#include <cugraph/utilities/triplet_debug.hpp>

#include <cugraph/partition_manager.hpp>
#include <cugraph/utilities/host_scalar_comm.hpp>

#include <raft/core/device_span.hpp>
#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/atomic>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/merge.h>
#include <thrust/set_operations.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <utility>
#include <vector>

namespace cugraph {

namespace detail {

// Device functor: given (v0, v1) and the iteration-found CSR offset of the edge (v0, v1) in v0's
// adjacency, returns the DODG-canonical CSR offset of the same undirected edge {v0, v1}.
//
// DODG direction is `lower-out-degree -> higher-out-degree` with vertex-ID tie-break (matches
// `find_dodg_offset` in `k_truss_impl.cuh`). If (v0, v1) is already DODG-oriented, the iteration
// offset IS canonical and is returned unchanged. Otherwise the canonical slot lives in v1's
// adjacency at `lower_bound(indices_ptr + offsets_ptr[v1], ..., v0)`.
template <typename vertex_t, typename edge_t>
struct dodg_write_slot_canonicalizer_t {
  edge_t const* offsets_ptr{nullptr};
  vertex_t const* indices_ptr{nullptr};
  edge_t const* out_degrees{nullptr};

  __device__ edge_t operator()(vertex_t v0, vertex_t v1, edge_t iter_offset) const
  {
    if (out_degrees[v0] < out_degrees[v1] ||
        (out_degrees[v0] == out_degrees[v1] && v0 < v1)) {
      return iter_offset;
    }
    auto start = offsets_ptr[v1];
    auto end   = offsets_ptr[v1 + 1];
    auto pos =
      thrust::lower_bound(thrust::seq, indices_ptr + start, indices_ptr + end, v0);
    return static_cast<edge_t>(pos - indices_ptr);
  }
};

// Compact-path canonicalizer for K-truss peel: given (v0, v1) and the COMPACT CSR offset where
// the iteration found the edge, returns the ORIGINAL CSR offset of the DODG-canonical
// orientation of {v0, v1}.
//
// This lets the wrapper hand the triplet primitive the caller's ORIGINAL counts buffer as the
// `external_accumulator` even when running on a synthetic compact graph_view: the canonicalizer
// translates each per-pair write into an atomic add at the right original-CSR slot, avoiding the
// extra compact_counts → counts scatter round-trip (which OLD's per-kernel `c_map` indirection
// also avoided).
//
// `c_offsets_ptr`, `c_indices_ptr`, `c_map_ptr` are the compact CSR + the compact-to-original
// edge-offset map produced by `build_compact_csr_per_partition`. `out_degrees` is over the
// original graph (unchanged by compaction).
template <typename vertex_t, typename edge_t>
struct dodg_compact_to_original_canonicalizer_t {
  edge_t const* c_offsets_ptr{nullptr};
  vertex_t const* c_indices_ptr{nullptr};
  edge_t const* c_map_ptr{nullptr};
  edge_t const* out_degrees{nullptr};

  __device__ edge_t operator()(vertex_t v0, vertex_t v1, edge_t compact_iter_offset) const
  {
    if (out_degrees[v0] < out_degrees[v1] ||
        (out_degrees[v0] == out_degrees[v1] && v0 < v1)) {
      // v0->v1 is the DODG direction; the compact iter offset IS the canonical compact slot.
      return c_map_ptr[compact_iter_offset];
    }
    // v1->v0 is DODG: find v0 in v1's compact adjacency (which is the canonical compact slot),
    // then translate to original via c_map.
    auto start = c_offsets_ptr[v1];
    auto end   = c_offsets_ptr[v1 + 1];
    auto pos =
      thrust::lower_bound(thrust::seq, c_indices_ptr + start, c_indices_ptr + end, v0);
    auto canonical_compact = static_cast<edge_t>(pos - c_indices_ptr);
    return c_map_ptr[canonical_compact];
  }
};

// Ownership-aware decrement op for K-truss peel, adapted to the triplet primitive's interface.
//
// Op contract (from accumulate_triplet_op_t):
//   tuple<edge_value, supporting_value> operator()(src, dst, src_val, dst_val, w, e_p0, e_p1);
//
// where the primitive then atomically adds `edge_value` to `counts[(v0, v1)]` and
// `supporting_value` to BOTH `counts[(v0, w)]` and `counts[(v1, w)]` (at slots canonicalized via
// the WriteSlotCanonicalizer hook).
//
// (p, q) is the iterated pair — always weak by construction (caller supplies the weak edge list).
// The op reads `weak_bitmask` (indexed by DODG offset) to test whether the supporting edges
// (p, r) and (q, r) are also weak. If any other weak side is lex-smaller than (p, q), this
// invocation is NOT the owner and returns (0, 0) so the supporting-write skip-check fires and
// `edge_value=0` makes the base-edge fetch_add a no-op.
// `weak_bitmask` is keyed by DODG-canonical ORIGINAL CSR offset (set up by K-truss). The
// canonical offsets `v0_w_canonical_off` and `v1_w_canonical_off` passed in by the primitive are
// already DODG-canonical (in both the no-compaction and SG-compaction paths — see the two
// canonicalizer types), so the op can read `weak_bitmask` directly without re-deriving the DODG
// offset via binary search. This is the perf-critical path: removing the redundant
// `find_dodg_offset` lookups brings the inner-kernel cost in line with the prior
// per_v_pair_dst_nbr_intersection_for_each implementation.
template <typename vertex_t, typename edge_t>
struct decrement_weak_triplet_op_t {
  uint32_t const* weak_bitmask{nullptr};

  __device__ bool is_weak(edge_t dodg_off) const
  {
    return ((weak_bitmask[dodg_off / 32] >> (dodg_off % 32)) & 1u) != 0u;
  }

  template <typename SrcVal, typename DstVal, typename EProp0, typename EProp1>
  __device__ cuda::std::tuple<edge_t, edge_t> operator()(
    vertex_t p,
    vertex_t q,
    SrcVal,
    DstVal,
    vertex_t r,
    EProp0 pr_prop,
    EProp1 qr_prop,
    edge_t /*v0_v1_canonical_off*/,
    edge_t v0_w_canonical_off,
    edge_t v1_w_canonical_off) const
  {
    // Two interchangeable ways to learn whether the supporting edges (p, r) and (q, r) are
    // themselves weak this iteration:
    //   * SG: read the packed `weak_bitmask` at the DODG-canonical offsets the primitive computed
    //     via the WriteSlotCanonicalizer. This is the perf-tuned single-CSR path; the canonical
    //     offsets index a single local CSR where global == local.
    //   * MG: the canonicalizer/bitmask cannot answer weakness for a (q, r) supporting edge whose
    //     minor endpoint (q == v1) is owned by another rank. Instead the caller attaches an
    //     `is_weak` bool EDGE PROPERTY (set on BOTH directions of every weak edge), and the triplet
    //     primitive gathers the supporting-edge property value for (p, r) and (q, r) — including the
    //     remote (q, r) leg via the second-neighbor gather — and hands them to this op as
    //     `pr_prop` / `qr_prop`. Reading them here needs no canonical offset and no bitmask.
    // The two branches are compiled independently: SG instantiates with EProp0 == nullopt_t (dummy
    // edge value) and never touches the property; MG instantiates with EProp0 == bool and never
    // touches the (null) bitmask.
    bool pr_weak;
    bool qr_weak;
    if constexpr (!cuda::std::is_same_v<EProp0, cuda::std::nullopt_t>) {
      pr_weak = static_cast<bool>(pr_prop);
      qr_weak = static_cast<bool>(qr_prop);
    } else {
      pr_weak = is_weak(v0_w_canonical_off);
      qr_weak = is_weak(v1_w_canonical_off);
    }

    auto const pq_lo = (p < q) ? p : q;
    auto const pq_hi = (p < q) ? q : p;

    if (pr_weak) {
      auto const pr_lo = (p < r) ? p : r;
      auto const pr_hi = (p < r) ? r : p;
      if (pr_lo < pq_lo || (pr_lo == pq_lo && pr_hi < pq_hi)) {
        return {edge_t{0}, edge_t{0}};
      }
    }
    if (qr_weak) {
      auto const qr_lo = (q < r) ? q : r;
      auto const qr_hi = (q < r) ? r : q;
      if (qr_lo < pq_lo || (qr_lo == pq_lo && qr_hi < pq_hi)) {
        return {edge_t{0}, edge_t{0}};
      }
    }

    return {edge_t{-1}, edge_t{-1}};
  }
};

}  // namespace detail

/**
 * @brief K-truss peel decrement via the triplet primitive's caller-edges overload.
 *
 * Replaces the K-truss-specific call to `per_v_pair_dst_nbr_intersection_for_each` with the
 * unified triplet primitive, threading:
 *   * `external_accumulators` — direct in-place atomic writes into the caller's `counts` buffer
 *      (no materialize+scatter cycle for SG; MG still uses the shuffle path for the `(v1, w)` leg);
 *   * a `dodg_write_slot_canonicalizer_t` — redirects writes from iteration-found CSR slots to
 *      the DODG-canonical slots so atomics land where K-truss reads from.
 *
 * Caller must have `weak_edges_mask` attached to @p graph_view BEFORE calling this function.
 *
 * @tparam GraphViewType Non-storage-transposed graph view type.
 * @tparam WeakEdgelistIterator Sorted (src, dst) iterator over the weak DODG edges this iteration.
 *
 * @param handle RAFT handle.
 * @param graph_view Non-owning graph object with `weak_edges_mask` attached.
 * @param weak_edgelist_first / weak_edgelist_last Sorted weak DODG edge pair range.
 * @param weak_bitmask Packed weak bitmask indexed by DODG-canonical edge offset.
 * @param offsets_ptr CSR row offsets pointer of the underlying graph.
 * @param indices_ptr CSR column indices pointer of the underlying graph.
 * @param out_degrees Per-vertex DODG out-degrees pointer.
 * @param counts In-out per-edge triangle-count buffers (one per local edge partition), keyed by
 *               DODG-canonical CSR edge offset.
 * @param do_expensive_check Run expensive input checks if true.
 */
template <typename GraphViewType,
          typename WeakEdgelistIterator,
          typename EdgeValueInputWrapper = decltype(edge_dummy_property_t{}.view())>
void decrement_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  WeakEdgelistIterator weak_edgelist_first,
  WeakEdgelistIterator weak_edgelist_last,
  uint32_t const* weak_bitmask,
  typename GraphViewType::edge_type const* offsets_ptr,
  typename GraphViewType::vertex_type const* indices_ptr,
  typename GraphViewType::edge_type const* out_degrees,
  std::vector<typename GraphViewType::edge_type*> counts,
  bool do_expensive_check                = false,
  EdgeValueInputWrapper edge_value_input = edge_dummy_property_t{}.view(),
  raft::device_span<typename GraphViewType::edge_type const> mg_global_out_degrees = {})
{
  using vertex_t = typename GraphViewType::vertex_type;
  using edge_t   = typename GraphViewType::edge_type;

  static_assert(!GraphViewType::is_storage_transposed,
                "decrement_triplet_of_src_dst_nbr_intersection_of_e_endpoints_by_e requires "
                "non-transposed storage.");
  CUGRAPH_EXPECTS(counts.size() == graph_view.number_of_local_edge_partitions(),
                  "counts must have one pointer per local edge partition.");

  // SG passes the default dummy edge value (weakness read from `weak_bitmask`); MG passes an
  // `is_weak` bool edge-property view so the primitive gathers per-supporting-edge weakness
  // (including the remote (v1, w) leg) and the op reads it directly. See decrement_weak_triplet_op_t.
  auto src_dummy_view  = edge_src_dummy_property_t{}.view();
  auto dst_dummy_view  = edge_dst_dummy_property_t{}.view();
  auto edge_dummy_view = edge_dummy_property_t{}.view();
  static_cast<void>(edge_dummy_view);
  // The op consumes the canonical DODG-original offsets emitted by the canonicalizer (passed in
  // by the primitive); it no longer carries CSR pointers since `weak_bitmask` is read directly
  // at the canonical offset.
  detail::decrement_weak_triplet_op_t<vertex_t, edge_t> op{weak_bitmask};

  // --------------------------------------------------------------------------
  // Multi-GPU decrement path (materialize -> DODG-canonicalize -> shuffle -> scatter).
  // --------------------------------------------------------------------------
  // The SG canonicalizer + external-accumulator scheme cannot be reused in MG: the (v0, w) and
  // (v1, w) supporting edges may be non-DODG, and the DODG-canonical slot where k-truss stores the
  // count can be owned by ANOTHER rank -- a direct local atomic can't reach it, and the SG
  // canonicalizer indexes local CSR with global ids. So MG instead:
  //   1. Runs the triplet primitive with NO external accumulator, so all three triangle legs are
  //      materialized as (src, dst, value) triples: base (v0, v1) is DODG; (v0, w)/(v1, w) come out
  //      in iteration orientation. Ownership among weak supporting edges is decided by the op via
  //      the is_weak EDGE PROPERTY carried in edge_value_input (gathered cross-rank, including the
  //      remote (v1, w) leg), so exactly one weak edge per triangle emits the -1s -- identical
  //      ownership to SG.
  //   2. Canonicalizes every emitted (src, dst) to DODG orientation via the replicated global
  //      out-degrees, so each -1 targets the same slot the count lives at.
  //   3. Shuffles the canonicalized triples to each edge's owner and atomic-adds into counts (the
  //      atomic accumulation folds the per-rank / mixed-orientation partials).
  if constexpr (GraphViewType::is_multi_gpu) {
    bool const _dec_kdbg = []() {
      auto* e = std::getenv("KTRUSS_DEBUG_TIMING");
      return e != nullptr && e[0] == '1';
    }();
    int const _dec_krank = handle.get_comms().get_rank();
    auto _dec_npairs = static_cast<size_t>(cuda::std::distance(weak_edgelist_first, weak_edgelist_last));
    cugraph::detail::mem_track(("decrement: ENTER MG weak_pairs=" + std::to_string(_dec_npairs)).c_str(), _dec_krank);
    if (_dec_kdbg) {
      handle.get_stream().synchronize();
      handle.get_comms().barrier();
      fprintf(stderr, "      [DECREMENT rank=%d] ENTER MG path weak_pairs=%zu\n", _dec_krank, _dec_npairs);
      fflush(stderr);
    }

    cugraph::detail::mem_track("decrement: before edge_list primitive", _dec_krank);
    detail::identity_write_slot_canonicalizer_t canonicalizer{};
    auto [out_srcs, out_dsts, out_vals] =
      detail::transform_reduce_triplet_of_minor_nbr_intersection_of_e_endpoints_by_e_edge_list<
        GraphViewType,
        decltype(src_dummy_view),
        decltype(dst_dummy_view),
        EdgeValueInputWrapper,
        decltype(op),
        WeakEdgelistIterator,
        edge_t,
        decltype(canonicalizer)>(handle,
                                 graph_view,
                                 weak_edgelist_first,
                                 weak_edgelist_last,
                                 src_dummy_view,
                                 dst_dummy_view,
                                 edge_value_input,
                                 op,
                                 edge_t{0},
                                 std::optional<std::vector<edge_t*>>{std::nullopt},
                                 do_expensive_check,
                                 canonicalizer);

    cugraph::detail::mem_track(("decrement: after edge_list primitive out_srcs=" + std::to_string(out_srcs.size())).c_str(), _dec_krank);
    if (_dec_kdbg) {
      handle.get_stream().synchronize();
      handle.get_comms().barrier();
      fprintf(stderr, "      [DECREMENT rank=%d] after edge_list primitive: out_srcs=%zu\n",
        _dec_krank, out_srcs.size());
      fflush(stderr);
    }

    // (2) Canonicalize orientation to DODG (lower out-degree first, vertex-id tie-break), matching
    // the dodg_mask construction in k_truss and dodg_write_slot_canonicalizer_t.
    // mg_global_out_degrees is now the LOCAL partition's out-degrees (size = local_vertex_partition_range_size).
    // We fetch degrees for only the vertices present in out_srcs/out_dsts via collect_values_for_keys.
    // NOTE: collect_values_for_keys is collective -- all ranks must call it even with 0 keys.
    {
      auto& comm = handle.get_comms();

      // Collect unique vertices from out_srcs and out_dsts (may be empty on some ranks)
      rmm::device_uvector<vertex_t> unique_verts(out_srcs.size() + out_dsts.size(), handle.get_stream());
      if (out_srcs.size() > 0) {
        thrust::copy(handle.get_thrust_policy(), out_srcs.begin(), out_srcs.end(), unique_verts.begin());
        thrust::copy(handle.get_thrust_policy(), out_dsts.begin(), out_dsts.end(),
                     unique_verts.begin() + out_srcs.size());
        thrust::sort(handle.get_thrust_policy(), unique_verts.begin(), unique_verts.end());
        unique_verts.resize(
          static_cast<size_t>(thrust::distance(
            unique_verts.begin(),
            thrust::unique(handle.get_thrust_policy(), unique_verts.begin(), unique_verts.end()))),
          handle.get_stream());
        unique_verts.shrink_to_fit(handle.get_stream());
      }

      auto vpart_range_lasts = graph_view.vertex_partition_range_lasts();
      auto const local_v_first = graph_view.local_vertex_partition_range_first();
      auto const major_comm_size =
        handle.get_subcomm(cugraph::partition_manager::major_comm_name()).get_size();
      auto const minor_comm_size =
        handle.get_subcomm(cugraph::partition_manager::minor_comm_name()).get_size();

      rmm::device_uvector<vertex_t> vpart_lasts_d(vpart_range_lasts.size(), handle.get_stream());
      raft::update_device(vpart_lasts_d.data(), vpart_range_lasts.data(),
                          vpart_range_lasts.size(), handle.get_stream());

      cugraph::kv_store_t<vertex_t, edge_t, true> deg_kv(
        thrust::make_counting_iterator(local_v_first),
        thrust::make_counting_iterator(local_v_first + static_cast<vertex_t>(mg_global_out_degrees.size())),
        mg_global_out_degrees.data(),
        edge_t{0},
        true,
        handle.get_stream());

      auto fetched_degrees = cugraph::collect_values_for_keys(
        comm,
        deg_kv.view(),
        unique_verts.begin(),
        unique_verts.end(),
        [lasts_ptr = vpart_lasts_d.data(),
         nparts    = static_cast<int>(vpart_range_lasts.size()),
         major_comm_size,
         minor_comm_size] __device__(vertex_t v) {
          int vpid = static_cast<int>(thrust::distance(
            lasts_ptr, thrust::upper_bound(thrust::seq, lasts_ptr, lasts_ptr + nparts, v)));
          return cugraph::partition_manager::compute_global_comm_rank_from_vertex_partition_id(
            major_comm_size, minor_comm_size, vpid);
        },
        handle.get_stream());

      if (out_srcs.size() > 0) {
        auto const* uv_ptr  = unique_verts.data();
        auto const  uv_size = unique_verts.size();
        auto const* fd_ptr  = fetched_degrees.data();
        auto* s = out_srcs.data();
        auto* d = out_dsts.data();
        thrust::for_each(handle.get_thrust_policy(),
                         thrust::make_counting_iterator(size_t{0}),
                         thrust::make_counting_iterator(out_srcs.size()),
                         [s, d, uv_ptr, uv_size, fd_ptr] __device__(size_t idx) {
                           auto a = s[idx];
                           auto b = d[idx];
                           auto it_a = thrust::lower_bound(thrust::seq, uv_ptr, uv_ptr + uv_size, a);
                           auto it_b = thrust::lower_bound(thrust::seq, uv_ptr, uv_ptr + uv_size, b);
                           auto deg_a = fd_ptr[it_a - uv_ptr];
                           auto deg_b = fd_ptr[it_b - uv_ptr];
                           bool const a_dodg_src = (deg_a < deg_b) || (deg_a == deg_b && a < b);
                           if (!a_dodg_src) {
                             s[idx] = b;
                             d[idx] = a;
                           }
                         });
      }
    }

    cugraph::detail::mem_track("decrement: after canonicalize, before shuffle", _dec_krank);
    // (3) Shuffle canonicalized triples to each edge's owner (collective -- every rank calls it,
    // even with 0 rows), then atomic-add into counts.
    if (_dec_kdbg) {
      fprintf(stderr, "      [DECREMENT rank=%d] before shuffle_int_edges srcs=%zu\n",
        _dec_krank, out_srcs.size());
      fflush(stderr);
    }
    {
      std::vector<cugraph::arithmetic_device_uvector_t> edge_props{};
      edge_props.push_back(std::move(out_vals));
      auto vpr_lasts = graph_view.vertex_partition_range_lasts();
      std::tie(out_srcs, out_dsts, edge_props, std::ignore) = cugraph::shuffle_int_edges(
        handle,
        std::move(out_srcs),
        std::move(out_dsts),
        std::move(edge_props),
        false,
        raft::host_span<vertex_t const>(vpr_lasts.data(), vpr_lasts.size()));
      out_vals = std::move(std::get<rmm::device_uvector<edge_t>>(edge_props[0]));
    }
    if (_dec_kdbg) {
      handle.get_stream().synchronize();
      handle.get_comms().barrier();
      fprintf(stderr, "      [DECREMENT rank=%d] after shuffle, before scatter srcs=%zu\n",
        _dec_krank, out_srcs.size());
      fflush(stderr);
    }
    detail::scatter_triples_into_counts<GraphViewType>(
      handle, graph_view, out_srcs, out_dsts, out_vals, counts);
    if (_dec_kdbg) {
      handle.get_stream().synchronize();
      handle.get_comms().barrier();
      fprintf(stderr, "      [DECREMENT rank=%d] EXIT MG path (scatter done)\n", _dec_krank);
      fflush(stderr);
    }
    return;
  }

  // ----------------------------------------------------------------------------
  // Adaptive-compaction decision (same heuristic as count_triplet's wrapper)
  // ----------------------------------------------------------------------------
  // When the attached edge mask is heavy (few edges live), the streaming intersection kernels
  // pay a per-element mask check in the hot loop. Build a compact CSR up-front so the kernels
  // run mask-free.
  //
  // TODO: expose a runtime knob (env var `DECREMENT_TRIPLET_COMPACT`, mirroring the planned
  // `COUNT_TRIPLET_COMPACT` knob in count_triplet) with modes
  // {"adaptive" (default), "off", "force", "threshold=<float>"} for A/B benchmarking.
  constexpr double compaction_threshold = 0.5;

  auto edge_mask_view = graph_view.edge_mask_view();

  bool const _dbg = cugraph::detail::triplet_debug_enabled();

  bool do_compaction = false;
  size_t total_edges = 0;
  size_t total_live  = 0;
  if (_dbg) handle.get_stream().synchronize();
  auto _t_dec_decision_start =
    _dbg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (edge_mask_view) {
    for (size_t i = 0; i < graph_view.number_of_local_edge_partitions(); ++i) {
      auto ep = edge_partition_device_view_t<vertex_t, edge_t, GraphViewType::is_multi_gpu>(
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
      auto _t_dec_decision_end = std::chrono::steady_clock::now();
      fprintf(stderr,
              "      [peel/dec] adaptive_compact_check: %.3f ms (edges=%zu live=%zu live_frac=%.3f compact=%s)\n",
              std::chrono::duration<double, std::milli>(_t_dec_decision_end - _t_dec_decision_start)
                .count(),
              total_edges,
              total_live,
              live_fraction,
              do_compaction ? "yes" : "no");
    }
  } else if (_dbg) {
    handle.get_stream().synchronize();
    auto _t_dec_decision_end = std::chrono::steady_clock::now();
    fprintf(stderr,
            "      [peel/dec] adaptive_compact_check: %.3f ms (no mask, compact=no)\n",
            std::chrono::duration<double, std::milli>(_t_dec_decision_end - _t_dec_decision_start)
              .count());
  }

  // Both the all-edges and caller-edges overloads have the same trailing-defaults arity; bind to
  // the caller-edges overload below by passing the vertex_pair iterators positionally (and the
  // explicit template parameters disambiguate at the type level).
  if (!do_compaction) {
    detail::dodg_write_slot_canonicalizer_t<vertex_t, edge_t> canonicalizer{
      offsets_ptr, indices_ptr, out_degrees};

    if (_dbg) handle.get_stream().synchronize();
    auto _t_dec_triplet_start =
      _dbg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto [out_srcs, out_dsts, out_vals] =
      detail::transform_reduce_triplet_of_minor_nbr_intersection_of_e_endpoints_by_e_edge_list<
        GraphViewType,
        decltype(src_dummy_view),
        decltype(dst_dummy_view),
        EdgeValueInputWrapper,
        decltype(op),
        WeakEdgelistIterator,
        edge_t,
        decltype(canonicalizer)>(handle,
                                 graph_view,
                                 weak_edgelist_first,
                                 weak_edgelist_last,
                                 src_dummy_view,
                                 dst_dummy_view,
                                 edge_value_input,
                                 op,
                                 edge_t{0},
                                 std::make_optional(counts),
                                 do_expensive_check,
                                 canonicalizer);
    if (_dbg) {
      handle.get_stream().synchronize();
      auto _t_dec_triplet_end = std::chrono::steady_clock::now();
      fprintf(stderr,
              "      [peel/dec] triplet_primitive (no-compact): %.3f ms\n",
              std::chrono::duration<double, std::milli>(_t_dec_triplet_end - _t_dec_triplet_start)
                .count());
    }
    if constexpr (GraphViewType::is_multi_gpu) {
      if (_dbg) {
        auto _t_dec_scatter_start = std::chrono::steady_clock::now();
        detail::scatter_triples_into_counts<GraphViewType>(
          handle, graph_view, out_srcs, out_dsts, out_vals, counts);
        handle.get_stream().synchronize();
        auto _t_dec_scatter_end = std::chrono::steady_clock::now();
        fprintf(stderr,
                "      [peel/dec] scatter_results (MG): %.3f ms\n",
                std::chrono::duration<double, std::milli>(_t_dec_scatter_end - _t_dec_scatter_start)
                  .count());
      } else {
        detail::scatter_triples_into_counts<GraphViewType>(
          handle, graph_view, out_srcs, out_dsts, out_vals, counts);
      }
    }
    return;
  }

  // Compaction path. Currently SG-only; MG falls back to the no-compaction path above. The MG
  // synthetic-graph_view construction is implementable (via the public `partition_t<vertex_t>`
  // ctor + handle subcomms; same as in count_triplet) but is deferred until there is an MG
  // K-truss workload.
  // TODO(MG compaction): mirror the SG branch below for MG using the partition_t public ctor.
  if constexpr (GraphViewType::is_multi_gpu) {
    detail::dodg_write_slot_canonicalizer_t<vertex_t, edge_t> canonicalizer{
      offsets_ptr, indices_ptr, out_degrees};
    auto [out_srcs, out_dsts, out_vals] =
      detail::transform_reduce_triplet_of_minor_nbr_intersection_of_e_endpoints_by_e_edge_list<
        GraphViewType,
        decltype(src_dummy_view),
        decltype(dst_dummy_view),
        EdgeValueInputWrapper,
        decltype(op),
        WeakEdgelistIterator,
        edge_t,
        decltype(canonicalizer)>(handle,
                                 graph_view,
                                 weak_edgelist_first,
                                 weak_edgelist_last,
                                 src_dummy_view,
                                 dst_dummy_view,
                                 edge_value_input,
                                 op,
                                 edge_t{0},
                                 std::make_optional(counts),
                                 do_expensive_check,
                                 canonicalizer);
    detail::scatter_triples_into_counts<GraphViewType>(
      handle, graph_view, out_srcs, out_dsts, out_vals, counts);
    return;
  } else {
    // SG compaction (perf-optimized for K-truss peel where `counts` already exists in ORIGINAL
    // CSR space and is keyed by DODG-canonical original offset):
    //   1. Build compact CSR (mask folded in) so the streaming kernels avoid per-element mask
    //      checks during intersection walks.
    //   2. Construct synthetic compact `graph_view_t` aliasing the compact buffers, no mask.
    //   3. Use a `dodg_compact_to_original_canonicalizer_t` that maps each iteration-found
    //      COMPACT slot directly to the DODG-canonical ORIGINAL offset (via c_map indirection +
    //      a binary search on the compact CSR when the iter direction is non-DODG).
    //   4. Pass the caller's ORIGINAL `counts` buffer as `external_accumulators`. The primitive
    //      atomic-adds straight into the right original-CSR slots — no per-call `compact_counts`
    //      buffer, no compact→original scatter pass (which cost ~60-80 ms / iter on dense-core
    //      configs).
    auto edge_partition = edge_partition_device_view_t<vertex_t, edge_t, false>(
      graph_view.local_edge_partition_view(size_t{0}));
    auto edge_partition_e_mask = std::make_optional<
      detail::edge_partition_edge_property_device_view_t<edge_t, uint32_t const*, bool>>(
      *edge_mask_view, 0);
    uint32_t const* mask_ptr = (*edge_partition_e_mask).value_first();

    if (_dbg) handle.get_stream().synchronize();
    auto _t_dec_compact_build_start =
      _dbg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto compact = detail::build_compact_csr_per_partition<vertex_t, edge_t, false>(
      handle, edge_partition, mask_ptr);
    if (_dbg) {
      handle.get_stream().synchronize();
      auto _t_dec_compact_build_end = std::chrono::steady_clock::now();
      fprintf(stderr,
              "      [peel/dec] compact_csr_build: %.3f ms\n",
              std::chrono::duration<double, std::milli>(_t_dec_compact_build_end -
                                                        _t_dec_compact_build_start)
                .count());
    }

    graph_view_t<vertex_t, edge_t, false, false> compact_view(
      raft::device_span<edge_t const>(compact.offsets.data(), compact.offsets.size()),
      raft::device_span<vertex_t const>(compact.indices.data(), compact.indices.size()),
      graph_view_meta_t<vertex_t, edge_t, false, false>{
        graph_view.number_of_vertices(),
        compact.num_compact,
        graph_properties_t{graph_view.is_symmetric(), graph_view.is_multigraph()},
        std::nullopt,
        std::nullopt});

    detail::dodg_compact_to_original_canonicalizer_t<vertex_t, edge_t> compact_canonicalizer{
      compact.offsets.data(),
      compact.indices.data(),
      compact.c_map.data(),
      out_degrees};

    if (_dbg) handle.get_stream().synchronize();
    auto _t_dec_triplet_c_start =
      _dbg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto [out_srcs, out_dsts, out_vals] =
      detail::transform_reduce_triplet_of_minor_nbr_intersection_of_e_endpoints_by_e_edge_list<
        graph_view_t<vertex_t, edge_t, false, false>,
        decltype(src_dummy_view),
        decltype(dst_dummy_view),
        decltype(edge_dummy_view),
        decltype(op),
        WeakEdgelistIterator,
        edge_t,
        decltype(compact_canonicalizer)>(handle,
                                          compact_view,
                                          weak_edgelist_first,
                                          weak_edgelist_last,
                                          src_dummy_view,
                                          dst_dummy_view,
                                          edge_dummy_view,
                                          op,
                                          edge_t{0},
                                          std::make_optional(counts),
                                          do_expensive_check,
                                          compact_canonicalizer);
    if (_dbg) {
      handle.get_stream().synchronize();
      auto _t_dec_triplet_c_end = std::chrono::steady_clock::now();
      fprintf(stderr,
              "      [peel/dec] triplet_primitive (compact): %.3f ms\n",
              std::chrono::duration<double, std::milli>(_t_dec_triplet_c_end - _t_dec_triplet_c_start)
                .count());
    }

    // SG with the compaction path: external_accumulator caught all three legs at the canonical
    // ORIGINAL offsets (the compact-to-original canonicalizer), so out_* are size 0. No scatter.
    static_cast<void>(out_srcs);
    static_cast<void>(out_dsts);
    static_cast<void>(out_vals);
  }
}

}  // namespace cugraph
