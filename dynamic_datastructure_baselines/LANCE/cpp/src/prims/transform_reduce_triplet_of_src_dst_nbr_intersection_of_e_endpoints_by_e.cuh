/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cugraph/detail/decompress_edge_partition.cuh>
#include <cugraph/edge_partition_device_view.cuh>
#include <cugraph/edge_partition_endpoint_property_device_view.cuh>
#include <cugraph/edge_src_dst_property.hpp>
// NOTE: <cugraph/export.hpp> is intentionally not included here. The
// `CUGRAPH_EXPORT` attribute on the namespace declaration is harmless for
// header-only template code, and cugraph's production tree does not provide
// the generated export.hpp. The namespace below is plain `cugraph`.
#include <cugraph/graph_view.hpp>
#include "prims/detail/nbr_intersection_triplet.cuh"
#include "prims/property_op_utils.cuh"
#include <cugraph/utilities/dataframe_buffer.hpp>
#include <cugraph/utilities/device_comm.hpp>
#include <cugraph/utilities/error.hpp>
#include "detail/graph_partition_utils.cuh"
#include <cugraph/utilities/host_scalar_comm.hpp>
#include <cugraph/utilities/mask_utils.cuh>
#include <cugraph/utilities/pool_free_hook.hpp>
#include <cugraph/utilities/triplet_debug.hpp>
#include <cugraph/utilities/shuffle_comm.cuh>
#include <cugraph/partition_manager.hpp>
#include "prims/kv_store.cuh"
#include "utilities/collect_comm.cuh"

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/atomic>
#include <cuda/functional>
#include <cuda/std/optional>
#include <cuda/std/tuple>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/distance.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/merge.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <vector>

namespace cugraph {

namespace detail {

// Counts how many times the operator is invoked (one per common neighbor). Used in multi-GPU to
// size the buffer of remote (v1, w) contributions before the accumulating pass.
template <typename vertex_t, typename edge_t>
struct count_intersections_op_t {
  size_t* count{nullptr};

  template <typename EdgeProperty0, typename EdgeProperty1>
  __device__ void operator()(
    vertex_t, vertex_t, vertex_t, edge_t, edge_t, edge_t, EdgeProperty0, EdgeProperty1, size_t) const
  {
    cuda::atomic_ref<size_t, cuda::thread_scope_device> counter(*count);
    counter.fetch_add(size_t{1}, cuda::memory_order_relaxed);
  }
};

// Reads a supporting edge's property value at the given local edge offset, or returns
// cuda::std::nullopt when no edge property is carried (the base pointer is void*).
template <typename EdgeProperty, typename edge_t>
__device__ auto nbr_intersection_get_e_property(EdgeProperty e_property, edge_t offset)
{
  if constexpr (std::is_same_v<EdgeProperty, void*>) {
    return cuda::std::nullopt;
  } else {
    return e_property[offset];
  }
}

// Multi-GPU only: compute the GPU that owns an edge from a (src, dst, value) triplet. The triplet
// is shuffled as a single value buffer, so the GPU-id operator reads the endpoints out of the
// triplet's first two elements.
template <typename vertex_t>
struct compute_gpu_id_from_edge_endpoints_in_triplet_t {
  compute_gpu_id_from_int_edge_endpoints_t<vertex_t> base{};

  template <typename TripletType>
  __device__ int operator()(TripletType triplet) const
  {
    return base(cuda::std::get<0>(triplet), cuda::std::get<1>(triplet));
  }
};

// Locally-inlined copy of `compute_local_edge_partition_id_t` from
// `per_v_pair_transform_dst_nbr_intersection.cuh`. We can't directly include that header here
// because cugraph already has a parallel header
// (`transform_reduce_dst_nbr_intersection_of_e_endpoints_by_v.cuh`) that defines other utilities
// (`compute_chunk_id_t`, `call_intersection_op_t`) in the same `cugraph::detail` namespace, and
// many K-truss / triplet-callers transitively pull in both — colliding at definition time. Putting
// this small functor under `cugraph::detail::triplet_streaming` keeps the triplet primitive
// self-contained and avoids reintroducing the symbol collision.
namespace triplet_streaming {

template <typename VertexPairIterator>
struct compute_local_edge_partition_id_t {
  using vertex_t = typename std::tuple_element<
    0, typename thrust::iterator_traits<VertexPairIterator>::value_type>::type;

  VertexPairIterator vertex_pair_first{};
  size_t num_local_edge_partitions{};
  raft::device_span<vertex_t const> edge_partition_major_range_lasts{};

  __device__ int operator()(size_t i) const
  {
    auto major = cuda::std::get<0>(*(vertex_pair_first + i));
    return static_cast<int>(
      cuda::std::distance(edge_partition_major_range_lasts.begin(),
                          thrust::upper_bound(thrust::seq,
                                              edge_partition_major_range_lasts.begin(),
                                              edge_partition_major_range_lasts.end(),
                                              major)));
  }
};

}  // namespace triplet_streaming

// Default canonicalizer: identity. Returns the iteration-found CSR offset as-is. Used by callers
// (e.g. the all-edges init path) whose iteration already lands on the canonical write slot.
struct identity_write_slot_canonicalizer_t {
  template <typename Vertex, typename Edge>
  __device__ Edge operator()(Vertex, Vertex, Edge offset) const
  {
    return offset;
  }
};

// Called by detail::nbr_intersection once per common neighbor w of a pair (v0, v1). Evaluates the
// user operator and adds its returned values to the per-edge accumulator at the (v0, v1), (v0, w)
// and (v1, w) edge offsets. The (v0, v1) and (v0, w) edges are local; (v1, w) is local in
// single-GPU and may be remote in multi-GPU. Accumulation uses cuda::atomic_ref<T>::fetch_add, so T
// must be a scalar arithmetic type; a tuple T would instead use cugraph::atomic_add (element-wise).
// See the @tparam T note on the public API.
//
// `WriteSlotCanonicalizer` is a device functor `(v0, v1, iter_offset) -> canonical_offset` invoked
// before each atomic write so callers can redirect a non-canonical iteration-found CSR slot to the
// canonical write slot (e.g. K-truss peel needs DODG-canonical slots while the intersection itself
// walks an undirected mask). Defaults to identity so init / Jaccard / any caller whose iteration
// already lands on the canonical slot pays no extra cost.
template <typename GraphViewType,
          typename EdgePartitionSrcValueInputWrapper,
          typename EdgePartitionDstValueInputWrapper,
          typename IntersectionOp,
          typename T,
          typename AccumulatorIterator,
          typename WriteSlotCanonicalizer = identity_write_slot_canonicalizer_t>
struct accumulate_triplet_op_t {
  using vertex_t = typename GraphViewType::vertex_type;
  using edge_t   = typename GraphViewType::edge_type;

  edge_partition_device_view_t<vertex_t, edge_t, GraphViewType::is_multi_gpu> edge_partition{};
  EdgePartitionSrcValueInputWrapper edge_partition_src_value_input{};
  EdgePartitionDstValueInputWrapper edge_partition_dst_value_input{};
  IntersectionOp intersection_op{};
  AccumulatorIterator accumulator{};
  T identity{};
  WriteSlotCanonicalizer canonicalize{};

  // Multi-GPU only. The pairs are broadcast across minor_comm (so a rank processes pairs whose v1
  // lies outside its minor slice), therefore:
  // - the base (v0, v1) value is accumulated per broadcast-pair index here (v0 is local but the
  //   (v0, v1) edge is not local to this rank), and summed across ranks by the post-loop reduction;
  // - the (v1, w) edge may be owned by another rank, so it is appended (keyed by the vertices) for
  //   the bulk shuffle instead of a local atomic.
  // Both are unused in single-GPU.
  T* per_pair_values{nullptr};
  vertex_t* remote_srcs{nullptr};
  vertex_t* remote_dsts{nullptr};
  T* remote_values{nullptr};
  size_t* remote_count{nullptr};

  // Multi-GPU memory optimization (opt-in). When non-null, the (v1, w) leg does not append to the
  // remote_* buffers; instead it atomic-adds into a dense accumulator indexed by the gathered
  // neighbor position `v1_w_edge_offset` (the index into major_nbr_indices). Repeated (v1, w) fold
  // into one slot, so no duplicates are materialized and no counting/dedup pass is needed. The
  // caller sizes this to major_nbr_indices.size() and reconstructs (v1, w) from the gathered CSR.
  T* remote_acc{nullptr};

  // Total-count fast path (single-GPU, base-edge-only). When true, the nbr-intersection dispatch
  // routes to the lean kernels (no dedup-run / duplicate-run / functor overhead; direct base-edge
  // atomic). Set from `count_triplet`'s `base_edge_only`. Read in launch_all via a member detector.
  bool lean{false};

  template <typename EdgeProperty0, typename EdgeProperty1>
  __device__ void operator()(vertex_t v0,
                             vertex_t v1,
                             vertex_t w,
                             edge_t v0_v1_edge_offset,
                             edge_t v0_w_edge_offset,
                             edge_t v1_w_edge_offset,
                             EdgeProperty0 v0_e_property,
                             EdgeProperty1 v1_e_property,
                             size_t pair_idx) const
  {
    auto major_offset = edge_partition.major_offset_from_major_nocheck(v0);
    auto minor_offset = edge_partition.minor_offset_from_minor_nocheck(v1);
    auto src          = GraphViewType::is_storage_transposed ? v1 : v0;
    auto dst          = GraphViewType::is_storage_transposed ? v0 : v1;
    auto src_offset   = GraphViewType::is_storage_transposed ? minor_offset : major_offset;
    auto dst_offset   = GraphViewType::is_storage_transposed ? major_offset : minor_offset;

    // Compute canonical write slots once, here. Pass them to the user op so K-truss-style ops
    // that need DODG-canonical offsets for ancillary lookups (e.g. weak_bitmask) can reuse the
    // results instead of re-deriving them via redundant binary searches. With identity
    // canonicalizer the compiler folds these to the iter offsets.
    auto v0_v1_canonical_off = canonicalize(v0, v1, v0_v1_edge_offset);
    auto v0_w_canonical_off  = canonicalize(v0, w, v0_w_edge_offset);
    auto v1_w_canonical_off  = canonicalize(v1, w, v1_w_edge_offset);

    // Supporting-edge property values for (v0, w) and (v1, w) (cuda::std::nullopt when no edge
    // property is requested), passed to the user operator alongside the endpoint vertex properties.
    auto result = intersection_op(src,
                                  dst,
                                  edge_partition_src_value_input.get(src_offset),
                                  edge_partition_dst_value_input.get(dst_offset),
                                  w,
                                  nbr_intersection_get_e_property(v0_e_property, v0_w_edge_offset),
                                  nbr_intersection_get_e_property(v1_e_property, v1_w_edge_offset),
                                  v0_v1_canonical_off,
                                  v0_w_canonical_off,
                                  v1_w_canonical_off);
    auto edge_value       = cuda::std::get<0>(result);
    auto supporting_value = cuda::std::get<1>(result);

    // The accumulator is indexed by local CSR edge offset, so a contribution can use it only if its
    // edge lands in this partition. (v0, w) always does (w was found by walking v0's local
    // adjacency, so w is in this minor slice). (v0, v1) may not: after the minor_comm broadcast v1
    // can lie outside this minor slice, so its base goes to the per-pair buffer. (v1, w) is keyed on
    // v1, generally not a local major, so it goes to the remote buffer.

    // Base edge (v0, v1).
    if constexpr (GraphViewType::is_multi_gpu) {
      // Accumulate per broadcast-pair index; the per-rank partials are summed at the owner by the
      // post-loop shuffle + reduce. Indexed by pair_idx, not by CSR offset, so the canonicalizer
      // does not apply here.
      cuda::atomic_ref<T, cuda::thread_scope_device> base_ref(per_pair_values[pair_idx]);
      base_ref.fetch_add(edge_value, cuda::memory_order_relaxed);
    } else {
      cuda::atomic_ref<T, cuda::thread_scope_device> v0_v1_ref(accumulator[v0_v1_canonical_off]);
      v0_v1_ref.fetch_add(edge_value, cuda::memory_order_relaxed);
    }

    // Skip the supporting contribution when it is the additive identity: it is a no-op locally and
    // (in multi-GPU) avoids buffering/shuffling an identity contribution for no effect.
    if (supporting_value != identity) {
      // (v0, w) is a local edge (v0 is a local major and w lies in this rank's minor slice).
      cuda::atomic_ref<T, cuda::thread_scope_device> v0_w_ref(accumulator[v0_w_canonical_off]);
      v0_w_ref.fetch_add(supporting_value, cuda::memory_order_relaxed);
      if constexpr (GraphViewType::is_multi_gpu) {
        if (remote_acc != nullptr) {
          // Dense-accumulator path (opt-in): fold the (v1, w) contribution into the gathered-CSR
          // slot. `v1_w_edge_offset` is the position of (v1, w) in major_nbr_indices, so repeated
          // contributions to the same edge sum in place (no duplicates, no counting/dedup pass).
          cuda::atomic_ref<T, cuda::thread_scope_device> acc_ref(remote_acc[v1_w_edge_offset]);
          acc_ref.fetch_add(supporting_value, cuda::memory_order_relaxed);
        } else {
          // (v1, w) may be owned by another rank; append it for the bulk shuffle. Keyed by vertex
          // pair (v1, w), so canonicalization is the caller's responsibility on the receiving side.
          cuda::atomic_ref<size_t, cuda::thread_scope_device> counter(*remote_count);
          auto pos           = counter.fetch_add(size_t{1}, cuda::memory_order_relaxed);
          remote_srcs[pos]   = v1;
          remote_dsts[pos]   = w;
          remote_values[pos] = supporting_value;
        }
      } else {
        cuda::atomic_ref<T, cuda::thread_scope_device> v1_w_ref(accumulator[v1_w_canonical_off]);
        v1_w_ref.fetch_add(supporting_value, cuda::memory_order_relaxed);
      }
    }
  }

};

// Shared per-partition core for the by_e primitive, used by both the all-edges overload and the
// caller-supplied-edge-list overload. Given this partition's (majors, minors) pairs, it broadcasts
// them across minor_comm (multi-GPU), runs the count + accumulate passes of nbr_intersection, routes
// each common-neighbor contribution into one of the three buffers (edge_accumulator / per_pair_buffer
// / remote_*), and appends this partition's (src, dst, value) triplets to agg_*.
template <typename GraphViewType,
          typename EdgeSrcValueInputWrapper,
          typename EdgeDstValueInputWrapper,
          typename EdgeValueInputWrapper,
          typename IntersectionOp,
          typename T,
          typename WriteSlotCanonicalizer = identity_write_slot_canonicalizer_t>
// `external_accumulator` (default nullptr) is a cuGraph-side extension: when non-null, the
// per-partition core writes the (v0, w) contributions (and in single-GPU also (v0, v1) and
// (v1, w)) into this caller-provided buffer instead of an internally allocated one, AND skips
// the stream-compact step that turns the accumulator into (src, dst, value) triples.
// The buffer must be sized to `edge_partition.number_of_edges()` and zero-initialized.
// The upstream version of this primitive does not expose this parameter (returns the
// materialized triples as usual).
// FIXME: when the user op returns the same constant per common neighbor (e.g. triangle
// counting where edge_value is always +1), the per-triangle `fetch_add` on the (v0, v1) leg
// could be replaced by a thread-local count + one atomic per pair (the "explorer-compact" trick).
// If profiling shows the (v0, v1) leg is a bottleneck on dense-core workloads, revise here.
// Note: `majors_input` / `minors_input` are views — caller owns the storage and must keep it
// alive until this returns. Used to be `rmm::device_uvector` by-value; switched to spans so the
// all-edges overload can alias `edge_partition.indices()` for `minors` in the no-mask case
// instead of paying an O(E) `thrust::copy` setup (stage2 explorer-compact equivalent: gap #3).
// For multi-GPU with `minor_comm.size() > 1` the per-partition core internally allocates owned
// allgather buffers and redirects to those (see the `if constexpr (multi_gpu)` block below).
void accumulate_triplets_for_partition(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  size_t i,
  raft::device_span<typename GraphViewType::vertex_type const> majors_input,
  raft::device_span<typename GraphViewType::vertex_type const> minors_input,
  EdgeSrcValueInputWrapper edge_src_value_input,
  EdgeDstValueInputWrapper edge_dst_value_input,
  EdgeValueInputWrapper edge_value_input,
  IntersectionOp intersection_op,
  T init,
  rmm::device_uvector<typename GraphViewType::vertex_type>& agg_srcs,
  rmm::device_uvector<typename GraphViewType::vertex_type>& agg_dsts,
  dataframe_buffer_type_t<T>& agg_values,
  T* external_accumulator                = nullptr,
  WriteSlotCanonicalizer write_slot_canonicalizer = WriteSlotCanonicalizer{},
  bool use_dense_remote_accumulator               = false,
  bool lean                                       = false)
{
  using vertex_t = typename GraphViewType::vertex_type;
  using edge_t   = typename GraphViewType::edge_type;
  using weight_t = float;  // dummy

  // Coarse per-stage wall-clock timers (TRIPLET_DEBUG=1 and TRIPLET_STAGE_TIMERS=1). Each stamp
  // syncs the stream so the elapsed time is real GPU work — gated so production runs pay no sync tax.
  bool const _stage_timers = cugraph::detail::triplet_debug_enabled() &&
                             (std::getenv("TRIPLET_STAGE_TIMERS") != nullptr);
  int const _stage_rank    = GraphViewType::is_multi_gpu ? handle.get_comms().get_rank() : 0;
  auto _stage_prev         = std::chrono::steady_clock::now();
  auto _stage              = [&](char const* label, size_t n) {
    if (!_stage_timers) return;
    handle.get_stream().synchronize();
    auto _now      = std::chrono::steady_clock::now();
    double const ms = std::chrono::duration<double, std::milli>(_now - _stage_prev).count();
    fprintf(stderr, "[STAGE rank %d] part=%zu %s: %.1f ms (n=%zu)\n", _stage_rank, i, label, ms, n);
    _stage_prev = _now;
  };

  // The dense-accumulator remote path is multi-GPU only (single-GPU has no remote (v1, w) leg).
  bool const dense_remote = use_dense_remote_accumulator && GraphViewType::is_multi_gpu;

  // Edge-property device view for the supporting edges (dummy when no edge property is requested).
  using edge_partition_e_input_device_view_t = std::conditional_t<
    std::is_same_v<typename EdgeValueInputWrapper::value_type, cuda::std::nullopt_t>,
    detail::edge_partition_edge_dummy_property_device_view_t<vertex_t>,
    detail::edge_partition_edge_property_device_view_t<
      edge_t,
      typename EdgeValueInputWrapper::value_iterator,
      typename EdgeValueInputWrapper::value_type>>;

  using edge_partition_src_input_device_view_t = std::conditional_t<
    std::is_same_v<typename EdgeSrcValueInputWrapper::value_type, cuda::std::nullopt_t>,
    detail::edge_partition_endpoint_dummy_property_device_view_t<vertex_t>,
    detail::edge_partition_endpoint_property_device_view_t<
      vertex_t,
      typename EdgeSrcValueInputWrapper::value_iterator,
      typename EdgeSrcValueInputWrapper::value_type>>;
  using edge_partition_dst_input_device_view_t = std::conditional_t<
    std::is_same_v<typename EdgeDstValueInputWrapper::value_type, cuda::std::nullopt_t>,
    detail::edge_partition_endpoint_dummy_property_device_view_t<vertex_t>,
    detail::edge_partition_endpoint_property_device_view_t<
      vertex_t,
      typename EdgeDstValueInputWrapper::value_iterator,
      typename EdgeDstValueInputWrapper::value_type>>;

  auto edge_mask_view = graph_view.edge_mask_view();

    // Debug helper: check KTRUSS_DEBUG_TIMING for prints inside accumulate_triplets_for_partition
    bool const _kdbg = []() {
      auto* e = std::getenv("KTRUSS_DEBUG_TIMING");
      return e != nullptr && e[0] == '1';
    }();
    int const _krank = GraphViewType::is_multi_gpu ? handle.get_comms().get_rank() : 0;
    auto _kprint = [&](char const* msg) {
      if (!_kdbg) return;
      handle.get_stream().synchronize();
      fprintf(stderr, "      [ACCUM_DBG rank=%d part=%zu] %s\n", _krank, i, msg);
      fflush(stderr);
    };
    auto _kbarrier = [&](char const* msg) {
      if (!_kdbg) return;
      handle.get_stream().synchronize();
      if constexpr (GraphViewType::is_multi_gpu) { handle.get_comms().barrier(); }
      fprintf(stderr, "      [ACCUM_DBG rank=%d part=%zu] %s (barrier)\n", _krank, i, msg);
      fflush(stderr);
    };

    _kprint("ENTER accumulate_triplets_for_partition");
    cugraph::detail::mem_track(("accum: part=" + std::to_string(i) + " ENTER").c_str(), _krank);

    // retrieve the i-th local edge partition
    auto edge_partition =
      edge_partition_device_view_t<vertex_t, edge_t, GraphViewType::is_multi_gpu>(
        graph_view.local_edge_partition_view(i));
    // retrieve the i-th edge mask (optional)
    auto edge_partition_e_mask =
      edge_mask_view
        ? std::make_optional<
            detail::edge_partition_edge_property_device_view_t<edge_t, uint32_t const*, bool>>(
            *edge_mask_view, i)
        : std::nullopt;

    edge_partition_src_input_device_view_t edge_partition_src_value_input{};
    edge_partition_dst_input_device_view_t edge_partition_dst_value_input{};
    if constexpr (GraphViewType::is_storage_transposed) {
      edge_partition_src_value_input = edge_partition_src_input_device_view_t(edge_src_value_input);
      edge_partition_dst_value_input =
        edge_partition_dst_input_device_view_t(edge_dst_value_input, i);
    } else {
      edge_partition_src_value_input =
        edge_partition_src_input_device_view_t(edge_src_value_input, i);
      edge_partition_dst_value_input = edge_partition_dst_input_device_view_t(edge_dst_value_input);
    }

    // This partition's supporting-edge property view (for v0's local edges and, in single-GPU, v1's).
    auto edge_partition_e_value_input = edge_partition_e_input_device_view_t(edge_value_input, i);
    // Multi-GPU: a vertex's neighbors are split across the minor_comm row, so broadcast this
    // partition's (major, minor) pairs across minor_comm. Each rank then intersects every pair
    // against its own slice and finds a partial; the partials are summed at the owner later.
    // detail::nbr_intersection requires sorted input pairs.
    // Active (majors, minors) views; redirected below to owned allgather buffers in MG when the
    // minor_comm spans more than one rank.
    auto majors_view = majors_input;
    auto minors_view = minors_input;
    rmm::device_uvector<vertex_t> rx_majors_owned(size_t{0}, handle.get_stream());
    rmm::device_uvector<vertex_t> rx_minors_owned(size_t{0}, handle.get_stream());

    if constexpr (GraphViewType::is_multi_gpu) {
      _kprint("before minor_comm allgather");
      auto& minor_comm = handle.get_subcomm(cugraph::partition_manager::minor_comm_name());
      if (minor_comm.get_size() > 1) {
        if (_kdbg) {
          fprintf(stderr, "      [ACCUM_DBG rank=%d part=%zu] minor_comm.size=%d majors_input.size=%zu\n",
            _krank, i, minor_comm.get_size(), majors_input.size());
          fflush(stderr);
        }
        auto rx_counts =
          host_scalar_allgather(minor_comm, majors_input.size(), handle.get_stream());
        std::vector<size_t> rx_displacements(rx_counts.size());
        std::exclusive_scan(
          rx_counts.begin(), rx_counts.end(), rx_displacements.begin(), size_t{0});
        auto aggregate_size = rx_displacements.back() + rx_counts.back();

        rx_majors_owned.resize(aggregate_size, handle.get_stream());
        rx_minors_owned.resize(aggregate_size, handle.get_stream());
        cugraph::device_allgatherv(
          minor_comm,
          majors_input.data(),
          rx_majors_owned.begin(),
          raft::host_span<size_t const>(rx_counts.data(), rx_counts.size()),
          raft::host_span<size_t const>(rx_displacements.data(), rx_displacements.size()),
          handle.get_stream());
        cugraph::device_allgatherv(
          minor_comm,
          minors_input.data(),
          rx_minors_owned.begin(),
          raft::host_span<size_t const>(rx_counts.data(), rx_counts.size()),
          raft::host_span<size_t const>(rx_displacements.data(), rx_displacements.size()),
          handle.get_stream());

        auto broadcast_pair_first =
          thrust::make_zip_iterator(rx_majors_owned.begin(), rx_minors_owned.begin());
        thrust::sort(handle.get_thrust_policy(),
                     broadcast_pair_first,
                     broadcast_pair_first + rx_majors_owned.size());

        majors_view = raft::device_span<vertex_t const>(rx_majors_owned.data(),
                                                         rx_majors_owned.size());
        minors_view = raft::device_span<vertex_t const>(rx_minors_owned.data(),
                                                         rx_minors_owned.size());
      }
      _kbarrier("after minor_comm allgather+sort");
      if (_kdbg) {
        fprintf(stderr, "      [ACCUM_DBG rank=%d part=%zu] majors_view.size=%zu after allgather\n",
          _krank, i, majors_view.size());
        fflush(stderr);
      }
    }

    auto vertex_pair_first = thrust::make_zip_iterator(majors_view.data(), minors_view.data());
    _stage("broadcast+sort", majors_view.size());
    _kprint("after broadcast+sort, before path selection");

    // Each common neighbor w of a pair (v0, v1) produces up to three (edge, value) contributions,
    // routed into one of three buffers by where the target edge lands:
    //   - edge_accumulator (-> compacted into local_*): dense, one slot per local CSR edge, indexed
    //     by edge offset. Holds contributions whose edge is in THIS partition: (v0, w) always; plus
    //     (v0, v1) and (v1, w) in single-GPU.
    //   - per_pair_buffer ("base"): multi-GPU only. One slot per broadcast pair for the (v0, v1)
    //     contribution, whose edge may lie outside this minor slice after the broadcast. Each rank's
    //     value is a cross-rank partial.
    //   - remote_* ("remote"): multi-GPU only. Buffered (v1, w) contributions whose edge is owned by
    //     another rank (v1 is generally not a local major).
    // All three are partials; the post-loop shuffle-to-owner + reduce_by_key combines them per edge.

    // edge_accumulator: sized to number_of_edges() (one slot per edge of this local partition).
    // If `external_accumulator` is non-null, we alias it instead of allocating internally; caller
    // is responsible for zero-initialization. The internal `edge_accumulator` is still declared
    // (size 0) to keep the type machinery happy when external_accumulator is null.
    bool const use_external_accumulator = (external_accumulator != nullptr);
    cugraph::detail::mem_track(("accum: part=" + std::to_string(i) + " before edge_accumulator alloc (ext=" + std::to_string(use_external_accumulator) + " n_edges=" + std::to_string(edge_partition.number_of_edges()) + ")").c_str(), _krank);
    auto edge_accumulator = allocate_dataframe_buffer<T>(
      use_external_accumulator ? size_t{0}
                               : static_cast<size_t>(edge_partition.number_of_edges()),
      handle.get_stream());
    cugraph::detail::mem_track(("accum: part=" + std::to_string(i) + " after edge_accumulator alloc").c_str(), _krank);
    if (!use_external_accumulator) {
      thrust::fill(handle.get_thrust_policy(),
                   get_dataframe_buffer_begin(edge_accumulator),
                   get_dataframe_buffer_end(edge_accumulator),
                   init);
    }

    uint32_t const* edge_mask =
      edge_partition_e_mask ? (*edge_partition_e_mask).value_first() : nullptr;

    auto accumulator_first =
      use_external_accumulator ? external_accumulator : get_dataframe_buffer_begin(edge_accumulator);

    // per_pair_buffer ("base"): one slot per broadcast pair (multi-GPU only).
    cugraph::detail::mem_track(("accum: part=" + std::to_string(i) + " before per_pair_buffer alloc (n=" + std::to_string(majors_view.size()) + ")").c_str(), _krank);
    auto per_pair_buffer = allocate_dataframe_buffer<T>(
      GraphViewType::is_multi_gpu ? majors_view.size() : size_t{0}, handle.get_stream());
    cugraph::detail::mem_track(("accum: part=" + std::to_string(i) + " after per_pair_buffer alloc").c_str(), _krank);
    thrust::fill(handle.get_thrust_policy(),
                 get_dataframe_buffer_begin(per_pair_buffer),
                 get_dataframe_buffer_end(per_pair_buffer),
                 init);

    // remote_* ("remote"): buffered (v1, w) contributions (multi-GPU only). This is the one triangle
    // leg multi-GPU must materialize: (v1, w) is owned by another rank and a remote edge cannot be
    // atomic-added, so these contributions are bulked here and shuffled to the owner (the (v0, v1)
    // and (v0, w) legs stay non-materialized). Bounded by the intersection count; size it with a
    // counting pass (count_intersections_op_t) first, since that count isn't known ahead.
    rmm::device_uvector<vertex_t> remote_srcs(size_t{0}, handle.get_stream());
    rmm::device_uvector<vertex_t> remote_dsts(size_t{0}, handle.get_stream());
    auto remote_vals = allocate_dataframe_buffer<T>(size_t{0}, handle.get_stream());
    rmm::device_scalar<size_t> remote_count(size_t{0}, handle.get_stream());

    // Dense-remote path state (opt-in, multi-GPU only): a gather-sized accumulator plus the gathered
    // CSR needed to reconstruct (v1, w) during compaction. Kept at function scope so it survives the
    // accumulate pass into the compaction step below.
    rmm::device_uvector<T> dense_remote_acc(size_t{0}, handle.get_stream());
    rmm::device_uvector<edge_t> gathered_offsets(size_t{0}, handle.get_stream());
    rmm::device_uvector<vertex_t> gathered_indices(size_t{0}, handle.get_stream());
    rmm::device_uvector<vertex_t> gathered_unique_majors(size_t{0}, handle.get_stream());
    // The map and gathered edge-property values from the dense-path sizing gather are retained so the
    // accumulate pass reuses them (one gather instead of two). offsets/indices/unique_majors above are
    // also reused by the compaction step after the accumulate pass.
    using gathered_e_value_t =
      std::conditional_t<std::is_same_v<typename EdgeValueInputWrapper::value_type,
                                        cuda::std::nullopt_t>,
                         std::byte,
                         typename EdgeValueInputWrapper::value_type>;
    std::unique_ptr<kv_store_t<vertex_t, vertex_t, false>> gathered_idx_map{};
    rmm::device_uvector<gathered_e_value_t> gathered_e_values(size_t{0}, handle.get_stream());

    if constexpr (GraphViewType::is_multi_gpu) {
      if (dense_remote) {
        cugraph::detail::mem_track(("accum: part=" + std::to_string(i) + " before DENSE gather").c_str(), _krank);
        auto [idx_map, offsets, indices, e_values, unique_majors] =
          detail::triplet_streaming::nbr_intersection_collect_second_nbrs(
            handle,
            graph_view,
            edge_value_input,
            vertex_pair_first,
            vertex_pair_first + majors_view.size());
        gathered_idx_map       = std::move(idx_map);
        gathered_e_values      = std::move(e_values);
        gathered_offsets       = std::move(offsets);
        gathered_indices       = std::move(indices);
        gathered_unique_majors = std::move(unique_majors);
        if (cugraph::detail::triplet_debug_enabled()) {
          fprintf(stderr,
                  "[PRIM rank %d] DENSE path: unique_majors=%zu gathered_indices=%zu (dense_acc=%.3f GiB)\n",
                  handle.get_comms().get_rank(),
                  gathered_unique_majors.size(),
                  gathered_indices.size(),
                  (gathered_indices.size() * sizeof(T)) / (1024.0 * 1024.0 * 1024.0));
        }
        dense_remote_acc.resize(gathered_indices.size(), handle.get_stream());
        thrust::fill(
          handle.get_thrust_policy(), dense_remote_acc.begin(), dense_remote_acc.end(), init);
        cugraph::detail::mem_track(("accum: part=" + std::to_string(i) + " after DENSE gather+acc (indices=" + std::to_string(gathered_indices.size()) + ")").c_str(), _krank);
        _stage("dense-sizing-gather", gathered_indices.size());
      } else {
        // The counting pass runs nbr_intersection twice (count, then accumulate); alternatives, both
        // traded away for exact, minimal sizing:
        //   - Over-allocate to the free upper bound Sum(min(deg(v0), deg(v1))) (min_degrees is
        //     already computed for kernel binning), single pass. Cost: large over-allocation on
        //     skewed graphs, undercutting the primitive's bounded-memory goal.
        //   - Speculative single pass with a guessed size + grow-and-retry on overflow. Cost: a full
        //     re-run when the guess is too small (atomics can't keep partial results), i.e. two
        //     passes plus wasted work in the worst case.
        rmm::device_scalar<size_t> match_count(size_t{0}, handle.get_stream());
        cugraph::detail::mem_track(("accum: part=" + std::to_string(i) + " before COUNT nbr_intersection").c_str(), _krank);
        _kbarrier("BEFORE count nbr_intersection");
        if (_kdbg) {
          fprintf(stderr, "      [ACCUM_DBG rank=%d part=%zu] count_nbr_intersection pairs=%zu\n",
            _krank, i, majors_view.size());
          fflush(stderr);
        }
        detail::triplet_streaming::nbr_intersection(handle,
                                 graph_view,
                                 edge_partition,
                                 edge_value_input,
                                 edge_partition_e_value_input,
                                 vertex_pair_first,
                                 vertex_pair_first + majors_view.size(),
                                 std::array<bool, 2>{true, true},
                                 count_intersections_op_t<vertex_t, edge_t>{match_count.data()},
                                 edge_mask);
        auto match_count_h = match_count.value(handle.get_stream());
        if (cugraph::detail::triplet_debug_enabled() || _kdbg) {
          fprintf(stderr,
                  "      [ACCUM_DBG rank %d part=%zu] MATERIALIZED count done: match_count=%zu (remote bufs=%.3f GiB)\n",
                  _krank,
                  i,
                  match_count_h,
                  (match_count_h * (2 * sizeof(vertex_t) + sizeof(T))) / (1024.0 * 1024.0 * 1024.0));
          fflush(stderr);
        }
        remote_srcs.resize(match_count_h, handle.get_stream());
        remote_dsts.resize(match_count_h, handle.get_stream());
        resize_dataframe_buffer(remote_vals, match_count_h, handle.get_stream());
        cugraph::detail::mem_track(("accum: part=" + std::to_string(i) + " after remote bufs resize (n=" + std::to_string(match_count_h) + ")").c_str(), _krank);
      }
    }

    cugraph::detail::mem_track(("accum: part=" + std::to_string(i) + " before ACCUMULATE nbr_intersection").c_str(), _krank);
    _kbarrier("BEFORE accumulate nbr_intersection");
    if (_kdbg) {
      fprintf(stderr, "      [ACCUM_DBG rank=%d part=%zu] accumulate_nbr_intersection pairs=%zu\n",
        _krank, i, majors_view.size());
      fflush(stderr);
    }
    detail::triplet_streaming::nbr_intersection(
      handle,
      graph_view,
      edge_partition,
      edge_value_input,
      edge_partition_e_value_input,
      vertex_pair_first,
      vertex_pair_first + majors_view.size(),
      std::array<bool, 2>{true, true},
      accumulate_triplet_op_t<GraphViewType,
                              edge_partition_src_input_device_view_t,
                              edge_partition_dst_input_device_view_t,
                              IntersectionOp,
                              T,
                              decltype(accumulator_first),
                              WriteSlotCanonicalizer>{
        edge_partition,
        edge_partition_src_value_input,
        edge_partition_dst_value_input,
        intersection_op,
        accumulator_first,
        init,
        write_slot_canonicalizer,
        get_dataframe_buffer_begin(per_pair_buffer),
        remote_srcs.data(),
        remote_dsts.data(),
        get_dataframe_buffer_begin(remote_vals),
        remote_count.data(),
        dense_remote ? dense_remote_acc.data() : static_cast<T*>(nullptr),
        lean},
      edge_mask,
      // Dense path: reuse the CSR already gathered for accumulator sizing so nbr_intersection skips
      // its internal gather. Non-dense / single-GPU pass nullptr + empty spans (internal gather runs).
      dense_remote ? gathered_idx_map.get() : nullptr,
      dense_remote
        ? raft::device_span<edge_t const>(gathered_offsets.data(), gathered_offsets.size())
        : raft::device_span<edge_t const>{},
      dense_remote
        ? raft::device_span<vertex_t const>(gathered_indices.data(), gathered_indices.size())
        : raft::device_span<vertex_t const>{},
      dense_remote ? raft::device_span<gathered_e_value_t const>(gathered_e_values.data(),
                                                                 gathered_e_values.size())
                   : raft::device_span<gathered_e_value_t const>{});
    _stage("accumulate(nbr_intersection)", majors_view.size());
    cugraph::detail::mem_track(("accum: part=" + std::to_string(i) + " after ACCUMULATE nbr_intersection").c_str(), _krank);
    _kbarrier("AFTER accumulate nbr_intersection");

    // Stream-compact the accumulator to (src, dst, value) triplets for the updated edges.
    // Indexed by CSR edge offset; dst(e) = indices[e], src(e) = major containing e (upper_bound on
    // offsets[]). Only non-init entries are kept.
    //
    // When `external_accumulator` is non-null (cuGraph-side extension), the caller owns the
    // accumulator buffer and consumes it directly; this stream-compact step is SKIPPED — local_*
    // stays empty so only base_* / remote_* contributions get appended to agg_* (single-GPU
    // produces no agg_* contributions in that case; multi-GPU still has base_* + remote_* to
    // shuffle).
    auto num_partition_edges = static_cast<size_t>(edge_partition.number_of_edges());
    auto offsets_ptr         = edge_partition.offsets();
    auto indices_ptr         = edge_partition.indices();
    // Number of CSR/DCSR "major index" slots (offsets[] has num_major_idx + 1 entries). For a
    // hypersparse (DCSR) edge partition -- which cuGraph uses at higher GPU counts -- this is the
    // dense major count plus the number of non-zero-degree hypersparse majors, NOT
    // major_range_size(). The hypersparse majors' real vertex ids live in dcs_nzd_vertices and must
    // be resolved via major_from_major_idx_nocheck (below); the previous code used
    // `major_range_first + position`, which assumes plain CSR and mislabels hypersparse-major edges
    // (their triangle contributions get attributed to the wrong src), producing wrong results at 8+
    // GPUs. offsets_ptr + major_range_size() + 1 would also overrun the (shorter) DCSR offsets array.
    edge_t num_major_idx =
      edge_partition.major_hypersparse_first()
        ? (static_cast<edge_t>(*edge_partition.major_hypersparse_first() -
                               edge_partition.major_range_first()) +
           static_cast<edge_t>(edge_partition.dcs_nzd_vertex_count().value_or(vertex_t{0})))
        : static_cast<edge_t>(edge_partition.major_range_size());

    auto num_updated = use_external_accumulator
      ? size_t{0}
      : static_cast<size_t>(thrust::count_if(
          handle.get_thrust_policy(),
          accumulator_first,
          accumulator_first + num_partition_edges,
          cuda::proclaim_return_type<bool>([init] __device__(auto v) { return v != init; })));

    cugraph::detail::mem_track(("accum: part=" + std::to_string(i) + " before local_srcs/dsts alloc (n=" + std::to_string(num_updated) + ")").c_str(), _krank);
    rmm::device_uvector<vertex_t> local_srcs(num_updated, handle.get_stream());
    rmm::device_uvector<vertex_t> local_dsts(num_updated, handle.get_stream());
    auto local_vals = allocate_dataframe_buffer<T>(num_updated, handle.get_stream());
    cugraph::detail::mem_track(("accum: part=" + std::to_string(i) + " after local_srcs/dsts/vals alloc").c_str(), _krank);

    auto src_first = thrust::make_transform_iterator(
      thrust::make_counting_iterator(edge_t{0}),
      cuda::proclaim_return_type<vertex_t>(
        [offsets_ptr, num_major_idx, edge_partition] __device__(edge_t e) {
          auto it =
            thrust::upper_bound(thrust::seq, offsets_ptr, offsets_ptr + num_major_idx + 1, e);
          auto major_idx = static_cast<vertex_t>(thrust::distance(offsets_ptr, it) - edge_t{1});
          // DCSR-aware: maps dense idx -> major_range_first + idx, hypersparse idx -> dcs_nzd_vertices.
          return edge_partition.major_from_major_idx_nocheck(major_idx);
        }));
    auto dst_first = thrust::make_transform_iterator(
      thrust::make_counting_iterator(edge_t{0}),
      cuda::proclaim_return_type<vertex_t>(
        [indices_ptr] __device__(edge_t e) { return indices_ptr[e]; }));
    auto input_first  = thrust::make_zip_iterator(src_first, dst_first, accumulator_first);
    auto output_first = thrust::make_zip_iterator(
      local_srcs.begin(), local_dsts.begin(), get_dataframe_buffer_begin(local_vals));

    if (!use_external_accumulator) {
      thrust::copy_if(handle.get_thrust_policy(),
                      input_first,
                      input_first + num_partition_edges,
                      accumulator_first,
                      output_first,
                      cuda::proclaim_return_type<bool>([init] __device__(auto v) { return v != init; }));
    } else {
      // Suppress unused-variable warnings on input_first / output_first / src_first / dst_first
      // in the external_accumulator path.
      static_cast<void>(input_first);
      static_cast<void>(output_first);
      static_cast<void>(src_first);
      static_cast<void>(dst_first);
    }
    _stage("compaction", num_updated);
    _kprint("after compaction");
    if (_kdbg) {
      fprintf(stderr, "      [ACCUM_DBG rank=%d part=%zu] num_updated=%zu\n", _krank, i, num_updated);
      fflush(stderr);
    }

    // Append this partition's local contributions, plus (in multi-GPU) the buffered remote
    // (v1, w) contributions, to the aggregate buffers. They are combined after the loop. Appending
    // (instead of overwriting result_*) is required because a rank may own multiple local edge
    // partitions in multi-GPU.
    // match_count (1st pass) is the exact intersection size (every common neighbor); remote_* is
    // sized to it. remote_count is the number actually appended: contributions whose supporting
    // value is the identity are skipped (e.g. peeling-style ops can return identity; triangle
    // counting returns non-identity, so for it remote_count == match_count). Duplicate (v1, w) are
    // kept and reduced globally later. Shrink remote_* from match_count down to remote_count.
    _kprint("before remote compaction");
    size_t num_remote = 0;
    if constexpr (GraphViewType::is_multi_gpu) {
      if (dense_remote) {
        // Dense path: compact the gather-sized accumulator into distinct (v1, w, value) triples.
        // Slot e encodes edge (unique_majors[row(e)], gathered_indices[e]); row(e) via upper_bound on
        // gathered_offsets. Slots are already distinct, so no sort + reduce_by_key dedup is needed
        // (the post-shuffle reduce still merges per-rank partials at each edge's owner).
        auto num_slots = dense_remote_acc.size();
        num_remote     = static_cast<size_t>(thrust::count_if(
          handle.get_thrust_policy(),
          dense_remote_acc.begin(),
          dense_remote_acc.end(),
          cuda::proclaim_return_type<bool>([init] __device__(auto v) { return v != init; })));
        remote_srcs.resize(num_remote, handle.get_stream());
        remote_dsts.resize(num_remote, handle.get_stream());
        resize_dataframe_buffer(remote_vals, num_remote, handle.get_stream());

        auto offs_ptr = gathered_offsets.data();
        auto n_rows   = gathered_offsets.size() > 0 ? gathered_offsets.size() - 1 : size_t{0};
        auto uniq_ptr = gathered_unique_majors.data();
        auto idx_ptr  = gathered_indices.data();
        auto rsrc_first = thrust::make_transform_iterator(
          thrust::make_counting_iterator(edge_t{0}),
          cuda::proclaim_return_type<vertex_t>([offs_ptr, n_rows, uniq_ptr] __device__(edge_t e) {
            auto it  = thrust::upper_bound(thrust::seq, offs_ptr, offs_ptr + n_rows + 1, e);
            auto row = thrust::distance(offs_ptr, it) - edge_t{1};
            return uniq_ptr[row];
          }));
        auto rdst_first = thrust::make_transform_iterator(
          thrust::make_counting_iterator(edge_t{0}),
          cuda::proclaim_return_type<vertex_t>(
            [idx_ptr] __device__(edge_t e) { return idx_ptr[e]; }));
        auto rin  = thrust::make_zip_iterator(rsrc_first, rdst_first, dense_remote_acc.begin());
        auto rout = thrust::make_zip_iterator(
          remote_srcs.begin(), remote_dsts.begin(), get_dataframe_buffer_begin(remote_vals));
        // Chunked copy_if: work around the 32-bit integer overflow in thrust::copy_if
        // (https://github.com/NVIDIA/thrust/issues/1302) when num_slots exceeds ~2^31, which happens
        // once the gathered slice is large. count_if above is 64-bit safe and already sized the
        // output; here we scan in <= (1 << 27) tiles, mirroring detail::nbr_intersection's compaction.
        size_t num_scanned = 0;
        size_t num_copied  = 0;
        while (num_scanned < num_slots) {
          size_t this_scan = std::min(size_t{1} << 27, num_slots - num_scanned);
          num_copied += static_cast<size_t>(cuda::std::distance(
            rout + num_copied,
            thrust::copy_if(
              handle.get_thrust_policy(),
              rin + num_scanned,
              rin + num_scanned + this_scan,
              dense_remote_acc.begin() + num_scanned,
              rout + num_copied,
              cuda::proclaim_return_type<bool>([init] __device__(auto v) { return v != init; }))));
          num_scanned += this_scan;
        }
      } else {
        num_remote = remote_count.value(handle.get_stream());
        remote_srcs.resize(num_remote, handle.get_stream());
        remote_dsts.resize(num_remote, handle.get_stream());
        resize_dataframe_buffer(remote_vals, num_remote, handle.get_stream());

        // Pre-reduce remote_* per (v1, w) before it accumulates into agg_*: sum duplicate remote
        // edges so only distinct ones are kept. remote_* is the dominant contributor, so this bounds
        // agg_*'s peak memory. This is only a within-rank partial sum; the post-shuffle reduce_by_key
        // combines the per-rank partials at each edge's owner, yielding the full intersection value
        // for the edges that owner holds.
        auto remote_key_first = thrust::make_zip_iterator(remote_srcs.begin(), remote_dsts.begin());
        thrust::sort_by_key(handle.get_thrust_policy(),
                            remote_key_first,
                            remote_key_first + num_remote,
                            get_dataframe_buffer_begin(remote_vals));
        rmm::device_uvector<vertex_t> reduced_remote_srcs(num_remote, handle.get_stream());
        rmm::device_uvector<vertex_t> reduced_remote_dsts(num_remote, handle.get_stream());
        auto reduced_remote_vals = allocate_dataframe_buffer<T>(num_remote, handle.get_stream());
        auto remote_reduced_end  = thrust::reduce_by_key(
          handle.get_thrust_policy(),
          remote_key_first,
          remote_key_first + num_remote,
          get_dataframe_buffer_begin(remote_vals),
          thrust::make_zip_iterator(reduced_remote_srcs.begin(), reduced_remote_dsts.begin()),
          get_dataframe_buffer_begin(reduced_remote_vals));
        num_remote = static_cast<size_t>(
          thrust::distance(thrust::make_zip_iterator(reduced_remote_srcs.begin(),
                                                     reduced_remote_dsts.begin()),
                           remote_reduced_end.first));
        reduced_remote_srcs.resize(num_remote, handle.get_stream());
        reduced_remote_dsts.resize(num_remote, handle.get_stream());
        resize_dataframe_buffer(reduced_remote_vals, num_remote, handle.get_stream());
        remote_srcs = std::move(reduced_remote_srcs);
        remote_dsts = std::move(reduced_remote_dsts);
        remote_vals = std::move(reduced_remote_vals);
      }
    }

    // Multi-GPU: compact the per-broadcast-pair base (v0, v1) values into (src, dst, value) triplets
    // (each rank's partial; the partials are summed at the edge's owner by the post-loop reduction).
    rmm::device_uvector<vertex_t> base_srcs(size_t{0}, handle.get_stream());
    rmm::device_uvector<vertex_t> base_dsts(size_t{0}, handle.get_stream());
    auto base_vals  = allocate_dataframe_buffer<T>(size_t{0}, handle.get_stream());
    size_t num_base = 0;
    if constexpr (GraphViewType::is_multi_gpu) {
      auto per_pair_first = get_dataframe_buffer_begin(per_pair_buffer);
      num_base            = static_cast<size_t>(thrust::count_if(
        handle.get_thrust_policy(),
        per_pair_first,
        per_pair_first + majors_view.size(),
        cuda::proclaim_return_type<bool>([init] __device__(auto v) { return v != init; })));
      base_srcs.resize(num_base, handle.get_stream());
      base_dsts.resize(num_base, handle.get_stream());
      resize_dataframe_buffer(base_vals, num_base, handle.get_stream());
      auto base_in  = thrust::make_zip_iterator(majors_view.data(), minors_view.data(), per_pair_first);
      auto base_out = thrust::make_zip_iterator(
        base_srcs.begin(), base_dsts.begin(), get_dataframe_buffer_begin(base_vals));
      thrust::copy_if(
        handle.get_thrust_policy(),
        base_in,
        base_in + majors_view.size(),
        per_pair_first,
        base_out,
        cuda::proclaim_return_type<bool>([init] __device__(auto v) { return v != init; }));
    }

    // FIXME: agg_* accumulates all local edge partitions' contributions (mostly remote_*, ~O(this rank's
    // total intersection)) before the single post-loop shuffle + reduce, so its peak scales with the
    // rank's whole intersection, not one partition's. If that peak becomes a concern, shuffle +
    // reduce_by_key per partition instead, bounding the footprint to ~one partition's contributions
    // at the cost of minor_comm_size separate collectives (and reserving agg_* up front avoids the
    // per-partition resize growth).
    cugraph::detail::mem_track(("accum: part=" + std::to_string(i) + " before agg resize (local=" + std::to_string(num_updated) + " remote=" + std::to_string(num_remote) + " base=" + std::to_string(num_base) + ")").c_str(), _krank);
    auto old_size = agg_srcs.size();
    agg_srcs.resize(old_size + num_updated + num_remote + num_base, handle.get_stream());
    agg_dsts.resize(old_size + num_updated + num_remote + num_base, handle.get_stream());
    resize_dataframe_buffer(
      agg_values, old_size + num_updated + num_remote + num_base, handle.get_stream());
    thrust::copy(
      handle.get_thrust_policy(), local_srcs.begin(), local_srcs.end(), agg_srcs.begin() + old_size);
    thrust::copy(
      handle.get_thrust_policy(), local_dsts.begin(), local_dsts.end(), agg_dsts.begin() + old_size);
    thrust::copy(handle.get_thrust_policy(),
                 get_dataframe_buffer_begin(local_vals),
                 get_dataframe_buffer_end(local_vals),
                 get_dataframe_buffer_begin(agg_values) + old_size);
    if constexpr (GraphViewType::is_multi_gpu) {
      thrust::copy(handle.get_thrust_policy(),
                   remote_srcs.begin(),
                   remote_srcs.end(),
                   agg_srcs.begin() + old_size + num_updated);
      thrust::copy(handle.get_thrust_policy(),
                   remote_dsts.begin(),
                   remote_dsts.end(),
                   agg_dsts.begin() + old_size + num_updated);
      thrust::copy(handle.get_thrust_policy(),
                   get_dataframe_buffer_begin(remote_vals),
                   get_dataframe_buffer_end(remote_vals),
                   get_dataframe_buffer_begin(agg_values) + old_size + num_updated);
      thrust::copy(handle.get_thrust_policy(),
                   base_srcs.begin(),
                   base_srcs.end(),
                   agg_srcs.begin() + old_size + num_updated + num_remote);
      thrust::copy(handle.get_thrust_policy(),
                   base_dsts.begin(),
                   base_dsts.end(),
                   agg_dsts.begin() + old_size + num_updated + num_remote);
      thrust::copy(handle.get_thrust_policy(),
                   get_dataframe_buffer_begin(base_vals),
                   get_dataframe_buffer_end(base_vals),
                   get_dataframe_buffer_begin(agg_values) + old_size + num_updated + num_remote);
    }

    // Materialize-path A/B dump: per-partition contribution sizes + value sums (dense-off focus).
    if constexpr (GraphViewType::is_multi_gpu) {
      if (cugraph::detail::triplet_ab_debug_enabled()) {
        handle.get_stream().synchronize();
        auto sum_buf = [&](auto const& buf, size_t n) -> T {
          if (n == 0) return T{0};
          return thrust::reduce(
            handle.get_thrust_policy(), get_dataframe_buffer_begin(buf), get_dataframe_buffer_begin(buf) + n, T{0});
        };
        auto const rank = handle.get_comms().get_rank();
        fprintf(stderr,
                "[AB %s rank %d] part=%zu dense=%d pairs=%zu local=%zu base=%zu remote=%zu "
                "sum_l=%lld sum_b=%lld sum_r=%lld agg=%zu->%zu\n",
                cugraph::detail::triplet_ab_tag(),
                rank,
                i,
                static_cast<int>(dense_remote),
                static_cast<size_t>(majors_view.size()),
                num_updated,
                num_base,
                num_remote,
                static_cast<long long>(sum_buf(local_vals, num_updated)),
                static_cast<long long>(sum_buf(base_vals, num_base)),
                static_cast<long long>(sum_buf(remote_vals, num_remote)),
                old_size,
                agg_srcs.size());
        auto dump_head = [&](char const* leg,
                             rmm::device_uvector<vertex_t> const& s,
                             rmm::device_uvector<vertex_t> const& d,
                             auto const& vals,
                             size_t n) {
          size_t const k = std::min(n, size_t{4});
          if (k == 0) return;
          std::vector<vertex_t> hs(k), hd(k);
          std::vector<T> hv(k);
          raft::update_host(hs.data(), s.data(), k, handle.get_stream());
          raft::update_host(hd.data(), d.data(), k, handle.get_stream());
          raft::update_host(hv.data(), get_dataframe_buffer_begin(vals), k, handle.get_stream());
          handle.get_stream().synchronize();
          for (size_t j = 0; j < k; ++j) {
            fprintf(stderr,
                    "[AB %s rank %d] part=%zu %s[%zu]=(%lld,%lld)->%lld\n",
                    cugraph::detail::triplet_ab_tag(),
                    rank,
                    i,
                    leg,
                    j,
                    static_cast<long long>(hs[j]),
                    static_cast<long long>(hd[j]),
                    static_cast<long long>(hv[j]));
          }
        };
        dump_head("local", local_srcs, local_dsts, local_vals, num_updated);
        dump_head("base", base_srcs, base_dsts, base_vals, num_base);
        dump_head("remote", remote_srcs, remote_dsts, remote_vals, num_remote);
      }
    }
    _kbarrier("EXIT accumulate_triplets_for_partition");
    if (_kdbg) {
      fprintf(stderr, "      [ACCUM_DBG rank=%d part=%zu] agg_size=%zu num_updated=%zu num_remote=%zu num_base=%zu\n",
        _krank, i, agg_srcs.size(), num_updated, num_remote, num_base);
      fflush(stderr);
    }
}

// Post-loop reduction for the by_e primitive: collapses the per-partition (src, dst, value)
// contributions accumulated in agg_* into one value per edge. Single-GPU returns them as-is;
// multi-GPU shuffles each contribution to the rank that owns the edge and reduces per edge.
template <typename GraphViewType, typename T>
std::tuple<rmm::device_uvector<typename GraphViewType::vertex_type>,
           rmm::device_uvector<typename GraphViewType::vertex_type>,
           dataframe_buffer_type_t<T>>
finalize_triplet_reduction(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  rmm::device_uvector<typename GraphViewType::vertex_type> agg_srcs,
  rmm::device_uvector<typename GraphViewType::vertex_type> agg_dsts,
  dataframe_buffer_type_t<T> agg_values)
{
  using vertex_t = typename GraphViewType::vertex_type;
  using edge_t   = typename GraphViewType::edge_type;

  bool const _stage_timers = cugraph::detail::triplet_debug_enabled() &&
                             (std::getenv("TRIPLET_STAGE_TIMERS") != nullptr);
  int const _stage_rank    = GraphViewType::is_multi_gpu ? handle.get_comms().get_rank() : 0;
  auto _stage_prev         = std::chrono::steady_clock::now();
  auto _stage              = [&](char const* label, size_t n) {
    if (!_stage_timers) return;
    handle.get_stream().synchronize();
    auto _now       = std::chrono::steady_clock::now();
    double const ms = std::chrono::duration<double, std::milli>(_now - _stage_prev).count();
    fprintf(stderr, "[STAGE rank %d] finalize %s: %.1f ms (n=%zu)\n", _stage_rank, label, ms, n);
    _stage_prev = _now;
  };

  rmm::device_uvector<vertex_t> result_srcs(size_t{0}, handle.get_stream());
  rmm::device_uvector<vertex_t> result_dsts(size_t{0}, handle.get_stream());
  auto result_values = allocate_dataframe_buffer<T>(size_t{0}, handle.get_stream());

  if constexpr (!GraphViewType::is_multi_gpu) {
    // Single-GPU: one local edge partition, so the aggregated triplets are the result as-is.
    result_srcs   = std::move(agg_srcs);
    result_dsts   = std::move(agg_dsts);
    result_values = std::move(agg_values);
  } else {
    // Multi-GPU: shuffle every (src, dst, value) contribution to the rank that owns the edge, then
    // reduce per edge. This merges contributions to the same edge coming from different local edge
    // partitions and from remote (v1, w) buffers across ranks.
    //
    // All contributions (local + base + remote) are shuffled uniformly to each edge's owner and
    // reduced per edge. The local_* contributions are edges this rank already owns, so a future
    // optimization could keep them out of the shuffle and merge them in after the reduce, trading
    // a smaller shuffle for an extra merge path. The uniform shuffle (no special-casing of local
    // edges) is used here for simplicity.
    auto h_vertex_partition_range_lasts = graph_view.vertex_partition_range_lasts();
    rmm::device_uvector<vertex_t> d_vertex_partition_range_lasts(
      h_vertex_partition_range_lasts.size(), handle.get_stream());
    raft::update_device(d_vertex_partition_range_lasts.data(),
                        h_vertex_partition_range_lasts.data(),
                        h_vertex_partition_range_lasts.size(),
                        handle.get_stream());
    auto& comm                 = handle.get_comms();
    auto const comm_size       = comm.get_size();
    auto& major_comm           = handle.get_subcomm(cugraph::partition_manager::major_comm_name());
    auto const major_comm_size = major_comm.get_size();
    auto& minor_comm           = handle.get_subcomm(cugraph::partition_manager::minor_comm_name());
    auto const minor_comm_size = minor_comm.get_size();

    // Locally reduce agg_* per edge before the shuffle: collapse same-(src, dst) contributions from
    // all legs (local/base/remote) and all local edge partitions into one row, cutting the shuffle
    // volume. The post-shuffle reduce_by_key below still merges the per-rank partials.
    size_t const agg_in_size = agg_srcs.size();
    {
      auto agg_edge_first = thrust::make_zip_iterator(agg_srcs.begin(), agg_dsts.begin());
      thrust::sort_by_key(handle.get_thrust_policy(),
                          agg_edge_first,
                          agg_edge_first + agg_srcs.size(),
                          get_dataframe_buffer_begin(agg_values));
      rmm::device_uvector<vertex_t> reduced_agg_srcs(agg_srcs.size(), handle.get_stream());
      rmm::device_uvector<vertex_t> reduced_agg_dsts(agg_srcs.size(), handle.get_stream());
      auto reduced_agg_values = allocate_dataframe_buffer<T>(agg_srcs.size(), handle.get_stream());
      auto agg_reduced_end    = thrust::reduce_by_key(
        handle.get_thrust_policy(),
        agg_edge_first,
        agg_edge_first + agg_srcs.size(),
        get_dataframe_buffer_begin(agg_values),
        thrust::make_zip_iterator(reduced_agg_srcs.begin(), reduced_agg_dsts.begin()),
        get_dataframe_buffer_begin(reduced_agg_values));
      auto num_agg_reduced = static_cast<size_t>(
        thrust::distance(thrust::make_zip_iterator(reduced_agg_srcs.begin(), reduced_agg_dsts.begin()),
                         agg_reduced_end.first));
      reduced_agg_srcs.resize(num_agg_reduced, handle.get_stream());
      reduced_agg_dsts.resize(num_agg_reduced, handle.get_stream());
      resize_dataframe_buffer(reduced_agg_values, num_agg_reduced, handle.get_stream());
      agg_srcs   = std::move(reduced_agg_srcs);
      agg_dsts   = std::move(reduced_agg_dsts);
      agg_values = std::move(reduced_agg_values);
    }
    _stage("local-pre-reduce", agg_srcs.size());
    if (cugraph::detail::triplet_ab_debug_enabled()) {
      handle.get_stream().synchronize();
      auto const sum_pre = agg_srcs.size() == 0
                             ? T{0}
                             : thrust::reduce(handle.get_thrust_policy(),
                                              get_dataframe_buffer_begin(agg_values),
                                              get_dataframe_buffer_end(agg_values),
                                              T{0});
      fprintf(stderr,
              "[AB %s rank %d] finalize pre-reduce in=%zu out=%zu sum=%lld\n",
              cugraph::detail::triplet_ab_tag(),
              handle.get_comms().get_rank(),
              agg_in_size,
              agg_srcs.size(),
              static_cast<long long>(sum_pre));
    }

    // Shuffle the (src, dst, value) triplets to the rank that owns each edge. The triplet is
    // shuffled as a single value buffer (a zip of src, dst, value) keyed by the edge endpoints.
    auto edge_triplet_first = thrust::make_zip_iterator(
      agg_srcs.begin(), agg_dsts.begin(), get_dataframe_buffer_begin(agg_values));
    auto edge_triplet_last = thrust::make_zip_iterator(
      agg_srcs.end(), agg_dsts.end(), get_dataframe_buffer_end(agg_values));
    auto [rx_buffer, rx_counts] = groupby_gpu_id_and_shuffle_values(
      comm,
      edge_triplet_first,
      edge_triplet_last,
      compute_gpu_id_from_edge_endpoints_in_triplet_t<vertex_t>{
        cugraph::detail::compute_gpu_id_from_int_edge_endpoints_t<vertex_t>{
          raft::device_span<vertex_t const>(d_vertex_partition_range_lasts.data(),
                                            d_vertex_partition_range_lasts.size()),
          comm_size,
          major_comm_size,
          minor_comm_size}},
      handle.get_stream());
    static_cast<void>(rx_counts);
    auto& rx_srcs = std::get<0>(rx_buffer);
    auto& rx_dsts = std::get<1>(rx_buffer);
    auto& rx_vals = std::get<2>(rx_buffer);
    _stage("shuffle", rx_srcs.size());

    // Reduce the received contributions per edge.
    auto rx_edge_first = thrust::make_zip_iterator(rx_srcs.begin(), rx_dsts.begin());
    thrust::sort_by_key(handle.get_thrust_policy(),
                        rx_edge_first,
                        rx_edge_first + rx_srcs.size(),
                        get_dataframe_buffer_begin(rx_vals));
    _stage("post-shuffle-sort", rx_srcs.size());
    result_srcs.resize(rx_srcs.size(), handle.get_stream());
    result_dsts.resize(rx_srcs.size(), handle.get_stream());
    resize_dataframe_buffer(result_values, rx_srcs.size(), handle.get_stream());
    auto reduced_end = thrust::reduce_by_key(
      handle.get_thrust_policy(),
      rx_edge_first,
      rx_edge_first + rx_srcs.size(),
      get_dataframe_buffer_begin(rx_vals),
      thrust::make_zip_iterator(result_srcs.begin(), result_dsts.begin()),
      get_dataframe_buffer_begin(result_values));
    auto num_reduced = static_cast<size_t>(
      thrust::distance(thrust::make_zip_iterator(result_srcs.begin(), result_dsts.begin()),
                       reduced_end.first));
    result_srcs.resize(num_reduced, handle.get_stream());
    result_dsts.resize(num_reduced, handle.get_stream());
    resize_dataframe_buffer(result_values, num_reduced, handle.get_stream());
    _stage("post-shuffle-reduce", num_reduced);

    if (cugraph::detail::triplet_ab_debug_enabled()) {
      handle.get_stream().synchronize();
      auto const sum_out = num_reduced == 0
                             ? T{0}
                             : thrust::reduce(handle.get_thrust_policy(),
                                              get_dataframe_buffer_begin(result_values),
                                              get_dataframe_buffer_end(result_values),
                                              T{0});
      fprintf(stderr,
              "[AB %s rank %d] finalize rx=%zu reduced=%zu sum_out=%lld\n",
              cugraph::detail::triplet_ab_tag(),
              handle.get_comms().get_rank(),
              rx_srcs.size(),
              num_reduced,
              static_cast<long long>(sum_out));
    }
  }

  return std::make_tuple(
    std::move(result_srcs), std::move(result_dsts), std::move(result_values));
}

template <typename GraphViewType,
          typename EdgeSrcValueInputWrapper,
          typename EdgeDstValueInputWrapper,
          typename EdgeValueInputWrapper,
          typename IntersectionOp,
          typename T,
          typename WriteSlotCanonicalizer = identity_write_slot_canonicalizer_t,
          bool BaseEdgeIsCanonical        = false>
std::tuple<rmm::device_uvector<typename GraphViewType::vertex_type>,
           rmm::device_uvector<typename GraphViewType::vertex_type>,
           dataframe_buffer_type_t<T>>
transform_reduce_triplet_of_minor_nbr_intersection_of_e_endpoints_by_e(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  EdgeSrcValueInputWrapper edge_src_value_input,
  EdgeDstValueInputWrapper edge_dst_value_input,
  EdgeValueInputWrapper edge_value_input,
  IntersectionOp intersection_op,
  T init,
  std::optional<std::vector<T*>> external_accumulators = std::nullopt,
  bool do_expensive_check                              = false,
  WriteSlotCanonicalizer write_slot_canonicalizer      = WriteSlotCanonicalizer{},
  bool use_dense_remote_accumulator                    = false,
  bool lean                                            = false)
{
  using vertex_t = typename GraphViewType::vertex_type;
  using edge_t   = typename GraphViewType::edge_type;
  using weight_t = float;  // dummy

  if (do_expensive_check) {
    // currently, nothing to do.
  }
  if (external_accumulators) {
    CUGRAPH_EXPECTS(
      external_accumulators->size() == graph_view.number_of_local_edge_partitions(),
      "external_accumulators must have one entry per local edge partition.");
  }

  rmm::device_uvector<vertex_t> result_srcs(size_t{0}, handle.get_stream());
  rmm::device_uvector<vertex_t> result_dsts(size_t{0}, handle.get_stream());
  // reduction values are held in allocate_dataframe_buffer<T> so a tuple value type T is
  // supported in the future.
  auto result_values = allocate_dataframe_buffer<T>(size_t{0}, handle.get_stream());

  // Per-edge (src, dst, value) contributions, accumulated across all local edge partitions. A rank
  // may own several local edge partitions in multi-GPU, so contributions must be appended here (not
  // overwritten per partition) and combined once after the loop.
  rmm::device_uvector<vertex_t> agg_srcs(size_t{0}, handle.get_stream());
  rmm::device_uvector<vertex_t> agg_dsts(size_t{0}, handle.get_stream());
  auto agg_values = allocate_dataframe_buffer<T>(size_t{0}, handle.get_stream());

  // Dense-remote path: shuffle + reduce each partition's contributions immediately and keep only the
  // owned (post-shuffle) reduced rows in result_*, so peak memory tracks one partition's contributions
  // + the owned result (~O(E/sqrt(p))) instead of the rank's whole intersection accumulated in agg_*
  // (see the agg_* FIXME in accumulate_triplets_for_partition). Number of local edge partitions is
  // uniform across ranks, so the per-partition shuffle collectives stay in lockstep.
  rmm::device_uvector<vertex_t> result_srcs_acc(size_t{0}, handle.get_stream());
  rmm::device_uvector<vertex_t> result_dsts_acc(size_t{0}, handle.get_stream());
  auto result_values_acc      = allocate_dataframe_buffer<T>(size_t{0}, handle.get_stream());
  bool const per_partition_shuffle =
    use_dense_remote_accumulator && GraphViewType::is_multi_gpu;

  // Optional memory-budgeted intra-partition chunking (dense path only), controlled by
  // TRIPLET_CHUNK_MEM_GIB:
  //   unset / 0 -> disabled (process the whole partition at once)
  //   > 0       -> fixed per-chunk budget in GiB
  //   < 0       -> AUTO: budget = (currently-free device memory) * fraction, chosen so chunking
  //                uses as much memory as is available and thus makes as few chunks as possible.
  // The per-chunk shuffle collectives are kept in lockstep across ranks via an allreduce'd chunk
  // count (below), so this is safe for any grid.
  double chunk_mem_gib = 0.0;
  if (per_partition_shuffle) {
    const char* _chunk_env = std::getenv("TRIPLET_CHUNK_MEM_GIB");
    if (_chunk_env != nullptr) { chunk_mem_gib = std::atof(_chunk_env); }
  }

  // Gather-bound chunking: per-chunk peak = gathered second-neighbor CSR = Sum_{v1 in
  // distinct(chunk)} deg(v1). accumulate_triplets_for_partition all-gathers each rank's pairs
  // across minor_comm, so chunk c's gather is the UNION of all minor_comm ranks' chunk-c pairs;
  // the band function must be an identical degree-cumulative function across the minor_comm group.
  // Instead of an O(V) prefix over [0,V), we band over the v1's ACTUALLY PRESENT in this
  // partition's minor_comm union: gather the distinct local v1's across minor_comm, fetch deg(v1)
  // by key, build one shared exclusive degree-prefix over that sorted union, and band(v1) =
  // prefix[lower_bound(union, v1)] / band_width. Same equal-cumulative-degree balancing as
  // before, but memory is O(distinct present v1) = O(E/sqrt(p)) per partition.
  bool const gather_bound_chunking =
    per_partition_shuffle && (chunk_mem_gib != 0.0) && GraphViewType::is_multi_gpu;

  // Build a distributed key->value store mapping (global vertex id)->out_degree, holding only
  // this rank's owned vertex-partition range (~V/p). deg(v1) for arbitrary present v1's is
  // fetched by key (collect_values_for_keys shuffles keys to owners), cost O(#distinct keys).
  int const _tr_rank = GraphViewType::is_multi_gpu ? handle.get_comms().get_rank() : 0;
  cugraph::detail::mem_track("triplet: before deg_kv setup", _tr_rank);
  std::optional<cugraph::kv_store_t<vertex_t, edge_t, true>> deg_kv{std::nullopt};
  std::vector<vertex_t> vpart_range_lasts;
  rmm::device_uvector<vertex_t> vpart_range_lasts_d(size_t{0}, handle.get_stream());
  if (gather_bound_chunking) {
    auto local_out_deg  = graph_view.compute_out_degrees(handle);
    cugraph::detail::mem_track("triplet: after compute_out_degrees", _tr_rank);
    auto const range_first = graph_view.local_vertex_partition_range_first();
    auto keys = rmm::device_uvector<vertex_t>(local_out_deg.size(), handle.get_stream());
    thrust::sequence(handle.get_thrust_policy(), keys.begin(), keys.end(), range_first);
    deg_kv.emplace(keys.begin(), keys.end(), local_out_deg.data(),
                   edge_t{0} /* invalid_value */, true /* key_sorted */, handle.get_stream());
    cugraph::detail::mem_track("triplet: after deg_kv build", _tr_rank);
    auto range_lasts_span = graph_view.vertex_partition_range_lasts();
    vpart_range_lasts.assign(range_lasts_span.begin(), range_lasts_span.end());
    vpart_range_lasts_d.resize(vpart_range_lasts.size(), handle.get_stream());
    raft::update_device(vpart_range_lasts_d.data(), vpart_range_lasts.data(),
                        vpart_range_lasts.size(), handle.get_stream());
  }
  cugraph::detail::mem_track("triplet: after deg_kv setup done", _tr_rank);

  auto edge_mask_view = graph_view.edge_mask_view();

  // Per-edge-partition loop kept in the caller (nbr_intersection could own it, as the materializing
  // overload does). Keeping it here keeps nbr_intersection thin/operator-agnostic; moving it in would
  // pull this primitive's per-partition buffer machinery (accumulator/base/remote) into the callee.
  // Consequence: nbr_intersection is then a per-partition callee with no partition index i, so the
  // caller must hand it the already-built edge_partition and the per-partition edge_mask (both of
  // which would otherwise need i to derive/slice from graph_view).
  for (size_t i = 0; i < graph_view.number_of_local_edge_partitions(); ++i) {
    // retrieve the i-th local edge partition
    auto edge_partition =
      edge_partition_device_view_t<vertex_t, edge_t, GraphViewType::is_multi_gpu>(
        graph_view.local_edge_partition_view(i));
    // retrieve the i-th edge mask (optional)
    auto edge_partition_e_mask =
      edge_mask_view
        ? std::make_optional<
            detail::edge_partition_edge_property_device_view_t<edge_t, uint32_t const*, bool>>(
            *edge_mask_view, i)
        : std::nullopt;
    auto const num_active_edges =
      edge_partition_e_mask
        ? detail::count_set_bits(
            handle, (*edge_partition_e_mask).value_first(), edge_partition.number_of_edges())
        : static_cast<size_t>(edge_partition.number_of_edges());

    cugraph::detail::mem_track(("triplet: part=" + std::to_string(i) + " before majors alloc (n=" + std::to_string(num_active_edges) + ")").c_str(), _tr_rank);
    // `majors` always needs decompression (CSR offsets -> per-edge src vertex).
    rmm::device_uvector<vertex_t> majors(num_active_edges, handle.get_stream());
    cugraph::detail::mem_track(("triplet: part=" + std::to_string(i) + " after majors alloc").c_str(), _tr_rank);
    auto segment_offsets = graph_view.local_edge_partition_segment_offsets(i);
    detail::decompress_edge_partition_to_fill_edgelist_majors<vertex_t,
                                                              edge_t,
                                                              GraphViewType::is_multi_gpu>(
      handle,
      edge_partition,
      edge_partition_e_mask,
      raft::device_span<vertex_t>(majors.data(), majors.size()),
      segment_offsets);

    // `minors`: when a mask is attached we must compact `indices` through it; without a mask the
    // partition's `indices` array IS the per-edge minor list — alias it directly via a span and
    // skip the O(E) `thrust::copy` setup that `decompress_edge_partition_to_edgelist` would do
    // (stage2 explorer-compact equivalent: gap #3).
    rmm::device_uvector<vertex_t> minors_owned(size_t{0}, handle.get_stream());
    raft::device_span<vertex_t const> minors_view;
    if (edge_partition_e_mask) {
      minors_owned.resize(num_active_edges, handle.get_stream());
      detail::copy_if_mask_set(handle,
                               edge_partition.indices(),
                               edge_partition.indices() + edge_partition.number_of_edges(),
                               (*edge_partition_e_mask).value_first(),
                               minors_owned.begin());
      minors_view =
        raft::device_span<vertex_t const>(minors_owned.data(), minors_owned.size());
    } else {
      minors_view = raft::device_span<vertex_t const>(
        edge_partition.indices(), static_cast<size_t>(edge_partition.number_of_edges()));
    }

    if (per_partition_shuffle) {
      // Process this partition's pairs in memory-budgeted chunks; shuffle+reduce each chunk's
      // contributions to edge owners immediately, keeping only the owned reduced rows. Chunking
      // bounds the gather/accumulator/shuffle working set to ~one chunk instead of one whole
      // partition, making peak memory independent of partition size / scale / grid.
      auto const num_pairs = majors.size();

      // Per-chunk memory budget: fixed (chunk_mem_gib > 0) or AUTO (< 0).
      double budget_bytes = 0.0;
      if (chunk_mem_gib > 0.0) {
        budget_bytes = chunk_mem_gib * 1073741824.0;
      } else if (chunk_mem_gib < 0.0) {
        double frac = 0.8;
        {
          const char* _frac_env = std::getenv("TRIPLET_CHUNK_MEM_FRAC");
          if (_frac_env != nullptr) {
            double f = std::atof(_frac_env);
            if (f > 0.0 && f <= 1.0) { frac = f; }
          }
        }
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        size_t avail = cugraph::detail::query_pool_free_or(free_b);
        budget_bytes = static_cast<double>(avail) * frac;
      }

      // Build the shared, minor_comm-consistent degree prefix over the PRESENT v1 union.
      // Memory is O(distinct present v1) = O(E/sqrt(p)), not O(V).
      rmm::device_uvector<vertex_t> union_v1(size_t{0}, handle.get_stream());
      rmm::device_uvector<edge_t>   union_prefix(size_t{0}, handle.get_stream());
      edge_t partition_present_deg = 0;
      edge_t partition_max_deg     = 0;

      if (gather_bound_chunking) {
        cugraph::detail::mem_track(("triplet: part=" + std::to_string(i) + " chunk: before union_v1 build").c_str(), _tr_rank);
        auto& comm       = handle.get_comms();
        auto& minor_comm = handle.get_subcomm(cugraph::partition_manager::minor_comm_name());
        auto const minor_comm_size = minor_comm.get_size();

        // (a) distinct v1's THIS rank contributes to partition i.
        rmm::device_uvector<vertex_t> local_v1(num_pairs, handle.get_stream());
        thrust::copy(handle.get_thrust_policy(), minors_view.data(),
                     minors_view.data() + num_pairs, local_v1.begin());
        thrust::sort(handle.get_thrust_policy(), local_v1.begin(), local_v1.end());
        local_v1.resize(
          static_cast<size_t>(thrust::distance(
            local_v1.begin(),
            thrust::unique(handle.get_thrust_policy(), local_v1.begin(), local_v1.end()))),
          handle.get_stream());

        // (b) fetch deg(v1) by key -- shuffles keys to owners, O(#distinct local v1).
        auto const* lasts_ptr = vpart_range_lasts_d.data();
        int const nparts      = static_cast<int>(vpart_range_lasts_d.size());
        int const major_cs    = static_cast<int>(handle.get_subcomm(
          cugraph::partition_manager::major_comm_name()).get_size());
        int const minor_cs    = static_cast<int>(minor_comm.get_size());
        auto local_deg = cugraph::collect_values_for_keys(
          comm, deg_kv->view(), local_v1.begin(), local_v1.end(),
          cuda::proclaim_return_type<int>(
            [lasts_ptr, nparts, major_cs, minor_cs] __device__(vertex_t v) {
              int vpid = static_cast<int>(thrust::distance(
                lasts_ptr,
                thrust::upper_bound(thrust::seq, lasts_ptr, lasts_ptr + nparts, v)));
              return cugraph::partition_manager::
                compute_global_comm_rank_from_vertex_partition_id(major_cs, minor_cs, vpid);
            }),
          handle.get_stream());

        // (c) allgather (v1, deg) across minor_comm -> every minor_comm rank sees the SAME set.
        auto my_local_v1_size  = local_v1.size();
        auto my_local_deg_size = local_deg.size();  // should == local_v1.size()
        auto mc_v1_sizes  = host_scalar_allgather(minor_comm, my_local_v1_size, handle.get_stream());
        auto mc_deg_sizes = host_scalar_allgather(minor_comm, my_local_deg_size, handle.get_stream());
        std::vector<size_t> mc_v1_displs(minor_comm_size, size_t{0});
        std::vector<size_t> mc_deg_displs(minor_comm_size, size_t{0});
        size_t total_v1  = 0;
        size_t total_deg = 0;
        for (int r = 0; r < minor_comm_size; ++r) {
          mc_v1_displs[r]  = total_v1;
          mc_deg_displs[r] = total_deg;
          total_v1  += mc_v1_sizes[r];
          total_deg += mc_deg_sizes[r];
        }
        rmm::device_uvector<vertex_t> u_v1(total_v1, handle.get_stream());
        rmm::device_uvector<edge_t>   u_deg(total_deg, handle.get_stream());
        cugraph::device_allgatherv(
          minor_comm, local_v1.data(), u_v1.begin(),
          raft::host_span<size_t const>(mc_v1_sizes.data(), mc_v1_sizes.size()),
          raft::host_span<size_t const>(mc_v1_displs.data(), mc_v1_displs.size()),
          handle.get_stream());
        cugraph::device_allgatherv(
          minor_comm, local_deg.data(), u_deg.begin(),
          raft::host_span<size_t const>(mc_deg_sizes.data(), mc_deg_sizes.size()),
          raft::host_span<size_t const>(mc_deg_displs.data(), mc_deg_displs.size()),
          handle.get_stream());

        // (d) sort by v1 and dedup -> shared sorted union + degrees.
        thrust::sort_by_key(handle.get_thrust_policy(), u_v1.begin(), u_v1.end(), u_deg.begin());
        auto uend = thrust::unique_by_key(
          handle.get_thrust_policy(), u_v1.begin(), u_v1.end(), u_deg.begin());
        size_t un = static_cast<size_t>(thrust::distance(u_v1.begin(), uend.first));
        u_v1.resize(un, handle.get_stream());
        u_deg.resize(un, handle.get_stream());

        // (e) shared exclusive degree-prefix over the union (identical on all minor_comm ranks).
        union_v1     = std::move(u_v1);
        union_prefix.resize(un, handle.get_stream());
        thrust::exclusive_scan(handle.get_thrust_policy(), u_deg.begin(), u_deg.end(),
                               union_prefix.begin(), edge_t{0});
        partition_present_deg = thrust::reduce(
          handle.get_thrust_policy(), u_deg.begin(), u_deg.end(), edge_t{0});
        partition_max_deg = thrust::reduce(handle.get_thrust_policy(), u_deg.begin(), u_deg.end(),
                                           edge_t{0}, thrust::maximum<edge_t>{});

        {
          const char* _chunk_dbg = std::getenv("TRIPLET_CHUNK_DEBUG");
          bool chunk_dbg = (_chunk_dbg != nullptr) && (_chunk_dbg[0] == '1');
          if (chunk_dbg) {
            size_t _free_b = 0, _total_b = 0;
            cudaMemGetInfo(&_free_b, &_total_b);
            fprintf(stderr,
                    "[CHUNK_ALLOC rank %d] part=%zu union_size=%zu "
                    "alloc=%.2f MiB present_deg=%lld max_deg=%lld "
                    "(V=%lld old_would_be=%.2f GiB) (cuda free=%.2f/%.2f GiB)\n",
                    comm.get_rank(), i, un,
                    static_cast<double>(un * (sizeof(vertex_t) + sizeof(edge_t))) / (1024.0 * 1024.0),
                    static_cast<long long>(partition_present_deg),
                    static_cast<long long>(partition_max_deg),
                    static_cast<long long>(graph_view.number_of_vertices()),
                    static_cast<double>(graph_view.number_of_vertices()) * sizeof(edge_t) / 1073741824.0,
                    _free_b / 1073741824.0, _total_b / 1073741824.0);
          }
        }

        if (num_pairs > 0 && partition_present_deg == 0) {
          fprintf(stderr,
                  "[CHUNK_BUG rank %d] part=%zu: num_pairs=%zu but present_deg==0 -- "
                  "degree fetch returned all zeros (wrong key routing?)\n",
                  comm.get_rank(), i, num_pairs);
        }
      }

      constexpr double kShuffleTransientFactor = 2.5;
      double const bytes_per_deg =
        static_cast<double>(sizeof(vertex_t) + sizeof(T)) * kShuffleTransientFactor;
      size_t num_chunks_gather   = 1;
      size_t num_chunks_finalize = 1;
      if (gather_bound_chunking && budget_bytes > 0.0 && partition_present_deg > 0) {
        double const budget_deg = std::max(1.0, budget_bytes / bytes_per_deg);
        num_chunks_gather        = std::max<size_t>(
          size_t{1},
          static_cast<size_t>((static_cast<double>(partition_present_deg) + budget_deg - 1.0) / budget_deg));

        double finalize_bpp = 512.0;
        {
          const char* _bpp_env = std::getenv("TRIPLET_FINALIZE_BPP");
          if (_bpp_env != nullptr) {
            double v = std::atof(_bpp_env);
            if (v > 0.0) { finalize_bpp = v; }
          }
        }
        double const finalize_bytes = static_cast<double>(num_pairs) * finalize_bpp;
        num_chunks_finalize         = std::max<size_t>(
          size_t{1},
          static_cast<size_t>((finalize_bytes + budget_bytes - 1.0) / budget_bytes));
      }
      size_t num_chunks_local = std::max(num_chunks_gather, num_chunks_finalize);
      size_t num_chunks = host_scalar_allreduce(
        handle.get_comms(), num_chunks_local, raft::comms::op_t::MAX, handle.get_stream());
      if (num_chunks == 0) { num_chunks = 1; }

      rmm::device_uvector<vertex_t> ck_majors(size_t{0}, handle.get_stream());
      rmm::device_uvector<vertex_t> ck_minors(size_t{0}, handle.get_stream());
      std::vector<size_t> bounds(num_chunks + 1, num_pairs);
      bounds[0]                  = 0;
      vertex_t const* majors_ptr = majors.data();
      vertex_t const* minors_ptr = minors_view.data();
      if (gather_bound_chunking && num_chunks > 1 && num_pairs > 0) {
        ck_majors.resize(num_pairs, handle.get_stream());
        ck_minors.resize(num_pairs, handle.get_stream());
        edge_t const band_width =
          std::max<edge_t>(edge_t{1}, (partition_present_deg + static_cast<edge_t>(num_chunks) - 1) /
                                        static_cast<edge_t>(num_chunks));
        auto const* uv1_ptr    = union_v1.data();
        auto const* uprfx_ptr  = union_prefix.data();
        size_t const uv1_size  = union_v1.size();
        rmm::device_uvector<size_t> ck_band(num_pairs, handle.get_stream());
        thrust::transform(
          handle.get_thrust_policy(),
          minors_view.data(),
          minors_view.data() + num_pairs,
          ck_band.begin(),
          cuda::proclaim_return_type<size_t>(
            [uv1_ptr, uprfx_ptr, uv1_size, band_width, num_chunks] __device__(vertex_t v1) {
              auto pos = thrust::lower_bound(thrust::seq, uv1_ptr, uv1_ptr + uv1_size, v1);
              size_t idx = static_cast<size_t>(thrust::distance(uv1_ptr, pos));
              if (idx >= uv1_size) { return num_chunks - 1; }
              size_t b = static_cast<size_t>(uprfx_ptr[idx] / band_width);
              return b >= num_chunks ? num_chunks - 1 : b;
            }));
        // Group the (major, minor) pairs by band with a 64-bit-safe counting sort
        // (histogram -> exclusive-scan offsets -> scatter), NOT thrust::sort_by_key. The radix
        // sort_by_key path computes a 32-bit (uint) byte offset for the (major, minor) value
        // payload and silently corrupts the permutation once num_pairs * sizeof(pair) exceeds 2^32
        // (e.g. int64 vertices beyond ~2^28 pairs). The counting sort has no such ceiling: the band
        // range is small ([0, num_chunks)) and every index/offset here is size_t. Intra-band order
        // is irrelevant (each chunk is a contiguous [bounds[c], bounds[c+1]) slice), so a
        // non-stable atomic scatter is sufficient.
        rmm::device_uvector<size_t> band_offsets(num_chunks, handle.get_stream());
        thrust::fill(
          handle.get_thrust_policy(), band_offsets.begin(), band_offsets.end(), size_t{0});
        {
          auto* bo             = band_offsets.data();
          auto const* band_ptr = ck_band.data();
          thrust::for_each(handle.get_thrust_policy(),
                           thrust::make_counting_iterator(size_t{0}),
                           thrust::make_counting_iterator(num_pairs),
                           [bo, band_ptr] __device__(size_t i) {
                             atomicAdd(reinterpret_cast<unsigned long long*>(bo + band_ptr[i]),
                                       static_cast<unsigned long long>(1));
                           });
        }
        // Exclusive scan -> per-band start offset == bounds[0 .. num_chunks-1].
        thrust::exclusive_scan(handle.get_thrust_policy(),
                               band_offsets.begin(),
                               band_offsets.end(),
                               band_offsets.begin(),
                               size_t{0});
        raft::update_host(bounds.data(), band_offsets.data(), num_chunks, handle.get_stream());
        handle.sync_stream();
        bounds[num_chunks] = num_pairs;
        // Scatter each pair into its band slot using a per-band cursor (non-stable, 64-bit safe).
        {
          rmm::device_uvector<size_t> cursor(num_chunks, handle.get_stream());
          thrust::copy(handle.get_thrust_policy(),
                       band_offsets.begin(),
                       band_offsets.end(),
                       cursor.begin());
          auto* cur            = cursor.data();
          auto const* band_ptr = ck_band.data();
          auto const* src_maj  = majors.data();
          auto const* src_min  = minors_view.data();
          auto* dst_maj        = ck_majors.data();
          auto* dst_min        = ck_minors.data();
          thrust::for_each(handle.get_thrust_policy(),
                           thrust::make_counting_iterator(size_t{0}),
                           thrust::make_counting_iterator(num_pairs),
                           [cur, band_ptr, src_maj, src_min, dst_maj, dst_min] __device__(size_t i) {
                             size_t pos = static_cast<size_t>(
                               atomicAdd(reinterpret_cast<unsigned long long*>(cur + band_ptr[i]),
                                         static_cast<unsigned long long>(1)));
                             dst_maj[pos] = src_maj[i];
                             dst_min[pos] = src_min[i];
                           });
        }
        majors_ptr = ck_majors.data();
        minors_ptr = ck_minors.data();
      }

      {
        double const budget_deg = budget_bytes / bytes_per_deg;
        if (cugraph::detail::triplet_debug_enabled()) {
          size_t _free_b = 0, _total_b = 0;
          cudaMemGetInfo(&_free_b, &_total_b);
          fprintf(stderr,
                  "[CHUNK rank %d] part=%zu num_pairs=%zu budget=%.2f GiB num_chunks=%zu "
                  "(gather=%zu finalize=%zu) present_deg=%zu max_deg=%zu union_v1_size=%zu "
                  "(cuda free=%.2f/%.2f GiB)\n",
                  handle.get_comms().get_rank(), i, num_pairs, budget_bytes / 1073741824.0,
                  num_chunks, num_chunks_gather, num_chunks_finalize,
                  static_cast<size_t>(partition_present_deg), static_cast<size_t>(partition_max_deg),
                  union_v1.size(),
                  _free_b / 1073741824.0, _total_b / 1073741824.0);
        }
        if (cugraph::detail::triplet_debug_enabled() && gather_bound_chunking && partition_max_deg > 0 &&
            static_cast<double>(partition_max_deg) > budget_deg) {
          fprintf(stderr,
                  "[CHUNK rank %d] part=%zu: single hub deg=%zu exceeds per-band budget=%.0f deg "
                  "-> cannot chunk below one hub; add GPUs\n",
                  handle.get_comms().get_rank(), i, static_cast<size_t>(partition_max_deg),
                  budget_deg);
        }
      }

      for (size_t c = 0; c < num_chunks; ++c) {
        size_t const start = std::min(bounds[c], num_pairs);
        size_t const end   = std::min(bounds[c + 1], num_pairs);
        size_t const csize = (end > start) ? (end - start) : size_t{0};

        if (cugraph::detail::triplet_debug_enabled()) {
          size_t _free_b = 0, _total_b = 0;
          cudaMemGetInfo(&_free_b, &_total_b);
          fprintf(stderr,
                  "[CHUNK rank %d] part=%zu chunk=%zu/%zu START csize=%zu result_acc=%zu "
                  "(cuda free=%.2f GiB)\n",
                  handle.get_comms().get_rank(), i, c, num_chunks, csize,
                  result_srcs_acc.size(), _free_b / 1073741824.0);
        }

        rmm::device_uvector<vertex_t> part_srcs(size_t{0}, handle.get_stream());
        rmm::device_uvector<vertex_t> part_dsts(size_t{0}, handle.get_stream());
        auto part_values = allocate_dataframe_buffer<T>(size_t{0}, handle.get_stream());
        accumulate_triplets_for_partition(
          handle,
          graph_view,
          i,
          raft::device_span<vertex_t const>(majors_ptr + start, csize),
          raft::device_span<vertex_t const>(minors_ptr + start, csize),
          edge_src_value_input,
          edge_dst_value_input,
          edge_value_input,
          intersection_op,
          init,
          part_srcs,
          part_dsts,
          part_values,
          external_accumulators ? (*external_accumulators)[i] : nullptr,
          write_slot_canonicalizer,
          use_dense_remote_accumulator,
          lean);
        auto [ps, pd, pv] = finalize_triplet_reduction<GraphViewType, T>(
          handle, graph_view, std::move(part_srcs), std::move(part_dsts), std::move(part_values));
        // Merge this chunk's output into the running accumulator, keeping it bounded to this rank's
        // owned edges (~E/p) rather than the SUM of every chunk's rows (which reintroduces the agg_*
        // blowup). Both operands are already sorted by (src, dst): result_acc is sorted+reduced from
        // the previous chunk, and finalize_triplet_reduction returns a sorted+reduced run. So a
        // merge_by_key of the two sorted runs plus a single reduce_by_key is O(N) per chunk and
        // avoids re-sorting the entire (growing) accumulator every chunk. All rows are already owned
        // by this rank (shuffled per chunk), so this is local -- no comm.
        if (result_srcs_acc.size() == 0) {
          result_srcs_acc   = std::move(ps);
          result_dsts_acc   = std::move(pd);
          result_values_acc = std::move(pv);
        } else if (ps.size() > 0) {
          // Defensive: guarantee the incoming chunk is sorted by (src, dst) before the merge (the
          // finalize path already sorts, but this keeps the merge invariant self-contained and is
          // cheap -- it only sorts one chunk's rows, not the whole accumulator).
          {
            auto ps_key = thrust::make_zip_iterator(ps.begin(), pd.begin());
            thrust::sort_by_key(handle.get_thrust_policy(),
                                ps_key,
                                ps_key + ps.size(),
                                get_dataframe_buffer_begin(pv));
          }
          size_t const merged_size = result_srcs_acc.size() + ps.size();
          rmm::device_uvector<vertex_t> merged_srcs(merged_size, handle.get_stream());
          rmm::device_uvector<vertex_t> merged_dsts(merged_size, handle.get_stream());
          auto merged_values = allocate_dataframe_buffer<T>(merged_size, handle.get_stream());
          auto acc_key =
            thrust::make_zip_iterator(result_srcs_acc.begin(), result_dsts_acc.begin());
          auto ps_key = thrust::make_zip_iterator(ps.begin(), pd.begin());
          thrust::merge_by_key(handle.get_thrust_policy(),
                               acc_key,
                               acc_key + result_srcs_acc.size(),
                               ps_key,
                               ps_key + ps.size(),
                               get_dataframe_buffer_begin(result_values_acc),
                               get_dataframe_buffer_begin(pv),
                               thrust::make_zip_iterator(merged_srcs.begin(), merged_dsts.begin()),
                               get_dataframe_buffer_begin(merged_values));
          // Collapse edges present in both runs with a single pass over the sorted merge.
          rmm::device_uvector<vertex_t> red_srcs(merged_size, handle.get_stream());
          rmm::device_uvector<vertex_t> red_dsts(merged_size, handle.get_stream());
          auto red_values = allocate_dataframe_buffer<T>(merged_size, handle.get_stream());
          auto merged_key = thrust::make_zip_iterator(merged_srcs.begin(), merged_dsts.begin());
          auto red_end    = thrust::reduce_by_key(
            handle.get_thrust_policy(),
            merged_key,
            merged_key + merged_size,
            get_dataframe_buffer_begin(merged_values),
            thrust::make_zip_iterator(red_srcs.begin(), red_dsts.begin()),
            get_dataframe_buffer_begin(red_values));
          auto n = static_cast<size_t>(thrust::distance(
            thrust::make_zip_iterator(red_srcs.begin(), red_dsts.begin()), red_end.first));
          red_srcs.resize(n, handle.get_stream());
          red_dsts.resize(n, handle.get_stream());
          resize_dataframe_buffer(red_values, n, handle.get_stream());
          result_srcs_acc   = std::move(red_srcs);
          result_dsts_acc   = std::move(red_dsts);
          result_values_acc = std::move(red_values);
        }
        if (cugraph::detail::triplet_debug_enabled()) {
          fprintf(stderr,
                  "[CHUNK rank %d] part=%zu chunk=%zu/%zu DONE owned=%zu result_acc(reduced)=%zu\n",
                  handle.get_comms().get_rank(), i, c, num_chunks, ps.size(),
                  result_srcs_acc.size());
        }
      }
    } else {
      accumulate_triplets_for_partition(
        handle,
        graph_view,
        i,
        raft::device_span<vertex_t const>(majors.data(), majors.size()),
        minors_view,
        edge_src_value_input,
        edge_dst_value_input,
        edge_value_input,
        intersection_op,
        init,
        agg_srcs,
        agg_dsts,
        agg_values,
        external_accumulators ? (*external_accumulators)[i] : nullptr,
        write_slot_canonicalizer,
        use_dense_remote_accumulator,
        lean);
    }
  }

  if (per_partition_shuffle) {
    // Final local merge: contributions from different partitions can target the same owned edge.
    // Every row is already owned by this rank (shuffled per partition), so a local sort +
    // reduce_by_key suffices -- no further communication.
    if (result_srcs_acc.size() > 0) {
      auto key_first =
        thrust::make_zip_iterator(result_srcs_acc.begin(), result_dsts_acc.begin());
      thrust::sort_by_key(handle.get_thrust_policy(),
                          key_first,
                          key_first + result_srcs_acc.size(),
                          get_dataframe_buffer_begin(result_values_acc));
      rmm::device_uvector<vertex_t> merged_srcs(result_srcs_acc.size(), handle.get_stream());
      rmm::device_uvector<vertex_t> merged_dsts(result_srcs_acc.size(), handle.get_stream());
      auto merged_values = allocate_dataframe_buffer<T>(result_srcs_acc.size(), handle.get_stream());
      auto merged_end    = thrust::reduce_by_key(
        handle.get_thrust_policy(),
        key_first,
        key_first + result_srcs_acc.size(),
        get_dataframe_buffer_begin(result_values_acc),
        thrust::make_zip_iterator(merged_srcs.begin(), merged_dsts.begin()),
        get_dataframe_buffer_begin(merged_values));
      auto n = static_cast<size_t>(
        thrust::distance(thrust::make_zip_iterator(merged_srcs.begin(), merged_dsts.begin()),
                         merged_end.first));
      merged_srcs.resize(n, handle.get_stream());
      merged_dsts.resize(n, handle.get_stream());
      resize_dataframe_buffer(merged_values, n, handle.get_stream());
      result_srcs_acc   = std::move(merged_srcs);
      result_dsts_acc   = std::move(merged_dsts);
      result_values_acc = std::move(merged_values);
    }
    return std::make_tuple(
      std::move(result_srcs_acc), std::move(result_dsts_acc), std::move(result_values_acc));
  }

  return finalize_triplet_reduction<GraphViewType, T>(
    handle, graph_view, std::move(agg_srcs), std::move(agg_dsts), std::move(agg_values));
}

template <typename GraphViewType,
          typename EdgeSrcValueInputWrapper,
          typename EdgeDstValueInputWrapper,
          typename EdgeValueInputWrapper,
          typename IntersectionOp,
          typename VertexPairIterator,
          typename T,
          typename WriteSlotCanonicalizer = identity_write_slot_canonicalizer_t>
std::tuple<rmm::device_uvector<typename GraphViewType::vertex_type>,
           rmm::device_uvector<typename GraphViewType::vertex_type>,
           dataframe_buffer_type_t<T>>
transform_reduce_triplet_of_minor_nbr_intersection_of_e_endpoints_by_e_edge_list(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  VertexPairIterator vertex_pair_first,
  VertexPairIterator vertex_pair_last,
  EdgeSrcValueInputWrapper edge_src_value_input,
  EdgeDstValueInputWrapper edge_dst_value_input,
  EdgeValueInputWrapper edge_value_input,
  IntersectionOp intersection_op,
  T init,
  std::optional<std::vector<T*>> external_accumulators = std::nullopt,
  bool do_expensive_check                              = false,
  WriteSlotCanonicalizer write_slot_canonicalizer      = WriteSlotCanonicalizer{},
  bool use_dense_remote_accumulator                    = false,
  bool lean                                            = false)
{
  using vertex_t = typename GraphViewType::vertex_type;
  using edge_t   = typename GraphViewType::edge_type;

  if (do_expensive_check) {
    // currently, nothing to do.
  }
  if (external_accumulators) {
    CUGRAPH_EXPECTS(
      external_accumulators->size() == graph_view.number_of_local_edge_partitions(),
      "external_accumulators must have one entry per local edge partition.");
  }

  // Per-edge (src, dst, value) contributions, accumulated across all local edge partitions; combined
  // once after the loop (see finalize_triplet_reduction).
  rmm::device_uvector<vertex_t> agg_srcs(size_t{0}, handle.get_stream());
  rmm::device_uvector<vertex_t> agg_dsts(size_t{0}, handle.get_stream());
  auto agg_values = allocate_dataframe_buffer<T>(size_t{0}, handle.get_stream());

  // Input pairs are assumed rank-local (pre-shuffled by the caller). Group them by local edge
  // partition, then run the shared per-partition core on each group.
  auto num_input_pairs =
    static_cast<size_t>(cuda::std::distance(vertex_pair_first, vertex_pair_last));

  rmm::device_uvector<size_t> vertex_pair_indices(num_input_pairs, handle.get_stream());
  thrust::sequence(
    handle.get_thrust_policy(), vertex_pair_indices.begin(), vertex_pair_indices.end(), size_t{0});

  std::vector<vertex_t> h_major_range_lasts(graph_view.number_of_local_edge_partitions());
  for (size_t i = 0; i < graph_view.number_of_local_edge_partitions(); ++i) {
    if constexpr (GraphViewType::is_storage_transposed) {
      h_major_range_lasts[i] = graph_view.local_edge_partition_dst_range_last(i);
    } else {
      h_major_range_lasts[i] = graph_view.local_edge_partition_src_range_last(i);
    }
  }
  rmm::device_uvector<vertex_t> d_major_range_lasts(h_major_range_lasts.size(),
                                                    handle.get_stream());
  raft::update_device(d_major_range_lasts.data(),
                      h_major_range_lasts.data(),
                      h_major_range_lasts.size(),
                      handle.get_stream());
  auto d_group_sizes = groupby_and_count(
    vertex_pair_indices.begin(),
    vertex_pair_indices.end(),
    detail::triplet_streaming::compute_local_edge_partition_id_t<VertexPairIterator>{
      vertex_pair_first,
      graph_view.number_of_local_edge_partitions(),
      raft::device_span<vertex_t const>(d_major_range_lasts.data(), d_major_range_lasts.size())},
    static_cast<int>(graph_view.number_of_local_edge_partitions()),
    std::numeric_limits<size_t>::max(),
    handle.get_stream());
  std::vector<size_t> h_group_sizes(d_group_sizes.size());
  raft::update_host(
    h_group_sizes.data(), d_group_sizes.data(), d_group_sizes.size(), handle.get_stream());
  handle.sync_stream();
  std::vector<size_t> h_group_displacements(h_group_sizes.size());
  std::exclusive_scan(
    h_group_sizes.begin(), h_group_sizes.end(), h_group_displacements.begin(), size_t{0});

  bool const _el_kdbg = []() {
    auto* e = std::getenv("KTRUSS_DEBUG_TIMING");
    return e != nullptr && e[0] == '1';
  }();
  int const _el_krank = GraphViewType::is_multi_gpu ? handle.get_comms().get_rank() : 0;

  // --- Gather-bound chunking setup (same as all-edges overload) ---
  double el_chunk_mem_gib = 0.0;
  if constexpr (GraphViewType::is_multi_gpu) {
    const char* _cenv = std::getenv("TRIPLET_CHUNK_MEM_GIB");
    if (_cenv != nullptr) { el_chunk_mem_gib = std::atof(_cenv); }
  }
  bool const el_chunking =
    (el_chunk_mem_gib != 0.0) && GraphViewType::is_multi_gpu;

  std::optional<cugraph::kv_store_t<vertex_t, edge_t, true>> el_deg_kv{std::nullopt};
  std::vector<vertex_t> el_vpart_lasts;
  rmm::device_uvector<vertex_t> el_vpart_lasts_d(size_t{0}, handle.get_stream());
  if (el_chunking) {
    auto local_out_deg  = graph_view.compute_out_degrees(handle);
    auto const range_first = graph_view.local_vertex_partition_range_first();
    auto keys = rmm::device_uvector<vertex_t>(local_out_deg.size(), handle.get_stream());
    thrust::sequence(handle.get_thrust_policy(), keys.begin(), keys.end(), range_first);
    el_deg_kv.emplace(keys.begin(), keys.end(), local_out_deg.data(),
                      edge_t{0}, true, handle.get_stream());
    auto range_lasts_span = graph_view.vertex_partition_range_lasts();
    el_vpart_lasts.assign(range_lasts_span.begin(), range_lasts_span.end());
    el_vpart_lasts_d.resize(el_vpart_lasts.size(), handle.get_stream());
    raft::update_device(el_vpart_lasts_d.data(), el_vpart_lasts.data(),
                        el_vpart_lasts.size(), handle.get_stream());
  }

  if constexpr (GraphViewType::is_multi_gpu) {
    if (_el_kdbg) {
      handle.get_stream().synchronize();
      handle.get_comms().barrier();
      fprintf(stderr, "    [EDGELIST_DBG rank=%d] num_partitions=%zu total_pairs=%zu el_chunking=%d\n",
        _el_krank, graph_view.number_of_local_edge_partitions(),
        static_cast<size_t>(cuda::std::distance(vertex_pair_first, vertex_pair_last)),
        static_cast<int>(el_chunking));
      for (size_t pi = 0; pi < h_group_sizes.size(); ++pi) {
        fprintf(stderr, "    [EDGELIST_DBG rank=%d] partition %zu: group_size=%zu\n",
          _el_krank, pi, h_group_sizes[pi]);
      }
      fflush(stderr);
    }
  }

  for (size_t i = 0; i < graph_view.number_of_local_edge_partitions(); ++i) {
    auto group_first = vertex_pair_indices.begin() + h_group_displacements[i];
    auto group_size  = h_group_sizes[i];

    if constexpr (GraphViewType::is_multi_gpu) {
      if (_el_kdbg) {
        handle.get_stream().synchronize();
        handle.get_comms().barrier();
        fprintf(stderr, "    [EDGELIST_DBG rank=%d] >> ENTER partition=%zu group_size=%zu\n",
          _el_krank, i, group_size);
        fflush(stderr);
      }
    }

    cugraph::detail::mem_track(("edgelist: part=" + std::to_string(i) + " before majors/minors alloc (n=" + std::to_string(group_size) + ")").c_str(), _el_krank);
    rmm::device_uvector<vertex_t> majors(group_size, handle.get_stream());
    rmm::device_uvector<vertex_t> minors(group_size, handle.get_stream());
    cugraph::detail::mem_track(("edgelist: part=" + std::to_string(i) + " after majors/minors alloc").c_str(), _el_krank);
    auto pair_first = thrust::make_zip_iterator(majors.begin(), minors.begin());
    thrust::gather(handle.get_thrust_policy(),
                   group_first,
                   group_first + group_size,
                   vertex_pair_first,
                   pair_first);
    thrust::sort(handle.get_thrust_policy(), pair_first, pair_first + group_size);

    size_t const num_pairs = group_size;

    if (el_chunking) {
      // Budget computation (same as all-edges overload)
      double budget_bytes = 0.0;
      if (el_chunk_mem_gib > 0.0) {
        budget_bytes = el_chunk_mem_gib * 1073741824.0;
      } else if (el_chunk_mem_gib < 0.0) {
        double frac = 0.8;
        {
          const char* _frac_env = std::getenv("TRIPLET_CHUNK_MEM_FRAC");
          if (_frac_env != nullptr) {
            double f = std::atof(_frac_env);
            if (f > 0.0 && f <= 1.0) { frac = f; }
          }
        }
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        size_t avail = cugraph::detail::query_pool_free_or(free_b);
        budget_bytes = static_cast<double>(avail) * frac;
      }

      // Build union_v1 + degree prefix across minor_comm
      auto& comm       = handle.get_comms();
      auto& minor_comm = handle.get_subcomm(cugraph::partition_manager::minor_comm_name());
      auto const minor_comm_size = minor_comm.get_size();

      rmm::device_uvector<vertex_t> local_v1(num_pairs, handle.get_stream());
      thrust::copy(handle.get_thrust_policy(), minors.data(),
                   minors.data() + num_pairs, local_v1.begin());
      thrust::sort(handle.get_thrust_policy(), local_v1.begin(), local_v1.end());
      local_v1.resize(
        static_cast<size_t>(thrust::distance(
          local_v1.begin(),
          thrust::unique(handle.get_thrust_policy(), local_v1.begin(), local_v1.end()))),
        handle.get_stream());

      auto const* lasts_ptr = el_vpart_lasts_d.data();
      int const nparts      = static_cast<int>(el_vpart_lasts_d.size());
      int const major_cs    = static_cast<int>(handle.get_subcomm(
        cugraph::partition_manager::major_comm_name()).get_size());
      int const minor_cs    = static_cast<int>(minor_comm.get_size());
      auto local_deg = cugraph::collect_values_for_keys(
        comm, el_deg_kv->view(), local_v1.begin(), local_v1.end(),
        cuda::proclaim_return_type<int>(
          [lasts_ptr, nparts, major_cs, minor_cs] __device__(vertex_t v) {
            int vpid = static_cast<int>(thrust::distance(
              lasts_ptr,
              thrust::upper_bound(thrust::seq, lasts_ptr, lasts_ptr + nparts, v)));
            return cugraph::partition_manager::
              compute_global_comm_rank_from_vertex_partition_id(major_cs, minor_cs, vpid);
          }),
        handle.get_stream());

      auto my_v1_size  = local_v1.size();
      auto my_deg_size = local_deg.size();
      auto mc_v1_sizes  = host_scalar_allgather(minor_comm, my_v1_size, handle.get_stream());
      auto mc_deg_sizes = host_scalar_allgather(minor_comm, my_deg_size, handle.get_stream());
      std::vector<size_t> mc_v1_displs(minor_comm_size, size_t{0});
      std::vector<size_t> mc_deg_displs(minor_comm_size, size_t{0});
      size_t total_v1 = 0, total_deg = 0;
      for (int r = 0; r < minor_comm_size; ++r) {
        mc_v1_displs[r]  = total_v1;
        mc_deg_displs[r] = total_deg;
        total_v1  += mc_v1_sizes[r];
        total_deg += mc_deg_sizes[r];
      }
      rmm::device_uvector<vertex_t> u_v1(total_v1, handle.get_stream());
      rmm::device_uvector<edge_t>   u_deg(total_deg, handle.get_stream());
      cugraph::device_allgatherv(
        minor_comm, local_v1.data(), u_v1.begin(),
        raft::host_span<size_t const>(mc_v1_sizes.data(), mc_v1_sizes.size()),
        raft::host_span<size_t const>(mc_v1_displs.data(), mc_v1_displs.size()),
        handle.get_stream());
      cugraph::device_allgatherv(
        minor_comm, local_deg.data(), u_deg.begin(),
        raft::host_span<size_t const>(mc_deg_sizes.data(), mc_deg_sizes.size()),
        raft::host_span<size_t const>(mc_deg_displs.data(), mc_deg_displs.size()),
        handle.get_stream());
      local_v1.resize(0, handle.get_stream());
      local_v1.shrink_to_fit(handle.get_stream());

      thrust::sort_by_key(handle.get_thrust_policy(), u_v1.begin(), u_v1.end(), u_deg.begin());
      auto uend = thrust::unique_by_key(
        handle.get_thrust_policy(), u_v1.begin(), u_v1.end(), u_deg.begin());
      size_t un = static_cast<size_t>(thrust::distance(u_v1.begin(), uend.first));
      u_v1.resize(un, handle.get_stream());
      u_deg.resize(un, handle.get_stream());

      rmm::device_uvector<vertex_t> union_v1 = std::move(u_v1);
      rmm::device_uvector<edge_t> union_prefix(un, handle.get_stream());
      thrust::exclusive_scan(handle.get_thrust_policy(), u_deg.begin(), u_deg.end(),
                             union_prefix.begin(), edge_t{0});
      edge_t partition_present_deg = thrust::reduce(
        handle.get_thrust_policy(), u_deg.begin(), u_deg.end(), edge_t{0});
      edge_t partition_max_deg = thrust::reduce(handle.get_thrust_policy(), u_deg.begin(), u_deg.end(),
                                                edge_t{0}, thrust::maximum<edge_t>{});

      constexpr double kShuffleTransientFactor = 2.5;
      double const bytes_per_deg =
        static_cast<double>(sizeof(vertex_t) + sizeof(T)) * kShuffleTransientFactor;
      size_t num_chunks_local = 1;
      if (budget_bytes > 0.0 && partition_present_deg > 0) {
        double const budget_deg = std::max(1.0, budget_bytes / bytes_per_deg);
        num_chunks_local = std::max<size_t>(
          size_t{1},
          static_cast<size_t>((static_cast<double>(partition_present_deg) + budget_deg - 1.0) / budget_deg));
      }
      size_t num_chunks = host_scalar_allreduce(
        handle.get_comms(), num_chunks_local, raft::comms::op_t::MAX, handle.get_stream());
      if (num_chunks == 0) { num_chunks = 1; }

      cugraph::detail::mem_track(("edgelist: part=" + std::to_string(i) + " el_chunks=" + std::to_string(num_chunks) + " present_deg=" + std::to_string(partition_present_deg)).c_str(), _el_krank);

      // Band-assign pairs and permute into chunk-contiguous order
      rmm::device_uvector<vertex_t> ck_majors(num_pairs, handle.get_stream());
      rmm::device_uvector<vertex_t> ck_minors(num_pairs, handle.get_stream());
      std::vector<size_t> bounds(num_chunks + 1, num_pairs);
      bounds[0] = 0;
      vertex_t const* majors_ptr = majors.data();
      vertex_t const* minors_ptr = minors.data();
      if (num_chunks > 1) {
        edge_t const band_width =
          std::max<edge_t>(edge_t{1}, (partition_present_deg + static_cast<edge_t>(num_chunks) - 1) /
                                        static_cast<edge_t>(num_chunks));
        auto const* uv1_ptr   = union_v1.data();
        auto const* uprfx_ptr = union_prefix.data();
        size_t const uv1_size = union_v1.size();
        rmm::device_uvector<size_t> ck_band(num_pairs, handle.get_stream());
        thrust::transform(
          handle.get_thrust_policy(), minors.data(), minors.data() + num_pairs, ck_band.begin(),
          cuda::proclaim_return_type<size_t>(
            [uv1_ptr, uprfx_ptr, uv1_size, band_width, num_chunks] __device__(vertex_t v1) {
              auto pos = thrust::lower_bound(thrust::seq, uv1_ptr, uv1_ptr + uv1_size, v1);
              size_t idx = static_cast<size_t>(thrust::distance(uv1_ptr, pos));
              if (idx >= uv1_size) { return num_chunks - 1; }
              size_t b = static_cast<size_t>(uprfx_ptr[idx] / band_width);
              return b >= num_chunks ? num_chunks - 1 : b;
            }));
        rmm::device_uvector<size_t> band_offsets(num_chunks, handle.get_stream());
        thrust::fill(handle.get_thrust_policy(), band_offsets.begin(), band_offsets.end(), size_t{0});
        {
          auto* bo = band_offsets.data();
          auto const* bp = ck_band.data();
          thrust::for_each(handle.get_thrust_policy(),
                           thrust::make_counting_iterator(size_t{0}),
                           thrust::make_counting_iterator(num_pairs),
                           [bo, bp] __device__(size_t j) {
                             atomicAdd(reinterpret_cast<unsigned long long*>(bo + bp[j]),
                                       static_cast<unsigned long long>(1));
                           });
        }
        thrust::exclusive_scan(handle.get_thrust_policy(),
                               band_offsets.begin(), band_offsets.end(),
                               band_offsets.begin(), size_t{0});
        raft::update_host(bounds.data(), band_offsets.data(), num_chunks, handle.get_stream());
        handle.sync_stream();
        bounds[num_chunks] = num_pairs;
        {
          rmm::device_uvector<size_t> cursor(num_chunks, handle.get_stream());
          thrust::copy(handle.get_thrust_policy(), band_offsets.begin(), band_offsets.end(), cursor.begin());
          auto* cur      = cursor.data();
          auto const* bp = ck_band.data();
          auto const* sm = majors.data();
          auto const* sn = minors.data();
          auto* dm       = ck_majors.data();
          auto* dn       = ck_minors.data();
          thrust::for_each(handle.get_thrust_policy(),
                           thrust::make_counting_iterator(size_t{0}),
                           thrust::make_counting_iterator(num_pairs),
                           [cur, bp, sm, sn, dm, dn] __device__(size_t j) {
                             size_t pos = static_cast<size_t>(
                               atomicAdd(reinterpret_cast<unsigned long long*>(cur + bp[j]),
                                         static_cast<unsigned long long>(1)));
                             dm[pos] = sm[j];
                             dn[pos] = sn[j];
                           });
        }
        majors_ptr = ck_majors.data();
        minors_ptr = ck_minors.data();
      }

      for (size_t c = 0; c < num_chunks; ++c) {
        size_t const start = std::min(bounds[c], num_pairs);
        size_t const end   = std::min(bounds[c + 1], num_pairs);
        size_t const csize = (end > start) ? (end - start) : size_t{0};
        cugraph::detail::mem_track(("edgelist: part=" + std::to_string(i) + " chunk=" + std::to_string(c) + "/" + std::to_string(num_chunks) + " csize=" + std::to_string(csize)).c_str(), _el_krank);

        accumulate_triplets_for_partition(
          handle,
          graph_view,
          i,
          raft::device_span<vertex_t const>(majors_ptr + start, csize),
          raft::device_span<vertex_t const>(minors_ptr + start, csize),
          edge_src_value_input,
          edge_dst_value_input,
          edge_value_input,
          intersection_op,
          init,
          agg_srcs,
          agg_dsts,
          agg_values,
          external_accumulators ? (*external_accumulators)[i] : nullptr,
          write_slot_canonicalizer,
          use_dense_remote_accumulator,
          lean);
      }
    } else {
      accumulate_triplets_for_partition(
        handle,
        graph_view,
        i,
        raft::device_span<vertex_t const>(majors.data(), majors.size()),
        raft::device_span<vertex_t const>(minors.data(), minors.size()),
        edge_src_value_input,
        edge_dst_value_input,
        edge_value_input,
        intersection_op,
        init,
        agg_srcs,
        agg_dsts,
        agg_values,
        external_accumulators ? (*external_accumulators)[i] : nullptr,
        write_slot_canonicalizer,
        use_dense_remote_accumulator,
        lean);
    }

    if constexpr (GraphViewType::is_multi_gpu) {
      if (_el_kdbg) {
        handle.get_stream().synchronize();
        handle.get_comms().barrier();
        fprintf(stderr, "    [EDGELIST_DBG rank=%d] >> EXIT partition=%zu DONE\n",
          _el_krank, i);
        fflush(stderr);
      }
    }
  }

  if constexpr (GraphViewType::is_multi_gpu) {
    if (_el_kdbg) {
      handle.get_stream().synchronize();
      handle.get_comms().barrier();
      fprintf(stderr, "    [EDGELIST_DBG rank=%d] all partitions done, entering finalize agg_size=%zu\n",
        _el_krank, agg_srcs.size());
      fflush(stderr);
    }
  }

  auto result = finalize_triplet_reduction<GraphViewType, T>(
    handle, graph_view, std::move(agg_srcs), std::move(agg_dsts), std::move(agg_values));

  if constexpr (GraphViewType::is_multi_gpu) {
    if (_el_kdbg) {
      handle.get_stream().synchronize();
      handle.get_comms().barrier();
      fprintf(stderr, "    [EDGELIST_DBG rank=%d] finalize DONE result_size=%zu\n",
        _el_krank, std::get<0>(result).size());
      fflush(stderr);
    }
  }

  return result;
}


}  // namespace detail

/**
 * @brief Iterate over each edge and apply a functor to each vertex in the common source neighbor
 * list of the edge endpoints, reduce the functor output values per-edge.
 *
 * Iterate over every edge; intersect source neighbor lists of source vertex & destination vertex;
 * invoke a user-provided functor once per vertex r in the intersection (i.e. once per
 * (edge, intersection vertex) triplet), and reduce the functor output values (cuda::std::tuple of
 * two values having the same type: one for the edge (src, dst), and one for each supporting edge
 * (the (src, r) & (dst, r) edges)) per-edge. The functor is invoked once per vertex r in the
 * intersection, so it can emit a different value for each (edge, r) triplet. We may add a per-edge
 * variant (transform_reduce_src_nbr_intersection_of_e_endpoints_by_e) in the future that invokes
 * the functor once per edge with the full intersection list, for callers whose emitted value does
 * not vary per intersection vertex. The functor output values are reduced per-edge by summation
 * (each @p intersection_op return value is added into @p init); we may add a reduce_op parameter in
 * the future to support other reductions (e.g. minimum or maximum), as in cugraph's
 * per_v_transform_reduce_* primitives. This function is inspired by thrust::transform_reduce().
 *
 * @tparam GraphViewType Type of the passed non-owning graph object.
 * @tparam EdgeSrcValueInputWrapper Type of the wrapper for edge source property values.
 * @tparam EdgeDstValueInputWrapper Type of the wrapper for edge destination property values.
 * @tparam EdgeValueInputWrapper Type of the wrapper for supporting-edge property values (the
 * (src, r) and (dst, r) edges); use cugraph::edge_dummy_property_t::view() if @p intersection_op
 * does not access supporting-edge property values.
 * @tparam IntersectionOp Type of the septenary per (edge, intersection vertex) operator.
 * @tparam T Type of the per-edge reduction value. Currently restricted to a scalar arithmetic type:
 * contributions are accumulated with cuda::atomic_ref<T>::fetch_add and merged with a plain
 * reduce_by_key (cuda::std::plus). Supporting a tuple T (or non-additive reductions) would accumulate
 * with cugraph::atomic_add (which handles a tuple T element-wise) and reduce with
 * property_op<T, cuda::std::plus> or a reduce_op, as transform_reduce_e and
 * transform_reduce_src_dst_nbr_intersection_of_e_endpoints_by_v do.
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Non-owning graph object.
 * @param edge_src_value_input Wrapper used to access source input property values (for the edge
 * sources assigned to this process in multi-GPU). Use either cugraph::edge_src_property_t::view()
 * (if @p intersection_op needs to access source property values) or
 * cugraph::edge_src_dummy_property_t::view() (if @p intersection_op does not access source property
 * values). Use update_edge_src_property to fill the wrapper.
 * @param edge_dst_value_input Wrapper used to access destination input property values (for the
 * edge destinations assigned to this process in multi-GPU). Use either
 * cugraph::edge_dst_property_t::view() (if @p intersection_op needs to access destination property
 * values) or cugraph::edge_dst_dummy_property_t::view() (if @p intersection_op does not access
 * destination property values). Use update_edge_dst_property to fill the wrapper.
 * @param edge_value_input Wrapper used to access supporting-edge property values for the (src, r)
 * and (dst, r) edges. Use cugraph::edge_property_t::view() (if @p intersection_op needs them) or
 * cugraph::edge_dummy_property_t::view() (if it does not).
 * @param intersection_op septenary operator takes edge source, edge destination, property values for
 * the source, property values for the destination, one vertex r in the intersection of edge
 * source & destination vertices' source neighbors, and the property values of the supporting edges
 * (src, r) and (dst, r) (cuda::std::nullopt when @p edge_value_input is a dummy property), and
 * returns a cuda::std::tuple of two values: one value for the edge (src, dst) and one value for each
 * supporting edge (src, r) and (dst, r).
 * @param init Initial value to be added to the reduced @p intersection_op return values for each
 * edge.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of three device vectors (srcs, dsts, values): for each edge with a non-init reduced
 * value, its source vertex, destination vertex, and reduced value.
 */
template <typename GraphViewType,
          typename EdgeSrcValueInputWrapper,
          typename EdgeDstValueInputWrapper,
          typename EdgeValueInputWrapper,
          typename IntersectionOp,
          typename T>
std::tuple<rmm::device_uvector<typename GraphViewType::vertex_type>,
           rmm::device_uvector<typename GraphViewType::vertex_type>,
           dataframe_buffer_type_t<T>>
transform_reduce_triplet_of_src_nbr_intersection_of_e_endpoints_by_e(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  EdgeSrcValueInputWrapper edge_src_value_input,
  EdgeDstValueInputWrapper edge_dst_value_input,
  EdgeValueInputWrapper edge_value_input,
  IntersectionOp intersection_op,
  T init,
  bool use_dense_remote_accumulator = false,
  bool do_expensive_check           = false)
{
  static_assert(GraphViewType::is_storage_transposed);

  // Pass `std::nullopt` for the `external_accumulators` hook (cuGraph-side extension; not exposed
  // on this public overload) so the detail function falls back to the upstream materialize+scatter
  // pipeline. Without this, `do_expensive_check` would otherwise bind to the
  // `external_accumulators` parameter and the call would fail to compile.
  return detail::transform_reduce_triplet_of_minor_nbr_intersection_of_e_endpoints_by_e(
    handle,
    graph_view,
    edge_src_value_input,
    edge_dst_value_input,
    edge_value_input,
    intersection_op,
    init,
    std::optional<std::vector<T*>>{std::nullopt},
    do_expensive_check,
    detail::identity_write_slot_canonicalizer_t{},
    use_dense_remote_accumulator);
}

/**
 * @brief Iterate over each edge and apply a functor to each vertex in the common destination
 * neighbor list of the edge endpoints, reduce the functor output values per-edge.
 *
 * Iterate over every edge; intersect destination neighbor lists of source vertex & destination
 * vertex; invoke a user-provided functor once per vertex r in the intersection (i.e. once per
 * (edge, intersection vertex) triplet), and reduce the functor output values (cuda::std::tuple of
 * two values having the same type: one for the edge (src, dst), and one for each supporting edge
 * (the (src, r) & (dst, r) edges)) per-edge. The functor is invoked once per vertex r in the
 * intersection, so it can emit a different value for each (edge, r) triplet. We may add a per-edge
 * variant (transform_reduce_dst_nbr_intersection_of_e_endpoints_by_e) in the future that invokes
 * the functor once per edge with the full intersection list, for callers whose emitted value does
 * not vary per intersection vertex. The functor output values are reduced per-edge by summation
 * (each @p intersection_op return value is added into @p init); we may add a reduce_op parameter in
 * the future to support other reductions (e.g. minimum or maximum), as in cugraph's
 * per_v_transform_reduce_* primitives. This function is inspired by thrust::transform_reduce().
 *
 * @tparam GraphViewType Type of the passed non-owning graph object.
 * @tparam EdgeSrcValueInputWrapper Type of the wrapper for edge source property values.
 * @tparam EdgeDstValueInputWrapper Type of the wrapper for edge destination property values.
 * @tparam EdgeValueInputWrapper Type of the wrapper for supporting-edge property values (the
 * (src, r) and (dst, r) edges); use cugraph::edge_dummy_property_t::view() if @p intersection_op
 * does not access supporting-edge property values.
 * @tparam IntersectionOp Type of the septenary per (edge, intersection vertex) operator.
 * @tparam T Type of the per-edge reduction value. Currently restricted to a scalar arithmetic type:
 * contributions are accumulated with cuda::atomic_ref<T>::fetch_add and merged with a plain
 * reduce_by_key (cuda::std::plus). Supporting a tuple T (or non-additive reductions) would accumulate
 * with cugraph::atomic_add (which handles a tuple T element-wise) and reduce with
 * property_op<T, cuda::std::plus> or a reduce_op, as transform_reduce_e and
 * transform_reduce_src_dst_nbr_intersection_of_e_endpoints_by_v do.
 * @param handle RAFT handle object to encapsulate resources (e.g. CUDA stream, communicator, and
 * handles to various CUDA libraries) to run graph algorithms.
 * @param graph_view Non-owning graph object.
 * @param edge_src_value_input Wrapper used to access source input property values (for the edge
 * sources assigned to this process in multi-GPU). Use either cugraph::edge_src_property_t::view()
 * (if @p intersection_op needs to access source property values) or
 * cugraph::edge_src_dummy_property_t::view() (if @p intersection_op does not access source property
 * values). Use update_edge_src_property to fill the wrapper.
 * @param edge_dst_value_input Wrapper used to access destination input property values (for the
 * edge destinations assigned to this process in multi-GPU). Use either
 * cugraph::edge_dst_property_t::view() (if @p intersection_op needs to access destination property
 * values) or cugraph::edge_dst_dummy_property_t::view() (if @p intersection_op does not access
 * destination property values). Use update_edge_dst_property to fill the wrapper.
 * @param edge_value_input Wrapper used to access supporting-edge property values for the (src, r)
 * and (dst, r) edges. Use cugraph::edge_property_t::view() (if @p intersection_op needs them) or
 * cugraph::edge_dummy_property_t::view() (if it does not).
 * @param intersection_op septenary operator takes edge source, edge destination, property values for
 * the source, property values for the destination, one vertex r in the intersection of edge
 * source & destination vertices' destination neighbors, and the property values of the supporting
 * edges (src, r) and (dst, r) (cuda::std::nullopt when @p edge_value_input is a dummy property), and
 * returns a cuda::std::tuple of two values: one value for the edge (src, dst) and one value for each
 * supporting edge (src, r) and (dst, r).
 * @param init Initial value to be added to the reduced @p intersection_op return values for each
 * edge.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of three device vectors (srcs, dsts, values): for each edge with a non-init reduced
 * value, its source vertex, destination vertex, and reduced value.
 */
template <typename GraphViewType,
          typename EdgeSrcValueInputWrapper,
          typename EdgeDstValueInputWrapper,
          typename EdgeValueInputWrapper,
          typename IntersectionOp,
          typename T>
std::tuple<rmm::device_uvector<typename GraphViewType::vertex_type>,
           rmm::device_uvector<typename GraphViewType::vertex_type>,
           dataframe_buffer_type_t<T>>
transform_reduce_triplet_of_dst_nbr_intersection_of_e_endpoints_by_e(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  EdgeSrcValueInputWrapper edge_src_value_input,
  EdgeDstValueInputWrapper edge_dst_value_input,
  EdgeValueInputWrapper edge_value_input,
  IntersectionOp intersection_op,
  T init,
  bool use_dense_remote_accumulator                   = false,
  std::optional<std::vector<T*>> external_accumulators = std::nullopt,
  bool do_expensive_check                              = false)
{
  static_assert(!GraphViewType::is_storage_transposed);

  return detail::transform_reduce_triplet_of_minor_nbr_intersection_of_e_endpoints_by_e(
    handle,
    graph_view,
    edge_src_value_input,
    edge_dst_value_input,
    edge_value_input,
    intersection_op,
    init,
    std::move(external_accumulators),
    do_expensive_check,
    detail::identity_write_slot_canonicalizer_t{},
    use_dense_remote_accumulator);
}

/**
 * @brief Same as transform_reduce_triplet_of_src_nbr_intersection_of_e_endpoints_by_e, but restricted
 * to a caller-supplied list of edges (vertex pairs) instead of every edge in @p graph_view.
 *
 * For each input (src, dst) pair, intersect the source neighbor lists of src & dst, invoke @p
 * intersection_op once per vertex r in the intersection, and reduce the functor output values
 * per-edge (identical semantics to the all-edges overload). This is the subset form used by, e.g.,
 * k-truss peeling, which processes a shrinking set of edges each iteration.
 *
 * In multi-GPU the input pairs are assumed to be rank-local (each rank passes the edges it owns),
 * matching the per_v_pair_* convention. The per-edge reduced values returned are still routed to the
 * rank that owns each edge.
 *
 * @tparam GraphViewType Type of the passed non-owning graph object.
 * @tparam EdgeSrcValueInputWrapper Type of the wrapper for edge source property values.
 * @tparam EdgeDstValueInputWrapper Type of the wrapper for edge destination property values.
 * @tparam EdgeValueInputWrapper Type of the wrapper for supporting-edge property values.
 * @tparam IntersectionOp Type of the septenary per (edge, intersection vertex) operator.
 * @tparam VertexPairIterator Type of the iterator over (src, dst) vertex pairs.
 * @tparam T Type of the per-edge reduction value.
 * @param handle RAFT handle object.
 * @param graph_view Non-owning graph object.
 * @param vertex_pair_first Iterator to the first (src, dst) input pair.
 * @param vertex_pair_last Iterator to the last (exclusive) (src, dst) input pair.
 * @param edge_src_value_input Wrapper used to access source input property values.
 * @param edge_dst_value_input Wrapper used to access destination input property values.
 * @param edge_value_input Wrapper used to access supporting-edge property values.
 * @param intersection_op septenary per (edge, intersection vertex) operator (see the all-edges
 * overload).
 * @param init Initial value to be added to the reduced @p intersection_op return values for each edge.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of three device vectors (srcs, dsts, values): for each input edge with a non-init
 * reduced value, its source vertex, destination vertex, and reduced value.
 */
template <typename GraphViewType,
          typename EdgeSrcValueInputWrapper,
          typename EdgeDstValueInputWrapper,
          typename EdgeValueInputWrapper,
          typename IntersectionOp,
          typename VertexPairIterator,
          typename T>
std::tuple<rmm::device_uvector<typename GraphViewType::vertex_type>,
           rmm::device_uvector<typename GraphViewType::vertex_type>,
           dataframe_buffer_type_t<T>>
transform_reduce_triplet_of_src_nbr_intersection_of_e_endpoints_by_e(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  VertexPairIterator vertex_pair_first,
  VertexPairIterator vertex_pair_last,
  EdgeSrcValueInputWrapper edge_src_value_input,
  EdgeDstValueInputWrapper edge_dst_value_input,
  EdgeValueInputWrapper edge_value_input,
  IntersectionOp intersection_op,
  T init,
  bool do_expensive_check           = false,
  bool use_dense_remote_accumulator = false)
{
  static_assert(GraphViewType::is_storage_transposed);

  // See note on the all-edges overload: pass an explicit `nullopt` for `external_accumulators`
  // before `do_expensive_check` so positional binding is correct.
  return detail::transform_reduce_triplet_of_minor_nbr_intersection_of_e_endpoints_by_e_edge_list(
    handle,
    graph_view,
    vertex_pair_first,
    vertex_pair_last,
    edge_src_value_input,
    edge_dst_value_input,
    edge_value_input,
    intersection_op,
    init,
    std::optional<std::vector<T*>>{std::nullopt},
    do_expensive_check,
    detail::identity_write_slot_canonicalizer_t{},
    use_dense_remote_accumulator);
}

/**
 * @brief Same as transform_reduce_triplet_of_dst_nbr_intersection_of_e_endpoints_by_e, but restricted
 * to a caller-supplied list of edges (vertex pairs) instead of every edge in @p graph_view.
 *
 * For each input (src, dst) pair, intersect the destination neighbor lists of src & dst, invoke @p
 * intersection_op once per vertex r in the intersection, and reduce the functor output values
 * per-edge (identical semantics to the all-edges overload). This is the subset form used by, e.g.,
 * k-truss peeling, which processes a shrinking set of edges each iteration.
 *
 * In multi-GPU the input pairs are assumed to be rank-local (each rank passes the edges it owns),
 * matching the per_v_pair_* convention. The per-edge reduced values returned are still routed to the
 * rank that owns each edge.
 *
 * @tparam GraphViewType Type of the passed non-owning graph object.
 * @tparam EdgeSrcValueInputWrapper Type of the wrapper for edge source property values.
 * @tparam EdgeDstValueInputWrapper Type of the wrapper for edge destination property values.
 * @tparam EdgeValueInputWrapper Type of the wrapper for supporting-edge property values.
 * @tparam IntersectionOp Type of the septenary per (edge, intersection vertex) operator.
 * @tparam VertexPairIterator Type of the iterator over (src, dst) vertex pairs.
 * @tparam T Type of the per-edge reduction value.
 * @param handle RAFT handle object.
 * @param graph_view Non-owning graph object.
 * @param vertex_pair_first Iterator to the first (src, dst) input pair.
 * @param vertex_pair_last Iterator to the last (exclusive) (src, dst) input pair.
 * @param edge_src_value_input Wrapper used to access source input property values.
 * @param edge_dst_value_input Wrapper used to access destination input property values.
 * @param edge_value_input Wrapper used to access supporting-edge property values.
 * @param intersection_op septenary per (edge, intersection vertex) operator (see the all-edges
 * overload).
 * @param init Initial value to be added to the reduced @p intersection_op return values for each edge.
 * @param do_expensive_check A flag to run expensive checks for input arguments (if set to `true`).
 * @return Tuple of three device vectors (srcs, dsts, values): for each input edge with a non-init
 * reduced value, its source vertex, destination vertex, and reduced value.
 */
template <typename GraphViewType,
          typename EdgeSrcValueInputWrapper,
          typename EdgeDstValueInputWrapper,
          typename EdgeValueInputWrapper,
          typename IntersectionOp,
          typename VertexPairIterator,
          typename T>
std::tuple<rmm::device_uvector<typename GraphViewType::vertex_type>,
           rmm::device_uvector<typename GraphViewType::vertex_type>,
           dataframe_buffer_type_t<T>>
transform_reduce_triplet_of_dst_nbr_intersection_of_e_endpoints_by_e(
  raft::handle_t const& handle,
  GraphViewType const& graph_view,
  VertexPairIterator vertex_pair_first,
  VertexPairIterator vertex_pair_last,
  EdgeSrcValueInputWrapper edge_src_value_input,
  EdgeDstValueInputWrapper edge_dst_value_input,
  EdgeValueInputWrapper edge_value_input,
  IntersectionOp intersection_op,
  T init,
  bool do_expensive_check           = false,
  bool use_dense_remote_accumulator = false)
{
  static_assert(!GraphViewType::is_storage_transposed);

  // See note on the all-edges overload: pass an explicit `nullopt` for `external_accumulators`
  // before `do_expensive_check` so positional binding is correct.
  return detail::transform_reduce_triplet_of_minor_nbr_intersection_of_e_endpoints_by_e_edge_list(
    handle,
    graph_view,
    vertex_pair_first,
    vertex_pair_last,
    edge_src_value_input,
    edge_dst_value_input,
    edge_value_input,
    intersection_op,
    init,
    std::optional<std::vector<T*>>{std::nullopt},
    do_expensive_check,
    detail::identity_write_slot_canonicalizer_t{},
    use_dense_remote_accumulator);
}

}  // namespace cugraph
