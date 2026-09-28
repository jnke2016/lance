/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// Helpers for the count_triplet_..._by_e wrapper:
//   * Build a per-partition compact CSR (mask folded in once at setup; no
//     per-element mask check in the hot loop). This is the same recipe used
//     internally by `per_v_pair_dst_nbr_intersection_for_each.cuh` lines
//     920-961; extracted here so both call sites stay in sync.
//   * Scatter the per-compact-edge counts produced by the inner kernel back
//     into the caller's per-original-edge counts buffer.

#include <cugraph/edge_partition_device_view.cuh>
#include <cugraph/utilities/error.hpp>
#include <cugraph/utilities/mask_utils.cuh>

#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/atomic>
#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>

namespace cugraph {
namespace detail {

// Per-partition compact CSR. All buffers are sized to `num_compact` (the
// number of active edges in this partition after folding in the mask).
//
//   offsets  : exclusive scan of active per-vertex degrees, sentinel at [n]
//   indices  : compact destination vertex IDs (gather of original indices via c_map)
//   srcs     : per-compact-edge source vertex (parallel to indices). Optional —
//              populated only when the explorer-style thread-per-edge kernel
//              path needs it (avoids per-call lower_bound to recover src).
//   c_map    : compact edge offset -> original CSR edge offset (used for the
//              scatter back into the caller's counts buffer)
//   num_compact : convenience; = offsets[n] = indices.size() = c_map.size()
template <typename vertex_t, typename edge_t>
struct compact_csr_t {
  rmm::device_uvector<edge_t> offsets;
  rmm::device_uvector<vertex_t> indices;
  rmm::device_uvector<vertex_t> srcs;
  rmm::device_uvector<edge_t> c_map;
  edge_t num_compact{0};
};

// Build the compact CSR for a single local edge partition. Mirrors the
// recipe at `per_v_pair_dst_nbr_intersection_for_each.cuh` lines 920-961.
template <typename vertex_t, typename edge_t, bool multi_gpu>
compact_csr_t<vertex_t, edge_t> build_compact_csr_per_partition(
  raft::handle_t const& handle,
  edge_partition_device_view_t<vertex_t, edge_t, multi_gpu> edge_partition,
  uint32_t const* mask_ptr)
{
  auto stream       = handle.get_stream();
  auto num_vertices = edge_partition.major_range_size();
  auto num_edges    = edge_partition.number_of_edges();
  auto indices_ptr  = edge_partition.indices();

  compact_csr_t<vertex_t, edge_t> out{rmm::device_uvector<edge_t>(num_vertices + 1, stream),
                                      rmm::device_uvector<vertex_t>(0, stream),
                                      rmm::device_uvector<vertex_t>(0, stream),
                                      rmm::device_uvector<edge_t>(0, stream),
                                      edge_t{0}};

  rmm::device_uvector<edge_t> vertex_degrees =
    mask_ptr != nullptr ? edge_partition.compute_local_degrees_with_mask(mask_ptr, stream)
                        : edge_partition.compute_local_degrees(stream);

  thrust::exclusive_scan(handle.get_thrust_policy(),
                         vertex_degrees.begin(),
                         vertex_degrees.end(),
                         out.offsets.data());
  thrust::for_each(
    handle.get_thrust_policy(),
    thrust::make_counting_iterator(size_t{0}),
    thrust::make_counting_iterator(size_t{1}),
    [c_off = out.offsets.data(), deg = vertex_degrees.data(), n = num_vertices] __device__(size_t) {
      c_off[n] = c_off[n - 1] + deg[n - 1];
    });

  out.num_compact = out.offsets.element(num_vertices, stream);
  out.indices.resize(out.num_compact, stream);
  out.c_map.resize(out.num_compact, stream);

  if (mask_ptr != nullptr) {
    // Build c_map = list of original CSR offsets where the mask bit is set, then gather indices.
    // Reuses cugraph's existing packed-bool helper rather than rolling our own filter functor.
    auto edge_counting = thrust::make_counting_iterator(edge_t{0});
    detail::copy_if_mask_set(
      handle, edge_counting, edge_counting + num_edges, mask_ptr, out.c_map.begin());
    thrust::gather(handle.get_thrust_policy(),
                   out.c_map.begin(),
                   out.c_map.end(),
                   indices_ptr,
                   out.indices.data());
  } else {
    // No mask: c_map is identity, c_indices is a copy of the original indices array.
    thrust::sequence(handle.get_thrust_policy(), out.c_map.begin(), out.c_map.end(), edge_t{0});
    thrust::copy(handle.get_thrust_policy(),
                 indices_ptr,
                 indices_ptr + num_edges,
                 out.indices.begin());
  }

  return out;
}

// Scatter per-compact-edge counts back into the caller's per-original-edge
// counts buffer. Mirrors `per_v_pair_dst_nbr_intersection_for_each.cuh`
// lines 1180-1191.
template <typename edge_t>
void scatter_compact_counts_to_original(raft::handle_t const& handle,
                                        edge_t const* compact_counts,
                                        edge_t const* c_map,
                                        edge_t num_compact,
                                        edge_t* counts)
{
  thrust::for_each(handle.get_thrust_policy(),
                   thrust::make_counting_iterator(edge_t{0}),
                   thrust::make_counting_iterator(num_compact),
                   [compact_counts, c_map, counts] __device__(edge_t k) {
                     auto v = compact_counts[k];
                     if (v != edge_t{0}) {
                       cuda::atomic_ref<edge_t, cuda::thread_scope_device> ref(counts[c_map[k]]);
                       ref.fetch_add(v, cuda::memory_order_relaxed);
                     }
                   });
}

// ============================================================================
// EXPLORER-STYLE TOE-TO-TOE KERNEL — DISABLED, KEPT FOR REFERENCE
// ----------------------------------------------------------------------------
// The three definitions below were the toe-to-toe profiling experiment that
// bypassed cuGraph's triplet primitive and ran ktruss-explorer's
// `count_triangles_kernel` body (kernel_ddc.cu) line-for-line on cuGraph's
// compact CSR. They were reachable only via the (now-disabled) `KTRUSS_EXPLORER_STYLE_INIT=1`
// branch in `count_triplet_..._by_e.cuh`'s compact init path.
//
// What each definition is/was for:
//   * `build_compact_srcs`      : materialize a per-compact-edge source-vertex array
//                                 (explorer's `srcIdx[]`) so the thread-per-edge
//                                 kernel can read src directly without a per-edge
//                                 lower_bound on offsets[]. O(num_compact * log V).
//   * `explorer_style_count_triangles_kernel` :
//                                 1-thread-per-edge merge-walk over both endpoints'
//                                 neighbor lists, inline 2 atomicAdds + thread-local
//                                 v0_v1 counter, no functor / canonicalizer / template
//                                 machinery. Mirrors explorer's body byte-for-byte.
//   * `launch_explorer_style_count_triangles` :
//                                 1D grid launcher, 512 threads/block, matches
//                                 explorer's launch shape.
//
// Why disabled: the bypass kernel ran 460 ms vs binned triplet 378 ms vs
// explorer 316 ms (s23/k=200 init). The actual cuGraph-vs-explorer gap turned
// out to be the test driver's `renumber = false` default. With renumber=true
// (and k1_core re-enabled), the unmodified triplet primitive matches/beats
// explorer, so this bypass path is unnecessary.
//
// `compact_csr_t::srcs` is left in the struct so this experiment can be
// re-enabled (set the `#if 0` to `#if 1` here AND in `count_triplet_..._by_e.cuh`'s
// compact path) without further changes if we need to revisit the
// abstraction-overhead question.
// ============================================================================
#if 0
template <typename vertex_t, typename edge_t>
void build_compact_srcs(raft::handle_t const& handle, compact_csr_t<vertex_t, edge_t>& c)
{
  c.srcs.resize(static_cast<size_t>(c.num_compact), handle.get_stream());
  auto offsets_ptr  = c.offsets.data();
  auto num_vertices = static_cast<vertex_t>(c.offsets.size() - 1);
  thrust::transform(handle.get_thrust_policy(),
                    thrust::make_counting_iterator(edge_t{0}),
                    thrust::make_counting_iterator(c.num_compact),
                    c.srcs.begin(),
                    [offsets_ptr, num_vertices] __device__(edge_t e) -> vertex_t {
                      // Binary search: find smallest v such that offsets[v+1] > e.
                      vertex_t lo = 0, hi = num_vertices;
                      while (lo < hi) {
                        vertex_t mid = lo + (hi - lo) / 2;
                        if (offsets_ptr[mid + 1] <= e) {
                          lo = mid + 1;
                        } else {
                          hi = mid;
                        }
                      }
                      return lo;
                    });
}

template <typename vertex_t, typename edge_t>
__global__ static void explorer_style_count_triangles_kernel(
  edge_t const*    offsets,
  vertex_t const*  indices,
  vertex_t const*  srcs,
  edge_t*          counts,
  edge_t           num_edges)
{
  edge_t e = static_cast<edge_t>(blockIdx.x) * static_cast<edge_t>(blockDim.x) +
             static_cast<edge_t>(threadIdx.x);
  if (e >= num_edges) return;

  vertex_t src1 = srcs[e];
  vertex_t src2 = indices[e];

  edge_t e1   = offsets[src1];
  edge_t end1 = offsets[src1 + 1];
  edge_t e2   = offsets[src2];
  edge_t end2 = offsets[src2 + 1];

  edge_t local_count = 0;
  while (e1 < end1 && e2 < end2) {
    vertex_t d1 = indices[e1];
    vertex_t d2 = indices[e2];
    if (d1 < d2) {
      ++e1;
    } else if (d1 > d2) {
      ++e2;
    } else {
      ++local_count;
      atomicAdd(&counts[e1], edge_t{1});
      atomicAdd(&counts[e2], edge_t{1});
      ++e1;
      ++e2;
    }
  }
  if (local_count > 0) { atomicAdd(&counts[e], local_count); }
}

template <typename vertex_t, typename edge_t>
void launch_explorer_style_count_triangles(raft::handle_t const& handle,
                                            compact_csr_t<vertex_t, edge_t> const& c,
                                            edge_t* counts /* size c.num_compact */)
{
  if (c.num_compact == 0) return;
  constexpr int block_size = 512;
  edge_t grid_size = (c.num_compact + block_size - 1) / block_size;
  explorer_style_count_triangles_kernel<vertex_t, edge_t>
    <<<grid_size, block_size, 0, handle.get_stream()>>>(
      c.offsets.data(),
      c.indices.data(),
      c.srcs.data(),
      counts,
      c.num_compact);
}
#endif
// ============================================================================
// END EXPLORER-STYLE TOE-TO-TOE KERNEL
// ============================================================================

// Canonicalizer that translates a COMPACT iteration-found CSR offset to its corresponding
// ORIGINAL CSR offset via `c_map`. Use this on the synthetic compact graph_view so the triplet
// primitive's atomic adds land directly into the caller's ORIGINAL per-edge buffer (e.g.
// `edge_triangle_counts`), eliminating the per-call compact_counts allocation + zero-init +
// scatter round-trip.
//
// Use this when the caller's per-edge buffer's slot semantics match the iteration direction
// (no DODG canonicalization needed). For K-truss peel, where the buffer is keyed by DODG-canonical
// offset and the iter direction may be non-DODG, use `dodg_compact_to_original_canonicalizer_t`
// in `decrement_triplet_..._by_e.cuh` instead.
template <typename vertex_t, typename edge_t>
struct compact_to_original_canonicalizer_t {
  edge_t const* c_map_ptr{nullptr};

  __device__ edge_t operator()(vertex_t /*v0*/, vertex_t /*v1*/, edge_t compact_iter_offset) const
  {
    return c_map_ptr[compact_iter_offset];
  }
};

}  // namespace detail
}  // namespace cugraph
