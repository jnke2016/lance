/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cugraph/edge_partition_device_view.cuh>
#include <cugraph/edge_partition_edge_property_device_view.cuh>
#include <cugraph/utilities/packed_bool_utils.hpp>

#include <raft/util/cudart_utils.hpp>

#include <cuda/std/optional>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>

namespace cugraph {
namespace detail {

constexpr size_t intersection_kernel_block_size = 256;

template <typename edge_t>
__device__ __forceinline__ bool is_edge_unmasked(uint32_t const* edge_mask, edge_t offset)
{
  return edge_mask == nullptr ||
         static_cast<bool>(edge_mask[packed_bool_offset(offset)] & packed_bool_mask(offset));
}

// Thread-per-pair kernel: one thread handles one pair using binary search.
// When use_compact_csr is true, reads from pre-compacted arrays (no mask
// checks) and maps compact offsets back to original CSR via compact_edge_map.
template <bool check_mask,
          bool use_compact_csr,
          typename vertex_t,
          typename edge_t,
          typename VertexPairIterator,
          typename IntersectionOp>
__global__ static void intersection_low_degree(
  edge_partition_device_view_t<vertex_t, edge_t, false> edge_partition,
  VertexPairIterator vertex_pair_first,
  size_t const* pair_index_first,
  size_t num_pairs,
  IntersectionOp intersection_op,
  uint32_t const* edge_mask,
  edge_t const* compact_offsets   = nullptr,
  vertex_t const* compact_indices = nullptr,
  edge_t const* compact_edge_map  = nullptr)
{
  auto const tid = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  size_t idx     = tid;

  while (idx < num_pairs) {
    auto i    = pair_index_first[idx];
    auto pair = *(vertex_pair_first + i);
    auto p    = cuda::std::get<0>(pair);
    auto q    = cuda::std::get<1>(pair);

    auto p_idx = edge_partition.major_offset_from_major_nocheck(p);
    auto q_idx = edge_partition.major_offset_from_major_nocheck(q);

    auto orig_indices = edge_partition.indices();

    edge_t short_offset, short_degree, long_offset, long_degree;
    vertex_t const* short_indices;
    vertex_t const* long_indices;

    if constexpr (use_compact_csr) {
      edge_t cp = compact_offsets[p_idx], dp = compact_offsets[p_idx + 1] - cp;
      edge_t cq = compact_offsets[q_idx], dq = compact_offsets[q_idx + 1] - cq;
      bool p_is_short = (dp <= dq);
      short_offset = p_is_short ? cp : cq;
      short_degree = p_is_short ? dp : dq;
      long_offset  = p_is_short ? cq : cp;
      long_degree  = p_is_short ? dq : dp;
      short_indices = compact_indices;
      long_indices  = compact_indices;
    } else {
      edge_t op = edge_partition.local_offset(p_idx), dp = edge_partition.local_degree(p_idx);
      edge_t oq = edge_partition.local_offset(q_idx), dq = edge_partition.local_degree(q_idx);
      bool p_is_short = (dp <= dq);
      short_offset = p_is_short ? op : oq;
      short_degree = p_is_short ? dp : dq;
      long_offset  = p_is_short ? oq : op;
      long_degree  = p_is_short ? dq : dp;
      short_indices = orig_indices;
      long_indices  = orig_indices;
    }

    // pq_edge_offset: always in original CSR space
    // find the position of q in the CSR of p
    auto pq_itr = thrust::lower_bound(
      thrust::seq,
      orig_indices + edge_partition.local_offset(p_idx),
      orig_indices + edge_partition.local_offset(p_idx) + edge_partition.local_degree(p_idx),
      q);
    edge_t pq_edge_offset = static_cast<edge_t>(pq_itr - orig_indices);

    bool p_is_short = use_compact_csr
      ? ((compact_offsets[p_idx + 1] - compact_offsets[p_idx]) <=
         (compact_offsets[q_idx + 1] - compact_offsets[q_idx]))
      : (edge_partition.local_degree(p_idx) <= edge_partition.local_degree(q_idx));

    // STAGE-2-EXPERIMENT: reverted to v1's binary search (was merge-walk in v2).
    for (edge_t si = 0; si < short_degree; ++si) {
      if constexpr (check_mask && !use_compact_csr) {
        if (!is_edge_unmasked(edge_mask, short_offset + si)) continue;
      }
      auto r = short_indices[short_offset + si];
      edge_t lo = long_offset;
      edge_t hi = long_offset + long_degree;
      while (lo < hi) {
        auto mid = lo + (hi - lo) / 2;
        if (long_indices[mid] < r) lo = mid + 1; else hi = mid;
      }
      if (lo < long_offset + long_degree && long_indices[lo] == r) {
        if constexpr (check_mask && !use_compact_csr) {
          if (!is_edge_unmasked(edge_mask, lo)) continue;
        }
        edge_t pr_orig, qr_orig;
        if constexpr (use_compact_csr) {
          pr_orig = p_is_short ? compact_edge_map[short_offset + si] : compact_edge_map[lo];
          qr_orig = p_is_short ? compact_edge_map[lo] : compact_edge_map[short_offset + si];
        } else {
          pr_orig = p_is_short ? (short_offset + si) : lo;
          qr_orig = p_is_short ? lo : (short_offset + si);
        }
        intersection_op(p, q, r, pq_edge_offset, pr_orig, qr_orig);
      }
    }

    idx += static_cast<size_t>(gridDim.x) * blockDim.x;
  }
}

// Warp-per-pair kernel: 32 threads cooperate on one pair via parallel binary search.
// Each lane takes a subset of the shorter list and binary searches in the longer list.
template <bool check_mask,
          bool use_compact_csr,
          typename vertex_t,
          typename edge_t,
          typename VertexPairIterator,
          typename IntersectionOp>
__global__ static void intersection_mid_degree(
  edge_partition_device_view_t<vertex_t, edge_t, false> edge_partition,
  VertexPairIterator vertex_pair_first,
  size_t const* pair_index_first,
  size_t num_pairs,
  IntersectionOp intersection_op,
  uint32_t const* edge_mask,
  edge_t const* compact_offsets   = nullptr,
  vertex_t const* compact_indices = nullptr,
  edge_t const* compact_edge_map  = nullptr)
{
  auto const tid     = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane_id = static_cast<edge_t>(tid % raft::warp_size());
  size_t idx         = tid / raft::warp_size();

  while (idx < num_pairs) {
    auto i    = pair_index_first[idx];
    auto pair = *(vertex_pair_first + i);
    auto p    = cuda::std::get<0>(pair);
    auto q    = cuda::std::get<1>(pair);

    auto p_idx = edge_partition.major_offset_from_major_nocheck(p);
    auto q_idx = edge_partition.major_offset_from_major_nocheck(q);

    auto orig_indices = edge_partition.indices();

    edge_t short_offset, short_degree, long_offset, long_degree;
    bool p_is_short;
    vertex_t const* short_indices;
    vertex_t const* long_indices;

    if constexpr (use_compact_csr) {
      edge_t cp = compact_offsets[p_idx], dp = compact_offsets[p_idx + 1] - cp;
      edge_t cq = compact_offsets[q_idx], dq = compact_offsets[q_idx + 1] - cq;
      p_is_short   = (dp <= dq);
      short_offset = p_is_short ? cp : cq;
      short_degree = p_is_short ? dp : dq;
      long_offset  = p_is_short ? cq : cp;
      long_degree  = p_is_short ? dq : dp;
      short_indices = compact_indices;
      long_indices  = compact_indices;
    } else {
      edge_t op = edge_partition.local_offset(p_idx), dp = edge_partition.local_degree(p_idx);
      edge_t oq = edge_partition.local_offset(q_idx), dq = edge_partition.local_degree(q_idx);
      p_is_short   = (dp <= dq);
      short_offset = p_is_short ? op : oq;
      short_degree = p_is_short ? dp : dq;
      long_offset  = p_is_short ? oq : op;
      long_degree  = p_is_short ? dq : dp;
      short_indices = orig_indices;
      long_indices  = orig_indices;
    }

    edge_t pq_edge_offset{};
    if (lane_id == 0) {
      auto pq_itr = thrust::lower_bound(
        thrust::seq,
        orig_indices + edge_partition.local_offset(p_idx),
        orig_indices + edge_partition.local_offset(p_idx) + edge_partition.local_degree(p_idx),
        q);
      pq_edge_offset = static_cast<edge_t>(pq_itr - orig_indices);
    }
    pq_edge_offset = __shfl_sync(0xFFFFFFFF, pq_edge_offset, 0);

    for (edge_t si = lane_id; si < short_degree; si += raft::warp_size()) {
      if constexpr (check_mask && !use_compact_csr) {
        if (!is_edge_unmasked(edge_mask, short_offset + si)) continue;
      }
      auto r = short_indices[short_offset + si];

      edge_t lo = long_offset;
      edge_t hi = long_offset + long_degree;
      while (lo < hi) {
        auto mid = lo + (hi - lo) / 2;
        if (long_indices[mid] < r) lo = mid + 1; else hi = mid;
      }
      if (lo < long_offset + long_degree && long_indices[lo] == r) {
        if constexpr (check_mask && !use_compact_csr) {
          if (!is_edge_unmasked(edge_mask, lo)) continue;
        }
        edge_t pr_orig, qr_orig;
        if constexpr (use_compact_csr) {
          pr_orig = p_is_short ? compact_edge_map[short_offset + si] : compact_edge_map[lo];
          qr_orig = p_is_short ? compact_edge_map[lo] : compact_edge_map[short_offset + si];
        } else {
          pr_orig = p_is_short ? (short_offset + si) : lo;
          qr_orig = p_is_short ? lo : (short_offset + si);
        }
        intersection_op(p, q, r, pq_edge_offset, pr_orig, qr_orig);
      }
    }

    idx += static_cast<size_t>(gridDim.x) * (blockDim.x / raft::warp_size());
  }
}

// Vertex-centric mid-degree kernel: one block per source-vertex group.
// Loads N(source) into shared memory once, then each warp handles one pair
// in the group, binary-searching N(destination) against the shared copy.
// group_offsets[g]..group_offsets[g+1] gives the range of mid_indices for group g.
// group_sources[g] gives the source vertex for group g.
template <bool check_mask,
          bool use_compact_csr,
          typename vertex_t,
          typename edge_t,
          typename VertexPairIterator,
          typename IntersectionOp>
__global__ static void intersection_mid_degree_vertex_centric(
  edge_partition_device_view_t<vertex_t, edge_t, false> edge_partition,
  VertexPairIterator vertex_pair_first,
  size_t const* pair_index_first,
  size_t const* group_offsets,
  vertex_t const* group_sources,
  size_t num_groups,
  IntersectionOp intersection_op,
  uint32_t const* edge_mask,
  edge_t const* compact_offsets   = nullptr,
  vertex_t const* compact_indices = nullptr,
  edge_t const* compact_edge_map  = nullptr)
{
  extern __shared__ vertex_t smem_src_nbrs[];
  constexpr edge_t smem_capacity = 1024;

  size_t grp = static_cast<size_t>(blockIdx.x);

  while (grp < num_groups) {
    auto src = group_sources[grp];
    auto src_idx = edge_partition.major_offset_from_major_nocheck(src);
    auto orig_indices = edge_partition.indices();

    edge_t src_off, src_deg;
    vertex_t const* src_indices_ptr;

    if constexpr (use_compact_csr) {
      src_off = compact_offsets[src_idx];
      src_deg = compact_offsets[src_idx + 1] - src_off;
      src_indices_ptr = compact_indices;
    } else {
      src_off = edge_partition.local_offset(src_idx);
      src_deg = edge_partition.local_degree(src_idx);
      src_indices_ptr = orig_indices;
    }

    // Load N(src) into shared memory (cooperatively across all threads)
    edge_t smem_deg = min(src_deg, smem_capacity);
    for (edge_t j = static_cast<edge_t>(threadIdx.x); j < smem_deg;
         j += static_cast<edge_t>(blockDim.x)) {
      if constexpr (check_mask && !use_compact_csr) {
        smem_src_nbrs[j] = is_edge_unmasked(edge_mask, src_off + j)
                             ? src_indices_ptr[src_off + j]
                             : cuda::std::numeric_limits<vertex_t>::max();
      } else {
        smem_src_nbrs[j] = src_indices_ptr[src_off + j];
      }
    }
    __syncthreads();

    // Each warp handles one pair in this group
    auto const warp_id   = static_cast<size_t>(threadIdx.x / raft::warp_size());
    auto const lane_id   = static_cast<edge_t>(threadIdx.x % raft::warp_size());
    auto const num_warps = static_cast<size_t>(blockDim.x / raft::warp_size());

    auto grp_start = group_offsets[grp];
    auto grp_end   = group_offsets[grp + 1];

    for (size_t wi = grp_start + warp_id; wi < grp_end; wi += num_warps) {
      auto i    = pair_index_first[wi];
      auto pair = *(vertex_pair_first + i);
      auto p    = cuda::std::get<0>(pair);
      auto q    = cuda::std::get<1>(pair);

      auto q_idx = edge_partition.major_offset_from_major_nocheck(q);

      edge_t dst_off, dst_deg;
      vertex_t const* dst_indices_ptr;

      if constexpr (use_compact_csr) {
        dst_off = compact_offsets[q_idx];
        dst_deg = compact_offsets[q_idx + 1] - dst_off;
        dst_indices_ptr = compact_indices;
      } else {
        dst_off = edge_partition.local_offset(q_idx);
        dst_deg = edge_partition.local_degree(q_idx);
        dst_indices_ptr = orig_indices;
      }

      edge_t pq_edge_offset{};
      if (lane_id == 0) {
        auto pq_itr = thrust::lower_bound(
          thrust::seq,
          orig_indices + edge_partition.local_offset(
            edge_partition.major_offset_from_major_nocheck(p)),
          orig_indices + edge_partition.local_offset(
            edge_partition.major_offset_from_major_nocheck(p)) +
            edge_partition.local_degree(
              edge_partition.major_offset_from_major_nocheck(p)),
          q);
        pq_edge_offset = static_cast<edge_t>(pq_itr - orig_indices);
      }
      pq_edge_offset = __shfl_sync(0xFFFFFFFF, pq_edge_offset, 0);

      // p is the source (in shared memory), q is the destination
      // Binary search each element of N(dst) against N(src) in shared memory
      for (edge_t di = lane_id; di < dst_deg; di += raft::warp_size()) {
        if constexpr (check_mask && !use_compact_csr) {
          if (!is_edge_unmasked(edge_mask, dst_off + di)) continue;
        }
        auto r = dst_indices_ptr[dst_off + di];

        edge_t lo = 0, hi = smem_deg;
        while (lo < hi) {
          auto mid = lo + (hi - lo) / 2;
          if (smem_src_nbrs[mid] < r) lo = mid + 1; else hi = mid;
        }
        if (lo < smem_deg && smem_src_nbrs[lo] == r) {
          edge_t pr_orig, qr_orig;
          if constexpr (use_compact_csr) {
            pr_orig = compact_edge_map[src_off + lo];
            qr_orig = compact_edge_map[dst_off + di];
          } else {
            pr_orig = src_off + lo;
            qr_orig = dst_off + di;
          }
          intersection_op(p, q, r, pq_edge_offset, pr_orig, qr_orig);
        }
      }
    }

    __syncthreads();
    grp += static_cast<size_t>(gridDim.x);
  }
}

// Warp-per-pair merge-path kernel: O(S+L) two-pointer merge walk.
// Each lane handles a stripe of the merged sequence. Better than binary
// search when SHORT and LONG have similar sizes.
template <bool check_mask,
          bool use_compact_csr,
          typename vertex_t,
          typename edge_t,
          typename VertexPairIterator,
          typename IntersectionOp>
__global__ static void intersection_mid_degree_merge(
  edge_partition_device_view_t<vertex_t, edge_t, false> edge_partition,
  VertexPairIterator vertex_pair_first,
  size_t const* pair_index_first,
  size_t num_pairs,
  IntersectionOp intersection_op,
  uint32_t const* edge_mask,
  edge_t const* compact_offsets   = nullptr,
  vertex_t const* compact_indices = nullptr,
  edge_t const* compact_edge_map  = nullptr)
{
  auto const tid     = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  auto const lane_id = static_cast<edge_t>(tid % raft::warp_size());
  size_t idx         = tid / raft::warp_size();

  while (idx < num_pairs) {
    auto i    = pair_index_first[idx];
    auto pair = *(vertex_pair_first + i);
    auto p    = cuda::std::get<0>(pair);
    auto q    = cuda::std::get<1>(pair);

    auto p_idx = edge_partition.major_offset_from_major_nocheck(p);
    auto q_idx = edge_partition.major_offset_from_major_nocheck(q);

    auto orig_indices = edge_partition.indices();

    edge_t p_off, p_deg, q_off, q_deg;
    vertex_t const* p_indices;
    vertex_t const* q_indices;

    if constexpr (use_compact_csr) {
      p_off = compact_offsets[p_idx];
      p_deg = compact_offsets[p_idx + 1] - p_off;
      q_off = compact_offsets[q_idx];
      q_deg = compact_offsets[q_idx + 1] - q_off;
      p_indices = compact_indices;
      q_indices = compact_indices;
    } else {
      p_off = edge_partition.local_offset(p_idx);
      p_deg = edge_partition.local_degree(p_idx);
      q_off = edge_partition.local_offset(q_idx);
      q_deg = edge_partition.local_degree(q_idx);
      p_indices = orig_indices;
      q_indices = orig_indices;
    }

    edge_t pq_edge_offset{};
    if (lane_id == 0) {
      auto pq_itr = thrust::lower_bound(
        thrust::seq,
        orig_indices + edge_partition.local_offset(p_idx),
        orig_indices + edge_partition.local_offset(p_idx) + edge_partition.local_degree(p_idx),
        q);
      pq_edge_offset = static_cast<edge_t>(pq_itr - orig_indices);
    }
    pq_edge_offset = __shfl_sync(0xFFFFFFFF, pq_edge_offset, 0);

    // Serial merge walk: lane 0 does the two-pointer walk, other lanes idle.
    // This is O(p_deg + q_deg) work per pair.
    if (lane_id == 0) {
      edge_t pi = 0, qi = 0;
      while (pi < p_deg && qi < q_deg) {
        if constexpr (check_mask && !use_compact_csr) {
          while (pi < p_deg && !is_edge_unmasked(edge_mask, p_off + pi)) ++pi;
          while (qi < q_deg && !is_edge_unmasked(edge_mask, q_off + qi)) ++qi;
          if (pi >= p_deg || qi >= q_deg) break;
        }

        vertex_t pv = p_indices[p_off + pi];
        vertex_t qv = q_indices[q_off + qi];

        if (pv < qv) {
          ++pi;
        } else if (pv > qv) {
          ++qi;
        } else {
          edge_t pr_orig, qr_orig;
          if constexpr (use_compact_csr) {
            pr_orig = compact_edge_map[p_off + pi];
            qr_orig = compact_edge_map[q_off + qi];
          } else {
            pr_orig = p_off + pi;
            qr_orig = q_off + qi;
          }
          intersection_op(p, q, pv, pq_edge_offset, pr_orig, qr_orig);
          ++pi;
          ++qi;
        }
      }
    }

    idx += static_cast<size_t>(gridDim.x) * (blockDim.x / raft::warp_size());
  }
}

// Block-per-pair kernel: an entire block cooperates on one pair via parallel binary search.
template <bool check_mask,
          bool use_compact_csr,
          typename vertex_t,
          typename edge_t,
          typename VertexPairIterator,
          typename IntersectionOp>
__global__ static void intersection_high_degree(
  edge_partition_device_view_t<vertex_t, edge_t, false> edge_partition,
  VertexPairIterator vertex_pair_first,
  size_t const* pair_index_first,
  size_t num_pairs,
  IntersectionOp intersection_op,
  uint32_t const* edge_mask,
  edge_t const* compact_offsets   = nullptr,
  vertex_t const* compact_indices = nullptr,
  edge_t const* compact_edge_map  = nullptr)
{
  size_t idx = static_cast<size_t>(blockIdx.x);

  while (idx < num_pairs) {
    auto i    = pair_index_first[idx];
    auto pair = *(vertex_pair_first + i);
    auto p    = cuda::std::get<0>(pair);
    auto q    = cuda::std::get<1>(pair);

    auto p_idx = edge_partition.major_offset_from_major_nocheck(p);
    auto q_idx = edge_partition.major_offset_from_major_nocheck(q);

    auto orig_indices = edge_partition.indices();

    edge_t short_offset, short_degree, long_offset, long_degree;
    bool p_is_short;
    vertex_t const* short_indices;
    vertex_t const* long_indices;

    if constexpr (use_compact_csr) {
      edge_t cp = compact_offsets[p_idx], dp = compact_offsets[p_idx + 1] - cp;
      edge_t cq = compact_offsets[q_idx], dq = compact_offsets[q_idx + 1] - cq;
      p_is_short   = (dp <= dq);
      short_offset = p_is_short ? cp : cq;
      short_degree = p_is_short ? dp : dq;
      long_offset  = p_is_short ? cq : cp;
      long_degree  = p_is_short ? dq : dp;
      short_indices = compact_indices;
      long_indices  = compact_indices;
    } else {
      edge_t op = edge_partition.local_offset(p_idx), dp = edge_partition.local_degree(p_idx);
      edge_t oq = edge_partition.local_offset(q_idx), dq = edge_partition.local_degree(q_idx);
      p_is_short   = (dp <= dq);
      short_offset = p_is_short ? op : oq;
      short_degree = p_is_short ? dp : dq;
      long_offset  = p_is_short ? oq : op;
      long_degree  = p_is_short ? dq : dp;
      short_indices = orig_indices;
      long_indices  = orig_indices;
    }

    __shared__ edge_t shared_pq_offset;
    if (threadIdx.x == 0) {
      auto pq_itr = thrust::lower_bound(
        thrust::seq,
        orig_indices + edge_partition.local_offset(p_idx),
        orig_indices + edge_partition.local_offset(p_idx) + edge_partition.local_degree(p_idx),
        q);
      shared_pq_offset = static_cast<edge_t>(pq_itr - orig_indices);
    }
    __syncthreads();
    edge_t pq_edge_offset = shared_pq_offset;

    for (edge_t si = static_cast<edge_t>(threadIdx.x); si < short_degree;
         si += static_cast<edge_t>(blockDim.x)) {
      if constexpr (check_mask && !use_compact_csr) {
        if (!is_edge_unmasked(edge_mask, short_offset + si)) continue;
      }
      auto r = short_indices[short_offset + si];

      edge_t lo = long_offset;
      edge_t hi = long_offset + long_degree;
      while (lo < hi) {
        auto mid = lo + (hi - lo) / 2;
        if (long_indices[mid] < r) lo = mid + 1; else hi = mid;
      }
      if (lo < long_offset + long_degree && long_indices[lo] == r) {
        if constexpr (check_mask && !use_compact_csr) {
          if (!is_edge_unmasked(edge_mask, lo)) continue;
        }
        edge_t pr_orig, qr_orig;
        if constexpr (use_compact_csr) {
          pr_orig = p_is_short ? compact_edge_map[short_offset + si] : compact_edge_map[lo];
          qr_orig = p_is_short ? compact_edge_map[lo] : compact_edge_map[short_offset + si];
        } else {
          pr_orig = p_is_short ? (short_offset + si) : lo;
          qr_orig = p_is_short ? lo : (short_offset + si);
        }
        intersection_op(p, q, r, pq_edge_offset, pr_orig, qr_orig);
      }
    }

    idx += static_cast<size_t>(gridDim.x);
  }
}

}  // namespace detail
}  // namespace cugraph
