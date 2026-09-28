/*
 * Copyright (c) 2024-2025, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

// molt_child_is_pad: the pad test for an internal node's child slot, which the
// checker's descent needs.
#include "structure/detail/molt_probe.cuh"

#include <cugraph/molt_graph.hpp>

#include <raft/core/handle.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

/**
 * @file molt_repartition.cuh
 * @brief Prove every leaf is still the ascending run the build emitted.
 *
 * Stage S5 emits each leaf's keys ascending from slot 0, which is what lets
 * molt_pool_view_t::min_key read a block's minimum with one load and no branch on
 * the block's kind (decision B3). Nothing maintains that through mutation —
 * insert places into the first free slot and repack moves keys between leaves —
 * so this is a check on what the build produced and not an invariant of the
 * structure.
 *
 * Ordering is by molt_order_key — UNSIGNED — and that one detail is what lets the
 * whole class capacity be checked as one run with no per-leaf live count. See
 * molt_order_key for the argument; the short version is that `molt_slot_dead` is
 * -1, so unsigned it is larger than every real id and the pads sort to the tail,
 * leaving the whole class capacity one non-decreasing run and the dense-prefix
 * contract of requirement 132 exactly where it was.
 */

namespace cugraph {
namespace detail {

/// @return 1 if this leaf is not the ascending run the build emitted.
template <typename vertex_t, typename edge_t>
__device__ inline uint32_t molt_leaf_is_unsorted(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                                uint32_t leaf_class,
                                                molt_unit_t unit)
{
  using geometry   = molt_geometry_t<vertex_t, edge_t>;
  auto const slots = static_cast<uint32_t>(geometry::class_slots(leaf_class));
  auto const* keys = pool.leaf_keys(leaf_class, unit);

  for (uint32_t i = 1; i < slots; ++i) {
    if (molt_order_key<vertex_t>(keys[i - 1]) > molt_order_key<vertex_t>(keys[i])) { return 1; }
  }
  return 0;
}

/// Every leaf of one subtree, walked by SLOT rather than by separator order: the
/// check is order-agnostic across leaves, and a slot walk is immune to the slot
/// disorder a split leaves behind (decision A5 (8)).
template <typename vertex_t, typename edge_t>
__device__ inline uint32_t molt_subtree_unsorted(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                                molt_unit_t root,
                                                uint32_t height,
                                                uint32_t leaf_class,
                                                uint32_t skip_back)
{
  using geometry        = molt_geometry_t<vertex_t, edge_t>;
  using child_t         = typename geometry::child_t;
  auto constexpr fanout = static_cast<uint32_t>(geometry::fanout);

  if (height == 0 || root == molt_descriptor_t::invalid_unit) { return 0; }
  if (height == 1) { return molt_leaf_is_unsorted<vertex_t, edge_t>(pool, leaf_class, root); }
  if (height > molt_descriptor_t::max_height_needed) { return 1; }

  molt_unit_t stack_unit[molt_descriptor_t::max_height_needed];
  uint32_t stack_slot[molt_descriptor_t::max_height_needed];

  uint32_t bad  = 0;
  int top       = 0;
  auto level    = height;
  stack_unit[0] = root;
  stack_slot[0] = 0;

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
      bad += molt_leaf_is_unsorted<vertex_t, edge_t>(pool, geometry::multi_leaf_class, u);
    } else {
      ++top;
      --level;
      stack_unit[top] = u;
      stack_slot[top] = 0;
    }
  }
  return bad;
}

/**
 * @brief Count every way a built leaf could be lying about its order. Must be zero.
 *
 * Checks the two properties stage S5 claims of a leaf it wrote, and nothing else:
 *
 *  1. the whole class capacity is non-decreasing in UNSIGNED order, which is what
 *     makes a block's first word its minimum at any height; and
 *  2. at height 1 the live prefix is exactly the degree, which is requirement
 *     132's dense prefix on the one leaf that holds the whole vertex.
 *
 * Property 1 subsumes "the pads are a suffix", since a pad is the maximum
 * unsigned value and a real id is not. One thread per vertex — this is a checker,
 * so it is written to be obviously right rather than fast, and it walks the
 * leaves by slot, including the two-walk shape of an overflow vertex. Property 2
 * is not asked of an overflow vertex: its degree counts the overflow subtree too,
 * so it is not any one leaf's live count.
 */
template <typename vertex_t, typename edge_t>
__global__ static void molt_check_sorted_kernel(molt_device_view_t<vertex_t, edge_t> view,
                                                vertex_t num_vertices,
                                                uint32_t* bad)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;

  auto idx          = static_cast<vertex_t>(blockIdx.x * blockDim.x + threadIdx.x);
  auto const stride = static_cast<vertex_t>(gridDim.x * blockDim.x);

  for (; idx < num_vertices; idx += stride) {
    if (view.is_inline(idx)) { continue; }

    auto const desc    = view.descriptors[idx];
    auto const locator = desc.locator;
    auto const height  = molt_height(locator);
    if (height == 0) { continue; }

    // A partitioned vertex has no ordering to check and no index to walk: its
    // leaves are buckets, and which slot holds a key comes from the hash rather
    // than from the order (requirement 136).
    if (molt_is_partitioned(height)) { continue; }

    auto const root = molt_root(locator);
    uint32_t mine   = 0;

    if (molt_has_overflow(locator)) {
      mine += molt_subtree_unsorted<vertex_t, edge_t>(
        view.pool, root, height, geometry::multi_leaf_class, molt_overflow_run_slot_back);
      mine += molt_subtree_unsorted<vertex_t, edge_t>(
        view.pool,
        molt_ov_root_of<vertex_t, edge_t>(view.pool, root),
        molt_ov_height_of<vertex_t, edge_t>(view.pool, root),
        geometry::multi_leaf_class,
        0);
      if (mine != 0) { atomicAdd(bad, mine); }
      continue;
    }

    auto const cls = molt_size_class(locator);
    mine += molt_subtree_unsorted<vertex_t, edge_t>(view.pool, root, height, cls, 0);

    if (height == 1) {
      // Requirement 132's prefix is dense, so at height 1 the degree has to BE
      // the live count and not merely bound it.
      auto const slots = static_cast<uint32_t>(geometry::class_slots(cls));
      auto const n     = static_cast<uint32_t>(molt_degree_of(desc));
      auto const* keys = view.pool.leaf_keys(cls, root);

      uint32_t live = 0;
      for (uint32_t i = 0; i < slots; ++i) {
        if (keys[i] != molt_slot_dead<vertex_t>) { ++live; }
      }
      if (n > slots || live != n) { ++mine; }
    }

    if (mine != 0) { atomicAdd(bad, mine); }
  }
}

/// @return how many leaves violate the ordering the build emits. Must be zero.
template <typename vertex_t, typename edge_t>
uint32_t molt_check_sorted_view(raft::handle_t const& handle,
                                molt_device_view_t<vertex_t, edge_t> view,
                                vertex_t num_vertices)
{
  if (num_vertices == 0) { return 0; }

  rmm::device_uvector<uint32_t> bad(1, handle.get_stream());
  RAFT_CUDA_TRY(cudaMemsetAsync(bad.data(), 0, sizeof(uint32_t), handle.get_stream()));

  auto constexpr block = 256;
  auto const blocks    = static_cast<int>(
    std::min<int64_t>((static_cast<int64_t>(num_vertices) + block - 1) / block, 65535));

  molt_check_sorted_kernel<vertex_t, edge_t>
    <<<blocks, block, 0, handle.get_stream()>>>(view, num_vertices, bad.data());
  RAFT_CHECK_CUDA(handle.get_stream());

  uint32_t host = 0;
  raft::update_host(&host, bad.data(), 1, handle.get_stream());
  handle.sync_stream();
  return host;
}

/// @return how many leaves violate the ordering the build emits. Must be zero.
template <typename vertex_t, typename edge_t, bool store_transposed, bool multi_gpu>
uint32_t molt_check_sorted(
  raft::handle_t const& handle,
  molt_graph_t<vertex_t, edge_t, store_transposed, multi_gpu> const& graph)
{
  return molt_check_sorted_view<vertex_t, edge_t>(
    handle, graph.view().device_view(), graph.number_of_vertices());
}

}  // namespace detail
}  // namespace cugraph
