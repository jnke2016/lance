/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Vertex and edge properties, the two containers every cuGraph primitive takes
 * and MOLT had none of. They follow cuGraph's split exactly, because the split
 * is not arbitrary: a primitive needs an endpoint's value and an edge's value at
 * different granularities and reaches them by different addresses.
 *
 * A VERTEX PROPERTY IS THE EASY ONE and is identical to cuGraph's. MOLT's
 * descriptors are indexed by vertex id, so a per-vertex value is a dense array
 * of V and `get(v)` is one load. Nothing about the structure enters into it.
 *
 * AN EDGE PROPERTY IS WHERE THE STRUCTURES DIVERGE, and MOLT comes out ahead.
 * cuGraph indexes an edge value by the edge's POSITION IN THE CSR INDEX ARRAY,
 * so a thread that has an edge must also have that offset, derived from the
 * row start. MOLT has no index array and no offsets, but it does have a dense
 * address for every key: a key lives at (size class, unit, slot), and that
 * triple already names a position. So an edge property here is a SECOND POOL
 * WITH THE SAME GEOMETRY as the key pool, and the value of the key at
 * (c, unit, slot) sits at (c, unit, slot) of the value pool.
 *
 * What that buys: no offset to derive and no indirection, because the address
 * is already in registers. Whoever found the key computed it to find the key.
 *
 * What it costs, stated plainly: the value pool is sized by the key pool's
 * CAPACITY rather than by the edge count, so it carries the same δ=1/8 slack the
 * keys do. At (v32,e32) with a 4 B value that is exactly the key pool's size.
 *
 * And the obligation it creates: a value only stays attached to its key if every
 * writer that places a key places the value in the same slot. That is
 * molt_claim_in_level for build and insert, and the move in molt_reclaim_edges,
 * which is the one pass allowed to relocate a key. Delete needs nothing, because
 * it tombstones the key and a value under a dead key is never read.
 */
#pragma once

#include <cugraph/molt_graph.hpp>

#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/fill.h>

#include <array>
#include <cstdint>
#include <type_traits>

namespace cugraph {

/// A work item, or an edge value, whose keys live in the DESCRIPTOR rather than
/// in the pool. Not a real size class; every accessor branches on it. Declared
/// here rather than beside the prims because both the property and the work
/// list have to agree on it.
auto constexpr molt_inline_block = uint8_t{0xff};

/// What an absent property yields. Stands in for cuGraph's thrust::nullopt so an
/// e_op can be written once and instantiated with or without a value.
struct molt_nothing_t {};

/**
 * @brief The "there is no property here" view, cuGraph's edge_dummy_property_t.
 *
 * Every overload it answers returns molt_nothing_t, so an unweighted call and a
 * weighted one instantiate the SAME primitive and the same e_op shape, and the
 * compiler deletes the load rather than the caller writing a second kernel.
 */
struct molt_dummy_property_view_t {
  /// So a writer can declare a local of the right type without knowing whether
  /// a property is present.
  using value_type = molt_nothing_t;

  __host__ __device__ molt_nothing_t get(uint64_t) const { return molt_nothing_t{}; }
  __host__ __device__ molt_nothing_t get(uint32_t, molt_unit_t, uint32_t) const
  {
    return molt_nothing_t{};
  }
  /// A no-op, so a writer can carry "the value" unconditionally and let the
  /// compiler delete it rather than guarding every store with a template test.
  __host__ __device__ void set(uint32_t, molt_unit_t, uint32_t, molt_nothing_t) const {}
  __host__ __device__ bool present() const { return false; }
};

struct molt_dummy_property_t {
  molt_dummy_property_view_t view() const { return molt_dummy_property_view_t{}; }
};

/// The weight of an edge value, which is 1 when there is no value. This is what
/// lets a weighted and an unweighted call share one e_op and one instantiation:
/// the unweighted branch folds to a multiply by a literal and the load is gone.
template <typename T, typename W>
__host__ __device__ inline T molt_weight_of(W w)
{
  if constexpr (std::is_same_v<W, molt_nothing_t>) {
    return T{1};
  } else {
    return static_cast<T>(w);
  }
}

// ---------------------------------------------------------------------------
// vertex properties
// ---------------------------------------------------------------------------

template <typename T>
struct molt_vertex_property_view_t {
  T const* values{};
  uint64_t n{};

  __host__ __device__ bool present() const { return values != nullptr; }
  __device__ T get(uint64_t v) const { return values[v]; }
};

template <typename T>
struct molt_vertex_property_mutable_view_t {
  T* values{};
  uint64_t n{};

  __host__ __device__ bool present() const { return values != nullptr; }
  __device__ T get(uint64_t v) const { return values[v]; }
  __device__ void set(uint64_t v, T val) const { values[v] = val; }
};

/**
 * @brief One value per vertex.
 *
 * Also does the job of cuGraph's edge_src_property_t / edge_dst_property_t. Those
 * exist because a multi-GPU run has to SHIP an endpoint's value to whichever rank
 * owns the edge, so the staged copy is a real object with a real update step.
 * Single GPU there is nothing to ship: the value is already addressable by vertex
 * id, so the source-property view points straight at this array and
 * update_edge_src_property costs nothing.
 */
template <typename vertex_t, typename T>
class molt_vertex_property_t {
 public:
  molt_vertex_property_t(raft::handle_t const& handle, size_t n_vertices)
    : values_(n_vertices, handle.get_stream())
  {
  }

  molt_vertex_property_t(raft::handle_t const& handle, size_t n_vertices, T init)
    : values_(n_vertices, handle.get_stream())
  {
    fill(handle, init);
  }

  void fill(raft::handle_t const& handle, T init)
  {
    thrust::fill(handle.get_thrust_policy(), values_.begin(), values_.end(), init);
  }

  molt_vertex_property_view_t<T> view() const
  {
    return molt_vertex_property_view_t<T>{values_.data(), values_.size()};
  }

  molt_vertex_property_mutable_view_t<T> mutable_view()
  {
    return molt_vertex_property_mutable_view_t<T>{values_.data(), values_.size()};
  }

  rmm::device_uvector<T>& values() { return values_; }
  rmm::device_uvector<T> const& values() const { return values_; }
  size_t size() const { return values_.size(); }

 private:
  rmm::device_uvector<T> values_;
};

// ---------------------------------------------------------------------------
// edge properties
// ---------------------------------------------------------------------------

/**
 * @brief Where the value of the key at (@p cls, @p unit, @p slot) lives.
 *
 * A unit index is CLASS RELATIVE, exactly as it is in the pool, so the value
 * buffers are per class too and this never needs a class tag stored anywhere. A
 * unit is `words_per_unit` slots wide whatever the class, which is what makes
 * the index one multiply and one add with no table.
 */
template <typename vertex_t, typename edge_t, typename T>
struct molt_edge_property_view_t {
  using value_type = T;

  T* values[molt_num_size_classes]{};
  uint64_t sizes[molt_num_size_classes]{};

  // INLINE VERTICES HAVE NO SLOT TO SHADOW. Their one or two keys are in the
  // descriptor, so the (unit, slot) trick has nothing to mirror and their values
  // need somewhere of their own. Two per vertex, indexed by vertex id, which is
  // O(V) rather than O(E) and needs no map: at (v32,e32) with a 4 B value that
  // is 8 B per vertex against the ~5 B per EDGE the graph itself costs.
  T* inline_values{};
  uint64_t inline_n{};

  __host__ __device__ bool present() const
  {
    return values[molt_geometry_t<vertex_t, edge_t>::multi_leaf_class] != nullptr;
  }

  __host__ __device__ static uint64_t index(molt_unit_t unit, uint32_t slot)
  {
    return static_cast<uint64_t>(unit) *
             static_cast<uint64_t>(molt_geometry_t<vertex_t, edge_t>::words_per_unit) +
           slot;
  }

  /// @p unit is the VERTEX ID when @p cls is molt_inline_block, since an inline
  /// vertex owns no unit and the vertex is what addresses its values.
  __device__ T get(uint32_t cls, molt_unit_t unit, uint32_t slot) const
  {
    if (cls == molt_inline_block) {
      auto const i = static_cast<uint64_t>(unit) * 2 + slot;
      return (inline_values != nullptr && i < inline_n) ? inline_values[i] : T{};
    }
    return values[cls][index(unit, slot)];
  }

  /// Silently ignores a write the buffers do not cover, the same tolerance
  /// molt_overflow_mark has: the value pool may lag the key pool by one batch,
  /// and a caller that has no property at all writes through a null view.
  __device__ void set(uint32_t cls, molt_unit_t unit, uint32_t slot, T val) const
  {
    if (cls == molt_inline_block) {
      auto const i = static_cast<uint64_t>(unit) * 2 + slot;
      if (inline_values != nullptr && i < inline_n) { inline_values[i] = val; }
      return;
    }
    if (values[cls] == nullptr) { return; }
    auto const i = index(unit, slot);
    if (i >= sizes[cls]) { return; }
    values[cls][i] = val;
  }
};

/**
 * @brief One value per edge SLOT, in a pool shaped like the key pool.
 *
 * Sized from the pool's layout rather than from the edge count, which is what
 * keeps the addressing free: slot `s` of unit `u` of class `c` is at the same
 * place in both pools, so no map is stored and none is looked up.
 *
 * Grown lazily by resize_to_pool, the same way the overflow words are, because
 * the pool grows under insert and a property allocated at build would stop
 * covering the levels a spill creates.
 */
template <typename vertex_t, typename edge_t, typename T>
class molt_edge_property_t {
 public:
  // NOTE 2026-10-02: one more initializer under MOLT_16B_LEAF. Same reason as
  // molt_pool_t's chunk_bases_: a std::array of device_uvector must name every
  // element, so this is the one place the class count cannot be a loop.
  // ORIGINAL: three initializers.
  explicit molt_edge_property_t(raft::handle_t const& handle)
    : buffers_{{rmm::device_uvector<T>(0, handle.get_stream()),
                rmm::device_uvector<T>(0, handle.get_stream()),
#ifdef MOLT_16B_LEAF
                rmm::device_uvector<T>(0, handle.get_stream()),
#endif
                rmm::device_uvector<T>(0, handle.get_stream())}},
      inline_(0, handle.get_stream())
  {
  }

  /// @p n_vertices sizes the inline side, two values per vertex. Pass 0 on a
  /// graph built with inline_low_degree off, where no vertex keeps keys in its
  /// descriptor and the array would be dead weight.
  void resize_to_pool(raft::handle_t const& handle,
                      molt_pool_t<vertex_t, edge_t> const& pool,
                      T init,
                      size_t n_vertices = 0)
  {
    if (inline_.size() < n_vertices * 2) {
      auto const was = inline_.size();
      inline_.resize(n_vertices * 2, handle.get_stream());
      thrust::fill(handle.get_thrust_policy(), inline_.begin() + was, inline_.end(), init);
    }

    auto constexpr per_unit =
      static_cast<uint64_t>(molt_geometry_t<vertex_t, edge_t>::words_per_unit);

    for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
      auto const want = static_cast<size_t>(pool.layout().units[c]) * per_unit;
      if (buffers_[c].size() >= want) { continue; }

      auto const was = buffers_[c].size();
      buffers_[c].resize(want, handle.get_stream());
      thrust::fill(
        handle.get_thrust_policy(), buffers_[c].begin() + was, buffers_[c].end(), init);
    }
  }

  molt_edge_property_view_t<vertex_t, edge_t, T> view() const
  {
    molt_edge_property_view_t<vertex_t, edge_t, T> v{};
    for (uint32_t c = 0; c < molt_num_size_classes; ++c) {
      v.values[c] = const_cast<T*>(buffers_[c].data());
      v.sizes[c]  = buffers_[c].size();
    }
    v.inline_values = const_cast<T*>(inline_.data());
    v.inline_n      = inline_.size();
    return v;
  }

  molt_edge_property_view_t<vertex_t, edge_t, T> mutable_view() { return view(); }

  rmm::device_uvector<T>& buffer(uint32_t size_class) { return buffers_[size_class]; }
  rmm::device_uvector<T> const& buffer(uint32_t size_class) const { return buffers_[size_class]; }

 private:
  std::array<rmm::device_uvector<T>, molt_num_size_classes> buffers_;
  rmm::device_uvector<T> inline_;
};

}  // namespace cugraph
