/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Plan → place → publish insert. Place writes new keys. Publish freezes the
 * body and hangs an overflow tree off slot 14 (mins, not a count). Body is
 * not rewritten. Overflow may grow; the body does not split.
 */
#pragma once

#include "structure/detail/molt_probe.cuh"

#include <cugraph/molt_graph.hpp>

#include <raft/core/device_span.hpp>
#include <raft/util/cudart_utils.hpp>

#include <limits>

namespace cugraph {
namespace detail {

enum molt_apply_kind : uint8_t {
  molt_apply_append  = 0,
  molt_apply_h1_ov   = 1,
  molt_apply_promote = 2,
  molt_apply_tall_ov = 3,
  molt_apply_empty   = 4,
  molt_apply_repack  = 5,
  // 19-23. The keys stay in descriptor lane 1 and no block is touched at all.
  molt_apply_inline = 6,
  // An inline vertex outgrows lane 1: its keys move into a fresh leaf together
  // with the batch's. The old keys come from the LOCATOR rather than from a
  // block, which is the only way this differs from molt_apply_promote.
  molt_apply_inline_up = 7,
};

/// molt_inline_cap over every instantiation: 2 at int32, 1 at int64.
constexpr uint32_t molt_inline_cap_max = 2;

/// Does this kind allocate the leaf that `leaf0` points at, rather than
/// appending into one the vertex already owns? Those three are also the only
/// kinds whose destination class the plan gets to choose (item 34).
__host__ __device__ inline bool molt_kind_allocates_leaf(uint8_t kind)
{
  return (kind == molt_apply_promote) || (kind == molt_apply_empty) ||
         (kind == molt_apply_inline_up);
}

template <typename vertex_t, typename edge_t>
struct molt_apply_rec_t {
  molt_unit_t tail{};
  molt_unit_t parent{};
  molt_unit_t body_base{};
  molt_unit_t ov_old_base{};
  uint32_t body_n{};
  uint32_t ov_old_n{};
  uint32_t n_fit{};
  uint32_t n_over{};
  uint32_t n_lt{};
  uint32_t n_leaves{};
  uint32_t n_roots{};
  uint32_t tail_live{};
  uint32_t n_ov_fit{};
  uint32_t ov_tail_live{};
  uint32_t ov_old_keys{};
  uint8_t tail_class{};
  uint8_t kind{};

  // The class of the leaf `leaf0` points at, for the kinds that allocate one.
  // The smallest class the vertex's whole degree fits, and multi_leaf_class
  // whenever the vertex ends above height 1 — a taller vertex uses the largest
  // class throughout (item 33), and the tree's readers assume it. Insert used to
  // allocate 128 B unconditionally, which wasted 56-75% of the root-leaf bytes
  // and disagreed with what build produces for the same degree (item 34).
  uint8_t new_class{};

  // How many keys to take from descriptor lane 1 rather than from the batch.
  // Non-zero only for molt_apply_inline_up (items 19-23).
  uint8_t pre_n{};
};

/// Does this vertex take its new leaf from size class @p c rather than from the
/// largest one? The reservation stage's predicate, and the only thing that
/// decides which of the three arenas `leaf0` points into.
template <typename vertex_t, typename edge_t>
__host__ __device__ inline bool molt_takes_small_leaf(
  molt_apply_rec_t<vertex_t, edge_t> const& r, uint32_t c)
{
  return molt_kind_allocates_leaf(r.kind) && (static_cast<uint32_t>(r.new_class) == c);
}

template <typename vertex_t, typename edge_t>
__device__ molt_unit_t molt_min_live_child(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                           molt_unit_t node,
                                           uint32_t skip_tail)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;
  auto const n   = geometry::fanout - skip_tail;
  auto best      = std::numeric_limits<molt_unit_t>::max();
  for (uint32_t i = 0; i < n; ++i) {
    if (pool.node_keys(node)[i] == molt_key_pad<vertex_t>) { continue; }
    auto const u = static_cast<molt_unit_t>(pool.node_child(node)[i]);
    if (u != static_cast<molt_unit_t>(static_cast<child_t>(molt_descriptor_t::invalid_unit)) &&
        u < best) {
      best = u;
    }
  }
  return best;
}

/// @p sep_out, when given, receives the separator the winning child was reached
/// by. That is the child's true lower bound — every key a descent can route to
/// it is >= it — which is what the plan needs and what its own slot 0 only
/// approximates: delete can raise a leaf's minimum above its separator, and can
/// empty a leaf entirely, at which point slot 0 is a dead slot holding
/// invalid_vertex_id and compares BELOW every key (item 132).
template <typename vertex_t, typename edge_t>
__device__ molt_unit_t molt_max_sep_child(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                          molt_unit_t node,
                                          uint32_t skip_tail,
                                          molt_unit_t* parent_out,
                                          vertex_t* sep_out = nullptr)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const n   = geometry::fanout - skip_tail;
  int slot       = -1;
  vertex_t best  = vertex_t{};
  for (uint32_t i = 0; i < n; ++i) {
    auto const sep = pool.node_keys(node)[i];
    if (sep == molt_key_pad<vertex_t>) { continue; }
    if (slot < 0 || sep > best) {
      best = sep;
      slot = static_cast<int>(i);
    }
  }
  *parent_out = node;
  if (slot < 0) { return molt_descriptor_t::invalid_unit; }
  if (sep_out != nullptr) { *sep_out = best; }
  return static_cast<molt_unit_t>(pool.node_child(node)[slot]);
}

__device__ inline uint32_t molt_ov_index_nodes(uint32_t n_leaves)
{
  uint32_t t = 0;
  for (uint32_t n = n_leaves; n > 1;) {
    n = (n + 15) / 16;
    t += n;
  }
  return t;
}

template <typename vertex_t>
__device__ uint32_t molt_lower_bound_run(vertex_t const* keys, uint32_t n, vertex_t x)
{
  uint32_t lo = 0;
  uint32_t hi = n;
  while (lo < hi) {
    auto const mid = (lo + hi) >> 1;
    if (keys[mid] < x) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/// The smallest class @p n keys fit, or multi_leaf_class when none does. The
/// same rule build uses, so a vertex reached by insert ends up in the block a
/// vertex of the same degree reached by build would (item 34).
///
/// NOTE 2026-10-02: takes @p partition and starts at molt_min_leaf_class,
/// which is the same change molt_shape_of took and for the same reason. ITEM
/// 34 IS WHY IT HAS TO: build offers the 16 B class only to a partitioned
/// run, so an insert that offered it to everyone would put a degree-4 vertex
/// in a different block from a degree-4 vertex the build placed, in the same
/// graph. ORIGINAL: no partition parameter, and `for (uint32_t c = 0; ...`.
template <typename vertex_t, typename edge_t>
__host__ __device__ inline uint8_t molt_class_for(uint32_t n, bool partition)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  for (uint32_t c = molt_min_leaf_class(partition); c < geometry::num_size_classes; ++c) {
    if (n <= static_cast<uint32_t>(geometry::class_slots(c))) { return static_cast<uint8_t>(c); }
  }
  return static_cast<uint8_t>(geometry::multi_leaf_class);
}

template <typename vertex_t, typename edge_t>
__device__ void molt_plan_one(molt_pool_view_t<vertex_t, edge_t> const& pool,
                              molt_descriptor_t const& desc,
                              vertex_t const* keys,
                              int n_new,
                              molt_apply_rec_t<vertex_t, edge_t>& rec,
                              bool inline_low_degree = false,
                              // NOTE 2026-10-02: added, and only molt_class_for
                              // reads it. See molt_min_leaf_class.
                              bool partition = false)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  rec            = molt_apply_rec_t<vertex_t, edge_t>{};
  rec.new_class  = geometry::multi_leaf_class;
  if (n_new <= 0) { return; }

  auto const degree = static_cast<uint32_t>(molt_degree_of(desc));
  auto const loc    = desc.locator;

  // BEFORE molt_height, always. An inline vertex's lane 1 is two packed keys,
  // and reading a height out of it yields a garbage locator that the rest of
  // this function would then descend (items 19-23, and molt_lookup's ordering).
  auto const cap       = static_cast<uint32_t>(molt_inline_cap<vertex_t>());
  auto const is_inline = inline_low_degree && molt_is_inline_desc(desc);

  if (inline_low_degree && (degree == 0 || is_inline) &&
      (degree + static_cast<uint32_t>(n_new) <= cap)) {
    // Still fits lane 1: no block, no pool traffic, nothing for place to do.
    rec.kind  = molt_apply_inline;
    rec.pre_n = static_cast<uint8_t>(degree);
    rec.n_fit = static_cast<uint32_t>(n_new);
    return;
  }

  if (is_inline) {
    // Lane 1 overflows into a real leaf. Identical in shape to a class
    // promotion, with `pre_n` keys coming out of the locator instead of out of
    // the old block, so publish is the only place that has to know.
    auto const total = degree + static_cast<uint32_t>(n_new);
    rec.kind         = molt_apply_inline_up;
    rec.pre_n        = static_cast<uint8_t>(degree);
    rec.tail_live    = degree;
    rec.tail_class   = geometry::multi_leaf_class;
    if (total <= static_cast<uint32_t>(geometry::max_slots)) {
      rec.n_fit     = static_cast<uint32_t>(n_new);
      rec.n_over    = 0;
      rec.n_leaves  = 1;
      rec.n_roots   = 0;
      rec.new_class = molt_class_for<vertex_t, edge_t>(total, partition);
      return;
    }
    rec.n_fit     = static_cast<uint32_t>(geometry::max_slots) - degree;
    rec.n_over    = static_cast<uint32_t>(n_new) - rec.n_fit;
    rec.n_leaves  = 1 + (rec.n_over + static_cast<uint32_t>(geometry::max_slots) - 1) /
                         static_cast<uint32_t>(geometry::max_slots);
    rec.n_roots   = molt_ov_index_nodes(rec.n_leaves - 1) + 1;
    rec.body_n    = 1;
    rec.body_base = 0;
    return;
  }

  auto const height = molt_height(loc);

  if (degree == 0 || height == 0) {
    rec.kind      = molt_apply_empty;
    rec.n_fit     = (static_cast<uint32_t>(n_new) < geometry::max_slots)
                      ? static_cast<uint32_t>(n_new)
                      : static_cast<uint32_t>(geometry::max_slots);
    rec.n_over    = static_cast<uint32_t>(n_new) - rec.n_fit;
    rec.n_leaves  = (rec.n_over + static_cast<uint32_t>(geometry::max_slots) - 1) /
                      static_cast<uint32_t>(geometry::max_slots) +
                    uint32_t{1};
    rec.n_roots     = (rec.n_leaves > 1)
                    ? (molt_ov_index_nodes(rec.n_leaves - 1) + 1)
                    : uint32_t{0};
    rec.tail_class  = geometry::multi_leaf_class;
    rec.tail_live   = 0;
    rec.body_n      = 1;
    // Height 1 exactly when nothing overflowed, and only then is the class the
    // plan's to pick: a body leaf under a wrap node is a tree child.
    if (rec.n_over == 0) { rec.new_class = molt_class_for<vertex_t, edge_t>(rec.n_fit, partition); }
    return;
  }

  if (height == 1) {
    auto const c     = molt_size_class(loc);
    auto const slots = static_cast<uint32_t>(geometry::class_slots(c));
    rec.tail         = molt_root(loc);
    rec.tail_class   = static_cast<uint8_t>(c);
    rec.tail_live    = degree;
    auto const slack = (degree < slots) ? (slots - degree) : uint32_t{0};
    rec.n_fit        = (static_cast<uint32_t>(n_new) < slack) ? static_cast<uint32_t>(n_new) : slack;
    rec.n_over       = static_cast<uint32_t>(n_new) - rec.n_fit;
    if (rec.n_over == 0) {
      rec.kind = molt_apply_append;
      return;
    }
    if (c < geometry::multi_leaf_class &&
        degree + static_cast<uint32_t>(n_new) <= static_cast<uint32_t>(geometry::max_slots)) {
      rec.kind     = molt_apply_promote;
      rec.n_fit    = static_cast<uint32_t>(n_new);
      rec.n_over   = 0;
      rec.n_leaves = 1;
      rec.n_roots  = 0;
      rec.tail_class = static_cast<uint8_t>(c);
      rec.new_class  = molt_class_for<vertex_t, edge_t>(degree + static_cast<uint32_t>(n_new),
                                                       partition);
      return;
    }
    if (c < geometry::multi_leaf_class) {
      rec.kind       = molt_apply_promote;
      rec.n_fit      = static_cast<uint32_t>(geometry::max_slots) - degree;
      rec.n_over     = static_cast<uint32_t>(n_new) - rec.n_fit;
      rec.n_leaves   = 1 + (rec.n_over + static_cast<uint32_t>(geometry::max_slots) - 1) /
                           static_cast<uint32_t>(geometry::max_slots);
      rec.n_roots    = molt_ov_index_nodes(rec.n_leaves - 1) + 1;
      rec.tail_class = static_cast<uint8_t>(c);
      rec.body_n     = 1;
      rec.body_base  = 0;
      return;
    }
    rec.kind     = molt_apply_h1_ov;
    rec.n_leaves = (rec.n_over + static_cast<uint32_t>(geometry::max_slots) - 1) /
                   static_cast<uint32_t>(geometry::max_slots);
    rec.n_roots   = molt_ov_index_nodes(rec.n_leaves) + 1;
    rec.body_n    = 1;
    rec.body_base = rec.tail;
    return;
  }

  auto const overflow = molt_has_overflow(loc);
  auto const skip     = overflow ? molt_overflow_run_slot_back : 0u;
  auto root           = molt_root(loc);
  auto unit           = root;
  rec.parent          = molt_descriptor_t::invalid_unit;
  auto tail_sep       = molt_key_pad<vertex_t>;
  for (auto level = height; level > 1; --level) {
    unit = molt_max_sep_child<vertex_t, edge_t>(pool, unit, skip, &rec.parent, &tail_sep);
  }
  rec.tail       = unit;
  rec.tail_class = geometry::multi_leaf_class;
  rec.tail_live  = molt_leaf_live<vertex_t, edge_t>(pool, rec.tail_class, rec.tail);
  auto const slack =
    (rec.tail_live < geometry::max_slots)
      ? (static_cast<uint32_t>(geometry::max_slots) - rec.tail_live)
      : uint32_t{0};
  // The SEPARATOR, not slot 0. Those agree on anything build produced, and stop
  // agreeing after a delete: the tail leaf's minimum can rise above its
  // separator, and an emptied tail leaf's slot 0 is a dead slot holding
  // invalid_vertex_id, which compares below every key. Reading that as the bound
  // appends keys that belong in an EARLIER leaf into this one, where the scan
  // still finds them but no descent ever will (item 132).
  auto const tail_min = tail_sep;
  rec.n_lt            = molt_lower_bound_run(keys, static_cast<uint32_t>(n_new), tail_min);
  auto const n_ge     = static_cast<uint32_t>(n_new) - rec.n_lt;
  rec.n_fit           = (n_ge < slack) ? n_ge : slack;
  rec.n_over          = static_cast<uint32_t>(n_new) - rec.n_fit;

  if (overflow) {
    rec.body_base = static_cast<molt_unit_t>(
      pool.node_child(root)[geometry::fanout - molt_overflow_body_slot_back]);
    rec.body_n    = molt_unpack_body_n(
      pool.node_keys(root)[geometry::fanout - molt_overflow_body_slot_back]);
    auto ov_u = molt_ov_root_of<vertex_t, edge_t>(pool, root);
    auto ov_h = molt_ov_height_of<vertex_t, edge_t>(pool, root);
    rec.ov_old_base = ov_u;
    for (auto level = ov_h; level > 1; --level) {
      rec.ov_old_base = molt_min_live_child<vertex_t, edge_t>(pool, rec.ov_old_base, 0);
    }
    rec.ov_old_n = 0;
    {
      auto u = ov_u;
      auto h = ov_h;
      while (h > 1) {
        uint32_t live = 0;
        molt_unit_t first{};
        molt_unit_t last{};
        for (uint32_t i = 0; i < geometry::fanout; ++i) {
          if (pool.node_keys(u)[i] == molt_key_pad<vertex_t>) { continue; }
          if (live == 0) { first = static_cast<molt_unit_t>(pool.node_child(u)[i]); }
          last = static_cast<molt_unit_t>(pool.node_child(u)[i]);
          ++live;
        }
        rec.ov_old_n = rec.ov_old_n * 16 + (live - 1);
        u            = last;
        --h;
      }
      rec.ov_old_n += 1;
    }
    rec.ov_old_keys = 0;
    {
      auto const stride = static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));
      for (uint32_t i = 0; i < rec.ov_old_n; ++i) {
        rec.ov_old_keys += molt_leaf_live<vertex_t, edge_t>(
          pool, geometry::multi_leaf_class, rec.ov_old_base + stride * i);
      }
    }
    auto const stride = static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));
    auto const ov_tail =
      rec.ov_old_base + stride * static_cast<molt_unit_t>(rec.ov_old_n - 1);
    rec.ov_tail_live =
      molt_leaf_live<vertex_t, edge_t>(pool, geometry::multi_leaf_class, ov_tail);
  } else {
    // Counted, not derived from the degree: delete leaves a height >= 2 vertex
    // with more leaves than `ceil(degree / max_slots)`, and a body run short of
    // its own leaves strands the ones past the end (see molt_leaf_span_thread).
    auto const span = molt_leaf_span_thread<vertex_t, edge_t>(pool, loc);
    rec.body_base   = span.base;
    rec.body_n      = span.n;
  }

  if (rec.n_over == 0) {
    rec.kind = molt_apply_append;
    return;
  }

  auto const slots = static_cast<uint32_t>(geometry::max_slots);
  if (overflow) {
    auto const stride = static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));
    auto const ov_tail =
      rec.ov_old_base + stride * static_cast<molt_unit_t>(rec.ov_old_n - 1);
    // Live MAXIMUM, not slot 0 and not the minimum, and molt_key_pad when the
    // leaf has emptied: an over-large bound only routes more keys through the
    // repack, which rebuilds the tree and is always correct, while a dead slot 0
    // reads as -1 and appends keys below the leaf's own separator (item 132).
    //
    // The minimum was not a strong enough bound. It keeps the appended keys above
    // the leaf's SEPARATOR, which is all a height-1 overflow needs, since there
    // is no index to route through and the single leaf is scanned whole. But it
    // lets the leaf itself fall out of order, and the repack below is a two-way
    // merge that reads the old keys as one flat stream and requires them sorted.
    // Fed an unsorted stream it emits unsorted leaves, and molt_build_ov then
    // takes slot 0 of each as that leaf's separator as if it were the leaf's
    // minimum. The resulting sibling ranges OVERLAP, so molt_ov_has_key routes a
    // key to the last leaf whose separator is below it and every key sitting in
    // an earlier leaf above that separator becomes unreachable -- a silent false
    // negative that a scan cannot see, because a scan reads every overflow leaf
    // unconditionally. Observed as a triangle undercount that only appeared once
    // an overflow region outgrew its first leaf.
    //
    // Bounding by the maximum makes the append a pure extension: the batch keys
    // arrive sorted, so a tail leaf that starts sorted stays sorted, the repack's
    // precondition holds by construction, and slot 0 of every half it produces is
    // genuinely that half's minimum. The price is that a batch straddling the
    // tail's range now repacks instead of appending.
    auto const ov_max =
      molt_leaf_max_live<vertex_t, edge_t>(pool, geometry::multi_leaf_class, ov_tail);
    auto const ov_slack =
      (rec.ov_tail_live < slots) ? (slots - rec.ov_tail_live) : uint32_t{0};
    auto const p = molt_lower_bound_run(keys, static_cast<uint32_t>(n_new), ov_max);
    auto const fit_end = rec.n_lt + rec.n_fit;
    auto const in_fit_lt =
      (p > rec.n_lt) ? ((p < fit_end ? p : fit_end) - rec.n_lt) : uint32_t{0};
    auto const n_lt_ov     = p - in_fit_lt;
    auto const leftover_ge = rec.n_over - n_lt_ov;
    rec.n_ov_fit           = (leftover_ge < ov_slack) ? leftover_ge : ov_slack;
    auto const n_rest      = rec.n_over - rec.n_ov_fit;
    if (n_lt_ov == 0 && n_rest == 0) {
      rec.kind     = molt_apply_append;
      rec.n_leaves = 0;
      rec.n_roots  = 0;
      return;
    }
    rec.kind     = molt_apply_repack;
    rec.n_ov_fit = 0;
    rec.n_leaves = (rec.ov_old_keys + rec.n_over + slots - 1) / slots;
    rec.n_roots  = molt_ov_index_nodes(rec.n_leaves);
  } else {
    rec.kind     = molt_apply_tall_ov;
    rec.n_leaves = (rec.n_over + slots - 1) / slots;
    rec.n_roots  = molt_ov_index_nodes(rec.n_leaves);
    auto const k14 = pool.node_keys(root)[geometry::fanout - molt_overflow_run_slot_back];
    auto const k15 = pool.node_keys(root)[geometry::fanout - molt_overflow_body_slot_back];
    if (k14 != molt_key_pad<vertex_t> || k15 != molt_key_pad<vertex_t>) { rec.n_roots += 1; }
  }
}

template <typename vertex_t, typename edge_t>
__global__ static void molt_plan_kernel(molt_pool_view_t<vertex_t, edge_t> pool,
                                        molt_descriptor_t const* descriptors,
                                        vertex_t const* sources,
                                        edge_t const* run_off,
                                        vertex_t const* minors,
                                        molt_apply_rec_t<vertex_t, edge_t>* recs,
                                        uint32_t n_src,
                                        bool inline_low_degree,
                                        // NOTE 2026-10-02: added; carries the
                                        // graph's has_partitioned() down to
                                        // molt_class_for.
                                        bool partition)
{
  auto const s = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  if (s >= n_src) { return; }
  auto const first = run_off[s];
  auto const n     = static_cast<int>(run_off[s + 1] - first);
  molt_plan_one<vertex_t, edge_t>(
    pool, descriptors[sources[s]], minors + first, n, recs[s], inline_low_degree, partition);

}

template <typename vertex_t, typename edge_t>
__device__ uint32_t molt_over_rank(molt_apply_rec_t<vertex_t, edge_t> const& rec, uint32_t i)
{
  if (i < rec.n_lt) { return i; }
  return i - rec.n_fit;
}

template <typename vertex_t, typename edge_t>
__global__ static void molt_place_kernel(molt_pool_view_t<vertex_t, edge_t> pool,
                                         edge_t const* run_off,
                                         vertex_t const* minors,
                                         molt_apply_rec_t<vertex_t, edge_t> const* recs,
                                         molt_unit_t const* leaf0,
                                         uint32_t n_src,
                                         size_t n_keys)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const e   = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  if (e >= n_keys) { return; }

  uint32_t lo = 0;
  uint32_t hi = n_src;
  while (lo + 1 < hi) {
    auto const mid = (lo + hi) >> 1;
    if (run_off[mid] <= static_cast<edge_t>(e)) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  auto const s   = lo;
  auto const rec = recs[s];
  auto const i   = static_cast<uint32_t>(static_cast<edge_t>(e) - run_off[s]);
  auto const key = minors[e];
  auto const cls = geometry::multi_leaf_class;
  auto const stride =
    static_cast<molt_unit_t>(geometry::class_units(cls));

  // The keys never leave the descriptor, so there is no block to write and
  // publish owns the whole transition (items 19-23).
  if (rec.kind == molt_apply_inline) { return; }

  auto const in_fit = (i >= rec.n_lt) && (i < rec.n_lt + rec.n_fit);
  if (in_fit) {
    auto const slot = rec.tail_live + (i - rec.n_lt);
    molt_unit_t unit{};
    uint32_t c{};
    if (molt_kind_allocates_leaf(rec.kind)) {
      unit = leaf0[s];
      c    = rec.new_class;
    } else {
      unit = rec.tail;
      c    = rec.tail_class;
    }
    pool.leaf_keys(c, unit)[slot] = key;
    return;
  }

  if (rec.n_over == 0) { return; }
  auto const rank = molt_over_rank(rec, i);
  if (rank < rec.n_ov_fit) {
    auto const unit =
      rec.ov_old_base + stride * static_cast<molt_unit_t>(rec.ov_old_n - 1);
    pool.leaf_keys(cls, unit)[rec.ov_tail_live + rank] = key;
    return;
  }
  if (rec.kind == molt_apply_repack) { return; }
  auto skip = uint32_t{0};
  if (molt_kind_allocates_leaf(rec.kind)) { skip = 1; }
  auto const r    = rank - rec.n_ov_fit;
  auto const leaf = r / static_cast<uint32_t>(geometry::max_slots);
  auto const slot = r % static_cast<uint32_t>(geometry::max_slots);
  auto const unit = leaf0[s] + stride * static_cast<molt_unit_t>(skip + leaf);
  pool.leaf_keys(cls, unit)[slot] = key;
}

template <typename vertex_t, typename edge_t>
__device__ void molt_pad_node(molt_pool_view_t<vertex_t, edge_t> const& pool, molt_unit_t node)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;
  auto* keys     = pool.node_keys(node);
  auto* ch       = pool.node_child(node);
  for (uint32_t i = 0; i < geometry::fanout; ++i) {
    keys[i] = molt_key_pad<vertex_t>;
    ch[i]   = static_cast<child_t>(molt_descriptor_t::invalid_unit);
  }
}

template <typename vertex_t, typename edge_t>
__device__ void molt_write_reserved(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                    molt_unit_t root,
                                    molt_unit_t body_base,
                                    uint32_t body_n,
                                    molt_unit_t ov_root,
                                    vertex_t ov_min,
                                    uint32_t ov_h)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;
  auto const bs  = geometry::fanout - molt_overflow_body_slot_back;
  auto const os  = geometry::fanout - molt_overflow_run_slot_back;
  pool.node_keys(root)[bs]  = molt_pack_body_meta<vertex_t>(body_n, ov_h);
  pool.node_child(root)[bs] = static_cast<child_t>(body_base);
  pool.node_keys(root)[os]  = ov_min;
  pool.node_child(root)[os] = static_cast<child_t>(ov_root);
}

template <typename vertex_t, typename edge_t>
__device__ molt_unit_t molt_ov_src_leaf(molt_unit_t b0,
                                       uint32_t n0,
                                       molt_unit_t b1,
                                       uint32_t n1,
                                       molt_unit_t stride,
                                       uint32_t i)
{
  (void)n1;
  return (i < n0) ? (b0 + stride * i) : (b1 + stride * (i - n0));
}

template <typename vertex_t, typename edge_t>
__device__ void molt_build_ov(molt_pool_view_t<vertex_t, edge_t> const& pool,
                              molt_unit_t b0,
                              uint32_t n0,
                              molt_unit_t b1,
                              uint32_t n1,
                              molt_unit_t idx,
                              molt_unit_t* ov_root,
                              uint32_t* ov_h)
{
  using geometry    = molt_geometry_t<vertex_t, edge_t>;
  using child_t     = typename geometry::child_t;
  auto const stride = static_cast<molt_unit_t>(geometry::class_units(geometry::multi_leaf_class));
  auto const n      = n0 + n1;
  if (n <= 1) {
    *ov_root = (n0 > 0) ? b0 : b1;
    *ov_h    = 1;
    return;
  }
  auto src0     = b0;
  auto srcn0    = n0;
  auto src1     = b1;
  auto srcn1    = n1;
  auto src_leaf = true;
  auto out      = idx;
  *ov_h         = 1;
  auto src_n    = n;
  while (src_n > 1) {
    auto const nn = (src_n + 15) / 16;
    for (uint32_t i = 0; i < nn; ++i) {
      auto const node = out + stride * i;
      molt_pad_node<vertex_t, edge_t>(pool, node);
      auto const take = (src_n - i * 16 < 16) ? (src_n - i * 16) : 16u;
      for (uint32_t j = 0; j < take; ++j) {
        auto const si = i * 16 + j;
        molt_unit_t ch{};
        if (src_leaf) {
          ch = molt_ov_src_leaf<vertex_t, edge_t>(src0, srcn0, src1, srcn1, stride, si);
          pool.node_keys(node)[j]  = pool.leaf_keys(geometry::multi_leaf_class, ch)[0];
        } else {
          ch = src0 + stride * si;
          pool.node_keys(node)[j] = pool.node_keys(ch)[0];
        }
        pool.node_child(node)[j] = static_cast<child_t>(ch);
      }
    }
    src0     = out;
    srcn0    = nn;
    src1     = 0;
    srcn1    = 0;
    src_leaf = false;
    out += stride * nn;
    src_n = nn;
    *ov_h += 1;
  }
  *ov_root = src0;
}

template <typename vertex_t, typename edge_t>
__device__ void molt_hang_ov(molt_pool_view_t<vertex_t, edge_t> const& pool,
                             molt_unit_t root,
                             molt_unit_t body,
                             uint32_t body_n,
                             molt_unit_t b0,
                             uint32_t n0,
                             molt_unit_t idx)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  molt_unit_t ov_r{};
  uint32_t ov_h{};
  molt_build_ov<vertex_t, edge_t>(pool, b0, n0, 0, 0, idx, &ov_r, &ov_h);
  molt_write_reserved<vertex_t, edge_t>(
    pool, root, body, body_n, ov_r, pool.leaf_keys(geometry::multi_leaf_class, b0)[0], ov_h);
}

template <typename vertex_t, typename edge_t>
__device__ vertex_t molt_node_min_key(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                      molt_unit_t node,
                                      uint32_t skip_tail)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const n   = geometry::fanout - skip_tail;
  vertex_t best  = molt_key_pad<vertex_t>;
  for (uint32_t i = 0; i < n; ++i) {
    auto const k = pool.node_keys(node)[i];
    if (k != molt_key_pad<vertex_t> && k < best) { best = k; }
  }
  return best;
}

template <typename vertex_t, typename edge_t>
__device__ void molt_copy_leaf(molt_pool_view_t<vertex_t, edge_t> const& pool,
                               uint32_t src_c,
                               molt_unit_t src,
                               molt_unit_t dst,
                               uint32_t dst_c)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const cls = dst_c;
  auto const ns  = static_cast<uint32_t>(geometry::class_slots(src_c));
  auto const nd  = static_cast<uint32_t>(geometry::class_slots(cls));
  auto* sk       = pool.leaf_keys(src_c, src);
  auto* dk       = pool.leaf_keys(cls, dst);
  // The source's live keys are its dense prefix, so the copy stops at the first
  // pad rather than consulting a bitmap (requirements 132, 134).
  uint32_t w = 0;
  for (uint32_t i = 0; i < ns && w < nd; ++i) {
    if (sk[i] == molt_slot_dead<vertex_t>) { break; }
    dk[w++] = sk[i];
  }
  // Deliberately does NOT pad beyond `w`, even though the destination is a fresh
  // block whose tail holds allocator residue. molt_place_kernel has already
  // written this vertex's new keys at [tail_live, tail_live + n_fit), and this
  // runs afterwards in publish, so padding here would erase them. The
  // molt_set_leaf_live call that follows every use of this function pads from
  // tail_live + n_fit, which is the correct boundary (requirement 134).
}

/**
 * @brief Record a FRESH leaf's live count, which is now purely an act of padding.
 *
 * The block came off the bump cursor holding allocator residue, and with no mask
 * word the probe would read that residue as live keys. So the padding IS the
 * live count: slots [0, n) hold this vertex's keys, and everything above must be
 * molt_key_pad for `n` to be recoverable (requirement 134).
 *
 * There is no molt_or_tail_mask counterpart any more. Extending an EXISTING
 * leaf needs no bookkeeping at all: [live, slots) is already pad, the append
 * overwrites [live, live + add) with real keys, and the first pad slot has moved
 * to live + add on its own. The keys are the record.
 */
template <typename vertex_t, typename edge_t>
__device__ void molt_set_leaf_live(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                   uint32_t c,
                                   molt_unit_t unit,
                                   uint32_t n)
{
  molt_pad_leaf_tail<vertex_t, edge_t>(pool, c, unit, n);
}

template <typename vertex_t, typename edge_t>
__device__ void molt_pad_ov_leaves(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                    molt_unit_t base,
                                    uint32_t n_leaves,
                                    uint32_t n_over)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  auto const cls = geometry::multi_leaf_class;
  auto const stride =
    static_cast<molt_unit_t>(geometry::class_units(cls));
  auto const slots = static_cast<uint32_t>(geometry::max_slots);
  for (uint32_t i = 0; i < n_leaves; ++i) {
    auto const n = (i + 1 < n_leaves) ? slots
                                      : (n_over - i * slots);
    molt_set_leaf_live<vertex_t, edge_t>(pool, cls, base + stride * i, n);
  }
}

// molt_leaf_min_live and molt_leaf_min_to_slot0 live in molt_probe.cuh: the
// delete path needs them too, on the same leaf, for the same reason (item 132).

template <typename vertex_t, typename edge_t>
__device__ void molt_h1_min_swap(molt_pool_view_t<vertex_t, edge_t> const& pool,
                                 uint32_t c,
                                 molt_unit_t unit,
                                 uint32_t live,
                                 vertex_t first)
{
  auto* keys = pool.leaf_keys(c, unit);
  if (first < keys[0]) {
    auto const tmp        = keys[0];
    keys[0]               = first;
    keys[live]            = tmp;
  }
}

template <typename vertex_t, typename edge_t>
__global__ static void molt_publish_kernel(molt_pool_view_t<vertex_t, edge_t> pool,
                                           molt_descriptor_t* descriptors,
                                           vertex_t const* sources,
                                           edge_t const* run_off,
                                           vertex_t const* minors,
                                           molt_apply_rec_t<vertex_t, edge_t> const* recs,
                                           molt_unit_t const* leaf0,
                                           molt_unit_t const* root0,
                                           uint32_t n_src)
{
  using geometry = molt_geometry_t<vertex_t, edge_t>;
  using child_t  = typename geometry::child_t;
  using mask_t   = typename geometry::mask_t;
  auto const s   = threadIdx.x + static_cast<size_t>(blockIdx.x) * blockDim.x;
  if (s >= n_src) { return; }

  auto const rec   = recs[s];
  auto const v     = sources[s];
  auto const n_new = static_cast<uint32_t>(run_off[s + 1] - run_off[s]);
  if (n_new == 0) { return; }
  auto& desc       = descriptors[v];
  auto const cls   = geometry::multi_leaf_class;
  auto const stride =
    static_cast<molt_unit_t>(geometry::class_units(cls));
  auto const first_key = minors[run_off[s]];

  auto const ov_skip  = molt_kind_allocates_leaf(rec.kind) ? uint32_t{1} : uint32_t{0};
  auto const ov_n = (rec.n_leaves > ov_skip) ? (rec.n_leaves - ov_skip) : uint32_t{0};
  // The class of the leaf this vertex is moving INTO, which is only the largest
  // class when the vertex ends above height 1 (item 34).
  auto const dst_cls = static_cast<uint32_t>(rec.new_class);
  auto const ov_base =
    (ov_n > 0) ? (leaf0[s] + stride * static_cast<molt_unit_t>(ov_skip))
               : molt_descriptor_t::invalid_unit;
  auto const n_idx    = molt_ov_index_nodes(ov_n);
  auto const idx_base = root0[s];
  auto const wrap =
    (rec.n_roots > n_idx) ? (root0[s] + stride * static_cast<molt_unit_t>(n_idx)) : root0[s];

  auto const* fit_keys = minors + run_off[s] + rec.n_lt;


  if (rec.kind == molt_apply_append) {
    // Nothing to record for the appended keys themselves, in the body tail or in
    // the overflow tail: molt_place_kernel wrote them over pad slots, which is
    // what makes them live (requirement 134).
    if (molt_height(desc.locator) == 1 && rec.n_fit > 0) {
      molt_h1_min_swap<vertex_t, edge_t>(
        pool, rec.tail_class, rec.tail, rec.tail_live, first_key);
    }
    molt_add_degree(desc, n_new);
    return;
  }

  if (rec.kind == molt_apply_inline) {
    // Lane 1 is the payload. The old keys are read out of it before it is
    // rewritten, since this is the same word (items 19-23).
    vertex_t k[molt_inline_cap_max];
    for (uint32_t i = 0; i < rec.pre_n; ++i) {
      k[i] = molt_inline_key<vertex_t>(desc.locator, i);
    }
    for (uint32_t i = 0; i < rec.n_fit; ++i) {
      k[rec.pre_n + i] = fit_keys[i];
    }
    desc.locator = (rec.pre_n + rec.n_fit == 1) ? molt_pack_inline<vertex_t>(k[0])
                                                : molt_pack_inline<vertex_t>(k[0], k[1]);
    // A vertex arriving here with degree 0 owned no block and carried no tag,
    // so this is where it becomes inline.
    desc.degree = molt_inline_degree(molt_degree_of(desc) + n_new);
    return;
  }

  if (rec.kind == molt_apply_empty) {
    auto const body = leaf0[s];
    molt_set_leaf_live<vertex_t, edge_t>(pool, dst_cls, body, rec.n_fit);
    if (ov_n > 0) {
      molt_pad_ov_leaves<vertex_t, edge_t>(pool, ov_base, ov_n, rec.n_over);
      molt_pad_node<vertex_t, edge_t>(pool, wrap);
      pool.node_keys(wrap)[0]  = pool.leaf_keys(dst_cls, body)[0];
      pool.node_child(wrap)[0] = static_cast<child_t>(body);
      molt_hang_ov<vertex_t, edge_t>(pool, wrap, body, 1, ov_base, ov_n, idx_base);
      desc.locator = molt_pack_locator(wrap, 2, molt_overflow_size_class);
    } else {
      desc.locator = molt_pack_locator(body, 1, dst_cls);
    }
    // Plain assignment, so the tag is cleared by construction: this vertex now
    // owns a block and lane 1 is a locator again.
    desc.degree = n_new;
    return;
  }

  if (rec.kind == molt_apply_promote || rec.kind == molt_apply_inline_up) {
    auto const body = leaf0[s];
    // inline_up is the crossing OUT of lane 1, so the tag has to go with it.
    molt_clear_inline(desc);
    if (rec.kind == molt_apply_inline_up) {
      // The old keys come out of the locator, not out of a block: an inline
      // vertex owns none. Written before the locator is overwritten below.
      auto* dk = pool.leaf_keys(dst_cls, body);
      for (uint32_t i = 0; i < rec.pre_n; ++i) {
        dk[i] = molt_inline_key<vertex_t>(desc.locator, i);
      }
    } else {
      molt_copy_leaf<vertex_t, edge_t>(
        pool, molt_size_class(desc.locator), rec.tail, body, dst_cls);
    }
    molt_set_leaf_live<vertex_t, edge_t>(pool, dst_cls, body, rec.tail_live + rec.n_fit);
    if (pool.leaf_keys(dst_cls, body)[rec.tail_live] < pool.leaf_keys(dst_cls, body)[0] &&
        rec.n_fit > 0) {
      auto* k  = pool.leaf_keys(dst_cls, body);
      auto tmp = k[0];
      k[0]     = k[rec.tail_live];
      k[rec.tail_live] = tmp;
    }
    if (ov_n == 0) {
      desc.locator = molt_pack_locator(body, 1, dst_cls);
      molt_add_degree(desc, n_new);
      return;
    }
    molt_pad_ov_leaves<vertex_t, edge_t>(pool, ov_base, ov_n, rec.n_over);
    molt_pad_node<vertex_t, edge_t>(pool, wrap);
    pool.node_keys(wrap)[0]  = pool.leaf_keys(dst_cls, body)[0];
    pool.node_child(wrap)[0] = static_cast<child_t>(body);
    molt_hang_ov<vertex_t, edge_t>(pool, wrap, body, 1, ov_base, ov_n, idx_base);
    desc.locator = molt_pack_locator(wrap, 2, molt_overflow_size_class);
    molt_add_degree(desc, n_new);
    return;
  }

  if (rec.kind == molt_apply_h1_ov) {
    if (rec.n_fit > 0) {
      molt_h1_min_swap<vertex_t, edge_t>(
        pool, rec.tail_class, rec.tail, rec.tail_live, first_key);
    }
    molt_pad_ov_leaves<vertex_t, edge_t>(pool, ov_base, ov_n, rec.n_over);
    molt_pad_node<vertex_t, edge_t>(pool, wrap);
    pool.node_keys(wrap)[0]  = pool.leaf_keys(rec.tail_class, rec.tail)[0];
    pool.node_child(wrap)[0] = static_cast<child_t>(rec.tail);
    molt_hang_ov<vertex_t, edge_t>(pool, wrap, rec.tail, 1, ov_base, ov_n, idx_base);
    desc.locator = molt_pack_locator(wrap, 2, molt_overflow_size_class);
    molt_add_degree(desc, n_new);
    return;
  }

  // Same here for the tall kinds: the keys place wrote into pad slots are
  // already live, so there is no count to update before the repack below.

  if (rec.kind == molt_apply_repack) {
    uint32_t a = 0;
    uint32_t b = 0;
    auto const na    = rec.ov_old_keys;
    auto const nb    = rec.n_over;
    auto const total = na + nb;
    auto const slots = static_cast<uint32_t>(geometry::max_slots);
    for (uint32_t o = 0; o < total; ++o) {
      vertex_t old{};
      vertex_t neu{};
      if (a < na) {
        old = pool.leaf_keys(cls, rec.ov_old_base + stride * (a / slots))[a % slots];
      }
      if (b < nb) {
        neu = (b < rec.n_lt) ? minors[run_off[s] + b]
                             : minors[run_off[s] + rec.n_lt + rec.n_fit + (b - rec.n_lt)];
      }
      if (b >= nb || (a < na && old <= neu)) {
        pool.leaf_keys(cls, leaf0[s] + stride * (o / slots))[o % slots] = old;
        ++a;
      } else {
        pool.leaf_keys(cls, leaf0[s] + stride * (o / slots))[o % slots] = neu;
        ++b;
      }
    }
    molt_pad_ov_leaves<vertex_t, edge_t>(pool, leaf0[s], rec.n_leaves, total);
    molt_hang_ov<vertex_t, edge_t>(
      pool, molt_root(desc.locator), rec.body_base, rec.body_n, leaf0[s], rec.n_leaves, idx_base);
    molt_add_degree(desc, n_new);
    return;
  }

  molt_pad_ov_leaves<vertex_t, edge_t>(
    pool, ov_base, ov_n, rec.n_over - rec.n_ov_fit);
  auto root   = molt_root(desc.locator);
  auto height = molt_height(desc.locator);
  if (rec.n_roots > n_idx) {
    molt_pad_node<vertex_t, edge_t>(pool, wrap);
    pool.node_keys(wrap)[0]  = molt_node_min_key<vertex_t, edge_t>(pool, root, 0);
    pool.node_child(wrap)[0] = static_cast<child_t>(root);
    root                     = wrap;
    height += 1;
  }
  molt_hang_ov<vertex_t, edge_t>(
    pool, root, rec.body_base, rec.body_n, ov_base, ov_n, idx_base);
  desc.locator = molt_pack_locator(root, height, molt_overflow_size_class);
  molt_add_degree(desc, n_new);
}

__global__ static void molt_advance_bump_kernel(uint64_t* bump, uint32_t size_class, uint64_t extra)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) { bump[size_class] += extra; }
}

}  // namespace detail
}  // namespace cugraph
