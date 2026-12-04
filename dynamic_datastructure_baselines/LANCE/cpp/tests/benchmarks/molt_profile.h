/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * WHERE LANCE'S BYTES GO, ONE LINE PER INSERTION.
 *
 * The STREAM line says how many bytes an insertion added. It does not say
 * what they were spent on, and under the streaming protocol that is the
 * question: the same edges delivered in ten windows instead of one cost
 * LANCE several times the memory, and nothing in the report explains why.
 *
 * This reads the structure directly rather than inferring from cudaMemGetInfo:
 *
 *   pool bump, per size class   the committed 32 B units, which is the byte
 *                               breakdown between the three leaf classes
 *   height histogram            how many levels each vertex carries, so both
 *                               the max and the shape of the population
 *   escalations                 vertices whose height grew in THIS window.
 *                               LANCE's analogue of a Hornet reallocation or
 *                               a cuStinger realloc, and the first suspect
 *                               for the per-window slowdown
 *   growth rows                 rows allocated for vertices past one level
 *   overflow words              the tag directory, when armed
 *   fill                        live keys against the slots committed for
 *                               them, which separates structural overhead
 *                               from unfilled payload
 *
 * Everything here is gated on a RUNTIME flag, --profile, off by default. It
 * runs outside the timed region and reads state the graph already maintains,
 * so an unprofiled run is untouched: no kernel of this file is launched and
 * no line is printed.
 */

#ifndef IPDPS_MOLT_PROFILE_H
#define IPDPS_MOLT_PROFILE_H

#include <cugraph/molt_graph.hpp>

#include <raft/core/handle.hpp>
#include <rmm/device_uvector.hpp>

#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/transform_reduce.h>

#include <cstdint>
#include <cstdio>
#include <vector>

namespace molt_profile {

inline constexpr int max_height = 32;

/**
 * @brief The number of levels a vertex actually carries.
 *
 * The locator's height field is overloaded three ways and the raw bits are not
 * a level count:
 *   - Inline vertices keep keys in lane 1, not a locator, so the height bits
 *     are payload. They own no block and no level; reported as v_inline.
 *   - Unpartitioned vertices store a literal level count (1 = single leaf,
 *     up to molt_max_inline_levels for a chain).
 *   - Partitioned vertices store a REVERSED sentinel in heights 21..31:
 *     molt_partition_levels(h) = 32 - h levels (h=31 -> 1 level, h=21 -> the
 *     "elsewhere" code, 11+). Reading the raw height here is what produced the
 *     spurious h25..h31 spike.
 *
 * Returns -1 for inline vertices (so they fall out of the level histogram) and
 * the decoded level count otherwise (0 for an empty vertex).
 */
__device__ inline int molt_profile_levels(cugraph::molt_descriptor_t const& dd)
{
  using desc_t = cugraph::molt_descriptor_t;
  if ((dd.degree & desc_t::inline_bit) != 0) return -1;  // inline: no block, no level
  auto const h =
    static_cast<uint32_t>((dd.locator >> desc_t::height_shift) & desc_t::height_mask);
  if (cugraph::molt_is_partitioned(h)) {
    return static_cast<int>(cugraph::molt_partition_levels(h));
  }
  return static_cast<int>(h);
}

struct Snapshot {
  // pool, in 32 B units, one entry per size class
  std::vector<uint64_t> units;
  uint64_t leaf_bytes{0};      // units * class_bytes, summed
  uint64_t growth_row_bytes{0};
  uint64_t overflow_bytes{0};
  uint64_t descriptor_bytes{0};

  std::vector<int64_t> height_hist;  // vertices at each height
  uint32_t max_h{0};
  double mean_h{0.0};
  int64_t vertices_with_levels{0};   // height > 1, so they own a growth row
  int64_t vertices_inline{0};
  int64_t vertices_empty{0};

  int64_t escalations{0};            // height grew during the last window
  int64_t escalations_from_inline{0};// ...of those, left the inline form
  int64_t rows_beyond_first{0};      // vertices needing a continuation row
  int64_t live_edges{0};
  uint64_t committed_slots{0};
};

/**
 * @brief Read the structure. `prev_height` carries per-vertex height across
 *        calls so escalations can be counted; pass an empty vector the first
 *        time and keep handing back the same one.
 */
template <typename graph_t>
Snapshot take(raft::handle_t const& handle,
              graph_t const& graph,
              rmm::device_uvector<uint8_t>& prev_height,
              rmm::device_uvector<uint8_t>& prev_inline)
{
  using geometry = typename graph_t::geometry_type;
  using desc_t   = cugraph::molt_descriptor_t;

  Snapshot s;
  auto policy = handle.get_thrust_policy();

  auto const& desc = graph.descriptors();
  auto const n     = desc.size();
  auto const* d    = desc.data();

  // --- pool, per size class -------------------------------------------------
  auto bump = const_cast<graph_t&>(graph).pool().bump();
  s.units.assign(bump.size(), 0);
  raft::update_host(s.units.data(), bump.data(), bump.size(), handle.get_stream());
  handle.sync_stream();
  for (size_t c = 0; c < s.units.size(); ++c) {
    s.leaf_bytes += s.units[c] * static_cast<uint64_t>(geometry::class_bytes(c));
    s.committed_slots += s.units[c] * static_cast<uint64_t>(geometry::class_slots(c)) /
                         static_cast<uint64_t>(geometry::class_units(c));
  }

  s.growth_row_bytes =
    const_cast<graph_t&>(graph).growth_rows().size() * sizeof(cugraph::molt_level_t);
  s.overflow_bytes =
    const_cast<graph_t&>(graph).overflow_words().size() * sizeof(cugraph::molt_overflow_word_t);
  s.descriptor_bytes = n * sizeof(desc_t);
  s.live_edges       = static_cast<int64_t>(graph.number_of_edges());

  // --- level histogram ------------------------------------------------------
  // Bucketed by the DECODED level count (molt_profile_levels), not the raw
  // height field, which is overloaded (see molt_profile_levels). Inline
  // vertices return -1 and fall out; they are reported as v_inline instead.
  // One pass per bucket is n*32 reads, which at scale 26 is cheap beside the
  // insertion itself and keeps this free of a custom kernel.
  s.height_hist.assign(max_height, 0);
  for (int lv = 0; lv < max_height; ++lv) {
    s.height_hist[lv] = thrust::count_if(
      policy,
      thrust::make_counting_iterator<size_t>(0),
      thrust::make_counting_iterator<size_t>(n),
      [d, lv] __device__(size_t i) { return molt_profile_levels(d[i]) == lv; });
  }
  int64_t total = 0, weighted = 0;
  for (int lv = 0; lv < max_height; ++lv) {
    if (s.height_hist[lv]) { s.max_h = static_cast<uint32_t>(lv); }
    total += s.height_hist[lv];
    weighted += s.height_hist[lv] * lv;
    if (lv > 1) s.vertices_with_levels += s.height_hist[lv];
    if (lv > static_cast<int>(cugraph::molt_row_levels)) s.rows_beyond_first += s.height_hist[lv];
  }
  s.mean_h        = total ? static_cast<double>(weighted) / static_cast<double>(total) : 0.0;
  s.vertices_empty = s.height_hist[0];

  s.vertices_inline = thrust::count_if(
    policy,
    thrust::make_counting_iterator<size_t>(0),
    thrust::make_counting_iterator<size_t>(n),
    [d] __device__(size_t i) { return (d[i].degree & desc_t::inline_bit) != 0; });

  // --- escalations since the previous call ----------------------------------
  if (prev_height.size() == n) {
    auto const* p  = prev_height.data();
    auto const* pi = prev_inline.data();
    s.escalations = thrust::count_if(
      policy,
      thrust::make_counting_iterator<size_t>(0),
      thrust::make_counting_iterator<size_t>(n),
      [d, p] __device__(size_t i) {
        // Compare DECODED level counts; the raw height field is overloaded and
        // decreases as a partitioned vertex grows (see molt_profile_levels).
        int const lv = molt_profile_levels(d[i]);
        return (lv < 0 ? 0 : lv) > static_cast<int>(p[i]);
      });
    // Of those, the ones that were inline before and are not now: the
    // inline-to-leaf promotion, which is a different cost from a leaf
    // gaining another level.
    s.escalations_from_inline = thrust::count_if(
      policy,
      thrust::make_counting_iterator<size_t>(0),
      thrust::make_counting_iterator<size_t>(n),
      [d, pi] __device__(size_t i) {
        auto const now_inline = (d[i].degree & desc_t::inline_bit) != 0;
        return pi[i] != 0 && !now_inline;
      });
  } else {
    prev_height.resize(n, handle.get_stream());
    prev_inline.resize(n, handle.get_stream());
    s.escalations             = -1;  // first call, no baseline
    s.escalations_from_inline = -1;
  }
  {
    auto* p  = prev_height.data();
    auto* pi = prev_inline.data();
    thrust::for_each(policy,
                     thrust::make_counting_iterator<size_t>(0),
                     thrust::make_counting_iterator<size_t>(n),
                     [d, p, pi] __device__(size_t i) {
                       int const lv = molt_profile_levels(d[i]);
                       p[i]  = static_cast<uint8_t>(lv < 0 ? 0 : lv);
                       pi[i] = (d[i].degree & desc_t::inline_bit) != 0 ? 1u : 0u;
                     });
  }
  handle.sync_stream();
  return s;
}

/// One line, printed only when --profile is on.
inline void emit(char const* graph_label, double pct, int w, Snapshot const& s)
{
  auto const total = s.leaf_bytes + s.growth_row_bytes + s.overflow_bytes + s.descriptor_bytes;
  std::printf("PROFILE graph=\"%s\" pct=%.3f w=%d live_E=%lld "
              "leaf_MiB=%.2f growth_MiB=%.2f overflow_MiB=%.2f desc_MiB=%.2f total_MiB=%.2f "
              "escalations=%lld esc_from_inline=%lld rows_beyond_first=%lld "
              "max_height=%u mean_height=%.3f "
              "v_empty=%lld v_levels=%lld v_inline=%lld "
              "slots=%llu fill=%.4f B_per_edge=%.3f",
              graph_label, pct, w,
              static_cast<long long>(s.live_edges),
              s.leaf_bytes / 1048576.0,
              s.growth_row_bytes / 1048576.0,
              s.overflow_bytes / 1048576.0,
              s.descriptor_bytes / 1048576.0,
              total / 1048576.0,
              static_cast<long long>(s.escalations),
              static_cast<long long>(s.escalations_from_inline),
              static_cast<long long>(s.rows_beyond_first),
              s.max_h,
              s.mean_h,
              static_cast<long long>(s.vertices_empty),
              static_cast<long long>(s.vertices_with_levels),
              static_cast<long long>(s.vertices_inline),
              static_cast<unsigned long long>(s.committed_slots),
              s.committed_slots ? static_cast<double>(s.live_edges) /
                                    static_cast<double>(s.committed_slots) : 0.0,
              s.live_edges ? static_cast<double>(total) / static_cast<double>(s.live_edges) : 0.0);
  // the per-class split, however many classes the geometry has
  for (size_t c = 0; c < s.units.size(); ++c) {
    std::printf(" units_c%zu=%llu", c, static_cast<unsigned long long>(s.units[c]));
  }
  // and the level histogram itself, which is the point of computing it
  // (lv<N> = decoded level count, not the raw overloaded height field)
  for (int lv = 0; lv < max_height; ++lv) {
    if (s.height_hist[lv]) {
      std::printf(" lv%d=%lld", lv, static_cast<long long>(s.height_hist[lv]));
    }
  }
  std::printf("\n");
  std::fflush(stdout);
}

}  // namespace molt_profile

#endif  // IPDPS_MOLT_PROFILE_H
