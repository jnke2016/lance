/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime_api.h>

// GPU memory tracker: prints used/free/total GiB at the call site.
// Gated by KTRUSS_MEM_TRACK=1. Synchronizes the device before querying.
// Usage: cugraph::detail::mem_track("label");
//        cugraph::detail::mem_track("label", rank);

// Runtime gate for internal triplet-primitive debug + timing prints
// ([CHUNK], [PRIM], [init], [trip_int], [tile_sort], [STAGE], ...). Off by default so production
// runs emit no diagnostic noise and skip the extra stream syncs those timers would force.
// Authoritative benchmark timing lives at the edge_triangle_count API
// ([edge_tri_count][TOTAL_COUNT] / [edge_tri_count] per-edge), not inside nbr_intersection.
// Enable internal diagnostics with:  TRIPLET_DEBUG=1
// Optional finer stages (requires TRIPLET_DEBUG=1):  TRIPLET_STAGE_TIMERS=1
//
// Variant A vs B materialize-path dumps (all-edges vs edge-list overload): TRIPLET_AB_DEBUG=1
// Optional call-site tag set by the test around each overload: TRIPLET_AB_TAG=A|B
//
// Read fresh each call (not cached in a static) so a test that toggles the env var in-process sees
// the change; the call sites are per-partition / per-iteration (never per-edge), so getenv cost is
// negligible.
namespace cugraph {
namespace detail {

inline bool triplet_debug_enabled()
{
  char const* e = std::getenv("TRIPLET_DEBUG");
  return e != nullptr && e[0] != '\0' && e[0] != '0';
}

inline bool triplet_ab_debug_enabled()
{
  char const* e = std::getenv("TRIPLET_AB_DEBUG");
  return e != nullptr && e[0] != '\0' && e[0] != '0';
}

inline char const* triplet_ab_tag()
{
  char const* e = std::getenv("TRIPLET_AB_TAG");
  return (e != nullptr && e[0] != '\0') ? e : "?";
}

// Verbose per-stage dump of the shared second-neighbor gather (unique_majors build, minor_comm
// all-gather, groupby/shuffle, map build) plus a per-pair map.find(v1) coverage vs map-build
// self-check. Used to pinpoint the 8-GPU map-miss (negative min_deg). Enable with TRIPLET_GATHER_DEBUG=1.
inline bool triplet_gather_debug_enabled()
{
  char const* e = std::getenv("TRIPLET_GATHER_DEBUG");
  return e != nullptr && e[0] != '\0' && e[0] != '0';
}

inline bool mem_track_enabled()
{
  char const* e = std::getenv("KTRUSS_MEM_TRACK");
  return e != nullptr && e[0] != '\0' && e[0] != '0';
}

inline void mem_track(const char* label, int rank = -1)
{
  if (!mem_track_enabled()) return;
  cudaDeviceSynchronize();
  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  double free_g  = free_b / (1024.0 * 1024.0 * 1024.0);
  double total_g = total_b / (1024.0 * 1024.0 * 1024.0);
  double used_g  = total_g - free_g;
  if (rank >= 0)
    fprintf(stderr, "[MEM r%d] %-55s used=%6.2f free=%6.2f total=%6.2f GiB\n",
            rank, label, used_g, free_g, total_g);
  else
    fprintf(stderr, "[MEM] %-55s used=%6.2f free=%6.2f total=%6.2f GiB\n",
            label, used_g, free_g, total_g);
  fflush(stderr);
}

}  // namespace detail
}  // namespace cugraph
