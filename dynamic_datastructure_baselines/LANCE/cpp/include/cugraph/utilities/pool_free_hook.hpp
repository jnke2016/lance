/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <functional>

// Optional hook for reporting the RMM pool's currently-free capacity (pool_size - allocated, plus
// still-growable driver-free) to memory-budgeted code paths (e.g. the triplet-by-e chunking).
//
// libcugraph cannot query the pool's free bytes itself: get_current_device_resource() is
// type-erased, the plain pool exposes neither allocated bytes nor a portable downcast, and
// cudaMemGetInfo(free) is blind to pool-internal free. So the application/test that BUILDS the
// resource stack (with a statistics_resource_adaptor) installs a query here, and library code reads
// it via query_pool_free_or(). When unset, callers fall back to their own estimate.
//
// The gtest fixture installs it for every pool run (see make_pool_tracked in base_fixture.hpp). An
// application that builds its own resource stack and does not install one gets the fallback, which
// on a pooled allocator will badly understate what is free.
namespace cugraph {
namespace detail {

inline std::function<std::size_t()>& pool_free_hook()
{
  static std::function<std::size_t()> hook{};  // unset by default
  return hook;
}

inline std::size_t query_pool_free_or(std::size_t fallback)
{
  auto& h = pool_free_hook();
  return h ? h() : fallback;
}

}  // namespace detail
}  // namespace cugraph
