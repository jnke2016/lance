/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Phase timing for the apply clock. Its own header because both the shared
 * insert driver and the partitioned write path report into it, and the driver
 * includes the partitioned path rather than the other way round.
 */
#pragma once

#include <raft/core/handle.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace cugraph {
namespace detail {

// MOLT_INSERT_TRACE=1 prints where the apply clock goes. Debug scaffolding: each
// mark syncs the stream, so the phases it reports are not free.
struct molt_insert_trace_t {
  bool on{};
  std::chrono::steady_clock::time_point last{};

  explicit molt_insert_trace_t() : on(std::getenv("MOLT_INSERT_TRACE") != nullptr) {}

  void start(raft::handle_t const& handle)
  {
    if (!on) { return; }
    handle.sync_stream();
    last = std::chrono::steady_clock::now();
  }

  void mark(raft::handle_t const& handle, char const* what)
  {
    if (!on) { return; }
    handle.sync_stream();
    auto const now = std::chrono::steady_clock::now();
    std::fprintf(stderr,
                 "      [molt] %-14s %8.2f ms\n",
                 what,
                 std::chrono::duration<double, std::milli>(now - last).count());
    last = now;
  }
};

}  // namespace detail
}  // namespace cugraph
