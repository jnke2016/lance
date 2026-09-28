/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "molt_insert_impl.cuh"

namespace cugraph {

template int64_t molt_insert_edges<int64_t, int64_t, false, false>(
  raft::handle_t const& handle,
  molt_graph_t<int64_t, int64_t, false, false>& graph,
  raft::device_span<int64_t const> srcs,
  raft::device_span<int64_t const> dsts,
  bool do_expensive_check,
  bool unique_pairs,
  bool skip_present);

template int64_t molt_insert_edges<int64_t, int64_t, true, false>(
  raft::handle_t const& handle,
  molt_graph_t<int64_t, int64_t, true, false>& graph,
  raft::device_span<int64_t const> srcs,
  raft::device_span<int64_t const> dsts,
  bool do_expensive_check,
  bool unique_pairs,
  bool skip_present);

}  // namespace cugraph
