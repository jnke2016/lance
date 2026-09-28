/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "create_molt_graph_from_edgelist_impl.cuh"

namespace cugraph {

// explicit instantiations

template std::tuple<molt_graph_t<int32_t, int32_t, false, false>,
                    std::optional<rmm::device_uvector<int32_t>>>
create_molt_graph_from_edgelist<int32_t, int32_t, false, false>(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<int32_t>>&& vertices,
  rmm::device_uvector<int32_t>&& edgelist_srcs,
  rmm::device_uvector<int32_t>&& edgelist_dsts,
  graph_properties_t graph_properties,
  bool renumber,
  bool do_expensive_check,
  bool inline_low_degree,
  bool partition,
  bool iceberg,
  bool sector);

template std::tuple<molt_graph_t<int32_t, int32_t, true, false>,
                    std::optional<rmm::device_uvector<int32_t>>>
create_molt_graph_from_edgelist<int32_t, int32_t, true, false>(
  raft::handle_t const& handle,
  std::optional<rmm::device_uvector<int32_t>>&& vertices,
  rmm::device_uvector<int32_t>&& edgelist_srcs,
  rmm::device_uvector<int32_t>&& edgelist_dsts,
  graph_properties_t graph_properties,
  bool renumber,
  bool do_expensive_check,
  bool inline_low_degree,
  bool partition,
  bool iceberg,
  bool sector);

}  // namespace cugraph
