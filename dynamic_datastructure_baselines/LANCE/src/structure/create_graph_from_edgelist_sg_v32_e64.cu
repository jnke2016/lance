/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "create_graph_from_edgelist_impl.cuh"

namespace cugraph {

template std::tuple<graph_t<int32_t, int64_t, false, false, csr_storage_tag>,
                    std::optional<device_buffer<int32_t>>>
create_graph_from_edgelist<int32_t, int64_t, false, false, csr_storage_tag>(
  context const&,
  std::optional<device_buffer<int32_t>>&&,
  device_buffer<int32_t>&&,
  device_buffer<int32_t>&&,
  graph_properties_t,
  bool,
  bool);

template std::tuple<graph_t<int32_t, int64_t, true, false, csr_storage_tag>,
                    std::optional<device_buffer<int32_t>>>
create_graph_from_edgelist<int32_t, int64_t, true, false, csr_storage_tag>(
  context const&,
  std::optional<device_buffer<int32_t>>&&,
  device_buffer<int32_t>&&,
  device_buffer<int32_t>&&,
  graph_properties_t,
  bool,
  bool);

}  // namespace cugraph
