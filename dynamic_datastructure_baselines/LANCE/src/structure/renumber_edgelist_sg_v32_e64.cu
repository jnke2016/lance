/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "renumber_edgelist_impl.cuh"

namespace cugraph {

template renumber_result_t<int32_t, int64_t> renumber_edgelist<int32_t, int64_t>(
  context const& ctx,
  std::optional<device_span<int32_t const>> vertices,
  device_buffer<int32_t>& majors,
  device_buffer<int32_t>& minors);

}  // namespace cugraph
