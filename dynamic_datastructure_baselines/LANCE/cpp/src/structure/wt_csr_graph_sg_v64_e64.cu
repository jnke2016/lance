/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "structure/wt_csr_graph_impl.cuh"

namespace cugraph {

// SG instantiation

template class wt_csr_graph_t<int64_t, int64_t, true, false>;
template class wt_csr_graph_t<int64_t, int64_t, false, false>;

}  // namespace cugraph
