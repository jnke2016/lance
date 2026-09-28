/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * WHAT EVERY PRE-CCCL BASELINE ASSUMES THRUST STILL GIVES IT FOR FREE.
 *
 * These baselines were written between 2015 and 2020, when <thrust/sort.h>
 * and friends transitively dragged in most of the rest of Thrust. CCCL 3
 * tightened that, so headers that name thrust::tuple, thrust::get or
 * thrust::make_tuple without including <thrust/tuple.h> now fail, and
 * thrust::identity was removed outright.
 *
 * Repairing it from outside rather than editing the baselines is deliberate:
 * a footprint comparison has to be against the published code, and a reviewer
 * should be able to diff each baseline against upstream and find nothing.
 * Including this header first is not a change to any of them, it only
 * restores the include set their compiler used to hand them.
 */

#pragma once

#include <ostream>

#include <thrust/functional.h>
#include <thrust/tuple.h>

namespace thrust {

// Removed in CCCL 3.0. Reinstated with the definition it had.
template <typename T = void>
struct identity {
  using argument_type = T;
  using result_type   = T;

  __host__ __device__ constexpr T const& operator()(T const& x) const { return x; }
};

}  // namespace thrust
