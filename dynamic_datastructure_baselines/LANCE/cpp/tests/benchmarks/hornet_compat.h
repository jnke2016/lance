/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * What Hornet needs beyond legacy_thrust.h, which covers the parts every
 * baseline of its generation needs.
 *
 *   thrust::host_vector  named by SoAPtr.i.cuh without being included.
 *   CUB_WRAPPER          xlib guards its CubRunLengthEncode / CubExclusiveSum
 *                        / CubInclusiveMax declarations behind it
 *                        (CubWrapper.cuh:45-411) and BatchUpdate declares
 *                        members of those types unconditionally, so without
 *                        the define the class does not parse. It is set in
 *                        CMake and costs nothing: CubWrapper.cuh includes no
 *                        CUB header of its own, and the definitions live in a
 *                        .cu this benchmark never links because it never
 *                        instantiates a batch update.
 */

#pragma once

#include "benchmarks/legacy_thrust.h"

#include <thrust/host_vector.h>
