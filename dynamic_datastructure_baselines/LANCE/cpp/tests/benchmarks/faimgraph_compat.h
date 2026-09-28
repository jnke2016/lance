/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * What faimGraph needs before it will compile on CUDA 12.9.
 *
 *   <thrust/scan.h>  faimGraph.cuh calls thrust::exclusive_scan but includes
 *                    only <thrust/device_vector.h>; CCCL no longer pulls scan
 *                    in transitively.
 *   <cfloat>         Definitions.h:73 defines INVALID_FLOAT as FLT_MAX and
 *                    nothing in the project includes the header that declares
 *                    it.
 *
 * Both are missing includes, so supplying them here leaves the baseline
 * source exactly as published.
 */

#pragma once

#include <cfloat>

#include <thrust/scan.h>
