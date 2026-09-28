/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * What Gunrock's dynamic graph needs before it will compile on CUDA 12.9.
 *
 * Gunrock's own build is C++11 with CMake's legacy FindCUDA, and its dynamic
 * graph branch dates from January 2021. The structure itself is fine; the
 * headers assume the include set of that era.
 */

#pragma once

#include "benchmarks/legacy_thrust.h"

#include <cfloat>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
