/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime_api.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace dygraph {

/// Thrown when an API precondition or internal invariant is violated.
struct logic_error : public std::logic_error {
  explicit logic_error(std::string const& what) : std::logic_error(what) {}
};

/// Thrown when a CUDA runtime call fails.
struct cuda_error : public std::runtime_error {
  explicit cuda_error(std::string const& what) : std::runtime_error(what) {}
};

namespace detail {

[[noreturn]] inline void throw_logic_error(char const* file, int line, std::string const& msg)
{
  std::ostringstream oss;
  oss << file << ':' << line << ": " << msg;
  throw logic_error(oss.str());
}

[[noreturn]] inline void throw_cuda_error(char const* file, int line, cudaError_t status)
{
  std::ostringstream oss;
  oss << file << ':' << line << ": CUDA error " << cudaGetErrorName(status) << ": "
      << cudaGetErrorString(status);
  throw cuda_error(oss.str());
}

}  // namespace detail
}  // namespace dygraph

#define DYGRAPH_EXPECTS(cond, msg)                                                      \
  do {                                                                                  \
    if (!(cond)) { ::dygraph::detail::throw_logic_error(__FILE__, __LINE__, (msg)); }   \
  } while (0)

#define DYGRAPH_FAIL(msg) ::dygraph::detail::throw_logic_error(__FILE__, __LINE__, (msg))

#define DYGRAPH_CUDA_TRY(call)                                                  \
  do {                                                                          \
    cudaError_t const _dygraph_status = (call);                                 \
    if (_dygraph_status != cudaSuccess) {                                       \
      ::dygraph::detail::throw_cuda_error(__FILE__, __LINE__, _dygraph_status); \
    }                                                                           \
  } while (0)

/// Synchronizes, then surfaces any error from previously launched kernels.
#define DYGRAPH_CHECK_CUDA(stream)                   \
  do {                                               \
    DYGRAPH_CUDA_TRY(cudaStreamSynchronize(stream)); \
    DYGRAPH_CUDA_TRY(cudaGetLastError());            \
  } while (0)
