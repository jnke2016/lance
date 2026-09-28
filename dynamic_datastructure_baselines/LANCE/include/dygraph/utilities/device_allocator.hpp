#pragma once

#include <dygraph/utilities/error.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>

namespace dygraph {

/// Allocator policy interface.
///
/// Requirement R13: the allocator is a policy parameter so the core carries no
/// dependency on an external memory manager. Any type providing these two
/// static members is a valid policy.
struct cuda_async_allocator {
  static void* allocate(std::size_t bytes, cudaStream_t stream)
  {
    if (bytes == 0) { return nullptr; }
    void* ptr{nullptr};
    DYGRAPH_CUDA_TRY(cudaMallocAsync(&ptr, bytes, stream));
    return ptr;
  }

  static void deallocate(void* ptr, std::size_t /*bytes*/, cudaStream_t stream) noexcept
  {
    if (ptr != nullptr) { static_cast<void>(cudaFreeAsync(ptr, stream)); }
  }
};

/// Synchronous fallback for platforms or pools where the async API is
/// unavailable.
struct cuda_allocator {
  static void* allocate(std::size_t bytes, cudaStream_t /*stream*/)
  {
    if (bytes == 0) { return nullptr; }
    void* ptr{nullptr};
    DYGRAPH_CUDA_TRY(cudaMalloc(&ptr, bytes));
    return ptr;
  }

  static void deallocate(void* ptr, std::size_t /*bytes*/, cudaStream_t /*stream*/) noexcept
  {
    if (ptr != nullptr) { static_cast<void>(cudaFree(ptr)); }
  }
};

using default_allocator = cuda_async_allocator;

}  // namespace dygraph
