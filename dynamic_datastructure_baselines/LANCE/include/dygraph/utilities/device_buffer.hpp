/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dygraph/utilities/device_span.hpp>
#include <dygraph/utilities/error.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <utility>
#include <vector>

namespace dygraph {

/// Allocation policy (R13): the allocator is a policy parameter, so the core
/// carries no dependency on an external memory manager.
struct cuda_async_allocator {
  static void* allocate(std::size_t bytes, cudaStream_t stream)
  {
    if (bytes == 0) { return nullptr; }
    void* ptr{nullptr};
    DYGRAPH_CUDA_TRY(cudaMallocAsync(&ptr, bytes, stream));
    return ptr;
  }

  static void deallocate(void* ptr, cudaStream_t stream) noexcept
  {
    if (ptr != nullptr) { static_cast<void>(cudaFreeAsync(ptr, stream)); }
  }
};

/// Owning, move-only, stream-ordered device array of trivially copyable `T`.
///
/// Move-only on purpose: containers take ownership of storage by move, so an
/// accidental deep copy of an edge array cannot happen silently.
template <typename T, typename Allocator = cuda_async_allocator>
class device_buffer {
 public:
  using value_type = T;

  device_buffer() = default;

  device_buffer(std::size_t size, cudaStream_t stream) : size_(size), stream_(stream)
  {
    data_ = static_cast<T*>(Allocator::allocate(size * sizeof(T), stream));
  }

  device_buffer(device_buffer const&)            = delete;
  device_buffer& operator=(device_buffer const&) = delete;

  device_buffer(device_buffer&& other) noexcept
    : data_(other.data_), size_(other.size_), stream_(other.stream_)
  {
    other.data_ = nullptr;
    other.size_ = 0;
  }

  device_buffer& operator=(device_buffer&& other) noexcept
  {
    if (this != &other) {
      release();
      data_       = other.data_;
      size_       = other.size_;
      stream_     = other.stream_;
      other.data_ = nullptr;
      other.size_ = 0;
    }
    return *this;
  }

  ~device_buffer() { release(); }

  T* data() noexcept { return data_; }
  T const* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
  cudaStream_t stream() const noexcept { return stream_; }

  T* begin() noexcept { return data_; }
  T* end() noexcept { return data_ + size_; }
  T const* begin() const noexcept { return data_; }
  T const* end() const noexcept { return data_ + size_; }

  device_span<T> view() noexcept { return device_span<T>(data_, size_); }
  device_span<T const> view() const noexcept { return device_span<T const>(data_, size_); }

  /// Reallocates, preserving `min(size_, new_size)` leading elements.
  void resize(std::size_t new_size)
  {
    if (new_size == size_) { return; }
    T* new_data = static_cast<T*>(Allocator::allocate(new_size * sizeof(T), stream_));
    auto const keep = (new_size < size_ ? new_size : size_) * sizeof(T);
    if (keep > 0) {
      DYGRAPH_CUDA_TRY(cudaMemcpyAsync(new_data, data_, keep, cudaMemcpyDeviceToDevice, stream_));
    }
    release();
    data_ = new_data;
    size_ = new_size;
  }

  void clear() { release(); }

  std::vector<T> to_host() const
  {
    std::vector<T> host(size_);
    if (size_ > 0) {
      DYGRAPH_CUDA_TRY(
        cudaMemcpyAsync(host.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost, stream_));
      DYGRAPH_CUDA_TRY(cudaStreamSynchronize(stream_));
    }
    return host;
  }

  static device_buffer from_host(std::vector<T> const& host, cudaStream_t stream)
  {
    device_buffer buf(host.size(), stream);
    if (!host.empty()) {
      DYGRAPH_CUDA_TRY(cudaMemcpyAsync(
        buf.data(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
      DYGRAPH_CUDA_TRY(cudaStreamSynchronize(stream));
    }
    return buf;
  }

  T get_element(std::size_t i) const
  {
    T value{};
    DYGRAPH_CUDA_TRY(cudaMemcpyAsync(&value, data_ + i, sizeof(T), cudaMemcpyDeviceToHost, stream_));
    DYGRAPH_CUDA_TRY(cudaStreamSynchronize(stream_));
    return value;
  }

  void set_element(std::size_t i, T value)
  {
    DYGRAPH_CUDA_TRY(cudaMemcpyAsync(data_ + i, &value, sizeof(T), cudaMemcpyHostToDevice, stream_));
    DYGRAPH_CUDA_TRY(cudaStreamSynchronize(stream_));
  }

 private:
  void release() noexcept
  {
    Allocator::deallocate(data_, stream_);
    data_ = nullptr;
    size_ = 0;
  }

  T* data_{nullptr};
  std::size_t size_{0};
  cudaStream_t stream_{nullptr};
};

}  // namespace dygraph
