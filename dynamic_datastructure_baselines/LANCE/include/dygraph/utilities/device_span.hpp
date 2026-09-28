/*
 * SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <type_traits>

namespace dygraph {

/// Non-owning view over a contiguous device range.
///
/// Constructible on the host, dereferenceable on the device, trivially copyable
/// so it can be captured by value in kernels and device lambdas.
template <typename T>
class device_span {
 public:
  using value_type = T;

  constexpr device_span() noexcept = default;

  __host__ __device__ constexpr device_span(T* data, std::size_t size) noexcept
    : data_(data), size_(size)
  {
  }

  /// Implicit conversion from `device_span<T>` to `device_span<T const>`.
  template <typename U, typename = std::enable_if_t<std::is_same_v<T, U const>>>
  __host__ __device__ constexpr device_span(device_span<U> const& other) noexcept
    : data_(other.data()), size_(other.size())
  {
  }

  __host__ __device__ constexpr T* data() const noexcept { return data_; }
  __host__ __device__ constexpr std::size_t size() const noexcept { return size_; }
  __host__ __device__ constexpr bool empty() const noexcept { return size_ == 0; }

  __host__ __device__ constexpr T* begin() const noexcept { return data_; }
  __host__ __device__ constexpr T* end() const noexcept { return data_ + size_; }

  __device__ constexpr T& operator[](std::size_t i) const noexcept { return data_[i]; }

  __host__ __device__ constexpr device_span subspan(std::size_t offset,
                                                    std::size_t count) const noexcept
  {
    return device_span(data_ + offset, count);
  }

 private:
  T* data_{nullptr};
  std::size_t size_{0};
};

}  // namespace dygraph
