#pragma once

#include <dygraph/utilities/error.hpp>

#include <cuda_runtime_api.h>

namespace dygraph {

/// Execution context: the stream and device properties every entry point needs.
///
/// Intentionally far smaller than a general-purpose resource handle — it owns a
/// stream and caches device properties, nothing else. Algorithms take it by
/// const reference as their first argument.
class context {
 public:
  /// Constructs a context owning a newly created non-blocking stream.
  context()
  {
    DYGRAPH_CUDA_TRY(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    owns_stream_ = true;
    init_device_properties();
  }

  /// Constructs a context over a caller-owned stream.
  explicit context(cudaStream_t stream) : stream_(stream), owns_stream_(false)
  {
    init_device_properties();
  }

  context(context const&)            = delete;
  context& operator=(context const&) = delete;

  ~context()
  {
    if (owns_stream_ && stream_ != nullptr) { static_cast<void>(cudaStreamDestroy(stream_)); }
  }

  cudaStream_t stream() const { return stream_; }
  int device() const { return device_; }
  cudaDeviceProp const& device_properties() const { return props_; }

  int multi_processor_count() const { return props_.multiProcessorCount; }
  std::size_t total_global_memory() const { return props_.totalGlobalMem; }
  int warp_size() const { return props_.warpSize; }

  void synchronize() const { DYGRAPH_CUDA_TRY(cudaStreamSynchronize(stream_)); }

 private:
  void init_device_properties()
  {
    DYGRAPH_CUDA_TRY(cudaGetDevice(&device_));
    DYGRAPH_CUDA_TRY(cudaGetDeviceProperties(&props_, device_));
  }

  cudaStream_t stream_{nullptr};
  bool owns_stream_{false};
  int device_{0};
  cudaDeviceProp props_{};
};

}  // namespace dygraph
