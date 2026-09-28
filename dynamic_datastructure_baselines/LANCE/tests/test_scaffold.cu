#include "testing.hpp"

#include <dygraph/context.hpp>
#include <dygraph/structure/graph_properties.hpp>
#include <dygraph/utilities/device_buffer.hpp>
#include <dygraph/utilities/device_span.hpp>
#include <dygraph/utilities/thrust_policy.cuh>

#include <thrust/reduce.h>
#include <thrust/sequence.h>

#include <numeric>
#include <vector>

using namespace dygraph;

DYGRAPH_TEST(context_reports_a_usable_device)
{
  context ctx;
  CHECK_TRUE(ctx.stream() != nullptr);
  CHECK_TRUE(ctx.multi_processor_count() > 0);
  CHECK_EQ(ctx.warp_size(), 32);
  CHECK_TRUE(ctx.total_global_memory() > 0);
  ctx.synchronize();
}

DYGRAPH_TEST(device_buffer_round_trips_host_data)
{
  context ctx;
  std::vector<int32_t> host{5, 3, 9, 1, 7};

  auto buf = device_buffer<int32_t>::from_host(host, ctx.stream());
  CHECK_EQ(buf.size(), host.size());

  auto back = buf.to_host();
  CHECK_TRUE(back == host);
}

DYGRAPH_TEST(device_buffer_is_move_only_and_releases)
{
  context ctx;
  device_buffer<int32_t> a(16, ctx.stream());
  auto const* raw = a.data();

  device_buffer<int32_t> b(std::move(a));
  CHECK_EQ(b.size(), std::size_t{16});
  CHECK_TRUE(b.data() == raw);
  CHECK_TRUE(a.data() == nullptr);
  CHECK_EQ(a.size(), std::size_t{0});
}

DYGRAPH_TEST(device_buffer_resize_preserves_prefix)
{
  context ctx;
  auto buf = device_buffer<int32_t>::from_host({1, 2, 3, 4}, ctx.stream());
  buf.resize(2);
  auto shrunk = buf.to_host();
  CHECK_EQ(shrunk.size(), std::size_t{2});
  CHECK_EQ(shrunk[0], 1);
  CHECK_EQ(shrunk[1], 2);
}

DYGRAPH_TEST(device_buffer_element_accessors)
{
  context ctx;
  device_buffer<int32_t> buf(4, ctx.stream());
  buf.set_element(2, 42);
  CHECK_EQ(buf.get_element(2), 42);
}

DYGRAPH_TEST(thrust_runs_on_the_context_stream)
{
  context ctx;
  device_buffer<int32_t> buf(1024, ctx.stream());

  thrust::sequence(thrust_policy(ctx), buf.begin(), buf.end(), 1);
  auto const sum =
    thrust::reduce(thrust_policy(ctx), buf.begin(), buf.end(), int64_t{0}, thrust::plus<int64_t>{});
  ctx.synchronize();

  CHECK_EQ(sum, int64_t{1024} * 1025 / 2);
}

__global__ void write_indices(device_span<int32_t> out)
{
  auto const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < out.size()) { out[i] = static_cast<int32_t>(i) * 2; }
}

DYGRAPH_TEST(device_span_is_usable_from_a_kernel)
{
  context ctx;
  device_buffer<int32_t> buf(256, ctx.stream());

  write_indices<<<(256 + 127) / 128, 128, 0, ctx.stream()>>>(buf.view());
  DYGRAPH_CHECK_CUDA(ctx.stream());

  auto host = buf.to_host();
  CHECK_EQ(host[0], 0);
  CHECK_EQ(host[255], 510);
}

DYGRAPH_TEST(error_macros_throw_on_violation)
{
  CHECK_THROWS(DYGRAPH_EXPECTS(1 == 2, "intentional"));
}

DYGRAPH_TEST(segment_layout_matches_warp_width)
{
  // The low-degree threshold is the leaf capacity: a low-segment vertex fits in
  // exactly one leaf.
  CHECK_EQ(detail::low_degree_threshold, std::size_t{32});
  CHECK_EQ(detail::segment_offsets_size, std::size_t{5});

  graph_meta_t<int32_t, int32_t> meta{};
  meta.number_of_vertices = 10;
  CHECK_TRUE(!meta.segment_offsets.has_value());
}
