#pragma once

#include <dygraph/context.hpp>

#include <thrust/execution_policy.h>
#include <thrust/system/cuda/execution_policy.h>

namespace dygraph {

/// Stream-ordered Thrust execution policy for this context.
///
/// `par_nosync` avoids an implicit stream synchronization after each algorithm;
/// callers must therefore sequence work explicitly on `ctx.stream()`.
inline auto thrust_policy(context const& ctx) { return thrust::cuda::par_nosync.on(ctx.stream()); }

}  // namespace dygraph
