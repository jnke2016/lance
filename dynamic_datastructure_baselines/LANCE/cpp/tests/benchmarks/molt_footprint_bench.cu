/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Resident bytes after build, for MOLT and for the cuGraph CSR it is measured
 * against. One of the seven binaries that answer the same question about the
 * same edge list; see footprint_report.h for the output contract.
 *
 * NO POOL ALLOCATOR BY DEFAULT, which is the one way this differs from
 * molt_bench. A pool takes a slab from the driver up front, so cudaMemGetInfo
 * afterwards reports the slab and not the structure, and the `device` column
 * would read the same for every baseline. The build is slower without it and
 * the build time is reported anyway, but this binary exists to measure bytes.
 *
 * NOTE 2026-09-28: --rmm_pool is honoured here now. It was accepted by the
 * shared parser and then ignored, so a sweep that passed it got a no-pool
 * measurement and a log line that did not say so. It turns a pool on for the
 * same reason molt_insert_bench.cu does, to separate allocator cost from
 * build cost in build_ms, and the pool is never counted as memory: with it on
 * the `device` column comes from an RMM statistics adaptor, which reports the
 * bytes the structure asked for rather than the bytes the pool holds. The
 * note records the flag, because the two settings measure `device`
 * differently and a line that does not say which is not interpretable.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/footprint_report.h"
#include "utilities/graph_source.h"

#include <cugraph/graph.hpp>
#include <cugraph/graph_functions.hpp>
#include <cugraph/molt_graph.hpp>
#include <cugraph/molt_graph_functions.hpp>

#include <raft/core/handle.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <memory>

#include <thrust/copy.h>
#include <thrust/sequence.h>

#include <chrono>
#include <cstdio>
#include <cstdio>

using vertex_t = int32_t;
using edge_t   = int32_t;

namespace {

using geometry = cugraph::molt_geometry_t<vertex_t, edge_t>;

rmm::device_uvector<vertex_t> copy_of(raft::handle_t const& handle,
                                      vertex_t const* p,
                                      size_t n)
{
  rmm::device_uvector<vertex_t> out(n, handle.get_stream());
  thrust::copy(handle.get_thrust_policy(), p, p + n, out.begin());
  return out;
}

}  // namespace

int main(int argc, char** argv)
{
  auto const args = bench::parse(argc, argv);

  auto* source = args.file ? graph_src::create_from_file(args.file, args.device, args.symmetrize)
                           : graph_src::create_rmat(
                               args.rmat_scale, args.rmat_edge_factor, args.device, args.symmetrize);
  graph_src::set_batch_gamma(source, args.batch_gamma);
  graph_src::set_stream_shape(source, graph_src::parse_stream_shape(args.stream_shape));
  auto const in    = graph_src::edges(source);
  auto const* name = graph_src::label(source);

  // NOTE 2026-09-28: the pool and the mark. Installed after the source graph
  // so that only the builds are served from it, exactly as in
  // molt_insert_bench.cu, and every `before`/`after` pair below goes through
  // mark() rather than calling device_used_bytes directly. A delta of the
  // adaptor's counter is the same quantity as a delta of cudaMemGetInfo: the
  // bytes the build left resident.
  using pool_mr_t  = rmm::mr::pool_memory_resource<rmm::mr::cuda_memory_resource>;
  using stats_mr_t = rmm::mr::statistics_resource_adaptor<pool_mr_t>;
  rmm::mr::cuda_memory_resource cuda_mr{};
  std::unique_ptr<pool_mr_t> pool_mr;
  std::unique_ptr<stats_mr_t> stats_mr;
  if (args.rmm_pool) {
    pool_mr  = std::make_unique<pool_mr_t>(&cuda_mr, size_t{1} << 30);
    stats_mr = std::make_unique<stats_mr_t>(pool_mr.get());
    rmm::mr::set_current_device_resource_ref(*stats_mr);
  }
  auto const mark = [&]() -> int64_t {
    return args.rmm_pool ? static_cast<int64_t>(stats_mr->get_bytes_counter().value)
                         : footprint::device_used_bytes();
  };

  raft::handle_t handle{};
  auto const num_edges = static_cast<size_t>(in.num_edges);

  auto const vertices = [&]() {
    rmm::device_uvector<vertex_t> v(static_cast<size_t>(in.num_vertices), handle.get_stream());
    thrust::sequence(handle.get_thrust_policy(), v.begin(), v.end(), vertex_t{0});
    return v;
  };

  auto const properties = cugraph::graph_properties_t{false, false};

  // --- cuGraph CSR, the static reference -----------------------------------
  {
    // `before` is taken with only the source edge list resident, NOT with the
    // builder's input copies resident: the copies are moved into the builder
    // and freed there, so a mark taken after them measures the structure minus
    // the input and reads negative at any real scale.
    // auto const before = footprint::device_used_bytes();
    auto const before = mark();

    auto s = copy_of(handle, in.d_srcs, num_edges);
    auto d = copy_of(handle, in.d_dsts, num_edges);
    auto v = vertices();
    handle.sync_stream();

    auto const t0 = std::chrono::steady_clock::now();
    auto [graph, ignored, renumber_map] =
      cugraph::create_graph_from_edgelist<vertex_t, edge_t, false, false>(
        handle, std::move(v), std::move(s), std::move(d), {}, properties, true /* renumber */);
    handle.sync_stream();
    auto const t1    = std::chrono::steady_clock::now();
    // auto const after = footprint::device_used_bytes();
    auto const after = mark();

    // The CSR is exactly two arrays, so `used` and `reserved` are the same
    // number and it is known in closed form; `device` also carries the
    // renumber map and whatever the builder did not free.
    auto const exact = static_cast<int64_t>(sizeof(edge_t)) * (in.num_vertices + 1) +
                       static_cast<int64_t>(sizeof(vertex_t)) * in.num_edges;

    footprint::emit({"cuGraphCSR",
                     name,
                     in.num_vertices,
                     in.num_edges,
                     std::chrono::duration<double, std::milli>(t1 - t0).count(),
                     exact,
                     exact,
                     after - before,
                     // NOTE 2026-09-28: the CSR's note carries the flag too.
                     // The reference is built in this process, so a pool
                     // changes how its `device` is measured as well.
                     // "static"});
                     args.rmm_pool ? "static; rmm_pool=1" : "static"});
  }

  // --- MOLT ----------------------------------------------------------------
  {
    // auto const before = footprint::device_used_bytes();
    auto const before = mark();

    auto s = copy_of(handle, in.d_srcs, num_edges);
    auto d = copy_of(handle, in.d_dsts, num_edges);
    auto v = vertices();
    handle.sync_stream();

    auto const t0 = std::chrono::steady_clock::now();
    // THE LAST FOUR FLAGS ARE NOT OPTIONAL HERE.
    //
    // create_molt_graph_from_edgelist defaults inline_low_degree and sector
    // to false, but the settings every other LANCE measurement in this
    // project uses are base_fixture.hpp's, which have both true. Taking the
    // defaults builds a LANCE without inlining, so a low-degree vertex gets a
    // unit allocated instead of holding its neighbours in the descriptor, and
    // the footprint comes out larger than the design's. partition and iceberg
    // are false in both places.
    auto [graph, renumber_map] =
      cugraph::create_molt_graph_from_edgelist<vertex_t, edge_t, false, false>(
        handle,
        std::move(v),
        std::move(s),
        std::move(d),
        properties,
        true /* renumber */,
        false /* do_expensive_check */,
        args.inline_low_degree,
        args.partition,
        args.iceberg,
        args.sector);
    handle.sync_stream();
    auto const t1    = std::chrono::steady_clock::now();
    // auto const after = footprint::device_used_bytes();
    auto const after = mark();

    // `used` is the units holding a key plus the descriptor array; `reserved`
    // replaces the units with the chunks they were carved from, so the gap is
    // the partly filled last chunk of each size class.
  // A log line that does not say which build flags produced it is not
  // interpretable, since inline_low_degree and sector both move the footprint.
  char molt_note[128];
  // NOTE 2026-09-28: rmm_pool added, matching molt_insert_bench.cu's note.
  // std::snprintf(molt_note, sizeof(molt_note),
  //               "dynamic; inline=%d partition=%d iceberg=%d sector=%d",
  //               int(args.inline_low_degree), int(args.partition),
  //               int(args.iceberg), int(args.sector));
  std::snprintf(molt_note, sizeof(molt_note),
                "dynamic; inline=%d partition=%d iceberg=%d sector=%d rmm_pool=%d",
                int(args.inline_low_degree), int(args.partition),
                int(args.iceberg), int(args.sector), int(args.rmm_pool));

    auto const& layout = graph.view().layout();
    int64_t units = 0, chunks = 0;
    for (uint32_t c = 0; c < cugraph::molt_num_size_classes; ++c) {
      units += static_cast<int64_t>(layout.units[c]) * geometry::unit_bytes;
      chunks += static_cast<int64_t>(layout.chunks[c]) * geometry::chunk_bytes;
    }
    auto const desc = static_cast<int64_t>(sizeof(cugraph::molt_descriptor_t)) * in.num_vertices;

    footprint::emit({"MOLT",
                     name,
                     in.num_vertices,
                     in.num_edges,
                     std::chrono::duration<double, std::milli>(t1 - t0).count(),
                     desc + units,
                     desc + chunks,
                     after - before,
                     molt_note});
  }

  graph_src::destroy(source);
  return 0;
}
