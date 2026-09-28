/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The command line every baseline's benchmark accepts, so that one sweep
 * script drives all of them without a per-baseline special case.
 *
 * Hand-rolled rather than cxxopts because the baselines are built with their
 * own toolchains (cuStinger at C++11, faimGraph with its own include order)
 * and the only thing they can be relied on to have is <cstdlib>.
 *
 *   --rmat_scale N        R-MAT with 2^N vertices          (default 22)
 *   --rmat_edge_factor N  edges per vertex                 (default 16)
 *   --file PATH           read a real-world graph instead; repeatable is not
 *                         supported, the sweep script loops
 *   --device N            CUDA device ordinal              (default 0)
 *   --symmetrize          add the reverse of every edge before deduplicating
 *   --rmm_pool            LANCE only: run behind an RMM pool. Memory is then
 *                         taken from RMM's own accounting rather than from
 *                         cudaMemGetInfo, which would report the pool.
 *   --stream_windows N    stream the batch as N time-windowed batches into
 *                         the same structure instead of inserting it once
 *   --stream_hot X        timestamp skew, 0 for near-equal windows, higher
 *                         for hot and quiet periods (default 0)
 *   --profile             LANCE only: print a PROFILE line beside every
 *                         measurement saying where its bytes went
 */

#ifndef IPDPS_BENCH_ARGS_H
#define IPDPS_BENCH_ARGS_H

#include <cstdlib>
#include <cstring>

namespace bench {

struct Args {
  int rmat_scale{22};
  int rmat_edge_factor{16};
  char const* file{nullptr};
  int device{0};
  bool symmetrize{false};
  // Insertion benchmarks only: batch size as a percentage of the base edge
  // count. The structure is built from the whole base first, then one batch
  // of this size is inserted.
  double pct{1.0};

  // LANCE build flags. create_molt_graph_from_edgelist defaults
  // inline_low_degree and sector to false, but every LANCE measurement in
  // this project uses them on, matching base_fixture.hpp. They default to on
  // here for the same reason, and are settable so that the runner states the
  // configuration instead of the benchmark source implying it.
  bool inline_low_degree{true};
  bool partition{false};
  bool iceberg{false};
  bool sector{true};

  // Put an RMM pool under LANCE. Off by default: without a pool,
  // cudaMemGetInfo measures the structure, which is what the memory columns
  // report. With a pool it would measure the pool instead, so a benchmark
  // that sets this must take its memory from RMM's statistics adaptor.
  // Present so the timing can be measured with allocator cost removed.
  bool rmm_pool{false};

  // Streaming mode. At 0 the benchmark inserts the batch in one call, which
  // is the one-shot protocol. Above 0 it cuts the batch into that many
  // time windows and inserts them one after another into the same
  // structure, which is what exercises repeated growth: reserved space
  // running out, blocks being reallocated and copied, over and over. See
  // graph_source.h for the window model.
  int stream_windows{0};
  double stream_hot{0.0};

  // Structural profiling, off by default. When on, the LANCE benchmark reads
  // its pool, descriptors and growth rows after every insertion and prints a
  // PROFILE line: units per size class, height histogram, escalations, fill.
  // It runs outside the timed region, but it is a runtime flag rather than a
  // compile-time one so the same binary produces both, and off means no
  // kernel of molt_profile.h is ever launched.
  bool profile{false};
};

inline Args parse(int argc, char** argv)
{
  Args a{};
  for (int i = 1; i < argc; ++i) {
    auto const eq = [&](char const* k) { return std::strcmp(argv[i], k) == 0; };
    auto const val = [&]() -> char const* { return (i + 1 < argc) ? argv[++i] : ""; };
    if (eq("--rmat_scale")) {
      a.rmat_scale = std::atoi(val());
    } else if (eq("--rmat_edge_factor")) {
      a.rmat_edge_factor = std::atoi(val());
    } else if (eq("--file")) {
      a.file = val();
    } else if (eq("--device")) {
      a.device = std::atoi(val());
    } else if (eq("--symmetrize")) {
      a.symmetrize = true;
    } else if (eq("--pct")) {
      a.pct = std::atof(val());
    } else if (eq("--inline_low_degree")) {
      a.inline_low_degree = std::atoi(val()) != 0;
    } else if (eq("--partition")) {
      a.partition = std::atoi(val()) != 0;
    } else if (eq("--iceberg")) {
      a.iceberg = std::atoi(val()) != 0;
    } else if (eq("--sector")) {
      a.sector = std::atoi(val()) != 0;
    } else if (eq("--rmm_pool")) {
      a.rmm_pool = true;
    } else if (eq("--stream_windows")) {
      a.stream_windows = std::atoi(val());
    } else if (eq("--stream_hot")) {
      a.stream_hot = std::atof(val());
    } else if (eq("--profile")) {
      a.profile = true;
    }
  }
  return a;
}

}  // namespace bench

#endif  // IPDPS_BENCH_ARGS_H
