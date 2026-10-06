/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Neighborhood scan through an insertion pipeline, for LPMA. See
 * scan_report.h for the protocol and the output contract.
 *
 * Same shape as GPMA: no index to rebuild, so `index_ms` is 0, and the
 * enumeration reads the whole level-structured capacity and keeps the live
 * slots. LPMA holds its levels as separate arrays, so the scan walks the
 * level pointers rather than one flat run.
 *
 * NOTE/LIMITATION 2026-10-05: LPMA's fixed rebalance scratch
 * (MAX_UPDATE_WIDTH in rpma.cuh) is too small on soc-twitter-2010 at 1% I2
 * and 10% I1. update_rpma prints "MAX UPDATE WIDTH AT LEAST ..." and skips the
 * rebalance, so those inserts are lost and scanned_E falls short of expect_E
 * by up to about 1,300 edges: ok=0 is LPMA's, not this harness's.
 */

#include "benchmarks/bench_args.h"
#include "benchmarks/scan_report.h"
#include "benchmarks/scan_sample.h"
#include "benchmarks/scan_stages.h"
#include "benchmarks/scan_verify.h"
#include "utilities/graph_source.h"

#include "benchmarks/legacy_thrust.h"  // must precede rpma.cuh

#include <rpma.cuh>

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>

#include <chrono>
#include <cstdint>

namespace {

__global__ void pack_kernel(int32_t const* srcs,
                            int32_t const* dsts,
                            KEY_TYPE* keys,
                            int64_t n)
{
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    keys[i] = (static_cast<KEY_TYPE>(srcs[i]) << SRC_SHIFT) |
              (static_cast<KEY_TYPE>(dsts[i]) << DST_SHIFT);
  }
}

DEV_VEC_KEY packed(int32_t const* s, int32_t const* d, int64_t n)
{
  DEV_VEC_KEY keys(static_cast<size_t>(n));
  pack_kernel<<<1024, 256>>>(s, d, thrust::raw_pointer_cast(keys.data()), n);
  cudaDeviceSynchronize();
  return keys;
}

// A REAL NEIGHBOUR IS NEITHER SENTINEL. get_nbrlist_kernel writes every slot
// of the list it was given: NBR_END where a source's run ends, which is also
// what a row wall decodes to, and SIZE_NONE where the slot fell outside the
// queried time range. Counting only against NBR_END reported the whole list
// as edges, about twice the real count and constant across windows.
struct is_neighbour {
  __device__ bool operator()(SIZE_TYPE k) const { return k != NBR_END && k != SIZE_NONE; }
};

// LPMA's output is one flat list with a per-source layout given by nbrlist
// offsets, so a key's owner is the source whose range contains it. The
// destination is the key itself; entries that are NBR_END or SIZE_NONE are
// separators and misses rather than edges, and are packed to a value the
// input can never produce so the multiset compare rejects them if they leak.
struct pack_owned_or_drop {
  SIZE_TYPE const* srcs;
  __device__ uint64_t operator()(thrust::tuple<SIZE_TYPE, SIZE_TYPE> t) const
  {
    auto const slot = thrust::get<0>(t);
    auto const nbr  = thrust::get<1>(t);
    auto const src  = srcs[slot == 0 ? 0 : slot - 1];
    return (static_cast<uint64_t>(src) << 32) | static_cast<uint64_t>(nbr);
  }
};

}  // namespace

int main(int argc, char** argv)
{
  auto const args = bench::parse(argc, argv);

  auto* source = args.file ? graph_src::create_from_file(args.file, args.device, args.symmetrize)
                           : graph_src::create_rmat(
                               args.rmat_scale, args.rmat_edge_factor, args.device, args.symmetrize);
  graph_src::set_batch_gamma(source, args.batch_gamma);
  graph_src::set_stream_shape(source, graph_src::parse_stream_shape(args.stream_shape));
  auto const base  = graph_src::edges(source);
  auto const* name = graph_src::label(source);

  auto base_keys = packed(base.d_srcs, base.d_dsts, base.num_edges);
  DEV_VEC_VALUE base_vals(static_cast<size_t>(base.num_edges), 1);
  DEV_VEC_KEY q_base(static_cast<size_t>(base.num_edges));
  DEV_VEC_VALUE qf_base(static_cast<size_t>(base.num_edges), 0);

  auto const before_build = scanning::device_used_bytes();

  RPMA rpma;
  init_csr_rpma(rpma, static_cast<SIZE_TYPE>(base.num_vertices));
  cudaDeviceSynchronize();
  update_rpma(rpma, base_keys, base_vals, q_base, qf_base, 0);
  cudaDeviceSynchronize();

  auto const pcts   = scanning::parse_pcts(args.pcts);
  auto const slices = scanning::plan(pcts, args.windows, args.stream_hot, source, args.stream_order);

  // LPMA'S OWN NEIGHBOUR RETRIEVAL, not a sweep of every slot. rpma.cuh ships
  // query_rpma, which answers "the neighbours of these sources" with three
  // kernels: get_nbrlist_len_and_offset_kernel jumps straight to each source's
  // range through csr_idx/csr_lane, get_nbrlist_offset prefix-sums the
  // lengths, and get_nbrlist_kernel fills the list, a warp per source
  // throughout. An earlier version here swept every slot of every level
  // instead — 25 levels and 1,073,741,792 slots at scale 25 — which is work
  // LPMA's own path never does.
  //
  // The kernels are launched directly rather than through query_rpma, because
  // that wrapper ends by copying the whole edge list to the host and then
  // building the offsets in a SERIAL CPU LOOP over every edge ("for now just
  // do it on cpu", rpma.cuh:2305). Timing it would measure a PCIe transfer
  // and a host loop, not LPMA.
  // Every edge handed to the structure, so the scan can be checked against the
  // input and not only against a count. Only under --verify.
  thrust::device_vector<uint64_t> given;
  if (args.verify) {
    given.resize(static_cast<size_t>(base.num_edges));
    thrust::transform(thrust::device,
                      base.d_srcs, base.d_srcs + base.num_edges, base.d_dsts,
                      given.begin(), scanning::pack_t{});
  }

  auto const n_all = static_cast<SIZE_TYPE>(base.num_vertices);
  DEV_VEC_SIZE d_srcs(n_all);
  thrust::sequence(d_srcs.begin(), d_srcs.end(), SIZE_TYPE{0});
  DEV_VEC_KEY d_constraint(n_all, 1);
  DEV_VEC_SIZE d_len(n_all + 2), d_off(n_all + 2);
  cudaDeviceSynchronize();

  // THE QUERY HALF OF THE BATCH, off unless --scan_ratio asks for it; see
  // scan_sample.h. LPMA needs no new kernel for it: get_nbrlist already takes
  // the sources it should answer for, which is why query_rpma exists at all,
  // so a sampled scan is the same three kernels over a shorter source list.
  scanning::reject_verify_with_sampling(args.verify, args.scan_ratio);
  scanning::Sampler sampler(args.scan_ratio, static_cast<uint64_t>(args.scan_seed),
                            base.num_vertices);
  scanning::DegreeTable degs;
  if (sampler.on()) {
    degs.init(base.num_vertices);
    degs.add(base.d_srcs, base.num_edges);
  }

  int64_t cum = 0;
  for (auto const& sl : slices) {
    auto const win   = graph_src::stream_window(source, sl.w);
    auto const n_win = win.num_edges;
    auto w_keys      = packed(win.d_srcs, win.d_dsts, n_win);
    DEV_VEC_VALUE w_vals(static_cast<size_t>(n_win), 1);
    DEV_VEC_KEY   w_q(static_cast<size_t>(n_win));
    DEV_VEC_VALUE w_qf(static_cast<size_t>(n_win), 0);
    cudaDeviceSynchronize();

    auto const w0 = std::chrono::steady_clock::now();
    update_rpma(rpma, w_keys, w_vals, w_q, w_qf, 0);
    cudaDeviceSynchronize();
    auto const w1 = std::chrono::steady_clock::now();
    cum += n_win;

    if (args.verify) {
      auto const at = given.size();
      given.resize(at + static_cast<size_t>(n_win));
      thrust::transform(thrust::device,
                        win.d_srcs, win.d_srcs + n_win, win.d_dsts,
                        given.begin() + at, scanning::pack_t{});
    }

    // WHICH SOURCES THIS WINDOW ANSWERS FOR. The whole vertex set unless the
    // batch is mixed, in which case the drawn sample replaces the prefix of
    // d_srcs and the three kernels are launched over k sources instead of all
    // of them. d_len, d_off and d_constraint were sized for the whole set, so
    // a shorter list needs no reallocation.
    auto n_src        = n_all;
    int64_t k         = 0;
    int32_t const* d_smp = nullptr;
    if (sampler.on()) {
      degs.add(win.d_srcs, n_win);
      d_smp = sampler.draw(scanning::scan_ops(n_win, args.scan_ratio), sl.w, &k);
      cudaMemcpy(RAW_PTR(d_srcs), d_smp, static_cast<size_t>(k) * sizeof(SIZE_TYPE),
                 cudaMemcpyDeviceToDevice);
      cudaDeviceSynchronize();
      n_src = static_cast<SIZE_TYPE>(k);
    }

    // INDEX. Each source's neighbour-list length and its offset, which is
    // what get_nbrlist_kernel needs before it can place anything. Same class
    // of per-vertex work LANCE charges to index_ms.
    auto const threads = SIZE_TYPE{32};
    auto const i0      = std::chrono::steady_clock::now();
    get_nbrlist_len_and_offset_kernel<<<CALC_BLOCKS_NUM(threads, n_src), threads>>>(
      RAW_PTR(d_srcs), RAW_PTR(rpma.csr_idx), RAW_PTR(rpma.csr_lane),
      RAW_PTR(d_len), RAW_PTR(d_off), n_src, rpma.tree_height);
    cudaDeviceSynchronize();
    get_nbrlist_offset(RAW_PTR(d_len), RAW_PTR(d_off), n_src);
    auto const total = static_cast<SIZE_TYPE>(d_off[n_src]) + 1;
    DEV_VEC_SIZE nbr_list(total);
    DEV_VEC_VALUE nbr_vlist(total);
    cudaDeviceSynchronize();
    auto const i1 = std::chrono::steady_clock::now();

    // SCAN. get_nbrlist_kernel, a warp per source, exactly as query_rpma
    // launches it. One untimed pass first so the timer sees a warm structure.
    auto const blocks = CALC_BLOCKS_NUM(threads, total);
    // MODIFIED: a per-thread walk sink, sized to the thread count, so the
    // store-off (walk-only) pass has an observable side effect and is not
    // deleted as dead code. Sized total + threads to cover the rounded-up grid.
    DEV_VEC_SIZE d_walk_sink(static_cast<size_t>(total) + static_cast<size_t>(threads));
    auto const fill   = [&](bool store) {
      get_nbrlist_kernel<<<blocks, threads>>>(
        RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.levels_value_ptr_array),
        RAW_PTR(d_srcs), RAW_PTR(nbr_list), RAW_PTR(d_off), RAW_PTR(d_len),
        RAW_PTR(rpma.csr_idx), RAW_PTR(rpma.csr_lane),
        n_src, total, rpma.tree_height, RAW_PTR(d_constraint), RAW_PTR(nbr_vlist), store,
        store ? nullptr : RAW_PTR(d_walk_sink));  // MODIFIED: sink only on walk-only
      cudaDeviceSynchronize();
    };
    fill(false);

    // WALK, then MATERIALISE. Same kernel, same launch, differing only in
    // whether the neighbours are written.
    auto const k0 = std::chrono::steady_clock::now();
    fill(false);
    auto const k1 = std::chrono::steady_clock::now();

    auto const s0 = std::chrono::steady_clock::now();
    fill(true);
    auto const s1 = std::chrono::steady_clock::now();

    // Untimed: what the traversal actually emitted. NBR_END is the separator
    // LPMA writes between one source's neighbours and the next, so the edges
    // are everything that is not one.
    auto const emitted =
      static_cast<int64_t>(thrust::count_if(nbr_list.begin(), nbr_list.end(), is_neighbour{}));

    // Untimed. Each slot's owner is the source whose nbrlist range contains
    // it, found by searching d_off; NBR_END separators are dropped first so
    // only real neighbours are compared.
    int verified = -1;
    if (args.verify) {
      DEV_VEC_SIZE slot(total), nbr(total);
      auto const end = thrust::copy_if(
        thrust::device,
        thrust::make_zip_iterator(thrust::make_counting_iterator(SIZE_TYPE{0}),
                                  nbr_list.begin()),
        thrust::make_zip_iterator(thrust::make_counting_iterator(total), nbr_list.end()),
        nbr_list.begin(),
        thrust::make_zip_iterator(slot.begin(), nbr.begin()),
        is_neighbour{});
      auto const n_got = static_cast<size_t>(thrust::get<0>(end.get_iterator_tuple()) -
                                             slot.begin());

      DEV_VEC_SIZE owner(n_got);
      thrust::upper_bound(thrust::device, d_off.begin(), d_off.begin() + n_src + 1,
                          slot.begin(), slot.begin() + n_got, owner.begin());

      thrust::device_vector<uint64_t> got(n_got);
      thrust::transform(thrust::device,
                        thrust::make_zip_iterator(owner.begin(), nbr.begin()),
                        thrust::make_zip_iterator(owner.begin() + n_got,
                                                  nbr.begin() + n_got),
                        got.begin(),
                        pack_owned_or_drop{RAW_PTR(d_srcs)});
      verified = scanning::equal_multiset(given, got);
    }

    char note[96];
    std::snprintf(note, sizeof(note), "dynamic; levels=%d; get_nbrlist",
                  int(rpma.tree_height) + 1);

    // A MIXED BATCH REPORTS THE WALK AND NOTHING ELSE, so the materialising
    // pass above stops being a measurement and becomes the untimed source of
    // the count: get_nbrlist_kernel writes nothing with store false, so there
    // is no other way to say how many neighbours the traversal reached.
    scanning::emit(scanning::Scan{
      "LPMA", name, sl.pct, sl.w, sl.n_windows,
      base.num_vertices, base.num_edges, n_win, cum,
      std::chrono::duration<double, std::milli>(w1 - w0).count(),
      std::chrono::duration<double, std::milli>(i1 - i0).count(),
      sampler.on() ? -1.0 : std::chrono::duration<double, std::milli>(s1 - s0).count(),
      emitted,
      sampler.on() ? degs.sum_over(d_smp, k) : base.num_edges + cum,
      scanning::device_used_bytes() - before_build, verified, note,
      std::chrono::duration<double, std::milli>(k1 - k0).count(),
      args.scan_ratio, sampler.on() ? k : int64_t{-1}});
  }

  graph_src::destroy(source);
  return 0;
}
