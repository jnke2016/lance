/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 *
 * THE CHECK THE COUNT CANNOT DO, shared by every baseline.
 *
 * `scanned_E` against `expect_E` catches a traversal that visits the wrong
 * NUMBER of edges. It cannot catch one that visits the right number of the
 * wrong edges: a structure that dropped an edge on insertion and duplicated
 * another reports a correct count and a wrong answer. So under --verify the
 * keys a scan actually emitted are compared, as a multiset of (src, dst)
 * pairs, against every edge the harness handed the structure.
 *
 * MULTISET, NOT SET. R-MAT produces duplicate pairs and none of these
 * structures is asked to deduplicate, so the comparison has to preserve
 * multiplicity. Sorting both sides and comparing elementwise does that.
 *
 * UNTIMED, ALWAYS. Every function here runs after the scan timer has stopped.
 */

#ifndef IPDPS_SCAN_VERIFY_H
#define IPDPS_SCAN_VERIFY_H

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/equal.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>

#include <cstdint>

namespace scanning {

// (src, dst) in one sortable word. 32 bits each, which every baseline here
// fits: the largest graph measured is scale 27.
struct pack_t {
  template <typename A, typename B>
  __device__ uint64_t operator()(A s, B d) const
  {
    return (static_cast<uint64_t>(static_cast<uint32_t>(s)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(d));
  }
};

// upper_bound over the offsets gives the owning vertex plus one, so the pack
// subtracts it back out.
template <typename offset_t, typename key_t>
struct pack_owned_t {
  __device__ uint64_t operator()(thrust::tuple<offset_t, key_t> t) const
  {
    auto const v = static_cast<uint32_t>(thrust::get<0>(t) - 1);
    auto const k = static_cast<uint32_t>(thrust::get<1>(t));
    return (static_cast<uint64_t>(v) << 32) | static_cast<uint64_t>(k);
  }
};

/// The pairs held by a CSR-shaped output: `offsets` of length n_vertices + 1
/// and `keys` of length n_keys, as cuStinger, faimGraph and Gunrock produce.
template <typename offset_it, typename key_it>
thrust::device_vector<uint64_t> csr_pairs(offset_it offsets,
                                          size_t n_offsets,
                                          key_it keys,
                                          size_t n_keys)
{
  using offset_t = typename thrust::iterator_traits<offset_it>::value_type;
  using key_t    = typename thrust::iterator_traits<key_it>::value_type;

  thrust::device_vector<offset_t> owner(n_keys);
  thrust::upper_bound(thrust::device,
                      offsets,
                      offsets + n_offsets,
                      thrust::make_counting_iterator(offset_t{0}),
                      thrust::make_counting_iterator(static_cast<offset_t>(n_keys)),
                      owner.begin());

  thrust::device_vector<uint64_t> out(n_keys);
  thrust::transform(thrust::device,
                    thrust::make_zip_iterator(owner.begin(), keys),
                    thrust::make_zip_iterator(owner.end(), keys + n_keys),
                    out.begin(),
                    pack_owned_t<offset_t, key_t>{});
  return out;
}

/// 1 if the two multisets are equal, 0 otherwise. Both are sorted in place.
inline int equal_multiset(thrust::device_vector<uint64_t>& given,
                          thrust::device_vector<uint64_t>& got)
{
  if (given.size() != got.size()) { return 0; }
  thrust::sort(given.begin(), given.end());
  thrust::sort(got.begin(), got.end());
  return thrust::equal(given.begin(), given.end(), got.begin()) ? 1 : 0;
}

}  // namespace scanning

#endif  // IPDPS_SCAN_VERIFY_H
