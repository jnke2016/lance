/*
 * Copyright 2019 Saman Ashkiani
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
 * implied. See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "slab_alloc.cuh"

#define CHECK_CUDA_ERROR(call)                                                          \
  do {                                                                                  \
    cudaError_t err = call;                                                             \
    if (err != cudaSuccess) {                                                           \
      printf("CUDA error at %s %d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
      exit(EXIT_FAILURE);                                                               \
    }                                                                                   \
  } while (0)

// internal parameters for slab hash device functions:
static constexpr uint32_t EMPTY_KEY = 0xFFFFFFFF;
static constexpr uint32_t EMPTY_VALUE = 0xFFFFFFFF;
static constexpr uint64_t EMPTY_PAIR_64 = 0xFFFFFFFFFFFFFFFFLL;
static constexpr uint32_t WARP_WIDTH = 32;
static constexpr uint32_t SEARCH_NOT_FOUND = 0xFFFFFFFF;

// only works with up to 32-bit key/values
template <typename KeyT, typename ValueT>
struct key_value_pair {
  KeyT key;
  ValueT value;
};

template <typename KeyT, typename ValueT>
struct __align__(32) concurrent_slab {
  static constexpr uint32_t NUM_ELEMENTS_PER_SLAB = 15u;
  key_value_pair<KeyT, ValueT> data[NUM_ELEMENTS_PER_SLAB];
  uint32_t ptr_index[2];
};

// this slab structure is meant to be used in either concurrent sets,
// or phase-concurrent maps.
// | key 0 | key 1 | key 2 | ... | key 30 | next_ptr |
template <typename KeyT>
struct __align__(32) key_only_slab {
  static constexpr uint32_t NUM_ELEMENTS_PER_SLAB = 31u;
  KeyT keys[NUM_ELEMENTS_PER_SLAB];
  uint32_t next_ptr_index[1];
};

template <typename KeyT, typename ValueT>
struct __align__(32) phase_concurrent_slab {
  static constexpr uint32_t NUM_ELEMENTS_PER_SLAB = 31u;
  // main slab (128 bytes), contain keys
  key_only_slab<KeyT> keys;

  // value storage:
  ValueT values[NUM_ELEMENTS_PER_SLAB];
};

/*
 * Different types of slab hash:
 * 1. Concurrent map: it assumes that all operations can be performed
 * concurrently
 * 2. phase-concurrent map: supports concurrent updates, and concurrent
 * searches, but not a mixture of both
 */
enum class SlabHashTypeT { ConcurrentMap, ConcurrentSet, PhaseConcurrentMap };

template <typename KeyT, typename ValueT>
class ConcurrentMapT {
 public:
  // fixed parameters for the data structure
  static constexpr uint32_t A_INDEX_POINTER = 0xFFFFFFFE;
  static constexpr uint32_t EMPTY_INDEX_POINTER = 0xFFFFFFFF;
  static constexpr uint32_t BASE_UNIT_SIZE = 32;
  static constexpr uint32_t REGULAR_NODE_ADDRESS_MASK = 0x30000000;
  static constexpr uint32_t REGULAR_NODE_DATA_MASK = 0x3FFFFFFF;
  static constexpr uint32_t REGULAR_NODE_KEY_MASK = 0x15555555;

  using SlabTypeT = concurrent_slab<KeyT, ValueT>;

  static std::string getTypeName() { return std::string("ConcurrentMap"); }
};

template <typename KeyT>
class ConcurrentSetT {
 public:
  // fixed parameters for the data structure
  static constexpr uint32_t A_INDEX_POINTER = 0xFFFFFFFE;
  static constexpr uint32_t EMPTY_INDEX_POINTER = 0xFFFFFFFF;
  static constexpr uint32_t BASE_UNIT_SIZE = 32;
  static constexpr uint32_t REGULAR_NODE_ADDRESS_MASK = 0x80000000;
  static constexpr uint32_t REGULAR_NODE_DATA_MASK = 0x7FFFFFFF;
  static constexpr uint32_t REGULAR_NODE_KEY_MASK = 0x7FFFFFFF;
  static constexpr uint32_t NEXT_PTR_LANE = 31u;

  using SlabTypeT = key_only_slab<KeyT>;

  static std::string getTypeName() { return std::string("ConcurrentSet"); }
};

template <typename KeyT, typename ValueT>
class PhaseConcurrentMapT {
 public:
  using SlabTypeT = phase_concurrent_slab<KeyT, ValueT>;
  static std::string getTypeName() { return std::string("PhaseConcurrentMap"); }
};

// the main class to be specialized for different types of hash tables
template <typename KeyT, typename ValueT, SlabHashTypeT SlabHashT>
class GpuSlabHash;

template <typename KeyT, typename ValueT, SlabHashTypeT SlabHashT>
class GpuSlabHashContext;

// The custom allocator that is being used for this code:
// this might need to be a template paramater itself
/* NOTE: MODIFIED FROM THE ORIGINAL. log_num_mem_blocks can now be overridden
 * at compile time; its default is unchanged at 8, so a build that does not
 * define the macro is byte-for-byte the original configuration.
 *
 * Reason: this constant fixes the size of the one eager cudaMalloc that
 * serves every overflow slab. At 8 it gives 256 memory blocks of 32 KiB per
 * super block, so 32 MiB each and 1.00 GiB across the 32 super blocks, or
 * about 8.4M slabs. There is no resize path anywhere in SlabHash, and
 * warp_allocate in slab_alloc.cuh has no exhaustion exit: when every bitmap
 * is full it re-picks a block and continues forever rather than failing. So
 * a batch that needs one slab more than the pool holds hangs instead of
 * reporting an error.
 *
 * It is a template argument of SlabAllocLight below, hence compile time and
 * not an environment variable like GUNROCK_LOAD_FACTOR. Raising it to 10
 * gives a 4 GiB pool. num_super_blocks cannot be raised to the same effect:
 * the slab address gives the super block index only five bits, so 32 is the
 * ceiling, while the memory block index has seventeen.
 *
 * The enlarged pool is built as a separate binary and used only for the
 * cells that exhaust the shipped one, because the allocation is eager and
 * its whole size lands in Gunrock's build footprint.
 *
 * ORIGINAL:
 *   constexpr uint32_t log_num_mem_blocks = 8;
 */
#ifndef SLABHASH_LOG_NUM_MEM_BLOCKS
#define SLABHASH_LOG_NUM_MEM_BLOCKS 8
#endif

namespace slab_alloc_par {
constexpr uint32_t log_num_mem_blocks = SLABHASH_LOG_NUM_MEM_BLOCKS;
constexpr uint32_t num_super_blocks = 32;
constexpr uint32_t num_replicas = 1;
}  // namespace slab_alloc_par

using DynamicAllocatorT = SlabAllocLight<slab_alloc_par::log_num_mem_blocks,
                                         slab_alloc_par::num_super_blocks,
                                         slab_alloc_par::num_replicas>;

using AllocatorContextT = SlabAllocLightContext<slab_alloc_par::log_num_mem_blocks,
                                                slab_alloc_par::num_super_blocks,
                                                slab_alloc_par::num_replicas>;

using SlabAddressT = uint32_t;
using BucketAddressT = SlabAddressT;