#pragma once

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/remove.h>
#include <thrust/sort.h>
#include <cub/cub.cuh>
#include <cassert>
#include <stdio.h>
#include <algorithm>
// ADDED, NOT IN THE ORIGINAL: rebalancing_kernel is a host function now and
// runs its workers as host threads; see the note on it.
#include <thread>
#include <vector>
#include "util.cuh"

#define cErr(errcode) { gpuAssert((errcode), __FILE__, __LINE__); }
__inline__ __host__ __device__
void gpuAssert(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        printf("GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
    }
}

typedef unsigned long long KEY_TYPE;
typedef unsigned char VALUE_TYPE;
typedef unsigned int SIZE_TYPE;

typedef thrust::device_vector<KEY_TYPE> DEV_VEC_KEY;
typedef thrust::device_vector<VALUE_TYPE> DEV_VEC_VALUE;
typedef thrust::device_vector<SIZE_TYPE> DEV_VEC_SIZE;

typedef KEY_TYPE* KEY_PTR;
typedef VALUE_TYPE* VALUE_PTR;

typedef thrust::device_vector<KEY_PTR> DEV_VEC_LEVEL_KEY_PTR;
typedef thrust::device_vector<VALUE_PTR> DEV_VEC_LEVEL_VALUE_PTR;

#define RAW_PTR(x) thrust::raw_pointer_cast((x).data())
#define NB 1
#define NTPB 1024
const KEY_TYPE KEY_NONE = -1;
const KEY_TYPE KEY_MAX = -2;
const SIZE_TYPE SIZE_NONE = -1;
const VALUE_TYPE VALUE_NONE = -1;

/* NOTE: WIDENED VERTEX FIELDS. The original widths are kept below and are
 * still selectable through LPMA_WIDE_VERTEX_FIELDS, which defaults to on.
 *
 * Reason: the key is one 64-bit word split into a source field, a destination
 * field and a timestamp field. As shipped the two vertex fields are 22 bits
 * each, so the largest representable vertex id is 4,194,303 and the largest
 * graph LPMA can hold is scale 22. Above that the shifts run off the end of
 * the word, the destination field overlaps the source field, and two different
 * edges share a key.
 *
 * MEASURED at scale 24: 965,266 of 1,048,576 point queries had ids that did
 * not survive a round trip through the key, and the lookup bench reported 623
 * absent edges as present. Every error was a false positive reached through a
 * real edge's key, never a missed edge, which is the signature of aliasing
 * rather than of lost data. At scale 22 the same run mangled 0 of 1,048,576
 * and reported wrong=0. The insertion and scan studies run at scales 24
 * through 27, so they were aliasing too.
 *
 * The widths below carry scale 27. The destination field is one bit wider
 * than the source field because its top two values are not usable ids:
 * NBR_END is the row wall get_nbrlist_kernel stops on, and the value above it
 * would make a key of all ones, which is KEY_NONE.
 *
 * THE BITS COME OUT OF THE TIMESTAMP, which goes from 20 to 9. Nothing
 * measured here uses it: every bench packs time 0 and passes thres 0 to
 * update_rpma, so the (key & TIME_MASK) < thres tests never filter anything,
 * and the scan's time range arrives in a separate constraint word rather than
 * in the key. A study that needs more than 512 timestamps has to trade the
 * vertex fields back.
 *
 * ORIGINAL:
 *   const KEY_TYPE SRC_MASK = 0xFFFFFC0000000000;
 *   const KEY_TYPE SRC_SHIFT = 42;
 *   const KEY_TYPE DST_MASK = 0x000003FFFFF00000;
 *   const KEY_TYPE DST_SHIFT = 20;
 *   const KEY_TYPE TIME_MASK = 0x00000000000FFFFF;
 *   const KEY_TYPE DST_AND_TIME_MASK = 0x000003FFFFFFFFFF;
 *   const KEY_TYPE DST_AND_TIME_END = 0x000003FFFFEFFFFF;
 *   const SIZE_TYPE NBR_END = 0x003FFFFE;
 */
#ifndef LPMA_WIDE_VERTEX_FIELDS
#define LPMA_WIDE_VERTEX_FIELDS 1
#endif

#if LPMA_WIDE_VERTEX_FIELDS
const int LPMA_SRC_BITS = 27;
const int LPMA_DST_BITS = 28;
#else
const int LPMA_SRC_BITS = 22;
const int LPMA_DST_BITS = 22;
#endif
const int LPMA_TIME_BITS = 64 - LPMA_SRC_BITS - LPMA_DST_BITS;

// Derived, so the three fields always tile the word and the row wall always
// sits at the top of the destination field.
const KEY_TYPE DST_SHIFT = LPMA_TIME_BITS;
const KEY_TYPE SRC_SHIFT = LPMA_TIME_BITS + LPMA_DST_BITS;
const KEY_TYPE TIME_MASK = (KEY_TYPE(1) << LPMA_TIME_BITS) - 1;
const KEY_TYPE DST_MASK = ((KEY_TYPE(1) << LPMA_DST_BITS) - 1) << DST_SHIFT;
const KEY_TYPE SRC_MASK = ~(DST_MASK | TIME_MASK);
const KEY_TYPE DST_AND_TIME_MASK = DST_MASK | TIME_MASK;
const SIZE_TYPE NBR_END = (SIZE_TYPE(1) << LPMA_DST_BITS) - 2;
const KEY_TYPE DST_AND_TIME_END = (KEY_TYPE(NBR_END) << DST_SHIFT) | TIME_MASK;

const SIZE_TYPE WINDOW_LENGTH = 100000;

//pre allocated data size
// NOTE/LIMITATION 2026-10-05: rebalance_batch refuses a rebalance wider than
// this ("MAX UPDATE WIDTH AT LEAST ...") and returns without doing it, which
// leaves the structure corrupt. Figure 2's sliding window hits it at R-MAT
// s23-s25 I2 with 50 windows (2^28, then 2^29 slots asked) and at s26. Raising
// it to 2^28 and 2^29 removed the message but s23 I2 still crashed on slide 2
// with an illegal access after compact_kernel in rebalancing_kernel, so it was
// left as shipped and those cells are reported as LPMA failures.
// Figure 3's scan hits the same limit on soc-twitter-2010 at 1% I2 and 10%
// I1: the skipped rebalance drops the inserts routed to it, the run finishes,
// and the scan misses up to about 1,300 edges (7 cells ok=0).
const unsigned long MAX_UPDATE_WIDTH = 32L << 22;

const SIZE_TYPE MAX_BLOCKS_NUM = 96 * 8;
#define CALC_BLOCKS_NUM(ITEMS_PER_BLOCK, CALC_SIZE) min(MAX_BLOCKS_NUM, (CALC_SIZE - 1) / ITEMS_PER_BLOCK + 1)

class RPMA {
public:
	/*
    DEV_VEC_KEY keys;
    DEV_VEC_VALUE values;
    */

	DEV_VEC_LEVEL_KEY_PTR levels_key_ptr_array;
	DEV_VEC_LEVEL_VALUE_PTR levels_value_ptr_array;

    SIZE_TYPE segment_length;
    SIZE_TYPE tree_height;
	
	SIZE_TYPE total_items;
    bool reachroot=false;

	double density_lower_thres_leaf = 0.08;
    double density_lower_thres_root = 0.42;
    double density_upper_thres_root = 1;
    double density_upper_thres_leaf = 1;

    thrust::host_vector<SIZE_TYPE> lower_element;
    thrust::host_vector<SIZE_TYPE> upper_element;

    SIZE_TYPE row_num;
    DEV_VEC_SIZE csr_idx;
    DEV_VEC_SIZE csr_lane;

	//pre alloctated structures for rebalancing kernel
	SIZE_TYPE *compacted_size;
	KEY_TYPE *tmp_keys;
	VALUE_TYPE *tmp_values;
	SIZE_TYPE *tmp_exscan;
    SIZE_TYPE *tmp_label;
	KEY_TYPE *tmp_keys_sorted;
	VALUE_TYPE *tmp_values_sorted;
};

__forceinline__ __host__ __device__
SIZE_TYPE fls(SIZE_TYPE x) {
    SIZE_TYPE r = 32;
    if (!x)
        return 0;
    if (!(x & 0xffff0000u))
        x <<= 16, r -= 16;
    if (!(x & 0xff000000u))
        x <<= 8, r -= 8;
    if (!(x & 0xf0000000u))
        x <<= 4, r -= 4;
    if (!(x & 0xc0000000u))
        x <<= 2, r -= 2;
    if (!(x & 0x80000000u))
        x <<= 1, r -= 1;
    return r;
}

__forceinline__ __host__ __device__
SIZE_TYPE lls(SIZE_TYPE x) {
    SIZE_TYPE r = 1;
    if (!(x & 0x0000ffffu))
        x >>= 16, r += 16;
    if (!(x & 0x000000ffu))
        x >>= 8, r += 8;
    if (!(x & 0x0000000fu))
        x >>= 4, r += 4;
    if (!(x & 0x00000003u))
        x >>= 2, r += 2;
    if (!(x & 0x00000001u))
        x >>= 1, r += 1;
    return r;
}

#define GET_IDX(LINEAR_IDX, HEIGHT) (HEIGHT + 1 - lls((LINEAR_IDX >> 5) + 1))
#define GET_LANE(LINEAR_IDX, IDX, HEIGHT) ((((((LINEAR_IDX >> 5) + 1) >> (HEIGHT - IDX)) - 1) >> 1) << 5) + (LINEAR_IDX % 32)
#define GET_LINEAR_IDX(IDX, LANE, HEIGHT) ((32 << (HEIGHT- IDX)) - 32 + ((LANE >> 5) << (HEIGHT - IDX + 1) << 5))

__host__
void recalculate_density(RPMA &rpma) {
    rpma.lower_element.resize(26);
    rpma.upper_element.resize(26);
    cErr(cudaDeviceSynchronize());

    SIZE_TYPE level_length = rpma.segment_length;
    for (SIZE_TYPE i = 0; i <= 25; i++) {
/*
        double density_lower = rpma.density_lower_thres_root
                + (rpma.density_lower_thres_leaf - rpma.density_lower_thres_root) * (rpma.tree_height - i)
                        / rpma.tree_height;
        double density_upper = rpma.density_upper_thres_root
                + (rpma.density_upper_thres_leaf - rpma.density_upper_thres_root) * (rpma.tree_height - i)
                        / rpma.tree_height;

	double density_lower = 0;
	double density_upper = 1;
        rpma.lower_element[i] = (SIZE_TYPE) ceil(density_lower * level_length);
        rpma.upper_element[i] = (SIZE_TYPE) floor(density_upper * level_length);

        // special trim for wrong threshold introduced by float-integer conversion
        if (0 < i) {
            rpma.lower_element[i] = max(rpma.lower_element[i], 2 * rpma.lower_element[i - 1]);
            rpma.upper_element[i] = min(rpma.upper_element[i], 2 * rpma.upper_element[i - 1]);
        }
        level_length <<= 1;
*/
	rpma.lower_element[i] = rpma.density_lower_thres_root * level_length;
	rpma.upper_element[i] = level_length;
	level_length <<= 1;
    }
}

template<typename T>
__global__
void memcpy_kernel(T *dest, const T *src, SIZE_TYPE size) {
    SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE block_offset = gridDim.x * blockDim.x;
    for (SIZE_TYPE i = global_thread_id; i < size; i += block_offset) {
        dest[i] = src[i];
    }
}

template<typename T>
__global__
void memset_kernel(T *data, T value, SIZE_TYPE size) {
    SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE block_offset = gridDim.x * blockDim.x;
    for (SIZE_TYPE i = global_thread_id; i < size; i += block_offset) {
        data[i] = value;
    }
}

template<typename T>
__global__
void level_memset_kernel(T* data[], T value, SIZE_TYPE size, SIZE_TYPE data_offset, SIZE_TYPE tree_height) {
	SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE block_offset = gridDim.x * blockDim.x;
    for (SIZE_TYPE i = global_thread_id + data_offset; i < size + data_offset; i += block_offset) {
    	SIZE_TYPE idx = GET_IDX(i, tree_height);
    	SIZE_TYPE lane = GET_LANE(i, idx, tree_height);
        data[idx][lane] = value;
    }
}


/* MODIFIED FROM THE ORIGINAL: was __device__, now __host__.
 *
 * It calls cub::DeviceRadixSort::SortPairs and cudaDeviceSynchronize, both of
 * which stopped being reachable from device code in CUDA 12: device-side
 * cudaDeviceSynchronize was removed in 12.0 and CCCL 3 dropped CUB's dynamic
 * parallelism support, so a device-wide CUB algorithm cannot be invoked from
 * a kernel at all. Its only caller, rebalancing_kernel, is a host function
 * now for the same reason. The body is byte for byte unchanged.
 *
 * ORIGINAL: identical, declared __device__ instead of __host__.
 */
__host__
void cub_sort_key_value(KEY_TYPE *keys, VALUE_TYPE *values, SIZE_TYPE size, KEY_PTR tmp_keys,
        VALUE_PTR tmp_values, SIZE_TYPE update_node) {
	
    void *d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;
	
    cErr(cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, keys, tmp_keys, values, tmp_values, size));
    cErr(cudaDeviceSynchronize());
    cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    cErr(cudaDeviceSynchronize());
    cErr(cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, keys, tmp_keys, values, tmp_values, size));
    cErr(cudaDeviceSynchronize());

    cErr(cudaFree(d_temp_storage));  
}

/* MODIFIED FROM THE ORIGINAL: was __global__, now __host__.
 *
 * It existed only to be launched <<<1,1>>> so that its single thread could
 * reach the device CUB entry points, which CCCL 3 no longer provides. As a
 * host function it reaches the ordinary ones. Body unchanged.
 *
 * ORIGINAL: identical, declared __global__ instead of __host__.
 */
__host__
void global_cub_sort_key_value(KEY_TYPE *keys, VALUE_TYPE *values, SIZE_TYPE size, KEY_PTR tmp_keys,
        VALUE_PTR tmp_values, SIZE_TYPE update_node) {

    void *d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;

    cErr(cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, keys, tmp_keys, values, tmp_values, size));
    cErr(cudaDeviceSynchronize());
    cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    cErr(cudaDeviceSynchronize());
    cErr(cub::DeviceRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, keys, tmp_keys, values, tmp_values, size));
    cErr(cudaDeviceSynchronize());

    cErr(cudaFree(d_temp_storage));
}

__device__
SIZE_TYPE handle_del_mod(KEY_PTR keys[], VALUE_PTR values[], SIZE_TYPE seg_length,
	KEY_TYPE key, VALUE_TYPE value, SIZE_TYPE leaf, SIZE_TYPE idx, SIZE_TYPE lane) {

    if (VALUE_NONE == value)
        leaf = SIZE_NONE;
    for (SIZE_TYPE i = 0; i < seg_length; i++) {
        if (keys[idx][lane + i] == key) {
            values[idx][lane + i] = value;
            leaf = SIZE_NONE;
            break;
        }
    }
    return leaf;
}

__global__
void locate_leaf_kernel(KEY_PTR key_ptrs[], VALUE_PTR value_ptrs[], SIZE_TYPE seg_length,
	SIZE_TYPE tree_height, KEY_TYPE *update_keys, VALUE_TYPE *update_values, SIZE_TYPE update_size,
	SIZE_TYPE *leaf) {

    SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE block_offset = gridDim.x * blockDim.x;

    __shared__ KEY_PTR block_key_ptrs[26];
    __shared__ VALUE_PTR block_value_ptrs[26];
    __shared__ KEY_TYPE levels_key[32 * ((1<<5)-1)];	
    __shared__ VALUE_TYPE levels_value[32 * ((1<<5)-1)];	

	if (threadIdx.x == 0) {
		int thres = (tree_height > 4 ? 4 : tree_height);
		for (int i = 0; i <= thres; ++i) {
			int offset = (32 << i) - 32;
			memcpy(levels_key + offset, key_ptrs[i], sizeof(KEY_TYPE) * (32 << i));
			memcpy(levels_value + offset, value_ptrs[i], sizeof(VALUE_TYPE) * (32 << i));
			block_key_ptrs[i] = levels_key + offset;
			block_value_ptrs[i] = levels_value + offset;
		}
		memcpy(block_key_ptrs + thres + 1, key_ptrs + thres + 1, sizeof(KEY_PTR) * (25 - thres));
		memcpy(block_value_ptrs + thres + 1, value_ptrs + thres + 1, sizeof(VALUE_PTR) * (25 - thres));
	}

    __syncthreads();

    for (SIZE_TYPE i = global_thread_id; i < update_size; i += block_offset) {
 
        KEY_TYPE key = update_keys[i];
        VALUE_TYPE value = update_values[i];
    	SIZE_TYPE idx = 0, lane = 0;
    	while(idx < tree_height && KEY_NONE != block_key_ptrs[idx][lane]) {

    		if (block_key_ptrs[idx][lane] > key) {
    			++idx;
    			lane <<= 1;
    			continue;
    		}
    		
    		SIZE_TYPE l = 0, r = seg_length - 1;
    		while(l < r) {
    			SIZE_TYPE mid  = (l + r + 1) >> 1;
    			if (block_key_ptrs[idx][lane + mid] == KEY_NONE)
    				r = mid - 1;
    			else
    				l = mid;
    		}			
    		
    		if (key > block_key_ptrs[idx][lane + l]) {
    			++idx;
                    	lane = (lane << 1) + seg_length;
    		}
    		else
    			break;			

    	}
    	//SIZE_TYPE prefix = (seg_length << (tree_height - idx)) - seg_length + (lane << (tree_height - idx + 1));
        SIZE_TYPE prefix = GET_LINEAR_IDX(idx, lane, tree_height);
        //prefix = handle_del_mod(block_key_ptrs, block_value_ptrs, seg_length, key, value, prefix, idx, lane);
        leaf[i] = prefix;
    }
}

__global__
void locate_leaf_kernel_mixed(KEY_PTR key_ptrs[], VALUE_PTR value_ptrs[], SIZE_TYPE seg_length,
	SIZE_TYPE tree_height, KEY_TYPE *update_keys, VALUE_TYPE *update_values, KEY_TYPE *edgequery, VALUE_TYPE *edgequery_flag, SIZE_TYPE update_size,SIZE_TYPE edgequery_size,
	SIZE_TYPE *leaf) {

    SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE block_offset = gridDim.x * blockDim.x;

    __shared__ KEY_PTR block_key_ptrs[26];
    __shared__ VALUE_PTR block_value_ptrs[26];
    __shared__ KEY_TYPE levels_key[32 * ((1<<5)-1)];	
    __shared__ VALUE_TYPE levels_value[32 * ((1<<5)-1)];	

	if (threadIdx.x == 0) {
		int thres = (tree_height > 4 ? 4 : tree_height);
		for (int i = 0; i <= thres; ++i) {
			int offset = (32 << i) - 32;
			memcpy(levels_key + offset, key_ptrs[i], sizeof(KEY_TYPE) * (32 << i));
			memcpy(levels_value + offset, value_ptrs[i], sizeof(VALUE_TYPE) * (32 << i));
			block_key_ptrs[i] = levels_key + offset;
			block_value_ptrs[i] = levels_value + offset;
		}
		memcpy(block_key_ptrs + thres + 1, key_ptrs + thres + 1, sizeof(KEY_PTR) * (25 - thres));
		memcpy(block_value_ptrs + thres + 1, value_ptrs + thres + 1, sizeof(VALUE_PTR) * (25 - thres));
	}

    __syncthreads();

    for (SIZE_TYPE i = global_thread_id; i < update_size + edgequery_size; i += block_offset) {
	if(i<update_size){
        KEY_TYPE key = update_keys[i];
        VALUE_TYPE value = update_values[i];
    	SIZE_TYPE idx = 0, lane = 0;
    	while(idx < tree_height && KEY_NONE != block_key_ptrs[idx][lane]) {

    		if (block_key_ptrs[idx][lane] > key) {
    			++idx;
    			lane <<= 1;
    			continue;
    		}
    		
    		SIZE_TYPE l = 0, r = seg_length - 1;
    		while(l < r) {
    			SIZE_TYPE mid  = (l + r + 1) >> 1;
    			if (block_key_ptrs[idx][lane + mid] == KEY_NONE)
    				r = mid - 1;
    			else
    				l = mid;
    		}			
    		
    		if (key > block_key_ptrs[idx][lane + l]) {
    			++idx;
                    	lane = (lane << 1) + seg_length;
    		}
    		else
    			break;			

    	}
    	//SIZE_TYPE prefix = (seg_length << (tree_height - idx)) - seg_length + (lane << (tree_height - idx + 1));
        SIZE_TYPE prefix = GET_LINEAR_IDX(idx, lane, tree_height);
        // NOTE/LIMITATION 2026-10-05: commented out upstream, so update_rpma
        // never applies a VALUE_NONE delete; the entry is merged in beside the
        // live key. LPMA deletes only by timestamp (thres).
        //prefix = handle_del_mod(block_key_ptrs, block_value_ptrs, seg_length, key, value, prefix, idx, lane);
        leaf[i] = prefix;
		}else{
			KEY_TYPE key = edgequery[i-update_size];
			VALUE_TYPE value = edgequery_flag[i-update_size];
			SIZE_TYPE idx = 0, lane = 0;
			while(idx < tree_height && KEY_NONE != block_key_ptrs[idx][lane]) {

				if (block_key_ptrs[idx][lane] > key) {
					++idx;
					lane <<= 1;
					continue;
				}
				
				SIZE_TYPE l = 0, r = seg_length - 1;
				while(l < r) {
					SIZE_TYPE mid  = (l + r + 1) >> 1;
					if (block_key_ptrs[idx][lane + mid] == KEY_NONE)
						r = mid - 1;
					else
						l = mid;
				}			
				
				if (key > block_key_ptrs[idx][lane + l]) {
					++idx;
							lane = (lane << 1) + seg_length;
				}
				else{
					
					edgequery_flag[i-update_size]=1;
					break;	}		

			}
		}
    }
}
__host__
void locate_leaf_batch(KEY_PTR keys[], VALUE_PTR values[], SIZE_TYPE seg_length,
        SIZE_TYPE tree_height, KEY_TYPE *update_keys, VALUE_TYPE *update_values, SIZE_TYPE update_size,
        SIZE_TYPE *leaf) {

    SIZE_TYPE THREADS_NUM = 256;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, update_size);

    locate_leaf_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(keys, values, seg_length, tree_height, update_keys,
            update_values, update_size, leaf);
    cErr(cudaDeviceSynchronize());
}

__host__
void locate_leaf_batch_mixed(KEY_PTR keys[], VALUE_PTR values[], SIZE_TYPE seg_length,
        SIZE_TYPE tree_height, KEY_TYPE *update_keys, VALUE_TYPE *update_values, SIZE_TYPE update_size,KEY_TYPE *edgequery, VALUE_TYPE *edgequery_flag, SIZE_TYPE edgequery_size,
        SIZE_TYPE *leaf) {

    SIZE_TYPE THREADS_NUM = 256;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, update_size + edgequery_size);

    locate_leaf_kernel_mixed<<<BLOCKS_NUM, THREADS_NUM>>>(keys, values, seg_length, tree_height, update_keys,
            update_values, edgequery, edgequery_flag, update_size, edgequery_size, leaf);
    cErr(cudaDeviceSynchronize());
}

struct three_tuple_first_none {
    typedef thrust::tuple<SIZE_TYPE, KEY_TYPE, VALUE_TYPE> Tuple;
    __host__ __device__
    bool operator()(const Tuple &a) {
        return SIZE_NONE == thrust::get<0>(a);
    }
};
__host__
void compact_insertions(DEV_VEC_SIZE &update_nodes, DEV_VEC_KEY &update_keys, DEV_VEC_VALUE &update_values,
        SIZE_TYPE &update_size) {

    auto zip_begin = thrust::make_zip_iterator(
            thrust::make_tuple(update_nodes.begin(), update_keys.begin(), update_values.begin()));
    auto zip_end = thrust::remove_if(zip_begin, zip_begin + update_size, three_tuple_first_none());
    cErr(cudaDeviceSynchronize());
    update_size = zip_end - zip_begin;
}

__host__ SIZE_TYPE group_insertion_by_node(SIZE_TYPE *update_nodes, SIZE_TYPE update_size,
        SIZE_TYPE *unique_update_nodes, SIZE_TYPE *update_offset) {

    // step1: encode
    void *d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;
    SIZE_TYPE *tmp_offset;
    cErr(cudaMalloc(&tmp_offset, sizeof(SIZE_TYPE) * update_size));

    SIZE_TYPE *num_runs_out;
    cErr(cudaMalloc(&num_runs_out, sizeof(SIZE_TYPE)));
    cErr(cudaDeviceSynchronize());
    cErr(cub::DeviceRunLengthEncode::Encode(d_temp_storage, temp_storage_bytes, update_nodes,
        unique_update_nodes, tmp_offset, num_runs_out, update_size));
    cErr(cudaDeviceSynchronize());
    cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    cErr(cudaDeviceSynchronize());
    cErr(cub::DeviceRunLengthEncode::Encode(d_temp_storage, temp_storage_bytes, update_nodes,
        unique_update_nodes, tmp_offset, num_runs_out, update_size));
    cErr(cudaDeviceSynchronize());

    SIZE_TYPE unique_node_size[1];
    cErr(cudaMemcpy(unique_node_size, num_runs_out, sizeof(SIZE_TYPE), cudaMemcpyDeviceToHost));
    cErr(cudaDeviceSynchronize());
    cErr(cudaFree(num_runs_out));
    cErr(cudaFree(d_temp_storage));

    // step2: exclusive scan
    d_temp_storage = NULL;
    temp_storage_bytes = 0;
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, tmp_offset,
            update_offset, unique_node_size[0]));
    cErr(cudaDeviceSynchronize());
    cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    cErr(cudaDeviceSynchronize());
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, tmp_offset,
            update_offset, unique_node_size[0]));
    cErr(cudaDeviceSynchronize());
    cErr(cudaFree(d_temp_storage));

    cErr(cudaMemcpy(update_offset + unique_node_size[0], &update_size, sizeof(SIZE_TYPE), cudaMemcpyHostToDevice));
    cErr(cudaDeviceSynchronize());
    cErr(cudaFree(tmp_offset));

    return unique_node_size[0];
}

__host__
void compress_insertions_by_node(DEV_VEC_SIZE &update_nodes, SIZE_TYPE update_size,
        DEV_VEC_SIZE &unique_update_nodes, DEV_VEC_SIZE &update_offset, SIZE_TYPE &unique_node_size) {
    unique_node_size = group_insertion_by_node(RAW_PTR(update_nodes), update_size, RAW_PTR(unique_update_nodes),
            RAW_PTR(update_offset));
    cErr(cudaDeviceSynchronize());
}

struct kv_tuple_none {
    typedef thrust::tuple<KEY_TYPE, VALUE_TYPE> Tuple;
    __host__ __device__
    bool operator()(const Tuple &a) {
        return KEY_NONE == thrust::get<0>(a) || VALUE_NONE == thrust::get<1>(a);
    }
};


template<SIZE_TYPE THREAD_PER_BLOCK, SIZE_TYPE ITEM_PER_THREAD>
__device__
void block_compact_kernel(KEY_TYPE *keys, VALUE_TYPE *values, SIZE_TYPE &compacted_size,
	KEY_TYPE *tmp_keys, VALUE_TYPE *tmp_values, SIZE_TYPE thres) {
    typedef cub::BlockScan<SIZE_TYPE, THREAD_PER_BLOCK> BlockScan;
    SIZE_TYPE thread_id = threadIdx.x;

    KEY_TYPE *block_keys = keys;
    VALUE_TYPE *block_values = values;

    KEY_TYPE thread_keys[ITEM_PER_THREAD];
    VALUE_TYPE thread_values[ITEM_PER_THREAD];

    SIZE_TYPE thread_offset = thread_id * ITEM_PER_THREAD;
    for (SIZE_TYPE i = 0; i < ITEM_PER_THREAD; i++) {
        thread_keys[i] = block_keys[i];
        thread_values[i] = block_values[i];
        //block_keys[i] = KEY_NONE;
    }

    __shared__ typename BlockScan::TempStorage temp_storage;
    SIZE_TYPE thread_data[ITEM_PER_THREAD];
    for (SIZE_TYPE i = 0; i < ITEM_PER_THREAD; i++) {
        thread_data[i] = (thread_keys[i] == KEY_NONE || (thread_keys[i] & TIME_MASK) < (KEY_TYPE)thres) ? 0 : 1 ;
    }
    __syncthreads();

    BlockScan(temp_storage).ExclusiveSum(thread_data, thread_data);
    __syncthreads();

    __shared__ SIZE_TYPE exscan[THREAD_PER_BLOCK * ITEM_PER_THREAD];
    for (SIZE_TYPE i = 0; i < ITEM_PER_THREAD; i++) {
        exscan[i + thread_offset] = thread_data[i];
    }
    __syncthreads();

    for (SIZE_TYPE i = 0; i < ITEM_PER_THREAD; i++) {
        if (thread_id == THREAD_PER_BLOCK - 1 && i == ITEM_PER_THREAD - 1)
            continue;
        if (exscan[thread_offset + i] != exscan[thread_offset + i + 1]) {
            SIZE_TYPE loc = exscan[thread_offset + i];
            tmp_keys[loc] = thread_keys[i];
            tmp_values[loc] = thread_values[i];
        }
    }

    // special logic for the last element
    if (thread_id == THREAD_PER_BLOCK - 1) {
        SIZE_TYPE loc = exscan[THREAD_PER_BLOCK * ITEM_PER_THREAD - 1];
        if (thread_keys[ITEM_PER_THREAD - 1] == KEY_NONE || (thread_keys[ITEM_PER_THREAD - 1] & TIME_MASK) < (KEY_TYPE)thres) {
            compacted_size = loc;
        } else {
            compacted_size = loc + 1;
            tmp_keys[loc] = thread_keys[ITEM_PER_THREAD - 1];
            tmp_values[loc] = thread_values[ITEM_PER_THREAD - 1];
        }
    }
    __syncthreads();

    for (SIZE_TYPE i = compacted_size + thread_id; i < THREAD_PER_BLOCK * ITEM_PER_THREAD; i += THREAD_PER_BLOCK) {
    	tmp_keys[i] = KEY_NONE;
    }
}

template<typename FIRST_TYPE, typename SECOND_TYPE>
__device__
void block_pair_copy_kernel(FIRST_TYPE *dest_first, SECOND_TYPE *dest_second, FIRST_TYPE *src_first,
        SECOND_TYPE *src_second, SIZE_TYPE size) {
    for (SIZE_TYPE i = threadIdx.x; i < size; i += blockDim.x) {
        dest_first[i] = src_first[i];
        dest_second[i] = src_second[i];
    }
}

template<SIZE_TYPE THREAD_PER_BLOCK, SIZE_TYPE ITEM_PER_THREAD>
__device__
void block_redispatch_kernel(KEY_PTR keys[], VALUE_PTR values[], SIZE_TYPE rebalance_width, SIZE_TYPE seg_length,
        SIZE_TYPE merge_size, SIZE_TYPE update_node, KEY_PTR block_keys, VALUE_PTR block_values,
        SIZE_TYPE block_offset, SIZE_TYPE tree_height, SIZE_TYPE *csr_idx, SIZE_TYPE *csr_lane) {

    // step2: sort by key with value on shared memory
    typedef cub::BlockLoad<KEY_TYPE, THREAD_PER_BLOCK, ITEM_PER_THREAD, cub::BLOCK_LOAD_TRANSPOSE> BlockKeyLoadT;
    typedef cub::BlockLoad<VALUE_TYPE, THREAD_PER_BLOCK, ITEM_PER_THREAD, cub::BLOCK_LOAD_TRANSPOSE> BlockValueLoadT;
    typedef cub::BlockStore<KEY_TYPE, THREAD_PER_BLOCK, ITEM_PER_THREAD, cub::BLOCK_STORE_TRANSPOSE> BlockKeyStoreT;
    typedef cub::BlockStore<VALUE_TYPE, THREAD_PER_BLOCK, ITEM_PER_THREAD, cub::BLOCK_STORE_TRANSPOSE> BlockValueStoreT;
    typedef cub::BlockRadixSort<KEY_TYPE, THREAD_PER_BLOCK, ITEM_PER_THREAD, VALUE_TYPE> BlockRadixSortT;

    __shared__ union {
            typename BlockKeyLoadT::TempStorage key_load;
            typename BlockValueLoadT::TempStorage value_load;
            typename BlockKeyStoreT::TempStorage key_store;
            typename BlockValueStoreT::TempStorage value_store;
            typename BlockRadixSortT::TempStorage sort;
        } temp_storage;

        KEY_TYPE thread_keys[ITEM_PER_THREAD];
        VALUE_TYPE thread_values[ITEM_PER_THREAD];
        BlockKeyLoadT(temp_storage.key_load).Load(block_keys, thread_keys);
        BlockValueLoadT(temp_storage.value_load).Load(block_values, thread_values);
        __syncthreads();

        BlockRadixSortT(temp_storage.sort).Sort(thread_keys, thread_values);
        __syncthreads();

        BlockKeyStoreT(temp_storage.key_store).Store(block_keys, thread_keys);
        BlockValueStoreT(temp_storage.value_store).Store(block_values, thread_values);
        __syncthreads();

        // step3: evenly re-dispatch KVs to leaf segments
        KEY_TYPE frac = rebalance_width / seg_length;
        KEY_TYPE deno = merge_size;
        for (SIZE_TYPE i = threadIdx.x + block_offset; i < rebalance_width + block_offset; i += blockDim.x) {
            SIZE_TYPE idx = GET_IDX(i, tree_height);
            SIZE_TYPE lane = GET_LANE(i, idx, tree_height);
            keys[idx][lane] = KEY_NONE;
        }
        __syncthreads();
        for (SIZE_TYPE i = threadIdx.x; i < merge_size; i += blockDim.x) {
            SIZE_TYPE seg_idx = (SIZE_TYPE) (frac * i / deno);
            SIZE_TYPE seg_lane = (SIZE_TYPE) (frac * i % deno / frac);
            SIZE_TYPE proj_location = seg_idx * seg_length + seg_lane;

            KEY_TYPE cur_key = block_keys[i];
            VALUE_TYPE cur_value = block_values[i];
            SIZE_TYPE linear_idx = proj_location + block_offset;
            SIZE_TYPE idx = GET_IDX(linear_idx, tree_height);
            SIZE_TYPE lane = GET_LANE(linear_idx, idx, tree_height);
            keys[idx][lane] = cur_key;
            values[idx][lane] = cur_value;

            //addition for csr
            if ((cur_key & DST_AND_TIME_MASK) == DST_AND_TIME_END) {
                SIZE_TYPE cur_row = (SIZE_TYPE) (cur_key >> SRC_SHIFT);
                csr_idx[cur_row + 1] = idx;
                csr_lane[cur_row + 1] = lane;
            }
        }
    }

template<SIZE_TYPE THREAD_PER_BLOCK, SIZE_TYPE ITEM_PER_THREAD>
__device__
void block_redispatch_merge_kernel(KEY_PTR keys[], VALUE_PTR values[], SIZE_TYPE rebalance_width, SIZE_TYPE seg_length,
        SIZE_TYPE merge_size, SIZE_TYPE update_node, KEY_PTR block_keys, VALUE_PTR block_values,
        SIZE_TYPE block_offset, SIZE_TYPE tree_height, SIZE_TYPE *csr_idx, SIZE_TYPE *csr_lane) {

        // step3: evenly re-dispatch KVs to leaf segments
        KEY_TYPE frac = rebalance_width / seg_length;
        KEY_TYPE deno = merge_size;
        for (SIZE_TYPE i = threadIdx.x + block_offset; i < rebalance_width + block_offset; i += blockDim.x) {
            SIZE_TYPE idx = GET_IDX(i, tree_height);
            SIZE_TYPE lane = GET_LANE(i, idx, tree_height);
            keys[idx][lane] = KEY_NONE;
        }
        __syncthreads();
        for (SIZE_TYPE i = threadIdx.x; i < merge_size; i += blockDim.x) {
            SIZE_TYPE seg_idx = (SIZE_TYPE) (frac * i / deno);
            SIZE_TYPE seg_lane = (SIZE_TYPE) (frac * i % deno / frac);
            SIZE_TYPE proj_location = seg_idx * seg_length + seg_lane;

            KEY_TYPE cur_key = block_keys[i];
            VALUE_TYPE cur_value = block_values[i];
            SIZE_TYPE linear_idx = proj_location + block_offset;
            SIZE_TYPE idx = GET_IDX(linear_idx, tree_height);
            SIZE_TYPE lane = GET_LANE(linear_idx, idx, tree_height);
            keys[idx][lane] = cur_key;
            values[idx][lane] = cur_value;

            //addition for csr
            if ((cur_key & DST_AND_TIME_MASK) == DST_AND_TIME_END) {
                SIZE_TYPE cur_row = (SIZE_TYPE) (cur_key >> SRC_SHIFT);
                csr_idx[cur_row + 1] = idx;
                csr_lane[cur_row + 1] = lane;
            }
        }
    }
template<SIZE_TYPE THREAD_PER_BLOCK, SIZE_TYPE ITEM_PER_THREAD>
__device__ 
void mergesmallk(KEY_PTR M, VALUE_PTR Mvalue, SIZE_TYPE merge_size, KEY_TYPE *A, VALUE_TYPE *Avalue, KEY_TYPE startA,SIZE_TYPE lenA,KEY_TYPE *B,VALUE_TYPE* Bvalue,KEY_TYPE startB, SIZE_TYPE lenB){
    for (SIZE_TYPE i = threadIdx.x; i < merge_size; i += blockDim.x) {
      
        int iter =0;
        int a_top,b_top,a_bottom,index,a_i,b_i;
    
        //initialisation des variables pour le tri local
        index = i;
        lenA -= startA;
        lenB -= startB;
        A = &A[startA];
        B = &B[startB];
    
        if (index > lenA ){
    
            b_top = index - lenA; //k[0]
            a_top = lenA;     //k[1]  
        }
        else{
            b_top =  0;        //k[0]
            a_top = index;    //k[1]
        }
    
        a_bottom = b_top;      //P[1]
    
    
    
        if( i < (lenA+lenB) ){  //les threads non concerne ne travaillent pas -> sinon loop infini
            while (true) {
                iter++;
    
                int offset = abs(a_top - a_bottom)/2;
    
                a_i = a_top - offset;     //Q[0] = K[0] + offset;
                b_i = b_top + offset;     //Q[1] = K[1] - offset;
    
                if(  (a_i >= 0) && (b_i <= lenB) && ( (a_i == lenA)  || (b_i == 0) || (A[a_i] > B[b_i-1]) ) ){
    
                    if( (b_i == lenB) || a_i == 0 || A[a_i-1] <= B[b_i]){
    
                        if(a_i < lenA && ( b_i == lenB || A[a_i] <= B[b_i] ) ){
    
                            M[i] = A[a_i];
                            Mvalue[i] = Avalue[a_i];
                        }
                        else{
    
                            M[i] = B[b_i];
                            Mvalue[i] = Bvalue[b_i];
                        }
                        break;
                    }
                    else{
                        a_top = a_i - 1;     // K[1] = b_i - 1;
                        b_top = b_i + 1;     // K[0] = a_i + 1;
                    }
                }
                else{
                    a_bottom = a_i +1;      //P[1] = b_i + 1;
                }
            }
    
        
        }
    }
}
template<SIZE_TYPE THREAD_PER_BLOCK, SIZE_TYPE ITEM_PER_THREAD>
__global__
void block_rebalancing_kernel(SIZE_TYPE seg_length, SIZE_TYPE level, KEY_PTR keys[], VALUE_PTR values[],
        SIZE_TYPE *update_nodes, KEY_TYPE *update_keys, VALUE_TYPE *update_values, SIZE_TYPE *unique_update_nodes,
        SIZE_TYPE *update_offset, SIZE_TYPE lower_bound, SIZE_TYPE upper_bound, SIZE_TYPE tree_height, \
        SIZE_TYPE *csr_idx, SIZE_TYPE *csr_lane, SIZE_TYPE thres) {

    SIZE_TYPE update_id = blockIdx.x;
    SIZE_TYPE update_node = unique_update_nodes[update_id];
    SIZE_TYPE rebalance_width = seg_length << level;
    SIZE_TYPE linear_idx = -1, idx = -1, lane = -1;
    KEY_PTR key;
    VALUE_PTR value;

    __shared__ KEY_TYPE none_keys[ITEM_PER_THREAD];
    __shared__ VALUE_TYPE none_values[ITEM_PER_THREAD];
    if (threadIdx.x == 0) {
	memset(none_keys, -1, sizeof(KEY_TYPE) * ITEM_PER_THREAD);
	memset(none_values, -1, sizeof(VALUE_TYPE) * ITEM_PER_THREAD);
    }
    __syncthreads();

    if (update_node + rebalance_width >= (seg_length << (tree_height + 1))) {
    	rebalance_width -= seg_length;
	upper_bound -= seg_length;
	if (rebalance_width == 0)
		return;
    }
    if (threadIdx.x * ITEM_PER_THREAD >= rebalance_width) {
	key = none_keys;
	value = none_values;
    }
    else {
    	linear_idx = update_node + threadIdx.x * ITEM_PER_THREAD;
    	idx = GET_IDX(linear_idx, tree_height);
    	lane = GET_LANE(linear_idx, idx, tree_height);
    	key = keys[idx] + lane;
    	value = values[idx] + lane;
    }

    // compact
    __shared__ SIZE_TYPE compacted_size;
    __shared__ KEY_TYPE tmp_keys[THREAD_PER_BLOCK * ITEM_PER_THREAD];
    __shared__ VALUE_TYPE tmp_values[THREAD_PER_BLOCK * ITEM_PER_THREAD];
    block_compact_kernel<THREAD_PER_BLOCK, ITEM_PER_THREAD>(key, value, compacted_size, tmp_keys, tmp_values, thres);
    __syncthreads();

    // judge whether fit the density threshold
    SIZE_TYPE interval_a = update_offset[update_id];
    SIZE_TYPE interval_b = update_offset[update_id + 1];
    SIZE_TYPE interval_size = interval_b - interval_a;
    SIZE_TYPE merge_size = compacted_size + interval_size;
    __syncthreads();


    if (lower_bound <= merge_size && merge_size <= upper_bound) {

        __shared__ KEY_TYPE tmp_keys_sort[THREAD_PER_BLOCK * ITEM_PER_THREAD];
        __shared__ VALUE_TYPE tmp_values_sort[THREAD_PER_BLOCK * ITEM_PER_THREAD];
        SIZE_TYPE THREADNUM = THREAD_PER_BLOCK * ITEM_PER_THREAD;
        //printf("THREADNUM %d \n",THREADNUM);
        mergesmallk<THREAD_PER_BLOCK, ITEM_PER_THREAD>(tmp_keys_sort,tmp_values_sort,merge_size,tmp_keys,tmp_values,0,compacted_size,
            update_keys + interval_a, update_values + interval_a,0,interval_size);
            __syncthreads();
           // printf("pass \n");
	// move
       // block_pair_copy_kernel<KEY_TYPE, VALUE_TYPE>(tmp_keys + compacted_size, tmp_values + compacted_size,
               // update_keys + interval_a, update_values + interval_a, interval_size);
       // __syncthreads();

        // set SIZE_NONE for executed update
        for (SIZE_TYPE i = interval_a + threadIdx.x; i < interval_b; i += blockDim.x) {
            update_nodes[i] = SIZE_NONE;
        }
        
        // re-dispatch
       //block_redispatch_kernel<THREAD_PER_BLOCK, ITEM_PER_THREAD>(keys, values, rebalance_width, seg_length,
                //merge_size, update_node, tmp_keys, tmp_values, update_node, tree_height, csr_idx, csr_lane);
        block_redispatch_merge_kernel<THREAD_PER_BLOCK, ITEM_PER_THREAD>(keys, values, rebalance_width, seg_length,
                    merge_size, update_node, tmp_keys_sort, tmp_values_sort, update_node, tree_height, csr_idx, csr_lane);

    }
}




__global__
void copy_compacted_kv(SIZE_TYPE *exscan, KEY_PTR keys[], VALUE_PTR values[], SIZE_TYPE size, KEY_TYPE *tmp_keys,
        VALUE_TYPE *tmp_values, SIZE_TYPE *compacted_size, SIZE_TYPE update_node, SIZE_TYPE tree_height, SIZE_TYPE thres) {

    SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE block_offset = gridDim.x * blockDim.x;
    for (SIZE_TYPE i = global_thread_id; i < size; i += block_offset) {
        if (i == size - 1)
            continue;
        if (exscan[i] != exscan[i + 1]) {
            SIZE_TYPE loc = exscan[i];
            SIZE_TYPE linear_idx = update_node + i;
            SIZE_TYPE idx = GET_IDX(linear_idx, tree_height);
            SIZE_TYPE lane = GET_LANE(linear_idx, idx, tree_height);
            tmp_keys[loc] = keys[idx][lane];
            tmp_values[loc] = values[idx][lane];
        }
    }

    if (0 == global_thread_id) {
        SIZE_TYPE loc = exscan[size - 1];
	   SIZE_TYPE linear_idx = update_node + size - 1;
        SIZE_TYPE idx = GET_IDX(linear_idx, tree_height);
        SIZE_TYPE lane = GET_LANE(linear_idx, idx, tree_height);
        if (keys[idx][lane] == KEY_NONE || (keys[idx][lane] & TIME_MASK) < (KEY_TYPE)thres) {
            *compacted_size = loc;
        } else {
            *compacted_size = loc + 1;
            tmp_keys[loc] = keys[idx][lane];
            tmp_values[loc] = values[idx][lane];
        }
    }
}

__global__
void label_key_whether_none_kernel(SIZE_TYPE *label, KEY_PTR keys[], VALUE_PTR values[], SIZE_TYPE size, SIZE_TYPE update_node,
    SIZE_TYPE tree_height, SIZE_TYPE thres, SIZE_TYPE fuck=0) {
    SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE block_offset = gridDim.x * blockDim.x;
    for (SIZE_TYPE i = global_thread_id + update_node; i < size + update_node; i += block_offset) {
    	SIZE_TYPE idx = GET_IDX(i, tree_height);
    	SIZE_TYPE lane = GET_LANE(i, idx, tree_height);
        label[i - update_node] = (keys[idx][lane] == KEY_NONE || (keys[idx][lane] & TIME_MASK) < (KEY_TYPE)thres) ? 0 : 1;
//if(fuck && (keys[idx][lane]>>SRC_SHIFT)==1224622)
//printf("%u,%u,%u,%llu\n",i,idx,lane,(keys[idx][lane]&DST_MASK)>>DST_SHIFT);
    }
}

/* MODIFIED FROM THE ORIGINAL: was __device__, now __host__, and takes a
 * stream plus pre-allocated CUB scratch.
 *
 * WHY __host__. It called cub::DeviceScan::ExclusiveSum and
 * cudaDeviceSynchronize from inside a kernel, which is CUDA Dynamic
 * Parallelism v1. CUDA 12.0 removed device-side cudaDeviceSynchronize, and
 * CCCL 3 removed CUB's dynamic-parallelism support altogether, so a
 * device-wide CUB algorithm can no longer be invoked from device code by any
 * means, tail launch included. The only place these calls still exist is the
 * host, so that is where they went. Same calls, same order, same arguments.
 *
 * WHY A STREAM AND PRE-ALLOCATED SCRATCH. The caller runs several nodes
 * concurrently, as its grid used to. On the device, cudaDeviceSynchronize
 * waited for one thread's own children; on the host it is a whole-device
 * barrier, and cudaMalloc/cudaFree are implicit device-wide syncs too, so
 * leaving either in place would make the workers serialize on each other and
 * throw away the concurrency the original had. With every launch on the
 * caller's stream, stream ordering already guarantees label before scan
 * before copy, so the interior syncs are not merely moved, they are
 * unnecessary; the caller syncs its own stream once before reading
 * compacted_size.
 *
 * ORIGINAL, for reference:
 *
 * __device__
 * void compact_kernel(SIZE_TYPE size, KEY_PTR keys[], VALUE_PTR values[], SIZE_TYPE *compacted_size,
 *         KEY_TYPE *tmp_keys, VALUE_TYPE *tmp_values, SIZE_TYPE *exscan, SIZE_TYPE *label, SIZE_TYPE update_node,
 *         SIZE_TYPE tree_height, SIZE_TYPE thres) {
 *
 *     SIZE_TYPE THREADS_NUM = 32;
 *     SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, size);
 *     label_key_whether_none_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(label, keys, values, size, update_node, tree_height, thres);
 *     cErr(cudaDeviceSynchronize());
 *
 *     // exscan
 *     void *d_temp_storage = NULL;
 *     size_t temp_storage_bytes = 0;
 *     cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, label, exscan, size));
 *     cErr(cudaDeviceSynchronize());
 *     cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
 *     cErr(cudaDeviceSynchronize());
 *     cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, label, exscan, size));
 *     cErr(cudaDeviceSynchronize());
 *     cErr(cudaFree(d_temp_storage));
 *
 *     // copy compacted kv to tmp, and set the original to none
 *     copy_compacted_kv<<<BLOCKS_NUM, THREADS_NUM>>>(exscan, keys, values, size, tmp_keys, tmp_values, compacted_size, update_node, tree_height, thres);
 *     cErr(cudaDeviceSynchronize());
 * }
 */
__host__
void compact_kernel(SIZE_TYPE size, KEY_PTR keys[], VALUE_PTR values[], SIZE_TYPE *compacted_size,
        KEY_TYPE *tmp_keys, VALUE_TYPE *tmp_values, SIZE_TYPE *exscan, SIZE_TYPE *label, SIZE_TYPE update_node,
        SIZE_TYPE tree_height, SIZE_TYPE thres,
        cudaStream_t stream, void *d_temp_storage, size_t temp_storage_bytes) {

    SIZE_TYPE THREADS_NUM = 32;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, size);
    label_key_whether_none_kernel<<<BLOCKS_NUM, THREADS_NUM, 0, stream>>>(label, keys, values, size, update_node, tree_height, thres);

    // exscan
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, label, exscan, size, stream));

    // copy compacted kv to tmp, and set the original to none
    copy_compacted_kv<<<BLOCKS_NUM, THREADS_NUM, 0, stream>>>(exscan, keys, values, size, tmp_keys, tmp_values, compacted_size, update_node, tree_height, thres);
}

/* MODIFIED FROM THE ORIGINAL: was __global__, now __host__.
 *
 * Launched <<<1,1>>> solely so its single thread could drive child launches
 * and a device-side cub::DeviceScan, neither of which survives CUDA 12; host
 * for the same reason as compact_kernel, which it is a near duplicate of.
 * Body unchanged, including its interior cudaDeviceSynchronize calls, which
 * are legal on the host. Left as a serial routine because it is called once
 * per resize over the whole array, not once per node.
 *
 * ORIGINAL: identical, declared __global__ instead of __host__.
 */
__host__
void get_data_kernel(SIZE_TYPE size, KEY_PTR keys[], VALUE_PTR values[], SIZE_TYPE *compacted_size,
        KEY_TYPE *tmp_keys, VALUE_TYPE *tmp_values, SIZE_TYPE *exscan, SIZE_TYPE *label, SIZE_TYPE update_node,
        SIZE_TYPE tree_height, SIZE_TYPE thres) {

    SIZE_TYPE THREADS_NUM = 32;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, size);
    label_key_whether_none_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(label, keys, values, size, update_node, tree_height, thres);
    cErr(cudaDeviceSynchronize());

    // exscan
    void *d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, label, exscan, size));
    cErr(cudaDeviceSynchronize());
    cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    cErr(cudaDeviceSynchronize());
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, label, exscan, size));
    cErr(cudaDeviceSynchronize());
    cErr(cudaFree(d_temp_storage));

    // copy compacted kv to tmp, and set the original to none
    copy_compacted_kv<<<BLOCKS_NUM, THREADS_NUM>>>(exscan, keys, values, size, tmp_keys, tmp_values, compacted_size, update_node, tree_height, thres);
    cErr(cudaDeviceSynchronize());

}


__global__
void redispatch_kernel(KEY_TYPE *tmp_keys, VALUE_TYPE *tmp_values, KEY_PTR keys[], VALUE_PTR values[],
        SIZE_TYPE update_width, SIZE_TYPE seg_length, SIZE_TYPE merge_size, SIZE_TYPE update_node, SIZE_TYPE tree_height, \
        SIZE_TYPE *csr_idx, SIZE_TYPE *csr_lane) {

    SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE block_offset = gridDim.x * blockDim.x;
    KEY_TYPE frac = update_width / seg_length;
    KEY_TYPE deno = merge_size;

    for (SIZE_TYPE i = global_thread_id; i < merge_size; i += block_offset) {
        SIZE_TYPE seg_idx = (SIZE_TYPE) ((unsigned long long)frac * (unsigned long long)i / deno);
        SIZE_TYPE seg_lane = (SIZE_TYPE) ((unsigned long long)frac * (unsigned long long)i % deno / frac);
        SIZE_TYPE proj_location = seg_idx * seg_length + seg_lane;
        KEY_TYPE cur_key = tmp_keys[i];
        VALUE_TYPE cur_value = tmp_values[i];
        SIZE_TYPE linear_idx = proj_location + update_node;
        SIZE_TYPE idx = GET_IDX(linear_idx, tree_height);
        SIZE_TYPE lane = GET_LANE(linear_idx, idx, tree_height);

        keys[idx][lane] = cur_key;
        values[idx][lane] = cur_value;

        //addition for csr
        if ((cur_key & DST_AND_TIME_MASK) == DST_AND_TIME_END) {
            SIZE_TYPE cur_row = (SIZE_TYPE) (cur_key >> SRC_SHIFT);
            csr_idx[cur_row + 1] = idx;
            csr_lane[cur_row + 1] = lane;
        }
    }
}


__device__ 
void mergeBig_k(KEY_PTR M,VALUE_PTR Mvalue, KEY_TYPE* A,VALUE_TYPE* Avalue, SIZE_TYPE startA,SIZE_TYPE lenA,KEY_TYPE *B,VALUE_TYPE* Bvalue,SIZE_TYPE startB,SIZE_TYPE lenB, SIZE_TYPE startM){
   
    __shared__ KEY_TYPE s_M[1024];
	__shared__ VALUE_TYPE s_M_value[1024];
    SIZE_TYPE i = threadIdx.x; 
    SIZE_TYPE blockId = blockIdx.x;
    SIZE_TYPE iter =0;
    SIZE_TYPE a_top,b_top,a_bottom,index,a_i,b_i;

    //initialisation des variables pour le tri local
    index = i;
    lenA -= startA;
    lenB -= startB;
    A = &A[startA];
    B = &B[startB];

    if (index > lenA ){

        b_top = index - lenA; //k[0]
        a_top = lenA;     //k[1]  
    }
    else{
        b_top =  0;        //k[0]
        a_top = index;    //k[1]
    }

    a_bottom = b_top;      //P[1]



    if( i < (lenA+lenB) ){  //les threads non concerne ne travaillent pas -> sinon loop infini
        while (true) {
            iter++;

            int offset = fabsf(a_top - a_bottom)/2;

            a_i = a_top - offset;     //Q[0] = K[0] + offset;
            b_i = b_top + offset;     //Q[1] = K[1] - offset;

            if(  (a_i >= 0) && (b_i <= lenB) && ( (a_i == lenA)  || (b_i == 0) || (A[a_i] > B[b_i-1]) ) ){

                if( (b_i == lenB) || a_i == 0 || A[a_i-1] <= B[b_i]){

                    if(a_i < lenA && ( b_i == lenB || A[a_i] <= B[b_i] ) ){

                        s_M[i] = A[a_i];
						s_M_value[i] = Avalue[a_i];
						//M[startM + i]= A[a_i];
						//Mvalue[startM + i] = Avalue[a_i];
                    }
                    else{

                        s_M[i] = B[b_i];
						s_M_value[i] = Bvalue[b_i];
						//M[startM + i]= B[b_i];
						//Mvalue[startM + i] = Bvalue[b_i];
						
                    }
                    break;
                }
                else{
                    a_top = a_i - 1;     // K[1] = b_i - 1;
                    b_top = b_i + 1;     // K[0] = a_i + 1;
                }
            }
            else{
                a_bottom = a_i +1;      //P[1] = b_i + 1;
            }
        }

    __syncthreads();
    M[startM + i] = s_M[i];
	Mvalue[startM + i] = s_M_value[i];	
    }

}

__global__ 
void pathBig_k(KEY_PTR M,VALUE_PTR Mvalue, KEY_TYPE* A,VALUE_TYPE* Avalue, SIZE_TYPE lenA,KEY_TYPE *B,VALUE_TYPE* Bvalue,SIZE_TYPE lenB){
    //SIZE_TYPE threadId = threadIdx.x;
    SIZE_TYPE i        =  blockIdx.x;
    SIZE_TYPE a_top,b_top,a_bottom,index,a_i,b_i;
  
    SIZE_TYPE A_start; // startA pour chaque block
    SIZE_TYPE B_start; // startB pour chaque block
  
    A_start = lenA;
    B_start = lenB;


    index = i*1024; //indice de l'ement de M par rapport au nlock (initialisation)

    if (index > lenA){

        b_top = index - lenA; //k[0]
        a_top = lenA;     //k[1]  
    }
    else{

        b_top = 0;        //k[0]
        a_top = index;    //k[1]
    }

    a_bottom = b_top;      //P[1]

    //binary search on diag intersections

    while(true){

        SIZE_TYPE offset = fabsf(a_top - a_bottom)/2;

        a_i = a_top - offset;     //Q[0] = K[0] + offset;
        b_i = b_top + offset;     //Q[1] = K[1] - offset;

         if(  (a_i >= 0) && (b_i <= lenB) && ( (a_i == lenA)  || (b_i == 0) || (A[a_i] > B[b_i-1]) ) ){
            //printf("hello\n");

            if( (b_i == lenB) || a_i == 0 || A[a_i-1] <= B[b_i]){
                A_start = a_i;
                B_start = b_i;
                break;
            }
            else{
                a_top = a_i - 1;     // K[1] = b_i - 1;
                b_top = b_i + 1;     // K[0] = a_i + 1;
            }
        }
        else{
            a_bottom = a_i +1;      //P[1] = b_i + 1;
        }
    }

    __syncthreads();
    mergeBig_k(M,Mvalue,A,Avalue,A_start,lenA,B,Bvalue,B_start,lenB,i*1024);
    
}



// PORTED FROM A KERNEL TO A HOST LOOP FOR CUDA 12.
//
// This was a __global__ launched <<<min(16, unique_update_size), 1>>>, whose
// threads each drove a dependent sequence of child launches separated by
// device-side cudaDeviceSynchronize. CUDA 12 removed that synchronization and
// offers no replacement: a device thread can still launch, but it cannot wait
// and read the result, and every step here reads the previous one
// (*compacted_size decides merge_size, merge_size decides the merge length).
//
// Only nodes wider than 1024 slots come here; narrower ones already go to
// block_rebalancing_kernel, which needs no dynamic parallelism. A level's
// nodes partition the array, so a wide node is one of few, and the widest
// case of all, the root rebuild, is a single node. The serial host loop is
// therefore over a handful of iterations.
//
// The grid was min(16, unique_update_size) single-thread blocks, and that
/* MODIFIED FROM THE ORIGINAL: was a __global__ launched
 * <<<min(16, unique_update_size), 1>>>, now a host function running the same
 * number of workers as host threads. See the block comment above the body for
 * the full reasoning and the original source.
 */
__host__
void rebalancing_kernel(bool skip, SIZE_TYPE unique_update_size, SIZE_TYPE seg_length, SIZE_TYPE level, KEY_PTR keys[], VALUE_PTR values[],
        SIZE_TYPE *update_nodes, KEY_TYPE *update_keys, VALUE_TYPE *update_values,
        SIZE_TYPE *unique_update_nodes, SIZE_TYPE *update_offset, SIZE_TYPE lower_bound, SIZE_TYPE upper_bound,
        SIZE_TYPE tree_height, SIZE_TYPE *csr_idx, SIZE_TYPE *csr_lane, SIZE_TYPE thres,
	SIZE_TYPE *compacted_size, KEY_TYPE *tmp_keys, VALUE_TYPE *tmp_values, SIZE_TYPE *tmp_exscan,
	SIZE_TYPE *tmp_label, KEY_TYPE *tmp_keys_sorted, VALUE_TYPE *tmp_values_sorted,
	SIZE_TYPE num_workers) {

    /* WHY THIS IS NO LONGER A KERNEL.
     *
     * Each of the original's threads drove a dependent sequence of child
     * launches separated by device-side cudaDeviceSynchronize, and every step
     * reads the one before it: compacted_size decides merge_size, merge_size
     * decides the merge length. CUDA 12.0 removed device-side
     * cudaDeviceSynchronize. Tail launch, the CDP2 replacement for the
     * pattern, does not help here either, because the phases themselves call
     * cub::DeviceScan from device code and CCCL 3 removed CUB's dynamic
     * parallelism support, so no device-wide CUB algorithm can be reached
     * from a kernel by any route.
     *
     * WHAT IS PRESERVED. The worker count is the grid width the caller used
     * to pass, one host thread each, so the nodes still proceed concurrently,
     * and each worker takes the scratch slice its block index used to take.
     * A level here can carry eleven thousand nodes, so that concurrency is
     * not incidental. Each worker owns a stream and syncs only that stream,
     * because on the host cudaDeviceSynchronize is a whole-device barrier
     * rather than the one-thread wait it was on the device; with a shared
     * barrier the workers wait on each other and the concurrency is lost,
     * measured at 2 to 3x slower. The CUB scratch is allocated once per
     * worker for the same reason: cudaMalloc and cudaFree are themselves
     * implicit device-wide syncs.
     *
     * update_width and ubound stay per worker, as they were per thread.
     *
     * ORIGINAL, for reference:
     *
     * __global__
     * void rebalancing_kernel(bool skip, SIZE_TYPE unique_update_size, ...) {
     *     SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
     *     SIZE_TYPE block_offset = gridDim.x * blockDim.x;
     *     SIZE_TYPE update_width = seg_length << level;
     *
     *     //get pre allocated tmp memory
     *     compacted_size += blockIdx.x;
     *     tmp_keys += (blockIdx.x * update_width);
     *     tmp_values += (blockIdx.x * update_width);
     *     tmp_exscan += (blockIdx.x * update_width);
     *     tmp_label += (blockIdx.x * update_width);
     *     tmp_keys_sorted += (blockIdx.x * update_width);
     *     tmp_values_sorted += (blockIdx.x * update_width);
     *
     *     for (SIZE_TYPE i = global_thread_id; i < unique_update_size; i += block_offset) {
     *         SIZE_TYPE update_node = unique_update_nodes[i];
     *         ...
     *         compact_kernel(update_width, keys, values, compacted_size, ...);
     *         cErr(cudaDeviceSynchronize());
     *         SIZE_TYPE interval_a = update_offset[i];
     *         SIZE_TYPE interval_b = update_offset[i + 1];
     *         SIZE_TYPE merge_size = (*compacted_size) + interval_size;
     *         ...
     *     }
     * }
     */
    SIZE_TYPE const base_update_width = seg_length << level;

    // MODIFIED FROM THE ORIGINAL: the kernel indexed these device arrays
    // directly. A host loop reads them element by element, so one copy each
    // beats one cudaMemcpy per iteration.
    std::vector<SIZE_TYPE> h_nodes(unique_update_size);
    std::vector<SIZE_TYPE> h_offset(unique_update_size + 1);
    cErr(cudaMemcpy(h_nodes.data(), unique_update_nodes, sizeof(SIZE_TYPE) * unique_update_size,
            cudaMemcpyDeviceToHost));
    cErr(cudaMemcpy(h_offset.data(), update_offset, sizeof(SIZE_TYPE) * (unique_update_size + 1),
            cudaMemcpyDeviceToHost));
    cErr(cudaDeviceSynchronize());

    // MODIFIED FROM THE ORIGINAL: one scan scratch per worker, sized once for
    // the widest node, replacing the cudaMalloc/cudaFree pair that used to sit
    // inside compact_kernel. Those are implicit device-wide syncs and would
    // serialize the workers.
    size_t scan_bytes = 0;
    cErr(cub::DeviceScan::ExclusiveSum(
            (void *)nullptr, scan_bytes, tmp_label, tmp_exscan, base_update_width));
    std::vector<void *> scan_scratch(num_workers, nullptr);
    std::vector<cudaStream_t> streams(num_workers);
    for (SIZE_TYPE w = 0; w < num_workers; ++w) {
        cErr(cudaMalloc(&scan_scratch[w], scan_bytes));
        cErr(cudaStreamCreate(&streams[w]));
    }

    auto worker = [&](SIZE_TYPE wid) {

    // per worker, as they were per thread
    SIZE_TYPE update_width = base_update_width;
    SIZE_TYPE ubound       = upper_bound;
    cudaStream_t stream    = streams[wid];

    // the slice this worker's block index used to take
    SIZE_TYPE *w_compacted_size     = compacted_size + wid;
    KEY_TYPE *w_tmp_keys            = tmp_keys + (wid * base_update_width);
    VALUE_TYPE *w_tmp_values        = tmp_values + (wid * base_update_width);
    SIZE_TYPE *w_tmp_exscan         = tmp_exscan + (wid * base_update_width);
    SIZE_TYPE *w_tmp_label          = tmp_label + (wid * base_update_width);
    KEY_TYPE *w_tmp_keys_sorted     = tmp_keys_sorted + (wid * base_update_width);
    VALUE_TYPE *w_tmp_values_sorted = tmp_values_sorted + (wid * base_update_width);

    for (SIZE_TYPE i = wid; i < unique_update_size; i += num_workers) {
        SIZE_TYPE update_node = h_nodes[i];
    	if (update_node + update_width >= (seg_length << (tree_height + 1))) {
    		update_width -= seg_length;
		ubound -= seg_length;
		if (update_width == 0)
			continue;
    	}

        // compact
        // MODIFIED FROM THE ORIGINAL: on this worker's stream, and the read of
        // compacted_size is an explicit copy because a host loop cannot
        // dereference a device pointer. Stream sync, not device sync, so the
        // other workers are not blocked.
        compact_kernel(update_width, keys, values, w_compacted_size, w_tmp_keys, w_tmp_values, w_tmp_exscan, w_tmp_label, update_node, tree_height, thres,
                stream, scan_scratch[wid], scan_bytes);

        SIZE_TYPE h_compacted_size;
        cErr(cudaMemcpyAsync(&h_compacted_size, w_compacted_size, sizeof(SIZE_TYPE), cudaMemcpyDeviceToHost, stream));
        cErr(cudaStreamSynchronize(stream));

        // judge whether fit the density threshold
        SIZE_TYPE interval_a = h_offset[i];
        SIZE_TYPE interval_b = h_offset[i + 1];
        SIZE_TYPE interval_size = interval_b - interval_a;
        SIZE_TYPE merge_size = h_compacted_size + interval_size;

        if ((lower_bound <= merge_size && merge_size <= ubound)&&(!skip)) {
			/*
            SIZE_TYPE THREADS_NUM = 32;
            SIZE_TYPE BLOCKS_NUM;
			BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, interval_size);
            memcpy_kernel<KEY_TYPE> <<<BLOCKS_NUM, THREADS_NUM>>>(tmp_keys + (*compacted_size),
                    update_keys + interval_a, interval_size);
            memcpy_kernel<VALUE_TYPE> <<<BLOCKS_NUM, THREADS_NUM>>>(tmp_values + (*compacted_size),
                    update_values + interval_a, interval_size);
            cErr(cudaDeviceSynchronize());
			
			cub_sort_key_value(tmp_keys, tmp_values, merge_size, tmp_keys_sorted, tmp_values_sorted, update_node);
			*/
			
			SIZE_TYPE THREADS_NUM = 1024;
            SIZE_TYPE BLOCKS_NUM =  (merge_size - 1) / THREADS_NUM + 1;

			//printf("compacted_size= %d, interval_size= %d, blocs= %d\n",(*compacted_size),interval_size,BLOCKS_NUM);
			//SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, merge_size);
			// MODIFIED FROM THE ORIGINAL: every launch below is on this
			// worker's stream and the interior cudaDeviceSynchronize calls are
			// gone. Stream ordering already guarantees the same sequence, and
			// a whole-device barrier here would block the other workers.
			pathBig_k<<<BLOCKS_NUM, THREADS_NUM, 0, stream>>>(w_tmp_keys_sorted,w_tmp_values_sorted, w_tmp_keys,w_tmp_values, h_compacted_size,update_keys+ interval_a,update_values+ interval_a,interval_size);
			//printf("Pass \n");
			
			THREADS_NUM = 32;
			BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, interval_size);
            // set SIZE_NONE for executed updates
            memset_kernel<SIZE_TYPE> <<<BLOCKS_NUM, THREADS_NUM, 0, stream>>>(update_nodes + interval_a, SIZE_NONE, interval_size);

            // re-dispatch
            BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, update_width);
            level_memset_kernel<KEY_TYPE> <<<BLOCKS_NUM, THREADS_NUM, 0, stream>>>(keys, KEY_NONE, update_width, update_node, tree_height);

            BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, merge_size);
            redispatch_kernel<<<BLOCKS_NUM, THREADS_NUM, 0, stream>>>(w_tmp_keys_sorted, w_tmp_values_sorted, keys, values, update_width, seg_length,
                    merge_size, update_node, tree_height, csr_idx, csr_lane);
            cErr(cudaStreamSynchronize(stream));

        }

    }

    };  // worker

    // MODIFIED FROM THE ORIGINAL: one host thread per former block, so the
    // nodes overlap exactly as the grid's blocks did.
    if (num_workers <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(num_workers);
        for (SIZE_TYPE w = 0; w < num_workers; ++w) pool.emplace_back(worker, w);
        for (auto &t : pool) t.join();
    }

    for (SIZE_TYPE w = 0; w < num_workers; ++w) {
        cErr(cudaStreamDestroy(streams[w]));
        cErr(cudaFree(scan_scratch[w]));
    }
}


__host__
void rebalance_batch(bool skip, SIZE_TYPE level, SIZE_TYPE seg_length, KEY_PTR keys[], VALUE_PTR values[],
        SIZE_TYPE *update_nodes, KEY_TYPE *update_keys, VALUE_TYPE *update_values, SIZE_TYPE update_size,
        SIZE_TYPE *unique_update_nodes, SIZE_TYPE *update_offset, SIZE_TYPE unique_update_size,
        SIZE_TYPE lower_bound, SIZE_TYPE upper_bound, SIZE_TYPE tree_height, SIZE_TYPE *csr_idx,
	SIZE_TYPE *csr_lane, SIZE_TYPE thres, SIZE_TYPE *compacted_size, KEY_TYPE *tmp_keys,
	VALUE_TYPE *tmp_values, SIZE_TYPE *tmp_exscan, SIZE_TYPE *tmp_label, KEY_TYPE *tmp_keys_sorted,
	VALUE_TYPE *tmp_values_sorted) {

    SIZE_TYPE update_width = seg_length << level;
    if (update_width <= 1024) {
        // func pointer for each template
        void (*func_arr[10])(SIZE_TYPE, SIZE_TYPE, KEY_PTR[], VALUE_PTR[], SIZE_TYPE*, KEY_TYPE*, VALUE_TYPE*,
                SIZE_TYPE*, SIZE_TYPE*, SIZE_TYPE, SIZE_TYPE, SIZE_TYPE, SIZE_TYPE*, SIZE_TYPE*, SIZE_TYPE);
        func_arr[0] = block_rebalancing_kernel<2, 1>;
        func_arr[1] = block_rebalancing_kernel<4, 1>;
        func_arr[2] = block_rebalancing_kernel<8, 1>;
        func_arr[3] = block_rebalancing_kernel<16, 1>;
        func_arr[4] = block_rebalancing_kernel<32, 1>;
        func_arr[5] = block_rebalancing_kernel<32, 2>;
        func_arr[6] = block_rebalancing_kernel<32, 4>;
        func_arr[7] = block_rebalancing_kernel<32, 8>;
        func_arr[8] = block_rebalancing_kernel<32, 16>;
        func_arr[9] = block_rebalancing_kernel<32, 32>;

        // operate each tree node by cuda-block
        SIZE_TYPE THREADS_NUM = update_width > 32 ? 32 : update_width;
        SIZE_TYPE BLOCKS_NUM = unique_update_size;

        func_arr[fls(update_width) - 2]<<<BLOCKS_NUM, THREADS_NUM>>>(seg_length, level, keys, values, update_nodes,
                update_keys, update_values, unique_update_nodes, update_offset, lower_bound, upper_bound, tree_height, csr_idx, csr_lane, thres);
    } else {
        // operate each tree node by cub-kernel (dynamic parallelsim)
        SIZE_TYPE BLOCKS_NUM = min(16, unique_update_size);
	if (BLOCKS_NUM * (seg_length << level) > MAX_UPDATE_WIDTH) {
		printf("MAX UPDATE WIDTH AT LEAST %lu\n", BLOCKS_NUM * (seg_length << level));
		return;
	}
	//std::cout<<BLOCKS_NUM<<std::endl;
        // MODIFIED FROM THE ORIGINAL: a host call rather than a launch, and
        // BLOCKS_NUM is passed as the worker count so the concurrency width is
        // the grid width it always was.
        //
        // ORIGINAL:
        // rebalancing_kernel<<<BLOCKS_NUM, 1>>>(skip, unique_update_size, seg_length, level, keys, values, update_nodes, update_keys, update_values, unique_update_nodes, update_offset, lower_bound, upper_bound, tree_height, csr_idx, csr_lane, thres, compacted_size, tmp_keys, tmp_values, tmp_exscan, tmp_label, tmp_keys_sorted, tmp_values_sorted);
        rebalancing_kernel(skip, unique_update_size, seg_length, level, keys, values, update_nodes, update_keys, update_values, unique_update_nodes, update_offset, lower_bound, upper_bound, tree_height, csr_idx, csr_lane, thres, compacted_size, tmp_keys, tmp_values, tmp_exscan, tmp_label, tmp_keys_sorted, tmp_values_sorted, BLOCKS_NUM);
    }
    cErr(cudaDeviceSynchronize());
}

__global__
void item_counting_kernel(KEY_PTR keys[], VALUE_PTR values[], SIZE_TYPE *c_sum, SIZE_TYPE size, SIZE_TYPE tree_height, SIZE_TYPE thres) {
	SIZE_TYPE global_idx = blockDim.x * blockIdx.x + threadIdx.x;

	SIZE_TYPE sum = 0;
	for (int i = global_idx; i < size; i += gridDim.x * blockDim.x) {
		SIZE_TYPE idx = GET_IDX(i, tree_height);
		SIZE_TYPE lane = GET_LANE(i, idx, tree_height);
		if (KEY_NONE != keys[idx][lane] && (keys[idx][lane] & TIME_MASK) >= (KEY_TYPE)thres) {
			++sum;
		}
	}

	/* MODIFIED FROM THE ORIGINAL: __shfl_down became __shfl_down_sync.
	 *
	 * The maskless warp shuffles were removed for sm_70 and above; ptxas
	 * rejects them outright with "Instruction 'shfl' without '.sync' is not
	 * supported on .target sm_70 and higher". The full mask reproduces the
	 * implicit behaviour this reduction assumed, since every lane reaches
	 * here, and it is the same instruction at the same cost.
	 *
	 * ORIGINAL:
	 * sum += __shfl_down(sum,16);
	 * sum += __shfl_down(sum,8);
	 * sum += __shfl_down(sum,4);
	 * sum += __shfl_down(sum,2);
	 * sum += __shfl_down(sum,1);
	 */
	sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
	sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
	sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
	sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
	sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
	if (threadIdx.x % 32 == 0) {
			c_sum[global_idx >> 5] = sum;
	}
	return ;
}

__global__
void level_counting_kernel(KEY_PTR keys, SIZE_TYPE *d_empty_segs, SIZE_TYPE size) {
    SIZE_TYPE global_idx = blockDim.x * blockIdx.x + threadIdx.x;

    for (int i = global_idx; i < size; i += gridDim.x * blockDim.x) {
        SIZE_TYPE sum = (KEY_NONE != keys[i]);
        /* MODIFIED FROM THE ORIGINAL: __shfl_down became __shfl_down_sync;
         * see item_counting_kernel for why.
         *
         * ORIGINAL:
         * sum += __shfl_down(sum,16);
         * sum += __shfl_down(sum,8);
         * sum += __shfl_down(sum,4);
         * sum += __shfl_down(sum,2);
         * sum += __shfl_down(sum,1);
         */
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
        if (threadIdx.x % 32 == 0) {
            if (sum == 0)
                *d_empty_segs = 1;
        }
    }
    return ;
}

__host__
int resize_rpma(RPMA &rpma, DEV_VEC_KEY &update_keys, DEV_VEC_VALUE &update_values, SIZE_TYPE update_size, SIZE_TYPE thres, bool reach_root) {

    SIZE_TYPE item_num_include_none = (rpma.segment_length << (rpma.tree_height + 1)) - rpma.segment_length;
    SIZE_TYPE THREADS_NUM = 32;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, item_num_include_none);
    SIZE_TYPE SUM_SIZE = THREADS_NUM * BLOCKS_NUM / 32;

	SIZE_TYPE *d_sum, *d_compacted_size, compacted_size;
	SIZE_TYPE updated_tree_height = 0;
	SIZE_TYPE tree_size = rpma.segment_length * ((2 << updated_tree_height) - 1);
	
	cErr(cudaMalloc(&d_sum, sizeof(SIZE_TYPE) * SUM_SIZE));
    cErr(cudaMalloc(&d_compacted_size, sizeof(SIZE_TYPE)));
	cErr(cudaMemset(d_sum, 0, sizeof(SIZE_TYPE) * SUM_SIZE));
	
    item_counting_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.levels_value_ptr_array), d_sum, item_num_include_none, rpma.tree_height, thres);
    cErr(cudaDeviceSynchronize());

    void *d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;

    cErr(cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_sum, d_compacted_size, SUM_SIZE));
    cErr(cudaDeviceSynchronize());
    cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    cErr(cudaDeviceSynchronize());
    cErr(cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_sum, d_compacted_size, SUM_SIZE));
    cErr(cudaDeviceSynchronize());

    cErr(cudaMemcpy(&compacted_size, d_compacted_size, sizeof(SIZE_TYPE), cudaMemcpyDeviceToHost));

    cErr(cudaFree(d_temp_storage));
    cErr(cudaFree(d_sum));
    cErr(cudaFree(d_compacted_size));
	cErr(cudaDeviceSynchronize());

    SIZE_TYPE merge_size = compacted_size + update_size;
    SIZE_TYPE original_tree_height = rpma.tree_height;
	//std::cout << "LMerge Size: " <<merge_size<< std::endl;
   
	while (floor(rpma.density_upper_thres_root * tree_size) < merge_size) {
		updated_tree_height += 1;
		tree_size = rpma.segment_length * ((2 << updated_tree_height) - 1);
	}
	if (reach_root) {
		updated_tree_height += 1;
		tree_size = rpma.segment_length * ((2 << updated_tree_height) - 1);
		//return updated_tree_height;
	}
	//if(!rpma.reachroot){
   // assert(original_tree_height != updated_tree_height);}
	//std::cout << "Level Up: " <<updated_tree_height<< std::endl;
    return updated_tree_height;
}


__global__
void up_level_kernel(SIZE_TYPE *update_nodes, SIZE_TYPE update_size, SIZE_TYPE update_width) {
    SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE block_offset = gridDim.x * blockDim.x;

    for (SIZE_TYPE i = global_thread_id; i < update_size; i += block_offset) {
        SIZE_TYPE node = update_nodes[i];
        update_nodes[i] = node & ~update_width;
    }
}

__host__
void up_level_batch(SIZE_TYPE *update_nodes, SIZE_TYPE update_size, SIZE_TYPE update_width) {
    SIZE_TYPE THREADS_NUM = 32;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, update_size);
    up_level_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(update_nodes, update_size, update_width);
    cErr(cudaDeviceSynchronize());
}

void show_rpma(RPMA &rpma) {
    for (int i = 0; i <= rpma.tree_height; ++i) {
        SIZE_TYPE size = rpma.segment_length << i;
        KEY_TYPE *h_keys = new KEY_TYPE[size];
        VALUE_TYPE *h_values = new VALUE_TYPE[size];
        cErr(cudaMemcpy(h_keys, rpma.levels_key_ptr_array[i], sizeof(KEY_TYPE) * size, cudaMemcpyDeviceToHost));
        cErr(cudaMemcpy(h_values, rpma.levels_value_ptr_array[i], sizeof(VALUE_TYPE) * size, cudaMemcpyDeviceToHost));
        std::cout << "level " << i << std::endl;	
        std::cout << "\tnum:\tkey:\tvalue:" << std::endl;
        for (int j = 0; j < size; ++j) {
		if (j % rpma.segment_length == 0)
			std::cout << "\tseg " << j / rpma.segment_length << std::endl;
            // NOTE: MODIFIED, the only place a field width was written out as
            // a literal rather than taken from the masks. The original got
            // the destination by shifting the source field off the top and
            // back down, which needs 64 - SRC_SHIFT to equal DST_SHIFT, true
            // only at the original 22/22/20 widths.
            // ORIGINAL:
            //   std::cout << " \t " << j << " \t " << (h_keys[j]>>SRC_SHIFT)<<"  to  " <<((h_keys[j]<<22)>>SRC_SHIFT)<<"  || " << " \t " << h_values[j] << std::endl;
            std::cout << " \t " << j << " \t " << (h_keys[j]>>SRC_SHIFT)<<"  to  " <<((h_keys[j] & DST_MASK)>>DST_SHIFT)<<"  || " << " \t " << h_values[j] << std::endl;
        }
	std::cout << std::endl;
        delete []h_keys;
        delete []h_values;
    }
}

void alloc_or_del_levels(RPMA &rpma, SIZE_TYPE new_height) {
    //assert(rpma.tree_height != new_height);
    
    for (int i = rpma.tree_height + 1; i <= new_height; ++i) {
        KEY_PTR new_level_keys;
        VALUE_PTR new_level_values;
        cErr(cudaMalloc(&new_level_keys, (sizeof(KEY_TYPE) * rpma.segment_length) << i));
        cErr(cudaMalloc(&new_level_values, (sizeof(VALUE_TYPE) * rpma.segment_length) << i));
        cErr(cudaMemset(new_level_keys, -1, (sizeof(KEY_TYPE) * rpma.segment_length) << i));
        rpma.levels_key_ptr_array[i] = new_level_keys;
        rpma.levels_value_ptr_array[i] = new_level_values;
        cErr(cudaDeviceSynchronize());
    }
    for (int i = new_height + 1; i <= rpma.tree_height; ++i) {
        cErr(cudaFree(rpma.levels_key_ptr_array[i]));
        cErr(cudaFree(rpma.levels_value_ptr_array[i]));
        cErr(cudaDeviceSynchronize());
    }
    rpma.tree_height = new_height;
}

void rebuild_rpma(RPMA &rpma, DEV_VEC_KEY &update_keys, DEV_VEC_VALUE &update_values, SIZE_TYPE new_height, SIZE_TYPE thres, SIZE_TYPE update_size) {
        SIZE_TYPE old_size = rpma.segment_length * ((2 << rpma.tree_height) - 1);
        SIZE_TYPE new_size = rpma.segment_length * ((2 << new_height) - 1);

        KEY_TYPE *d_keys;
        VALUE_TYPE *d_values;
        SIZE_TYPE *d_exscan;
        SIZE_TYPE *d_label;
        SIZE_TYPE *compacted_size;
        KEY_TYPE *tmp_keys_sorted;
        VALUE_TYPE *tmp_values_sorted;

        cErr(cudaMalloc(&d_keys, new_size * sizeof(KEY_TYPE)));
        cErr(cudaMalloc(&tmp_keys_sorted, new_size * sizeof(KEY_TYPE)));
        cErr(cudaMalloc(&d_values, new_size * sizeof(VALUE_TYPE)));
        cErr(cudaMalloc(&tmp_values_sorted, new_size * sizeof(VALUE_TYPE)));
        cErr(cudaMalloc(&d_exscan, old_size * sizeof(SIZE_TYPE)));
        cErr(cudaMalloc(&d_label, old_size * sizeof(SIZE_TYPE)));
        cErr(cudaMalloc(&compacted_size, sizeof(SIZE_TYPE)));
        cErr(cudaDeviceSynchronize());
		//std::cout << "rebuild" << std::endl;
        // MODIFIED FROM THE ORIGINAL: a host call, since the callee is no
        // longer a kernel. See get_data_kernel.
        // ORIGINAL: get_data_kernel<<<1,1>>>(...same arguments...)
        get_data_kernel(old_size, RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.levels_value_ptr_array), compacted_size, d_keys, d_values, d_exscan, d_label, 0, rpma.tree_height, thres);
        cErr(cudaDeviceSynchronize());

        SIZE_TYPE h_compacted_size;
        cErr(cudaMemcpy(&h_compacted_size, compacted_size, sizeof(SIZE_TYPE), cudaMemcpyDeviceToHost));
        SIZE_TYPE merge_size = h_compacted_size + update_size;

        /*******************************************************************************************************************************/
        alloc_or_del_levels(rpma, new_height);
        /*******************************************************************************************************************************/

        SIZE_TYPE THREADS_NUM = 32;
        SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM,SIZE_TYPE(update_size));
        memcpy_kernel<KEY_TYPE> <<<THREADS_NUM, BLOCKS_NUM>>>(d_keys + h_compacted_size, RAW_PTR(update_keys), SIZE_TYPE(update_size));
        cErr(cudaDeviceSynchronize());
        // NOTE/LIMITATION 2026-10-05: upstream copies update_values.size()
        // values, not update_size, so it overruns d_values when the whole
        // payload exceeds new_size - h_compacted_size. Measured on R-MAT s20
        // at the base build (illegal access); left as shipped.
        memcpy_kernel<VALUE_TYPE> <<<THREADS_NUM, BLOCKS_NUM>>>(d_values + h_compacted_size, RAW_PTR(update_values), SIZE_TYPE(update_values.size()));
        cErr(cudaDeviceSynchronize());

        BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, new_size);
        level_memset_kernel<KEY_TYPE> <<<BLOCKS_NUM, THREADS_NUM>>>(RAW_PTR(rpma.levels_key_ptr_array), KEY_NONE, new_size, 0, rpma.tree_height);
        cErr(cudaDeviceSynchronize());
    
        // MODIFIED FROM THE ORIGINAL: a host call, since the callee is no
        // longer a kernel. See global_cub_sort_key_value.
        // ORIGINAL:
        // global_cub_sort_key_value<<<1,1>>>(d_keys, d_values, merge_size, tmp_keys_sorted, tmp_values_sorted, 0);
        global_cub_sort_key_value(d_keys, d_values, merge_size, tmp_keys_sorted, tmp_values_sorted, 0);
        BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, merge_size);       
        redispatch_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(tmp_keys_sorted, tmp_values_sorted, RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.levels_value_ptr_array), new_size, rpma.segment_length,
                        merge_size, 0, rpma.tree_height, RAW_PTR(rpma.csr_idx), RAW_PTR(rpma.csr_lane));
        
        cErr(cudaFree(d_keys));
        cErr(cudaFree(tmp_keys_sorted));
        cErr(cudaFree(d_values));
        cErr(cudaFree(tmp_values_sorted));
        cErr(cudaFree(d_exscan));
        cErr(cudaFree(d_label));
        cErr(cudaFree(compacted_size));
}

void fill_empty_segs(RPMA &rpma, SIZE_TYPE thres) {
    SIZE_TYPE item_num_include_none = (rpma.segment_length << (rpma.tree_height - 1));
    SIZE_TYPE THREADS_NUM = 32;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, item_num_include_none);

    SIZE_TYPE *d_empty_segs;
    SIZE_TYPE empty_segs;
    cErr(cudaMalloc(&d_empty_segs, sizeof(SIZE_TYPE)));
    cErr(cudaMemset(d_empty_segs, 0, sizeof(SIZE_TYPE)));

    //work only for seg_length == 32 
    level_counting_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(rpma.levels_key_ptr_array[rpma.tree_height - 1], d_empty_segs, item_num_include_none);
    cErr(cudaDeviceSynchronize());

    cErr(cudaMemcpy(&empty_segs, d_empty_segs, sizeof(SIZE_TYPE), cudaMemcpyDeviceToHost));
    cErr(cudaFree(d_empty_segs));
    cErr(cudaDeviceSynchronize());

        //empty node detected
    if (empty_segs > 0) {
        SIZE_TYPE size = rpma.segment_length * ((2 << rpma.tree_height) - 1);
        KEY_TYPE *d_keys;
        VALUE_TYPE *d_values;
        SIZE_TYPE *d_exscan;
        SIZE_TYPE *d_label;
        SIZE_TYPE *compacted_size;

        cErr(cudaMalloc(&d_keys, size * sizeof(KEY_TYPE)));
        cErr(cudaMalloc(&d_values, size * sizeof(VALUE_TYPE)));
        cErr(cudaMalloc(&d_exscan, size * sizeof(SIZE_TYPE)));
        cErr(cudaMalloc(&d_label, size * sizeof(SIZE_TYPE)));
        cErr(cudaMalloc(&compacted_size, sizeof(SIZE_TYPE)));
        cErr(cudaDeviceSynchronize());
//std::cout << "fill empty segs" << std::endl;
        // MODIFIED FROM THE ORIGINAL: a host call, since the callee is no
        // longer a kernel. See get_data_kernel.
        // ORIGINAL: get_data_kernel<<<1,1>>>(...same arguments...)
        get_data_kernel(size, RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.levels_value_ptr_array), compacted_size, d_keys, d_values, d_exscan, d_label, 0, rpma.tree_height, thres);
        cErr(cudaDeviceSynchronize());

        SIZE_TYPE h_compacted_size;
        cErr(cudaMemcpy(&h_compacted_size, compacted_size, sizeof(SIZE_TYPE), cudaMemcpyDeviceToHost));

        SIZE_TYPE THREADS_NUM = 32;

        BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, size);
        level_memset_kernel<KEY_TYPE> <<<BLOCKS_NUM, THREADS_NUM>>>(RAW_PTR(rpma.levels_key_ptr_array), KEY_NONE, size, 0, rpma.tree_height);
        cErr(cudaDeviceSynchronize());
              
        BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, h_compacted_size);       
        redispatch_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(d_keys, d_values, RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.levels_value_ptr_array), size, rpma.segment_length, \
		h_compacted_size, 0, rpma.tree_height, RAW_PTR(rpma.csr_idx), RAW_PTR(rpma.csr_lane));
       
        cErr(cudaFree(d_keys));
        cErr(cudaFree(d_values));
        cErr(cudaFree(d_exscan));
        cErr(cudaFree(d_label));
        cErr(cudaFree(compacted_size));
    }
}

__global__
void check_row_offset_kernel(KEY_PTR *keys, SIZE_TYPE *csr_idx, SIZE_TYPE *csr_lane, SIZE_TYPE row_num, SIZE_TYPE tree_height) {
	SIZE_TYPE global_idx = blockDim.x * blockIdx.x + threadIdx.x;

	for (int i = global_idx; i < row_num; i += gridDim.x * blockDim.x) {
		SIZE_TYPE idx = GET_IDX(i, tree_height);
		SIZE_TYPE lane = GET_LANE(i, idx, tree_height);
		KEY_TYPE key = keys[idx][lane];
		SIZE_TYPE src = key >> SRC_SHIFT;
		SIZE_TYPE dst = (key & DST_MASK) >> DST_SHIFT;
		if (src == 1224622)
			printf("%u\n",dst);
	}
}



bool update_rpma(RPMA &rpma, DEV_VEC_KEY &update_keys, DEV_VEC_VALUE &update_values, DEV_VEC_KEY &edgequery, DEV_VEC_VALUE &edgequery_flag, SIZE_TYPE thres) {
	bool levelup=false;
	//int time=0;
	
	//TimeKeeper t1;
	
	
	// step1: sort update keys with values
    thrust::sort_by_key(update_keys.begin(), update_keys.end(), update_values.begin());
    cErr(cudaDeviceSynchronize());
	
    // step2: get leaf node of each update (execute del and mod)
    DEV_VEC_SIZE update_nodes(update_keys.size());
    cErr(cudaDeviceSynchronize());
	//locate_leaf_batch(RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.levels_value_ptr_array), rpma.segment_length, rpma.tree_height,
            		//RAW_PTR(update_keys), RAW_PTR(update_values), update_keys.size(), RAW_PTR(update_nodes));
    locate_leaf_batch_mixed(RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.levels_value_ptr_array), rpma.segment_length, rpma.tree_height,
            RAW_PTR(update_keys), RAW_PTR(update_values), update_keys.size(), RAW_PTR(edgequery), RAW_PTR(edgequery_flag), edgequery.size(),RAW_PTR(update_nodes));
    cErr(cudaDeviceSynchronize());
	
    // step3: extract insertions
    DEV_VEC_SIZE unique_update_nodes(update_keys.size());
    DEV_VEC_SIZE update_offset(update_keys.size() + 1);
    cErr(cudaDeviceSynchronize());
	
    SIZE_TYPE update_size = update_nodes.size();
    SIZE_TYPE unique_node_size = 0;
    compact_insertions(update_nodes, update_keys, update_values, update_size);
	
	/*
	if(rpma.reachroot){
	//TimeKeeper t1;
    SIZE_TYPE original_tree_height = rpma.tree_height;
    SIZE_TYPE updated_tree_height = resize_rpma(rpma, update_keys, update_values, update_size, thres, false);
	//time=t1.checkTime("");
	//std::cout << "resize time,"<< time << std::endl;
	if (updated_tree_height - original_tree_height == 1) {
		std::cout<<"pre level up"<<std::endl;
		levelup=true;
        alloc_or_del_levels(rpma, updated_tree_height);
		fill_empty_segs(rpma, thres);
		locate_leaf_batch(RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.levels_value_ptr_array), rpma.segment_length, rpma.tree_height,
            		RAW_PTR(update_keys), RAW_PTR(update_values), update_size, RAW_PTR(update_nodes));
					rpma.reachroot=false;
		}
	}
	*/
    //remove those invalid(KEY_NONE) and replicate insertions
    compress_insertions_by_node(update_nodes, update_size, unique_update_nodes, update_offset, unique_node_size);
	
    //construct unique_update_nodes, update_offset and unique_node_size by encode and exc
    cErr(cudaDeviceSynchronize());
	
	//time=t1.checkTime("");
	//std::cout << "search time,"<< time << std::endl;
			
	//check_row_offset_kernel<<<256,256>>>(RAW_PTR(rpma.levels_key_ptr_array), NULL, NULL, (64<<rpma.tree_height)-32, rpma.tree_height);

		// step4: rebalance each tree level
		
	bool skip=false;	
	
    for (SIZE_TYPE level = 0; level <= (rpma.tree_height + 1) && update_size; ++level) {
		//std::cout << "level: " <<level<< std::endl;
			
		if(level==4||level==rpma.tree_height/3){
			skip=true;
		}
		if(level==rpma.tree_height/3-1||level==rpma.tree_height+1){
			skip=false;
		}
		//TimeKeeper t4;
        SIZE_TYPE lower_bound = rpma.lower_element[level];
        SIZE_TYPE upper_bound = rpma.upper_element[level];
		//std::cout << "test 1" << std::endl;
        // re-balance

        rebalance_batch(skip, level, rpma.segment_length, RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.levels_value_ptr_array), RAW_PTR(update_nodes),
                RAW_PTR(update_keys), RAW_PTR(update_values), update_size, RAW_PTR(unique_update_nodes),
                RAW_PTR(update_offset), unique_node_size, lower_bound, upper_bound, rpma.tree_height, RAW_PTR(rpma.csr_idx), RAW_PTR(rpma.csr_lane), thres, rpma.compacted_size, rpma.tmp_keys, rpma.tmp_values, rpma.tmp_exscan, rpma.tmp_label, rpma.tmp_keys_sorted, rpma.tmp_values_sorted);
		//std::cout << "test 2" << std::endl;
        // compact
        
            compact_insertions(update_nodes, update_keys, update_values, update_size);
        
		//std::cout << "test 3" << std::endl;
        // up level
        up_level_batch(RAW_PTR(update_nodes), update_size, rpma.segment_length << level);
		//std::cout << "test 4" << std::endl;
		
        // re-compress
        
        compress_insertions_by_node(update_nodes, update_size, unique_update_nodes, update_offset,
                unique_node_size);
        
			//std::cout << "test 5" << std::endl;
		
		if((level==rpma.tree_height+1)&& (update_size==0)){
		//if(level==rpma.tree_height){
		    SIZE_TYPE updated_tree_height = resize_rpma(rpma, update_keys, update_values, update_size, thres, true);
			alloc_or_del_levels(rpma, updated_tree_height);
			levelup=true;
			//std::cout<<"pre level up"<<std::endl;
			//rpma.reachroot=true;
		}
			//time=t1.checkTime("");
		//std::cout << "search time,"<< t4.checkTime("") << std::endl;
	
    }
	
//assert(update_keys.size() == update_size);

    //step 5:
    if (update_size > 0) {
		//std::cout<<"#Update Level: "<< update_size<<std::endl;
        SIZE_TYPE original_tree_height = rpma.tree_height;
		
        SIZE_TYPE updated_tree_height = resize_rpma(rpma, update_keys, update_values, update_size, thres, false);
		rpma.reachroot=false;
		//std::cout<<"level up"<<std::endl;
		levelup=true;
    	if (updated_tree_height < original_tree_height || updated_tree_height - original_tree_height > 1) {
		
            rebuild_rpma(rpma, update_keys, update_values, updated_tree_height, thres, update_size);
			
        } else if (updated_tree_height - original_tree_height == 1){
            	alloc_or_del_levels(rpma, updated_tree_height);

    		locate_leaf_batch(RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.levels_value_ptr_array), rpma.segment_length, rpma.tree_height,
            		RAW_PTR(update_keys), RAW_PTR(update_values), update_size, RAW_PTR(update_nodes));
		
        	compress_insertions_by_node(update_nodes, update_size, unique_update_nodes, update_offset,
                	unique_node_size);

			// step4: rebalance each tree level
			
			
   		for (SIZE_TYPE level = 0; level <= (rpma.tree_height + 1) && update_size; ++level) {
        		SIZE_TYPE lower_bound = rpma.lower_element[level];
        		SIZE_TYPE upper_bound = rpma.upper_element[level];

        		// re-balance
				//std::cout << "b" << (32 << level) << std::endl;
        		rebalance_batch(false,level, rpma.segment_length, RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.levels_value_ptr_array), RAW_PTR(update_nodes), RAW_PTR(update_keys), RAW_PTR(update_values), update_size, RAW_PTR(unique_update_nodes), RAW_PTR(update_offset), unique_node_size, lower_bound, upper_bound, rpma.tree_height, RAW_PTR(rpma.csr_idx), RAW_PTR(rpma.csr_lane), thres, rpma.compacted_size, rpma.tmp_keys, rpma.tmp_values, rpma.tmp_exscan, rpma.tmp_label, rpma.tmp_keys_sorted, rpma.tmp_values_sorted);

        		// compact
        		compact_insertions(update_nodes, update_keys, update_values, update_size);

        		// up level
        		up_level_batch(RAW_PTR(update_nodes), update_size, rpma.segment_length << level);

        		// re-compress
       	 		compress_insertions_by_node(update_nodes, update_size, unique_update_nodes, update_offset,
                		unique_node_size);
   		 }
		assert(update_size == 0);

            if (rpma.tree_height > 0)
                    fill_empty_segs(rpma, thres);
        } else {
            //should never reach here
            assert(0);
        }
    }
    //assert(update_size == 0);
    cErr(cudaDeviceSynchronize());
    return levelup;
//std::cout << 3 << std::endl;
//check_row_offset_kernel<<<256,256>>>(RAW_PTR(rpma.levels_key_ptr_array), NULL, NULL, (64<<rpma.tree_height)-32, rpma.tree_height);
}

void destroy_rpma(RPMA &rpma) {
	for (int i = 0; i <= rpma.tree_height; ++i) {
		cErr(cudaFree(rpma.levels_key_ptr_array[i]));
		cErr(cudaFree(rpma.levels_value_ptr_array[i]));
	}
    cErr(cudaFree(rpma.compacted_size));
    cErr(cudaFree(rpma.tmp_keys));
    cErr(cudaFree(rpma.tmp_values));
    cErr(cudaFree(rpma.tmp_exscan));
    cErr(cudaFree(rpma.tmp_label));
    cErr(cudaFree(rpma.tmp_keys_sorted));
    cErr(cudaFree(rpma.tmp_values_sorted));
}


SIZE_TYPE get_data_rpma(RPMA &rpma, KEY_PTR &h_keys, VALUE_PTR &h_values) {
    	SIZE_TYPE size = rpma.segment_length * ((2 << rpma.tree_height) - 1);

	DEV_VEC_KEY d_keys(size);
	DEV_VEC_VALUE d_values(size);
	DEV_VEC_SIZE d_exscan(size);
	DEV_VEC_SIZE d_label(size);
	SIZE_TYPE *compacted_size;
	cErr(cudaMalloc(&compacted_size, sizeof(SIZE_TYPE)));
    	cErr(cudaDeviceSynchronize());

        // MODIFIED FROM THE ORIGINAL: a host call, since the callee is no
        // longer a kernel. See get_data_kernel.
        // ORIGINAL: get_data_kernel<<<1,1>>>(...same arguments...)
	get_data_kernel(size, RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.levels_value_ptr_array), compacted_size, \
		RAW_PTR(d_keys), RAW_PTR(d_values), RAW_PTR(d_exscan), RAW_PTR(d_label), 0, rpma.tree_height, 0);
    	cErr(cudaDeviceSynchronize());

	SIZE_TYPE h_compacted_size;
	cErr(cudaMemcpy(&h_compacted_size, compacted_size, sizeof(SIZE_TYPE), cudaMemcpyDeviceToHost));

	h_keys = new KEY_TYPE[h_compacted_size];
	h_values = new VALUE_TYPE[h_compacted_size];
	cErr(cudaMemcpy(h_keys, RAW_PTR(d_keys), sizeof(KEY_TYPE) * h_compacted_size, cudaMemcpyDeviceToHost));
	cErr(cudaMemcpy(h_values, RAW_PTR(d_values), sizeof(VALUE_TYPE) * h_compacted_size, cudaMemcpyDeviceToHost));

	cErr(cudaFree(compacted_size));

	return h_compacted_size;
}

__host__
void init_rpma(RPMA &rpma) {

    rpma.levels_key_ptr_array.resize(26);
    rpma.levels_value_ptr_array.resize(26);
    rpma.tree_height = 0;
    rpma.segment_length = 32;

    KEY_PTR level_0_key;
    VALUE_PTR level_0_value;
    cErr(cudaMalloc(&level_0_key, sizeof(KEY_TYPE) * rpma.segment_length));
    cErr(cudaMalloc(&level_0_value, sizeof(VALUE_TYPE) * rpma.segment_length));
    cErr(cudaMemset(level_0_key, -1, sizeof(KEY_TYPE) * rpma.segment_length));
    
    //KEY_TYPE k_max = KEY_MAX;
    //cErr(cudaMemcpy(level_0_key, &k_max, sizeof(KEY_TYPE), cudaMemcpyHostToDevice));

    rpma.levels_key_ptr_array[0] = level_0_key;
    rpma.levels_value_ptr_array[0] = level_0_value;

    recalculate_density(rpma);

	//pre allocate structures for rebalancing_kernel
    cErr(cudaMalloc(&rpma.compacted_size, sizeof(SIZE_TYPE) * 64));
    cErr(cudaMalloc(&rpma.tmp_keys, MAX_UPDATE_WIDTH * sizeof(KEY_TYPE)));
    cErr(cudaMalloc(&rpma.tmp_values, MAX_UPDATE_WIDTH * sizeof(VALUE_TYPE)));
    cErr(cudaMalloc(&rpma.tmp_exscan, MAX_UPDATE_WIDTH * sizeof(SIZE_TYPE)));
    cErr(cudaMalloc(&rpma.tmp_label, MAX_UPDATE_WIDTH * sizeof(SIZE_TYPE)));
    cErr(cudaMalloc(&rpma.tmp_keys_sorted, MAX_UPDATE_WIDTH * sizeof(KEY_TYPE)));
    cErr(cudaMalloc(&rpma.tmp_values_sorted, MAX_UPDATE_WIDTH * sizeof(VALUE_TYPE)));
    cErr(cudaDeviceSynchronize());
	
}

template<typename T>
struct col_idx_none {
    typedef T argument_type;
    typedef T result_type;
    __host__ __device__
    T operator()(const T &x) const {
        return (x << SRC_SHIFT) + DST_AND_TIME_END;
    }
};

__host__
void init_csr_rpma(RPMA &rpma, SIZE_TYPE row_num) {
    rpma.row_num = row_num;
    rpma.csr_idx.resize(row_num + 1, 0);
    rpma.csr_lane.resize(row_num + 1, 0);

    DEV_VEC_KEY row_wall(row_num);
    DEV_VEC_VALUE tmp_value(row_num, 0);
	DEV_VEC_KEY edgequery(row_num);
    DEV_VEC_VALUE edgequery_flag(row_num, 0);
    cErr(cudaDeviceSynchronize());

    thrust::tabulate(row_wall.begin(), row_wall.end(), col_idx_none<KEY_TYPE>());
    init_rpma(rpma);
    cErr(cudaDeviceSynchronize());
	
    update_rpma(rpma, row_wall, tmp_value,edgequery,edgequery_flag, 0);  
}


__global__
void get_nbrlist_len_and_offset_kernel(SIZE_TYPE *query_srcs, SIZE_TYPE *csr_idx, SIZE_TYPE *csr_lane, \
    SIZE_TYPE* nbrlist_len, SIZE_TYPE *offset, SIZE_TYPE size, SIZE_TYPE height) {

    int global_idx = blockDim.x * blockIdx.x + threadIdx.x;
    for (int i = global_idx; i < size; i += (gridDim.x * blockDim.x)) {
        SIZE_TYPE node = query_srcs[i];
        SIZE_TYPE linear_idx1 = node == 0 ? 0 : (GET_LINEAR_IDX(csr_idx[node], csr_lane[node], height) + (csr_lane[node] % 32));
        SIZE_TYPE linear_idx2 = GET_LINEAR_IDX(csr_idx[node + 1], csr_lane[node + 1], height) + (csr_lane[node + 1] % 32);
        nbrlist_len[i] = linear_idx2 - linear_idx1;
    }
    /* MODIFIED FROM THE ORIGINAL: the trailing scan was removed from this
     * kernel and now lives in get_nbrlist_offset below, called by the host
     * straight after this launch.
     *
     * It ran cub::DeviceScan::ExclusiveSum through the device entry points,
     * which CCCL 3 no longer provides, after a device-side
     * cudaDeviceSynchronize that CUDA 12.0 removed. It was also only correct
     * for a single-block launch, since it waited on a grid it was itself part
     * of; as a separate host call it is correct for any launch shape. The
     * arithmetic is identical and the cost is lower, since a host-launched
     * scan replaces a dynamic-parallelism launch preceded by an in-kernel
     * device-wide barrier.
     *
     * ORIGINAL, removed from here:
     *
     *     cudaDeviceSynchronize();
     *
     *     if (global_idx == 0) {
     *         void *d_temp_storage = NULL;
     *         size_t temp_storage_bytes = 0;
     *         cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, nbrlist_len, offset, size + 1));
     *         cErr(cudaDeviceSynchronize());
     *         cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
     *         cErr(cudaDeviceSynchronize());
     *         cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, nbrlist_len, offset, size + 1));
     *         cErr(cudaDeviceSynchronize());
     *         cErr(cudaFree(d_temp_storage));
     *     }
     */
}

// ADDED, NOT IN THE ORIGINAL: holds the scan lifted out of
// get_nbrlist_len_and_offset_kernel above.
__host__
void get_nbrlist_offset(SIZE_TYPE *nbrlist_len, SIZE_TYPE *offset, SIZE_TYPE size) {
    void *d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, nbrlist_len, offset, size + 1));
    cErr(cudaDeviceSynchronize());
    cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    cErr(cudaDeviceSynchronize());
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, nbrlist_len, offset, size + 1));
    cErr(cudaDeviceSynchronize());
    cErr(cudaFree(d_temp_storage));
}

/* NOTE: MODIFIED FROM THE ORIGINAL. One parameter added, `store`, which
 * defaults to true; it guards only the three lines that write into nbr_list
 * and v_list. Every existing caller, query_rpma included, omits it and so
 * compiles to exactly the original kernel.
 *
 * Reason: the scan study reports two numbers per structure, the walk and the
 * walk plus the write, because an analytic such as PageRank enumerates every
 * edge without materialising a list, while the 1-hop primitive is defined as
 * returning one. Without this flag LPMA could only be measured with the write
 * included, which is not comparable with the baselines that can be walked.
 *
 * One consequence, recorded rather than hidden: with `store` false the value
 * array is no longer read, because values are used only in the output here
 * (the liveness test against VALUE_NONE is commented out upstream). The walk
 * therefore touches keys and not payload, which is also what the other
 * baselines' walks do.
 *
 * Original signature ended: KEY_TYPE *constraint, VALUE_PTR v_list
 */
// NOTE: MODIFIED FROM THE ORIGINAL. A `walk_sink` parameter was appended so the
// store-off (walk-only) pass has an observable side effect. With `store=false`
// and no sink the loop produced nothing the kernel wrote anywhere, so the
// compiler eliminated the neighbour loads and the walk timer measured an empty
// kernel (~0.01 ms, impossible throughput). Each thread now accumulates the
// neighbours it visits in a register and writes that sum once to walk_sink,
// which keeps the loads live at the cost of one write per thread rather than
// per edge, so the walk stays cheaper than the materialising store.
// Original signature ended: KEY_TYPE *constraint, VALUE_PTR v_list, bool store = true
__global__
void get_nbrlist_kernel(KEY_PTR keys[], VALUE_PTR values[], SIZE_TYPE *query_srcs, SIZE_TYPE *nbr_list, SIZE_TYPE *nbrlist_offset, \
    SIZE_TYPE *nbrlist_len, SIZE_TYPE *csr_idx, SIZE_TYPE *csr_lane, SIZE_TYPE srcs_num, SIZE_TYPE total_nbrlist_len, SIZE_TYPE tree_height, \
    KEY_TYPE *constraint, VALUE_PTR v_list, bool store = true, SIZE_TYPE *walk_sink = nullptr) {

    SIZE_TYPE global_idx = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE walk_acc = 0;  // MODIFIED: per-thread sink accumulator (walk-only)
    for (SIZE_TYPE i = global_idx; i < total_nbrlist_len; i += (gridDim.x * blockDim.x)) {

        //binary search which node the i-th global edge belongs to
        SIZE_TYPE l = 0, r = srcs_num - 1, mid;
        while (l < r) {
            mid = (l + r + 1) / 2;
            SIZE_TYPE mid_offset = nbrlist_offset[mid];
            if (i > mid_offset)
                l = mid;
            else if (i < mid_offset)
                r = mid - 1;
            else
                break;
        }
        //this condition is impossible
        //while (nbrlist_offset[tmp] == nbrlist_offset[tmp + 1])
           // ++tmp;

        SIZE_TYPE node = (l == r ? l : mid);
        SIZE_TYPE src = query_srcs[node];
        SIZE_TYPE lb = constraint[node] >> 32;
        SIZE_TYPE ub = constraint[node] << 32 >> 32;
        SIZE_TYPE nbr_num = i - nbrlist_offset[node];

        SIZE_TYPE linear_idx = (src == 0 ? 0 : (GET_LINEAR_IDX(csr_idx[src], csr_lane[src], tree_height)) + (csr_lane[src] % 32)) + nbr_num;
        SIZE_TYPE idx = GET_IDX(linear_idx, tree_height);
        SIZE_TYPE lane = GET_LANE(linear_idx, idx, tree_height);

        KEY_TYPE nbr_and_time = keys[idx][lane] & DST_AND_TIME_MASK;
        SIZE_TYPE nbr = (nbr_and_time & DST_MASK) >> DST_SHIFT;
        SIZE_TYPE time = nbr_and_time & TIME_MASK;

        // MODIFIED: the three stores below are guarded by `store`. Original:
        //   if (nbr == NBR_END || (time >= lb && time <= ub)) {
        //           nbr_list[i] = nbr;
        //           v_list[i] = values[idx][lane];
        //   }
        //   else
        //           nbr_list[i] = SIZE_NONE;
        if (nbr == NBR_END || (/*values[idx][lane] != VALUE_NONE &&*/time >= lb && time <= ub)) {
        	if (store) {
        		nbr_list[i] = nbr;
        		v_list[i] = values[idx][lane];
        	}
        	else
        		walk_acc += nbr;  // MODIFIED: keep the load live when not storing
	}
        else if (store)
        	nbr_list[i] = SIZE_NONE;
        else
        	walk_acc += nbr;  // MODIFIED: keep the load live when not storing
    }
    // MODIFIED: one write per thread so the walk-only pass is not dead code.
    if (!store && walk_sink != nullptr)
        walk_sink[global_idx] = walk_acc;
}

__global__
void copy_compacted_nbrlist_kernel(SIZE_TYPE *exscan, SIZE_TYPE *tmp_nbrlist, SIZE_TYPE *nbr_list, \
    SIZE_TYPE *compacted_size, SIZE_TYPE size, VALUE_TYPE *tmp_vlist, VALUE_TYPE *v_list) {

    SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE block_offset = gridDim.x * blockDim.x;
    for (SIZE_TYPE i = global_thread_id; i < size; i += block_offset) {
        if (i == size - 1)
            continue;
        if (exscan[i] != exscan[i + 1]) {
            SIZE_TYPE loc = exscan[i];
            tmp_nbrlist[loc] = nbr_list[i];
	    tmp_vlist[loc] = v_list[i];
        }
    }
    if (0 == global_thread_id) {
        SIZE_TYPE loc = exscan[size - 1];
        if (nbr_list[size - 1] == SIZE_NONE) {
            *compacted_size = loc;
        } else {
            *compacted_size = loc + 1;
            tmp_nbrlist[loc] = nbr_list[size - 1];
	    tmp_vlist[loc] = v_list[size - 1];
        }
    }
}

__global__
void label_edge_whether_none_kernel(SIZE_TYPE *nbr_list, SIZE_TYPE *label, SIZE_TYPE size) {
    SIZE_TYPE global_idx = blockDim.x * blockIdx.x + threadIdx.x;
    for (SIZE_TYPE i = global_idx; i < size; i += (gridDim.x * blockDim.x)) {
        label[i] = (nbr_list[i] == SIZE_NONE ? 0 : 1);
    }
}

__host__
SIZE_TYPE compact_nbrlist(SIZE_TYPE *nbr_list, SIZE_TYPE *nbrlist_offset, SIZE_TYPE *nbrlist_len, \
    SIZE_TYPE *&tmp_nbrlist, SIZE_TYPE total_nbrlist_len, VALUE_TYPE *v_list, VALUE_TYPE *&tmp_vlist) {

    DEV_VEC_SIZE label(total_nbrlist_len), exscan(total_nbrlist_len);

    SIZE_TYPE THREADS_NUM = 256;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, total_nbrlist_len);
    label_edge_whether_none_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(nbr_list, RAW_PTR(label), total_nbrlist_len);
    cErr(cudaDeviceSynchronize());

    void *d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, RAW_PTR(label), RAW_PTR(exscan), total_nbrlist_len));
    cErr(cudaDeviceSynchronize());
    cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    cErr(cudaDeviceSynchronize());
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, RAW_PTR(label), RAW_PTR(exscan), total_nbrlist_len));
    cErr(cudaDeviceSynchronize());
    cErr(cudaFree(d_temp_storage));

    SIZE_TYPE *compacted_size, h_compacted_size;
    cErr(cudaMalloc(&compacted_size, sizeof(SIZE_TYPE)));
    cErr(cudaMalloc(&tmp_nbrlist, sizeof(SIZE_TYPE) * total_nbrlist_len));
    cErr(cudaMalloc(&tmp_vlist, sizeof(VALUE_TYPE) * total_nbrlist_len));
    cErr(cudaDeviceSynchronize());
    copy_compacted_nbrlist_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(RAW_PTR(exscan), tmp_nbrlist, nbr_list, compacted_size, total_nbrlist_len, \
tmp_vlist, v_list);
    cErr(cudaDeviceSynchronize());

    cErr(cudaMemcpy(&h_compacted_size, compacted_size, sizeof(SIZE_TYPE), cudaMemcpyDeviceToHost));
    cErr(cudaFree(compacted_size));

    return h_compacted_size;
}



__host__
void query_rpma(RPMA &rpma, DEV_VEC_SIZE &d_query_srcs, DEV_VEC_KEY &d_query_constraint, \
thrust::host_vector<SIZE_TYPE> &offset, thrust::host_vector<SIZE_TYPE> &len, thrust::host_vector<SIZE_TYPE> &edgelist, thrust::host_vector<VALUE_TYPE> &v_list) {

    SIZE_TYPE srcs_num = d_query_srcs.size();
    thrust::sort_by_key(d_query_srcs.begin(), d_query_srcs.end(), d_query_constraint.begin());
	

    DEV_VEC_SIZE d_nbrlist_len(srcs_num + 2), nbrlist_offset(srcs_num + 2);
    cErr(cudaDeviceSynchronize());

    SIZE_TYPE THREADS_NUM = 32;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, srcs_num);
    get_nbrlist_len_and_offset_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(RAW_PTR(d_query_srcs), RAW_PTR(rpma.csr_idx), RAW_PTR(rpma.csr_lane), \
        RAW_PTR(d_nbrlist_len), RAW_PTR(nbrlist_offset), srcs_num, rpma.tree_height);
    cErr(cudaDeviceSynchronize());
    // ADDED, NOT IN THE ORIGINAL: the scan the kernel above used to run
    // itself through the device CUB entry points. See
    // get_nbrlist_len_and_offset_kernel.
    get_nbrlist_offset(RAW_PTR(d_nbrlist_len), RAW_PTR(nbrlist_offset), srcs_num);


    SIZE_TYPE total_nbrlist_len = nbrlist_offset[srcs_num] + 1;
    DEV_VEC_SIZE nbr_list(total_nbrlist_len);
    DEV_VEC_VALUE nbr_vlist(total_nbrlist_len);
    cErr(cudaDeviceSynchronize());


    THREADS_NUM = 32;
    BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, total_nbrlist_len);
    get_nbrlist_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.levels_value_ptr_array),\
        RAW_PTR(d_query_srcs), RAW_PTR(nbr_list), RAW_PTR(nbrlist_offset), RAW_PTR(d_nbrlist_len), RAW_PTR(rpma.csr_idx), RAW_PTR(rpma.csr_lane),\
        srcs_num, total_nbrlist_len, rpma.tree_height, RAW_PTR(d_query_constraint), RAW_PTR(nbr_vlist));
    cErr(cudaDeviceSynchronize());


    //now filter out NONE nbrs in nbrlist
    SIZE_TYPE *new_nbr_list;
    VALUE_TYPE *new_v_list;
    SIZE_TYPE compacted_size = compact_nbrlist(RAW_PTR(nbr_list), RAW_PTR(nbrlist_offset), \
        RAW_PTR(d_nbrlist_len), new_nbr_list, total_nbrlist_len, RAW_PTR(nbr_vlist), new_v_list);
	cErr(cudaDeviceSynchronize());

    edgelist.resize(compacted_size);
    v_list.resize(compacted_size);
    cErr(cudaMemcpy(RAW_PTR(edgelist), new_nbr_list, sizeof(SIZE_TYPE) * compacted_size, cudaMemcpyDeviceToHost));
    cErr(cudaMemcpy(RAW_PTR(v_list), new_v_list, sizeof(VALUE_TYPE) * compacted_size, cudaMemcpyDeviceToHost));
    cErr(cudaFree(new_nbr_list));
    cErr(cudaFree(new_v_list));

    //for now just do it on cpu
    offset.resize(srcs_num);
    len.resize(srcs_num);
	
    offset[0] = (d_query_srcs[0] != 0);
    SIZE_TYPE i, j;
    for (i = 0, j = (d_query_srcs[0] != 0); i < srcs_num && j < compacted_size; ++j) {
        if (edgelist[j] == NBR_END) {
            offset[i + 1] = j + 1;
            len[i] = j - offset[i];
            ++i;
        }
    }
	//std::cout<< "Src: "<< srcs_num <<" size " <<compacted_size<< std::endl;
    assert(i == srcs_num && j == compacted_size);

}



__global__
void check_edge_kernel(KEY_PTR keys[], SIZE_TYPE *csr_idx, SIZE_TYPE *csr_lane, KEY_PTR edges, SIZE_TYPE *res, \
    SIZE_TYPE edge_num, SIZE_TYPE height) {
    int global_idx = blockDim.x * blockIdx.x + threadIdx.x;
    for (int i = global_idx; i < edge_num; i += (gridDim.x * blockDim.x)) {
        KEY_TYPE edge = edges[i];
        SIZE_TYPE src = edge >> SRC_SHIFT;

        SIZE_TYPE idx_bg = src == 0 ? (GET_IDX(0, height)) : csr_idx[src];
        SIZE_TYPE idx_ed = csr_idx[src + 1];
        SIZE_TYPE lane_bg = src == 0 ? (GET_LANE(0, idx_bg, height)) : csr_lane[src];
        SIZE_TYPE lane_ed = csr_lane[src + 1];

        while(!(idx_bg == idx_ed && lane_bg == lane_ed)) {
            KEY_TYPE key = keys[idx_bg][lane_bg];
            if ((key & ~TIME_MASK) == (edge & ~TIME_MASK))
                res[i] = 1;
            if ((lane_bg % 32) != 31)
                ++lane_bg;
            else {
                SIZE_TYPE linear_idx = GET_LINEAR_IDX(idx_bg, lane_bg, height) + 32;
                idx_bg = GET_IDX(linear_idx, height);
                lane_bg = GET_LANE(linear_idx, idx_bg, height);
            }
        }
    }
}

/*
__host__
void edge_query_rpma(RPMA &rpma, DEV_VEC_KEY &edges, thrust::host_vector<SIZE_TYPE> &res) {

    SIZE_TYPE edge_num = edges.size();

    thrust::sort(edges.begin(), edges.end());

    DEV_VEC_SIZE d_res(edge_num, 0);
    res.resize(edge_num, 0);

    SIZE_TYPE THREADS_NUM = 256;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, edge_num);
    check_edge_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(RAW_PTR(rpma.levels_key_ptr_array), RAW_PTR(rpma.csr_idx), \
        RAW_PTR(rpma.csr_lane), RAW_PTR(edges), RAW_PTR(d_res), edge_num, rpma.tree_height);
    cErr(cudaDeviceSynchronize());

    cErr(cudaMemcpy(RAW_PTR(res), RAW_PTR(d_res), sizeof(SIZE_TYPE) * edge_num, cudaMemcpyDeviceToHost));
}
*/


__global__
void edge_query_kernel(SIZE_TYPE *res, KEY_PTR key_ptrs[], SIZE_TYPE seg_length,
	SIZE_TYPE tree_height, KEY_TYPE *update_keys, SIZE_TYPE update_size) {

    SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE block_offset = gridDim.x * blockDim.x;

    __shared__ KEY_PTR block_key_ptrs[26];
    //__shared__ VALUE_PTR block_value_ptrs[26];
    __shared__ KEY_TYPE levels_key[32 * ((1<<5)-1)];	
    //__shared__ VALUE_TYPE levels_value[32 * ((1<<5)-1)];	

	if (threadIdx.x == 0) {
		int thres = (tree_height > 4 ? 4 : tree_height);
		for (int i = 0; i <= thres; ++i) {
			int offset = (32 << i) - 32;
			memcpy(levels_key + offset, key_ptrs[i], sizeof(KEY_TYPE) * (32 << i));
			//memcpy(levels_value + offset, value_ptrs[i], sizeof(VALUE_TYPE) * (32 << i));
			block_key_ptrs[i] = levels_key + offset;
			//block_value_ptrs[i] = levels_value + offset;
		}
		memcpy(block_key_ptrs + thres + 1, key_ptrs + thres + 1, sizeof(KEY_PTR) * (25 - thres));
		//memcpy(block_value_ptrs + thres + 1, value_ptrs + thres + 1, sizeof(VALUE_PTR) * (25 - thres));
	}

    __syncthreads();

    for (SIZE_TYPE i = global_thread_id; i < update_size; i += block_offset) {
 
        KEY_TYPE key = update_keys[i];
        //VALUE_TYPE value = update_values[i];
    	SIZE_TYPE idx = 0, lane = 0;
    	while(idx < tree_height && KEY_NONE != block_key_ptrs[idx][lane]) {

    		if (block_key_ptrs[idx][lane] > key) {
    			++idx;
    			lane <<= 1;
    			continue;
    		}
    		
    		SIZE_TYPE l = 0, r = seg_length - 1;
    		while(l < r) {
    			SIZE_TYPE mid  = (l + r + 1) >> 1;
    			if (block_key_ptrs[idx][lane + mid] == KEY_NONE)
    				r = mid - 1;
    			else
    				l = mid;
    		}			
    		
    		if (key > block_key_ptrs[idx][lane + l]) {
    			++idx;
                    	lane = (lane << 1) + seg_length;
    		}
            else if(key == block_key_ptrs[idx][lane + l]) {
                res[i] = 1;
            }
    			break;			

    	}
    	//SIZE_TYPE prefix = (seg_length << (tree_height - idx)) - seg_length + (lane << (tree_height - idx + 1));
        //SIZE_TYPE prefix = GET_LINEAR_IDX(idx, lane, tree_height);
        //prefix = handle_del_mod(block_key_ptrs, block_value_ptrs, seg_length, key, value, prefix, idx, lane);
        //leaf[i] = prefix;
    }
}

__host__
void edge_query_batch(SIZE_TYPE *res, KEY_PTR keys[], SIZE_TYPE seg_length,
        SIZE_TYPE tree_height, KEY_TYPE *update_keys, SIZE_TYPE update_size) {

    SIZE_TYPE THREADS_NUM = 256;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, update_size);

    edge_query_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(res, keys, seg_length, tree_height, update_keys, update_size);
    cErr(cudaDeviceSynchronize());
}

bool edge_query_rpma(thrust::host_vector<SIZE_TYPE> &res, RPMA &rpma, DEV_VEC_KEY &update_keys, SIZE_TYPE thres) {
	
    SIZE_TYPE edge_num = update_keys.size();

    //thrust::sort(update_keys.begin(), update_keys.end());

    DEV_VEC_SIZE d_res(edge_num, 0);
    
    res.resize(edge_num, 0);
    cErr(cudaDeviceSynchronize());
	
	
    // step2: get leaf node of each update (execute del and mod)
    //DEV_VEC_SIZE update_nodes(update_keys.size());
    //cErr(cudaDeviceSynchronize());
	
	
    edge_query_batch(RAW_PTR(d_res), RAW_PTR(rpma.levels_key_ptr_array), rpma.segment_length, rpma.tree_height,
            RAW_PTR(update_keys), update_keys.size());
    cErr(cudaDeviceSynchronize());
    cErr(cudaMemcpy(RAW_PTR(res), RAW_PTR(d_res), sizeof(SIZE_TYPE) * edge_num, cudaMemcpyDeviceToHost));
	//std::cout<< " Edge size " <<res.size()<< std::endl;

}

__global__
void copy_compacted_col_idx_kernel(SIZE_TYPE *exscan, KEY_PTR keys[], VALUE_PTR values[], SIZE_TYPE size, \
    SIZE_TYPE *col_index, VALUE_TYPE *tmp_values, SIZE_TYPE tree_height) {

    SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE block_offset = gridDim.x * blockDim.x;
    for (SIZE_TYPE i = global_thread_id; i < size; i += block_offset) {
        if (i == size - 1)
            continue;
        if (exscan[i] != exscan[i + 1]) {
            SIZE_TYPE loc = exscan[i];
            SIZE_TYPE idx = GET_IDX(i, tree_height);
            SIZE_TYPE lane = GET_LANE(i, idx, tree_height);
            SIZE_TYPE nbr = (keys[idx][lane] & DST_MASK) >> DST_SHIFT;
            if (nbr == NBR_END) {
                col_index[loc] = (keys[idx][lane] >> SRC_SHIFT);
                tmp_values[loc] = VALUE_NONE;
            } else {
                col_index[loc] = nbr;
                tmp_values[loc] = values[idx][lane];
            }
        }
    }

    if (0 == global_thread_id) {
        SIZE_TYPE loc = exscan[size - 1];
        SIZE_TYPE linear_idx = size - 1;
        SIZE_TYPE idx = GET_IDX(linear_idx, tree_height);
        SIZE_TYPE lane = GET_LANE(linear_idx, idx, tree_height);
        if (keys[idx][lane] == KEY_NONE) {
            ;
        } else {
            SIZE_TYPE nbr = (keys[idx][lane] & DST_MASK) >> DST_SHIFT;
            if (nbr == NBR_END) {
                col_index[loc] = (keys[idx][lane] >> SRC_SHIFT);
                tmp_values[loc] = VALUE_NONE;
            } else {
                col_index[loc] = nbr;
                tmp_values[loc] = values[idx][lane];
            }
        }
    }
}


__global__
void construct_row_offset_kernel(SIZE_TYPE *row_offset, SIZE_TYPE *col_index, VALUE_TYPE *values, SIZE_TYPE size) {
    SIZE_TYPE global_thread_id = blockDim.x * blockIdx.x + threadIdx.x;
    SIZE_TYPE block_offset = gridDim.x * blockDim.x;
    for (SIZE_TYPE i = global_thread_id; i < size; i += block_offset) {
        if (values[i] == VALUE_NONE) {
            SIZE_TYPE src = col_index[i];
            row_offset[src + 1] = i + 1;
        }
    }
}

__host__
void to_csr_rpma(RPMA &rpma, DEV_VEC_SIZE &row_offset, DEV_VEC_SIZE &col_index) {

    SIZE_TYPE size = (64 << rpma.tree_height) - 32;

    DEV_VEC_SIZE exscan(size);
    DEV_VEC_SIZE label(size);
    cErr(cudaDeviceSynchronize());

    SIZE_TYPE THREADS_NUM = 256;
    SIZE_TYPE BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, size);
    label_key_whether_none_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(RAW_PTR(label), RAW_PTR(rpma.levels_key_ptr_array), \
        RAW_PTR(rpma.levels_value_ptr_array), size, 0, rpma.tree_height, 0);
    cErr(cudaDeviceSynchronize());

    // exscan
    void *d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, RAW_PTR(label), RAW_PTR(exscan), size));
    cErr(cudaDeviceSynchronize());
    cErr(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    cErr(cudaDeviceSynchronize());
    cErr(cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, RAW_PTR(label), RAW_PTR(exscan), size));
    cErr(cudaDeviceSynchronize());
    cErr(cudaFree(d_temp_storage));

    SIZE_TYPE compacted_size = exscan[size - 1] + label[size - 1];

    col_index.resize(compacted_size);
    DEV_VEC_VALUE values(compacted_size);

    THREADS_NUM = 32;
    BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, size);
    copy_compacted_col_idx_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(RAW_PTR(exscan), RAW_PTR(rpma.levels_key_ptr_array), \
        RAW_PTR(rpma.levels_value_ptr_array), size, RAW_PTR(col_index), RAW_PTR(values), rpma.tree_height);
    cErr(cudaDeviceSynchronize());

    row_offset.resize(rpma.row_num + 1);
    row_offset[0] = 0;
    row_offset[rpma.row_num] = compacted_size;

    THREADS_NUM = 32;
    BLOCKS_NUM = CALC_BLOCKS_NUM(THREADS_NUM, compacted_size);
    construct_row_offset_kernel<<<BLOCKS_NUM, THREADS_NUM>>>(RAW_PTR(row_offset), RAW_PTR(col_index), RAW_PTR(values), \
        compacted_size);
    cErr(cudaDeviceSynchronize());
}

