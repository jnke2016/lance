
#ifndef _CU_STINGER_DEFS_INCLUDE_H_
#define _CU_STINGER_DEFS_INCLUDE_H_

#include <cuda.h>
#include <typeinfo>


// Typedefs for the data types supported inside of cuSTINGER.
typedef int8_t vtype_t;
typedef int8_t etype_t;
typedef int32_t vweight_t; 
typedef int32_t eweight_t; 
typedef int32_t vertexId_t; // If vertexId_t is changed. The DELETION_MARKER should be changed accordingly.
#define DELETION_MARKER UINT32_MAX
typedef vertexId_t length_t;
typedef int32_t timestamp_t;

/* NOTE: MODIFIED FROM THE ORIGINAL. `elements` was `length_t`, which is
 * int32_t, and it is widened here to int64_t in both allocators.
 *
 * BatchUpdateData computes its arena size as an int64_t and then passes
 * it through this parameter, so any batch needing more than 2^31 bytes
 * had the size truncated to a negative int32 before the allocation was
 * even attempted. The arena runs to 24 bytes per batch edge, so this
 * bites past roughly 89M edges.
 *
 * ORIGINAL:
 *   void* allocHostArray(length_t elements,int32_t eleSize);
 *   void* allocDeviceArray(length_t elements,int32_t eleSize);
 */
void* allocHostArray(int64_t elements,int32_t eleSize);
void* allocDeviceArray(int64_t elements,int32_t eleSize);
void freeHostArray(void* array);
void freeDeviceArray(void* array);


// Wrapper functions to NVIDIA's cudaMemcpy. These should be used instead of cudaMemcpy.
/* NOTE: MODIFIED FROM THE ORIGINAL. `elements` was `length_t`, which is
 * int32_t, and it is widened here to int64_t in all four wrappers, for the
 * same reason as the allocators above.
 *
 * BatchUpdateData::copyHostToHost and ::copyHostToDevice pass their int64_t
 * arena size straight through this parameter. A batch needing more than 2^31
 * bytes truncated to a negative int32, which memcpy then read as an enormous
 * size_t and segfaulted inside libc. That was the observed crash: the
 * backtrace showed libc under BatchUpdate::BatchUpdate.
 *
 * ORIGINAL:
 *   void copyArrayHostToHost    (void* hostSrc,  void* hostDst, length_t elements, int32_t eleSize);
 *   void copyArrayHostToDevice  (void* hostSrc,  void* devDst,  length_t elements, int32_t eleSize);
 *   void copyArrayDeviceToHost  (void* devSrc,   void* hostDst, length_t elements, int32_t eleSize);
 *   void copyArrayDeviceToDevice(void* devSrc,   void* devtDst, length_t elements, int32_t eleSize);
 */
void copyArrayHostToHost    (void* hostSrc,  void* hostDst, int64_t elements, int32_t eleSize);
void copyArrayHostToDevice  (void* hostSrc,  void* devDst,  int64_t elements, int32_t eleSize);
void copyArrayDeviceToHost  (void* devSrc,   void* hostDst, int64_t elements, int32_t eleSize);
void copyArrayDeviceToDevice(void* devSrc,   void* devtDst, int64_t elements, int32_t eleSize);


#define CUSTINGER_WARNING(W) std::cout << "cuStinger Warning : " << W << std::endl;
#define CUSTINGER_ERROR(E)   std::cerr << "cuStinger Error   : " << E << std::endl;

#define DEV_CUSTINGER_WARNING(W) printf("cuStinger Warning : %s\n", W);
#define DEV_CUSTINGER_ERROR(E)   printf("cuStinger Error   : %s\n", E);


#endif

