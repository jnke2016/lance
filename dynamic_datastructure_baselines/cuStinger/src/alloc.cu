
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <stdio.h>
#include <string.h>

#include "utils.hpp"

using namespace std;


/* NOTE: MODIFIED FROM THE ORIGINAL. `elements` widened from `length_t`
 * (int32_t) to int64_t, and the byte product promoted to int64_t before it
 * reaches malloc or cudaMalloc. See the declaration in cuStingerDefs.hpp for
 * why. Widening the parameter alone is not enough: `eleSize*elements` was an
 * int32 multiplication that wrapped on its own.
 *
 * ORIGINAL:
 *   void* allocHostArray(length_t elements,int32_t eleSize){
 *   	if (elements==0 || eleSize==0)
 *   		return NULL;
 *   	return malloc(eleSize*elements);
 *   }
 *
 *   void* allocDeviceArray(length_t elements,int32_t eleSize){
 *   	int32_t* ptr=NULL;
 *   	if (elements==0 || eleSize==0)
 *   		return NULL;
 *   	checkCudaErrors (cudaMalloc((void **)&ptr,eleSize*elements));
 *   	return ptr;
 *   }
 */
void* allocHostArray(int64_t elements,int32_t eleSize){
	if (elements==0 || eleSize==0)
		return NULL;
	return malloc(static_cast<int64_t>(eleSize)*elements);
}

void* allocDeviceArray(int64_t elements,int32_t eleSize){
	int32_t* ptr=NULL;
	if (elements==0 || eleSize==0)
		return NULL;
	checkCudaErrors (cudaMalloc((void **)&ptr,static_cast<int64_t>(eleSize)*elements));
	return ptr;
}

void freeHostArray(void* array){
	free(array);
}

void freeDeviceArray(void* array){
	checkCudaErrors(cudaFree(array));
}


/* NOTE: MODIFIED FROM THE ORIGINAL. `elements` widened from `length_t`
 * (int32_t) to int64_t and the byte product promoted, in all four wrappers.
 * See the declarations in cuStingerDefs.hpp for why. As with the allocators,
 * widening the parameter alone is not enough: `elements*eleSize` was an
 * int32 multiplication that wrapped on its own.
 *
 * ORIGINAL:
 *   void copyArrayHostToHost(void* hostSrc,  void* hostDst, length_t elements, int32_t eleSize){
 *   	memcpy(hostDst,hostSrc,elements*eleSize);
 *   }
 *
 *   void copyArrayHostToDevice(void* hostSrc, void* devDst, length_t elements, int32_t eleSize){
 *   	checkCudaErrors(cudaMemcpy(devDst,hostSrc,elements*eleSize,cudaMemcpyHostToDevice));
 *   }
 *
 *   void copyArrayDeviceToHost(void* devSrc, void* hostDst, length_t elements, int32_t eleSize){
 *   	checkCudaErrors(cudaMemcpy(hostDst,devSrc,elements*eleSize,cudaMemcpyDeviceToHost));
 *   }
 *
 *   void copyArrayDeviceToDevice(void* devSrc, void* devDst, length_t elements, int32_t eleSize){
 *   	checkCudaErrors(cudaMemcpy(devDst,devSrc,elements*eleSize,cudaMemcpyDeviceToDevice));
 *   }
 */
void copyArrayHostToHost(void* hostSrc,  void* hostDst, int64_t elements, int32_t eleSize){
	memcpy(hostDst,hostSrc,elements*static_cast<int64_t>(eleSize));
}

void copyArrayHostToDevice(void* hostSrc, void* devDst, int64_t elements, int32_t eleSize){
	checkCudaErrors(cudaMemcpy(devDst,hostSrc,elements*static_cast<int64_t>(eleSize),cudaMemcpyHostToDevice));
}

void copyArrayDeviceToHost(void* devSrc, void* hostDst, int64_t elements, int32_t eleSize){
	checkCudaErrors(cudaMemcpy(hostDst,devSrc,elements*static_cast<int64_t>(eleSize),cudaMemcpyDeviceToHost));
}

void copyArrayDeviceToDevice(void* devSrc, void* devDst, int64_t elements, int32_t eleSize){
	checkCudaErrors(cudaMemcpy(devDst,devSrc,elements*static_cast<int64_t>(eleSize),cudaMemcpyDeviceToDevice));
}


//Note: Times are returned in seconds
void start_clock(cudaEvent_t &start, cudaEvent_t &end)
{
    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&end));
    checkCudaErrors(cudaEventRecord(start,0));
}

float end_clock(cudaEvent_t &start, cudaEvent_t &end)
{
    float time;
    checkCudaErrors(cudaEventRecord(end,0));
    checkCudaErrors(cudaEventSynchronize(end));
    checkCudaErrors(cudaEventElapsedTime(&time,start,end));
    checkCudaErrors(cudaEventDestroy(start));
    checkCudaErrors(cudaEventDestroy(end));

    return time/(float)1000;
}

