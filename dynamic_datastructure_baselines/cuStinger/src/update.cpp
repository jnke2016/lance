
#include <cuda_runtime.h>


#include <unordered_map>
#include <algorithm>

#include "utils.hpp"
#include "update.hpp"
#include "memoryManager.hpp"
#include "cuStinger.hpp"

using namespace std;

//----------------
//----------------
//----------------
// BatchUpdateData
//----------------
//----------------
//----------------

/// Constructor for BatchUpdateData. 
/// Responsible for allocating the memory on the device.
BatchUpdateData::BatchUpdateData(length_t batchSize_, bool isHost_, length_t nv_){
	isHost = isHost_;

	/* NOTE: MODIFIED FROM THE ORIGINAL. The arena was THREE BYTES SHORT, and
	 * the shortfall is a constant rather than a function of either argument.
	 *
	 * The size below budgets nv_ entries each for `offsets` and
	 * `vNumDuplicates`, but the carving a few lines down advances `offsets` by
	 * (nv_+1) entries, because deviceUpdatesMerge reads d_off[tid+1] up to
	 * tid == nv_-1 and so needs the extra terminator. Every other term matches
	 * the carving exactly, so allocated minus consumed is 1 - sizeof(length_t)
	 * = -3 for all nv_ and all batchSize_: the last three bytes of
	 * `vNumDuplicates` always lie outside the allocation.
	 *
	 * It goes unnoticed on the unsorted insertion path, which never touches
	 * vNumDuplicates -- deviceUpdatesSweep1 and Sweep2 use indDuplicate
	 * instead -- so only the SORTED path writes out of bounds, via the
	 * atomicAdd in markDuplicates and the accumulation in deviceUpdatesMerge.
	 * Both arenas are affected: the host one overruns malloc's block and the
	 * device one overruns cudaMalloc's, which is why the symptom was an
	 * illegal memory access raised much later, from an unrelated cudaFree, and
	 * why it moved when anything else changed the heap layout.
	 *
	 * ORIGINAL:
	 *   numberBytes = batchSize_* (5 * sizeof(vertexId_t)+ 1* sizeof(length_t)) +
	 *                 4*sizeof (length_t) +
	 *                 nv_ * (2 * sizeof(length_t)) + 1;
	 */
	numberBytes = batchSize_* (5 * sizeof(vertexId_t)+ 1* sizeof(length_t)) + 
                  4*sizeof (length_t) +
                  nv_ * (2 * sizeof(length_t)) + sizeof(length_t) + 1;

	if(isHost){
		mem = (int8_t*)allocHostArray(numberBytes,sizeof(int8_t));
	}
	else{
		mem = (int8_t*)allocDeviceArray(numberBytes,sizeof(int8_t));
	}

	/* NOTE: MODIFIED FROM THE ORIGINAL. `pos` was `length_t`, which is
	 * int32_t, and it is widened here to int64_t.
	 *
	 * The offset accumulator advances six times by batchSize_ * 4 bytes while
	 * carving this arena, so it reaches 24 bytes per batch edge. Past roughly
	 * 89M edges that exceeds int32_t and wraps, giving every pointer after
	 * dupPosBatch a negative offset and segfaulting on first use. The byte
	 * total above is already int64_t. The allocators were a second, separate
	 * defect, fixed in alloc.cu: they took the element count as int32_t, so
	 * the size was truncated before the allocation was even attempted.
	 *
	 * Observed before the change: batches of 51M and 52M edges succeeded,
	 * 103M and 104M crashed, which brackets the 2^31 / 24 boundary exactly.
	 *
	 * ORIGINAL:
	 *   length_t pos=0;
	 */
	int64_t pos=0;
	edgeSrc=(vertexId_t*) (mem + pos); pos+=batchSize_*sizeof(vertexId_t);
	edgeDst=(vertexId_t*) (mem + pos); pos+=batchSize_*sizeof(vertexId_t);
	edgeWeight=(vertexId_t*) (mem + pos); pos+=batchSize_*sizeof(vertexId_t);
	indIncomplete=(vertexId_t*) (mem + pos); pos+=batchSize_*sizeof(vertexId_t);
	indDuplicate=(vertexId_t*) (mem + pos); pos+=batchSize_*sizeof(vertexId_t);
	dupPosBatch=(length_t*) (mem + pos); pos+=batchSize_*sizeof(length_t);

	incCount=(length_t*) (mem + pos); pos+=sizeof(length_t);
	dupCount=(length_t*) (mem + pos); pos+=sizeof(length_t);
	batchSize=(length_t*) (mem + pos); pos+=sizeof(length_t);	
	nv=(length_t*) (mem + pos); pos+=sizeof(length_t);	
	
	offsets=(length_t*) (mem + pos); pos+=(nv_+1)*sizeof(length_t);	
	vNumDuplicates=(length_t*) (mem + pos); pos+=nv_*sizeof(length_t);	

	if(isHost){
		*incCount=0;
		*dupCount=0;
		*batchSize=batchSize_;
		*nv = nv_;
	}
	if(!isHost){
		dPtr=(BatchUpdateData*) allocDeviceArray(1,sizeof(BatchUpdateData));
		copyArrayHostToDevice(this,dPtr,1, sizeof(BatchUpdateData));
	}
}


/// Destructor for BatchUpdateData
/// Frees memory on the host and the device.
BatchUpdateData::~BatchUpdateData(){
	if(isHost){
		freeHostArray(mem);
	}
	else{
		freeDeviceArray(dPtr);
		freeDeviceArray(mem);
	}
}


/// Resets the counter responsible for counting vertices that a new adjaecny list.
void BatchUpdateData::resetIncCount(){
	if(isHost){
		*incCount=0;
	}
	else{
		checkCudaErrors(cudaMemset(incCount,0,sizeof(length_t)));
	}
}

/// Resets the duplicate counters responsible for stating how many duplicates exist within a batch.
void BatchUpdateData::resetDuplicateCount(){
	if(isHost){
		*dupCount=0;
	}
	else{
		checkCudaErrors(cudaMemset(dupCount,0,sizeof(length_t)));
	}
}


/// Copies a batch update from one instance to another - both instances are on the host.
void BatchUpdateData::copyHostToHost(BatchUpdateData &hBUA){
	if (isHost && hBUA.isHost){
		copyArrayHostToHost(hBUA.mem, mem, numberBytes, sizeof(int8_t));
	}
	else{
		CUSTINGER_ERROR(string("Failure to copy host array to host array in ") + string(typeid(*this).name())+ string(". One of the ARRAY is not a host array"));
	}
}

/// Copies a batch update from one instance to another - source batch update is on the host and destiniation is the device.
void BatchUpdateData::copyHostToDevice(BatchUpdateData &hBUA){
	if (!isHost && hBUA.isHost){
		copyArrayHostToDevice(hBUA.mem, mem, numberBytes, sizeof(int8_t));
	}
	else{
		CUSTINGER_ERROR(string("Failure to copy host array to host array in ") + string(typeid(*this).name())+ string(". One of the ARRAY is not a host array"));
	}
}

/// Copies a batch update from one instance to another - source batch update is on the device and destiniation is the host.
void BatchUpdateData::copyDeviceToHost(BatchUpdateData &dBUA){
	if (isHost && !dBUA.isHost){	
		copyArrayDeviceToHost(dBUA.mem, mem, numberBytes, sizeof(int8_t));
	}
	else{
		CUSTINGER_ERROR(string("Failure to copy host array to host array in ") + string(typeid(*this).name())+ string(". One of the ARRAY is not a host array"));
	}
}

/// Copies only the duplicate count field from the device to the host 
void BatchUpdateData::copyDeviceToHostDupCount(BatchUpdateData &dBUD){
	if (isHost && !dBUD.isHost){
		copyArrayDeviceToHost(dBUD.dupCount,dupCount,1,sizeof(length_t));
	}
	else{
		CUSTINGER_ERROR(string("Failure to copy device array to host array in ") + string(typeid(*this).name())+ string(". One array is not the right type"));
	}
}

/// Copies only the duplicate count field from the device to the host 
void BatchUpdateData::copyDeviceToHostIncCount(BatchUpdateData &dBUD)
{
	if (isHost && !dBUD.isHost){
		copyArrayDeviceToHost(dBUD.incCount,incCount,1,sizeof(length_t));
	}
	else{
		CUSTINGER_ERROR(string("Failure to copy device array to host array in ") + string(typeid(*this).name())+ string(". One array is not the right type"));
	}
}


//------------
//------------
//------------
// BatchUpdate
//------------
//------------
//------------


BatchUpdate::BatchUpdate(BatchUpdateData &h_bua){

	if(!h_bua.getisHost()){
		CUSTINGER_ERROR(string(typeid(*this).name()) + string(" expects to receive an update list that is host size"));
	}

	length_t batchSize = *(h_bua.getBatchSize());
	length_t nv = *(h_bua.getNumVertices());

	// Creating one batch update one the host and one on the device.
	// Users will use the host version and we will copy the information to the device without the user needing to it explicitily.
	hData = new BatchUpdateData(batchSize,true, nv);
	dData = new BatchUpdateData(batchSize,false, nv);

	hData->copyHostToHost(h_bua);
	dData->copyHostToDevice(h_bua);

	dPtr=(BatchUpdate*) allocDeviceArray(1,sizeof(BatchUpdate));
	copyArrayHostToDevice(this,dPtr,1, sizeof(BatchUpdate));
}

BatchUpdate::~BatchUpdate(){
	freeDeviceArray(dPtr);

	delete hData;
	delete dData;
}

