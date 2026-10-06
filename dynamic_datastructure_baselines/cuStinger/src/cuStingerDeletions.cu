#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include "utils.hpp"
#include "update.hpp"
#include "memoryManager.hpp"
#include "cuStinger.hpp"

using namespace std;

__global__ void deviceEdgeDeletesSweep1(cuStinger* custing, BatchUpdateData* bud,int32_t updatesPerBlock){
	length_t* d_utilized      = custing->dVD->getUsed();
	length_t* d_max           = custing->dVD->getMax();
	cuStinger::cusEdgeData** d_adj = custing->dVD->getAdj();	
	vertexId_t* d_updatesSrc    = bud->getSrc();
	vertexId_t* d_updatesDst    = bud->getDst();
	length_t batchSize          = *(bud->getBatchSize());
	vertexId_t* d_indIncomplete = bud->getIndIncomplete();					

	__shared__ int64_t found[1], research[1];

	int32_t init_pos = blockIdx.x * updatesPerBlock;
	// Updates are processed one at a time	
	for (int32_t i=0; i<updatesPerBlock; i++){
		int32_t pos=init_pos+i;
		if(pos>=batchSize)
			break;
		__syncthreads();

		vertexId_t src = d_updatesSrc[pos],dst = d_updatesDst[pos];
		if(threadIdx.x ==0){
			*found=-1;
			d_indIncomplete[pos]=DELETION_MARKER;
		}
		__syncthreads();

		length_t srcInitSize = d_utilized[src];
		// Checking to see if the edge already exists in the graph. 
		for (length_t e=threadIdx.x; e<srcInitSize && *found==-1; e+=blockDim.x){
			if(d_adj[src]->dst[e]==dst){
				*found=e;
				break;
			}
		}
		__syncthreads();

		length_t last,dupLast;
		vertexId_t prevValCurr, prevValMove,lastVal;
		if(*found!=-1 && threadIdx.x==0){
			prevValCurr = atomicCAS(d_adj[src]->dst + *found,dst,DELETION_MARKER);
			if(prevValCurr!=DELETION_MARKER){
				d_indIncomplete[pos]=*found;
			}
		}
		__syncthreads();
	}
}

// NOTE 2026-10-05 (IPDPS, MAIN ALGORITHM CHANGED): deviceEdgeDeletesSweep2 is
// no longer launched; deviceEdgeDeletesCompact below replaces it. Sweep2 is
// kept, disabled, for reference. It had four defects:
//   1. __syncthreads() inside the scan loop, which threads leave at different
//      iterations (the break): the block deadlocks on this GPU (sm_120), so
//      edgeDeletions never returned.
//   2. The hole was filled with dst[completed] after atomicExch had already
//      written DELETION_MARKER there, so every moved edge was lost.
//   3. The scan started at dst[used], one past the last edge.
//   4. Two blocks deleting from the same vertex race: one can see no live
//      edge above its hole while the other is mid-move, and an edge ends up
//      beyond the new used count (about 2 lost per 32K at R-MAT scale 18).
#if 0
__global__ void deviceEdgeDeletesSweep2(cuStinger* custing, BatchUpdateData* bud,int32_t updatesPerBlock){
	length_t* d_utilized      = custing->dVD->getUsed();
	length_t* d_max           = custing->dVD->getMax();
	cuStinger::cusEdgeData** d_adj = custing->dVD->getAdj();	
	vertexId_t* d_updatesSrc    = bud->getSrc();
	vertexId_t* d_updatesDst    = bud->getDst();
	length_t batchSize          = *(bud->getBatchSize());
	vertexId_t* d_indIncomplete = bud->getIndIncomplete();					

	__shared__ int32_t completed, needRepeat;


	int32_t init_pos = blockIdx.x * updatesPerBlock;
	// Updates are processed one at a time	
	for (int32_t i=0; i<updatesPerBlock; i++){
		int32_t pos=init_pos+i;
		if(pos>=batchSize)
			break;
		__syncthreads();

		if(d_indIncomplete[pos]==DELETION_MARKER){
			continue;
		}
		if(threadIdx.x==0)
			completed=-1;
		needRepeat=1;
		__syncthreads();

		vertexId_t src = d_updatesSrc[pos],dst = d_updatesDst[pos];		
		while(needRepeat==1){
			if(threadIdx.x==0)
				needRepeat=0;
			// Checking to see if the edge already exists in the graph. 
			for (length_t e=d_utilized[src]-threadIdx.x; e>d_indIncomplete[pos] && completed==-1; e-=blockDim.x){
				if(d_adj[src]->dst[e]!=DELETION_MARKER){
					atomicMax(&completed,e);
					break;
				}
				__syncthreads();
			}
			__syncthreads();

			if(completed!=-1 && threadIdx.x==0){
				length_t prevVal = atomicExch(d_adj[src]->dst + completed,DELETION_MARKER);
				if(prevVal!=DELETION_MARKER)
					d_adj[src]->dst[d_indIncomplete[pos]] = d_adj[src]->dst[completed];
				else{
					needRepeat = 1;
					completed = -1;
				}
			}
			__syncthreads();
		}
		if(threadIdx.x==0)
			atomicSub(d_utilized+src,1);
		__syncthreads();
	}
}
#endif

// NOTE 2026-10-05 (IPDPS, MAIN ALGORITHM CHANGED): replaces Sweep2. After
// Sweep1 has marked every deleted slot, each touched vertex is compacted once,
// by the first block to claim it in this call: the live edges are squeezed to
// the front in their existing order, the tail is reset to DELETION_MARKER and
// used is written once. Like Sweep2, only dst is moved.
// Requires blockDim.x == 32: one warp owns a vertex.
__global__ void deviceEdgeDeletesCompact(cuStinger* custing, BatchUpdateData* bud,int32_t updatesPerBlock,
                                         int32_t* d_claim, int32_t epoch){
	length_t* d_utilized      = custing->dVD->getUsed();
	cuStinger::cusEdgeData** d_adj = custing->dVD->getAdj();
	vertexId_t* d_updatesSrc    = bud->getSrc();
	length_t batchSize          = *(bud->getBatchSize());
	vertexId_t* d_indIncomplete = bud->getIndIncomplete();
	vertexId_t const marker     = (vertexId_t)DELETION_MARKER;

	int32_t init_pos = blockIdx.x * updatesPerBlock;
	for (int32_t i=0; i<updatesPerBlock; i++){
		int32_t pos=init_pos+i;
		if(pos>=batchSize)
			break;
		if(d_indIncomplete[pos]==DELETION_MARKER)
			continue;

		vertexId_t src = d_updatesSrc[pos];
		int32_t prev = 0;
		if(threadIdx.x==0)
			prev = atomicExch(d_claim+src, epoch);
		prev = __shfl_sync(0xffffffff, prev, 0);
		if(prev==epoch)
			continue;

		vertexId_t* dst = d_adj[src]->dst;
		length_t used = d_utilized[src];
		length_t out = 0;
		for (length_t base=0; base<used; base+=32){
			length_t e = base+threadIdx.x;
			vertexId_t v = (e<used) ? dst[e] : marker;
			bool keep = (v!=marker);
			uint32_t mask = __ballot_sync(0xffffffff, keep);
			if(keep)
				dst[out + __popc(mask & ((1u<<threadIdx.x)-1u))] = v;
			out += __popc(mask);
			__syncwarp();
		}
		for (length_t e=out+threadIdx.x; e<used; e+=32)
			dst[e]=marker;
		__syncwarp();
		if(threadIdx.x==0)
			d_utilized[src]=out;
	}
}

// Per-vertex claim stamps for deviceEdgeDeletesCompact, kept across calls so
// no reset is needed: a vertex is claimed in a call when its stamp differs
// from that call's epoch.
static int32_t*   s_claim    = nullptr;
static vertexId_t s_claim_nv = 0;
static int32_t    s_epoch    = 0;


void cuStinger::edgeDeletions(BatchUpdate &bu)
{	
	dim3 numBlocks(1, 1);
	int32_t threads=32;
	dim3 threadsPerBlock(threads, 1);
	int32_t updatesPerBlock,dupsPerBlock;
	length_t updateSize,dupInBatch;

	updateSize = *(bu.getHostBUD()->getBatchSize());
	numBlocks.x = ceil((float)updateSize/(float)threads);
	if (numBlocks.x>16000){
		numBlocks.x=16000;
	}	
	updatesPerBlock = ceil(float(updateSize)/float(numBlocks.x));

	deviceEdgeDeletesSweep1<<<numBlocks,threadsPerBlock>>>(this->devicePtr(), bu.getDeviceBUD()->devicePtr(),updatesPerBlock);
	checkLastCudaError("Error in the first delete sweep");

	// NOTE 2026-10-05 (IPDPS, MAIN ALGORITHM CHANGED): compaction replaces
	// Sweep2, see deviceEdgeDeletesCompact. ORIGINAL:
	//   deviceEdgeDeletesSweep2<<<numBlocks,threadsPerBlock>>>(this->devicePtr(), bu.getDeviceBUD()->devicePtr(),updatesPerBlock);
	//   checkLastCudaError("Error in the first delete sweep");
	if (s_claim_nv < nv) {
		if (s_claim != nullptr)
			freeDeviceArray(s_claim);
		s_claim = (int32_t*)allocDeviceArray(nv, sizeof(int32_t));
		cudaMemset(s_claim, 0, sizeof(int32_t) * nv);
		s_claim_nv = nv;
		s_epoch = 0;
	}
	if (++s_epoch <= 0) {
		cudaMemset(s_claim, 0, sizeof(int32_t) * s_claim_nv);
		s_epoch = 1;
	}
	deviceEdgeDeletesCompact<<<numBlocks,threadsPerBlock>>>(this->devicePtr(), bu.getDeviceBUD()->devicePtr(),updatesPerBlock,
	                                                         s_claim, s_epoch);
	checkLastCudaError("Error in the delete compaction");

	// bu.getHostBUD()->copyDeviceToHost(*bu.getDeviceBUD());
	// bu.getHostBUD()->resetIncCount();
	// bu.getDeviceBUD()->resetIncCount();
	// bu.getHostBUD()->resetDuplicateCount();
	// bu.getDeviceBUD()->resetDuplicateCount();
}


	
__global__ void deviceVerifyDeletions(cuStinger* custing, BatchUpdateData* bud,int32_t updatesPerBlock, length_t* updateCounter){
	length_t* d_utilized      = custing->dVD->getUsed();
	length_t* d_max           = custing->dVD->getMax();
	cuStinger::cusEdgeData** d_adj = custing->dVD->getAdj();	
	vertexId_t* d_updatesSrc    = bud->getSrc();
	vertexId_t* d_updatesDst    = bud->getDst();
	length_t batchSize          = *(bud->getBatchSize());
	length_t* d_incCount        = bud->getIncCount();
	vertexId_t* d_indIncomplete = bud->getIndIncomplete();
	length_t* d_indDuplicate    = bud->getIndDuplicate();
	length_t* d_dupCount        = bud->getDuplicateCount();
	length_t* d_dupRelPos       = bud->getDupPosBatch();

	__shared__ int32_t found[1];

	int32_t init_pos = blockIdx.x * updatesPerBlock;

	if (threadIdx.x==0)
		updateCounter[blockIdx.x]=0;
	__syncthreads();

	// Updates are processed one at a time	
	for (int32_t i=0; i<updatesPerBlock; i++){
		int32_t pos=init_pos+i;
		if(pos>=batchSize)
			break;

		vertexId_t src = d_updatesSrc[pos],dst = d_updatesDst[pos];
		length_t srcInitSize = d_utilized[src];
		if(threadIdx.x ==0)
			*found=0;
		__syncthreads();

		// Checking to see if the edge already exists in the graph. 
		for (length_t e=threadIdx.x; e<srcInitSize && *found==0; e+=blockDim.x){
			if(d_adj[src]->dst[e]==dst){
				*found=1;
				break;
			}
		}
		__syncthreads();
	
		if (threadIdx.x==0)
			updateCounter[blockIdx.x]+=*found;
		__syncthreads();
	}
}

bool cuStinger::verifyEdgeDeletions(BatchUpdate &bu){
	dim3 numBlocks(1, 1);
	int32_t threads=32;
	dim3 threadsPerBlock(threads, 1);
	int32_t updatesPerBlock,dupsPerBlock;
	length_t updateSize,dupInBatch;

	updateSize = *(bu.getHostBUD()->getBatchSize());
	numBlocks.x = ceil((float)updateSize/(float)threads);
	if (numBlocks.x>16000){
		numBlocks.x=16000;
	}	
	updatesPerBlock = ceil(float(updateSize)/float(numBlocks.x));

	length_t* devCounter = (length_t*)allocDeviceArray(numBlocks.x,sizeof(length_t));
	deviceVerifyDeletions<<<numBlocks,threadsPerBlock>>>(this->devicePtr(), bu.getDeviceBUD()->devicePtr(),updatesPerBlock,devCounter);
	length_t verified = cuStinger::sumDeviceArray(devCounter, numBlocks.x);

	freeDeviceArray(devCounter);
	
	if (verified==0)
		return true;
	else
		return false;
}

