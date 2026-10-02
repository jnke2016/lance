#ifndef _CU_STATIC_CCT_INCLUDE_HPP_
#define _CU_STATIC_CCT_INCLUDE_HPP_


#include <stdio.h>
#include <inttypes.h>

#include "utils.hpp"
#include "update.hpp"
#include "cuStinger.hpp"

/* NOTE: MODIFIED FROM THE ORIGINAL. Widened from int32_t, because the
 * accumulator this type holds is SIX TIMES the triangle count and overflows
 * well before the count itself would.
 *
 * devicecuStingerAllTriangles adds |N(src) INTERSECT N(dest)| into
 * outPutTriangles[src] for every neighbour dest of src, so the array sums to
 * six times the number of triangles -- once per directed edge of each
 * triangle, seen from both ends. At R-MAT scale 24, edge factor 16, the count
 * is 1.04e10 and that sum is 6.2e10, which is 29 times int32_t's range. The
 * per-vertex entries are what actually overflow, and on an R-MAT degree
 * distribution they overflow long before the total would be evenly spread:
 * a single hub's entry can carry a large fraction of the whole sum.
 *
 * Overflow here is SILENT. The reduction is a sum of per-vertex values, so a
 * wrapped entry produces a plausible wrong total rather than a failure, and
 * there is no divisor or configuration that would reveal it. It is exactly the
 * class of error --verify exists to catch, and at this scale the host
 * reference is too slow to be the only line of defence.
 *
 * No arithmetic changes, but one signature had to follow. intersectPath in
 * cct.cu declared its accumulator as `int*` while its only caller passes a
 * triangle_t by address, which was well formed only while the two coincided;
 * it is widened there with its own note. Nothing else is width-bound: the
 * shared-memory reduction is a plain += on volatile memory with no shuffle or
 * atomic, and the only sizing that follows from this type is the __shared__
 * s_triangles[1024] in cct.cu, which goes from 4 KiB to 8 KiB per block and
 * stays far inside the limit alongside the 4 KiB firstFound.
 *
 * ORIGINAL:
 *   typedef int32_t triangle_t;
 */
typedef int64_t triangle_t;


void callDeviceAllTriangles(cuStinger& custing,
    triangle_t * const __restrict__ outPutTriangles, const int threads_per_block,
    const int number_blocks, const int shifter, const int thread_blocks, const int blockdim);





#endif
