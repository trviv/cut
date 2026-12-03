// Native CUDA counterpart of ReduceArg.shader (single-workgroup argmax/argmin).
// Hash-aliased across dtypes: must stay pure float, no CUT_DTYPE_* branches.
// Ties resolve to the lowest index, the same rule as the Vulkan shader.
#include "cut_cuda_prelude.cuh"
#include "ComputeOpsShared.h"

#ifndef CUT_SPEC_1
#define CUT_SPEC_1 (OP_REDUCE_ARGMAX)
#endif
static const uint op_enum = CUT_SPEC_1;

struct PushConstants {
    uint numElements;
};

__device__ bool isBetter(float candidate, float current) {
    return op_enum == OP_REDUCE_ARGMAX ? candidate > current : candidate < current;
}

__device__ float worstVal() {
    return op_enum == OP_REDUCE_ARGMAX ? -3.402823466e+38f : 3.402823466e+38f;
}

struct __align__(16) cut_ra_f32x4 { float x, y, z, w; };

// Better value, or equal value at a lower index (deterministic ties).
__device__ __forceinline__ void cutArgTake(float v, uint i, float &bv, uint &bi) {
    if (isBetter(v, bv) || (v == bv && i < bi)) { bv = v; bi = i; }
}

// One 256-thread block (the shader's geometry). Each thread streams float4s
// with 4 loads in flight — the scalar one-load-per-iteration loop took ~78 us
// for a 248K-entry vocabulary — then warp shuffles and an 8-slot fold reduce
// the (value, index) pairs.
extern "C" __global__ void cut_main(const float* __restrict__ dataIn, float* __restrict__ dataOut, PushConstants pc) {
    __shared__ float sharedVal[8];
    __shared__ uint  sharedIdx[8];
    const uint tid = threadIdx.x;

    float bv = worstVal();
    uint bi = 0xffffffffu;
    const uint n4 = pc.numElements >> 2;
    const cut_ra_f32x4* in4 = reinterpret_cast<const cut_ra_f32x4*>(dataIn);
    #pragma unroll 4
    for (uint i = tid; i < n4; i += 256u) {
        const cut_ra_f32x4 v = in4[i];
        cutArgTake(v.x, 4u * i, bv, bi);
        cutArgTake(v.y, 4u * i + 1u, bv, bi);
        cutArgTake(v.z, 4u * i + 2u, bv, bi);
        cutArgTake(v.w, 4u * i + 3u, bv, bi);
    }
    for (uint i = 4u * n4 + tid; i < pc.numElements; i += 256u)
        cutArgTake(dataIn[i], i, bv, bi);

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const uint oi = __shfl_xor_sync(0xffffffffu, bi, o);
        cutArgTake(ov, oi, bv, bi);
    }
    if ((tid & 31u) == 0u) {
        sharedVal[tid >> 5] = bv;
        sharedIdx[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
        for (uint w = 1; w < 8u; ++w) cutArgTake(sharedVal[w], sharedIdx[w], bv, bi);
        dataOut[0] = (float)(bi == 0xffffffffu ? 0u : bi);
    }
}
