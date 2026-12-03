// Native CUDA counterpart of RMSNorm.shader — keep semantics in lockstep.
// Dispatch: (256, batchSize, 1). Each Y-block normalizes one row.
#include "ComputeOpsShared.h"
#include "RMSNormCommon.cuh"

extern "C" __global__ void cut_main(const CUT_SCALAR_DTYPE_INPUT* __restrict__ x,
                                    const CUT_SCALAR_DTYPE_INPUT* __restrict__ weight,
                                    CUT_SCALAR_DTYPE_INPUT* __restrict__ output,
                                    PushConstants pc) {
    uint tid = threadIdx.x;
    uint row = blockIdx.y;              // Row index (0 for 1D input)
    uint rowOff = row * pc.alignedDim;  // Aligned row offset

#if !CUT_DTYPE_INPUT_IS_HALF
    // Fast path for rows up to 8192 floats (every LLM hidden size here): one
    // pass of float4 loads kept in registers for the normalize step, instead
    // of two passes of scalar loads.
    if (pc.dim % 4u == 0u && pc.dim <= 256u * 4u * 8u) {
        struct __align__(16) F4 { float x, y, z, w; };
        const F4* x4 = reinterpret_cast<const F4*>(x + rowOff);
        const F4* w4 = reinterpret_cast<const F4*>(weight);
        F4* o4 = reinterpret_cast<F4*>(output + rowOff);
        const uint n4 = pc.dim >> 2;
        F4 v[8];
        float ss = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            const uint i = tid + j * 256u;
            if (i < n4) {
                v[j] = x4[i];
                ss += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
            }
        }
        const float scale = rsqrtf(cut_block_sum_broadcast(ss) / (float)pc.dim + pc.eps);
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            const uint i = tid + j * 256u;
            if (i < n4) {
                const F4 w = w4[i];
                o4[i] = F4{v[j].x * scale * w.x, v[j].y * scale * w.y,
                           v[j].z * scale * w.z, v[j].w * scale * w.w};
            }
        }
        return;
    }
#endif

    // Phase 1: sum of squares for this row (float accumulation for all dtypes)
    float localSum = 0.0f;
    for (uint i = tid; i < pc.dim; i += 256u) {
        float val = (float)(x[rowOff + i]);
        localSum += val * val;
    }

    // Phase 2+3: block-wide sum, then the normalization scale (every thread
    // computes the identical value from the broadcast total)
    float sumSquares = cut_block_sum_broadcast(localSum);
    float scale = rsqrtf(sumSquares / (float)pc.dim + pc.eps);

    // Phase 4: apply normalization and weight (weight is shared across rows)
    for (uint i = tid; i < pc.dim; i += 256u) {
        float xVal = (float)(x[rowOff + i]);
        float wVal = (float)(weight[i]);
        output[rowOff + i] = (CUT_SCALAR_DTYPE_INPUT)(xVal * scale * wVal);
    }
}
