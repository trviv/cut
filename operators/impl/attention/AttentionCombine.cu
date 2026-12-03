// Native CUDA counterpart of AttentionCombine.shader — keep semantics in lockstep.
// Split-K decode attention, pass 2 of 2: merge AttentionSplit's NSPLIT
// partials per head. With M = max_s m_s and w_s = exp(m_s - M):
//   out[h][d] = sum_s w_s * acc_s[d] / sum_s w_s * l_s
#include "ComputeOpsShared.h"

#define NSPLIT 8

struct PushConstants {
    uint headDim;
};

extern "C" __global__ void cut_main(const float* __restrict__ partial,
                                    float* __restrict__ dataOut,
                                    PushConstants pc) {
    const uint tid = threadIdx.x;
    const uint h = blockIdx.x;
    if (tid >= pc.headDim) return;
    const uint stride = pc.headDim + 2;
    const size_t base = (size_t)h * NSPLIT * stride;
    float M = -1e30f;
    #pragma unroll
    for (uint s = 0; s < NSPLIT; ++s) M = fmaxf(M, partial[base + s * stride]);
    float L = 0.0f, acc = 0.0f;
    #pragma unroll
    for (uint s = 0; s < NSPLIT; ++s) {
        const float w = __expf(partial[base + s * stride] - M);
        L = fmaf(w, partial[base + s * stride + 1], L);
        acc = fmaf(w, partial[base + s * stride + 2 + tid], acc);
    }
    dataOut[h * pc.headDim + tid] = acc / L;
}
