// Native CUDA counterpart of SsmConvState.shader — keep semantics in lockstep.
// Advances SsmConv's rolling state after SsmConvPar processed nTokens inputs:
// the new state holds the last 3 inputs of (old state ++ x), oldest first.
// One thread per channel reads everything it needs before writing.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint nTokens;
    uint channels;
    uint xStride;
    uint xOffset;
    uint stateStride;
};

extern "C" __global__ void cut_main(const float* __restrict__ x,
                                    float* __restrict__ state,
                                    PushConstants pc) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= pc.channels) return;
    float v[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        // Position of new state slot j in the old-state ++ x sequence.
        const int i = (int)pc.nTokens - 3 + j;
        v[j] = i >= 0 ? x[(size_t)i * pc.xStride + pc.xOffset + c]
                      : state[(size_t)(3 + i) * pc.stateStride + c];
    }
    #pragma unroll
    for (int j = 0; j < 3; ++j) state[(size_t)j * pc.stateStride + c] = v[j];
}
