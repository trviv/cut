// Native CUDA counterpart of SsmConv.shader — keep semantics in lockstep.
// Causal depthwise conv1d (kernel 4) over a rolling state, then SiLU. One
// thread per channel walks the tokens in order; see the shader for layout.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint nTokens;
    uint channels;
    uint xStride;
    uint xOffset;
    uint wStride;
    uint outStride;
};

extern "C" __global__ void cut_main(const float* __restrict__ x,
                                    const float* __restrict__ weight,
                                    float* __restrict__ state,
                                    float* __restrict__ outBuf,
                                    PushConstants pc) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= pc.channels) return;

    float h0 = state[0 * pc.outStride + c];
    float h1 = state[1 * pc.outStride + c];
    float h2 = state[2 * pc.outStride + c];
    float w0 = weight[c * pc.wStride + 0];
    float w1 = weight[c * pc.wStride + 1];
    float w2 = weight[c * pc.wStride + 2];
    float w3 = weight[c * pc.wStride + 3];

    for (uint t = 0; t < pc.nTokens; ++t) {
        float xv = x[(size_t)t * pc.xStride + pc.xOffset + c];
        float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xv;
        outBuf[(size_t)t * pc.outStride + c] = acc / (1.0f + expf(-acc));
        h0 = h1;
        h1 = h2;
        h2 = xv;
    }

    state[0 * pc.outStride + c] = h0;
    state[1 * pc.outStride + c] = h1;
    state[2 * pc.outStride + c] = h2;
}
