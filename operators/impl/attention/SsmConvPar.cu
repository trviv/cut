// Native CUDA counterpart of SsmConvPar.shader — keep semantics in lockstep.
// Prefill form of SsmConv: the causal conv has no recurrence in its OUTPUTS
// (each is a 4-tap FIR over inputs), so every (token, channel) runs in
// parallel; inputs before the chunk come from the rolling state. The state is
// advanced afterwards by SsmConvState (a separate dispatch, since threads of
// the first tokens still read the old state here).
//   out[t][c] = silu(sum_j w[c][j] * xin(t - 3 + j)),
//   xin(i) = i >= 0 ? x[i * xStride + xOffset + c] : state[3 + i][c]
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
                                    const float* __restrict__ state,
                                    float* __restrict__ outBuf,
                                    PushConstants pc) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint t = blockIdx.y;
    if (c >= pc.channels || t >= pc.nTokens) return;
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = (int)t - 3 + j;
        const float xv = i >= 0 ? x[(size_t)i * pc.xStride + pc.xOffset + c]
                                : state[(size_t)(3 + i) * pc.outStride + c];
        acc = fmaf(weight[c * pc.wStride + j], xv, acc);
    }
    outBuf[(size_t)t * pc.outStride + c] = acc / (1.0f + __expf(-acc));
}
