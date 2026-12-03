#include "ComputeOpsShared.h"

// Prefill form of SsmConv: the causal conv has no recurrence in its OUTPUTS
// (each is a 4-tap FIR over inputs), so every (token, channel) runs in
// parallel; inputs before the chunk come from the rolling state. The state is
// advanced afterwards by SsmConvState (a separate dispatch, since threads of
// the first tokens still read the old state here).
//   out[t][c] = silu(sum_j w[c][j] * xin(t - 3 + j)),
//   xin(i) = i >= 0 ? x[i * xStride + xOffset + c] : state[3 + i][c]

struct PushConstants {
    uint nTokens;
    uint channels;
    uint xStride;
    uint xOffset;
    uint wStride;
    uint outStride;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] StructuredBuffer<float> weight;
[[vk::binding(2, 0)]] StructuredBuffer<float> state;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> outBuf;

[numthreads(256, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID) {
    uint c = DTid.x;
    uint t = DTid.y;
    if (c >= pc.channels || t >= pc.nTokens) return;
    float acc = 0.0;
    for (int j = 0; j < 4; ++j) {
        int i = int(t) - 3 + j;
        float xv = i >= 0 ? x[uint(i) * pc.xStride + pc.xOffset + c]
                          : state[uint(3 + i) * pc.outStride + c];
        acc += weight[c * pc.wStride + uint(j)] * xv;
    }
    outBuf[t * pc.outStride + c] = acc / (1.0 + exp(-acc));
}
