#include "ComputeOpsShared.h"

// PLE dilated depthwise causal conv + SiLU + residual (qwen4exp); see
// Qw4PleConv.cu.

struct PushConstants {
    uint C;
    uint K;
    uint dil;
    uint H;
    uint xStride;
    uint resStride;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> normed;
[[vk::binding(1, 0)]] StructuredBuffer<float> gated;
[[vk::binding(2, 0)]] StructuredBuffer<float> w;
[[vk::binding(3, 0)]] StructuredBuffer<float> state;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> res;

[numthreads(256, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID) {
    uint c = DTid.x, t = DTid.y;
    if (c >= pc.C) return;
    float acc = 0.0;
    for (uint k = 0; k < pc.K; ++k) {
        int tau = int(t) - int((pc.K - 1u - k) * pc.dil);
        float x = tau >= 0 ? normed[uint(tau) * pc.xStride + c]
                           : state[uint(int(pc.H) + tau) * pc.C + c];
        acc += w[c * pc.K + k] * x;
    }
    float y = acc / (1.0 + exp(-acc));
    res[t * pc.resStride + c] += gated[t * pc.xStride + c] + y;
}
