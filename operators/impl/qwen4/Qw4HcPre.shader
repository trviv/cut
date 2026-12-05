#include "ComputeOpsShared.h"

// Hyper-connection stream mix (qwen4exp); see Qw4HcPre.cu.
// out[t][i] = sum_s xn[t][s][i] * sigmoid(gate[t][s][i]).

struct PushConstants {
    uint D;
    uint hc;
    uint xnStride;
    uint gateStride;
    uint outStride;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> xn;
[[vk::binding(1, 0)]] StructuredBuffer<float> gate;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> outB;

[numthreads(256, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID) {
    uint i = DTid.x, t = DTid.y;
    if (i >= pc.D) return;
    float acc = 0.0;
    for (uint s = 0; s < pc.hc; ++s)
        acc += xn[t * pc.xnStride + s * pc.D + i] /
               (1.0 + exp(-gate[t * pc.gateStride + s * pc.D + i]));
    outB[t * pc.outStride + i] = acc;
}
