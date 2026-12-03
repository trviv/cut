#include "ComputeOpsShared.h"

// Split-K decode attention, pass 2 of 2: merge AttentionSplit's NSPLIT
// partials per head. With M = max_s m_s and w_s = exp(m_s - M):
//   out[h][d] = sum_s w_s * acc_s[d] / sum_s w_s * l_s

#define NSPLIT 8

struct PushConstants {
    uint headDim;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> partial;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> dataOut;

[numthreads(256, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint tid = GTid.x;
    uint h = Gid.x;
    if (tid >= pc.headDim) return;
    uint stride = pc.headDim + 2;
    uint base = h * NSPLIT * stride;
    float M = -1e30;
    for (uint s = 0; s < NSPLIT; ++s) {
        M = max(M, partial[base + s * stride]);
    }
    float L = 0.0;
    float acc = 0.0;
    for (uint s2 = 0; s2 < NSPLIT; ++s2) {
        float w = exp(partial[base + s2 * stride] - M);
        L += w * partial[base + s2 * stride + 1];
        acc += w * partial[base + s2 * stride + 2 + tid];
    }
    dataOut[h * pc.headDim + tid] = acc / L;
}
