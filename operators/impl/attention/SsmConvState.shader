#include "ComputeOpsShared.h"

// Advances SsmConv's rolling state after SsmConvPar processed nTokens inputs:
// the new state holds the last 3 inputs of (old state ++ x), oldest first.
// One thread per channel reads everything it needs before writing.

struct PushConstants {
    uint nTokens;
    uint channels;
    uint xStride;
    uint xOffset;
    uint stateStride;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> state;

[numthreads(256, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID) {
    uint c = DTid.x;
    if (c >= pc.channels) return;
    float v[3];
    for (int j = 0; j < 3; ++j) {
        int i = int(pc.nTokens) - 3 + j;
        v[j] = i >= 0 ? x[uint(i) * pc.xStride + pc.xOffset + c]
                      : state[uint(3 + i) * pc.stateStride + c];
    }
    for (int j2 = 0; j2 < 3; ++j2) {
        state[uint(j2) * pc.stateStride + c] = v[j2];
    }
}
