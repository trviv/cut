#include "ComputeOpsShared.h"

// Rolls an H-row conv history forward by T rows of x; see Qw4ConvHist.cu.
// H must be at most 16.

struct PushConstants {
    uint C;
    uint T;
    uint H;
    uint xStride;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> state;

[numthreads(256, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID) {
    uint c = DTid.x;
    if (c >= pc.C) return;
    float v[16];
    for (uint j = 0; j < 16u; ++j) {
        v[j] = 0.0;
        if (j < pc.H) {
            uint src = j + pc.T;
            v[j] = src < pc.H ? state[src * pc.C + c] : x[(src - pc.H) * pc.xStride + c];
        }
    }
    for (uint j = 0; j < 16u; ++j)
        if (j < pc.H) state[j * pc.C + c] = v[j];
}
