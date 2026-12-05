#include "ComputeOpsShared.h"

// Weighted sum of the routed expert outputs per token; see Qw4MoeCombine.cu.

struct PushConstants {
    uint D;
    uint slots;
    uint yStride;
    uint outStride;
    uint rowOfOff;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> Y;
[[vk::binding(1, 0)]] StructuredBuffer<float> wts;
[[vk::binding(2, 0)]] StructuredBuffer<uint> plan;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> outB;

[numthreads(256, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID) {
    uint i = DTid.x, t = DTid.y;
    if (i >= pc.D) return;
    float acc = 0.0;
    for (uint j = 0; j < pc.slots; ++j) {
        uint e = t * pc.slots + j;
        uint row = pc.rowOfOff == 0xFFFFFFFFu ? e : plan[pc.rowOfOff + e];
        acc += wts[e] * Y[row * pc.yStride + i];
    }
    outB[t * pc.outStride + i] = acc;
}
