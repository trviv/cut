#include "ComputeOpsShared.h"

// Gathers quantized activation rows into expert-sorted order; see
// Qw4MoeGatherQ8.cu.

struct PushConstants {
    uint K;
    uint sStrideIn;
    uint sStrideOut;
    uint srcOff;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint> xq;
[[vk::binding(1, 0)]] StructuredBuffer<float> xs;
[[vk::binding(2, 0)]] StructuredBuffer<uint> plan;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> os;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> oq;

[numthreads(128, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint r = Gid.x;
    if (r >= plan[1]) return;
    uint src = plan[pc.srcOff + r];
    bool ok = src != 0xFFFFFFFFu;
    uint words = pc.K / 4u;
    for (uint i = GTid.x; i < words; i += 128u)
        oq[r * words + i] = ok ? xq[src * words + i] : 0u;
    uint nb2 = 2u * (pc.K / 32u);
    for (uint j = GTid.x; j < nb2; j += 128u)
        os[j * pc.sStrideOut + r] = ok ? xs[j * pc.sStrideIn + src] : 0.0;
}
