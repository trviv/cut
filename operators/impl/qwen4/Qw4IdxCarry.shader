#include "ComputeOpsShared.h"

// Saves the raw indexer keys of the trailing incomplete block; see
// Qw4IdxCarry.cu.

struct PushConstants {
    uint T;
    uint ldk;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> krow;
[[vk::binding(1, 0)]] StructuredBuffer<uint> pos;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> carry;

[numthreads(128, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID) {
    uint P0 = pos[0], P1 = P0 + pc.T;
    uint start = max(P1 & ~3u, P0);
    for (uint p = start; p < P1; ++p)
        carry[(p & 3u) * 128u + GTid.x] = krow[(p - P0) * pc.ldk + GTid.x];
}
