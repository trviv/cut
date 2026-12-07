#include "ComputeOpsShared.h"

// Bulk byte copy in 16-byte units (grid-stride); see Qw4Stage.cu.

struct PushConstants {
    uint n16;
    uint srcOff16;  // source offset (16-byte units)
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint4> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint4> dst;

[numthreads(256, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID, uint3 Gid : SV_GroupID) {
    uint stride = 256u * 2048u;
    for (uint i = DTid.x; i < pc.n16; i += stride) dst[i] = src[pc.srcOff16 + i];
}
