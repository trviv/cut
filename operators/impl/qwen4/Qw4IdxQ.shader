#include "ComputeOpsShared.h"

// QSA indexer queries (rmsnorm * w, rope) in fp16; see Qw4IdxQ.cu.

struct PushConstants {
    uint ldq;
    uint nHeads;
    uint ropeDims;
    float log2Base;
    float eps;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> q;
[[vk::binding(1, 0)]] StructuredBuffer<uint> pos;
[[vk::binding(2, 0)]] StructuredBuffer<float> w;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> outB;

groupshared float v[128];
groupshared float red[128];

[numthreads(128, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint h = Gid.x, t = Gid.y, i = GTid.x;
    float x = q[t * pc.ldq + h * 128u + i];
    red[i] = x * x;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (i < s) red[i] += red[i + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float y = x * rsqrt(red[0] / 128.0 + pc.eps) * w[i];
    v[i] = y;
    GroupMemoryBarrierWithGroupSync();
    uint rh = pc.ropeDims / 2u;
    if (i < pc.ropeDims) {
        uint j = i < rh ? i : i - rh;
        float ang = float(pos[t]) * exp2(-(2.0 * float(j) / float(pc.ropeDims)) * pc.log2Base);
        y = i < rh ? v[j] * cos(ang) - v[j + rh] * sin(ang) : v[j] * sin(ang) + v[j + rh] * cos(ang);
    }
    uint idx = (t * pc.nHeads + h) * 128u + i;
    InterlockedAnd(outB[idx >> 1], ~(0xFFFFu << (16u * (idx & 1u))));
    InterlockedOr(outB[idx >> 1], f32tof16(y) << (16u * (idx & 1u)));
}
