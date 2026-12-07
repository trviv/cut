#include "ComputeOpsShared.h"

// QSA indexer key pooling (qwen4exp); see Qw4IdxPool.cu. Reference version.

struct PushConstants {
    uint T;
    uint ldk;
    uint ropeDims;
    float log2Base;
    float eps;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> krow;
[[vk::binding(1, 0)]] StructuredBuffer<uint> pos;
[[vk::binding(2, 0)]] StructuredBuffer<float> w;
[[vk::binding(3, 0)]] StructuredBuffer<float> carry;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> pooled;

groupshared float v[128];
groupshared float red[128];

[numthreads(128, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint P0 = pos[0], P1 = P0 + pc.T;
    uint b = P0 / 4u + Gid.x;
    if (4u * b + 3u >= P1) return;
    uint i = GTid.x;
    float m = 0.0;
    for (uint k = 0; k < 4u; ++k) {
        uint p = 4u * b + k;
        m += p >= P0 ? krow[(p - P0) * pc.ldk + i] : carry[(p & 7u) * 128u + i];
    }
    m *= 0.25;
    red[i] = m * m;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (i < s) red[i] += red[i + s];
        GroupMemoryBarrierWithGroupSync();
    }
    float y = m * rsqrt(red[0] / 128.0 + pc.eps) * w[i];
    v[i] = y;
    GroupMemoryBarrierWithGroupSync();
    uint rh = pc.ropeDims / 2u;
    if (i < pc.ropeDims) {
        uint j = i < rh ? i : i - rh;
        float ang = float(4u * b) * exp2(-(2.0 * float(j) / float(pc.ropeDims)) * pc.log2Base);
        y = i < rh ? v[j] * cos(ang) - v[j + rh] * sin(ang) : v[j] * sin(ang) + v[j + rh] * cos(ang);
    }
    uint hw = f32tof16(y);
    uint idx = b * 128u + i;
    InterlockedAnd(pooled[idx >> 1], ~(0xFFFFu << (16u * (idx & 1u))));
    InterlockedOr(pooled[idx >> 1], hw << (16u * (idx & 1u)));
}
