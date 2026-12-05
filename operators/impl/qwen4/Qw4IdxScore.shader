#include "ComputeOpsShared.h"

// QSA indexer scores; see Qw4IdxScore.cu. Reference version: one thread per
// (row, block) of the 64 x 64 tile, fp32 dot products.

struct PushConstants {
    uint rows;
    uint rowOff;
    uint nHeads;
    uint ldS;
    float scale;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint> q;
[[vk::binding(1, 0)]] StructuredBuffer<uint> pooled;
[[vk::binding(2, 0)]] StructuredBuffer<uint> pos;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> S;

float halfAt(StructuredBuffer<uint> buf, uint idx) {
    return f16tof32((buf[idx >> 1] >> (16u * (idx & 1u))) & 0xFFFFu);
}

[numthreads(128, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    for (uint c = GTid.x; c < 64u * 64u; c += 128u) {
        uint r = Gid.y * 64u + c / 64u;
        uint b = Gid.x * 64u + c % 64u;
        if (r >= pc.rows) continue;
        uint t = pc.rowOff + r;
        if (b >= (pos[t] + 1u) / 4u) continue;
        float tot = 0.0;
        for (uint h = 0; h < pc.nHeads; ++h) {
            float dotv = 0.0;
            for (uint d = 0; d < 128u; ++d)
                dotv += halfAt(q, (t * pc.nHeads + h) * 128u + d) * halfAt(pooled, b * 128u + d);
            tot += max(dotv, 0.0);
        }
        S[r * pc.ldS + b] = tot * pc.scale;
    }
}
