#include "ComputeOpsShared.h"

// Groups routed (token, slot) entries by expert for the grouped MoE GEMMs;
// see Qw4MoeSort.cu for the plan layout. Reference version: thread 0 does
// everything sequentially (rows within an expert in entry order).

struct PushConstants {
    uint n;
    uint slots;
    uint nExp;
    uint MT;
    uint rowOfOff;
    uint srcOff;
    uint rowsCap;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint> ids;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> plan;

[numthreads(1024, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID) {
    if (GTid.x != 0u) return;
    for (uint r = 0; r < pc.rowsCap; ++r) plan[pc.srcOff + r] = 0xFFFFFFFFu;
    uint row = 0u, tile = 0u;
    for (uint x = 0; x < pc.nExp; ++x) {
        uint first = row, c = 0u;
        for (uint e = 0; e < pc.n; ++e) {
            if (ids[e] != x) continue;
            plan[pc.rowOfOff + e] = row + c;
            plan[pc.srcOff + row + c] = e / pc.slots;
            c++;
        }
        for (uint k = 0; k * pc.MT < c; ++k) {
            plan[16u + 3u * tile] = first + k * pc.MT;
            plan[16u + 3u * tile + 1u] = min(first + (k + 1u) * pc.MT, first + c);
            plan[16u + 3u * tile + 2u] = x;
            tile++;
        }
        row += (c + 7u) & ~7u;
    }
    plan[0] = tile;
    plan[1] = row;
}
