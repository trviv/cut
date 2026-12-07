#include "ComputeOpsShared.h"

// Row-wise argmax (ties to the lower index); see Qw4ArgmaxRows.cu.
// Reference version: thread 0 scans the row.

struct PushConstants {
    uint n;
    uint ld;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> outB;

[numthreads(1024, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    if (GTid.x != 0u) return;
    uint base = Gid.x * pc.ld;
    float best = x[base];
    uint bi = 0u;
    for (uint j = 1u; j < pc.n; ++j) {
        if (x[base + j] > best) { best = x[base + j]; bi = j; }
    }
    outB[Gid.x] = bi;
}
