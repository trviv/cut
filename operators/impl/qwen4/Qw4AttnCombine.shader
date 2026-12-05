#include "ComputeOpsShared.h"

// Merges split-decode partials of Qw4SparseAttn; see Qw4AttnCombine.cu.

struct PushConstants {
    uint T;
    uint nHeads;
    uint nSplit;
    uint outStride;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> part;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> outB;

[numthreads(256, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint h = Gid.x, t = Gid.y, d = GTid.x;
    float M = -3.0e38;
    for (uint z = 0; z < pc.nSplit; ++z) {
        uint r = ((z * pc.T + t) * pc.nHeads + h) * 260u;
        if (part[r + 257u] > 0.0) M = max(M, part[r + 256u]);
    }
    float num = 0.0, den = 0.0;
    for (uint z2 = 0; z2 < pc.nSplit; ++z2) {
        uint r2 = ((z2 * pc.T + t) * pc.nHeads + h) * 260u;
        if (part[r2 + 257u] > 0.0) {
            float w = exp(part[r2 + 256u] - M);
            num += w * part[r2 + d];
            den += w * part[r2 + 257u];
        }
    }
    outB[t * pc.outStride + h * 256u + d] = den > 0.0 ? num / den : 0.0;
}
