#include "ComputeOpsShared.h"

// QSA block selection; see Qw4IdxTopK.cu. Reference version: thread 0 picks
// the K best by repeated scans (ties to the lower id), then writes them in
// ascending id order via a rank count.

struct PushConstants {
    uint rows;
    uint rowOff;
    uint ldS;
    uint K;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> S;
[[vk::binding(1, 0)]] StructuredBuffer<uint> pos;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> sel;

[numthreads(512, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint r = Gid.x;
    uint nv = (pos[pc.rowOff + r] + 1u) / 4u;
    if (nv <= pc.K) {
        for (uint i = GTid.x; i < nv; i += 512u) sel[(pc.rowOff + r) * pc.K + i] = i;
        return;
    }
    if (GTid.x != 0u) return;
    // A block b is selected when fewer than K blocks beat it.
    uint n = 0u;
    for (uint b = 0; b < nv && n < pc.K; ++b) {
        float sb = S[r * pc.ldS + b];
        uint better = 0u;
        for (uint c = 0; c < nv && better < pc.K; ++c) {
            float sc = S[r * pc.ldS + c];
            if (sc > sb || (sc == sb && c < b)) better++;
        }
        if (better < pc.K) sel[(pc.rowOff + r) * pc.K + n++] = b;
    }
}
