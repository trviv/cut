#include "ComputeOpsShared.h"

// MoE router (qwen4exp); see Qw4MoeRoute.cu. Softmax over nExp logits,
// topK (ties to the lower id), renormalized; optional shared-expert slot.
// This reference version runs one token per thread (lane 0 of each 32).

struct PushConstants {
    uint T;
    uint nExp;
    uint topK;
    uint lgStride;
    uint slots;
    uint sharedIdx;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> logits;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> wts;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> ids;

[numthreads(256, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    if ((GTid.x & 31u) != 0u) return;
    uint t = Gid.x * 8u + (GTid.x >> 5);
    if (t >= pc.T) return;
    uint lb = t * pc.lgStride;
    float mx = -3.4e38;
    for (uint e = 0; e < pc.nExp; ++e) mx = max(mx, logits[lb + e]);
    float sum = 0.0;
    for (uint e2 = 0; e2 < pc.nExp; ++e2) sum += exp(logits[lb + e2] - mx);
    float selSum = 0.0;
    uint prevE = 0xFFFFFFFFu;
    float prevL = 3.4e38;
    for (uint k = 0; k < pc.topK; ++k) {
        float bl = -3.4e38;
        uint be = 0u;
        for (uint e3 = 0; e3 < pc.nExp; ++e3) {
            float l = logits[lb + e3];
            bool after = l < prevL || (l == prevL && e3 > prevE);
            if (after && l > bl) { bl = l; be = e3; }
        }
        prevL = bl; prevE = be;
        float p = exp(bl - mx) / sum;
        ids[t * pc.slots + k] = be;
        wts[t * pc.slots + k] = p;
        selSum += p;
    }
    float denom = max(selSum, 6.103515625e-5);
    for (uint k2 = 0; k2 < pc.topK; ++k2) wts[t * pc.slots + k2] /= denom;
    if (pc.sharedIdx != 0xFFFFFFFFu) {
        ids[t * pc.slots + pc.topK] = pc.sharedIdx;
        wts[t * pc.slots + pc.topK] = 1.0 / (1.0 + exp(-logits[lb + pc.nExp]));
    }
}
