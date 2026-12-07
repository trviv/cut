#include "ComputeOpsShared.h"

// qwen4exp MTP head input rows [rmsnorm(e) * enorm ; rmsnorm(h_s) * hnorm_s];
// see Qw4MtpIn.cu.

struct PushConstants {
    uint D;
    uint hc;
    float eps;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> e;
[[vk::binding(1, 0)]] StructuredBuffer<float> h;
[[vk::binding(2, 0)]] StructuredBuffer<float> enorm;
[[vk::binding(3, 0)]] StructuredBuffer<float> hnorm;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> outB;

groupshared float2 red[256];

[numthreads(256, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint s = Gid.x, t = Gid.y, tid = GTid.x;
    uint eb = t * pc.D, hb = (t * pc.hc + s) * pc.D;
    float2 acc = float2(0.0, 0.0);
    for (uint i = tid; i < pc.D; i += 256u)
        acc += float2(e[eb + i] * e[eb + i], h[hb + i] * h[hb + i]);
    red[tid] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 128u; k > 0u; k >>= 1) {
        if (tid < k) red[tid] += red[tid + k];
        GroupMemoryBarrierWithGroupSync();
    }
    float re = rsqrt(red[0].x / float(pc.D) + pc.eps), rh = rsqrt(red[0].y / float(pc.D) + pc.eps);
    uint ob = (t * pc.hc + s) * 2u * pc.D;
    for (uint i2 = tid; i2 < pc.D; i2 += 256u) {
        outB[ob + i2] = e[eb + i2] * re * enorm[i2];
        outB[ob + pc.D + i2] = h[hb + i2] * rh * hnorm[s * pc.D + i2];
    }
}
