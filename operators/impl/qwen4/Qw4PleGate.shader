#include "ComputeOpsShared.h"

// PLE n-gram embedding gate (qwen4exp); see Qw4PleGate.cu. One workgroup
// per (stream s, token t).

struct PushConstants {
    uint D;
    uint resStride;
    uint keyStride;
    uint valueStride;
    uint outStride;
    float eps;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> res;
[[vk::binding(1, 0)]] StructuredBuffer<float> key;
[[vk::binding(2, 0)]] StructuredBuffer<float> value;
[[vk::binding(3, 0)]] StructuredBuffer<float> wq;
[[vk::binding(4, 0)]] StructuredBuffer<float> wk;
[[vk::binding(5, 0)]] StructuredBuffer<float> wc;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> gated;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> normed;

groupshared float4 red[256];

[numthreads(256, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint s = Gid.x, t = Gid.y, tid = GTid.x;
    uint rb = t * pc.resStride + s * pc.D;
    uint kb = t * pc.keyStride + s * pc.D;
    uint vb = t * pc.valueStride;
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    for (uint i = tid; i < pc.D; i += 256u) {
        float a = res[rb + i], b = key[kb + i], c = value[vb + i];
        acc += float4(a * a, b * b, a * wq[s * pc.D + i] * b * wk[s * pc.D + i], c * c);
    }
    red[tid] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 128u; k > 0u; k >>= 1) {
        if (tid < k) red[tid] += red[tid + k];
        GroupMemoryBarrierWithGroupSync();
    }
    float4 tot = red[0];
    float invD = 1.0 / float(pc.D);
    float a = tot.z * rsqrt(tot.x * invD + pc.eps) * rsqrt(tot.y * invD + pc.eps) * rsqrt(float(pc.D));
    float mag = sqrt(max(abs(a), 1e-6));
    float g = 1.0 / (1.0 + exp(-sign(a) * mag));
    float rn = rsqrt(g * g * tot.w * invD + pc.eps);
    uint ob = t * pc.outStride + s * pc.D;
    for (uint i = tid; i < pc.D; i += 256u) {
        float gv = value[vb + i] * g;
        gated[ob + i] = gv;
        normed[ob + i] = gv * rn * wc[s * pc.D + i];
    }
}
