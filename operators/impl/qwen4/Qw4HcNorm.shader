#include "ComputeOpsShared.h"

// Hyper-connection residual update + grouped RMSNorm (qwen4exp); see
// Qw4HcNorm.cu (the native kernel that runs). One workgroup per (stream, token).
//   update: res[t][s][:] += out[t][:] * 2 * sigmoid(inj[t][injOffset + s])
//   init:   res[t][s][:] = out[t][:]
//   norm:   xn[t][s][i] = res[t][s][i] * rsqrt(mean res[t][s]^2 + eps) * w[s][i]

struct PushConstants {
    uint D;
    uint resStride;
    uint xnStride;
    uint outStride;
    uint injStride;
    uint injOffset;
    uint flags;
    float eps;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> outB;
[[vk::binding(1, 0)]] StructuredBuffer<float> inj;
[[vk::binding(2, 0)]] StructuredBuffer<float> w;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> res;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> xn;

groupshared float red[256];

[numthreads(256, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint s = Gid.x, t = Gid.y, tid = GTid.x;
    uint rb = t * pc.resStride + s * pc.D;
    float scale = 0.0;
    if ((pc.flags & 1u) != 0u)
        scale = 2.0 / (1.0 + exp(-inj[t * pc.injStride + pc.injOffset + s]));
    float ss = 0.0;
    for (uint i = tid; i < pc.D; i += 256u) {
        float v;
        if ((pc.flags & 4u) != 0u) {
            v = outB[t * pc.outStride + i];
            res[rb + i] = v;
        } else {
            v = res[rb + i];
            if ((pc.flags & 1u) != 0u) {
                v += outB[t * pc.outStride + i] * scale;
                res[rb + i] = v;
            }
        }
        ss += v * v;
    }
    if ((pc.flags & 2u) == 0u) return;
    red[tid] = ss;
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 128u; k > 0u; k >>= 1) {
        if (tid < k) red[tid] += red[tid + k];
        GroupMemoryBarrierWithGroupSync();
    }
    float rr = rsqrt(red[0] / float(pc.D) + pc.eps);
    for (uint i = tid; i < pc.D; i += 256u)
        xn[t * pc.xnStride + s * pc.D + i] = res[rb + i] * rr * w[s * pc.D + i];
}
