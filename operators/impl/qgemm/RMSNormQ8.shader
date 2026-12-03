#include "ComputeOpsShared.h"

// RMSNorm fused with Q8QuantizeRows (see RMSNormQ8.cu): y = x * rsqrt(mean(x^2)
// + eps) * w is quantized to int8 blocks of 32 without being stored. Outputs
// as Q8QuantizeRows: q [M, K] int8 (as uint) and scales [2 * K/32,
// scaleStride] (plane 0 = d, plane 1 = d * sum(q)). The native CUDA kernel
// is what runs (the op is selected only with DeviceCaps::int8Mma); this
// version keys it and is kept functionally equivalent. One workgroup per row.

struct PushConstants {
    uint M;
    uint K;
    uint xStride;
    uint scaleStride;
    float eps;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] StructuredBuffer<float> weight;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> scales;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> q;

groupshared float partial[256];
groupshared float rowScale;

[numthreads(256, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint tid = GTid.x;
    uint row = Gid.y;
    if (row >= pc.M) return;
    float ss = 0.0;
    for (uint i = tid; i < pc.K; i += 256u) {
        float v = x[row * pc.xStride + i];
        ss += v * v;
    }
    partial[tid] = ss;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u) {
        float t = 0.0;
        for (uint i = 0; i < 256u; ++i) t += partial[i];
        rowScale = rsqrt(t / float(pc.K) + pc.eps);
    }
    GroupMemoryBarrierWithGroupSync();
    uint nb = pc.K >> 5;
    for (uint kb = tid; kb < nb; kb += 256u) {
        float amax = 0.0;
        for (uint k = 0; k < 32u; ++k) {
            uint i = kb * 32u + k;
            amax = max(amax, abs(x[row * pc.xStride + i] * rowScale * weight[i]));
        }
        float d = amax / 127.0;
        float inv = d > 0.0 ? 1.0 / d : 0.0;
        int qsum = 0;
        for (uint w = 0; w < 8u; ++w) {
            uint packed = 0u;
            for (uint b = 0; b < 4u; ++b) {
                uint i = kb * 32u + w * 4u + b;
                int qi = int(round(x[row * pc.xStride + i] * rowScale * weight[i] * inv));
                qsum += qi;
                packed |= (uint(qi) & 0xFFu) << (8u * b);
            }
            q[(row * pc.K + kb * 32u) / 4u + w] = packed;
        }
        scales[kb * pc.scaleStride + row] = d;
        scales[(nb + kb) * pc.scaleStride + row] = d * float(qsum);
    }
}
