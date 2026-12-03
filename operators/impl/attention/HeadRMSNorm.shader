#include "ComputeOpsShared.h"

// In-place per-head RMSNorm with a weight shared by all heads (QK-norm):
//   x[h] = x[h] * rsqrt(mean(x[h]^2) + eps) * weight
// for nHeads consecutive heads of headDim elements starting at column
// colOffset of each of nRows rows (row stride rowStride). Works directly on a
// fused QKV projection output, so no slice/copy is needed. One workgroup per
// (head, row).

#define WG 128
#define MAX_WAVES 32

struct PushConstants {
    uint headDim;
    uint rowStride;
    uint colOffset;
    float eps;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> weight;  // [headDim]
[[vk::binding(1, 0)]] RWStructuredBuffer<float> data;

groupshared float red[MAX_WAVES];

[numthreads(WG, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint tid = GTid.x;
    uint base = Gid.y * pc.rowStride + pc.colOffset + Gid.x * pc.headDim;

    float local = 0.0;
    for (uint i = tid; i < pc.headDim; i += WG) {
        float v = data[base + i];
        local += v * v;
    }
    float w = WaveActiveSum(local);
    uint lanes = WaveGetLaneCount();
    if (WaveIsFirstLane()) {
        red[tid / lanes] = w;
    }
    GroupMemoryBarrierWithGroupSync();
    float total = 0.0;
    uint nWaves = (WG + lanes - 1) / lanes;
    for (uint j = 0; j < nWaves; ++j) {
        total += red[j];
    }
    float scale = rsqrt(total / float(pc.headDim) + pc.eps);

    for (uint i2 = tid; i2 < pc.headDim; i2 += WG) {
        data[base + i2] = data[base + i2] * scale * weight[i2];
    }
}
