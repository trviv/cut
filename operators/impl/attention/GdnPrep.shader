#include "ComputeOpsShared.h"

// Gated DeltaNet prefill, stage 1 of 3 (GdnPrep -> GdnScan -> GdnGatedNorm):
// L2-normalize every token's q and k heads in parallel, so the sequential
// scan needs no reductions. One 128-thread workgroup per (vector, token),
// vector v < nKHeads is q head v, v >= nKHeads is k head v - nKHeads:
//   qk[t][v*128 + i] = x[i] / max(||x||, eps) * (v < nKHeads ? qScale : 1)

#define GDN_D 128
#define MAX_WAVES 32

struct PushConstants {
    uint nKHeads;
    uint qkvStride;
    uint qkStride;
    float eps;
    float qScale;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> qkv;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> qk;

groupshared float red[MAX_WAVES];

[numthreads(GDN_D, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint tid = GTid.x;
    uint v = Gid.x;
    uint t = Gid.y;
    float x = qkv[t * pc.qkvStride + v * GDN_D + tid];
    float w = WaveActiveSum(x * x);
    uint lanes = WaveGetLaneCount();
    if (WaveIsFirstLane()) {
        red[tid / lanes] = w;
    }
    GroupMemoryBarrierWithGroupSync();
    float total = 0.0;
    for (uint i = 0; i < (GDN_D + lanes - 1) / lanes; ++i) {
        total += red[i];
    }
    float scale = (v < pc.nKHeads ? pc.qScale : 1.0) / max(sqrt(total), pc.eps);
    qk[t * pc.qkStride + v * GDN_D + tid] = x * scale;
}
