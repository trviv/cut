#include "ComputeOpsShared.h"

// Gated DeltaNet prefill, stage 3 of 3: the gated RMSNorm over each head's raw
// scan output, in place, all tokens in parallel. One 128-thread workgroup per
// (head, token):  o = rmsnorm(o) * normW * silu(z)

#define GDN_D 128
#define MAX_WAVES 32

struct PushConstants {
    uint outStride;
    uint projStride;
    uint zOffset;
    float eps;
    uint gateKind;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> proj;
[[vk::binding(1, 0)]] StructuredBuffer<float> normW;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> outBuf;

groupshared float red[MAX_WAVES];

[numthreads(GDN_D, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint tid = GTid.x;
    uint h = Gid.x;
    uint t = Gid.y;
    uint idx = t * pc.outStride + h * GDN_D + tid;
    float o = outBuf[idx];
    float w = WaveActiveSum(o * o);
    uint lanes = WaveGetLaneCount();
    if (WaveIsFirstLane()) {
        red[tid / lanes] = w;
    }
    GroupMemoryBarrierWithGroupSync();
    float total = 0.0;
    for (uint i = 0; i < (GDN_D + lanes - 1) / lanes; ++i) {
        total += red[i];
    }
    float r = rsqrt(total / float(GDN_D) + pc.eps);
    float z = proj[t * pc.projStride + pc.zOffset + h * GDN_D + tid];
    outBuf[idx] = o * r * normW[tid] * ((pc.gateKind != 0u ? 1.0 : z) / (1.0 + exp(-z)));
}
