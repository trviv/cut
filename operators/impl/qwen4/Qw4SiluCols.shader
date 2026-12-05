#include "ComputeOpsShared.h"

// out[t][i] = silu(src[t * srcStride + i]) for i < n; see Qw4SiluCols.cu.

struct PushConstants {
    uint n;
    uint srcStride;
    uint outStride;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> src;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> outB;

[numthreads(256, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID) {
    uint i = DTid.x, t = DTid.y;
    if (i >= pc.n) return;
    float v = src[t * pc.srcStride + i];
    outB[t * pc.outStride + i] = v / (1.0 + exp(-v));
}
