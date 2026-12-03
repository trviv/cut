#include "ComputeOpsShared.h"

// Second pass of a split-K int8 GEMM: C[m][n] = epi(sum_s P[s][m][n]) with
// epi 0 = x, 1 = silu(x), 2 = x + D, 3 = x * D (C and D rows strideC apart).
// The native CUDA kernel (SplitKReduce.cu) is what runs; the split GEMMs it
// finishes exist only there. One thread per output element.

struct PushConstants {
    uint M;
    uint N;
    uint S;
    uint ldp;
    uint strideC;
    uint fusion;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> partial;
[[vk::binding(1, 0)]] StructuredBuffer<float> dataD;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> dataC;

[numthreads(256, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID) {
    uint idx = DTid.x;
    if (idx >= pc.M * pc.N) return;
    uint m = idx / pc.N;
    uint n = idx - m * pc.N;
    float acc = 0.0;
    for (uint s = 0; s < pc.S; ++s)
        acc += partial[s * pc.M * pc.ldp + m * pc.ldp + n];
    uint o = m * pc.strideC + n;
    if (pc.fusion == 1u) acc = acc / (1.0 + exp(-acc));
    else if (pc.fusion == 2u) acc += dataD[o];
    else if (pc.fusion == 3u) acc *= dataD[o];
    dataC[o] = acc;
}
