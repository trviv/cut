#include "ComputeOpsShared.h"

// Quantizes Float32 activations to int8 in Q8_0-style blocks of 32 for the int8
// GEMM (MatMulQ8I8NK). One thread per (row, block):
//   d = max|x| / 127,  q = round(x / d)
// Values go to q [M, K] (row-major int8, addressed as uint). scales is
// [2 * K/32, scaleStride] (block-major): plane 0 holds d, plane 1 d * sum(q).
// The native CUDA kernel (Q8QuantizeRows.cu) is what runs; this HLSL version
// keys it and is kept functionally equivalent.

struct PushConstants {
    uint M;
    uint K;
    uint xStride;
    uint scaleStride;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> scales;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> q;

static int gQSum;

uint packByte(float v, float inv, uint shift) {
    int i = int(round(v * inv));
    gQSum += i;
    return (uint(i) & 0xFFu) << shift;
}

[numthreads(256, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID) {
    uint idx = DTid.x;
    uint nb = pc.K >> 5;
    if (idx >= pc.M * nb) return;
    uint row = idx / nb;
    uint kb = idx - row * nb;
    uint base = row * pc.xStride + kb * 32u;

    float amax = 0.0;
    for (uint i = 0; i < 32u; ++i) {
        amax = max(amax, abs(x[base + i]));
    }
    float d = amax / 127.0;
    float inv = d > 0.0 ? 1.0 / d : 0.0;
    scales[kb * pc.scaleStride + row] = d;

    gQSum = 0;
    uint qBase = (row * pc.K + kb * 32u) / 4u;
    for (uint w = 0; w < 8u; ++w) {
        uint b = base + w * 4u;
        q[qBase + w] = packByte(x[b], inv, 0u) | packByte(x[b + 1u], inv, 8u) |
                       packByte(x[b + 2u], inv, 16u) | packByte(x[b + 3u], inv, 24u);
    }
    scales[(nb + kb) * pc.scaleStride + row] = d * float(gQSum);
}
