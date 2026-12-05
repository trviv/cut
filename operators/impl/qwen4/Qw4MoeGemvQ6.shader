#include "ComputeOpsShared.h"

// Expert-indexed MoE decode GEMV (qwen4exp); see Qw4MoeGemvQ6.cu. Derived
// from qgemm/GemvQ6NK.shader: entry m uses expert ids[m]'s rows.

// Decode GEMV over row-major Q6 ("Q6NK") weights with int8 activations; see
// GemvQ6NK.cu for the format. The native CUDA kernel is what runs (the op is
// selected only with DeviceCaps::int8Mma); this version keys it and is kept
// functionally equivalent. Each row of threads computes 4 consecutive output
// rows, 16 rows per workgroup.
struct PushConstants {
    uint M;
    uint N;
    uint K;
    uint scaleAStride;
    uint strideC;
    uint fusion;
    uint scStride;
    uint dStride;
    uint aPerEntry;
    uint slots;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint> aQ;
[[vk::binding(1, 0)]] StructuredBuffer<float> aS;
[[vk::binding(2, 0)]] StructuredBuffer<uint> bLo;
[[vk::binding(3, 0)]] StructuredBuffer<uint> bHi;
[[vk::binding(4, 0)]] StructuredBuffer<uint> bSc;
[[vk::binding(5, 0)]] StructuredBuffer<uint> bD;
[[vk::binding(6, 0)]] StructuredBuffer<float> dataD;
[[vk::binding(7, 0)]] StructuredBuffer<uint> ids;
[[vk::binding(8, 0)]] RWStructuredBuffer<float> dataC;

uint byteAt(StructuredBuffer<uint> buf, uint byteIdx) {
    return (buf[byteIdx >> 2] >> (8u * (byteIdx & 3u))) & 0xFFu;
}

int sbyte(uint b) {
    return int(b << 24) >> 24;
}

// Dequantized dot product of activation row m with weight row n over blocks
// [kb0, kb1) stepping by kstep.
float q6dot(uint m, uint n, uint kb0, uint kb1, uint kstep) {
    float acc = 0.0;
    for (uint kb = kb0; kb < kb1; kb += kstep) {
        int s[2] = {0, 0};
        for (uint k = 0; k < 32u; ++k) {
            uint lo = byteAt(bLo, n * (pc.K >> 1) + kb * 16u + (k & 15u));
            lo = (k < 16u) ? (lo & 0xFu) : (lo >> 4);
            uint hi = (byteAt(bHi, n * (pc.K >> 2) + kb * 8u + (k & 7u)) >> (2u * (k >> 3))) & 3u;
            int q = int(lo | (hi << 4)) - 32;
            int a = sbyte(byteAt(aQ, m * pc.K + kb * 32u + k));
            s[k >> 4] += q * a;
        }
        float d = f16tof32((bD[(n * pc.dStride + (kb >> 3)) >> 1] >> (16u * ((n * pc.dStride + (kb >> 3)) & 1u))) & 0xFFFFu);
        int sc0 = sbyte(byteAt(bSc, n * pc.scStride + kb * 2u));
        int sc1 = sbyte(byteAt(bSc, n * pc.scStride + kb * 2u + 1u));
        acc += aS[kb * pc.scaleAStride + m] * d * float(sc0 * s[0] + sc1 * s[1]);
    }
    return acc;
}

float epilogue(float c, uint idx) {
    if (pc.fusion == 1u) return c / (1.0 + exp(-c));
    if (pc.fusion == 2u) return c + dataD[idx];
    if (pc.fusion == 3u) return c * dataD[idx];
    return c;
}

groupshared float partial[4][32];

[numthreads(32, 4, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint lane = GTid.x;
    uint m = Gid.y;
    for (uint r = 0; r < 4u; ++r) {
        uint n = (Gid.x * 4u + GTid.y) * 4u + r;
        float acc = 0.0;
        if (n < pc.N && m < pc.M) acc = q6dot(pc.aPerEntry != 0u ? m : m / pc.slots, ids[m] * pc.N + n, lane, pc.K >> 5, 32u);
        partial[GTid.y][lane] = acc;
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u && n < pc.N && m < pc.M) {
            float total = 0.0;
            for (uint i = 0; i < 32u; ++i) total += partial[GTid.y][i];
            uint idx = m * pc.strideC + n;
            dataC[idx] = epilogue(total, idx);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
