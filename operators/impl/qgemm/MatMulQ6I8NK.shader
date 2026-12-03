#include "ComputeOpsShared.h"

// Prefill GEMM over row-major Q6 ("Q6NK") weights with int8 activations; see
// MatMulQ6I8NK.cu. The native CUDA kernel is what runs (DeviceCaps::int8Mma);
// this version keys it and is kept functionally equivalent: each 256-thread
// workgroup owns a 128 x 128 output tile, M tiles along X.
struct PushConstants {
    uint M;
    uint N;
    uint K;
    uint scaleAStride;
    uint strideC;
    uint fusion;
    uint scStride;
    uint dStride;
    uint kSplit;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint> aQ;
[[vk::binding(1, 0)]] StructuredBuffer<float> aS;
[[vk::binding(2, 0)]] StructuredBuffer<uint> bLo;
[[vk::binding(3, 0)]] StructuredBuffer<uint> bHi;
[[vk::binding(4, 0)]] StructuredBuffer<uint> bSc;
[[vk::binding(5, 0)]] StructuredBuffer<uint> bD;
[[vk::binding(6, 0)]] StructuredBuffer<float> dataD;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> dataC;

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

[numthreads(256, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    for (uint i = GTid.x; i < 128u * 128u; i += 256u) {
        uint m = Gid.x * 128u + i / 128u;
        uint n = Gid.y * 128u + i % 128u;
        if (m < pc.M && n < pc.N) {
            // Split-K (kSplit != 0): workgroup z covers K blocks [kb0, kb1)
            // and stores raw partials to slice z of C (see SplitKReduce).
            uint nb = pc.K >> 5;
            uint kb0 = pc.kSplit != 0u ? Gid.z * pc.kSplit : 0u;
            uint kb1 = pc.kSplit != 0u ? min(nb, kb0 + pc.kSplit) : nb;
            uint idx = m * pc.strideC + n;
            dataC[Gid.z * pc.M * pc.strideC + idx] = epilogue(q6dot(m, n, kb0, kb1, 1u), idx);
        }
    }
}
