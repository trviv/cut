#include "ComputeOpsShared.h"

// Expert-indexed MoE decode GEMV (qwen4exp); see Qw4MoeGemvQ4.cu. Derived
// from qgemm/GemvQ4NK.shader: entry m uses expert ids[m]'s rows.

// Decode GEMV over row-major Q4 weights ("Q4NK", exact GGUF Q4_K) with int8 activations:
//   C[m][n] = sum_kb  dA*s * sum_k qA[k] * q[k]  +  m' * dA*sum_k qA[k]
// per 32-weight block w = q * s + m' (q in 0..15); 16 bytes hold a block with
// byte j = q[j] | q[j + 16] << 4; dA and dA*sum(qA) are planes 0 / 1 of aS.
// One 32-lane row of threads per 4 output rows, 16 rows per workgroup.
// Epilogue (pc.fusion): 0 = C, 1 = silu(C), 2 = C + D, 3 = C * D.
// The native CUDA kernel (GemvQ4NK.cu, __dp4a) is what runs; this version
// keys it and is kept functionally equivalent.

struct PushConstants {
    uint M;
    uint N;
    uint K;
    uint scaleAStride;
    uint scaleBStride;
    uint strideC;
    uint fusion;
    uint dmStride;
    uint aPerEntry;
    uint slots;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint> aQ;
[[vk::binding(1, 0)]] StructuredBuffer<float> aS;
[[vk::binding(2, 0)]] StructuredBuffer<uint> bQ;
[[vk::binding(3, 0)]] StructuredBuffer<uint> bS;
[[vk::binding(4, 0)]] StructuredBuffer<uint> bDM;
[[vk::binding(5, 0)]] StructuredBuffer<float> dataD;
[[vk::binding(6, 0)]] StructuredBuffer<uint> ids;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> dataC;

// Block kb of row n: s = d * sc, m' = -dmin * m (6-bit sc, m bytes in bS,
// the super block's fp16 (d, dmin) pair in bDM).
float2 blockScaleMin(uint n, uint kb) {
    uint p = n * pc.scaleBStride + kb;           // (sc, m) byte pair index
    uint scm = (bS[p >> 1] >> (16u * (p & 1u))) & 0xFFFFu;
    uint dm = bDM[n * pc.dmStride + (kb >> 3)];
    return float2(f16tof32(dm & 0xFFFFu) * float(scm & 0xFFu),
                  -f16tof32(dm >> 16) * float(scm >> 8));
}

groupshared float partial[4][32];

int sbyte(uint w, uint i) {
    return int(w << (24u - 8u * i)) >> 24;
}

[numthreads(32, 4, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint lane = GTid.x;
    uint m = Gid.y;
    uint nb = pc.K >> 5;
    // Each row of threads (warp) computes 4 consecutive output rows, matching
    // the native kernel's dispatch geometry (16 rows per workgroup).
    for (uint r = 0; r < 4u; ++r) {
    uint n = (Gid.x * 4u + GTid.y) * 4u + r;
    float acc = 0.0;
    uint am = pc.aPerEntry != 0u ? m : m / pc.slots;
    uint wn = m < pc.M ? ids[m] * pc.N + n : 0u;
    if (n < pc.N && m < pc.M) {
        for (uint kb = lane; kb < nb; kb += 32u) {
            int isum = 0;
            for (uint j = 0; j < 4u; ++j) {
                uint w = bQ[(wn * nb + kb) * 4u + j];
                uint lo = aQ[(am * pc.K + kb * 32u) / 4u + j];
                uint hi = aQ[(am * pc.K + kb * 32u + 16u) / 4u + j];
                for (uint i = 0; i < 4u; ++i) {
                    int qlo = int((w >> (8u * i)) & 0xFu);
                    int qhi = int((w >> (8u * i + 4u)) & 0xFu);
                    isum += qlo * sbyte(lo, i) + qhi * sbyte(hi, i);
                }
            }
            float2 smp = blockScaleMin(wn, kb);
            float s = smp.x;
            float mp = smp.y;
            float dA = aS[kb * pc.scaleAStride + am];
            float dsA = aS[(nb + kb) * pc.scaleAStride + am];
            acc += dA * s * float(isum) + mp * dsA;
        }
    }
    partial[GTid.y][lane] = acc;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u && n < pc.N && m < pc.M) {
        float total = 0.0;
        for (uint i = 0; i < 32u; ++i) total += partial[GTid.y][i];
        uint idx = m * pc.strideC + n;
        float d = pc.fusion >= 2u ? dataD[idx] : 0.0;
        float c = total;
        if (pc.fusion == 1u) c = total / (1.0 + exp(-total));
        else if (pc.fusion == 2u) c = total + d;
        else if (pc.fusion == 3u) c = total * d;
        dataC[idx] = c;
    }
    GroupMemoryBarrierWithGroupSync();
    }
}
