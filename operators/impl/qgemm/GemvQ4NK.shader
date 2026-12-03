#include "ComputeOpsShared.h"

// Decode GEMV over row-major affine Q4 weights ("Q4NK") with int8 activations:
//   C[m][n] = sum_kb  dA*s * sum_k qA[k] * q[k]  +  m' * dA*sum_k qA[k]
// per 32-weight block w = q * s + m' (q in 0..15); 16 bytes hold a block with
// byte j = q[j] | q[j + 16] << 4; dA and dA*sum(qA) are planes 0 / 1 of aS.
// One 32-lane row of threads per output row n, 4 rows per workgroup.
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
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint> aQ;
[[vk::binding(1, 0)]] StructuredBuffer<float> aS;
[[vk::binding(2, 0)]] StructuredBuffer<uint> bQ;
[[vk::binding(3, 0)]] StructuredBuffer<uint> bS;
[[vk::binding(4, 0)]] StructuredBuffer<float> dataD;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> dataC;

groupshared float partial[4][32];

int sbyte(uint w, uint i) {
    return int(w << (24u - 8u * i)) >> 24;
}

[numthreads(32, 4, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint lane = GTid.x;
    uint n = Gid.x * 4u + GTid.y;
    uint m = Gid.y;
    uint nb = pc.K >> 5;
    float acc = 0.0;
    if (n < pc.N && m < pc.M) {
        for (uint kb = lane; kb < nb; kb += 32u) {
            int isum = 0;
            for (uint j = 0; j < 4u; ++j) {
                uint w = bQ[(n * nb + kb) * 4u + j];
                uint lo = aQ[(m * pc.K + kb * 32u) / 4u + j];
                uint hi = aQ[(m * pc.K + kb * 32u + 16u) / 4u + j];
                for (uint i = 0; i < 4u; ++i) {
                    int qlo = int((w >> (8u * i)) & 0xFu);
                    int qhi = int((w >> (8u * i + 4u)) & 0xFu);
                    isum += qlo * sbyte(lo, i) + qhi * sbyte(hi, i);
                }
            }
            uint sm = bS[n * pc.scaleBStride + kb];
            float s = f16tof32(sm & 0xFFFFu);
            float mp = f16tof32(sm >> 16);
            float dA = aS[kb * pc.scaleAStride + m];
            float dsA = aS[(nb + kb) * pc.scaleAStride + m];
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
}
