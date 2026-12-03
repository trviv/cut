#include "ComputeOpsShared.h"

// C[M, N] = A[M, K] * B[N, K]^T with both operands int8 in Q8_0-style blocks
// of 32 along K (A from Q8QuantizeRows, B = row-major Q8_0 weights):
//   C[m][n] = sum_kb sA[kb][m] * sB[n][kb] * sum_{k in kb} qA[m][k] * qB[n][k]
// Epilogue (pc.fusion): 0 = C, 1 = silu(C), 2 = C + D, 3 = C * D.
//
// The native CUDA kernel (MatMulQ8I8NK.cu, int8 tensor cores) is what runs;
// this straightforward version keys it and matches its semantics and grid:
// one 128 x 128 output tile per 256-thread workgroup.

struct PushConstants {
    uint M;
    uint N;
    uint K;
    uint scaleAStride;
    uint scaleBStride;
    uint strideC;
    uint fusion;
    uint kSplit;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint> aQ;
[[vk::binding(1, 0)]] StructuredBuffer<float> aS;
[[vk::binding(2, 0)]] StructuredBuffer<uint> bQ;
[[vk::binding(3, 0)]] StructuredBuffer<uint> bS;   // fp16 scales, 2 per uint
[[vk::binding(4, 0)]] StructuredBuffer<float> dataD;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> dataC;

int sbyte(uint w, uint i) {
    return int(w << (24u - 8u * i)) >> 24;
}

float halfAt(uint idx) {
    uint w = bS[idx >> 1];
    return f16tof32((idx & 1u) != 0u ? (w >> 16) : (w & 0xFFFFu));
}

[numthreads(256, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint m0 = Gid.x * 128u;  // M tiles vary fastest (matches the CUDA kernel)
    uint n0 = Gid.y * 128u;
    uint nb = pc.K >> 5;
    // Split-K (kSplit != 0): workgroup z covers K blocks [kbBeg, kbEnd) and
    // stores raw partials to slice z of C (see SplitKReduce).
    uint kbBeg = pc.kSplit != 0u ? Gid.z * pc.kSplit : 0u;
    uint kbEnd = pc.kSplit != 0u ? min(nb, kbBeg + pc.kSplit) : nb;
    for (uint o = GTid.x; o < 128u * 128u; o += 256u) {
        uint m = m0 + o / 128u;
        uint n = n0 + o % 128u;
        if (m >= pc.M || n >= pc.N) continue;
        float acc = 0.0;
        for (uint kb = kbBeg; kb < kbEnd; ++kb) {
            int isum = 0;
            uint aw = (m * pc.K + kb * 32u) / 4u;
            uint bw = (n * pc.K + kb * 32u) / 4u;
            for (uint w = 0; w < 8u; ++w) {
                uint a = aQ[aw + w];
                uint b = bQ[bw + w];
                for (uint i = 0; i < 4u; ++i) {
                    isum += sbyte(a, i) * sbyte(b, i);
                }
            }
            acc += float(isum) * aS[kb * pc.scaleAStride + m] *
                   halfAt(n * pc.scaleBStride + kb);
        }
        uint idx = m * pc.strideC + n;
        float d = pc.fusion >= 2u ? dataD[idx] : 0.0;
        float c = acc;
        if (pc.fusion == 1u) c = acc / (1.0 + exp(-acc));
        else if (pc.fusion == 2u) c = acc + d;
        else if (pc.fusion == 3u) c = acc * d;
        dataC[Gid.z * pc.M * pc.strideC + idx] = c;
    }
}
