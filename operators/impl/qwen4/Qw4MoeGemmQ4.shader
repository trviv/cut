#include "ComputeOpsShared.h"

// Grouped MoE prefill GEMM (qwen4exp); see Qw4MoeGemmQ4.cu. Derived from
// qgemm/MatMulQ4I8NKS.shader: workgroup y is a plan tile (rows [first, end)
// of one expert, whose weight rows start at expert * N).

// Skinny prefill GEMM (short prompts) over row-major Q4 weights ("Q4NK", exact
// GGUF Q4_K) with int8 activations:
//   C[m][n] = sum_kb  dA*s * sum_k qA[m][k] * q[n][k]  +  m' * dA*sum_k qA[m][k]
// per 32-weight block w = q * s + m' (q in 0..15); 16 bytes hold a block with
// byte j = q[j] | q[j + 16] << 4; dA and dA*sum(qA) are planes 0 / 1 of aS.
// Epilogue (pc.fusion): 0 = C, 1 = silu(C), 2 = C + D, 3 = C * D.
// The native CUDA kernel (MatMulQ4I8NKS.cu, int8 tensor cores with the
// weights as the m16 operand) is what runs; this version keys it and matches
// its semantics and grid: 64 output columns x SK_MT rows per 128 * SK_KG-
// thread workgroup (SK_MT, SK_KG from the variant's defines).

#define SK_MT %SK_MT%
#define SK_KG %SK_KG%
#define SK_THREADS (128 * SK_KG)

struct PushConstants {
    uint M;
    uint N;
    uint K;
    uint scaleAStride;
    uint scaleBStride;
    uint strideC;
    uint fusion;
    uint dmStride;
    uint kSplit;
    uint eBase;
    uint eCount;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<uint> aQ;
[[vk::binding(1, 0)]] StructuredBuffer<float> aS;
[[vk::binding(2, 0)]] StructuredBuffer<uint> bQ;
[[vk::binding(3, 0)]] StructuredBuffer<uint> bS;
[[vk::binding(4, 0)]] StructuredBuffer<uint> bDM;
[[vk::binding(5, 0)]] StructuredBuffer<float> dataD;
[[vk::binding(6, 0)]] StructuredBuffer<uint> plan;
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

int sbyte(uint w, uint i) {
    return int(w << (24u - 8u * i)) >> 24;
}

[numthreads(SK_THREADS, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    if (Gid.y >= plan[0]) return;
    uint n0 = Gid.x * 64u;
    uint m0 = plan[16u + 3u * Gid.y];
    uint mEnd = plan[16u + 3u * Gid.y + 1u];
    uint eId = plan[16u + 3u * Gid.y + 2u];
    if (eId < pc.eBase || eId - pc.eBase >= pc.eCount) return;
    uint eRow = (eId - pc.eBase) * pc.N;
    uint nb = pc.K >> 5;
    // Split-K (kSplit != 0): workgroup z covers K blocks [kbBeg, kbEnd) and
    // stores raw partials to slice z of C (see SplitKReduce).
    uint kbBeg = pc.kSplit != 0u ? Gid.z * pc.kSplit : 0u;
    uint kbEnd = pc.kSplit != 0u ? min(nb, kbBeg + pc.kSplit) : nb;
    for (uint o = GTid.x; o < SK_MT * 64u; o += SK_THREADS) {
        uint m = m0 + o / 64u;
        uint n = n0 + o % 64u;
        if (m >= mEnd || n >= pc.N) continue;
        float acc = 0.0;
        for (uint kb = kbBeg; kb < kbEnd; ++kb) {
            int isum = 0;
            for (uint j = 0; j < 4u; ++j) {
                uint w = bQ[((eRow + n) * nb + kb) * 4u + j];
                uint lo = aQ[(m * pc.K + kb * 32u) / 4u + j];
                uint hi = aQ[(m * pc.K + kb * 32u + 16u) / 4u + j];
                for (uint i = 0; i < 4u; ++i) {
                    isum += int((w >> (8u * i)) & 0xFu) * sbyte(lo, i) +
                            int((w >> (8u * i + 4u)) & 0xFu) * sbyte(hi, i);
                }
            }
            float2 smp = blockScaleMin(eRow + n, kb);
            acc += aS[kb * pc.scaleAStride + m] * smp.x * float(isum) +
                   smp.y * aS[(nb + kb) * pc.scaleAStride + m];
        }
        uint idx = m * pc.strideC + n;
        float d = pc.fusion >= 2u ? dataD[idx] : 0.0;
        float c = acc;
        if (pc.fusion == 1u) c = acc / (1.0 + exp(-acc));
        else if (pc.fusion == 2u) c = acc + d;
        else if (pc.fusion == 3u) c = acc * d;
        dataC[idx] = c;
    }
}
