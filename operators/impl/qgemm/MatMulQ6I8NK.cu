// Native CUDA counterpart of MatMulQ6I8NK.shader — keep semantics in lockstep.
//
// Prefill GEMM over row-major Q6 weights ("Q6NK", the exact re-encode of GGUF
// Q6_K described in GemvQ6NK.cu) with int8 activations, on integer tensor
// cores. A 32-weight block has two 16-weight halves with their own int8
// scales, so each block is two mma.sync m16n8k16 .s8 (one per half) with
// separate int32 accumulators, combined in float:
//   C[m][n] += dA * (d*sc0 * sum_{k<16} qA q' + d*sc1 * sum_{k>=16} qA q')
// The B fragment for half h is rebuilt per thread from the low-nibble plane
// (same byte layout as Q4NK) and the 2-bit high plane, then centred (q - 32).
//
// Same tiling / pipeline as MatMulQ4I8NK.cu: 128 x 128 output tile per
// 256-thread block (8 warps, 64 x 32 each), 3-stage cp.async ring.
//
// Epilogue (pc.fusion): 0 = C, 1 = silu(C), 2 = C + D, 3 = C * D.
#include "ComputeOpsShared.h"

#define Q6_BM 128
#define Q6_BN 128
#define Q6_LDS 48   // A rows (32 bytes + pad)
#define Q6_STAGES 3

struct PushConstants {
    uint M;
    uint N;
    uint K;
    uint scaleAStride;  // row stride of sA (floats; >= M rounded up to 128)
    uint strideC;       // row stride of C and D (floats)
    uint fusion;
    uint scStride;      // row stride of bSc (bytes)
    uint dStride;       // row stride of bD (halfs)
    uint kSplit;        // K blocks per split (0 = no split; see SplitKReduce)
};

static __device__ __forceinline__ unsigned int cut_q6i8_smem(const void* p) {
    unsigned int a;
    asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
                 : "=r"(a) : "l"(p));
    return a;
}

// 16- / 8-byte async copies global -> shared; src-size 0 zero-fills.
static __device__ __forceinline__ void cut_q6i8_cp16(void* smem, const void* gmem, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(cut_q6i8_smem(smem)), "l"(gmem), "r"(valid ? 16 : 0));
}
static __device__ __forceinline__ void cut_q6i8_cp8(void* smem, const void* gmem, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(cut_q6i8_smem(smem)), "l"(gmem), "r"(valid ? 8 : 0));
}

static __device__ __forceinline__ void cut_q6i8_mma16(int c[4], unsigned int a0,
                                                    unsigned int a1, unsigned int b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b), "r"(0));
}

// Bytes x in 0..63 -> int8 x - 32, without borrows between bytes.
static __device__ __forceinline__ unsigned int cut_q6i8_center(unsigned int x) {
    return ((x | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

static __device__ __forceinline__ float cut_q6i8_epilogue(float c, float d, uint fusion) {
    if (fusion == 1u) return c / (1.0f + __expf(-c));
    if (fusion == 2u) return c + d;
    if (fusion == 3u) return c * d;
    return c;
}

extern "C" __global__ void __launch_bounds__(256, 2) cut_main(const unsigned int* __restrict__ aQ,
                                    const float* __restrict__ aS,
                                    const unsigned int* __restrict__ bLo,
                                    const unsigned int* __restrict__ bHi,
                                    const unsigned int* __restrict__ bSc,
                                    const unsigned int* __restrict__ bD,
                                    const float* __restrict__ dataD,
                                    float* __restrict__ dataC,
                                    PushConstants pc) {
    __shared__ __align__(16) unsigned char As[Q6_STAGES][Q6_BM * Q6_LDS];
    __shared__ __align__(16) unsigned char Bl[Q6_STAGES][Q6_BN * 16];
    __shared__ __align__(16) unsigned char Bh[Q6_STAGES][Q6_BN * 8];
    __shared__ __align__(16) float sA[Q6_STAGES][Q6_BM];
    __shared__ float2 sB[Q6_STAGES][Q6_BN];

    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const int lane = (int)(tid & 31u);
    const uint gid = (uint)lane >> 2;
    const uint tig = (uint)lane & 3u;
    const uint warpM = warp >> 2;  // 0..1
    const uint warpN = warp & 3u;  // 0..3
    // M tiles vary fastest across the grid (see MatMulQ4I8NK.cu).
    const uint m0 = blockIdx.x * Q6_BM;
    const uint n0 = blockIdx.y * Q6_BN;
    const uint nb = pc.K >> 5;
    // Split-K: block z covers K blocks [kb0, kb0 + nloc) and writes raw
    // partial sums to slice z of C (SplitKReduce sums them and applies the
    // epilogue); without a split z is 0 and nloc = nb.
    const uint kb0 = pc.kSplit ? blockIdx.z * pc.kSplit : 0u;
    const uint nloc = pc.kSplit ? min(pc.kSplit, nb - kb0) : nb;
    float* __restrict__ outC = dataC + (size_t)blockIdx.z * pc.M * pc.strideC;
    const unsigned char* aBytes = reinterpret_cast<const unsigned char*>(aQ);
    const unsigned char* loBytes = reinterpret_cast<const unsigned char*>(bLo);
    const unsigned char* hiBytes = reinterpret_cast<const unsigned char*>(bHi);
    const unsigned char* scBytes = reinterpret_cast<const unsigned char*>(bSc);
    const half* dHalf = reinterpret_cast<const half*>(bD);

    // Issue the async copies of K-block kb into ring slot st. The weight
    // scales (d*sc0, d*sc1) are plain loads returned as exact fp32; the caller
    // stores them after its MMAs so the load latency overlaps the math.
    auto issue = [&](uint st, uint kb) -> float2 {
        const uint koff = kb * 32u;
        {
            uint r = tid >> 1, c = (tid & 1u) * 16u;
            uint gm = m0 + r;
            bool ok = gm < pc.M;
            cut_q6i8_cp16(&As[st][r * Q6_LDS + c],
                          aBytes + (size_t)(ok ? gm : 0u) * pc.K + koff + c, ok);
        }
        if (tid < Q6_BM / 4u) {
            cut_q6i8_cp16(&sA[st][tid * 4u], aS + (size_t)kb * pc.scaleAStride + m0 + tid * 4u, true);
        }
        float2 sb = make_float2(0.0f, 0.0f);
        if (tid < Q6_BN) {
            uint gn = n0 + tid;
            bool ok = gn < pc.N;
            size_t row = ok ? gn : 0u;
            cut_q6i8_cp16(&Bl[st][tid * 16u], loBytes + row * (pc.K >> 1) + kb * 16u, ok);
            cut_q6i8_cp8(&Bh[st][tid * 8u], hiBytes + row * (pc.K >> 2) + kb * 8u, ok);
            if (ok) {
                const unsigned short sc = *reinterpret_cast<const unsigned short*>(
                    scBytes + row * pc.scStride + kb * 2u);
                const float d = __half2float(dHalf[row * pc.dStride + (kb >> 3)]);
                sb = make_float2(d * (float)(signed char)(sc & 0xFFu),
                                 d * (float)(signed char)(sc >> 8));
            }
        }
        return sb;
    };

    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    #pragma unroll
    for (uint s = 0; s < Q6_STAGES - 1; ++s) {
        if (s < nloc) {
            float2 sb = issue(s, kb0 + s);
            if (tid < Q6_BN) sB[s][tid] = sb;
        }
        asm volatile("cp.async.commit_group;\n");
    }

    for (uint kb = 0; kb < nloc; ++kb) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(Q6_STAGES - 2));
        __syncthreads();

        const uint nk = kb + Q6_STAGES - 1;
        const uint nst = nk % Q6_STAGES;
        float2 sbNext = make_float2(0.0f, 0.0f);
        if (nk < nloc) sbNext = issue(nst, kb0 + nk);
        asm volatile("cp.async.commit_group;\n");

        const uint st = kb % Q6_STAGES;
        unsigned int a[4][4], b[4][2];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const unsigned char* p = &As[st][(warpM * 64u + mi * 16u + gid) * Q6_LDS + tig * 4u];
            a[mi][0] = *reinterpret_cast<const unsigned int*>(p);
            a[mi][1] = *reinterpret_cast<const unsigned int*>(p + 8 * Q6_LDS);
            a[mi][2] = *reinterpret_cast<const unsigned int*>(p + 16);
            a[mi][3] = *reinterpret_cast<const unsigned int*>(p + 8 * Q6_LDS + 16);
        }
        const unsigned int m4 = 0x0F0F0F0Fu, m2 = 0x03030303u;
        const uint hs = 2u * (tig >> 1);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint row = warpN * 32u + ni * 8u + gid;
            const unsigned int L = *reinterpret_cast<const unsigned int*>(&Bl[st][row * 16u + tig * 4u]);
            const unsigned int H = *reinterpret_cast<const unsigned int*>(&Bh[st][row * 8u + (tig & 1u) * 4u]);
            b[ni][0] = cut_q6i8_center((L & m4) | (((H >> hs) & m2) << 4));               // k = tig*4 .. +3
            b[ni][1] = cut_q6i8_center(((L >> 4) & m4) | (((H >> (hs + 4u)) & m2) << 4)); // k = 16 + tig*4 ..
        }
        float sa[4][2], s0[4][2], s1[4][2];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            sa[mi][0] = sA[st][warpM * 64u + mi * 16u + gid];
            sa[mi][1] = sA[st][warpM * 64u + mi * 16u + gid + 8u];
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float2 f = sB[st][warpN * 32u + ni * 8u + tig * 2u + e];
                s0[ni][e] = f.x;
                s1[ni][e] = f.y;
            }
        }
        // Combining the two halves in int32 first (one conversion instead of
        // two) measured 8% slower: the epilogue is not conversion-bound.
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int c0[4], c1[4];
                cut_q6i8_mma16(c0, a[mi][0], a[mi][1], b[ni][0]);
                cut_q6i8_mma16(c1, a[mi][2], a[mi][3], b[ni][1]);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float w = fmaf((float)c0[e], s0[ni][e & 1],
                                         (float)c1[e] * s1[ni][e & 1]);
                    acc[mi][ni][e] = fmaf(sa[mi][e >> 1], w, acc[mi][ni][e]);
                }
            }
        }

        if (nk < nloc && tid < Q6_BN) sB[nst][tid] = sbNext;
    }
    asm volatile("cp.async.wait_group 0;\n");

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int half_ = 0; half_ < 2; ++half_) {
            const uint gm = m0 + warpM * 64u + mi * 16u + gid + half_ * 8u;
            if (gm >= pc.M) continue;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint gn = n0 + warpN * 32u + ni * 8u + tig * 2u;
                const size_t idx = (size_t)gm * pc.strideC + gn;
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    if (gn + e < pc.N) {
                        float d = (pc.fusion >= 2u) ? dataD[idx + e] : 0.0f;
                        outC[idx + e] = cut_q6i8_epilogue(acc[mi][ni][half_ * 2 + e], d, pc.fusion);
                    }
                }
            }
        }
    }
}
