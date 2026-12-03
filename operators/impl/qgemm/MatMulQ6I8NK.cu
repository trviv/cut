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
// Same tiling / pipeline as MatMulQ4I8NK.cu: Q6_BM x 128 output tile per
// 256-thread block (8 warps in a 2 x 4 grid, (Q6_BM / 2) x 32 each), a
// Q6_STAGES-deep cp.async ring whose stages hold Q6_KS consecutive K blocks
// (whole-sector weight-row reads, fewer barriers; KS 2 x 2 stages is 11-23%
// faster than 1 x 3); all from the variant's defines. Short prompts
// (M <= 64) run MatMulQ6I8NKS.cu instead.
//
// Epilogue (pc.fusion): 0 = C, 1 = silu(C), 2 = C + D, 3 = C * D.
#include "ComputeOpsShared.h"

#ifndef Q6_BM
#define Q6_BM 128
#endif
#ifndef Q6_KS
#define Q6_KS 1
#endif
#ifndef Q6_STAGES
#define Q6_STAGES 3
#endif
#define Q6_BN 128
#define Q6_MI (Q6_BM / 32)          // m16 tiles per warp
#define Q6_LDS (Q6_KS * 32 + 16)    // A row stride (bytes)
#if Q6_KS == 1
#define Q6_LLDS 16                  // low-nibble row stride (conflict-free as is)
#define Q6_HLDS 8                   // high-bit row stride
#else
#define Q6_LLDS (Q6_KS * 16 + 16)
#define Q6_HLDS (Q6_KS == 2 ? 16 : Q6_KS * 8 + 16)
#endif
#if Q6_BM >= 128
#define Q6_MINB 2
#else
#define Q6_MINB 3
#endif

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

// ldmatrix.x4 (see MatMulQ8I8NK.cu): for int8 data each thread receives 4
// consecutive bytes of row (lane % 32) / 4 of each 8 x 16-byte matrix.
static __device__ __forceinline__ void cut_q6i8_ldsm4(unsigned int r[4], const void* smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(cut_q6i8_smem(smem)));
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

extern "C" __global__ void __launch_bounds__(256, Q6_MINB) cut_main(const unsigned int* __restrict__ aQ,
                                    const float* __restrict__ aS,
                                    const unsigned int* __restrict__ bLo,
                                    const unsigned int* __restrict__ bHi,
                                    const unsigned int* __restrict__ bSc,
                                    const unsigned int* __restrict__ bD,
                                    const float* __restrict__ dataD,
                                    float* __restrict__ dataC,
                                    PushConstants pc) {
    __shared__ __align__(16) unsigned char As[Q6_STAGES][Q6_BM * Q6_LDS];
    __shared__ __align__(16) unsigned char Bl[Q6_STAGES][Q6_BN * Q6_LLDS];
    __shared__ __align__(16) unsigned char Bh[Q6_STAGES][Q6_BN * Q6_HLDS];
    __shared__ __align__(16) float sA[Q6_STAGES][Q6_KS][Q6_BM];
    __shared__ float2 sB[Q6_STAGES][Q6_KS][Q6_BN];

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
    // epilogue); without a split z is 0 and nloc = nb. nloc is a multiple of
    // 8, so of Q6_KS too.
    const uint kb0 = pc.kSplit ? blockIdx.z * pc.kSplit : 0u;
    const uint nloc = pc.kSplit ? min(pc.kSplit, nb - kb0) : nb;
    const uint nsteps = nloc / Q6_KS;
    float* __restrict__ outC = dataC + (size_t)blockIdx.z * pc.M * pc.strideC;
    const unsigned char* aBytes = reinterpret_cast<const unsigned char*>(aQ);
    const unsigned char* loBytes = reinterpret_cast<const unsigned char*>(bLo);
    const unsigned char* hiBytes = reinterpret_cast<const unsigned char*>(bHi);
    const unsigned char* scBytes = reinterpret_cast<const unsigned char*>(bSc);
    const half* dHalf = reinterpret_cast<const half*>(bD);

    // Issue the async copies of K blocks [kb, kb + Q6_KS) into ring slot st.
    // The weight scales (int8 per 16-weight half, fp16 d of the super block)
    // are plain loads returned raw; the caller converts and stores them after
    // its MMAs so the load latency overlaps the math.
    struct RawScales { unsigned int sc[(Q6_KS + 1) / 2]; float d; };
    auto issue = [&](uint st, uint kb) -> RawScales {
        #pragma unroll
        for (uint c = tid; c < Q6_BM * Q6_KS * 2u; c += 256u) {
            const uint r = c / (Q6_KS * 2u), part = c % (Q6_KS * 2u);
            const uint gm = m0 + r;
            const bool ok = gm < pc.M;
            cut_q6i8_cp16(&As[st][r * Q6_LDS + part * 16u],
                          aBytes + (size_t)(ok ? gm : 0u) * pc.K + kb * 32u + part * 16u, ok);
        }
        #pragma unroll
        for (uint c = tid; c < Q6_KS * (Q6_BM / 4u); c += 256u) {
            const uint j = c / (Q6_BM / 4u), q = c % (Q6_BM / 4u);
            cut_q6i8_cp16(&sA[st][j][q * 4u], aS + (size_t)(kb + j) * pc.scaleAStride + m0 + q * 4u, true);
        }
        #pragma unroll
        for (uint c = tid; c < Q6_BN * Q6_KS; c += 256u) {
            const uint r = c / Q6_KS, part = c % Q6_KS;
            const uint gn = n0 + r;
            const bool ok = gn < pc.N;
            cut_q6i8_cp16(&Bl[st][r * Q6_LLDS + part * 16u],
                          loBytes + (size_t)(ok ? gn : 0u) * (pc.K >> 1) + (kb + part) * 16u, ok);
        }
#if Q6_KS == 1
        if (tid < Q6_BN) {
            const uint gn = n0 + tid;
            const bool ok = gn < pc.N;
            cut_q6i8_cp8(&Bh[st][tid * Q6_HLDS], hiBytes + (size_t)(ok ? gn : 0u) * (pc.K >> 2) + kb * 8u, ok);
        }
#else
        #pragma unroll
        for (uint c = tid; c < Q6_BN * (Q6_KS / 2u); c += 256u) {
            const uint r = c / (Q6_KS / 2u), part = c % (Q6_KS / 2u);
            const uint gn = n0 + r;
            const bool ok = gn < pc.N;
            cut_q6i8_cp16(&Bh[st][r * Q6_HLDS + part * 16u],
                          hiBytes + (size_t)(ok ? gn : 0u) * (pc.K >> 2) + kb * 8u + part * 16u, ok);
        }
#endif
        RawScales raw;
        #pragma unroll
        for (uint j = 0; j < (Q6_KS + 1) / 2; ++j) raw.sc[j] = 0u;
        raw.d = 0.0f;
        if (tid < Q6_BN) {
            const uint gn = n0 + tid;
            if (gn < pc.N) {
                const unsigned char* sp = scBytes + (size_t)gn * pc.scStride + kb * 2u;
#if Q6_KS == 1
                raw.sc[0] = *reinterpret_cast<const unsigned short*>(sp);
#elif Q6_KS == 2
                raw.sc[0] = *reinterpret_cast<const unsigned int*>(sp);
#else
                { const uint2 t = *reinterpret_cast<const uint2*>(sp); raw.sc[0] = t.x; raw.sc[1] = t.y; }
#endif
                raw.d = __half2float(dHalf[(size_t)gn * pc.dStride + (kb >> 3)]);
            }
        }
        return raw;
    };
    // Exact fp32 (d*sc0, d*sc1) of the raw scales into sB slot st.
    auto storeScales = [&](uint st, RawScales raw) {
        #pragma unroll
        for (uint j = 0; j < Q6_KS; ++j) {
            const unsigned int p = raw.sc[j >> 1] >> (16u * (j & 1u));
            sB[st][j][tid] = make_float2(raw.d * (float)(signed char)(p & 0xFFu),
                                         raw.d * (float)(signed char)((p >> 8) & 0xFFu));
        }
    };

    float acc[Q6_MI][4][4];
    #pragma unroll
    for (int i = 0; i < Q6_MI; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    #pragma unroll
    for (uint s = 0; s < Q6_STAGES - 1; ++s) {
        if (s < nsteps) {
            const RawScales raw = issue(s, kb0 + s * Q6_KS);
            if (tid < Q6_BN) storeScales(s, raw);
        }
        asm volatile("cp.async.commit_group;\n");
    }

    // A fragment addressing for ldmatrix.x4: matrices (rows 0-7 | 8-15) x
    // (bytes 0-15 | 16-31) of a block = a0..a3, i.e. the (a0, a1) pair of
    // each 16-weight half for m16n8k16.
    const uint ar = (uint)(lane & 7) + (((uint)lane >> 3) & 1u) * 8u;
    const uint ac = ((uint)lane >> 4) * 16u;
    const unsigned int m4 = 0x0F0F0F0Fu, m2 = 0x03030303u;
    const uint hs = 2u * (tig >> 1);

    for (uint step = 0; step < nsteps; ++step) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(Q6_STAGES - 2));
        __syncthreads();

        const uint nk = step + Q6_STAGES - 1;
        const uint nst = nk % Q6_STAGES;
        RawScales rawNext;
        if (nk < nsteps) rawNext = issue(nst, kb0 + nk * Q6_KS);
        asm volatile("cp.async.commit_group;\n");

        const uint st = step % Q6_STAGES;
        #pragma unroll
        for (uint j = 0; j < Q6_KS; ++j) {
            unsigned int a[Q6_MI][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < Q6_MI; ++mi)
                cut_q6i8_ldsm4(a[mi], &As[st][(warpM * (Q6_BM / 2u) + mi * 16u + ar) * Q6_LDS + j * 32u + ac]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint row = warpN * 32u + ni * 8u + gid;
                const unsigned int L = *reinterpret_cast<const unsigned int*>(&Bl[st][row * Q6_LLDS + j * 16u + tig * 4u]);
                const unsigned int H = *reinterpret_cast<const unsigned int*>(&Bh[st][row * Q6_HLDS + j * 8u + (tig & 1u) * 4u]);
                b[ni][0] = cut_q6i8_center((L & m4) | (((H >> hs) & m2) << 4));               // k = tig*4 .. +3
                b[ni][1] = cut_q6i8_center(((L >> 4) & m4) | (((H >> (hs + 4u)) & m2) << 4)); // k = 16 + tig*4 ..
            }
            float sa[Q6_MI][2], s0[4][2], s1[4][2];
            #pragma unroll
            for (int mi = 0; mi < Q6_MI; ++mi) {
                sa[mi][0] = sA[st][j][warpM * (Q6_BM / 2u) + mi * 16u + gid];
                sa[mi][1] = sA[st][j][warpM * (Q6_BM / 2u) + mi * 16u + gid + 8u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float2 f = sB[st][j][warpN * 32u + ni * 8u + tig * 2u + e];
                    s0[ni][e] = f.x;
                    s1[ni][e] = f.y;
                }
            }
            // Combining the two halves in int32 first (one conversion instead
            // of two) measured 8% slower: the epilogue is not conversion-bound.
            #pragma unroll
            for (int mi = 0; mi < Q6_MI; ++mi) {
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
        }

        if (nk < nsteps && tid < Q6_BN) storeScales(nst, rawNext);
    }
    asm volatile("cp.async.wait_group 0;\n");

    #pragma unroll
    for (int mi = 0; mi < Q6_MI; ++mi) {
        #pragma unroll
        for (int half_ = 0; half_ < 2; ++half_) {
            const uint gm = m0 + warpM * (Q6_BM / 2u) + mi * 16u + gid + half_ * 8u;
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
