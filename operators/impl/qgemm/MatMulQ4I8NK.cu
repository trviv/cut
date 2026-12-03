// Native CUDA counterpart of MatMulQ4I8NK.shader — keep semantics in lockstep.
//
// Prefill GEMM over row-major Q4 weights ("Q4NK", exact GGUF Q4_K) with int8
// activations, on integer tensor cores (mma.sync m16n8k32 .s8):
//   C[m][n] = sum_kb  dA*s * sum_k qA[m][k] * q[n][k]  +  m' * dA*sum_k qA[m][k]
// Per 32-weight block w = q * s + m' with s = d*sc, m' = -dmin*m (q in 0..15;
// 6-bit sc, m bytes in bS, the super block's fp16 (d, dmin) in bDM);
// 16 bytes hold a block, byte j = q[j] | q[j + 16] << 4, so one 32-bit read
// masked to low / high nibbles is exactly the k and k + 16 halves of the MMA
// B fragment. dA and dA*sum(qA) are planes 0 / 1 of aS (Q8QuantizeRows).
//
// Tiling: Q4_BM x 128 output tile per 256-thread block (8 warps in a 2 x 4
// grid, (Q4_BM / 2) x 32 each), a Q4_STAGES-deep cp.async ring whose stages
// hold Q4_KS consecutive K blocks (the variant's defines). Q4_KS >= 2 makes
// every weight-row read at least one whole 32-byte sector (with one 16-byte
// block per stage the other half had to survive in L2 until the next stage)
// and halves the barriers: KS 2 x 2 stages is 5-6% faster than 1 x 3 at
// 430-1480 rows. Short prompts (M <= 64) run MatMulQ4I8NKS.cu instead.
//
// Epilogue (pc.fusion): 0 = C, 1 = silu(C), 2 = C + D, 3 = C * D.
#include "ComputeOpsShared.h"

#ifndef Q4_BM
#define Q4_BM 128
#endif
#ifndef Q4_KS
#define Q4_KS 1
#endif
#ifndef Q4_STAGES
#define Q4_STAGES 3
#endif
#define Q4_BN 128
#define Q4_MI (Q4_BM / 32)          // m16 tiles per warp
#define Q4_LDS (Q4_KS * 32 + 16)    // A row stride (bytes; pad keeps fragment loads conflict-free)
// B row stride (bytes): padded so the fragment reads are conflict-free; a
// single 16-byte block per row already is.
#if Q4_KS == 1
#define Q4_BLDS 16
#else
#define Q4_BLDS (Q4_KS * 16 + 16)
#endif
// Smaller tiles hold fewer accumulators: let more blocks share an SM.
#if Q4_BM >= 128
#define Q4_MINB 2
#else
#define Q4_MINB 3
#endif

struct PushConstants {
    uint M;
    uint N;
    uint K;
    uint scaleAStride;  // row stride of sA (floats; >= M rounded up to 128)
    uint scaleBStride;  // row stride of bS ((sc, m) byte pairs)
    uint strideC;       // row stride of C and D (floats)
    uint fusion;
    uint dmStride;      // row stride of bDM ((d, dmin) fp16 pairs)
    uint kSplit;        // K blocks per split (0 = no split; see SplitKReduce)
};

static __device__ __forceinline__ unsigned int cut_q4i8_smem(const void* p) {
    unsigned int a;
    asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
                 : "=r"(a) : "l"(p));
    return a;
}

// 16-byte async copy global -> shared; src-size 0 zero-fills (out-of-range rows).
static __device__ __forceinline__ void cut_q4i8_cp16(void* smem, const void* gmem, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(cut_q4i8_smem(smem)), "l"(gmem), "r"(valid ? 16 : 0));
}

// ldmatrix.x4 (see MatMulQ8I8NK.cu): for int8 data each thread receives 4
// consecutive bytes of row (lane % 32) / 4 of each 8 x 16-byte matrix.
static __device__ __forceinline__ void cut_q4i8_ldsm4(unsigned int r[4], const void* smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(cut_q4i8_smem(smem)));
}

static __device__ __forceinline__ void cut_q4i8_mma(int c[4], const unsigned int a[4],
                                                  const unsigned int b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}

static __device__ __forceinline__ float cut_q4i8_epilogue(float c, float d, uint fusion) {
    if (fusion == 1u) return c / (1.0f + __expf(-c));
    if (fusion == 2u) return c + d;
    if (fusion == 3u) return c * d;
    return c;
}

// Two blocks per SM (<= 128 registers) for 128-row tiles: at one 8-warp
// block the GEMM was latency-bound (16.7% occupancy, every throughput metric
// under 40%).
extern "C" __global__ void __launch_bounds__(256, Q4_MINB) cut_main(const unsigned int* __restrict__ aQ,
                                    const float* __restrict__ aS,
                                    const unsigned int* __restrict__ bQ,
                                    const unsigned int* __restrict__ bS,
                                    const unsigned int* __restrict__ bDM,
                                    const float* __restrict__ dataD,
                                    float* __restrict__ dataC,
                                    PushConstants pc) {
    __shared__ __align__(16) unsigned char As[Q4_STAGES][Q4_BM * Q4_LDS];
    __shared__ __align__(16) unsigned char Bs[Q4_STAGES][Q4_BN * Q4_BLDS];
    __shared__ __align__(16) float sA[Q4_STAGES][Q4_KS][Q4_BM];
    __shared__ __align__(16) float sA1[Q4_STAGES][Q4_KS][Q4_BM];
    __shared__ float2 sB[Q4_STAGES][Q4_KS][Q4_BN];

    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const int lane = (int)(tid & 31u);
    const uint gid = (uint)lane >> 2;
    const uint tig = (uint)lane & 3u;
    const uint warpM = warp >> 2;  // 0..1
    const uint warpN = warp & 3u;  // 0..3
    // M tiles vary fastest across the grid, so the blocks sharing a weight
    // tile run together and it is fetched from DRAM once (served from L2 to
    // the other M tiles) instead of once per M tile.
    const uint m0 = blockIdx.x * Q4_BM;
    const uint n0 = blockIdx.y * Q4_BN;
    const uint nb = pc.K >> 5;
    // Split-K: block z covers K blocks [kb0, kb0 + nloc) and writes raw
    // partial sums to slice z of C (SplitKReduce sums them and applies the
    // epilogue); without a split z is 0 and nloc = nb. nloc is a multiple of
    // 8 (K % 256 == 0, kSplit % 8 == 0), so of Q4_KS too.
    const uint kb0 = pc.kSplit ? blockIdx.z * pc.kSplit : 0u;
    const uint nloc = pc.kSplit ? min(pc.kSplit, nb - kb0) : nb;
    const uint nsteps = nloc / Q4_KS;
    float* __restrict__ outC = dataC + (size_t)blockIdx.z * pc.M * pc.strideC;
    const unsigned char* aBytes = reinterpret_cast<const unsigned char*>(aQ);
    const unsigned char* bBytes = reinterpret_cast<const unsigned char*>(bQ);
    const unsigned char* sBytes = reinterpret_cast<const unsigned char*>(bS);

    // Issue the async copies of K blocks [kb, kb + Q4_KS) into ring slot st.
    // The weight (sc, m) bytes and the super block's (d, dmin) are plain
    // loads returned raw; the caller converts and stores them after its MMAs,
    // so the load latency overlaps the math instead of stalling the issue.
    // All Q4_KS blocks share one super block (Q4_KS | 8).
    struct RawScales { unsigned int scm[(Q4_KS + 1) / 2]; unsigned int dm; };
    auto issue = [&](uint st, uint kb) -> RawScales {
        #pragma unroll
        for (uint c = tid; c < Q4_BM * Q4_KS * 2u; c += 256u) {
            const uint r = c / (Q4_KS * 2u), part = c % (Q4_KS * 2u);
            const uint gm = m0 + r;
            const bool ok = gm < pc.M;
            cut_q4i8_cp16(&As[st][r * Q4_LDS + part * 16u],
                          aBytes + (size_t)(ok ? gm : 0u) * pc.K + kb * 32u + part * 16u, ok);
        }
        #pragma unroll
        for (uint c = tid; c < Q4_KS * (Q4_BM / 4u) * 2u; c += 256u) {
            const uint plane = c / (Q4_KS * (Q4_BM / 4u));
            const uint rem = c % (Q4_KS * (Q4_BM / 4u));
            const uint j = rem / (Q4_BM / 4u), q = rem % (Q4_BM / 4u);
            float* dst = plane ? &sA1[st][j][q * 4u] : &sA[st][j][q * 4u];
            cut_q4i8_cp16(dst, aS + (size_t)(plane * nb + kb + j) * pc.scaleAStride + m0 + q * 4u, true);
        }
        #pragma unroll
        for (uint c = tid; c < Q4_BN * Q4_KS; c += 256u) {
            const uint r = c / Q4_KS, part = c % Q4_KS;
            const uint gn = n0 + r;
            const bool ok = gn < pc.N;
            cut_q4i8_cp16(&Bs[st][r * Q4_BLDS + part * 16u],
                          bBytes + (size_t)(ok ? gn : 0u) * (pc.K >> 1) + (kb + part) * 16u, ok);
        }
        RawScales raw;
        #pragma unroll
        for (uint j = 0; j < (Q4_KS + 1) / 2; ++j) raw.scm[j] = 0u;
        raw.dm = 0u;
        if (tid < Q4_BN) {
            const uint gn = n0 + tid;
            if (gn < pc.N) {
                const unsigned char* sp = sBytes + ((size_t)gn * pc.scaleBStride + kb) * 2u;
#if Q4_KS == 1
                raw.scm[0] = *reinterpret_cast<const unsigned short*>(sp);
#elif Q4_KS == 2
                raw.scm[0] = *reinterpret_cast<const unsigned int*>(sp);
#elif Q4_KS == 4
                { const uint2 t = *reinterpret_cast<const uint2*>(sp); raw.scm[0] = t.x; raw.scm[1] = t.y; }
#else
                { const uint4 t = *reinterpret_cast<const uint4*>(sp);
                  raw.scm[0] = t.x; raw.scm[1] = t.y; raw.scm[2] = t.z; raw.scm[3] = t.w; }
#endif
                raw.dm = bDM[(size_t)gn * pc.dmStride + (kb >> 3)];
            }
        }
        return raw;
    };
    // Exact fp32 (s, m') of the raw scales into sB slot st.
    auto storeScales = [&](uint st, RawScales raw) {
        const float2 f = __half22float2(*reinterpret_cast<__half2*>(&raw.dm));
        #pragma unroll
        for (uint j = 0; j < Q4_KS; ++j) {
            const unsigned int p = raw.scm[j >> 1] >> (16u * (j & 1u));
            sB[st][j][tid] = make_float2(f.x * (float)(p & 0xFFu), -f.y * (float)((p >> 8) & 0xFFu));
        }
    };

    float acc[Q4_MI][4][4];
    #pragma unroll
    for (int i = 0; i < Q4_MI; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // Prologue: fill the first STAGES-1 slots.
    #pragma unroll
    for (uint s = 0; s < Q4_STAGES - 1; ++s) {
        if (s < nsteps) {
            const RawScales raw = issue(s, kb0 + s * Q4_KS);
            if (tid < Q4_BN) storeScales(s, raw);
        }
        asm volatile("cp.async.commit_group;\n");
    }

    // A fragment addressing for ldmatrix.x4: matrices (rows 0-7 | 8-15) x
    // (bytes 0-15 | 16-31) of a block = a0..a3.
    const uint ar = (uint)(lane & 7) + (((uint)lane >> 3) & 1u) * 8u;
    const uint ac = ((uint)lane >> 4) * 16u;

    for (uint step = 0; step < nsteps; ++step) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(Q4_STAGES - 2));
        __syncthreads();

        // Refill the slot consumed last iteration (all warps are past it).
        const uint nk = step + Q4_STAGES - 1;
        const uint nst = nk % Q4_STAGES;
        RawScales rawNext;
        if (nk < nsteps) rawNext = issue(nst, kb0 + nk * Q4_KS);
        asm volatile("cp.async.commit_group;\n");

        const uint st = step % Q4_STAGES;
        #pragma unroll
        for (uint j = 0; j < Q4_KS; ++j) {
            unsigned int a[Q4_MI][4], b[4][2];
            #pragma unroll
            for (int mi = 0; mi < Q4_MI; ++mi)
                cut_q4i8_ldsm4(a[mi], &As[st][(warpM * (Q4_BM / 2u) + mi * 16u + ar) * Q4_LDS + j * 32u + ac]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const unsigned int w = *reinterpret_cast<const unsigned int*>(
                    &Bs[st][(warpN * 32u + ni * 8u + gid) * Q4_BLDS + j * 16u + tig * 4u]);
                b[ni][0] = w & 0x0F0F0F0Fu;          // k = tig*4 .. +3
                b[ni][1] = (w >> 4) & 0x0F0F0F0Fu;   // k = 16 + tig*4 .. +3
            }
            float sa[Q4_MI][2], sa1[Q4_MI][2], sb[4][2], mb[4][2];
            #pragma unroll
            for (int mi = 0; mi < Q4_MI; ++mi) {
                const uint r = warpM * (Q4_BM / 2u) + mi * 16u + gid;
                sa[mi][0] = sA[st][j][r];
                sa[mi][1] = sA[st][j][r + 8u];
                sa1[mi][0] = sA1[st][j][r];
                sa1[mi][1] = sA1[st][j][r + 8u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float2 f = sB[st][j][warpN * 32u + ni * 8u + tig * 2u + e];
                    sb[ni][e] = f.x;
                    mb[ni][e] = f.y;
                }
            }
            #pragma unroll
            for (int mi = 0; mi < Q4_MI; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int c[4];
                    cut_q4i8_mma(c, a[mi], b[ni]);
                    acc[mi][ni][0] = fmaf((float)c[0], sa[mi][0] * sb[ni][0],
                                          fmaf(sa1[mi][0], mb[ni][0], acc[mi][ni][0]));
                    acc[mi][ni][1] = fmaf((float)c[1], sa[mi][0] * sb[ni][1],
                                          fmaf(sa1[mi][0], mb[ni][1], acc[mi][ni][1]));
                    acc[mi][ni][2] = fmaf((float)c[2], sa[mi][1] * sb[ni][0],
                                          fmaf(sa1[mi][1], mb[ni][0], acc[mi][ni][2]));
                    acc[mi][ni][3] = fmaf((float)c[3], sa[mi][1] * sb[ni][1],
                                          fmaf(sa1[mi][1], mb[ni][1], acc[mi][ni][3]));
                }
            }
        }

        // Slot nst is not read before iteration nk, >= 2 barriers from now.
        if (nk < nsteps && tid < Q4_BN) storeScales(nst, rawNext);
    }
    asm volatile("cp.async.wait_group 0;\n");

    #pragma unroll
    for (int mi = 0; mi < Q4_MI; ++mi) {
        #pragma unroll
        for (int half_ = 0; half_ < 2; ++half_) {
            const uint gm = m0 + warpM * (Q4_BM / 2u) + mi * 16u + gid + half_ * 8u;
            if (gm >= pc.M) continue;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint gn = n0 + warpN * 32u + ni * 8u + tig * 2u;
                const size_t idx = (size_t)gm * pc.strideC + gn;
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    if (gn + e < pc.N) {
                        float d = (pc.fusion >= 2u) ? dataD[idx + e] : 0.0f;
                        outC[idx + e] = cut_q4i8_epilogue(acc[mi][ni][half_ * 2 + e], d, pc.fusion);
                    }
                }
            }
        }
    }
}
