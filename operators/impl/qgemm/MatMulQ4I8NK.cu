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
// Same tiling / pipeline as MatMulQ8I8NK.cu: 128 x 128 output tile per
// 256-thread block (8 warps, 64 x 32 each), 3-stage cp.async ring.
//
// Epilogue (pc.fusion): 0 = C, 1 = silu(C), 2 = C + D, 3 = C * D.
#include "ComputeOpsShared.h"

#define Q4_BM 128
#define Q4_BN 128
#define Q4_LDS 48   // A rows (32 bytes + pad)
#define Q4_BROW 16  // B rows: one 16-byte Q4 block (conflict-free as is)
#define Q4_STAGES 3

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

// Two blocks per SM (<= 128 registers): at one 8-warp block the GEMM was
// latency-bound (16.7% occupancy, every throughput metric under 40%).
extern "C" __global__ void __launch_bounds__(256, 2) cut_main(const unsigned int* __restrict__ aQ,
                                    const float* __restrict__ aS,
                                    const unsigned int* __restrict__ bQ,
                                    const unsigned int* __restrict__ bS,
                                    const unsigned int* __restrict__ bDM,
                                    const float* __restrict__ dataD,
                                    float* __restrict__ dataC,
                                    PushConstants pc) {
    __shared__ __align__(16) unsigned char As[Q4_STAGES][Q4_BM * Q4_LDS];
    __shared__ __align__(16) unsigned char Bs[Q4_STAGES][Q4_BN * Q4_BROW];
    __shared__ __align__(16) float sA[Q4_STAGES][Q4_BM];
    __shared__ __align__(16) float sA1[Q4_STAGES][Q4_BM];
    __shared__ float2 sB[Q4_STAGES][Q4_BN];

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
    // epilogue); without a split z is 0 and nloc = nb.
    const uint kb0 = pc.kSplit ? blockIdx.z * pc.kSplit : 0u;
    const uint nloc = pc.kSplit ? min(pc.kSplit, nb - kb0) : nb;
    float* __restrict__ outC = dataC + (size_t)blockIdx.z * pc.M * pc.strideC;
    const unsigned char* aBytes = reinterpret_cast<const unsigned char*>(aQ);
    const unsigned char* bBytes = reinterpret_cast<const unsigned char*>(bQ);

    // Issue the async copies of K-block kb into ring slot st. The weight
    // (scale, min) pair is plain loads returned to the caller as exact fp32,
    // which stores it after its MMAs so the load latency overlaps the math.
    auto issue = [&](uint st, uint kb) -> float2 {
        const uint koff = kb * 32u;
        {
            uint r = tid >> 1, c = (tid & 1u) * 16u;
            uint gm = m0 + r;
            bool ok = gm < pc.M;
            cut_q4i8_cp16(&As[st][r * Q4_LDS + c],
                        aBytes + (size_t)(ok ? gm : 0u) * pc.K + koff + c, ok);
        }
        if (tid < Q4_BM / 4u) {
            cut_q4i8_cp16(&sA[st][tid * 4u], aS + (size_t)kb * pc.scaleAStride + m0 + tid * 4u, true);
        } else if (tid < Q4_BM / 2u) {
            uint i = tid - Q4_BM / 4u;
            cut_q4i8_cp16(&sA1[st][i * 4u],
                          aS + (size_t)(nb + kb) * pc.scaleAStride + m0 + i * 4u, true);
        }
        float2 sm = make_float2(0.0f, 0.0f);
        if (tid < Q4_BN) {
            uint gn = n0 + tid;
            bool ok = gn < pc.N;
            cut_q4i8_cp16(&Bs[st][tid * Q4_BROW],
                          bBytes + (size_t)(ok ? gn : 0u) * (pc.K >> 1) + kb * 16u, ok);
            if (ok) {
                const unsigned int scm = reinterpret_cast<const unsigned short*>(bS)
                    [(size_t)gn * pc.scaleBStride + kb];
                unsigned int dmw = bDM[(size_t)gn * pc.dmStride + (kb >> 3)];
                const float2 f = __half22float2(*reinterpret_cast<__half2*>(&dmw));
                sm = make_float2(f.x * (float)(scm & 0xFFu), -f.y * (float)(scm >> 8));
            }
        }
        return sm;
    };

    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // Prologue: fill the first STAGES-1 slots.
    #pragma unroll
    for (uint s = 0; s < Q4_STAGES - 1; ++s) {
        if (s < nloc) {
            float2 sb = issue(s, kb0 + s);
            if (tid < Q4_BN) sB[s][tid] = sb;
        }
        asm volatile("cp.async.commit_group;\n");
    }

    for (uint kb = 0; kb < nloc; ++kb) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(Q4_STAGES - 2));
        __syncthreads();

        // Refill the slot consumed last iteration (all warps are past it).
        const uint nk = kb + Q4_STAGES - 1;
        const uint nst = nk % Q4_STAGES;
        float2 sbNext = make_float2(0.0f, 0.0f);
        if (nk < nloc) sbNext = issue(nst, kb0 + nk);
        asm volatile("cp.async.commit_group;\n");

        const uint st = kb % Q4_STAGES;
        unsigned int a[4][4], b[4][2];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const unsigned char* p = &As[st][(warpM * 64u + mi * 16u + gid) * Q4_LDS + tig * 4u];
            a[mi][0] = *reinterpret_cast<const unsigned int*>(p);
            a[mi][1] = *reinterpret_cast<const unsigned int*>(p + 8 * Q4_LDS);
            a[mi][2] = *reinterpret_cast<const unsigned int*>(p + 16);
            a[mi][3] = *reinterpret_cast<const unsigned int*>(p + 8 * Q4_LDS + 16);
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const unsigned int w = *reinterpret_cast<const unsigned int*>(
                &Bs[st][(warpN * 32u + ni * 8u + gid) * Q4_BROW + tig * 4u]);
            b[ni][0] = w & 0x0F0F0F0Fu;          // k = tig*4 .. +3
            b[ni][1] = (w >> 4) & 0x0F0F0F0Fu;   // k = 16 + tig*4 .. +3
        }
        float sa[4][2], sa1[4][2], sb[4][2], mb[4][2];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            sa[mi][0] = sA[st][warpM * 64u + mi * 16u + gid];
            sa[mi][1] = sA[st][warpM * 64u + mi * 16u + gid + 8u];
            sa1[mi][0] = sA1[st][warpM * 64u + mi * 16u + gid];
            sa1[mi][1] = sA1[st][warpM * 64u + mi * 16u + gid + 8u];
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float2 f = sB[st][warpN * 32u + ni * 8u + tig * 2u + e];
                sb[ni][e] = f.x;
                mb[ni][e] = f.y;
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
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

        // Slot nst is not read before iteration nk, >= 2 barriers from now.
        if (nk < nloc && tid < Q4_BN) sB[nst][tid] = sbNext;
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
                        outC[idx + e] = cut_q4i8_epilogue(acc[mi][ni][half_ * 2 + e], d, pc.fusion);
                    }
                }
            }
        }
    }
}
