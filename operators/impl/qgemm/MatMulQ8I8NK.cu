// Native CUDA counterpart of MatMulQ8I8NK.shader — keep semantics in lockstep.
//
// C[M, N] = A[M, K] * B[N, K]^T with BOTH operands int8 in Q8_0-style blocks of
// 32 along K (A from Q8QuantizeRows, B = row-major Q8_0 weights):
//   C[m][n] = sum_kb  sA[kb][m] * sB[n][kb] * sum_{k in kb} qA[m][k] * qB[n][k]
// Integer tensor cores (mma.sync m16n8k32 .s8, Ampere+) compute each block's
// inner sum exactly; one MMA K-step is exactly one Q8 block, so its int32
// result is scaled into the fp32 accumulator right away.
//
// Tiling: 128 (M) x 128 (N) output tile per 256-thread block, 8 warps in a
// 2x4 grid each owning 64x32 (4 m16 x 4 n8 MMA tiles). K advances one block (32)
// per stage through a 3-stage cp.async ring; shared rows are padded to 48
// bytes so the fragment loads are bank-conflict-free.
//
// Epilogue (pc.fusion): 0 = C, 1 = silu(C), 2 = C + D, 3 = C * D, with D read
// at the same [M, strideC] index as C.
#include "ComputeOpsShared.h"

#define I8_BM 128
#define I8_BN 128
#define I8_LDS 48
#define I8_STAGES 3

struct PushConstants {
    uint M;
    uint N;
    uint K;
    uint scaleAStride;  // row stride of sA (floats; >= M rounded up to 128)
    uint scaleBStride;  // row stride of sB (halves; K/32 aligned to 4)
    uint strideC;       // row stride of C and D (floats)
    uint fusion;
    uint kSplit;        // K blocks per split (0 = no split; see SplitKReduce)
};

static __device__ __forceinline__ unsigned int cut_i8_smem(const void* p) {
    unsigned int a;
    asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
                 : "=r"(a) : "l"(p));
    return a;
}

// 16-byte async copy global -> shared; src-size 0 zero-fills (out-of-range rows).
static __device__ __forceinline__ void cut_i8_cp16(void* smem, const void* gmem, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(cut_i8_smem(smem)), "l"(gmem), "r"(valid ? 16 : 0));
}

// 8-byte async copy (always in range: callers pass valid rows).
static __device__ __forceinline__ void cut_i8_cp8(void* smem, const void* gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :: "r"(cut_i8_smem(smem)), "l"(gmem));
}

// ldmatrix.x4: four 8x8 b16 matrices; lane l supplies the row address for
// matrix l / 8. For int8 data each thread receives 4 consecutive bytes of row
// (l % 32) / 4 — exactly the m16n8k32 .s8 fragment layout.
static __device__ __forceinline__ void cut_i8_ldsm4(unsigned int r[4], const void* smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(cut_i8_smem(smem)));
}

static __device__ __forceinline__ void cut_i8_mma(int c[4], const unsigned int a[4],
                                                  const unsigned int b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}

static __device__ __forceinline__ float cut_i8_epilogue(float c, float d, uint fusion) {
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
                                    const half* __restrict__ bS,
                                    const float* __restrict__ dataD,
                                    float* __restrict__ dataC,
                                    PushConstants pc) {
    __shared__ __align__(16) unsigned char As[I8_STAGES][I8_BM * I8_LDS];
    __shared__ __align__(16) unsigned char Bs[I8_STAGES][I8_BN * I8_LDS];
    __shared__ __align__(16) float sA[I8_STAGES][I8_BM];
    // Weight scales arrive 4 K-blocks at a time (8 bytes per row) through a
    // double-buffered group: no per-step global load for any warp to wait on.
    __shared__ __align__(16) half sBg[2][I8_BN * 4];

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
    const uint m0 = blockIdx.x * I8_BM;
    const uint n0 = blockIdx.y * I8_BN;
    const uint nb = pc.K >> 5;
    // Split-K: block z covers K blocks [kb0, kb0 + nloc) and writes raw
    // partial sums to slice z of C (SplitKReduce sums them and applies the
    // epilogue); without a split z is 0 and nloc = nb.
    const uint kb0 = pc.kSplit ? blockIdx.z * pc.kSplit : 0u;
    const uint nloc = pc.kSplit ? min(pc.kSplit, nb - kb0) : nb;
    float* __restrict__ outC = dataC + (size_t)blockIdx.z * pc.M * pc.strideC;
    const unsigned char* aBytes = reinterpret_cast<const unsigned char*>(aQ);
    const unsigned char* bBytes = reinterpret_cast<const unsigned char*>(bQ);

    // Issue the async copies of K-block kb into ring slot st (and, every 4th
    // block, the next group of weight scales).
    auto issue = [&](uint st, uint kb) {
        const uint koff = kb * 32u;
        {
            uint r = tid >> 1, c = (tid & 1u) * 16u;
            uint gm = m0 + r;
            bool ok = gm < pc.M;
            cut_i8_cp16(&As[st][r * I8_LDS + c],
                        aBytes + (size_t)(ok ? gm : 0u) * pc.K + koff + c, ok);
        }
        if (tid < I8_BM / 4u) {
            cut_i8_cp16(&sA[st][tid * 4u], aS + (size_t)kb * pc.scaleAStride + m0 + tid * 4u, true);
        }
        {
            uint r = tid >> 1, c = (tid & 1u) * 16u;
            uint gn = n0 + r;
            bool ok = gn < pc.N;
            cut_i8_cp16(&Bs[st][r * I8_LDS + c],
                        bBytes + (size_t)(ok ? gn : 0u) * pc.K + koff + c, ok);
        }
        if ((kb & 3u) == 0u && tid < I8_BN) {
            // Out-of-range rows (gn >= N) read row 0; their outputs are dropped.
            const uint gn = n0 + tid < pc.N ? n0 + tid : 0u;
            cut_i8_cp8(&sBg[(kb >> 2) & 1u][tid * 4u],
                       bS + (size_t)gn * pc.scaleBStride + kb);
        }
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
    for (uint s = 0; s < I8_STAGES - 1; ++s) {
        if (s < nloc) issue(s, kb0 + s);
        asm volatile("cp.async.commit_group;\n");
    }

    for (uint kb = 0; kb < nloc; ++kb) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(I8_STAGES - 2));
        __syncthreads();

        // Refill the slot consumed last iteration (all warps are past it).
        const uint nk = kb + I8_STAGES - 1;
        const uint nst = nk % I8_STAGES;
        if (nk < nloc) issue(nst, kb0 + nk);
        asm volatile("cp.async.commit_group;\n");

        const uint st = kb % I8_STAGES;
        unsigned int a[4][4], b[4][2];
        {
            // A: matrices (rows 0-7 | 8-15) x (bytes 0-15 | 16-31) = a0..a3.
            const uint ar = (uint)(lane & 7) + (((uint)lane >> 3) & 1u) * 8u;
            const uint ac = ((uint)lane >> 4) * 16u;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                cut_i8_ldsm4(a[mi], &As[st][(warpM * 64u + mi * 16u + ar) * I8_LDS + ac]);
            // B: two n8 tiles per load, (rows 0-7 | 8-15) x (bytes 0-15 | 16-31).
            const uint br = (uint)(lane & 7) + ((uint)lane >> 4) * 8u;
            const uint bc = (((uint)lane >> 3) & 1u) * 16u;
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                unsigned int r[4];
                cut_i8_ldsm4(r, &Bs[st][(warpN * 32u + nj * 16u + br) * I8_LDS + bc]);
                b[2 * nj][0] = r[0]; b[2 * nj][1] = r[1];
                b[2 * nj + 1][0] = r[2]; b[2 * nj + 1][1] = r[3];
            }
        }
        float sa[4][2], sb[4][2];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            sa[mi][0] = sA[st][warpM * 64u + mi * 16u + gid];
            sa[mi][1] = sA[st][warpM * 64u + mi * 16u + gid + 8u];
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const half* g = &sBg[(kb >> 2) & 1u][(warpN * 32u + ni * 8u + tig * 2u) * 4u + (kb & 3u)];
            sb[ni][0] = __half2float(g[0]);
            sb[ni][1] = __half2float(g[4]);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int c[4];
                cut_i8_mma(c, a[mi], b[ni]);
                acc[mi][ni][0] = fmaf((float)c[0], sa[mi][0] * sb[ni][0], acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf((float)c[1], sa[mi][0] * sb[ni][1], acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf((float)c[2], sa[mi][1] * sb[ni][0], acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf((float)c[3], sa[mi][1] * sb[ni][1], acc[mi][ni][3]);
            }
        }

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
                        outC[idx + e] = cut_i8_epilogue(acc[mi][ni][half_ * 2 + e], d, pc.fusion);
                    }
                }
            }
        }
    }
}
