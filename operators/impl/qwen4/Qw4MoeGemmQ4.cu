// Native CUDA counterpart of Qw4MoeGemmQ4.shader — keep semantics in lockstep.
//
// Grouped MoE prefill GEMM (qwen4exp): qgemm/MatMulQ4I8NKS.cu with its M tiles
// taken from a Qw4MoeSort plan. Tile blockIdx.y covers sorted activation rows
// [first, end) of one expert e and multiplies them by that expert's weights,
// rows [e * N, e * N + N) of the stacked expert matrix; C rows are the sorted
// rows. Grids are sized for the worst case: tiles past plan[0] exit at once.
// The activation scale planes are read for MT rows past every tile start, so
// scaleAStride must leave SK_MT rows of slack past the last used row.
//
// Original notes:
//
// Skinny prefill GEMM (short prompts, M <= a few dozen rows) over row-major Q4
// weights ("Q4NK", exact GGUF Q4_K; layout and math as MatMulQ4I8NK.cu) with
// int8 activations:
//   C[m][n] = sum_kb  dA*s * sum_k qA[m][k] * q[n][k]  +  m' * dA*sum_k qA[m][k]
//
// At small M the GEMM is a weight stream: the tiled kernel's 128-row (or
// even 32-row) activation tiles mostly multiply zero padding, and staging the
// weights through shared memory leaves too few bytes in flight to saturate
// DRAM. Here the operands are swapped on the tensor cores — 16 WEIGHT rows are
// the m16 side of mma.sync m16n8k32 and 8 tokens the n8 side — so M pads only
// to a multiple of 8. Every warp streams its own 16 weight rows through a
// SK_ST-deep cp.async ring, eight lanes per 128-byte row piece so that every
// sector is fetched once (fragment-shaped 4-byte loads straight into
// registers touched each 32-byte sector twice and left 38% of the L2 traffic
// redundant). The Q4NK byte layout (byte j = q[j] | q[j + 16] << 4) makes the
// 32-bit word at bytes 4*tig of a row exactly the a0 (low nibbles) / a2 (high
// nibbles) fragment registers. Activations (all SK_MT tokens of a chunk,
// shared by the block's 4 warps) ride in the same ring.
//
// Block: 4 row groups (warps) x 16 weight rows = 64 output columns n, SK_MT
// tokens (blockIdx.y tiles M), times SK_KG K groups that take alternate K
// blocks of every chunk (same staged tiles, so no extra traffic) and are summed
// through shared memory at the end: at short prompts the grid is small and
// each warp's MMA -> FMA chain long, so more warps per tile is what hides
// the latency. Split-K as MatMulQ4I8NK (blockIdx.z, kSplit).
// Epilogue (pc.fusion): 0 = C, 1 = silu(C), 2 = C + D, 3 = C * D.
#include "ComputeOpsShared.h"

#ifndef SK_MT
#define SK_MT 32
#endif
#if SK_MT % 16 != 0
#error "SK_MT must be a multiple of 16 (token tiles are loaded in pairs)"
#endif
#ifndef SK_CK
#define SK_CK 4                  // K blocks (of 32) per chunk; divides 8
#endif
#ifndef SK_ST
#define SK_ST 4                  // ring stages
#endif
#ifndef SK_KG
#define SK_KG 2                  // warp groups splitting each chunk's K blocks
#endif
#if SK_CK % SK_KG != 0
#error "SK_KG must divide SK_CK"
#endif
#define SK_THREADS (128 * SK_KG)
#define SK_NT (SK_MT / 8)        // n8 token tiles
#define SK_LDS (SK_CK * 32 + 16) // activation row stride in shared (bytes)
#define SK_WLDS (SK_CK * 16 + 16) // weight row stride in shared (bytes)
#define SK_ROWS 64               // weight rows (output columns) per block

struct PushConstants {
    uint M;
    uint N;
    uint K;
    uint scaleAStride;  // row stride of aS (floats; >= M rounded up to 128)
    uint scaleBStride;  // row stride of bS ((sc, m) byte pairs)
    uint strideC;       // row stride of C and D (floats)
    uint fusion;
    uint dmStride;      // row stride of bDM ((d, dmin) fp16 pairs)
    uint kSplit;        // K blocks per split (0 = no split; see SplitKReduce)
    uint eBase;         // experts [eBase, eBase + eCount) only; the weights
    uint eCount;        // hold that range, expert eBase first
};

static __device__ __forceinline__ unsigned int cut_mq4s_smem(const void* p) {
    unsigned int a;
    asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
                 : "=r"(a) : "l"(p));
    return a;
}

static __device__ __forceinline__ void cut_mq4s_cp16(void* smem, const void* gmem, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(cut_mq4s_smem(smem)), "l"(gmem), "r"(valid ? 16 : 0));
}

// ldmatrix.x4: lane l addresses row l % 8 of matrix l / 8; each thread gets 4
// bytes (row lane / 4, bytes 4 * (lane % 4)) of each 8 x 16-byte matrix.
static __device__ __forceinline__ void cut_mq4s_ldsm4(unsigned int r[4], const void* smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(cut_mq4s_smem(smem)));
}

static __device__ __forceinline__ void cut_mq4s_mma(int c[4], unsigned int a0, unsigned int a1,
                                                 unsigned int a2, unsigned int a3,
                                                 unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

struct __align__(16) cut_mq4s_u32x4 { unsigned int x, y, z, w; };

static __device__ __forceinline__ float cut_mq4s_epilogue(float c, float d, uint fusion) {
    if (fusion == 1u) return c / (1.0f + __expf(-c));
    if (fusion == 2u) return c + d;
    if (fusion == 3u) return c * d;
    return c;
}

// <= 128 registers at 256 threads (two blocks per SM), 128 at 512.
extern "C" __global__ void __launch_bounds__(SK_THREADS, 256 / SK_THREADS > 0 ? 512 / SK_THREADS : 1) cut_main(const unsigned int* __restrict__ aQ,
                                    const float* __restrict__ aS,
                                    const unsigned int* __restrict__ bQ,
                                    const unsigned int* __restrict__ bS,
                                    const unsigned int* __restrict__ bDM,
                                    const float* __restrict__ dataD,
                                    const unsigned int* __restrict__ plan,
                                    float* __restrict__ dataC,
                                    PushConstants pc) {
    // The K groups' reduction buffer reuses the ring once the loop is done.
    struct Ring {
        unsigned char As[SK_ST][SK_MT * SK_LDS];
        unsigned char Ws[SK_ST][SK_ROWS * SK_WLDS];
        float sA[SK_ST][SK_CK][SK_MT];
        float sA1[SK_ST][SK_CK][SK_MT];
    };
    union Smem {
        Ring ring;
        float red[SK_KG > 1 ? SK_KG - 1 : 1][SK_NT * 4][128];
    };
    __shared__ __align__(16) Smem sm;
    auto& As = sm.ring.As;
    auto& Ws = sm.ring.Ws;
    auto& sA = sm.ring.sA;
    auto& sA1 = sm.ring.sA1;
    auto& red = sm.red;

    const uint tid = threadIdx.x;
    const uint warp = (tid >> 5) & 3u;  // row group: 16 weight rows
    const uint kg = tid >> 7;           // K group: blocks j = kg (mod SK_KG) of each chunk
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tig = lane & 3u;
    if (blockIdx.y >= plan[0]) return;  // whole block exits together
    const uint m0 = plan[16u + 3u * blockIdx.y];
    const uint mEnd = plan[16u + 3u * blockIdx.y + 1u];
    const uint eId = plan[16u + 3u * blockIdx.y + 2u];
    if (eId < pc.eBase || eId - pc.eBase >= pc.eCount) return;  // another range's tile
    const size_t eRow = (size_t)(eId - pc.eBase) * pc.N;
    const uint n0 = blockIdx.x * SK_ROWS;
    const uint nb = pc.K >> 5;
    const uint kb0 = pc.kSplit ? blockIdx.z * pc.kSplit : 0u;
    const uint nloc = pc.kSplit ? min(pc.kSplit, nb - kb0) : nb;  // multiple of 8
    const uint nchunks = nloc / SK_CK;
    float* __restrict__ outC = dataC;

    // This lane's two weight rows (clamped rows are computed, never stored).
    const uint nBase = n0 + warp * 16u + gid;
    const size_t nr0 = eRow + min(nBase, pc.N - 1u), nr1 = eRow + min(nBase + 8u, pc.N - 1u);
    const unsigned char* sBytes = reinterpret_cast<const unsigned char*>(bS);
    const unsigned char* aBytes = reinterpret_cast<const unsigned char*>(aQ);
    const unsigned char* bBytes = reinterpret_cast<const unsigned char*>(bQ);

    // Copies of chunk ch into ring slot st: activations (SK_MT rows, zero
    // past M) and their two scale planes, and the block's 64 weight rows,
    // SK_CK * 16 contiguous bytes each (consecutive lanes, consecutive 16 B).
    auto load = [&](uint ch, uint st) {
        const uint kb = kb0 + ch * SK_CK;
        #pragma unroll
        for (uint c = tid; c < SK_MT * SK_CK * 2u; c += SK_THREADS) {
            const uint r = c / (SK_CK * 2u), part = c % (SK_CK * 2u);
            const uint gm = m0 + r;
            const bool ok = gm < mEnd;
            cut_mq4s_cp16(&As[st][r * SK_LDS + part * 16u],
                         aBytes + (size_t)(ok ? gm : 0u) * pc.K + kb * 32u + part * 16u, ok);
        }
        #pragma unroll
        for (uint c = tid; c < 2u * SK_CK * (SK_MT / 4u); c += SK_THREADS) {
            const uint plane = c / (SK_CK * (SK_MT / 4u));
            const uint rem = c % (SK_CK * (SK_MT / 4u));
            const uint j = rem / (SK_MT / 4u), q = rem % (SK_MT / 4u);
            float* dst = plane ? &sA1[st][j][q * 4u] : &sA[st][j][q * 4u];
            cut_mq4s_cp16(dst, aS + (size_t)(plane * nb + kb + j) * pc.scaleAStride + m0 + q * 4u, true);
        }
        #pragma unroll
        for (uint c = tid; c < SK_ROWS * SK_CK; c += SK_THREADS) {
            const uint r = c / SK_CK, part = c % SK_CK;
            const size_t gn = eRow + min(n0 + r, pc.N - 1u);
            cut_mq4s_cp16(&Ws[st][r * SK_WLDS + part * 16u],
                         bBytes + (size_t)gn * (pc.K >> 1) + (kb + part) * 16u, true);
        }
    };

    float acc[SK_NT][4];
    #pragma unroll
    for (int t = 0; t < SK_NT; ++t)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[t][e] = 0.0f;

    // ldmatrix.x4 addressing over two n8 token tiles: matrices (tokens 0-7,
    // bytes 0-15), (tokens 0-7, bytes 16-31), (tokens 8-15, ...) = b0, b1 of
    // tile t and b0, b1 of tile t + 1.
    const uint lr = (lane & 7u) + (lane >> 4) * 8u;
    const uint lc = ((lane >> 3) & 1u) * 16u;
    const uint wr0 = (warp * 16u + gid) * SK_WLDS + tig * 4u;  // row gid; gid + 8 is + 8 rows

    // The rows' (sc, m) bytes and (d, dmin) of the current super block:
    // plain loads, refreshed every 8 K blocks.
    cut_mq4s_u32x4 scm0 = {0u, 0u, 0u, 0u}, scm1 = scm0;
    float2 dm0 = make_float2(0.0f, 0.0f), dm1 = dm0;
    auto loadScales = [&](uint kb) {
        scm0 = *reinterpret_cast<const cut_mq4s_u32x4*>(sBytes + ((size_t)nr0 * pc.scaleBStride + kb) * 2u);
        scm1 = *reinterpret_cast<const cut_mq4s_u32x4*>(sBytes + ((size_t)nr1 * pc.scaleBStride + kb) * 2u);
        unsigned int d0 = bDM[(size_t)nr0 * pc.dmStride + (kb >> 3)];
        unsigned int d1 = bDM[(size_t)nr1 * pc.dmStride + (kb >> 3)];
        dm0 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
        dm1 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
    };

    #pragma unroll
    for (uint s = 0; s < SK_ST - 1; ++s) {
        if (s < nchunks) load(s, s);
        asm volatile("cp.async.commit_group;\n");
    }

    for (uint ch = 0; ch < nchunks; ++ch) {
        const uint st = ch % SK_ST;
        const uint kb = kb0 + ch * SK_CK;
        if ((kb & 7u) == 0u) loadScales(kb);
        asm volatile("cp.async.wait_group %0;\n" :: "n"(SK_ST - 2));
        __syncthreads();  // chunk ch landed; everyone is done with the slot refilled below
        if (ch + SK_ST - 1 < nchunks) load(ch + SK_ST - 1, (ch + SK_ST - 1) % SK_ST);
        asm volatile("cp.async.commit_group;\n");

        #pragma unroll
        for (uint jk = 0; jk < SK_CK / SK_KG; ++jk) {
            const uint j = jk * SK_KG + kg;
            const uint jj = (kb + j) & 7u;  // block within the super block
            const unsigned int sw0 = jj < 2 ? scm0.x : jj < 4 ? scm0.y : jj < 6 ? scm0.z : scm0.w;
            const unsigned int sw1 = jj < 2 ? scm1.x : jj < 4 ? scm1.y : jj < 6 ? scm1.z : scm1.w;
            const unsigned int p0 = sw0 >> (16u * (jj & 1u)), p1 = sw1 >> (16u * (jj & 1u));
            const float s0 = dm0.x * (float)(p0 & 0xFFu), mm0 = -dm0.y * (float)((p0 >> 8) & 0xFFu);
            const float s1 = dm1.x * (float)(p1 & 0xFFu), mm1 = -dm1.y * (float)((p1 >> 8) & 0xFFu);
            const unsigned int w0 = *reinterpret_cast<const unsigned int*>(&Ws[st][wr0 + j * 16u]);
            const unsigned int w1 = *reinterpret_cast<const unsigned int*>(&Ws[st][wr0 + 8u * SK_WLDS + j * 16u]);
            const unsigned int a0 = w0 & 0x0F0F0F0Fu, a2 = (w0 >> 4) & 0x0F0F0F0Fu;
            const unsigned int a1 = w1 & 0x0F0F0F0Fu, a3 = (w1 >> 4) & 0x0F0F0F0Fu;
            #pragma unroll
            for (int t = 0; t < SK_NT; t += 2) {
                unsigned int b[4];
                cut_mq4s_ldsm4(b, &As[st][(t * 8u + lr) * SK_LDS + j * 32u + lc]);
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const uint tok = (t + u) * 8u + tig * 2u;
                    const float2 da = *reinterpret_cast<const float2*>(&sA[st][j][tok]);
                    const float2 db = *reinterpret_cast<const float2*>(&sA1[st][j][tok]);
                    int c[4];
                    cut_mq4s_mma(c, a0, a1, a2, a3, b[2 * u], b[2 * u + 1]);
                    // c0: (row gid, token tok), c1: (gid, tok + 1),
                    // c2: (gid + 8, tok), c3: (gid + 8, tok + 1).
                    acc[t + u][0] = fmaf((float)c[0], s0 * da.x, fmaf(mm0, db.x, acc[t + u][0]));
                    acc[t + u][1] = fmaf((float)c[1], s0 * da.y, fmaf(mm0, db.y, acc[t + u][1]));
                    acc[t + u][2] = fmaf((float)c[2], s1 * da.x, fmaf(mm1, db.x, acc[t + u][2]));
                    acc[t + u][3] = fmaf((float)c[3], s1 * da.y, fmaf(mm1, db.y, acc[t + u][3]));
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n");

#if SK_KG > 1
    // Sum the K groups' partial accumulators into group 0.
    __syncthreads();  // every warp is done reading the ring
    if (kg > 0) {
        #pragma unroll
        for (int t = 0; t < SK_NT; ++t)
            #pragma unroll
            for (int e = 0; e < 4; ++e) red[kg - 1][t * 4 + e][tid & 127u] = acc[t][e];
    }
    __syncthreads();
    if (kg > 0) return;
    #pragma unroll
    for (uint g = 0; g < SK_KG - 1; ++g)
        #pragma unroll
        for (int t = 0; t < SK_NT; ++t)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[t][e] += red[g][t * 4 + e][tid];
#endif

    #pragma unroll
    for (int t = 0; t < SK_NT; ++t) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint gm = m0 + t * 8u + tig * 2u + (e & 1u);
            const uint gn = nBase + (e >> 1) * 8u;
            if (gm < mEnd && gn < pc.N) {
                const size_t idx = (size_t)gm * pc.strideC + gn;
                const float d = (pc.fusion >= 2u) ? dataD[idx] : 0.0f;
                outC[idx] = cut_mq4s_epilogue(acc[t][e], d, pc.fusion);
            }
        }
    }
}
