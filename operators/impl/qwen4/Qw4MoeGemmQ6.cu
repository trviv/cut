// Native CUDA counterpart of Qw4MoeGemmQ6.shader — keep semantics in lockstep.
//
// Grouped MoE prefill GEMM (qwen4exp): qgemm/MatMulQ6I8NKS.cu with its M tiles
// taken from a Qw4MoeSort plan. Tile blockIdx.y covers sorted activation rows
// [first, end) of one expert e and multiplies them by that expert's weights,
// rows [e * N, e * N + N) of the stacked expert matrix; C rows are the sorted
// rows. Grids are sized for the worst case: tiles past plan[0] exit at once.
// The activation scale planes are read for MT rows past every tile start, so
// scaleAStride must leave SK_MT rows of slack past the last used row.
//
// Original notes:
//
// Skinny prefill GEMM (short prompts) over row-major Q6 weights ("Q6NK", the
// exact GGUF Q6_K re-encode described in GemvQ6NK.cu) with int8 activations:
//   C[m][n] += dA * (d*sc0 * sum_{k<16} qA q' + d*sc1 * sum_{k>=16} qA q')
// per 32-weight block (q' = q - 32). Same structure as MatMulQ4I8NKS.cu: the
// weights are the m16 tensor-core operand (16 rows per warp, streamed through
// a per-block cp.async ring with whole-sector row reads) and the tokens the
// n8 side, so M pads only to a multiple of 8; SK_KG warp groups take
// alternate K blocks of each chunk and are summed at the end. Each block is
// two mma.sync m16n8k16 .s8 (one per 16-weight half, its own scale); the A
// fragment of half h is rebuilt from the low-nibble and 2-bit high planes
// and centred, as the B fragment in MatMulQ6I8NK.cu.
//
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
#define SK_WLDS (SK_CK * 16 + 16) // low-nibble plane row stride in shared (bytes)
#define SK_HLDS (SK_CK * 8 + 16)  // high-bit plane row stride in shared (bytes)
#define SK_ROWS 64               // weight rows (output columns) per block

struct PushConstants {
    uint M;
    uint N;
    uint K;
    uint scaleAStride;  // row stride of aS (floats; >= M rounded up to 128)
    uint strideC;       // row stride of C and D (floats)
    uint fusion;
    uint scStride;      // row stride of bSc (bytes)
    uint dStride;       // row stride of bD (halfs)
    uint kSplit;        // K blocks per split (0 = no split; see SplitKReduce)
    uint eBase;         // experts [eBase, eBase + eCount) only; the weights
    uint eCount;        // hold that range, expert eBase first
};

static __device__ __forceinline__ unsigned int cut_mq6s_smem(const void* p) {
    unsigned int a;
    asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
                 : "=r"(a) : "l"(p));
    return a;
}

static __device__ __forceinline__ void cut_mq6s_cp16(void* smem, const void* gmem, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(cut_mq6s_smem(smem)), "l"(gmem), "r"(valid ? 16 : 0));
}

// ldmatrix.x4: lane l addresses row l % 8 of matrix l / 8; each thread gets 4
// bytes (row lane / 4, bytes 4 * (lane % 4)) of each 8 x 16-byte matrix.
static __device__ __forceinline__ void cut_mq6s_ldsm4(unsigned int r[4], const void* smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(cut_mq6s_smem(smem)));
}

static __device__ __forceinline__ void cut_mq6s_mma16(int c[4], unsigned int a0, unsigned int a1,
                                                   unsigned int b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b), "r"(0));
}

// Bytes x in 0..63 -> int8 x - 32, without borrows between bytes.
static __device__ __forceinline__ unsigned int cut_mq6s_center(unsigned int x) {
    return ((x | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

struct __align__(16) cut_mq6s_u32x4 { unsigned int x, y, z, w; };

static __device__ __forceinline__ float cut_mq6s_epilogue(float c, float d, uint fusion) {
    if (fusion == 1u) return c / (1.0f + __expf(-c));
    if (fusion == 2u) return c + d;
    if (fusion == 3u) return c * d;
    return c;
}

// <= 128 registers at 256 threads (two blocks per SM), 128 at 512.
extern "C" __global__ void __launch_bounds__(SK_THREADS, 256 / SK_THREADS > 0 ? 512 / SK_THREADS : 1) cut_main(const unsigned int* __restrict__ aQ,
                                    const float* __restrict__ aS,
                                    const unsigned int* __restrict__ bLo,
                                    const unsigned int* __restrict__ bHi,
                                    const unsigned int* __restrict__ bSc,
                                    const unsigned int* __restrict__ bD,
                                    const float* __restrict__ dataD,
                                    const unsigned int* __restrict__ plan,
                                    float* __restrict__ dataC,
                                    PushConstants pc) {
    // The K groups' reduction buffer reuses the ring once the loop is done.
    struct Ring {
        unsigned char As[SK_ST][SK_MT * SK_LDS];
        unsigned char Ws[SK_ST][SK_ROWS * SK_WLDS];
        unsigned char Wh[SK_ST][SK_ROWS * SK_HLDS];
        float sA[SK_ST][SK_CK][SK_MT];
    };
    union Smem {
        Ring ring;
        float red[SK_KG > 1 ? SK_KG - 1 : 1][SK_NT * 4][128];
    };
    __shared__ __align__(16) Smem sm;
    auto& As = sm.ring.As;
    auto& Ws = sm.ring.Ws;
    auto& Wh = sm.ring.Wh;
    auto& sA = sm.ring.sA;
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
    const unsigned char* scBytes = reinterpret_cast<const unsigned char*>(bSc);
    const half* dHalf = reinterpret_cast<const half*>(bD);
    const unsigned char* aBytes = reinterpret_cast<const unsigned char*>(aQ);
    const unsigned char* loBytes = reinterpret_cast<const unsigned char*>(bLo);
    const unsigned char* hiBytes = reinterpret_cast<const unsigned char*>(bHi);

    // Copies of chunk ch into ring slot st: activations (SK_MT rows, zero
    // past M) and their scale plane, and the block's 64 weight rows: SK_CK * 16
    // contiguous low-nibble bytes and SK_CK * 8 high-bit bytes each
    // (consecutive lanes, consecutive 16 B).
    auto load = [&](uint ch, uint st) {
        const uint kb = kb0 + ch * SK_CK;
        #pragma unroll
        for (uint c = tid; c < SK_MT * SK_CK * 2u; c += SK_THREADS) {
            const uint r = c / (SK_CK * 2u), part = c % (SK_CK * 2u);
            const uint gm = m0 + r;
            const bool ok = gm < mEnd;
            cut_mq6s_cp16(&As[st][r * SK_LDS + part * 16u],
                         aBytes + (size_t)(ok ? gm : 0u) * pc.K + kb * 32u + part * 16u, ok);
        }
        #pragma unroll
        for (uint c = tid; c < SK_CK * (SK_MT / 4u); c += SK_THREADS) {
            const uint j = c / (SK_MT / 4u), q = c % (SK_MT / 4u);
            cut_mq6s_cp16(&sA[st][j][q * 4u], aS + (size_t)(kb + j) * pc.scaleAStride + m0 + q * 4u, true);
        }
        #pragma unroll
        for (uint c = tid; c < SK_ROWS * SK_CK; c += SK_THREADS) {
            const uint r = c / SK_CK, part = c % SK_CK;
            const size_t gn = eRow + min(n0 + r, pc.N - 1u);
            cut_mq6s_cp16(&Ws[st][r * SK_WLDS + part * 16u],
                         loBytes + (size_t)gn * (pc.K >> 1) + (kb + part) * 16u, true);
        }
        #pragma unroll
        for (uint c = tid; c < SK_ROWS * (SK_CK / 2u); c += SK_THREADS) {
            const uint r = c / (SK_CK / 2u), part = c % (SK_CK / 2u);
            const size_t gn = eRow + min(n0 + r, pc.N - 1u);
            cut_mq6s_cp16(&Wh[st][r * SK_HLDS + part * 16u],
                         hiBytes + (size_t)gn * (pc.K >> 2) + kb * 8u + part * 16u, true);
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

    const uint hr0 = (warp * 16u + gid) * SK_HLDS + (tig & 1u) * 4u;
    const uint hs = 2u * (tig >> 1);  // this lane's 2-bit field in the high word

    // The rows' int8 sub-block scales and fp16 d of the current super block:
    // plain loads, refreshed every 8 K blocks.
    cut_mq6s_u32x4 sc0 = {0u, 0u, 0u, 0u}, sc1 = sc0;
    float d0 = 0.0f, d1 = 0.0f;
    auto loadScales = [&](uint kb) {
        sc0 = *reinterpret_cast<const cut_mq6s_u32x4*>(scBytes + (size_t)nr0 * pc.scStride + kb * 2u);
        sc1 = *reinterpret_cast<const cut_mq6s_u32x4*>(scBytes + (size_t)nr1 * pc.scStride + kb * 2u);
        d0 = __half2float(dHalf[(size_t)nr0 * pc.dStride + (kb >> 3)]);
        d1 = __half2float(dHalf[(size_t)nr1 * pc.dStride + (kb >> 3)]);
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
            const unsigned int sw0 = jj < 2 ? sc0.x : jj < 4 ? sc0.y : jj < 6 ? sc0.z : sc0.w;
            const unsigned int sw1 = jj < 2 ? sc1.x : jj < 4 ? sc1.y : jj < 6 ? sc1.z : sc1.w;
            const unsigned int p0 = sw0 >> (16u * (jj & 1u)), p1 = sw1 >> (16u * (jj & 1u));
            // (d * sc) of each 16-weight half, rows gid (r0) and gid + 8 (r1).
            const float r0h0 = d0 * (float)(signed char)(p0 & 0xFFu);
            const float r0h1 = d0 * (float)(signed char)((p0 >> 8) & 0xFFu);
            const float r1h0 = d1 * (float)(signed char)(p1 & 0xFFu);
            const float r1h1 = d1 * (float)(signed char)((p1 >> 8) & 0xFFu);
            const unsigned int L0 = *reinterpret_cast<const unsigned int*>(&Ws[st][wr0 + j * 16u]);
            const unsigned int L1 = *reinterpret_cast<const unsigned int*>(&Ws[st][wr0 + 8u * SK_WLDS + j * 16u]);
            const unsigned int H0 = *reinterpret_cast<const unsigned int*>(&Wh[st][hr0 + j * 8u]);
            const unsigned int H1 = *reinterpret_cast<const unsigned int*>(&Wh[st][hr0 + 8u * SK_HLDS + j * 8u]);
            const unsigned int m4 = 0x0F0F0F0Fu, m2 = 0x03030303u;
            // A fragments of half 0 (k = 4*tig .. +3) and half 1 (k = 16 + ...).
            const unsigned int a00 = cut_mq6s_center((L0 & m4) | (((H0 >> hs) & m2) << 4));
            const unsigned int a01 = cut_mq6s_center((L1 & m4) | (((H1 >> hs) & m2) << 4));
            const unsigned int a10 = cut_mq6s_center(((L0 >> 4) & m4) | (((H0 >> (hs + 4u)) & m2) << 4));
            const unsigned int a11 = cut_mq6s_center(((L1 >> 4) & m4) | (((H1 >> (hs + 4u)) & m2) << 4));
            #pragma unroll
            for (int t = 0; t < SK_NT; t += 2) {
                unsigned int b[4];
                cut_mq6s_ldsm4(b, &As[st][(t * 8u + lr) * SK_LDS + j * 32u + lc]);
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const uint tok = (t + u) * 8u + tig * 2u;
                    const float2 da = *reinterpret_cast<const float2*>(&sA[st][j][tok]);
                    int c0[4], c1[4];
                    cut_mq6s_mma16(c0, a00, a01, b[2 * u]);
                    cut_mq6s_mma16(c1, a10, a11, b[2 * u + 1]);
                    // c*[0]: (row gid, token tok), [1]: (gid, tok + 1),
                    // [2]: (gid + 8, tok), [3]: (gid + 8, tok + 1).
                    acc[t + u][0] = fmaf(da.x, fmaf((float)c0[0], r0h0, (float)c1[0] * r0h1), acc[t + u][0]);
                    acc[t + u][1] = fmaf(da.y, fmaf((float)c0[1], r0h0, (float)c1[1] * r0h1), acc[t + u][1]);
                    acc[t + u][2] = fmaf(da.x, fmaf((float)c0[2], r1h0, (float)c1[2] * r1h1), acc[t + u][2]);
                    acc[t + u][3] = fmaf(da.y, fmaf((float)c0[3], r1h0, (float)c1[3] * r1h1), acc[t + u][3]);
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
                outC[idx] = cut_mq6s_epilogue(acc[t][e], d, pc.fusion);
            }
        }
    }
}
