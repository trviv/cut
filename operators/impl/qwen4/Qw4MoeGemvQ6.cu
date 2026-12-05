// Native CUDA counterpart of Qw4MoeGemvQ6.shader — keep semantics in lockstep.
//
// Expert-indexed variant of qgemm/GemvQ6NK.cu for MoE decode (qwen4exp): row m
// of C is routed entry m, computed with the weights of expert ids[m] (rows
// [ids[m] * N, ids[m] * N + N) of the stacked expert matrix) against
// activation row m (aPerEntry) or m / slots (one row per token).
//
// Original notes:
//
// Decode GEMV over row-major Q6 weights ("Q6NK", an exact re-encode of GGUF
// Q6_K) with int8 activations:
//   C[m][n] = sum_kb dA * d * (sc0 * sum_{k<16} qA[k] q'[k] + sc1 * sum_{k>=16} qA[k] q'[k])
// per 32-weight block, q' = q - 32 with q in 0..63, sc0 / sc1 the int8 scales
// of its two 16-weight halves and d the fp16 scale of its 256-weight super
// block. Planes (all row-major over n):
//   bLo  [N, K/2]   16 bytes per block, byte j = q[j] & 15 | (q[j+16] & 15) << 4
//   bHi  [N, K/4]    8 bytes per block, byte j = sum_i (q[j + 8i] >> 4) << 2i
//   bSc  [N, K/16]   int8 scale per 16 weights (row stride scStride bytes)
//   bD   [N, K/256]  fp16 d (row stride dStride halfs)
// dA is plane 0 of aS (Q8QuantizeRows).
//
// [numthreads(32, 4)]: each warp computes GQ6_ROWS consecutive output rows
// (16 per block) against a chunk of the activation row held in registers,
// lanes taking whole blocks; the inner products are __dp4a.
//
// Epilogue (pc.fusion): 0 = C, 1 = silu(C), 2 = C + D, 3 = C * D.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint M;
    uint N;
    uint K;
    uint scaleAStride;  // row stride of aS (floats)
    uint strideC;       // row stride of C and D (floats)
    uint fusion;
    uint scStride;      // row stride of bSc (bytes)
    uint dStride;       // row stride of bD (halfs)
    uint aPerEntry;     // activation row = entry (1) or entry / slots (0)
    uint slots;
};

struct __align__(16) cut_mg6_u32x4 { unsigned int x, y, z, w; };

#define GQ6_ROWS 4
#define GQ6_BPL 4  // weight blocks per lane per chunk (chunk = 128 blocks)

static __device__ __forceinline__ float cut_mg6_epilogue(float c, float d, uint fusion) {
    if (fusion == 1u) return c / (1.0f + __expf(-c));
    if (fusion == 2u) return c + d;
    if (fusion == 3u) return c * d;
    return c;
}

// Bytes x in 0..63 -> int8 x - 32, without borrows between bytes.
static __device__ __forceinline__ int cut_mg6_center(unsigned int x) {
    return (int)(((x | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

// Returns sc0 * <q'[0:16], a[0:16]> + sc1 * <q'[16:32], a[16:32]> for one block.
static __device__ __forceinline__ int cut_mg6_block(cut_mg6_u32x4 L, uint2 H,
                                                   cut_mg6_u32x4 lo, cut_mg6_u32x4 hi,
                                                   unsigned int sc) {
    const unsigned int m4 = 0x0F0F0F0Fu, m2 = 0x03030303u;
    int s0 = __dp4a(cut_mg6_center((L.x & m4) | (((H.x     ) & m2) << 4)), (int)lo.x, 0);
    s0 = __dp4a(cut_mg6_center((L.y & m4) | (((H.y     ) & m2) << 4)), (int)lo.y, s0);
    s0 = __dp4a(cut_mg6_center((L.z & m4) | (((H.x >> 2) & m2) << 4)), (int)lo.z, s0);
    s0 = __dp4a(cut_mg6_center((L.w & m4) | (((H.y >> 2) & m2) << 4)), (int)lo.w, s0);
    int s1 = __dp4a(cut_mg6_center(((L.x >> 4) & m4) | (((H.x >> 4) & m2) << 4)), (int)hi.x, 0);
    s1 = __dp4a(cut_mg6_center(((L.y >> 4) & m4) | (((H.y >> 4) & m2) << 4)), (int)hi.y, s1);
    s1 = __dp4a(cut_mg6_center(((L.z >> 4) & m4) | (((H.x >> 6) & m2) << 4)), (int)hi.z, s1);
    s1 = __dp4a(cut_mg6_center(((L.w >> 4) & m4) | (((H.y >> 6) & m2) << 4)), (int)hi.w, s1);
    const int sc0 = (int)(signed char)(sc & 0xFFu);
    const int sc1 = (int)(signed char)((sc >> 8) & 0xFFu);
    return sc0 * s0 + sc1 * s1;
}

extern "C" __global__ void __launch_bounds__(128) cut_main(const unsigned int* __restrict__ aQ,
                                    const float* __restrict__ aS,
                                    const unsigned int* __restrict__ bLo,
                                    const unsigned int* __restrict__ bHi,
                                    const unsigned int* __restrict__ bSc,
                                    const unsigned int* __restrict__ bD,
                                    const float* __restrict__ dataD,
                                    const unsigned int* __restrict__ ids,
                                    float* __restrict__ dataC,
                                    PushConstants pc) {
    const uint lane = threadIdx.x;
    const uint n0 = (blockIdx.x * 4u + threadIdx.y) * GQ6_ROWS;
    const uint m = blockIdx.y;
    if (n0 >= pc.N || m >= pc.M) return;  // whole warp exits together
    const uint am = pc.aPerEntry ? m : m / pc.slots;
    const size_t eBase = (size_t)ids[m] * pc.N;

    const uint nb = pc.K >> 5;
    const cut_mg6_u32x4* arow = reinterpret_cast<const cut_mg6_u32x4*>(aQ) + (size_t)am * (nb * 2u);
    const float* dA = aS + am;
    const cut_mg6_u32x4* lrow[GQ6_ROWS];
    const uint2* hrow[GQ6_ROWS];
    const unsigned short* srow[GQ6_ROWS];
    const half* drow[GQ6_ROWS];
    #pragma unroll
    for (uint r = 0; r < GQ6_ROWS; ++r) {
        const size_t n = eBase + min(n0 + r, pc.N - 1u);  // clamped rows are not stored
        lrow[r] = reinterpret_cast<const cut_mg6_u32x4*>(bLo) + (size_t)n * nb;
        hrow[r] = reinterpret_cast<const uint2*>(bHi) + (size_t)n * nb;
        srow[r] = reinterpret_cast<const unsigned short*>(
            reinterpret_cast<const unsigned char*>(bSc) + (size_t)n * pc.scStride);
        drow[r] = reinterpret_cast<const half*>(bD) + (size_t)n * pc.dStride;
    }

    float acc[GQ6_ROWS];
    #pragma unroll
    for (uint r = 0; r < GQ6_ROWS; ++r) acc[r] = 0.0f;

    for (uint kc = 0; kc < nb; kc += 32u * GQ6_BPL) {
        cut_mg6_u32x4 lo[GQ6_BPL], hi[GQ6_BPL];
        float da[GQ6_BPL];
        uint kbs[GQ6_BPL];
        #pragma unroll
        for (uint i = 0; i < GQ6_BPL; ++i) {
            const uint kb = kc + lane + 32u * i;
            const bool ok = kb < nb;
            kbs[i] = ok ? kb : 0u;
            lo[i] = arow[2u * kbs[i]];
            hi[i] = arow[2u * kbs[i] + 1u];
            da[i] = ok ? dA[(size_t)kbs[i] * pc.scaleAStride] : 0.0f;
        }
        cut_mg6_u32x4 L[GQ6_ROWS][GQ6_BPL];
        uint2 H[GQ6_ROWS][GQ6_BPL];
        unsigned int S[GQ6_ROWS][GQ6_BPL];
        float D[GQ6_ROWS][GQ6_BPL];
        #pragma unroll
        for (uint r = 0; r < GQ6_ROWS; ++r) {
            #pragma unroll
            for (uint i = 0; i < GQ6_BPL; ++i) {
                L[r][i] = lrow[r][kbs[i]];
                H[r][i] = hrow[r][kbs[i]];
                S[r][i] = srow[r][kbs[i]];
                D[r][i] = __half2float(drow[r][kbs[i] >> 3]);
            }
        }
        #pragma unroll
        for (uint r = 0; r < GQ6_ROWS; ++r) {
            #pragma unroll
            for (uint i = 0; i < GQ6_BPL; ++i) {
                const int isum = cut_mg6_block(L[r][i], H[r][i], lo[i], hi[i], S[r][i]);
                acc[r] = fmaf(da[i] * D[r][i], (float)isum, acc[r]);
            }
        }
    }

    #pragma unroll
    for (uint r = 0; r < GQ6_ROWS; ++r) {
        #pragma unroll
        for (uint off = 16u; off >= 1u; off >>= 1)
            acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
    }
    if (lane < GQ6_ROWS && n0 + lane < pc.N) {
        float v = acc[0];
        #pragma unroll
        for (uint r = 1; r < GQ6_ROWS; ++r)
            if (lane == r) v = acc[r];
        const size_t idx = (size_t)m * pc.strideC + n0 + lane;
        const float d = pc.fusion >= 2u ? dataD[idx] : 0.0f;
        dataC[idx] = cut_mg6_epilogue(v, d, pc.fusion);
    }
}
