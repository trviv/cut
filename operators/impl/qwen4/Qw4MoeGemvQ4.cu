// Native CUDA counterpart of Qw4MoeGemvQ4.shader — keep semantics in lockstep.
//
// Expert-indexed variant of qgemm/GemvQ4NK.cu for MoE decode (qwen4exp): row m
// of C is routed entry m, computed with the weights of expert ids[m] (rows
// [ids[m] * N, ids[m] * N + N) of the stacked expert matrix) against
// activation row m (aPerEntry) or m / slots (one row per token).
//
// Original notes:
//
// Decode GEMV over row-major Q4 weights ("Q4NK", exact GGUF Q4_K) with int8
// activations:
//   C[m][n] = sum_kb  dA*s * sum_k qA[k] * q[k]  +  m' * dA*sum_k qA[k]
// where per 32-weight block the weight is w = q * s + m' with s = d*sc and
// m' = -dmin*m (q in 0..15; sc, m the block's 6-bit bytes in bS, d / dmin the
// fp16 pair of its 256-weight super block in bDM), dA / dA*sum(qA) come from
// Q8QuantizeRows (planes 0 and 1 of aS), and 16 bytes hold a block: byte
// j = q[j] | q[j + 16] << 4.
//
// [numthreads(32, 4)]: each warp computes GQ4_ROWS consecutive output rows
// (16 rows per block), each lane taking whole blocks so a warp streams 512
// contiguous weight bytes per row and step; the inner products are __dp4a
// over the masked nibbles.
//
// Epilogue (pc.fusion): 0 = C, 1 = silu(C), 2 = C + D, 3 = C * D.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint M;
    uint N;
    uint K;
    uint scaleAStride;  // row stride of aS (floats)
    uint scaleBStride;  // row stride of bS ((sc, m) byte pairs)
    uint strideC;
    uint fusion;
    uint dmStride;      // row stride of bDM ((d, dmin) fp16 pairs)
    uint aPerEntry;     // activation row = entry (1) or entry / slots (0)
    uint slots;
};

struct __align__(16) cut_mg4_u32x4 { unsigned int x, y, z, w; };

static __device__ __forceinline__ float cut_mg4_epilogue(float c, float d, uint fusion) {
    if (fusion == 1u) return c / (1.0f + __expf(-c));
    if (fusion == 2u) return c + d;
    if (fusion == 3u) return c * d;
    return c;
}

static __device__ __forceinline__ float cut_mg4_block(cut_mg4_u32x4 w, cut_mg4_u32x4 lo,
                                                     cut_mg4_u32x4 hi, unsigned int scm,
                                                     unsigned int dm, float d, float ds) {
    const int mask = 0x0F0F0F0F;
    int isum = __dp4a((int)w.x & mask, (int)lo.x, 0);
    isum = __dp4a((int)w.y & mask, (int)lo.y, isum);
    isum = __dp4a((int)w.z & mask, (int)lo.z, isum);
    isum = __dp4a((int)w.w & mask, (int)lo.w, isum);
    isum = __dp4a((int)(w.x >> 4) & mask, (int)hi.x, isum);
    isum = __dp4a((int)(w.y >> 4) & mask, (int)hi.y, isum);
    isum = __dp4a((int)(w.z >> 4) & mask, (int)hi.z, isum);
    isum = __dp4a((int)(w.w >> 4) & mask, (int)hi.w, isum);
    const float2 f = __half22float2(*reinterpret_cast<__half2*>(&dm));
    const float s = f.x * (float)(scm & 0xFFu);
    const float mp = -f.y * (float)(scm >> 8);
    return fmaf(d * s, (float)isum, mp * ds);
}

// Rows per warp. The int8 activation row is the same for every output row,
// so a warp keeps a chunk of it in registers and runs it against GQ4_ROWS
// weight rows: one row per warp re-read 2 bytes of activations (32 of int8
// plus scales per 16 weight bytes) from L1/L2 for every weight byte streamed.
#define GQ4_ROWS 4
#define GQ4_BPL 4  // weight blocks per lane per chunk (chunk = 128 blocks)

extern "C" __global__ void __launch_bounds__(128) cut_main(const unsigned int* __restrict__ aQ,
                                    const float* __restrict__ aS,
                                    const unsigned int* __restrict__ bQ,
                                    const unsigned int* __restrict__ bS,
                                    const unsigned int* __restrict__ bDM,
                                    const float* __restrict__ dataD,
                                    const unsigned int* __restrict__ ids,
                                    float* __restrict__ dataC,
                                    PushConstants pc) {
    const uint lane = threadIdx.x;
    const uint n0 = (blockIdx.x * 4u + threadIdx.y) * GQ4_ROWS;
    const uint m = blockIdx.y;
    if (n0 >= pc.N || m >= pc.M) return;  // whole warp exits together
    const uint am = pc.aPerEntry ? m : m / pc.slots;
    const size_t eBase = (size_t)ids[m] * pc.N;

    const uint nb = pc.K >> 5;
    const cut_mg4_u32x4* arow = reinterpret_cast<const cut_mg4_u32x4*>(aQ) + (size_t)am * (nb * 2u);
    const float* dA = aS + am;
    const float* dsA = aS + (size_t)nb * pc.scaleAStride + am;
    const cut_mg4_u32x4* wrow[GQ4_ROWS];
    const unsigned short* srow[GQ4_ROWS];
    const unsigned int* dmrow[GQ4_ROWS];
    #pragma unroll
    for (uint r = 0; r < GQ4_ROWS; ++r) {
        const size_t n = eBase + min(n0 + r, pc.N - 1u);  // clamped rows are not stored
        wrow[r] = reinterpret_cast<const cut_mg4_u32x4*>(bQ) + (size_t)n * nb;
        srow[r] = reinterpret_cast<const unsigned short*>(bS) + (size_t)n * pc.scaleBStride;
        dmrow[r] = bDM + (size_t)n * pc.dmStride;
    }

    float acc[GQ4_ROWS];
    #pragma unroll
    for (uint r = 0; r < GQ4_ROWS; ++r) acc[r] = 0.0f;

    for (uint kc = 0; kc < nb; kc += 32u * GQ4_BPL) {
        cut_mg4_u32x4 lo[GQ4_BPL], hi[GQ4_BPL];
        float da[GQ4_BPL], dsa[GQ4_BPL];
        bool ok[GQ4_BPL];
        uint kbs[GQ4_BPL];
        #pragma unroll
        for (uint i = 0; i < GQ4_BPL; ++i) {
            const uint kb = kc + lane + 32u * i;
            ok[i] = kb < nb;
            kbs[i] = ok[i] ? kb : 0u;
            lo[i] = arow[2u * kbs[i]];
            hi[i] = arow[2u * kbs[i] + 1u];
            da[i] = ok[i] ? dA[(size_t)kbs[i] * pc.scaleAStride] : 0.0f;
            dsa[i] = ok[i] ? dsA[(size_t)kbs[i] * pc.scaleAStride] : 0.0f;
        }
        cut_mg4_u32x4 w[GQ4_ROWS][GQ4_BPL];
        unsigned int sm[GQ4_ROWS][GQ4_BPL], dm[GQ4_ROWS][GQ4_BPL];
        #pragma unroll
        for (uint r = 0; r < GQ4_ROWS; ++r) {
            #pragma unroll
            for (uint i = 0; i < GQ4_BPL; ++i) {
                w[r][i] = wrow[r][kbs[i]];
                sm[r][i] = srow[r][kbs[i]];
                dm[r][i] = dmrow[r][kbs[i] >> 3];
            }
        }
        #pragma unroll
        for (uint r = 0; r < GQ4_ROWS; ++r) {
            #pragma unroll
            for (uint i = 0; i < GQ4_BPL; ++i)
                acc[r] += cut_mg4_block(w[r][i], lo[i], hi[i], sm[r][i], dm[r][i], da[i], dsa[i]);
        }
    }

    #pragma unroll
    for (uint r = 0; r < GQ4_ROWS; ++r) {
        #pragma unroll
        for (uint off = 16u; off >= 1u; off >>= 1)
            acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
    }
    if (lane < GQ4_ROWS && n0 + lane < pc.N) {
        float v = acc[0];
        #pragma unroll
        for (uint r = 1; r < GQ4_ROWS; ++r)
            if (lane == r) v = acc[r];
        const size_t idx = (size_t)m * pc.strideC + n0 + lane;
        const float d = pc.fusion >= 2u ? dataD[idx] : 0.0f;
        dataC[idx] = cut_mg4_epilogue(v, d, pc.fusion);
    }
}
