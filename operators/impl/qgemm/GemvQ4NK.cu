// Native CUDA counterpart of GemvQ4NK.shader — keep semantics in lockstep.
//
// Decode GEMV over row-major affine Q4 weights ("Q4NK") with int8 activations:
//   C[m][n] = sum_kb  dA*s * sum_k qA[k] * q[k]  +  m' * dA*sum_k qA[k]
// where per 32-weight block the weight is w = q * s + m' (q in 0..15; Q4_K's
// own d*sc*q - dmin*m), dA / dA*sum(qA) come from Q8QuantizeRows (planes 0 and
// 1 of aS), and 16 bytes hold a block: byte j = q[j] | q[j + 16] << 4.
//
// One warp per output row n ([numthreads(32, 4)]: 4 rows per block), each
// lane taking whole blocks so a warp streams 512 contiguous weight bytes per
// step; the inner products are __dp4a over the masked nibbles.
//
// Epilogue (pc.fusion): 0 = C, 1 = silu(C), 2 = C + D, 3 = C * D.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint M;
    uint N;
    uint K;
    uint scaleAStride;  // row stride of aS (floats)
    uint scaleBStride;  // row stride of bS (uint32 = (s, m') fp16 pairs)
    uint strideC;
    uint fusion;
};

struct __align__(16) cut_g4_u32x4 { unsigned int x, y, z, w; };

static __device__ __forceinline__ float cut_g4_epilogue(float c, float d, uint fusion) {
    if (fusion == 1u) return c / (1.0f + __expf(-c));
    if (fusion == 2u) return c + d;
    if (fusion == 3u) return c * d;
    return c;
}

static __device__ __forceinline__ float cut_g4_block(cut_g4_u32x4 w, cut_g4_u32x4 lo,
                                                     cut_g4_u32x4 hi, unsigned int sm,
                                                     float d, float ds) {
    const int mask = 0x0F0F0F0F;
    int isum = __dp4a((int)w.x & mask, (int)lo.x, 0);
    isum = __dp4a((int)w.y & mask, (int)lo.y, isum);
    isum = __dp4a((int)w.z & mask, (int)lo.z, isum);
    isum = __dp4a((int)w.w & mask, (int)lo.w, isum);
    isum = __dp4a((int)(w.x >> 4) & mask, (int)hi.x, isum);
    isum = __dp4a((int)(w.y >> 4) & mask, (int)hi.y, isum);
    isum = __dp4a((int)(w.z >> 4) & mask, (int)hi.z, isum);
    isum = __dp4a((int)(w.w >> 4) & mask, (int)hi.w, isum);
    __half2 h = *reinterpret_cast<__half2*>(&sm);
    float2 f = __half22float2(h);
    return fmaf(d * f.x, (float)isum, f.y * ds);
}

extern "C" __global__ void cut_main(const unsigned int* __restrict__ aQ,
                                    const float* __restrict__ aS,
                                    const unsigned int* __restrict__ bQ,
                                    const unsigned int* __restrict__ bS,
                                    const float* __restrict__ dataD,
                                    float* __restrict__ dataC,
                                    PushConstants pc) {
    const uint lane = threadIdx.x;
    const uint n = blockIdx.x * 4u + threadIdx.y;
    const uint m = blockIdx.y;
    if (n >= pc.N || m >= pc.M) return;  // whole warp exits together

    const uint nb = pc.K >> 5;
    const cut_g4_u32x4* wrow = reinterpret_cast<const cut_g4_u32x4*>(bQ) + (size_t)n * nb;
    const unsigned int* srow = bS + (size_t)n * pc.scaleBStride;
    const cut_g4_u32x4* arow = reinterpret_cast<const cut_g4_u32x4*>(aQ) + (size_t)m * (nb * 2u);
    const float* dA = aS + m;
    const float* dsA = aS + (size_t)nb * pc.scaleAStride + m;

    float acc0 = 0.0f, acc1 = 0.0f;
    uint kb = lane;
    for (; kb + 32u < nb; kb += 64u) {
        const uint kb1 = kb + 32u;
        cut_g4_u32x4 w0 = wrow[kb], w1 = wrow[kb1];
        cut_g4_u32x4 l0 = arow[2u * kb], h0 = arow[2u * kb + 1u];
        cut_g4_u32x4 l1 = arow[2u * kb1], h1 = arow[2u * kb1 + 1u];
        acc0 += cut_g4_block(w0, l0, h0, srow[kb], dA[(size_t)kb * pc.scaleAStride],
                             dsA[(size_t)kb * pc.scaleAStride]);
        acc1 += cut_g4_block(w1, l1, h1, srow[kb1], dA[(size_t)kb1 * pc.scaleAStride],
                             dsA[(size_t)kb1 * pc.scaleAStride]);
    }
    if (kb < nb) {
        acc0 += cut_g4_block(wrow[kb], arow[2u * kb], arow[2u * kb + 1u], srow[kb],
                             dA[(size_t)kb * pc.scaleAStride], dsA[(size_t)kb * pc.scaleAStride]);
    }
    float acc = acc0 + acc1;
    #pragma unroll
    for (uint off = 16u; off >= 1u; off >>= 1)
        acc += __shfl_xor_sync(0xffffffffu, acc, off);

    if (lane == 0u) {
        const size_t idx = (size_t)m * pc.strideC + n;
        const float d = pc.fusion >= 2u ? dataD[idx] : 0.0f;
        dataC[idx] = cut_g4_epilogue(acc, d, pc.fusion);
    }
}
