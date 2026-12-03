// Native CUDA counterpart of RMSNormQ8.shader — keep semantics in lockstep.
//
// RMSNorm fused with the int8 activation quantization of Q8QuantizeRows, for
// rows consumed only by the int8 GEMV / GEMM kernels: the normalized row
//   y = x * rsqrt(mean(x^2) + eps) * w
// is never written; it goes straight to Q8_0-style blocks of 32:
//   d = max|y| / 127,  q = round(y / d)
// with the same outputs as Q8QuantizeRows: q [M, K] int8 (read as uint32)
// and scales [2 * K/32, scaleStride], plane 0 = d, plane 1 = d * sum(q).
//
// One 256-thread block per row; lane pairs (t, t ^ 1) share a 32-element
// block, 16 elements each, held in registers between the two passes (rows up
// to 2 * 256 * 16 = 8192 elements; the op rejects longer ones).
#include "ComputeOpsShared.h"

struct PushConstants {
    uint M;
    uint K;
    uint xStride;      // row stride of x, in elements
    uint scaleStride;  // row stride of scales (>= M)
    float eps;
};

struct __align__(16) cut_rq_f32x4 { float x, y, z, w; };
struct __align__(16) cut_rq_u32x4 { unsigned int x, y, z, w; };

#define RQ_ITERS 2  // 16-element slices per thread (K <= 8192)

static __device__ __forceinline__ unsigned int cut_rq_pack(cut_rq_f32x4 v, float inv, int &sum) {
    int a = __float2int_rn(v.x * inv), b = __float2int_rn(v.y * inv);
    int c = __float2int_rn(v.z * inv), d = __float2int_rn(v.w * inv);
    sum += a + b + c + d;
    return (unsigned int)(a & 0xFF) | ((unsigned int)(b & 0xFF) << 8) |
           ((unsigned int)(c & 0xFF) << 16) | ((unsigned int)(d & 0xFF) << 24);
}

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ x,
                                    const float* __restrict__ weight,
                                    float* __restrict__ scales,
                                    unsigned int* __restrict__ q,
                                    PushConstants pc) {
    __shared__ float red[8];
    const uint tid = threadIdx.x;
    const uint row = blockIdx.y;
    if (row >= pc.M) return;  // uniform across the block
    const uint nb = pc.K >> 5;
    const cut_rq_f32x4* src = reinterpret_cast<const cut_rq_f32x4*>(x + (size_t)row * pc.xStride);
    const cut_rq_f32x4* w4 = reinterpret_cast<const cut_rq_f32x4*>(weight);

    cut_rq_f32x4 v[RQ_ITERS][4];
    float ss = 0.0f;
    #pragma unroll
    for (uint it = 0; it < RQ_ITERS; ++it) {
        const uint kb = (tid >> 1) + it * 128u;   // 32-element block
        const uint base = kb * 8u + (tid & 1u) * 4u; // float4 index of this half
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            v[it][j] = kb < nb ? src[base + j] : cut_rq_f32x4{0.f, 0.f, 0.f, 0.f};
            ss += v[it][j].x * v[it][j].x + v[it][j].y * v[it][j].y +
                  v[it][j].z * v[it][j].z + v[it][j].w * v[it][j].w;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) total += red[i];
    const float scale = rsqrtf(total / (float)pc.K + pc.eps);

    #pragma unroll
    for (uint it = 0; it < RQ_ITERS; ++it) {
        const uint kb = (tid >> 1) + it * 128u;
        if (kb >= nb) break;  // pairs leave together (same kb)
        const uint base = kb * 8u + (tid & 1u) * 4u;
        float amax = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const cut_rq_f32x4 w = w4[base + j];
            v[it][j] = cut_rq_f32x4{v[it][j].x * scale * w.x, v[it][j].y * scale * w.y,
                                    v[it][j].z * scale * w.z, v[it][j].w * scale * w.w};
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[it][j].x), fabsf(v[it][j].y)),
                                     fmaxf(fabsf(v[it][j].z), fabsf(v[it][j].w))));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float d = amax / 127.0f;
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        int qsum = 0;
        cut_rq_u32x4 o;
        o.x = cut_rq_pack(v[it][0], inv, qsum);
        o.y = cut_rq_pack(v[it][1], inv, qsum);
        o.z = cut_rq_pack(v[it][2], inv, qsum);
        o.w = cut_rq_pack(v[it][3], inv, qsum);
        reinterpret_cast<cut_rq_u32x4*>(q + ((size_t)row * pc.K + kb * 32u) / 4u)[tid & 1u] = o;
        qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
        if ((tid & 1u) == 0u) {
            scales[(size_t)kb * pc.scaleStride + row] = d;
            scales[(size_t)(nb + kb) * pc.scaleStride + row] = d * (float)qsum;
        }
    }
}
