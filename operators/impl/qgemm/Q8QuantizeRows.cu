// Native CUDA counterpart of Q8QuantizeRows.shader — keep semantics in lockstep.
// Quantizes Float32 activations to int8 in Q8_0-style blocks of 32 for the int8
// tensor-core GEMM (MatMulQ8I8NK). One thread per (row, block):
//   d = max|x| / 127,  q = round(x / d)
// Values go to q [M, K] (row-major int8, read as uint32). scales is
// [2 * K/32, scaleStride], block-major so a GEMM tile's row scales are
// contiguous: plane 0 (rows [0, K/32)) holds d, plane 1 holds d * sum(q) —
// the block sum that affine (scale + min) weight formats need.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint M;
    uint K;
    uint xStride;      // row stride of x, in elements
    uint scaleStride;  // row stride of scales (>= M)
};

struct __align__(16) cut_q8q_f32x4 { float x, y, z, w; };
struct __align__(16) cut_q8q_u32x4 { unsigned int x, y, z, w; };

static __device__ __forceinline__ unsigned int cut_q8q_pack(float a, float b, float c, float d,
                                                            float inv, int &sum) {
    int ia = __float2int_rn(a * inv), ib = __float2int_rn(b * inv);
    int ic = __float2int_rn(c * inv), id = __float2int_rn(d * inv);
    sum += ia + ib + ic + id;
    return (unsigned int)(ia & 0xFF) | ((unsigned int)(ib & 0xFF) << 8) |
           ((unsigned int)(ic & 0xFF) << 16) | ((unsigned int)(id & 0xFF) << 24);
}

extern "C" __global__ void cut_main(const float* __restrict__ x,
                                    float* __restrict__ scales,
                                    unsigned int* __restrict__ q,
                                    PushConstants pc) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint nb = pc.K >> 5;
    if (idx >= pc.M * nb) return;
    uint row = idx / nb;
    uint kb = idx - row * nb;

    const cut_q8q_f32x4* src =
        reinterpret_cast<const cut_q8q_f32x4*>(x + (size_t)row * pc.xStride + kb * 32u);
    cut_q8q_f32x4 v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = src[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)),
                                 fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    }
    float d = amax / 127.0f;
    float inv = d > 0.0f ? 1.0f / d : 0.0f;
    scales[(size_t)kb * pc.scaleStride + row] = d;
    int qsum = 0;

    cut_q8q_u32x4* dst = reinterpret_cast<cut_q8q_u32x4*>(q + ((size_t)row * pc.K + kb * 32u) / 4u);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        cut_q8q_u32x4 o;
        o.x = cut_q8q_pack(v[4 * i + 0].x, v[4 * i + 0].y, v[4 * i + 0].z, v[4 * i + 0].w, inv, qsum);
        o.y = cut_q8q_pack(v[4 * i + 1].x, v[4 * i + 1].y, v[4 * i + 1].z, v[4 * i + 1].w, inv, qsum);
        o.z = cut_q8q_pack(v[4 * i + 2].x, v[4 * i + 2].y, v[4 * i + 2].z, v[4 * i + 2].w, inv, qsum);
        o.w = cut_q8q_pack(v[4 * i + 3].x, v[4 * i + 3].y, v[4 * i + 3].z, v[4 * i + 3].w, inv, qsum);
        dst[i] = o;
    }
    scales[(size_t)(nb + kb) * pc.scaleStride + row] = d * (float)qsum;
}
