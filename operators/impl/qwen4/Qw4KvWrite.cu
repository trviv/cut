// Native CUDA counterpart of Qw4KvWrite.shader — keep semantics in lockstep.
//
// Writes one token's K (rope applied) and V rows into the quantized qwen4exp
// KV cache. Block (kv head h, token t, which = K/V): 256 threads = one 256-dim
// head row; warp w quantizes values [32w, 32w + 32) to one block.
// K rope is NeoX over the head's (permuted) rotary pairs (j, j + half) for
// j < ropeDims / 2, angle = pos * base^(-2j / ropeDims).
// Before quantizing, rows are rotated by orthonormal Walsh-Hadamard matrices
// as llama.cpp does for quantized caches (spreads outliers over the block):
// K (after rope) by the 256-point transform, V by 64-point transforms of each
// 64-value chunk. Qw4SparseAttn rotates q the same way and un-rotates its
// output (the transforms are their own inverses).
// Cache row of (pos, h): values at (pos * nKv + h) * D * bits/8, scales at
// (pos * nKv + h) * D/32 (fp16).
#include "ComputeOpsShared.h"
#include "Qw4Common.cuh"

struct PushConstants {
    uint nKv;
    uint srcStride;
    uint kOff;
    uint vOff;
    uint ropeDims;
    float log2Base;
};

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ src,
                                    const unsigned int* __restrict__ pos,
                                    unsigned char* __restrict__ kq,
                                    half* __restrict__ ks,
                                    unsigned char* __restrict__ vq,
                                    half* __restrict__ vs,
                                    PushConstants pc) {
    __shared__ float row[256];
    const uint D = 256u;
    const uint h = blockIdx.x, t = blockIdx.y, isV = blockIdx.z;
    const uint i = threadIdx.x;
    const uint p = pos[t];
    const float* s = src + (size_t)t * pc.srcStride + (isV ? pc.vOff : pc.kOff) + h * D;
    float x = s[i];
    if (!isV) {
        row[i] = x;
        __syncthreads();
        const uint half_ = D / 2u, rh = pc.ropeDims / 2u;
        if (i < rh || (i >= half_ && i < half_ + rh)) {
            const uint j = i < rh ? i : i - half_;
            float sn, cs;
            sincosf((float)p * qw4_inv_freq(j, pc.ropeDims, pc.log2Base), &sn, &cs);
            const float a = row[j], b = row[j + half_];
            x = i < rh ? a * cs - b * sn : a * sn + b * cs;
        }
        __syncthreads();
    }
    // Walsh-Hadamard: 256 points for K, 64-point chunks for V.
    row[i] = x;
    const uint span = isV ? 64u : 256u;
    for (uint st = 1u; st < span; st <<= 1) {
        __syncthreads();
        const float a = row[i], b = row[i ^ st];
        __syncthreads();
        row[i] = (i & st) ? b - a : a + b;
    }
    __syncthreads();
    x = row[i] * (isV ? 0.125f : 0.0625f);
    const uint lane = i & 31u, blk = i >> 5;
    const size_t rowIdx = (size_t)p * pc.nKv + h;
    unsigned char* q = isV ? vq : kq;
    half* sc = isV ? vs : ks;
#if QW4_KV_BITS == 8
    float amax = fabsf(x);
    #pragma unroll
    for (uint o = 16u; o >= 1u; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    q[rowIdx * D + i] = (unsigned char)(signed char)__float2int_rn(x * id);
    if (lane == 0u) sc[rowIdx * (D / 32u) + blk] = __float2half(d);
#else
    // ggml q4_0: the value of largest magnitude maps to -8.
    float vmax = x;
    #pragma unroll
    for (uint o = 16u; o >= 1u; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, vmax, o);
        if (fabsf(other) > fabsf(vmax) || (fabsf(other) == fabsf(vmax) && other < vmax)) vmax = other;
    }
    const float d = vmax / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const int qv = min(15, (int)(x * id + 8.5f));
    const int hiq = __shfl_down_sync(0xffffffffu, qv, 16);
    if (lane < 16u)
        q[rowIdx * (D / 2u) + blk * 16u + lane] = (unsigned char)((qv & 15) | ((hiq & 15) << 4));
    if (lane == 0u) sc[rowIdx * (D / 32u) + blk] = __float2half(d);
#endif
}
