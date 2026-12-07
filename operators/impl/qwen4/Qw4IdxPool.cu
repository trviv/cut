// Native CUDA counterpart of Qw4IdxPool.shader — keep semantics in lockstep.
//
// QSA indexer key pooling (qwen4exp): every block b of 4 consecutive
// positions that completes within this call's tokens [P0, P0 + T) (P0 =
// pos[0]) gets pooled[b] = rope(rmsnorm(mean of its 4 raw keys) * w, 4b), in
// fp16. Raw keys of positions < P0 come from the carry rows,
// the rest from krow [T, ldk] (carry: ring of 8 rows, slot pos % 8). Rope: NeoX pairs (j, j + ropeDims/2) of the
// 128-dim key, angle = 4b * base^(-2j / ropeDims). One 128-thread block per
// candidate (blockIdx.x counts blocks from P0 / 4; ones not completing exit).
#include "ComputeOpsShared.h"
#include "Qw4Common.cuh"

struct PushConstants {
    uint T;
    uint ldk;
    uint ropeDims;
    float log2Base;
    float eps;
};

extern "C" __global__ void __launch_bounds__(128) cut_main(const float* __restrict__ krow,
                                    const unsigned int* __restrict__ pos,
                                    const float* __restrict__ w,
                                    const float* __restrict__ carry,
                                    half* __restrict__ pooled,
                                    PushConstants pc) {
    __shared__ float v[128];
    __shared__ float red[4];
    const uint P0 = pos[0], P1 = P0 + pc.T;
    const uint b = P0 / 4u + blockIdx.x;
    if (4u * b + 3u >= P1) return;
    const uint i = threadIdx.x;
    float m = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
        const uint p = 4u * b + k;
        m += p >= P0 ? krow[(size_t)(p - P0) * pc.ldk + i] : carry[(p & 7u) * 128u + i];
    }
    m *= 0.25f;
    float ss = m * m;
    #pragma unroll
    for (uint o = 16u; o >= 1u; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((i & 31u) == 0u) red[i >> 5] = ss;
    __syncthreads();
    const float r = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.0f + pc.eps);
    float y = m * r * w[i];
    v[i] = y;
    __syncthreads();
    const uint rh = pc.ropeDims / 2u;
    if (i < pc.ropeDims) {
        const uint j = i < rh ? i : i - rh;
        float sn, cs;
        sincosf((float)(4u * b) * qw4_inv_freq(j, pc.ropeDims, pc.log2Base), &sn, &cs);
        y = i < rh ? v[j] * cs - v[j + rh] * sn : v[j] * sn + v[j + rh] * cs;
    }
    pooled[(size_t)b * 128u + i] = __float2half(y);
}
