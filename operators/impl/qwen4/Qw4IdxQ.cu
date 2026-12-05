// Native CUDA counterpart of Qw4IdxQ.shader — keep semantics in lockstep.
// QSA indexer queries (qwen4exp): per token t and indexer head h, out =
// rope(rmsnorm(q[t][h]) * w, pos[t]) in fp16 (128 dims; rope as Qw4IdxPool).
#include "ComputeOpsShared.h"
#include "Qw4Common.cuh"

struct PushConstants {
    uint ldq;
    uint nHeads;
    uint ropeDims;
    float log2Base;
    float eps;
};

extern "C" __global__ void __launch_bounds__(128) cut_main(const float* __restrict__ q,
                                    const unsigned int* __restrict__ pos,
                                    const float* __restrict__ w,
                                    half* __restrict__ out,
                                    PushConstants pc) {
    __shared__ float v[128];
    __shared__ float red[4];
    const uint h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const float x = q[(size_t)t * pc.ldq + h * 128u + i];
    float ss = x * x;
    #pragma unroll
    for (uint o = 16u; o >= 1u; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((i & 31u) == 0u) red[i >> 5] = ss;
    __syncthreads();
    const float r = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.0f + pc.eps);
    float y = x * r * w[i];
    v[i] = y;
    __syncthreads();
    const uint rh = pc.ropeDims / 2u;
    if (i < pc.ropeDims) {
        const uint j = i < rh ? i : i - rh;
        float sn, cs;
        sincosf((float)pos[t] * qw4_inv_freq(j, pc.ropeDims, pc.log2Base), &sn, &cs);
        y = i < rh ? v[j] * cs - v[j + rh] * sn : v[j] * sn + v[j + rh] * cs;
    }
    out[((size_t)t * pc.nHeads + h) * 128u + i] = __float2half(y);
}
