// Native CUDA counterpart of Qw4MtpIn.shader — keep semantics in lockstep.
// qwen4exp MTP head input: for token t and hyper-connection stream s, row
// (t * hc + s) of out [T * hc, 2D] is [rmsnorm(e[t]) * enorm ; rmsnorm(h[t][s])
// * hnorm[s]] (e = token embedding [T, D], h = trunk residual [T, hc * D]),
// which eh_proj maps back to stream s of the head's residual.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint D;
    uint hc;
    float eps;
};

static __device__ __forceinline__ float cut_mtp_sum(float v, float* red) {
    #pragma unroll
    for (uint off = 16u; off >= 1u; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) tot += red[k];
    return tot;
}

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ e,
                                    const float* __restrict__ h,
                                    const float* __restrict__ enorm,
                                    const float* __restrict__ hnorm,
                                    float* __restrict__ out,
                                    PushConstants pc) {
    __shared__ float red[8];
    const uint s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* er = e + (size_t)t * pc.D;
    const float* hr = h + ((size_t)t * pc.hc + s) * pc.D;
    float se = 0.0f, sh = 0.0f;
    for (uint i = tid; i < pc.D; i += 256u) {
        se += er[i] * er[i];
        sh += hr[i] * hr[i];
    }
    se = cut_mtp_sum(se, red);
    sh = cut_mtp_sum(sh, red);
    const float re = rsqrtf(se / (float)pc.D + pc.eps), rh = rsqrtf(sh / (float)pc.D + pc.eps);
    float* o = out + ((size_t)t * pc.hc + s) * 2u * pc.D;
    for (uint i = tid; i < pc.D; i += 256u) {
        o[i] = er[i] * re * enorm[i];
        o[pc.D + i] = hr[i] * rh * hnorm[(size_t)s * pc.D + i];
    }
}
