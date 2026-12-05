// Native CUDA counterpart of Qw4PleGate.shader — keep semantics in lockstep.
//
// PLE n-gram embedding gate (qwen4exp), per token t and hyper-connection
// stream s (one block each), streams of D floats:
//   q = rmsnorm(res[t][s]) * wq[s],  k = rmsnorm(key[t][s]) * wk[s]
//   a = <q, k> / sqrt(D),  g = sigmoid(sign(a) * sqrt(max(|a|, 1e-6)))
//   gated[t][s][i]  = value[t][i] * g
//   normed[t][s][i] = gated[t][s][i] * rsqrt(mean gated[t][s]^2 + eps) * wc[s][i]
#include "ComputeOpsShared.h"

struct PushConstants {
    uint D;
    uint resStride;
    uint keyStride;
    uint valueStride;
    uint outStride;   // row stride of gated / normed
    float eps;
};

static __device__ __forceinline__ float cut_ple_sum(float v, float* red) {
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

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ res,
                                    const float* __restrict__ key,
                                    const float* __restrict__ value,
                                    const float* __restrict__ wq,
                                    const float* __restrict__ wk,
                                    const float* __restrict__ wc,
                                    float* __restrict__ gated,
                                    float* __restrict__ normed,
                                    PushConstants pc) {
    __shared__ float red[8];
    const uint s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* r = res + (size_t)t * pc.resStride + (size_t)s * pc.D;
    const float* k = key + (size_t)t * pc.keyStride + (size_t)s * pc.D;
    const float* v = value + (size_t)t * pc.valueStride;
    const float* q_w = wq + (size_t)s * pc.D;
    const float* k_w = wk + (size_t)s * pc.D;
    float srr = 0.0f, skk = 0.0f, sdot = 0.0f, svv = 0.0f;
    for (uint i = tid; i < pc.D; i += 256u) {
        const float a = r[i], b = k[i], c = v[i];
        srr += a * a;
        skk += b * b;
        sdot += a * q_w[i] * b * k_w[i];
        svv += c * c;
    }
    srr = cut_ple_sum(srr, red);
    skk = cut_ple_sum(skk, red);
    sdot = cut_ple_sum(sdot, red);
    svv = cut_ple_sum(svv, red);
    const float invD = 1.0f / (float)pc.D;
    const float rq = rsqrtf(srr * invD + pc.eps), rk = rsqrtf(skk * invD + pc.eps);
    const float a = sdot * rq * rk * rsqrtf((float)pc.D);
    const float mag = sqrtf(fmaxf(fabsf(a), 1e-6f));
    const float sg = a > 0.0f ? mag : (a < 0.0f ? -mag : 0.0f);
    const float g = 1.0f / (1.0f + expf(-sg));
    const float rn = rsqrtf(g * g * svv * invD + pc.eps);
    float* go = gated + (size_t)t * pc.outStride + (size_t)s * pc.D;
    float* no = normed + (size_t)t * pc.outStride + (size_t)s * pc.D;
    const float* c_w = wc + (size_t)s * pc.D;
    for (uint i = tid; i < pc.D; i += 256u) {
        const float gv = v[i] * g;
        go[i] = gv;
        no[i] = gv * rn * c_w[i];
    }
}
