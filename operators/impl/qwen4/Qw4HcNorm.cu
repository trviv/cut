// Native CUDA counterpart of Qw4HcNorm.shader — keep semantics in lockstep.
//
// Hyper-connection residual update + grouped RMSNorm (qwen4exp). The residual
// holds hc parallel streams of D floats per token: res[t][s][i].
//   update: res[t][s][:] += out[t][:] * 2 * sigmoid(inj[t][injOffset + s])
//   init:   res[t][s][:] = out[t][:]  (the residual starts as hc copies)
//   norm:   xn[t][s][i] = res[t][s][i] * rsqrt(mean_i res[t][s][:]^2 + eps) * w[s][i]
// One block per (stream s = blockIdx.x, token t = blockIdx.y).
#include "ComputeOpsShared.h"

// The prelude remaps the CUDA vector types; use a local 16-byte vector.
struct __align__(16) cut_hc_f4 { float x, y, z, w; };

struct PushConstants {
    uint D;
    uint resStride;
    uint xnStride;
    uint outStride;
    uint injStride;
    uint injOffset;
    uint flags;      // bit 0: update, bit 1: norm, bit 2: init
    float eps;
};

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ out,
                                    const float* __restrict__ inj,
                                    const float* __restrict__ w,
                                    float* __restrict__ res,
                                    float* __restrict__ xn,
                                    PushConstants pc) {
    __shared__ float red[8];
    const uint s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    float* r = res + (size_t)t * pc.resStride + (size_t)s * pc.D;
    float scale = 0.0f;
    if (pc.flags & 1u) {
        const float g = inj[(size_t)t * pc.injStride + pc.injOffset + s];
        scale = 2.0f / (1.0f + expf(-g));
    }
    const float* o = out + (size_t)t * pc.outStride;
    float ss = 0.0f;
    for (uint i = tid * 4u; i < pc.D; i += 1024u) {
        cut_hc_f4 v = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!(pc.flags & 4u)) v = *reinterpret_cast<const cut_hc_f4*>(r + i);
        if (pc.flags & 4u) {
            v = *reinterpret_cast<const cut_hc_f4*>(o + i);
            *reinterpret_cast<cut_hc_f4*>(r + i) = v;
        } else if (pc.flags & 1u) {
            const cut_hc_f4 b = *reinterpret_cast<const cut_hc_f4*>(o + i);
            v.x = fmaf(b.x, scale, v.x); v.y = fmaf(b.y, scale, v.y);
            v.z = fmaf(b.z, scale, v.z); v.w = fmaf(b.w, scale, v.w);
            *reinterpret_cast<cut_hc_f4*>(r + i) = v;
        }
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    if (!(pc.flags & 2u)) return;
    #pragma unroll
    for (uint off = 16u; off >= 1u; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) tot += red[k];
    const float rr = rsqrtf(tot / (float)pc.D + pc.eps);
    float* x = xn + (size_t)t * pc.xnStride + (size_t)s * pc.D;
    const float* ws = w + (size_t)s * pc.D;
    for (uint i = tid * 4u; i < pc.D; i += 1024u) {
        const cut_hc_f4 v = *reinterpret_cast<const cut_hc_f4*>(r + i);
        const cut_hc_f4 g = *reinterpret_cast<const cut_hc_f4*>(ws + i);
        cut_hc_f4 o4;
        o4.x = v.x * rr * g.x; o4.y = v.y * rr * g.y;
        o4.z = v.z * rr * g.z; o4.w = v.w * rr * g.w;
        *reinterpret_cast<cut_hc_f4*>(x + i) = o4;
    }
}
