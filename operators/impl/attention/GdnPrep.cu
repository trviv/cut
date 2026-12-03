// Native CUDA counterpart of GdnPrep.shader — keep semantics in lockstep.
// Gated DeltaNet prefill, stage 1 of 3 (GdnPrep -> GdnScan -> GdnGatedNorm):
// L2-normalize every token's q and k heads in parallel, so the sequential
// scan needs no reductions. One 128-thread block per (vector, token), where
// vector v < nKHeads is q head v and v >= nKHeads is k head v - nKHeads:
//   qk[t][v*128 + i] = x[i] / max(||x||, eps) * (v < nKHeads ? qScale : 1)
#include "ComputeOpsShared.h"

#define GDN_D 128

struct PushConstants {
    uint nKHeads;
    uint qkvStride;  // row stride of the conv output (q | k | v)
    uint qkStride;   // row stride of qk (2 * nKHeads * 128)
    float eps;
    float qScale;
};

extern "C" __global__ void cut_main(const float* __restrict__ qkv,
                                    float* __restrict__ qk,
                                    PushConstants pc) {
    __shared__ float red[GDN_D / 32];
    const uint tid = threadIdx.x;
    const uint v = blockIdx.x;
    const uint t = blockIdx.y;
    const float x = qkv[(size_t)t * pc.qkvStride + v * GDN_D + tid];
    float ss = x * x;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    __syncthreads();
    const float total = red[0] + red[1] + red[2] + red[3];
    const float scale = (v < pc.nKHeads ? pc.qScale : 1.0f) / fmaxf(sqrtf(total), pc.eps);
    qk[(size_t)t * pc.qkStride + v * GDN_D + tid] = x * scale;
}
