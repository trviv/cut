// Native CUDA counterpart of Qw4MoeRoute.shader — keep semantics in lockstep.
//
// MoE router (qwen4exp): per token t (one warp), softmax over the nExp router
// logits, the topK largest (ties to the lower expert id), weights renormalized
// to sum 1. When sharedIdx != ~0, logit column nExp is the shared expert's
// gate: slot topK routes to expert sharedIdx with weight sigmoid(logit).
//   ids  [T, slots] UInt32,  wts [T, slots] Float32  (slots = topK + shared)
// 8 warps (tokens) per block; nExp <= 1024, topK <= 32.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint T;
    uint nExp;
    uint topK;
    uint lgStride;
    uint slots;
    uint sharedIdx;
};

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ logits,
                                    float* __restrict__ wts,
                                    unsigned int* __restrict__ ids,
                                    PushConstants pc) {
    const uint lane = threadIdx.x & 31u;
    const uint t = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (t >= pc.T) return;
    const float* lg = logits + (size_t)t * pc.lgStride;
    float v[32];  // nExp / 32 values per lane, expert e = lane + 32 j
    const uint per = (pc.nExp + 31u) / 32u;
    float mx = -3.402823466e38f;
    #pragma unroll
    for (uint j = 0; j < 32u; ++j) {
        const uint e = lane + 32u * j;
        v[j] = (j < per && e < pc.nExp) ? lg[e] : -3.402823466e38f;
        mx = fmaxf(mx, v[j]);
    }
    #pragma unroll
    for (uint off = 16u; off >= 1u; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    float sum = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 32u; ++j) {
        v[j] = (j < per) ? expf(v[j] - mx) : -1.0f;  // probabilities (unnormalized); -1 = absent
        if (j < per && v[j] >= 0.0f) sum += v[j];
    }
    #pragma unroll
    for (uint off = 16u; off >= 1u; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    // Missing experts (e >= nExp) were -inf -> exp = 0; mark them absent.
    #pragma unroll
    for (uint j = 0; j < 32u; ++j)
        if (j < per && lane + 32u * j >= pc.nExp) v[j] = -1.0f;

    float selSum = 0.0f;
    float selP = 0.0f;
    uint selE = 0u;
    for (uint k = 0; k < pc.topK; ++k) {
        // Lane-local best (highest p, lowest expert id on ties).
        float bp = -2.0f;
        uint be = 0xFFFFFFFFu;
        #pragma unroll
        for (uint j = 0; j < 32u; ++j) {
            if (j < per && v[j] > bp) { bp = v[j]; be = lane + 32u * j; }
        }
        #pragma unroll
        for (uint off = 16u; off >= 1u; off >>= 1) {
            const float op = __shfl_xor_sync(0xffffffffu, bp, off);
            const uint oe = __shfl_xor_sync(0xffffffffu, be, off);
            if (op > bp || (op == bp && oe < be)) { bp = op; be = oe; }
        }
        if (be != 0xFFFFFFFFu && (be & 31u) == lane) {
            #pragma unroll
            for (uint j = 0; j < 32u; ++j)
                if (j == (be >> 5)) v[j] = -1.0f;
        }
        const float p = bp / sum;
        selSum += p;
        if (lane == k) { selP = p; selE = be; }
    }
    const float denom = fmaxf(selSum, 6.103515625e-5f);
    if (lane < pc.topK) {
        ids[(size_t)t * pc.slots + lane] = selE;
        wts[(size_t)t * pc.slots + lane] = selP / denom;
    }
    if (pc.sharedIdx != 0xFFFFFFFFu && lane == 0u) {
        const float g = lg[pc.nExp];
        ids[(size_t)t * pc.slots + pc.topK] = pc.sharedIdx;
        wts[(size_t)t * pc.slots + pc.topK] = 1.0f / (1.0f + expf(-g));
    }
}
