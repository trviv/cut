// Native CUDA counterpart of AttentionCombine.shader — keep semantics in lockstep.
// Split-K decode attention, pass 2 of 2: merge AttentionSplit's nSplit
// partials per head. With M = max_s m_s and w_s = exp(m_s - M):
//   out[h][d] = sum_s w_s * acc_s[d] / sum_s w_s * l_s
// The split weights are computed once per block (one thread per split) so
// the per-element loop is just independent, unrolled loads. Splits with
// l = 0 are empty chunks whose V sums were never written: they are skipped.
#include "ComputeOpsShared.h"

#define MAX_SPLIT 64

struct PushConstants {
    uint headDim;
    uint nSplit;
};

extern "C" __global__ void cut_main(const float* __restrict__ partial,
                                    float* __restrict__ dataOut,
                                    PushConstants pc) {
    __shared__ float w[MAX_SPLIT];
    __shared__ float invL;
    const uint tid = threadIdx.x;
    const uint h = blockIdx.x;
    const uint stride = pc.headDim + 2;
    const size_t base = (size_t)h * pc.nSplit * stride;

    if (tid < 32u) {
        // Warp 0: M = max_s m_s, then w_s and L = sum_s w_s * l_s.
        float M = -1e30f;
        for (uint s = tid; s < pc.nSplit; s += 32u) M = fmaxf(M, partial[base + s * stride]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        float L = 0.0f;
        for (uint s = tid; s < pc.nSplit; s += 32u) {
            const float ls = partial[base + s * stride + 1];
            const float ws = ls > 0.0f ? __expf(partial[base + s * stride] - M) : 0.0f;
            w[s] = ws;
            L = fmaf(ws, ls, L);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) L += __shfl_xor_sync(0xffffffffu, L, o);
        if (tid == 0u) invL = 1.0f / L;
    }
    __syncthreads();

    if (tid >= pc.headDim) return;
    float acc = 0.0f;
    #pragma unroll 8
    for (uint s = 0; s < pc.nSplit; ++s)
        if (w[s] != 0.0f) acc = fmaf(w[s], partial[base + s * stride + 2 + tid], acc);
    dataOut[h * pc.headDim + tid] = acc * invL;
}
