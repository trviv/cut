// Native CUDA counterpart of Qw4MoeCombine.shader — keep semantics in lockstep.
// out[t][i] = sum_j wts[t][j] * Y[row(t, j)][i], row = plan[rowOfOff + t*slots + j]
// (or t*slots + j when rowOfOff == ~0: Y in entry order, the decode path).
#include "ComputeOpsShared.h"

struct PushConstants {
    uint D;
    uint slots;
    uint yStride;
    uint outStride;
    uint rowOfOff;
};

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ Y,
                                    const float* __restrict__ wts,
                                    const unsigned int* __restrict__ plan,
                                    float* __restrict__ out,
                                    PushConstants pc) {
    const uint i = blockIdx.x * 256u + threadIdx.x;
    const uint t = blockIdx.y;
    if (i >= pc.D) return;
    float acc = 0.0f;
    for (uint j = 0; j < pc.slots; ++j) {
        const uint e = t * pc.slots + j;
        const uint row = pc.rowOfOff == 0xFFFFFFFFu ? e : plan[pc.rowOfOff + e];
        acc = fmaf(wts[e], Y[(size_t)row * pc.yStride + i], acc);
    }
    out[(size_t)t * pc.outStride + i] = acc;
}
