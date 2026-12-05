// Native CUDA counterpart of Qw4ConvHist.shader — keep semantics in lockstep.
// Rolls a conv history of H rows x C channels (oldest first) forward by the
// T new rows of x: afterwards it holds the last H rows of [state ; x].
// One thread per channel, so the in-place shift never races.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint C;
    uint T;
    uint H;
    uint xStride;
};

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ x,
                                    float* __restrict__ state,
                                    PushConstants pc) {
    const uint c = blockIdx.x * 256u + threadIdx.x;
    if (c >= pc.C) return;
    float v[16];
    #pragma unroll
    for (uint j = 0; j < 16u; ++j) {
        if (j < pc.H) {
            const uint src = j + pc.T;  // row of [state ; x]
            v[j] = src < pc.H ? state[(size_t)src * pc.C + c]
                              : x[(size_t)(src - pc.H) * pc.xStride + c];
        }
    }
    #pragma unroll
    for (uint j = 0; j < 16u; ++j)
        if (j < pc.H) state[(size_t)j * pc.C + c] = v[j];
}
