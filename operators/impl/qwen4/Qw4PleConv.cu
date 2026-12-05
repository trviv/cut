// Native CUDA counterpart of Qw4PleConv.shader — keep semantics in lockstep.
//
// PLE depthwise causal conv (qwen4exp), dilated by the n-gram size, + SiLU +
// residual: for channel c of C and token t of T,
//   y = silu(sum_k w[c][k] * x(t - (K-1-k) * dil, c))
//   res[t][c] += gated[t][c] + y
// where x(tau, c) = normed[tau][c] for tau >= 0, else the conv history
// state[H + tau][c] (H = (K-1) * dil rows, oldest first) from earlier tokens.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint C;
    uint K;
    uint dil;
    uint H;
    uint xStride;    // row stride of normed / gated
    uint resStride;
};

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ normed,
                                    const float* __restrict__ gated,
                                    const float* __restrict__ w,
                                    const float* __restrict__ state,
                                    float* __restrict__ res,
                                    PushConstants pc) {
    const uint c = blockIdx.x * 256u + threadIdx.x;
    const uint t = blockIdx.y;
    if (c >= pc.C) return;
    float acc = 0.0f;
    for (uint k = 0; k < pc.K; ++k) {
        const int tau = (int)t - (int)((pc.K - 1u - k) * pc.dil);
        const float x = tau >= 0 ? normed[(size_t)tau * pc.xStride + c]
                                 : state[(size_t)((int)pc.H + tau) * pc.C + c];
        acc = fmaf(w[(size_t)c * pc.K + k], x, acc);
    }
    const float y = acc / (1.0f + expf(-acc));
    const size_t ri = (size_t)t * pc.resStride + c;
    res[ri] += gated[(size_t)t * pc.xStride + c] + y;
}
