// Native CUDA counterpart of Qw4HcPre.shader — keep semantics in lockstep.
// Hyper-connection stream mix (qwen4exp): out[t][i] = sum_s xn[t][s][i] *
// sigmoid(gate[t][s][i]) over the hc streams (the 1/hc mean is folded into
// the norm weights that produced xn).
#include "ComputeOpsShared.h"

struct PushConstants {
    uint D;
    uint hc;
    uint xnStride;
    uint gateStride;
    uint outStride;
};

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ xn,
                                    const float* __restrict__ gate,
                                    float* __restrict__ out,
                                    PushConstants pc) {
    const uint i = blockIdx.x * 256u + threadIdx.x;
    const uint t = blockIdx.y;
    if (i >= pc.D) return;
    const float* x = xn + (size_t)t * pc.xnStride + i;
    const float* g = gate + (size_t)t * pc.gateStride + i;
    float acc = 0.0f;
    for (uint s = 0; s < pc.hc; ++s)
        acc += x[(size_t)s * pc.D] / (1.0f + __expf(-g[(size_t)s * pc.D]));
    out[(size_t)t * pc.outStride + i] = acc;
}
