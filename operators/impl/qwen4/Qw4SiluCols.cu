// Native CUDA counterpart of Qw4SiluCols.shader — keep semantics in lockstep.
// out[t][i] = silu(src[t * srcStride + i]) for i < n (the low-rank half of a
// fused hyper-connection projection; the remaining columns are the inject).
#include "ComputeOpsShared.h"

struct PushConstants {
    uint n;
    uint srcStride;
    uint outStride;
};

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ src,
                                    float* __restrict__ out,
                                    PushConstants pc) {
    const uint i = blockIdx.x * 256u + threadIdx.x;
    const uint t = blockIdx.y;
    if (i >= pc.n) return;
    const float v = src[(size_t)t * pc.srcStride + i];
    out[(size_t)t * pc.outStride + i] = v / (1.0f + __expf(-v));
}
