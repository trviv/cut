// Native CUDA counterpart of Qw4Copy.shader — keep semantics in lockstep.
// dst[dstOff + i] = src[srcOff + r * rowStride + i] for i < n, where r =
// sel[0] when useSel (a row picked at run time, e.g. by the host between
// replays of a recorded command buffer) and 0 otherwise.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint n;
    uint srcOff;
    uint dstOff;
    uint rowStride;
    uint useSel;
};

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ src,
                                    const unsigned int* __restrict__ sel,
                                    float* __restrict__ dst,
                                    PushConstants pc) {
    const size_t i = (size_t)blockIdx.x * 256u + threadIdx.x;
    if (i >= pc.n) return;
    const size_t r = pc.useSel ? sel[0] : 0u;
    dst[pc.dstOff + i] = src[pc.srcOff + r * pc.rowStride + i];
}
