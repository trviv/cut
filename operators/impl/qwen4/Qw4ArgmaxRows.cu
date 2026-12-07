// Native CUDA counterpart of Qw4ArgmaxRows.shader — keep semantics in lockstep.
// out[r] = argmax_j x[r * ld + j] over j < n (ties to the lower index), one
// 1024-thread block per row.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint n;
    uint ld;
};

extern "C" __global__ void __launch_bounds__(1024) cut_main(const float* __restrict__ x,
                                    unsigned int* __restrict__ out,
                                    PushConstants pc) {
    __shared__ float bv[32];
    __shared__ uint bi[32];
    const float* row = x + (size_t)blockIdx.x * pc.ld;
    float v = -3.402823466e38f;
    uint idx = 0xFFFFFFFFu;
    for (uint j = threadIdx.x; j < pc.n; j += 1024u) {
        const float a = row[j];
        if (a > v) { v = a; idx = j; }
    }
    #pragma unroll
    for (uint o = 16u; o >= 1u; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const uint oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    const uint w = threadIdx.x >> 5;
    if ((threadIdx.x & 31u) == 0u) { bv[w] = v; bi[w] = idx; }
    __syncthreads();
    if (w == 0u) {
        v = bv[threadIdx.x];
        idx = bi[threadIdx.x];
        #pragma unroll
        for (uint o = 16u; o >= 1u; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const uint oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (threadIdx.x == 0u) out[blockIdx.x] = idx;
    }
}
