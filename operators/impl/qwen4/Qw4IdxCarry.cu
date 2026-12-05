// Native CUDA counterpart of Qw4IdxCarry.shader — keep semantics in lockstep.
// Saves the raw indexer keys of the positions of [P0, P1) (P0 = pos[0],
// P1 = P0 + T) in the block left incomplete at P1 into carry slot pos % 4,
// for the pooling of a later call. Runs after Qw4IdxPool.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint T;
    uint ldk;
};

extern "C" __global__ void __launch_bounds__(128) cut_main(const float* __restrict__ krow,
                                    const unsigned int* __restrict__ pos,
                                    float* __restrict__ carry,
                                    PushConstants pc) {
    const uint P0 = pos[0], P1 = P0 + pc.T;
    const uint start = max(P1 & ~3u, P0);
    for (uint p = start; p < P1; ++p)
        carry[(p & 3u) * 128u + threadIdx.x] = krow[(size_t)(p - P0) * pc.ldk + threadIdx.x];
}
