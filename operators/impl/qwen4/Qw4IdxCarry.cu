// Native CUDA counterpart of Qw4IdxCarry.shader — keep semantics in lockstep.
// Saves the raw indexer keys of the last (up to 7) positions of [P0, P1)
// (P0 = pos[0], P1 = P0 + T) into carry slot pos % 8, for the pooling of a
// later call. Keeping 7 rather than the incomplete block alone lets a caller
// roll the sequence back by up to 4 positions (rejected speculative tokens)
// and still find the raw keys of its new incomplete block. Runs after
// Qw4IdxPool.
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
    const uint start = max(P1 >= 7u ? P1 - 7u : 0u, P0);
    for (uint p = start; p < P1; ++p)
        carry[(p & 7u) * 128u + threadIdx.x] = krow[(size_t)(p - P0) * pc.ldk + threadIdx.x];
}
