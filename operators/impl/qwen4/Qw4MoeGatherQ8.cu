// Native CUDA counterpart of Qw4MoeGatherQ8.shader — keep semantics in lockstep.
//
// Gathers Q8QuantizeRows output rows into expert-sorted order for the grouped
// MoE GEMMs: row r of the output is token plan[srcOff + r] of the input (zero
// for padding rows). Values Int8 [rows, K]; scales block-major
// [2 * K/32, stride] (planes d and d * sum(q)). One block (128 threads) per
// output row; rows past plan[1] are left alone.
#include "ComputeOpsShared.h"

// The prelude remaps the CUDA vector types; use a local 16-byte vector.
struct __align__(16) cut_mg_u4 { unsigned int x, y, z, w; };

struct PushConstants {
    uint K;
    uint sStrideIn;
    uint sStrideOut;
    uint srcOff;
};

extern "C" __global__ void __launch_bounds__(128) cut_main(const cut_mg_u4* __restrict__ xq,
                                    const float* __restrict__ xs,
                                    const unsigned int* __restrict__ plan,
                                    float* __restrict__ os,
                                    cut_mg_u4* __restrict__ oq,
                                    PushConstants pc) {
    const uint r = blockIdx.x;
    if (r >= plan[1]) return;
    const uint src = plan[pc.srcOff + r];
    const bool ok = src != 0xFFFFFFFFu;
    const uint chunks = pc.K / 16u;
    for (uint i = threadIdx.x; i < chunks; i += 128u) {
        cut_mg_u4 v = {0u, 0u, 0u, 0u};
        if (ok) v = xq[(size_t)src * chunks + i];
        oq[(size_t)r * chunks + i] = v;
    }
    const uint nb2 = 2u * (pc.K / 32u);
    for (uint i = threadIdx.x; i < nb2; i += 128u)
        os[(size_t)i * pc.sStrideOut + r] = ok ? xs[(size_t)i * pc.sStrideIn + src] : 0.0f;
}
