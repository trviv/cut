// Native CUDA counterpart of SplitKReduce.shader — keep semantics in lockstep.
//
// Second pass of a split-K int8 GEMM (MatMulQ8I8NK / MatMulQ4I8NK /
// MatMulQ6I8NK with kSplit != 0): sums the S partial results P[s][M][ldp]
// and applies the epilogue the GEMM skipped, writing C (rows strideC floats
// apart; D, when read, uses the same stride):
//   C[m][n] = epi(sum_s P[s][m][n]),  epi: 0 = x, 1 = silu(x), 2 = x + D,
//   3 = x * D.
// One thread per output element.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint M;
    uint N;
    uint S;        // number of partial slices
    uint ldp;      // row stride of each partial slice (floats)
    uint strideC;  // row stride of C and D (floats)
    uint fusion;
};

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ partial,
                                    const float* __restrict__ dataD,
                                    float* __restrict__ dataC,
                                    PushConstants pc) {
    const uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pc.M * pc.N) return;
    const uint m = idx / pc.N, n = idx - m * pc.N;
    const size_t slice = (size_t)pc.M * pc.ldp;
    float acc = 0.0f;
    for (uint s = 0; s < pc.S; ++s)
        acc += partial[s * slice + (size_t)m * pc.ldp + n];
    const size_t o = (size_t)m * pc.strideC + n;
    if (pc.fusion == 1u) acc = acc / (1.0f + __expf(-acc));
    else if (pc.fusion == 2u) acc += dataD[o];
    else if (pc.fusion == 3u) acc *= dataD[o];
    dataC[o] = acc;
}
