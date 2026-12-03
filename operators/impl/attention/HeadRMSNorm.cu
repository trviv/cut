// Native CUDA counterpart of HeadRMSNorm.shader — keep semantics in lockstep.
// In-place per-head RMSNorm (shared weight) over strided rows; one block per
// (head, row).
#include "ComputeOpsShared.h"

#define HRN_WG 128
#define HRN_NWARPS (HRN_WG / 32)

struct PushConstants {
    uint headDim;
    uint rowStride;
    uint colOffset;
    float eps;
};

extern "C" __global__ void cut_main(const float* __restrict__ weight,
                                    float* __restrict__ data,
                                    PushConstants pc) {
    __shared__ float red[HRN_NWARPS];
    uint tid = threadIdx.x;
    size_t base = (size_t)blockIdx.y * pc.rowStride + pc.colOffset +
                  (size_t)blockIdx.x * pc.headDim;

    float local = 0.0f;
    for (uint i = tid; i < pc.headDim; i += HRN_WG) {
        float v = data[base + i];
        local += v * v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        local += __shfl_xor_sync(0xffffffffu, local, o);
    if ((tid & 31u) == 0u) red[tid >> 5] = local;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (uint j = 0; j < HRN_NWARPS; ++j) total += red[j];
    float scale = rsqrtf(total / (float)pc.headDim + pc.eps);

    for (uint i = tid; i < pc.headDim; i += HRN_WG)
        data[base + i] = data[base + i] * scale * weight[i];
}
