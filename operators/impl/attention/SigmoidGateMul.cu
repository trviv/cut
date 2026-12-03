// Native CUDA counterpart of SigmoidGateMul.shader — keep semantics in lockstep.
// In-place data[r][c] *= sigmoid(gate[r * gateStride + gateOffset + c]).
#include "ComputeOpsShared.h"

struct PushConstants {
    uint width;
    uint dataStride;
    uint gateStride;
    uint gateOffset;
};

extern "C" __global__ void cut_main(const float* __restrict__ gate,
                                    float* __restrict__ data,
                                    PushConstants pc) {
    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    uint r = blockIdx.y;
    if (c >= pc.width) return;
    float g = gate[(size_t)r * pc.gateStride + pc.gateOffset + c];
    size_t idx = (size_t)r * pc.dataStride + c;
    data[idx] = data[idx] / (1.0f + expf(-g));
}
