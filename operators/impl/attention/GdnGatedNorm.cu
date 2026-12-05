// Native CUDA counterpart of GdnGatedNorm.shader — keep semantics in lockstep.
// Gated DeltaNet prefill, stage 3 of 3: the gated RMSNorm over each head's raw
// scan output, in place, all tokens in parallel. One 128-thread block per
// (head, token):  o = rmsnorm(o) * normW * silu(z)   (sigmoid(z) when gateKind)
#include "ComputeOpsShared.h"

#define GDN_D 128

struct PushConstants {
    uint outStride;
    uint projStride;
    uint zOffset;
    float eps;
    uint gateKind;  // 0 = silu(z) (Qwen3.5), 1 = sigmoid(z) (qwen4exp)
};

extern "C" __global__ void cut_main(const float* __restrict__ proj,
                                    const float* __restrict__ normW,
                                    float* __restrict__ outBuf,
                                    PushConstants pc) {
    __shared__ float red[GDN_D / 32];
    const uint tid = threadIdx.x;
    const uint h = blockIdx.x;
    const uint t = blockIdx.y;
    const size_t idx = (size_t)t * pc.outStride + h * GDN_D + tid;
    const float o = outBuf[idx];
    float ss = o * o;
    #pragma unroll
    for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    if ((tid & 31u) == 0u) red[tid >> 5] = ss;
    __syncthreads();
    const float total = red[0] + red[1] + red[2] + red[3];
    const float r = rsqrtf(total / (float)GDN_D + pc.eps);
    const float z = proj[(size_t)t * pc.projStride + pc.zOffset + h * GDN_D + tid];
    outBuf[idx] = o * r * normW[tid] * ((pc.gateKind ? 1.0f : z) / (1.0f + __expf(-z)));
}
