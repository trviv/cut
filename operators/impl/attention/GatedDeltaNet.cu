// Native CUDA counterpart of GatedDeltaNet.shader — keep semantics in lockstep.
// Fused Gated DeltaNet step over N tokens: q/k L2-norm, decay/beta gates,
// delta-rule state update, and gated RMSNorm. One block per value head; thread
// j owns column j of the head's state in registers. See the shader for the
// math and buffer layout.
#include "ComputeOpsShared.h"

#define HEAD_DIM 128
#define GDN_NWARPS (HEAD_DIM / 32)

struct PushConstants {
    uint nTokens;
    uint nKHeads;
    uint qkvStride;
    uint projStride;
    uint zOffset;
    uint betaOffset;
    uint alphaOffset;
    uint outStride;
    float eps;
    float qScale;
    uint gateKind;  // output gate: 0 = silu(z) (Qwen3.5), 1 = sigmoid(z) (qwen4exp)
};

// Block-wide sum over the HEAD_DIM-thread block, broadcast to every thread.
// The trailing __syncthreads() keeps `red` safe for the next call.
static __device__ __forceinline__ float gdn_block_sum(float v, float* red, uint tid) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((tid & 31u) == 0u) red[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (uint i = 0; i < GDN_NWARPS; ++i) total += red[i];
    __syncthreads();
    return total;
}

extern "C" __global__ void cut_main(const float* __restrict__ qkv,
                                    const float* __restrict__ proj,
                                    const float* __restrict__ ssmA,
                                    const float* __restrict__ dtBias,
                                    const float* __restrict__ normW,
                                    float* __restrict__ state,
                                    float* __restrict__ outBuf,
                                    PushConstants pc) {
    __shared__ float qs[HEAD_DIM];
    __shared__ float ks[HEAD_DIM];
    __shared__ float red[GDN_NWARPS];

    uint tid = threadIdx.x;
    uint h = blockIdx.x;
    uint kh = h % pc.nKHeads;
    uint keyDim = pc.nKHeads * HEAD_DIM;

    size_t stBase = (size_t)h * HEAD_DIM * HEAD_DIM + tid;
    float s[HEAD_DIM];
    #pragma unroll
    for (uint k = 0; k < HEAD_DIM; ++k) s[k] = state[stBase + k * HEAD_DIM];

    float A = ssmA[h];
    float dtb = dtBias[h];
    float nw = normW[tid];

    for (uint t = 0; t < pc.nTokens; ++t) {
        size_t row = (size_t)t * pc.qkvStride;
        float qv = qkv[row + kh * HEAD_DIM + tid];
        float kv = qkv[row + keyDim + kh * HEAD_DIM + tid];
        float vv = qkv[row + 2 * keyDim + h * HEAD_DIM + tid];

        float qss = gdn_block_sum(qv * qv, red, tid);
        float kss = gdn_block_sum(kv * kv, red, tid);
        qs[tid] = qv / fmaxf(sqrtf(qss), pc.eps) * pc.qScale;
        ks[tid] = kv / fmaxf(sqrtf(kss), pc.eps);

        size_t prow = (size_t)t * pc.projStride;
        float a = proj[prow + pc.alphaOffset + h] + dtb;
        float sp = a > 20.0f ? a : log1pf(expf(a));
        float g = expf(A * sp);
        float beta = 1.0f / (1.0f + expf(-proj[prow + pc.betaOffset + h]));
        float zv = proj[prow + pc.zOffset + h * HEAD_DIM + tid];
        __syncthreads();

        float kvMem = 0.0f;
        #pragma unroll
        for (uint k = 0; k < HEAD_DIM; ++k) {
            s[k] *= g;
            kvMem += s[k] * ks[k];
        }
        float d = (vv - kvMem) * beta;
        float o = 0.0f;
        #pragma unroll
        for (uint k = 0; k < HEAD_DIM; ++k) {
            s[k] += ks[k] * d;
            o += s[k] * qs[k];
        }

        // Barriers inside the reduction also fence qs/ks reuse next token.
        float oss = gdn_block_sum(o * o, red, tid);
        float r = rsqrtf(oss / (float)HEAD_DIM + pc.eps);
        outBuf[(size_t)t * pc.outStride + h * HEAD_DIM + tid] =
            o * r * nw * ((pc.gateKind ? 1.0f : zv) / (1.0f + expf(-zv)));
    }

    #pragma unroll
    for (uint k = 0; k < HEAD_DIM; ++k) state[stBase + k * HEAD_DIM] = s[k];
}
