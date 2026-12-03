#include "ComputeOpsShared.h"

// Causal depthwise conv1d over a rolling state, followed by SiLU: the "short
// convolution" in front of a Gated DeltaNet (Qwen3.5 / Qwen3-Next linear
// attention) or Mamba mixer.
//
// One thread per channel walks the N tokens in order so the history (the last
// CONV_K-1 inputs, oldest first) stays in registers:
//   out[t][c] = silu(w[c][0]*h0 + w[c][1]*h1 + w[c][2]*h2 + w[c][3]*x[t][c])
// On exit the last CONV_K-1 inputs are written back to `state`, so decode
// (N = 1) and chunked prefill continue the same sequence.
//
// The conv input is read in place from a fused projection output: element
// (t, c) lives at x[t * xStride + xOffset + c].

#define CONV_K 4

struct PushConstants {
    uint nTokens;
    uint channels;
    uint xStride;    // row stride of x, in elements
    uint xOffset;    // first conv channel within each x row
    uint wStride;    // row stride of weight ([channels, CONV_K], aligned)
    uint outStride;  // row stride of out (channels aligned to 4)
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> x;
[[vk::binding(1, 0)]] StructuredBuffer<float> weight;    // [channels, wStride]
[[vk::binding(2, 0)]] RWStructuredBuffer<float> state;   // [CONV_K-1, outStride]
[[vk::binding(3, 0)]] RWStructuredBuffer<float> outBuf;  // [nTokens, outStride]

[numthreads(256, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID) {
    uint c = DTid.x;
    if (c >= pc.channels) return;

    float h0 = state[0 * pc.outStride + c];
    float h1 = state[1 * pc.outStride + c];
    float h2 = state[2 * pc.outStride + c];
    float w0 = weight[c * pc.wStride + 0];
    float w1 = weight[c * pc.wStride + 1];
    float w2 = weight[c * pc.wStride + 2];
    float w3 = weight[c * pc.wStride + 3];

    for (uint t = 0; t < pc.nTokens; ++t) {
        float xv = x[t * pc.xStride + pc.xOffset + c];
        float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xv;
        outBuf[t * pc.outStride + c] = acc / (1.0 + exp(-acc));
        h0 = h1;
        h1 = h2;
        h2 = xv;
    }

    state[0 * pc.outStride + c] = h0;
    state[1 * pc.outStride + c] = h1;
    state[2 * pc.outStride + c] = h2;
}
