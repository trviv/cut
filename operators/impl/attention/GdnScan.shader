#include "ComputeOpsShared.h"

// Gated DeltaNet prefill, stage 2 of 3: the sequential delta-rule scan with no
// workgroup synchronization. q/k come pre-normalized from GdnPrep.
//
// 4 workgroups per value head (32 state columns each), 128 threads: thread
// (c, s) = (tid >> 2, tid & 3) owns rows [32s, 32s + 32) of column c in
// registers; the per-token dot products are summed over the 4 slices with quad
// lane swaps (the 4 slices of a column are one quad on any wave size). Per
// token (kh = h % nKHeads):
//   g = exp(ssmA[h] * softplus(alpha + dtBias[h])), beta = sigmoid(beta)
//   S *= g;  d_c = (v_c - sum_k S[k][c] k_k) * beta;  S[k][c] += k_k d_c
//   o_c = sum_k S[k][c] q_k          (raw; GdnGatedNorm applies the norm)

#define GDN_D 128
#define GDN_SLICE 32

struct PushConstants {
    uint nTokens;
    uint nKHeads;
    uint qkvStride;
    uint qkStride;
    uint projStride;
    uint betaOffset;
    uint alphaOffset;
    uint outStride;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> qkv;
[[vk::binding(1, 0)]] StructuredBuffer<float> qk;
[[vk::binding(2, 0)]] StructuredBuffer<float> proj;
[[vk::binding(3, 0)]] StructuredBuffer<float> ssmA;
[[vk::binding(4, 0)]] StructuredBuffer<float> dtBias;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> state;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> outBuf;

float quadSum(float v) {
    v += QuadReadAcrossX(v);
    v += QuadReadAcrossY(v);
    return v;
}

[numthreads(GDN_D, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint tid = GTid.x;
    uint h = Gid.x >> 2;
    uint c = (Gid.x & 3u) * 32u + (tid >> 2);
    uint s = tid & 3u;
    uint kh = h % pc.nKHeads;
    uint keyDim = pc.nKHeads * GDN_D;

    uint stBase = h * GDN_D * GDN_D + (s * GDN_SLICE) * GDN_D + c;
    float S[GDN_SLICE];
    [unroll]
    for (uint i = 0; i < GDN_SLICE; ++i) {
        S[i] = state[stBase + i * GDN_D];
    }

    float A = ssmA[h];
    float dtb = dtBias[h];
    uint qOff = kh * GDN_D + s * GDN_SLICE;
    uint kOff = keyDim + qOff;

    for (uint t = 0; t < pc.nTokens; ++t) {
        uint row = t * pc.qkStride;
        uint prow = t * pc.projStride;
        float a = proj[prow + pc.alphaOffset + h] + dtb;
        float g = exp(A * (a > 20.0 ? a : log(1.0 + exp(a))));
        float beta = 1.0 / (1.0 + exp(-proj[prow + pc.betaOffset + h]));
        float vv = qkv[t * pc.qkvStride + 2u * keyDim + h * GDN_D + c];

        float mem = 0.0;
        [unroll]
        for (uint i1 = 0; i1 < GDN_SLICE; ++i1) {
            S[i1] *= g;
            mem += S[i1] * qk[row + kOff + i1];
        }
        mem = quadSum(mem);
        float d = (vv - mem) * beta;
        float o = 0.0;
        [unroll]
        for (uint i2 = 0; i2 < GDN_SLICE; ++i2) {
            S[i2] += qk[row + kOff + i2] * d;
            o += S[i2] * qk[row + qOff + i2];
        }
        o = quadSum(o);
        if (s == 0u) {
            outBuf[t * pc.outStride + h * GDN_D + c] = o;
        }
    }

    [unroll]
    for (uint i3 = 0; i3 < GDN_SLICE; ++i3) {
        state[stBase + i3 * GDN_D] = S[i3];
    }
}
