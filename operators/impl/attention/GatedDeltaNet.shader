#include "ComputeOpsShared.h"

// Gated DeltaNet recurrence (Qwen3.5 / Qwen3-Next linear attention), fused with
// its prologue (q/k L2-norm, decay and beta gates) and epilogue (gated
// RMSNorm). One workgroup per value head h; thread j owns column j of that
// head's [HEAD_DIM x HEAD_DIM] state, held in registers across all N tokens.
//
// Per token t (k-head kh = h % nKHeads, i.e. q/k heads are TILED across value
// heads — the Qwen3.5 GGUF layout, same as ggml_repeat in llama.cpp):
//   q = l2norm(q_kh) * qScale        k = l2norm(k_kh)       v = v_h
//   g = exp(ssmA[h] * softplus(alpha_h + dtBias[h]))  (ssmA = -exp(A_log))
//   beta = sigmoid(beta_h)
//   S   = g * S
//   d_j = (v_j - sum_k S[k][j] k_k) * beta
//   S[k][j] += k_k d_j
//   o_j = sum_k S[k][j] q_k
//   out_j = rmsnorm(o)_j * normW_j * silu(z_hj)
//
// Inputs are read in place:
//   qkv  [N, qkvStride]  conv output: q at [0, nK*D), k at [nK*D, 2*nK*D),
//                        v at [2*nK*D, 2*nK*D + nV*D)
//   proj [N, projStride] fused input projection: z at zOffset (+ h*D),
//                        beta at betaOffset (+ h), alpha at alphaOffset (+ h)

#define HEAD_DIM 128
#define MAX_WAVES 32

struct PushConstants {
    uint nTokens;
    uint nKHeads;
    uint qkvStride;
    uint projStride;
    uint zOffset;
    uint betaOffset;
    uint alphaOffset;
    uint outStride;
    float eps;     // L2-norm floor and gated-RMSNorm epsilon
    float qScale;  // 1 / sqrt(HEAD_DIM)
    uint gateKind;  // 0 = silu(z), 1 = sigmoid(z)
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> qkv;
[[vk::binding(1, 0)]] StructuredBuffer<float> proj;
[[vk::binding(2, 0)]] StructuredBuffer<float> ssmA;     // [nVHeads]
[[vk::binding(3, 0)]] StructuredBuffer<float> dtBias;   // [nVHeads]
[[vk::binding(4, 0)]] StructuredBuffer<float> normW;    // [HEAD_DIM]
[[vk::binding(5, 0)]] RWStructuredBuffer<float> state;  // [nVHeads, D, D]
[[vk::binding(6, 0)]] RWStructuredBuffer<float> outBuf; // [N, outStride]

groupshared float qs[HEAD_DIM];
groupshared float ks[HEAD_DIM];
groupshared float red[MAX_WAVES];

// Workgroup-wide sum, broadcast to every thread. Waves reduce with subgroup
// arithmetic; one partial per wave is folded through shared memory, so this
// is correct for any subgroup size (32 on NVIDIA, 64 on RDNA).
float blockSum(float v, uint tid) {
    float w = WaveActiveSum(v);
    uint lanes = WaveGetLaneCount();
    if (WaveIsFirstLane()) {
        red[tid / lanes] = w;
    }
    GroupMemoryBarrierWithGroupSync();
    uint nWaves = (HEAD_DIM + lanes - 1) / lanes;
    float total = 0.0;
    for (uint i = 0; i < nWaves; ++i) {
        total += red[i];
    }
    GroupMemoryBarrierWithGroupSync();
    return total;
}

[numthreads(HEAD_DIM, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint tid = GTid.x;
    uint h = Gid.x;
    uint kh = h % pc.nKHeads;
    uint keyDim = pc.nKHeads * HEAD_DIM;

    uint stBase = h * HEAD_DIM * HEAD_DIM + tid;
    float s[HEAD_DIM];
    [unroll]
    for (uint k = 0; k < HEAD_DIM; ++k) {
        s[k] = state[stBase + k * HEAD_DIM];
    }

    float A = ssmA[h];
    float dtb = dtBias[h];
    float nw = normW[tid];

    for (uint t = 0; t < pc.nTokens; ++t) {
        uint row = t * pc.qkvStride;
        float qv = qkv[row + kh * HEAD_DIM + tid];
        float kv = qkv[row + keyDim + kh * HEAD_DIM + tid];
        float vv = qkv[row + 2 * keyDim + h * HEAD_DIM + tid];

        float qss = blockSum(qv * qv, tid);
        float kss = blockSum(kv * kv, tid);
        qs[tid] = qv / max(sqrt(qss), pc.eps) * pc.qScale;
        ks[tid] = kv / max(sqrt(kss), pc.eps);

        uint prow = t * pc.projStride;
        float a = proj[prow + pc.alphaOffset + h] + dtb;
        float sp = a > 20.0 ? a : log(1.0 + exp(a));
        float g = exp(A * sp);
        float beta = 1.0 / (1.0 + exp(-proj[prow + pc.betaOffset + h]));
        float zv = proj[prow + pc.zOffset + h * HEAD_DIM + tid];
        GroupMemoryBarrierWithGroupSync();

        float kvMem = 0.0;
        [unroll]
        for (uint k1 = 0; k1 < HEAD_DIM; ++k1) {
            s[k1] *= g;
            kvMem += s[k1] * ks[k1];
        }
        float d = (vv - kvMem) * beta;
        float o = 0.0;
        [unroll]
        for (uint k2 = 0; k2 < HEAD_DIM; ++k2) {
            s[k2] += ks[k2] * d;
            o += s[k2] * qs[k2];
        }

        // The barriers inside this reduction also guarantee every thread is
        // done reading qs/ks before the next token overwrites them.
        float oss = blockSum(o * o, tid);
        float r = rsqrt(oss / float(HEAD_DIM) + pc.eps);
        outBuf[t * pc.outStride + h * HEAD_DIM + tid] =
            o * r * nw * ((pc.gateKind != 0u ? 1.0 : zv) / (1.0 + exp(-zv)));
    }

    [unroll]
    for (uint k3 = 0; k3 < HEAD_DIM; ++k3) {
        state[stBase + k3 * HEAD_DIM] = s[k3];
    }
}
