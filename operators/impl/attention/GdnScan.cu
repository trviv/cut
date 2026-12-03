// Native CUDA counterpart of GdnScan.shader — keep semantics in lockstep.
// Gated DeltaNet prefill, stage 2 of 3: the sequential delta-rule scan with no
// block-level synchronization. q/k come pre-normalized from GdnPrep.
//
// Grid: 4 blocks per value head (32 state columns each), 128 threads: thread
// (c, s) = (tid >> 2, tid & 3) owns rows [32s, 32s + 32) of column c in
// registers; the two per-token dot products are summed over the 4 slices with
// lane shuffles inside the 4-lane group. Per token (kh = h % nKHeads):
//   g = exp(ssmA[h] * softplus(alpha + dtBias[h])), beta = sigmoid(beta)
//   S *= g;  d_c = (v_c - sum_k S[k][c] k_k) * beta;  S[k][c] += k_k d_c
//   o_c = sum_k S[k][c] q_k          (raw; GdnGatedNorm applies the norm)
#include "ComputeOpsShared.h"

#define GDN_D 128
#define GDN_SLICE 32
#define GDN_CHUNK 32
#define GDN_SROW 36   // padded q/k slice stride in shared memory

struct PushConstants {
    uint nTokens;
    uint nKHeads;
    uint qkvStride;   // conv output row stride (v at 2 * nKHeads * 128)
    uint qkStride;    // GdnPrep output row stride (q | k)
    uint projStride;  // fused projection row stride
    uint betaOffset;
    uint alphaOffset;
    uint outStride;
};

struct __align__(16) cut_gs_f32x4 { float x, y, z, w; };

extern "C" __global__ void cut_main(const float* __restrict__ qkv,
                                    const float* __restrict__ qk,
                                    const float* __restrict__ proj,
                                    const float* __restrict__ ssmA,
                                    const float* __restrict__ dtBias,
                                    float* __restrict__ state,
                                    float* __restrict__ outBuf,
                                    PushConstants pc) {
    const uint tid = threadIdx.x;
    const uint h = blockIdx.x >> 2;
    const uint c = (blockIdx.x & 3u) * 32u + (tid >> 2);
    const uint s = tid & 3u;
    const uint kh = h % pc.nKHeads;
    const uint keyDim = pc.nKHeads * GDN_D;

    float S[GDN_SLICE];
    float* st = state + (size_t)h * GDN_D * GDN_D + (size_t)(s * GDN_SLICE) * GDN_D + c;
    #pragma unroll
    for (int i = 0; i < GDN_SLICE; ++i) S[i] = st[(size_t)i * GDN_D];

    const float A = ssmA[h];
    const float dtb = dtBias[h];

    // Chunks of GDN_CHUNK tokens are staged in shared memory by the whole
    // block (one L2 round trip per chunk rather than per token): the k-head's
    // normalized q and k, this block's 32 v columns and the per-token gates.
    // q/k slices sit GDN_SROW floats apart so the four slices a quad reads
    // fall in different banks (float4 reads stay 16-byte aligned).
    __shared__ __align__(16) float sQK[GDN_CHUNK][2 * 4 * GDN_SROW];
    __shared__ float sV[GDN_CHUNK][32];
    __shared__ float sG[GDN_CHUNK];
    __shared__ float sBeta[GDN_CHUNK];
    const uint colBase = (blockIdx.x & 3u) * 32u;
    const uint cl = tid >> 2;

    for (uint t0 = 0; t0 < pc.nTokens; t0 += GDN_CHUNK) {
        const uint T = min((uint)GDN_CHUNK, pc.nTokens - t0);
        __syncthreads();  // the previous chunk's readers are done
        // q | k: 2 * 128 floats per token, as float4s.
        for (uint i = tid; i < T * 64u; i += 128u) {
            const uint tt = i >> 6, j = i & 63u;    // j < 32: q, else k
            const uint e = (j & 31u) * 4u;           // element within the head
            const float* src = qk + (size_t)(t0 + tt) * pc.qkStride +
                               (j < 32u ? 0u : keyDim) + kh * GDN_D + e;
            const cut_gs_f32x4 v = *reinterpret_cast<const cut_gs_f32x4*>(src);
            float* dst = &sQK[tt][(j < 32u ? 0u : 4u * GDN_SROW) + (e >> 5) * GDN_SROW + (e & 31u)];
            *reinterpret_cast<cut_gs_f32x4*>(dst) = v;
        }
        for (uint i = tid; i < T * 32u; i += 128u) {
            const uint tt = i >> 5, cc = i & 31u;
            sV[tt][cc] = qkv[(size_t)(t0 + tt) * pc.qkvStride + 2u * keyDim + h * GDN_D + colBase + cc];
        }
        if (tid < T) {
            const size_t prow = (size_t)(t0 + tid) * pc.projStride;
            const float a = proj[prow + pc.alphaOffset + h] + dtb;
            sG[tid] = __expf(A * (a > 20.0f ? a : log1pf(__expf(a))));
            sBeta[tid] = 1.0f / (1.0f + __expf(-proj[prow + pc.betaOffset + h]));
        }
        __syncthreads();

        for (uint tt = 0; tt < T; ++tt) {
            const cut_gs_f32x4* q4 = reinterpret_cast<const cut_gs_f32x4*>(&sQK[tt][s * GDN_SROW]);
            const cut_gs_f32x4* k4 = reinterpret_cast<const cut_gs_f32x4*>(&sQK[tt][4u * GDN_SROW + s * GDN_SROW]);
            const float g = sG[tt];
            const float beta = sBeta[tt];

            // Four independent accumulators break the dot products' FMA chains.
            float m4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int i = 0; i < GDN_SLICE / 4; ++i) {
                const cut_gs_f32x4 kk = k4[i];
                S[4 * i] *= g;     m4[0] = fmaf(S[4 * i], kk.x, m4[0]);
                S[4 * i + 1] *= g; m4[1] = fmaf(S[4 * i + 1], kk.y, m4[1]);
                S[4 * i + 2] *= g; m4[2] = fmaf(S[4 * i + 2], kk.z, m4[2]);
                S[4 * i + 3] *= g; m4[3] = fmaf(S[4 * i + 3], kk.w, m4[3]);
            }
            float mem = (m4[0] + m4[1]) + (m4[2] + m4[3]);
            mem += __shfl_xor_sync(0xffffffffu, mem, 1);
            mem += __shfl_xor_sync(0xffffffffu, mem, 2);
            const float d = (sV[tt][cl] - mem) * beta;
            float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int i = 0; i < GDN_SLICE / 4; ++i) {
                const cut_gs_f32x4 kk = k4[i];
                const cut_gs_f32x4 qq = q4[i];
                S[4 * i] = fmaf(kk.x, d, S[4 * i]);         o4[0] = fmaf(S[4 * i], qq.x, o4[0]);
                S[4 * i + 1] = fmaf(kk.y, d, S[4 * i + 1]); o4[1] = fmaf(S[4 * i + 1], qq.y, o4[1]);
                S[4 * i + 2] = fmaf(kk.z, d, S[4 * i + 2]); o4[2] = fmaf(S[4 * i + 2], qq.z, o4[2]);
                S[4 * i + 3] = fmaf(kk.w, d, S[4 * i + 3]); o4[3] = fmaf(S[4 * i + 3], qq.w, o4[3]);
            }
            float o = (o4[0] + o4[1]) + (o4[2] + o4[3]);
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            if (s == 0u) outBuf[(size_t)(t0 + tt) * pc.outStride + h * GDN_D + c] = o;
        }
    }

    #pragma unroll
    for (int i = 0; i < GDN_SLICE; ++i) st[(size_t)i * GDN_D] = S[i];
}
