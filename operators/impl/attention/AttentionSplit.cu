// Native CUDA counterpart of AttentionSplit.shader — keep semantics in lockstep.
// Split-K ("flash-decoding") decode attention, pass 1 of 2: block (h, s) scores
// chunk s of head h's cached positions (chunk sized at run time from seqLen)
// and writes { max m, sum exp(score - m), sum exp(score - m) * V } for
// AttentionCombine. Chunks longer than MAX_CHUNK are scored tile by tile.
//
// NOTE: the Float32 and Int8-free variants follow Attention.cu: branch only on
// CUT_DTYPE_INPUT_IS_HALF (via cut_kv_t), never on other dtype macros.
#include "ComputeOpsShared.h"
#include "AttentionCommon.cuh"

#define NSPLIT 8
#define MAX_CHUNK 256
#define QREG ((CUT_ATTN_WG + 31) / 32) // Q elements per lane (headDim <= WG)

struct PushConstants {
    uint nHeads;
    uint headDim;
    uint alignedKvDim;
    uint nRep;
    float scale;
};

extern "C" __global__ void cut_main(const float* __restrict__ query,
                                    const cut_kv_t* __restrict__ kCache,
                                    const cut_kv_t* __restrict__ vCache,
                                    const uint* __restrict__ runtimeParams,
                                    float* __restrict__ partial,
                                    PushConstants pc) {
    __shared__ float sharedScores[MAX_CHUNK];
    __shared__ float red[CUT_ATTN_NWARPS];

    const uint tid = threadIdx.x;
    const uint h = blockIdx.x / NSPLIT;
    const uint split = blockIdx.x % NSPLIT;
    const uint kvH = h / pc.nRep;
    const uint seqLen = runtimeParams[1];
    const uint chunk = (seqLen + NSPLIT - 1) / NSPLIT;
    const uint t0 = split * chunk;
    const uint t1 = min(t0 + chunk, seqLen);
    const uint n = t1 > t0 ? t1 - t0 : 0u;
    const size_t outBase = (size_t)(h * NSPLIT + split) * (pc.headDim + 2);

    // Each lane's share of the query, Q[lane + 32j], lives in registers: the
    // scoring loop below reads exactly those elements for every key.
    const uint lane0 = tid & 31u;
    float qr[QREG];
    #pragma unroll
    for (uint j = 0; j < QREG; ++j) {
        const uint d = lane0 + 32u * j;
        qr[j] = d < pc.headDim ? query[h * pc.headDim + d] : 0.0f;
    }

    // The chunk is scored in tiles of MAX_CHUNK keys with an online softmax
    // (running max m, sum l and V accumulator acc), so any context length
    // fits. A chunk of <= MAX_CHUNK keys is one tile and the math is exactly
    // the single-pass form.
    const uint warp = tid >> 5, lane = tid & 31u;
    float m = -1e30f, l = 0.0f, acc = 0.0f;
    for (uint base = 0; base < n; base += MAX_CHUNK) {
        const uint tn = min((uint)MAX_CHUNK, n - base);
        for (uint i = warp; i < tn; i += CUT_ATTN_NWARPS) {
            const uint kBase = (t0 + base + i) * pc.alignedKvDim + kvH * pc.headDim;
            float p = 0.0f;
            #pragma unroll
            for (uint j = 0; j < QREG; ++j) {
                const uint d = lane + 32u * j;
                if (d < pc.headDim) p += qr[j] * cut_kv_load(kCache[kBase + d]);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (lane == 0u) sharedScores[i] = p * pc.scale;
        }
        __syncthreads();

        float localMax = -1e30f;
        for (uint i = tid; i < tn; i += CUT_ATTN_WG) localMax = fmaxf(localMax, sharedScores[i]);
        const float mNew = fmaxf(m, cut_block_reduce_max(localMax, red, tid));
        const float corr = __expf(m - mNew);

        float localSum = 0.0f;
        for (uint i = tid; i < tn; i += CUT_ATTN_WG) {
            const float e = __expf(sharedScores[i] - mNew);
            sharedScores[i] = e;
            localSum += e;
        }
        // Its barriers also publish the exp scores to the V pass below.
        l = l * corr + cut_block_reduce_sum(localSum, red, tid);
        m = mNew;

        if (tid < pc.headDim) {
            acc *= corr;
            for (uint i = 0; i < tn; ++i)
                acc += sharedScores[i] * cut_kv_load(vCache[(t0 + base + i) * pc.alignedKvDim + kvH * pc.headDim + tid]);
        }
        __syncthreads(); // the next tile overwrites sharedScores
    }
    if (tid < pc.headDim) partial[outBase + 2 + tid] = acc;
    if (tid == 0u) {
        partial[outBase] = m;
        partial[outBase + 1] = l;
    }
}
