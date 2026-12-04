// Native CUDA counterpart of BatchedAttentionReadCache.shader — keep
// semantics in lockstep.
//
// Batched attention reading a pre-populated K/V cache (see
// BatchedKVCacheWrite); Q gets RoPE inline. One workgroup per (head, token);
// threads collaborate on the per-token softmax over seqLen = pos+1 cache
// positions, scored in tiles of MAX_SEQ_LEN keys with an online softmax so any
// context length fits. Output: dataOut[N, nHeads * headDim]. Dispatch:
// (nHeads, batchSize, 1).
#include "ComputeOpsShared.h"
#include "AttentionCommon.cuh"

#ifndef WG_SIZE
#define WG_SIZE 256
#endif
#ifndef MAX_SEQ_LEN
#define MAX_SEQ_LEN 2048 // keys per scoring tile
#endif

struct PushConstants {
    uint batchSize;
    uint nHeads;
    uint nKvHeads;
    uint headDim;
    uint alignedKvDim;
    uint nRep;           // nHeads / nKvHeads (GQA)
    float scale;
    uint halfDim;
    uint qStride;
    uint qOffset;
};

extern "C" __global__ void cut_main(const float* __restrict__ qIn,
                                    const cut_kv_t* __restrict__ kCache,
                                    const cut_kv_t* __restrict__ vCache,
                                    const uint* __restrict__ positions,
                                    const float* __restrict__ cosTable,
                                    const float* __restrict__ sinTable,
                                    float* __restrict__ dataOut,
                                    PushConstants pc) {
    uint h = blockIdx.x;
    uint tokenIdx = blockIdx.y;
    uint tid = threadIdx.x;
    uint kvH = h / pc.nRep;

    // Uniform across the workgroup, so the early-out is barrier-safe.
    if (tokenIdx >= pc.batchSize) return;

    uint pos = positions[tokenIdx];
    uint seqLen = pos + 1;
    uint tableBase = pos * pc.halfDim;

    __shared__ float sharedQ[CUT_ATTN_WG];
    __shared__ float sharedScores[MAX_SEQ_LEN];
    __shared__ float red[CUT_ATTN_NWARPS];

    // Phase 1: RoPE(Q) for this head into shared memory
    uint qRowBase = tokenIdx * pc.qStride + pc.qOffset;
    if (tid < pc.headDim) {
        uint gid = h * pc.headDim + tid;
        sharedQ[tid] = cut_rope_half_split(qIn, qRowBase, gid, cosTable, sinTable,
                                           tableBase, pc.headDim, pc.halfDim);
    }
    __syncthreads();

    // Phases 2-4 per tile of up to MAX_SEQ_LEN keys, merged with an online
    // softmax (running max m, sum l, V accumulator acc).
    const uint warp = tid >> 5, lane = tid & 31u;
    float m = -1e30f, l = 0.0f, acc = 0.0f;
    for (uint base = 0; base < seqLen; base += MAX_SEQ_LEN) {
        const uint tn = min((uint)MAX_SEQ_LEN, seqLen - base);

        // Phase 2: one warp per key, lanes striding headDim, so each K row is
        // read coalesced (a thread per key made every load touch a different
        // row).
        for (uint t = warp; t < tn; t += CUT_ATTN_NWARPS) {
            uint kBase = (base + t) * pc.alignedKvDim + kvH * pc.headDim;
            float partial = 0.0f;
            for (uint i = lane; i < pc.headDim; i += 32u)
                partial += sharedQ[i] * cut_kv_load(kCache[kBase + i]);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1)
                partial += __shfl_xor_sync(0xffffffffu, partial, o);
            if (lane == 0u) sharedScores[t] = partial * pc.scale;
        }
        __syncthreads();

        // Phase 3: softmax (warp-shuffle block reductions; all 256 threads call)
        float localMax = -1e30f;
        for (uint t = tid; t < tn; t += WG_SIZE)
            localMax = fmaxf(localMax, sharedScores[t]);
        const float mNew = fmaxf(m, cut_block_reduce_max(localMax, red, tid));
        const float corr = expf(m - mNew);

        float localSum = 0.0f;
        for (uint t = tid; t < tn; t += WG_SIZE) {
            sharedScores[t] = expf(sharedScores[t] - mNew);
            localSum += sharedScores[t];
        }
        // Its barriers also publish the exp scores to the V pass below.
        l = l * corr + cut_block_reduce_sum(localSum, red, tid);
        m = mNew;

        // Phase 4: weighted sum of V
        if (tid < pc.headDim) {
            acc *= corr;
            for (uint t = 0; t < tn; t++)
                acc += sharedScores[t]
                     * cut_kv_load(vCache[(base + t) * pc.alignedKvDim + kvH * pc.headDim + tid]);
        }
        __syncthreads(); // the next tile overwrites sharedScores
    }

    uint outStride = pc.nHeads * pc.headDim;
    if (tid < pc.headDim)
        dataOut[tokenIdx * outStride + h * pc.headDim + tid] = acc / l;
}
