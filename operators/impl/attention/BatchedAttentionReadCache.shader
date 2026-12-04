#include "ComputeOpsShared.h"

%DTYPE_DEFINES_INPUT%

#define WG_SIZE 256
#define MAX_SEQ_LEN 2048 // keys per scoring tile

// Batched attention compute (Phases 1-4 of the old BatchedFusedAttention).
// Reads K/V cache that must have already been populated by a prior dispatch
// (see BatchedKVCacheWrite). Applies RoPE to Q inline.
//
// Output: dataOut[N, nHeads * headDim]
// Dispatch: (nHeads, batchSize, 1)
//
// One workgroup per (head, token). Within a workgroup, threads collaborate
// on the per-token softmax over `seqLen = pos+1` cache positions, scored in
// tiles of MAX_SEQ_LEN keys with an online softmax so any context length fits.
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
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> qIn;
#ifdef DTYPE_INPUT_IS_HALF
[[vk::binding(1, 0)]] StructuredBuffer<float16_t> kCache;
[[vk::binding(2, 0)]] StructuredBuffer<float16_t> vCache;
#else
[[vk::binding(1, 0)]] StructuredBuffer<float> kCache;
[[vk::binding(2, 0)]] StructuredBuffer<float> vCache;
#endif
[[vk::binding(3, 0)]] StructuredBuffer<uint> positions;
[[vk::binding(4, 0)]] StructuredBuffer<float> cosTable;
[[vk::binding(5, 0)]] StructuredBuffer<float> sinTable;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> dataOut;

groupshared float sharedQ[WG_SIZE]; // Max head_dim (<= WG_SIZE)
groupshared float sharedScores[MAX_SEQ_LEN];
groupshared float sharedReduce[WG_SIZE];

[numthreads(WG_SIZE, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint h = Gid.x;
    uint tokenIdx = Gid.y;
    uint tid = GTid.x;
    uint kvH = h / pc.nRep;

    if (tokenIdx >= pc.batchSize) return;

    uint pos = positions[tokenIdx];
    uint seqLen = pos + 1;
    uint tableBase = pos * pc.halfDim;

    // Phase 1: RoPE(Q) for this head into shared memory
    uint qRowBase = tokenIdx * pc.qStride + pc.qOffset;
    if (tid < pc.headDim) {
        uint gid = h * pc.headDim + tid;
        uint idxInHead = tid;
        if (idxInHead < pc.halfDim) {
            float cosVal = cosTable[tableBase + idxInHead];
            float sinVal = sinTable[tableBase + idxInHead];
            sharedQ[tid] = qIn[qRowBase + gid] * cosVal
                         - qIn[qRowBase + gid + pc.halfDim] * sinVal;
        } else {
            uint pairIdx = idxInHead - pc.halfDim;
            float cosVal = cosTable[tableBase + pairIdx];
            float sinVal = sinTable[tableBase + pairIdx];
            sharedQ[tid] = qIn[qRowBase + gid - pc.halfDim] * sinVal
                         + qIn[qRowBase + gid] * cosVal;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Phases 2-4 per tile of up to MAX_SEQ_LEN keys, merged with an online
    // softmax (running max m, sum l, V accumulator acc).
    uint lanes = WaveGetLaneCount();
    uint wave = tid / lanes;
    uint lane = WaveGetLaneIndex();
    float m = -1e30;
    float l = 0.0;
    float acc = 0.0;
    for (uint base = 0; base < seqLen; base += MAX_SEQ_LEN) {
        uint tn = min((uint)MAX_SEQ_LEN, seqLen - base);

        // Phase 2: one wave per key, lanes striding headDim, so each K row is
        // read coalesced (a thread per key made every load touch a different
        // row). Wave-size agnostic: the loop bound is uniform within a wave.
        for (uint t = wave; t < tn; t += WG_SIZE / lanes) {
            uint kBase = (base + t) * pc.alignedKvDim + kvH * pc.headDim;
            float partial = 0.0;
            for (uint i = lane; i < pc.headDim; i += lanes) {
                partial += sharedQ[i] * float(kCache[kBase + i]);
            }
            float dotSum = WaveActiveSum(partial);
            if (WaveIsFirstLane()) {
                sharedScores[t] = dotSum * pc.scale;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Phase 3: softmax
        float localMax = -1e30;
        for (uint t1 = tid; t1 < tn; t1 += WG_SIZE) {
            localMax = max(localMax, sharedScores[t1]);
        }
        sharedReduce[tid] = localMax;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = WG_SIZE / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sharedReduce[tid] = max(sharedReduce[tid], sharedReduce[tid + s]);
            }
            GroupMemoryBarrierWithGroupSync();
        }
        float mNew = max(m, sharedReduce[0]);
        GroupMemoryBarrierWithGroupSync();
        float corr = exp(m - mNew);

        float localSum = 0.0;
        for (uint t2 = tid; t2 < tn; t2 += WG_SIZE) {
            float e = exp(sharedScores[t2] - mNew);
            sharedScores[t2] = e;
            localSum += e;
        }
        sharedReduce[tid] = localSum;
        GroupMemoryBarrierWithGroupSync();
        for (uint s2 = WG_SIZE / 2; s2 > 0; s2 >>= 1) {
            if (tid < s2) {
                sharedReduce[tid] += sharedReduce[tid + s2];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        l = l * corr + sharedReduce[0];
        m = mNew;

        // Phase 4: weighted sum of V
        if (tid < pc.headDim) {
            acc *= corr;
            for (uint t3 = 0; t3 < tn; t3++) {
                acc += sharedScores[t3]
                     * float(vCache[(base + t3) * pc.alignedKvDim + kvH * pc.headDim + tid]);
            }
        }
        // The next tile overwrites sharedScores and sharedReduce.
        GroupMemoryBarrierWithGroupSync();
    }

    uint outStride = pc.nHeads * pc.headDim;
    if (tid < pc.headDim) {
        dataOut[tokenIdx * outStride + h * pc.headDim + tid] = acc / l;
    }
}
