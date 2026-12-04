#include "ComputeOpsShared.h"

%DTYPE_DEFINES_INPUT%

// Split-K ("flash-decoding") decode attention, pass 1 of 2. Each head's cached
// positions are cut into NSPLIT chunks sized at run time from seqLen, so the
// replayed decode command buffer stays valid as the sequence grows; workgroup
// (h, s) handles chunk s of head h and writes a partial result
//   partial[(h * NSPLIT + s) * (headDim + 2)] = { max score m, sum exp(score - m),
//                                                 sum exp(score - m) * V[0..headDim) }
// which AttentionCombine merges. Same math as Attention, more parallelism:
// nHeads * NSPLIT workgroups instead of nHeads. A chunk longer than MAX_CHUNK
// is scored tile by tile with an online softmax, so any context length fits.

#define WG_SIZE 256
#define NSPLIT 8
#define MAX_CHUNK 256  // keys per scoring tile (a chunk may span several)
#define MAX_WAVES 32

struct PushConstants {
    uint nHeads;
    uint headDim;
    uint alignedKvDim;
    uint nRep;
    float scale;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> query;
#ifdef DTYPE_INPUT_IS_HALF
[[vk::binding(1, 0)]] StructuredBuffer<float16_t> kCache;
[[vk::binding(2, 0)]] StructuredBuffer<float16_t> vCache;
#else
[[vk::binding(1, 0)]] StructuredBuffer<float> kCache;
[[vk::binding(2, 0)]] StructuredBuffer<float> vCache;
#endif
[[vk::binding(3, 0)]] StructuredBuffer<uint> runtimeParams;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> partial;

groupshared float sharedQ[WG_SIZE];
groupshared float sharedScores[MAX_CHUNK];
groupshared float red[MAX_WAVES];

[numthreads(WG_SIZE, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint tid = GTid.x;
    uint h = Gid.x / NSPLIT;
    uint split = Gid.x % NSPLIT;
    uint kvH = h / pc.nRep;
    uint seqLen = runtimeParams[1];
    uint chunk = (seqLen + NSPLIT - 1) / NSPLIT;
    uint t0 = split * chunk;
    uint t1 = min(t0 + chunk, seqLen);
    uint n = t1 > t0 ? t1 - t0 : 0;
    uint outBase = (h * NSPLIT + split) * (pc.headDim + 2);

    if (tid < pc.headDim) {
        sharedQ[tid] = query[h * pc.headDim + tid];
    }
    GroupMemoryBarrierWithGroupSync();

    uint lanes = WaveGetLaneCount();
    uint wave = tid / lanes;
    uint lane = WaveGetLaneIndex();
    float m = -1e30;
    float l = 0.0;
    float acc = 0.0;
    for (uint base = 0; base < n; base += MAX_CHUNK) {
        uint tn = min((uint)MAX_CHUNK, n - base);

        // Scores: one wave per key, lanes striding headDim (coalesced K rows).
        for (uint i = wave; i < tn; i += WG_SIZE / lanes) {
            uint kBase = (t0 + base + i) * pc.alignedKvDim + kvH * pc.headDim;
            float p = 0.0;
            for (uint d = lane; d < pc.headDim; d += lanes) {
                p += sharedQ[d] * float(kCache[kBase + d]);
            }
            float dotSum = WaveActiveSum(p);
            if (WaveIsFirstLane()) {
                sharedScores[i] = dotSum * pc.scale;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Tile max, merged into the running max.
        float localMax = -1e30;
        for (uint i1 = tid; i1 < tn; i1 += WG_SIZE) {
            localMax = max(localMax, sharedScores[i1]);
        }
        float wm = WaveActiveMax(localMax);
        if (WaveIsFirstLane()) red[wave] = wm;
        GroupMemoryBarrierWithGroupSync();
        float mNew = m;
        for (uint w = 0; w < WG_SIZE / lanes; ++w) mNew = max(mNew, red[w]);
        GroupMemoryBarrierWithGroupSync();
        float corr = exp(m - mNew);

        // exp(score - mNew) and its sum.
        float localSum = 0.0;
        for (uint i2 = tid; i2 < tn; i2 += WG_SIZE) {
            float e = exp(sharedScores[i2] - mNew);
            sharedScores[i2] = e;
            localSum += e;
        }
        float ws = WaveActiveSum(localSum);
        if (WaveIsFirstLane()) red[wave] = ws;
        GroupMemoryBarrierWithGroupSync();
        float ts = 0.0;
        for (uint w2 = 0; w2 < WG_SIZE / lanes; ++w2) ts += red[w2];
        l = l * corr + ts;
        m = mNew;

        // Unnormalized weighted V sum (one thread per head element; coalesced).
        if (tid < pc.headDim) {
            acc *= corr;
            for (uint i3 = 0; i3 < tn; ++i3) {
                acc += sharedScores[i3] *
                       float(vCache[(t0 + base + i3) * pc.alignedKvDim + kvH * pc.headDim + tid]);
            }
        }
        // The next tile overwrites sharedScores and red.
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid < pc.headDim) {
        partial[outBase + 2 + tid] = acc;
    }
    if (tid == 0) {
        partial[outBase] = m;
        partial[outBase + 1] = l;
    }
}
