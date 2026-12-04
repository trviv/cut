#include "ComputeOpsShared.h"

%DTYPE_DEFINES_INPUT%

// Split-K ("flash-decoding") decode attention, pass 1 of 2. Workgroup (g, s)
// handles head group g — the `group` consecutive query heads h0..h0+group-1
// that share one KV head (GQA) — over chunk s of the cached positions. Chunks
// are sized at run time from seqLen, so the replayed decode command buffer
// stays valid as the sequence grows. Each K/V row is read once per group
// instead of once per query head. For each head of the group it writes
//   partial[(h * nSplit + s) * (headDim + 2)] = { max score m,
//       sum exp(score - m), sum exp(score - m) * V[0..headDim) }
// which AttentionCombine merges. The chunk is scored in tiles of MAX_CHUNK
// keys with an online softmax, so any context length fits.

#define WG_SIZE 256
#define MAX_CHUNK 256  // keys per scoring tile (a chunk may span several)
#define MAX_GROUP 4
#define MAX_WAVES 32

struct PushConstants {
    uint nHeads;
    uint headDim;
    uint alignedKvDim;
    uint nRep;   // query heads per KV head
    float scale;
    uint nSplit; // chunks per head
    uint group;  // query heads per workgroup (<= MAX_GROUP, divides nRep)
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

groupshared float sharedQ[MAX_GROUP * WG_SIZE];
groupshared float sharedScores[MAX_GROUP * MAX_CHUNK];
groupshared float tileMax[MAX_GROUP];
groupshared float tileCorr[MAX_GROUP];
groupshared float tileSum[MAX_GROUP];

[numthreads(WG_SIZE, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint tid = GTid.x;
    uint g = Gid.x / pc.nSplit;
    uint split = Gid.x % pc.nSplit;
    uint G = pc.group;
    uint h0 = g * G;
    uint kvH = h0 / pc.nRep;
    uint seqLen = runtimeParams[1];
    uint chunk = (seqLen + pc.nSplit - 1) / pc.nSplit;
    uint t0 = split * chunk;
    uint t1 = min(t0 + chunk, seqLen);
    uint n = t1 > t0 ? t1 - t0 : 0;

    for (uint r0 = 0; r0 < G; ++r0) {
        if (tid < pc.headDim) {
            sharedQ[r0 * WG_SIZE + tid] = query[(h0 + r0) * pc.headDim + tid];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint lanes = WaveGetLaneCount();
    uint wave = tid / lanes;
    uint lane = WaveGetLaneIndex();

    // Running softmax state per head; identical in every thread.
    float m[MAX_GROUP];
    float l[MAX_GROUP];
    float acc[MAX_GROUP];
    for (uint r1 = 0; r1 < MAX_GROUP; ++r1) {
        m[r1] = -1e30;
        l[r1] = 0.0;
        acc[r1] = 0.0;
    }

    for (uint base = 0; base < n; base += MAX_CHUNK) {
        uint tn = min((uint)MAX_CHUNK, n - base);

        // Scores: one wave per key, lanes striding headDim (coalesced K rows);
        // each K element feeds the dot products of all heads in the group.
        for (uint i = wave; i < tn; i += WG_SIZE / lanes) {
            uint kBase = (t0 + base + i) * pc.alignedKvDim + kvH * pc.headDim;
            float p[MAX_GROUP];
            for (uint r2 = 0; r2 < MAX_GROUP; ++r2) {
                p[r2] = 0.0;
            }
            for (uint d = lane; d < pc.headDim; d += lanes) {
                float k = float(kCache[kBase + d]);
                for (uint r3 = 0; r3 < G; ++r3) {
                    p[r3] += sharedQ[r3 * WG_SIZE + d] * k;
                }
            }
            for (uint r4 = 0; r4 < G; ++r4) {
                float dotSum = WaveActiveSum(p[r4]);
                if (WaveIsFirstLane()) {
                    sharedScores[r4 * MAX_CHUNK + i] = dotSum * pc.scale;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Softmax statistics: wave r handles head r of the group, turning its
        // scores into exp(score - new max) in place.
        if (wave < G) {
            uint r = wave;
            float mt = -1e30;
            for (uint i1 = lane; i1 < tn; i1 += lanes) {
                mt = max(mt, sharedScores[r * MAX_CHUNK + i1]);
            }
            mt = WaveActiveMax(mt);
            float mOld = -1e30;
            for (uint q = 0; q < MAX_GROUP; ++q) {
                if (q == r) mOld = m[q];
            }
            float mNew = max(mOld, mt);
            float s = 0.0;
            for (uint i2 = lane; i2 < tn; i2 += lanes) {
                float e = exp(sharedScores[r * MAX_CHUNK + i2] - mNew);
                sharedScores[r * MAX_CHUNK + i2] = e;
                s += e;
            }
            s = WaveActiveSum(s);
            if (WaveIsFirstLane()) {
                tileMax[r] = mNew;
                tileCorr[r] = exp(mOld - mNew);
                tileSum[r] = s;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint r5 = 0; r5 < G; ++r5) {
            float corr = tileCorr[r5];
            l[r5] = l[r5] * corr + tileSum[r5];
            m[r5] = tileMax[r5];
            acc[r5] *= corr;
        }

        // Unnormalized weighted V sums: one thread per head element (coalesced
        // V rows), each V element feeding every head of the group.
        if (tid < pc.headDim) {
            for (uint i3 = 0; i3 < tn; ++i3) {
                float v = float(vCache[(t0 + base + i3) * pc.alignedKvDim + kvH * pc.headDim + tid]);
                for (uint r6 = 0; r6 < G; ++r6) {
                    acc[r6] += sharedScores[r6 * MAX_CHUNK + i3] * v;
                }
            }
        }
        // The next tile overwrites sharedScores and the stats.
        GroupMemoryBarrierWithGroupSync();
    }

    // An empty chunk (short context) writes only l = 0, which
    // AttentionCombine skips.
    for (uint r7 = 0; r7 < G; ++r7) {
        uint outBase = ((h0 + r7) * pc.nSplit + split) * (pc.headDim + 2);
        if (tid < pc.headDim && n > 0) {
            partial[outBase + 2 + tid] = acc[r7];
        }
        if (tid == 0) {
            partial[outBase] = m[r7];
            partial[outBase + 1] = l[r7];
        }
    }
}
