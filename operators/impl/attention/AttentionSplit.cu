// Native CUDA counterpart of AttentionSplit.shader — keep semantics in lockstep.
// Split-K ("flash-decoding") decode attention, pass 1 of 2. Block (g, s)
// handles head group g — the `group` consecutive query heads h0..h0+group-1
// that share one KV head (GQA) — over chunk s of the cached positions (chunk
// sized at run time from seqLen, so a replayed decode command buffer stays
// valid as the sequence grows). Each K/V row is read once per group instead
// of once per query head. For each head of the group it writes
//   partial[(h * nSplit + s) * (headDim + 2)] = { max score m,
//       sum exp(score - m), sum exp(score - m) * V[0..headDim) }
// which AttentionCombine merges. The chunk is scored in tiles of MAX_CHUNK
// keys with an online softmax, so any context length fits.
//
// Layout: lane L of a warp owns head elements [L*E, L*E + E), so one warp
// reads a whole K or V row per key with a single vector load per lane
// (16 bytes at headDim 256 in fp16). Warps take keys round-robin in both the
// scoring and the V pass; the per-warp V sums are added up at the end.
//
// NOTE: the Float32 and Int8-free variants follow Attention.cu: branch only on
// CUT_DTYPE_INPUT_IS_HALF (via cut_kv_t), never on other dtype macros.
#include "ComputeOpsShared.h"
#include "AttentionCommon.cuh"

#define MAX_CHUNK 256
#define MAX_GROUP 4
#define MAX_HD CUT_ATTN_WG

struct PushConstants {
    uint nHeads;
    uint headDim;
    uint alignedKvDim;
    uint nRep;   // query heads per KV head
    float scale;
    uint nSplit; // chunks per head
    uint group;  // query heads per block (<= MAX_GROUP, divides nRep)
};

// The prelude redefines uint4/uint2, so vector loads use local structs.
struct __align__(16) SplitU128 { unsigned int a, b, c, d; };
struct __align__(8) SplitU64 { unsigned int a, b; };

static __device__ __forceinline__ void split_unpack_half2(unsigned int w, float& x, float& y) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w));
    x = f.x;
    y = f.y;
}

// E consecutive cache elements at p as floats. VEC: one aligned vector load
// (the caller guarantees alignment and that all E elements exist); else
// bounds-checked scalar loads of elements d0..d0+E-1 below `limit`.
template <int E, bool VEC>
static __device__ __forceinline__ void split_load(const cut_kv_t* __restrict__ p,
                                                  uint d0, uint limit, float (&o)[E]) {
    if constexpr (VEC) {
#if CUT_DTYPE_INPUT_IS_HALF
        if constexpr (E == 8) {
            const SplitU128 r = *reinterpret_cast<const SplitU128*>(p);
            split_unpack_half2(r.a, o[0], o[1]);
            split_unpack_half2(r.b, o[2], o[3]);
            split_unpack_half2(r.c, o[4], o[5]);
            split_unpack_half2(r.d, o[6], o[7]);
        } else if constexpr (E == 4) {
            const SplitU64 r = *reinterpret_cast<const SplitU64*>(p);
            split_unpack_half2(r.a, o[0], o[1]);
            split_unpack_half2(r.b, o[2], o[3]);
        } else {
            split_unpack_half2(*reinterpret_cast<const unsigned int*>(p), o[0], o[1]);
        }
#else
        #pragma unroll
        for (int e = 0; e < E; e += 4 > E ? E : 4) {
            if constexpr (E >= 4) {
                const float4 f = *reinterpret_cast<const float4*>(p + e);
                o[e] = f.x; o[e + 1] = f.y; o[e + 2] = f.z; o[e + 3] = f.w;
            } else {
                const float2 f = *reinterpret_cast<const float2*>(p + e);
                o[e] = f.x; o[e + 1] = f.y;
            }
        }
#endif
    } else {
        #pragma unroll
        for (int e = 0; e < E; ++e)
            o[e] = d0 + e < limit ? cut_kv_load(p[e]) : 0.0f;
    }
}

template <int E, bool VEC>
static __device__ __forceinline__ void split_body(
    const float* __restrict__ query, const cut_kv_t* __restrict__ kCache,
    const cut_kv_t* __restrict__ vCache, const uint* __restrict__ runtimeParams,
    float* __restrict__ partial, const PushConstants& pc,
    float (*sharedScores)[MAX_CHUNK], float (*warpAcc)[MAX_HD],
    float* tileMax, float* tileCorr, float* tileSum) {
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5, lane = tid & 31u;
    const uint g = blockIdx.x / pc.nSplit;
    const uint split = blockIdx.x % pc.nSplit;
    const uint G = pc.group;
    const uint h0 = g * G;
    const uint kvH = h0 / pc.nRep;
    const uint seqLen = runtimeParams[1];
    const uint chunk = (seqLen + pc.nSplit - 1) / pc.nSplit;
    const uint t0 = split * chunk;
    const uint t1 = min(t0 + chunk, seqLen);
    const uint n = t1 > t0 ? t1 - t0 : 0u;
    const uint d0 = lane * E; // this lane's head elements: d0 .. d0 + E - 1
    const uint rowOff = kvH * pc.headDim + d0;

    float qr[MAX_GROUP][E];
    #pragma unroll
    for (uint r = 0; r < MAX_GROUP; ++r) {
        #pragma unroll
        for (int e = 0; e < E; ++e) {
            const uint d = d0 + e;
            qr[r][e] = (r < G && d < pc.headDim) ? query[(h0 + r) * pc.headDim + d] : 0.0f;
        }
    }

    // Running softmax state per head (identical in every thread) and this
    // warp's share of the weighted V sums.
    float m[MAX_GROUP], l[MAX_GROUP], acc[MAX_GROUP][E];
    #pragma unroll
    for (uint r = 0; r < MAX_GROUP; ++r) {
        m[r] = -1e30f;
        l[r] = 0.0f;
        #pragma unroll
        for (int e = 0; e < E; ++e) acc[r][e] = 0.0f;
    }

    for (uint base = 0; base < n; base += MAX_CHUNK) {
        const uint tn = min((uint)MAX_CHUNK, n - base);
        const size_t tileRow = (size_t)(t0 + base) * pc.alignedKvDim + rowOff;

        // Scores: one warp per key; each K element feeds every group head.
        #pragma unroll 2
        for (uint i = warp; i < tn; i += CUT_ATTN_NWARPS) {
            float k[E];
            split_load<E, VEC>(kCache + tileRow + (size_t)i * pc.alignedKvDim, d0, pc.headDim, k);
            float p[MAX_GROUP];
            #pragma unroll
            for (uint r = 0; r < MAX_GROUP; ++r) {
                p[r] = 0.0f;
                #pragma unroll
                for (int e = 0; e < E; ++e) p[r] = fmaf(qr[r][e], k[e], p[r]);
            }
            #pragma unroll
            for (uint r = 0; r < MAX_GROUP; ++r) {
                if (r < G) {
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) p[r] += __shfl_xor_sync(0xffffffffu, p[r], o);
                    if (lane == 0u) sharedScores[r][i] = p[r] * pc.scale;
                }
            }
        }
        __syncthreads();

        // Softmax statistics: warp r handles head r of the group, turning its
        // scores into exp(score - new max) in place.
        if (warp < G) {
            const uint r = warp;
            float mt = -1e30f;
            for (uint i = lane; i < tn; i += 32u) mt = fmaxf(mt, sharedScores[r][i]);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
            float mOld = -1e30f;
            #pragma unroll
            for (uint q = 0; q < MAX_GROUP; ++q) if (q == r) mOld = m[q];
            const float mNew = fmaxf(mOld, mt);
            float s = 0.0f;
            for (uint i = lane; i < tn; i += 32u) {
                const float e = __expf(sharedScores[r][i] - mNew);
                sharedScores[r][i] = e;
                s += e;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0u) {
                tileMax[r] = mNew;
                tileCorr[r] = __expf(mOld - mNew);
                tileSum[r] = s;
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint r = 0; r < MAX_GROUP; ++r) {
            if (r < G) {
                const float corr = tileCorr[r];
                l[r] = l[r] * corr + tileSum[r];
                m[r] = tileMax[r];
                #pragma unroll
                for (int e = 0; e < E; ++e) acc[r][e] *= corr;
            }
        }

        // Weighted V sums: one warp per key (one vector load per lane), each
        // V element feeding every head of the group.
        #pragma unroll 2
        for (uint i = warp; i < tn; i += CUT_ATTN_NWARPS) {
            float v[E];
            split_load<E, VEC>(vCache + tileRow + (size_t)i * pc.alignedKvDim, d0, pc.headDim, v);
            #pragma unroll
            for (uint r = 0; r < MAX_GROUP; ++r) {
                if (r < G) {
                    const float w = sharedScores[r][i];
                    #pragma unroll
                    for (int e = 0; e < E; ++e) acc[r][e] = fmaf(w, v[e], acc[r][e]);
                }
            }
        }
        __syncthreads(); // the next tile overwrites sharedScores and the stats
    }

    // Add up the warps' V sums head by head and write the partials. An empty
    // chunk (short context) writes only l = 0, which AttentionCombine skips;
    // the branch is uniform across the block.
    if (n == 0u) {
        if (tid < G) {
            const size_t outBase = (size_t)((h0 + tid) * pc.nSplit + split) * (pc.headDim + 2);
            partial[outBase] = -1e30f;
            partial[outBase + 1] = 0.0f;
        }
        return;
    }
    #pragma unroll
    for (uint r = 0; r < MAX_GROUP; ++r) {
        if (r < G) {
            #pragma unroll
            for (int e = 0; e < E; ++e)
                if (d0 + e < MAX_HD) warpAcc[warp][d0 + e] = acc[r][e];
            __syncthreads();
            const size_t outBase = (size_t)((h0 + r) * pc.nSplit + split) * (pc.headDim + 2);
            if (tid < pc.headDim) {
                float sum = 0.0f;
                #pragma unroll
                for (uint w = 0; w < CUT_ATTN_NWARPS; ++w) sum += warpAcc[w][tid];
                partial[outBase + 2 + tid] = sum;
            }
            if (tid == 0u) {
                partial[outBase] = m[r];
                partial[outBase + 1] = l[r];
            }
            __syncthreads(); // warpAcc is reused for the next head
        }
    }
}

extern "C" __global__ void cut_main(const float* __restrict__ query,
                                    const cut_kv_t* __restrict__ kCache,
                                    const cut_kv_t* __restrict__ vCache,
                                    const uint* __restrict__ runtimeParams,
                                    float* __restrict__ partial,
                                    PushConstants pc) {
    __shared__ float sharedScores[MAX_GROUP][MAX_CHUNK];
    __shared__ float warpAcc[CUT_ATTN_NWARPS][MAX_HD];
    __shared__ float tileMax[MAX_GROUP], tileCorr[MAX_GROUP], tileSum[MAX_GROUP];
    // Vector loads need every lane's E elements to exist and the row starts
    // (multiples of alignedKvDim and headDim) to be E-aligned.
    if (pc.headDim == 256u && pc.alignedKvDim % 8u == 0u)
        split_body<8, true>(query, kCache, vCache, runtimeParams, partial, pc,
                            sharedScores, warpAcc, tileMax, tileCorr, tileSum);
    else if (pc.headDim == 128u && pc.alignedKvDim % 4u == 0u)
        split_body<4, true>(query, kCache, vCache, runtimeParams, partial, pc,
                            sharedScores, warpAcc, tileMax, tileCorr, tileSum);
    else if (pc.headDim == 64u && pc.alignedKvDim % 2u == 0u)
        split_body<2, true>(query, kCache, vCache, runtimeParams, partial, pc,
                            sharedScores, warpAcc, tileMax, tileCorr, tileSum);
    else
        split_body<8, false>(query, kCache, vCache, runtimeParams, partial, pc,
                             sharedScores, warpAcc, tileMax, tileCorr, tileSum);
}
