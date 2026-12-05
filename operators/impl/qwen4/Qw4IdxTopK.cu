// Native CUDA counterpart of Qw4IdxTopK.shader — keep semantics in lockstep.
//
// QSA block selection (qwen4exp): for query t = rowOff + r with nv =
// (pos[t] + 1) / 4 visible blocks, sel row t lists min(nv, K) block ids in
// ascending order: all of them when nv <= K, else the K best scores of
// S[r][0, nv) (ties to the lower id). Scores are >= 0, so their fp32 bit
// patterns order like the values; a three-level radix select (12 + 12 + 8
// bits) finds the K-th largest, then the ids are collected and sorted.
// One 512-thread block per query.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint rows;
    uint rowOff;
    uint ldS;
    uint K;      // <= 512
};

#define TK_T 512u

static __device__ __forceinline__ uint tk_key(float s) {
    return __float_as_uint(s) & 0x7FFFFFFFu;  // drop the sign of -0
}

// Smallest bin (scanning from the top) at which the running count from the
// top reaches `need`; returns the bin and the count strictly above it.
static __device__ void tk_find(uint* hist, uint nbins, uint need, uint* outBin,
                               uint* outAbove, uint* scan) {
    // Per-thread chunk sums from the top.
    const uint tid = threadIdx.x;
    const uint per = nbins / TK_T;
    uint s = 0u;
    for (uint k = 0; k < per; ++k) s += hist[nbins - 1u - (tid * per + k)];
    scan[tid] = s;
    __syncthreads();
    for (uint d = 1u; d < TK_T; d <<= 1) {
        const uint v = tid >= d ? scan[tid - d] : 0u;
        __syncthreads();
        scan[tid] += v;
        __syncthreads();
    }
    const uint before = scan[tid] - s;  // count above this thread's chunk
    if (before < need && scan[tid] >= need) {
        uint acc = before;
        for (uint k = 0; k < per; ++k) {
            const uint bin = nbins - 1u - (tid * per + k);
            if (acc + hist[bin] >= need) { *outBin = bin; *outAbove = acc; break; }
            acc += hist[bin];
        }
    }
    __syncthreads();
}

extern "C" __global__ void __launch_bounds__(512) cut_main(const float* __restrict__ S,
                                    const unsigned int* __restrict__ pos,
                                    unsigned int* __restrict__ sel,
                                    PushConstants pc) {
    __shared__ uint hist[4096];
    __shared__ uint scan[TK_T];
    __shared__ uint ids[512];
    __shared__ uint sBin, sAbove, sCount, sEq;
    const uint r = blockIdx.x, tid = threadIdx.x;
    const uint nv = (pos[pc.rowOff + r] + 1u) / 4u;
    unsigned int* out = sel + (size_t)(pc.rowOff + r) * pc.K;
    if (nv <= pc.K) {
        for (uint i = tid; i < nv; i += TK_T) out[i] = i;
        return;
    }
    const float* row = S + (size_t)r * pc.ldS;
    uint prefix = 0u, need = pc.K, above = 0u;
    // Levels: bits [31:20], [19:8], [7:0].
    const uint shifts[3] = {20u, 8u, 0u};
    const uint widths[3] = {12u, 12u, 8u};
    for (uint lv = 0; lv < 3u; ++lv) {
        const uint nb = 1u << widths[lv];
        for (uint i = tid; i < 4096u; i += TK_T) hist[i] = 0u;
        __syncthreads();
        const uint hiShift = shifts[lv] + widths[lv];
        for (uint i = tid; i < nv; i += TK_T) {
            const uint k = tk_key(row[i]);
            if (lv == 0u || (k >> hiShift) == prefix)
                atomicAdd(&hist[(k >> shifts[lv]) & (nb - 1u)], 1u);
        }
        __syncthreads();
        tk_find(hist, nb < TK_T ? TK_T : nb, need, &sBin, &sAbove, scan);
        // (8-bit level: bins >= 256 are zero, so scanning 512 bins is fine.)
        prefix = (prefix << widths[lv]) | sBin;
        above += sAbove;
        need -= sAbove;
        __syncthreads();
    }
    const uint thr = prefix;  // the K-th largest key; `need` of the ties enter
    if (tid == 0u) { sCount = 0u; sEq = 0u; }
    __syncthreads();
    for (uint i = tid; i < nv; i += TK_T) {
        if (tk_key(row[i]) > thr) ids[atomicAdd(&sCount, 1u)] = i;
    }
    __syncthreads();
    // Ties at the threshold, lowest ids first: chunk by chunk in index order.
    for (uint base = 0; base < nv && sEq < need; base += TK_T) {
        const uint i = base + tid;
        const bool eq = i < nv && tk_key(row[i]) == thr;
        scan[tid] = eq ? 1u : 0u;
        __syncthreads();
        for (uint d = 1u; d < TK_T; d <<= 1) {
            const uint v = tid >= d ? scan[tid - d] : 0u;
            __syncthreads();
            scan[tid] += v;
            __syncthreads();
        }
        if (eq && sEq + scan[tid] <= need) ids[above + sEq + scan[tid] - 1u] = i;
        __syncthreads();
        if (tid == TK_T - 1u) sEq += scan[TK_T - 1u];
        __syncthreads();
    }
    // Bitonic sort of the K (<= 512) ids, padded with ~0.
    for (uint i = tid; i < 512u; i += TK_T)
        if (i >= pc.K) ids[i] = 0xFFFFFFFFu;
    __syncthreads();
    for (uint k = 2u; k <= 512u; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            const uint i = tid, l = i ^ j;
            if (l > i) {
                const bool up = (i & k) == 0u;
                const uint a = ids[i], b = ids[l];
                if ((a > b) == up) { ids[i] = b; ids[l] = a; }
            }
            __syncthreads();
        }
    }
    for (uint i = tid; i < pc.K; i += TK_T) out[i] = ids[i];
}
