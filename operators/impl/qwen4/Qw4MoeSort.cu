// Native CUDA counterpart of Qw4MoeSort.shader — keep semantics in lockstep.
//
// Groups the n = T * slots routed (token, slot) entries by expert for the
// grouped MoE GEMMs. One block of 1024 threads. Output plan (UInt32):
//   [0] nTiles   [1] rows used (expert segments padded to multiples of 8)
//   [16 + 3i .. ] tile i: (first row, end row, expert); a tile spans at most
//                 MT rows of one expert's segment
//   [rowOfOff + e]  sorted row of entry e
//   [srcOff + r]    token of sorted row r (0xFFFFFFFF for padding rows)
// Rows within an expert are in atomic order (each row is computed on its own,
// so the order does not change any value).
#include "ComputeOpsShared.h"

struct PushConstants {
    uint n;         // entries
    uint slots;     // entries per token
    uint nExp;      // experts (<= 1024)
    uint MT;        // rows per tile
    uint rowOfOff;
    uint srcOff;
    uint rowsCap;   // rows reserved for srcRow
};

extern "C" __global__ void __launch_bounds__(1024) cut_main(const unsigned int* __restrict__ ids,
                                    unsigned int* __restrict__ plan,
                                    PushConstants pc) {
    __shared__ unsigned int cnt[1024];
    __shared__ unsigned int off[1024];
    __shared__ unsigned int toff[1024];
    __shared__ unsigned int scanA[1024];
    __shared__ unsigned int scanB[1024];
    const uint tid = threadIdx.x;
    cnt[tid] = 0u;
    __syncthreads();
    for (uint e = tid; e < pc.n; e += 1024u) atomicAdd(&cnt[ids[e]], 1u);
    __syncthreads();
    const uint c = tid < pc.nExp ? cnt[tid] : 0u;
    const uint padded = (c + 7u) & ~7u;
    const uint ntiles = (c + pc.MT - 1u) / pc.MT;
    // Inclusive Hillis-Steele scans of padded rows and tile counts.
    scanA[tid] = padded;
    scanB[tid] = ntiles;
    __syncthreads();
    for (uint d = 1u; d < 1024u; d <<= 1) {
        const uint a = tid >= d ? scanA[tid - d] : 0u;
        const uint b = tid >= d ? scanB[tid - d] : 0u;
        __syncthreads();
        scanA[tid] += a;
        scanB[tid] += b;
        __syncthreads();
    }
    off[tid] = scanA[tid] - padded;
    toff[tid] = scanB[tid] - ntiles;
    if (tid == 1023u) {
        plan[0] = scanB[1023];
        plan[1] = scanA[1023];
    }
    if (tid < pc.nExp) {
        for (uint k = 0; k < ntiles; ++k) {
            const uint i = toff[tid] + k;
            const uint first = off[tid] + k * pc.MT;
            plan[16u + 3u * i] = first;
            plan[16u + 3u * i + 1u] = min(first + pc.MT, off[tid] + c);
            plan[16u + 3u * i + 2u] = tid;
        }
    }
    const uint used = scanA[1023];
    __syncthreads();
    for (uint r = tid; r < pc.rowsCap; r += 1024u) plan[pc.srcOff + r] = 0xFFFFFFFFu;
    cnt[tid] = 0u;
    __syncthreads();
    (void)used;
    for (uint e = tid; e < pc.n; e += 1024u) {
        const uint x = ids[e];
        const uint pos = off[x] + atomicAdd(&cnt[x], 1u);
        plan[pc.rowOfOff + e] = pos;
        plan[pc.srcOff + pos] = e / pc.slots;
    }
}
