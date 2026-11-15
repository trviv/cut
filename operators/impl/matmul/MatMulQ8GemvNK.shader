#include "ComputeOpsShared.h"

%DTYPE_DEFINES_INPUT1%
%DTYPE_DEFINES_SCALES%
%DTYPE_DEFINES_OUTPUT%

// Q8 GEMV over ROW-MAJOR weights: C[M, N] = A[M, K] * dequant(W[N, K])^T
// (typically M=1).
//
// W is the GGUF-native Q8_0 layout: int8 values [N, K] (row n holds the K
// weights of output column n) and fp16 scales [N, K/32]. The [K, N] kernels
// (GemvKPar8 and friends) give every lane a different K row and read 4-8 bytes
// of it, so a wave-wide load touches 32 sectors for one sector's worth of
// useful bytes. Here a wave owns one output row and its lanes read CONSECUTIVE
// 4-byte words of it, so every load is one fully used 128-byte segment.
//
// Push-constant reinterpretation for this layout (set by MatMulOpNode):
//   strideBN    = row stride of W in BYTES (K, padded to a multiple of 4)
//   scaleStride = row stride of the scales in fp16 elements (K/32 padded to 4)
//
// Requirements: K % 32 == 0 (whole Q8_0 blocks).
// Grid X: ceil(N / WAVES_PER_WG) workgroups, Grid Y: M workgroups.

#include "MatMulQ8Common.shaderh"

#define WG_SIZE 32
#define WAVES_PER_WG 4

// Lane partials folded in shared memory rather than with wave intrinsics: on a
// wave64 device one hardware wave spans two of the GTid.y rows, so a
// WaveActiveSum would add two output columns together.
groupshared float partial[WAVES_PER_WG][WG_SIZE];

float dot4q(%VEC_DTYPE_INPUT1% a, uint packed) {
    int sp = int(packed);
    return float(a[0]) * float((sp << 24) >> 24) +
           float(a[1]) * float((sp << 16) >> 24) +
           float(a[2]) * float((sp <<  8) >> 24) +
           float(a[3]) * float(sp >> 24);
}

float scaleAt(uint si) {
    return float(scalesB[si >> 2][si & 3]);
}

[numthreads(WG_SIZE, WAVES_PER_WG, 1)]
void main(uint3 GTid : SV_GroupThreadID,
          uint3 Gid  : SV_GroupID) {
    uint lane = GTid.x;
    uint wy = GTid.y;
    uint n = Gid.x * WAVES_PER_WG + wy;
    uint m = Gid.y;

    // No early return: every thread must reach the barrier below.
    bool valid = (n < pc.N) && (m < pc.M);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (valid) {
        uint words = pc.K >> 2;                 // 4 int8 per word
        uint rowBase = n * (pc.strideBN >> 2);  // in words
        uint scaleRow = n * pc.scaleStride;
        uint aBase = (m * pc.strideA) >> 2;     // in vec4s

        // Word u covers K elements 4u..4u+3, i.e. Q8 block u/8. Four words per
        // lane per trip keeps four independent loads in flight.
        uint u = lane;
        for (; u + 3 * WG_SIZE < words; u += 4 * WG_SIZE) {
            uint p0 = packedB[rowBase + u];
            uint p1 = packedB[rowBase + u + WG_SIZE];
            uint p2 = packedB[rowBase + u + 2 * WG_SIZE];
            uint p3 = packedB[rowBase + u + 3 * WG_SIZE];
            acc0 = mad(scaleAt(scaleRow + (u >> 3)), dot4q(dataA[aBase + u], p0), acc0);
            acc1 = mad(scaleAt(scaleRow + ((u + WG_SIZE) >> 3)),
                       dot4q(dataA[aBase + u + WG_SIZE], p1), acc1);
            acc0 = mad(scaleAt(scaleRow + ((u + 2 * WG_SIZE) >> 3)),
                       dot4q(dataA[aBase + u + 2 * WG_SIZE], p2), acc0);
            acc1 = mad(scaleAt(scaleRow + ((u + 3 * WG_SIZE) >> 3)),
                       dot4q(dataA[aBase + u + 3 * WG_SIZE], p3), acc1);
        }
        for (; u < words; u += WG_SIZE) {
            uint p = packedB[rowBase + u];
            acc0 = mad(scaleAt(scaleRow + (u >> 3)), dot4q(dataA[aBase + u], p), acc0);
        }
    }

    partial[wy][lane] = acc0 + acc1;
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0 && valid) {
        float sum = 0.0f;
        [unroll] for (uint x = 0; x < WG_SIZE; ++x) sum += partial[wy][x];
        writeOutput(m, n, sum);
    }
}
