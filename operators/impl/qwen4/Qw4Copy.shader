#include "ComputeOpsShared.h"

// Float copy with an optional run-time row offset; see Qw4Copy.cu.

struct PushConstants {
    uint n;
    uint srcOff;
    uint dstOff;
    uint rowStride;
    uint useSel;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> src;
[[vk::binding(1, 0)]] StructuredBuffer<uint> sel;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> dst;

[numthreads(256, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID) {
    uint i = DTid.x;
    if (i >= pc.n) return;
    uint r = pc.useSel != 0u ? sel[0] : 0u;
    dst[pc.dstOff + i] = src[pc.srcOff + r * pc.rowStride + i];
}
