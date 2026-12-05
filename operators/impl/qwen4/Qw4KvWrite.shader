#include "ComputeOpsShared.h"

// Quantized qwen4exp KV-cache write (K roped); see Qw4KvWrite.cu. Reference
// version: one workgroup per (kv head, token, K/V); thread 32w quantizes
// block w sequentially.
#define QW4_KV_BITS %QW4_KV_BITS%

struct PushConstants {
    uint nKv;
    uint srcStride;
    uint kOff;
    uint vOff;
    uint ropeDims;
    float log2Base;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> src;
[[vk::binding(1, 0)]] StructuredBuffer<uint> pos;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> kq;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> ks;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> vq;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> vs;

groupshared float row[256];

void storeByte(bool isV, uint byteIdx, uint v) {
    uint w = byteIdx >> 2, sh = 8u * (byteIdx & 3u);
    if (isV) { InterlockedAnd(vq[w], ~(0xFFu << sh)); InterlockedOr(vq[w], (v & 0xFFu) << sh); }
    else     { InterlockedAnd(kq[w], ~(0xFFu << sh)); InterlockedOr(kq[w], (v & 0xFFu) << sh); }
}

void storeHalf(bool isV, uint halfIdx, float d) {
    uint w = halfIdx >> 1, sh = 16u * (halfIdx & 1u);
    uint v = f32tof16(d);
    if (isV) { InterlockedAnd(vs[w], ~(0xFFFFu << sh)); InterlockedOr(vs[w], v << sh); }
    else     { InterlockedAnd(ks[w], ~(0xFFFFu << sh)); InterlockedOr(ks[w], v << sh); }
}

[numthreads(256, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint h = Gid.x, t = Gid.y, i = GTid.x;
    bool isV = Gid.z != 0u;
    uint p = pos[t];
    uint base = t * pc.srcStride + (isV ? pc.vOff : pc.kOff) + h * 256u;
    float x = src[base + i];
    uint rh = pc.ropeDims / 2u;
    if (!isV && (i < rh || (i >= 128u && i < 128u + rh))) {
        uint j = i < rh ? i : i - 128u;
        float ang = float(p) * exp2(-(2.0 * float(j) / float(pc.ropeDims)) * pc.log2Base);
        float a = src[base + j], b = src[base + j + 128u];
        x = i < rh ? a * cos(ang) - b * sin(ang) : a * sin(ang) + b * cos(ang);
    }
    // Walsh-Hadamard rotation: 256 points for K, 64-point chunks for V.
    GroupMemoryBarrierWithGroupSync();
    row[i] = x;
    uint span = isV ? 64u : 256u;
    for (uint st = 1u; st < span; st <<= 1) {
        GroupMemoryBarrierWithGroupSync();
        float a = row[i], b = row[i ^ st];
        GroupMemoryBarrierWithGroupSync();
        row[i] = (i & st) != 0u ? b - a : a + b;
    }
    GroupMemoryBarrierWithGroupSync();
    row[i] *= isV ? 0.125 : 0.0625;
    GroupMemoryBarrierWithGroupSync();
    if ((i & 31u) != 0u) return;
    uint blk = i >> 5;
    uint rowIdx = p * pc.nKv + h;
#if QW4_KV_BITS == 8
    float amax = 0.0;
    for (uint k = 0; k < 32u; ++k) amax = max(amax, abs(row[i + k]));
    float d = amax / 127.0;
    float id = d > 0.0 ? 1.0 / d : 0.0;
    for (uint k2 = 0; k2 < 32u; ++k2) storeByte(isV, rowIdx * 256u + i + k2, uint(int(round(row[i + k2] * id))));
#else
    float vmax = 0.0;
    for (uint k = 0; k < 32u; ++k) if (abs(row[i + k]) > abs(vmax)) vmax = row[i + k];
    float d = vmax / -8.0;
    float id = d != 0.0 ? 1.0 / d : 0.0;
    for (uint k2 = 0; k2 < 16u; ++k2) {
        uint lo = uint(min(15, int(row[i + k2] * id + 8.5)));
        uint hi = uint(min(15, int(row[i + k2 + 16u] * id + 8.5)));
        storeByte(isV, rowIdx * 128u + blk * 16u + k2, lo | (hi << 4));
    }
#endif
    storeHalf(isV, rowIdx * 8u + blk, d);
}
