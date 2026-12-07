#include "ComputeOpsShared.h"

// QSA prefill attention over the q4 KV cache; see Qw4SparseAttnMma.cu.
// Reference version: 128 threads, two dims each, walk the keys serially.
#define QW4_KV_BITS 4

struct PushConstants {
    uint T;
    uint nKv;
    uint qStride;
    uint outStride;
    uint K;
    uint nSplit;
    uint ropeDims;
    float log2Base;
    float scale;
    uint selRowOff;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> qsrc;
[[vk::binding(1, 0)]] StructuredBuffer<uint> pos;
[[vk::binding(2, 0)]] StructuredBuffer<uint> kq;
[[vk::binding(3, 0)]] StructuredBuffer<uint> ks;
[[vk::binding(4, 0)]] StructuredBuffer<uint> vq;
[[vk::binding(5, 0)]] StructuredBuffer<uint> vs;
[[vk::binding(6, 0)]] StructuredBuffer<uint> sel;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> outB;

float deq(StructuredBuffer<uint> qb, StructuredBuffer<uint> sb, uint rowI, uint d) {
    uint si = rowI * 8u + d / 32u;
    float s = f16tof32((sb[si >> 1] >> (16u * (si & 1u))) & 0xFFFFu);
#if QW4_KV_BITS == 8
    uint bi = rowI * 256u + d;
    return float(int(qb[bi >> 2] << (24u - 8u * (bi & 3u))) >> 24) * s;
#else
    uint j = d & 31u;
    uint bi = rowI * 128u + (d / 32u) * 16u + (j & 15u);
    uint byteV = (qb[bi >> 2] >> (8u * (bi & 3u))) & 0xFFu;
    uint nib = j < 16u ? (byteV & 15u) : (byteV >> 4);
    return (float(nib) - 8.0) * s;
#endif
}

float qrope(uint t, uint h, uint d, uint p) {
    uint base = t * pc.qStride + h * 256u;
    uint rh = pc.ropeDims / 2u;
    uint j = d < 128u ? d : d - 128u;
    if (j >= rh) return qsrc[base + d];
    float ang = float(p) * exp2(-(2.0 * float(j) / float(pc.ropeDims)) * pc.log2Base);
    float a = qsrc[base + j], b = qsrc[base + j + 128u];
    return d < 128u ? a * cos(ang) - b * sin(ang) : a * sin(ang) + b * cos(ang);
}

// Element d of the Walsh-Hadamard-rotated (256-point) roped query.
float qval(uint t, uint h, uint d, uint p) {
    float s = 0.0;
    for (uint e = 0; e < 256u; ++e)
        s += ((countbits(d & e) & 1u) != 0u ? -1.0 : 1.0) * qrope(t, h, e, p);
    return s * 0.0625;
}

[numthreads(128, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint g = Gid.x, t = Gid.y;
    uint p = pos[t];
    uint nv = (p + 1u) / 4u;
    bool dense = nv <= pc.K;
    uint nsel = dense ? nv : pc.K;
    uint tailStart = 4u * nv;
    uint nKeys = 4u * nsel + (p + 1u - tailStart);
    for (uint hh = 0; hh < 8u; ++hh) {
        uint h = g * 8u + hh;
      for (uint dd = 0; dd < 2u; ++dd) {
        uint d = GTid.x + 128u * dd;
        float m = -3.0e38, l = 0.0, acc = 0.0;
        for (uint s = 0; s < nKeys; ++s) {
            uint kp = s < 4u * nsel ? 4u * (dense ? s / 4u : sel[(pc.selRowOff + t) * pc.K + s / 4u]) + (s & 3u)
                                    : tailStart + (s - 4u * nsel);
            uint rowI = kp * pc.nKv + g;
            float sc = 0.0;
            for (uint e = 0; e < 256u; ++e) sc += qval(t, h, e, p) * deq(kq, ks, rowI, e);
            sc *= pc.scale;
            float mn = max(m, sc);
            float corr = exp(m - mn);
            float pj = exp(sc - mn);
            l = l * corr + pj;
            // Un-rotate V's 64-point chunk on the fly (linear in V).
            float vr = 0.0;
            for (uint e2 = 0; e2 < 64u; ++e2)
                vr += ((countbits((d & 63u) & e2) & 1u) != 0u ? -1.0 : 1.0) * deq(vq, vs, rowI, (d & ~63u) + e2);
            acc = acc * corr + pj * vr * 0.125;
            m = mn;
        }
        outB[t * pc.outStride + h * 256u + d] = l > 0.0 ? acc / l : 0.0;
      }
    }
}
