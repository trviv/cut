#include "ComputeOpsShared.h"

%DTYPE_DEFINES_INPUT%

// Keys the native CUDA tensor-core prefill attention (BatchedFlashAttention.cu),
// which is what runs; the op selects it only on CUDA devices with
// DeviceCaps::int8Mma (sm_80+). This version is functionally equivalent but
// slow: one thread per query row with an online softmax.
//
// Same bindings, push constants and output as BatchedAttentionReadCache.
// Dispatch: (nKvHeads, ceil(batchSize / (16 * 4 / nRep)), 1) workgroups of
// 128 threads; row r of a workgroup is query head kvH * nRep + (r / 16) % nRep
// of token tile0 + (r / 16 / nRep) * 16 + r % 16.
struct PushConstants {
    uint batchSize;
    uint nHeads;
    uint nKvHeads;
    uint headDim;
    uint alignedKvDim;
    uint nRep;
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

float ropeQ(uint base, uint d, uint tableBase) {
    uint idx = d % pc.headDim;
    if (idx < pc.halfDim) {
        return qIn[base + d] * cosTable[tableBase + idx]
             - qIn[base + d + pc.halfDim] * sinTable[tableBase + idx];
    }
    uint p = idx - pc.halfDim;
    return qIn[base + d - pc.halfDim] * sinTable[tableBase + p]
         + qIn[base + d] * cosTable[tableBase + p];
}

[numthreads(128, 1, 1)]
void main(uint3 GTid : SV_GroupThreadID, uint3 Gid : SV_GroupID) {
    uint r = GTid.x;
    if (r >= 64u) return;
    uint w = r / 16u;
    uint h = Gid.x * pc.nRep + (w % pc.nRep);
    uint tok = Gid.y * (16u * (4u / pc.nRep)) + (w / pc.nRep) * 16u + (r % 16u);
    if (tok >= pc.batchSize) return;

    uint pos = positions[tok];
    uint qBase = tok * pc.qStride + pc.qOffset;
    uint tableBase = pos * pc.halfDim;
    uint kvOff = Gid.x * pc.headDim;

    float acc[256];
    for (uint d = 0; d < pc.headDim; ++d) acc[d] = 0.0;
    float m = -1e30;
    float l = 0.0;
    for (uint kv = 0; kv <= pos; ++kv) {
        float s = 0.0;
        for (uint d = 0; d < pc.headDim; ++d) {
            s += ropeQ(qBase, h * pc.headDim + d, tableBase)
               * float(kCache[kv * pc.alignedKvDim + kvOff + d]);
        }
        s *= pc.scale;
        float nm = max(m, s);
        float c = exp(m - nm);
        float p = exp(s - nm);
        l = l * c + p;
        for (uint d = 0; d < pc.headDim; ++d) {
            acc[d] = acc[d] * c + p * float(vCache[kv * pc.alignedKvDim + kvOff + d]);
        }
        m = nm;
    }
    uint outStride = pc.nHeads * pc.headDim;
    for (uint d = 0; d < pc.headDim; ++d) {
        dataOut[tok * outStride + h * pc.headDim + d] = acc[d] / l;
    }
}
