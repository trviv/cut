#include "ComputeOpsShared.h"

// In-place output gate: data[r][c] *= sigmoid(gate[r * gateStride +
// gateOffset + c]) for c < width. Used by gated attention (Qwen3.5 /
// Qwen3-Next), where the gate is a slice of the fused Q projection output.

struct PushConstants {
    uint width;
    uint dataStride;
    uint gateStride;
    uint gateOffset;
};
[[vk::push_constant]] PushConstants pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> gate;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> data;

[numthreads(256, 1, 1)]
void main(uint3 DTid : SV_DispatchThreadID) {
    uint c = DTid.x;
    uint r = DTid.y;
    if (c >= pc.width) return;
    float g = gate[r * pc.gateStride + pc.gateOffset + c];
    uint idx = r * pc.dataStride + c;
    data[idx] = data[idx] / (1.0 + exp(-g));
}
