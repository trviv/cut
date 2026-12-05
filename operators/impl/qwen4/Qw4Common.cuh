// Shared helpers of the qwen4exp attention kernels (KV-cache formats, rope).
#pragma once

#ifndef QW4_KV_BITS
#define QW4_KV_BITS 4
#endif

// Quantized KV rows: blocks of 32 values, one fp16 scale each (ggml q8_0 /
// q4_0 numerics). Values: q8 = int8 per value; q4 = 16 bytes per block with
// byte j = q[j] | q[j + 16] << 4 and value = (q - 8) * d.
#define QW4_KV_BLOCK_BYTES (QW4_KV_BITS == 8 ? 32 : 16)

static __device__ __forceinline__ float qw4_inv_freq(uint i, uint ropeDims, float log2Base) {
    return exp2f(-(2.0f * (float)i / (float)ropeDims) * log2Base);
}
