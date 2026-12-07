// Native CUDA counterpart of Qw4Stage.shader — keep semantics in lockstep.
// dst[i] = src[srcOff16 + i] for n16 16-byte units, grid-stride with four loads in
// flight per thread: it streams pinned host memory (expert stacks that live
// off the GPU) into a VRAM staging buffer near the PCIe link rate, where the
// GEMMs reading the same memory directly get a fraction of it.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint n16;
    uint srcOff16;  // source offset (16-byte units)
};

extern "C" __global__ void __launch_bounds__(256) cut_main(const uint4* __restrict__ src,
                                    uint4* __restrict__ dst,
                                    PushConstants pc) {
    src += pc.srcOff16;
    const uint stride = gridDim.x * 256u;
    uint i = blockIdx.x * 256u + threadIdx.x;
    for (; i + 3u * stride < pc.n16; i += 4u * stride) {
        const uint4 a = src[i], b = src[i + stride], c = src[i + 2u * stride], d = src[i + 3u * stride];
        dst[i] = a;
        dst[i + stride] = b;
        dst[i + 2u * stride] = c;
        dst[i + 3u * stride] = d;
    }
    for (; i < pc.n16; i += stride) dst[i] = src[i];
}
