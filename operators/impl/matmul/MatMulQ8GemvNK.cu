// Native CUDA counterpart of MatMulQ8GemvNK.shader — same layout, push
// constants and [numthreads(32, 4)] geometry (block dims come from the
// shader's SPIR-V), different load width.
//
// Q8 GEMV over row-major [N, K] weights: one warp per output row, each lane
// reading 16 contiguous int8 (one uint4) per step, so a warp streams 512
// contiguous bytes of its row per iteration. A 16-byte chunk is half a Q8_0
// block, so chunk c uses scale c/2.
//
//   strideBN    = row stride of W in bytes (K; K % 32 == 0)
//   scaleStride = row stride of the scales in fp16 elements
#include "MatMulQ8Common.cuh"

#define WG_SIZE 32
#define WAVES_PER_WG 4

// 16-byte-aligned load types. The prelude's float4/uint4 are 4-byte-aligned
// structs (they shadow the builtins to add operator[]), so loading through them
// compiles to four 32-bit loads — measured 173 us vs ~60 us for this kernel at
// 4096x11008. These keep the 128-bit LDGs the layout is designed around.
struct __align__(16) cut_q8x16 { uint x, y, z, w; };
struct __align__(16) cut_f32x4 { float x, y, z, w; };

__device__ __forceinline__ float cut_dot16q(const cut_f32x4* __restrict__ a, cut_q8x16 q) {
    float b0, b1, b2, b3, s = 0.0f;
    cut_unpackB4(q.x, b0, b1, b2, b3);
    s += a[0].x * b0 + a[0].y * b1 + a[0].z * b2 + a[0].w * b3;
    cut_unpackB4(q.y, b0, b1, b2, b3);
    s += a[1].x * b0 + a[1].y * b1 + a[1].z * b2 + a[1].w * b3;
    cut_unpackB4(q.z, b0, b1, b2, b3);
    s += a[2].x * b0 + a[2].y * b1 + a[2].z * b2 + a[2].w * b3;
    cut_unpackB4(q.w, b0, b1, b2, b3);
    s += a[3].x * b0 + a[3].y * b1 + a[3].z * b2 + a[3].w * b3;
    return s;
}

extern "C" __global__ void cut_main(
    const CUT_VEC_DTYPE_INPUT1* __restrict__ dataA,
    const uint* __restrict__ packedB,
    const CUT_VEC_DTYPE_SCALES* __restrict__ scalesB,
    const CUT_VEC_DTYPE_OUTPUT* __restrict__ dataD,
    CUT_SCALAR_DTYPE_OUTPUT* __restrict__ dataC,
    PushConstants pc) {

    uint lane = threadIdx.x;
    uint n = blockIdx.x * WAVES_PER_WG + threadIdx.y;
    uint m = blockIdx.y;
    if (n >= pc.N || m >= pc.M) return;  // whole warp exits together

    const cut_q8x16* row = reinterpret_cast<const cut_q8x16*>(packedB) +
                           (size_t)n * (pc.strideBN >> 4);
    const half* srow = reinterpret_cast<const half*>(scalesB) +
                       (size_t)n * pc.scaleStride;
    const cut_f32x4* a4 = reinterpret_cast<const cut_f32x4*>(dataA) +
                          ((size_t)m * pc.strideA >> 2);

    uint chunks = pc.K >> 4;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint c = lane;
    for (; c + WG_SIZE < chunks; c += 2 * WG_SIZE) {
        cut_q8x16 q0 = row[c];
        cut_q8x16 q1 = row[c + WG_SIZE];
        acc0 = fmaf(__half2float(srow[c >> 1]), cut_dot16q(a4 + 4 * c, q0), acc0);
        acc1 = fmaf(__half2float(srow[(c + WG_SIZE) >> 1]),
                    cut_dot16q(a4 + 4 * (c + WG_SIZE), q1), acc1);
    }
    if (c < chunks) {
        acc0 = fmaf(__half2float(srow[c >> 1]), cut_dot16q(a4 + 4 * c, row[c]), acc0);
    }

    float acc = acc0 + acc1;
    #pragma unroll
    for (uint offset = 16u; offset >= 1u; offset >>= 1)
        acc += __shfl_xor_sync(0xffffffffu, acc, offset);

    if (lane == 0) cut_writeOutput(dataC, dataD, pc, m, n, acc);
}
