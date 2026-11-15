// Native CUDA counterpart of MatMulQ8CoopMatTiled.comp: int8 weights dequantized
// to fp16 in shared memory, then 16x16x16 fp16 tensor-core MMA (fp32 accumulate).
// 128-thread (4-warp) workgroup, 2x2 grid of 16x16 tiles = 32x32 output tile.
// Tensor-core MMA via inline-PTX helpers (mma.h is unusable under NVRTC).
#include "MatMulCoopMatCommon.cuh"

#ifndef Q8_NK
#define Q8_NK 0   // 1 = row-major [N, K] weights; see MatMulQ8CoopMatTiled.comp
#endif

#if Q8_NK
// Explicitly aligned load types: the prelude's float4 is a 4-byte-aligned
// struct, which compiles to scalar loads (see MatMulQ8GemvNK.cu).
struct __align__(16) cut_nk_f32x4 { float x, y, z, w; };
struct __align__(8) cut_nk_u32x2 { unsigned int x, y; };

// B fragment from a column-major 16x16 tile (B[k][n] = s[n * ldm + k]): the two
// K-adjacent fp16 of each b32 are contiguous, so each is one aligned 32-bit
// read (ldm and the base offset are even). Same fragment as cutLoadB16.
__device__ __forceinline__ void cutLoadB16ColMajor(FragB16 &b, const half *s, int ldm, int lane) {
    int gid = lane >> 2;
    int t = (lane & 3) * 2;
    b.lo[0] = *reinterpret_cast<const unsigned int *>(s + (gid    ) * ldm + t);
    b.lo[1] = *reinterpret_cast<const unsigned int *>(s + (gid    ) * ldm + t + 8);
    b.hi[0] = *reinterpret_cast<const unsigned int *>(s + (gid + 8) * ldm + t);
    b.hi[1] = *reinterpret_cast<const unsigned int *>(s + (gid + 8) * ldm + t + 8);
}
#endif

extern "C" __global__ void cut_main(const float* __restrict__ dataA,
                                    const unsigned int* __restrict__ packedB,
                                    const half* __restrict__ scalesB,
                                    const float* __restrict__ dataD,
                                    float* __restrict__ dataC,
                                    Q8CoopMatPush pc) {
#if Q8_NK
    // Padded 40-element rows (bank-conflict-free fragment loads); B stored
    // N-major and read column-major. See the .comp.
    __shared__ __align__(16) half tileA_sh[32 * 40];   // 32 rows x 32 K (+pad)
    __shared__ __align__(16) half tileB_sh[32 * 40];   // 32 cols x 32 K (+pad)
#else
    __shared__ __align__(16) half tileA_sh[32 * 16];   // 32 rows x 16 K
    __shared__ half tileB_sh[16 * 32];                 // 16 K x 32 cols
#endif
    __shared__ float tileC_sh[32 * 32];                // 32 x 32 output

    uint tid = threadIdx.x;      // 0..127
    uint sgId = tid >> 5;        // warp id 0..3
    int lane = (int)(tid & 31u);

    uint subTileRow = sgId / 2u;   // 0 or 1
    uint subTileCol = sgId % 2u;   // 0 or 1

    uint tileRowStart = blockIdx.y * 32u;
    uint tileColStart = blockIdx.x * 32u;

    uint tileRow = tileRowStart + subTileRow * 16u;
    uint tileCol = tileColStart + subTileCol * 16u;

    bool validTile = (tileRow < pc.M && tileCol < pc.N);

    Acc16 acc;
    zeroAcc16(acc);

#if Q8_NK
    // Row-major [N, K] weights: 32 K per stage, so each weight row yields one
    // whole 32-byte sector (one Q8_0 block, one scale). See the .comp.
    for (uint k = 0; k < pc.K; k += 32u) {
        // 16-byte A loads (strideA and k are multiples of 4): 2 per thread.
        for (uint i = tid; i < 256u; i += 128u) {
            uint row = i >> 3;
            uint col = (i & 7u) << 2;
            uint gRow = tileRowStart + row;
            cut_nk_f32x4 v = {0.0f, 0.0f, 0.0f, 0.0f};
            if (gRow < pc.M)
                v = *reinterpret_cast<const cut_nk_f32x4*>(dataA + gRow * pc.strideA + k + col);
            half* dst = tileA_sh + row * 40u + col;
            dst[0] = (half)v.x; dst[1] = (half)v.y; dst[2] = (half)v.z; dst[3] = (half)v.w;
        }
        {
            uint nB = tid >> 2;
            uint kq = (tid & 3u) << 3;
            uint gN = tileColStart + nB;
            uint w0 = (gN * pc.strideBN + k + kq) >> 2;   // even: 8-byte aligned
            cut_nk_u32x2 pw = *reinterpret_cast<const cut_nk_u32x2*>(packedB + w0);
            int p0 = (int)pw.x;
            int p1 = (int)pw.y;
            half s = scalesB[gN * pc.scaleStride + (k >> 5)];
            tileB_sh[nB * 40u + kq + 0] = (half)((float)((p0 << 24) >> 24)) * s;
            tileB_sh[nB * 40u + kq + 1] = (half)((float)((p0 << 16) >> 24)) * s;
            tileB_sh[nB * 40u + kq + 2] = (half)((float)((p0 <<  8) >> 24)) * s;
            tileB_sh[nB * 40u + kq + 3] = (half)((float)(p0 >> 24)) * s;
            tileB_sh[nB * 40u + kq + 4] = (half)((float)((p1 << 24) >> 24)) * s;
            tileB_sh[nB * 40u + kq + 5] = (half)((float)((p1 << 16) >> 24)) * s;
            tileB_sh[nB * 40u + kq + 6] = (half)((float)((p1 <<  8) >> 24)) * s;
            tileB_sh[nB * 40u + kq + 7] = (half)((float)(p1 >> 24)) * s;
        }
        __syncthreads();
        if (validTile) {
            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 16u) {
                FragA16 matA;
                cutLoadA16(matA, tileA_sh + subTileRow * 16u * 40u + kk, 40, lane);
                FragB16 matB;
                cutLoadB16ColMajor(matB, tileB_sh + subTileCol * 16u * 40u + kk, 40, lane);
                cutMma16(acc, matA, matB);
            }
        }
        __syncthreads();
    }
#else
    for (uint k = 0; k < pc.K; k += 16u) {
        // Load A tile (32x16): float32 -> fp16. 512 elements, 128 threads -> 4 each.
        for (uint i = tid; i < 512u; i += 128u) {
            uint row = i >> 4;   // 0..31
            uint col = i & 15u;  // 0..15
            uint gRow = tileRowStart + row;
            float val = (gRow < pc.M) ? dataA[gRow * pc.strideA + k + col] : 0.0f;
            tileA_sh[i] = (half)val;
        }

        // Load B tile (16x32): packed int8 -> dequant -> fp16. 128 threads each
        // load one uint32 (4 int8) + 4 scales -> 4 fp16.
        {
            uint kRow = tid >> 3;      // 0..15
            uint nGroup = tid & 7u;    // 0..7
            uint nCol = nGroup << 2;   // 0,4,...,28

            uint gK = k + kRow;
            uint gN = tileColStart + nCol;

            uint byteIdx = gK * pc.strideBN + gN;
            unsigned int packed = packedB[byteIdx >> 2];

            int sp = (int)packed;
            int b0 = (sp << 24) >> 24;
            int b1 = (sp << 16) >> 24;
            int b2 = (sp <<  8) >> 24;
            int b3 = sp >> 24;

            uint scaleBase = (gK >> 5) * pc.scaleStride + gN;
            half s0 = scalesB[scaleBase];
            half s1 = scalesB[scaleBase + 1u];
            half s2 = scalesB[scaleBase + 2u];
            half s3 = scalesB[scaleBase + 3u];

            uint bBase = kRow * 32u + nCol;
            tileB_sh[bBase + 0] = (half)((float)b0) * s0;
            tileB_sh[bBase + 1] = (half)((float)b1) * s1;
            tileB_sh[bBase + 2] = (half)((float)b2) * s2;
            tileB_sh[bBase + 3] = (half)((float)b3) * s3;
        }

        __syncthreads();

        if (validTile) {
            FragA16 matA;
            cutLoadA16(matA, tileA_sh + subTileRow * 16u * 16u, 16, lane);
            FragB16 matB;
            cutLoadB16(matB, tileB_sh + subTileCol * 16u, 32, lane);
            cutMma16(acc, matA, matB);
        }

        __syncthreads();
    }
#endif

    // Store 16x16 accumulator into the 32x32 shared output tile.
    if (validTile) {
        uint cOffset = subTileRow * 16u * 32u + subTileCol * 16u;
        cutStoreC16(tileC_sh + cOffset, 32, acc, lane);
    }

    __syncthreads();

    // Copy valid results from shared memory to global output (handles non-aligned M/N),
    // applying the fused unary/binary epilogue so fusion does not force a
    // fallback off this tensor-core variant.
    for (uint i = tid; i < 32u * 32u; i += 128u) {
        uint row = i / 32u;
        uint col = i % 32u;
        uint gRow = tileRowStart + row;
        uint gCol = tileColStart + col;
        if (gRow < pc.M && gCol < pc.N) {
            uint idx = gRow * pc.strideC + gCol;
            float d = (COOPMAT_FUSION_TYPE == 2u) ? dataD[idx] : 0.0f;
            dataC[idx] = cutApplyFusion(tileC_sh[i], d);
        }
    }
}
