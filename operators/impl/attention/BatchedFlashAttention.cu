// Native CUDA tensor-core prefill attention over a Float16 K/V cache — the
// fast path of BatchedAttentionReadCache (same bindings, push constants,
// semantics and output). Its .shader counterpart only keys it.
//
// One 128-thread block per (kv head, token tile). Warp w owns 16 query rows:
// query head kvH * nRep + (w % nRep) of tokens tile0 + (w / nRep) * 16 + [0,16),
// so the nRep query heads of a GQA group share every K/V tile the block stages
// in shared memory. QK^T and PV are mma.sync m16n8k16 (f16 in, f32
// accumulate); the softmax is the online (flash) form in base 2 with the
// 1/sqrt(d) scale folded into Q. Q gets RoPE inline; the cache already holds
// RoPE'd K (BatchedKVCacheWrite). Causal: token at position p sees keys 0..p.
// Requires sm_80+, headDim in {64, 128, 256}, nRep in {1, 2, 4},
// alignedKvDim % 8 == 0 (checked by the op).
#include "ComputeOpsShared.h"
#include "AttentionCommon.cuh"

#define FA_MAXD 256
#define FA_BC 16      // keys per K/V tile
#define FA_WARPS 4
#define FA_NEG_INF __int_as_float(0xff800000u)

struct PushConstants {
    uint batchSize;
    uint nHeads;
    uint nKvHeads;
    uint headDim;
    uint alignedKvDim;
    uint nRep;           // nHeads / nKvHeads (GQA)
    float scale;
    uint halfDim;
    uint qStride;
    uint qOffset;
};

static __device__ __forceinline__ unsigned int fa_smem(const void* p) {
    unsigned int a;
    asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }"
                 : "=r"(a) : "l"(p));
    return a;
}

static __device__ __forceinline__ void fa_cp16(void* smem, const void* gmem, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(fa_smem(smem)), "l"(gmem), "r"(valid ? 16 : 0));
}

static __device__ __forceinline__ void fa_ldsm4(unsigned int r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(fa_smem(p)));
}

static __device__ __forceinline__ void fa_ldsm4t(unsigned int r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(fa_smem(p)));
}

static __device__ __forceinline__ void fa_mma(float c[4], const unsigned int a[4],
                                              unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ unsigned int fa_pack(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned int*>(&h);
}

// Shared tiles are rows of D halfs in 16-byte chunks; chunk c of row r lives
// at chunk c ^ (r & 7), so the 8 rows an ldmatrix phase reads at one logical
// chunk hit 8 different bank groups.
template <int D>
static __device__ __forceinline__ half* fa_at(half* base, uint row, uint chunk) {
    return base + row * D + ((chunk ^ (row & 7u)) << 3);
}

template <int D>
static __device__ __forceinline__ void fa_body(
    const float* __restrict__ qIn, const half* __restrict__ kCache,
    const half* __restrict__ vCache, const uint* __restrict__ positions,
    const float* __restrict__ cosTable, const float* __restrict__ sinTable,
    float* __restrict__ dataOut, const PushConstants& pc,
    half* Qs, half* Ks, half* Vs) {
    constexpr uint NCH = D / 8;     // 16-byte chunks per row
    constexpr uint NT = D / 8;      // n-tiles of 8 output columns
    const uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint g = lane >> 2, t4 = lane & 3u;
    const uint kvH = blockIdx.x;
    const uint tokPerBlock = 16u * (FA_WARPS / pc.nRep);
    const uint tileBase = blockIdx.y * tokPerBlock;
    if (tileBase >= pc.batchSize) return;  // uniform across the block
    const uint lastTok = min(tileBase + tokPerBlock, pc.batchSize) - 1u;
    const uint blockMaxPos = positions[lastTok];

    const uint h = kvH * pc.nRep + (warp % pc.nRep);
    const uint t0 = tileBase + (warp / pc.nRep) * 16u;
    const bool warpActive = t0 < pc.batchSize;
    const uint warpLast = min(t0 + 15u, pc.batchSize - 1u);
    const uint warpMinPos = positions[min(t0, pc.batchSize - 1u)];
    const uint warpMaxPos = positions[warpLast];
    // Rows g and g + 8 of this warp: their positions bound the causal mask.
    const uint posA = positions[min(t0 + g, pc.batchSize - 1u)];
    const uint posB = positions[min(t0 + g + 8u, pc.batchSize - 1u)];

    // --- Q: RoPE, fold in scale * log2(e), convert to f16 -------------------
    half* Qw = Qs + warp * 16u * D;
    const float qScale = pc.scale * 1.4426950408889634f;
    for (uint i = lane; i < 16u * D; i += 32u) {
        const uint r = i / D, d = i % D;
        const uint tok = min(t0 + r, pc.batchSize - 1u);
        const uint pos = positions[tok];
        const float v = cut_rope_half_split(qIn, tok * pc.qStride + pc.qOffset,
                                            h * D + d, cosTable, sinTable,
                                            pos * pc.halfDim, D, pc.halfDim);
        fa_at<D>(Qw, r, d >> 3)[d & 7u] = __float2half(v * qScale);
    }

    float o[NT][4];
    #pragma unroll
    for (uint j = 0; j < NT; ++j)
        o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float mA = FA_NEG_INF, mB = FA_NEG_INF, lA = 0.0f, lB = 0.0f;

    const uint kvEnd = blockMaxPos + 1u;
    for (uint kv0 = 0; kv0 < kvEnd; kv0 += FA_BC) {
        // --- stage K and V rows kv0 .. kv0+15 (zero past the last needed) ---
        __syncthreads();  // previous tile fully consumed (and Q stored, 1st time)
        for (uint i = tid; i < FA_BC * NCH; i += FA_WARPS * 32u) {
            const uint r = i / NCH, c = i % NCH;
            const uint kv = kv0 + r;
            const bool valid = kv <= blockMaxPos;
            const size_t src = (size_t)(valid ? kv : 0u) * pc.alignedKvDim + kvH * D + c * 8u;
            fa_cp16(fa_at<D>(Ks, r, c), kCache + src, valid);
            fa_cp16(fa_at<D>(Vs, r, c), vCache + src, valid);
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        if (!warpActive || kv0 > warpMaxPos) continue;  // warp-uniform

        // --- S = Q K^T: 16 rows x 16 keys --------------------------------
        float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (uint kk = 0; kk < D / 16; ++kk) {
            unsigned int a[4], b[4];
            fa_ldsm4(a, fa_at<D>(Qw, lane & 15u, 2u * kk + (lane >> 4)));
            fa_ldsm4(b, fa_at<D>(Ks, (lane & 7u) + ((lane >> 4) << 3),
                                 2u * kk + ((lane >> 3) & 1u)));
            fa_mma(s[0], a, b[0], b[1]);
            fa_mma(s[1], a, b[2], b[3]);
        }

        // --- causal mask + online softmax --------------------------------
        if (kv0 + FA_BC - 1u > warpMinPos) {
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                const uint k0 = kv0 + 8u * j + 2u * t4;
                if (k0 > posA) s[j][0] = FA_NEG_INF;
                if (k0 + 1u > posA) s[j][1] = FA_NEG_INF;
                if (k0 > posB) s[j][2] = FA_NEG_INF;
                if (k0 + 1u > posB) s[j][3] = FA_NEG_INF;
            }
        }
        float mxA = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float mxB = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
        const float nA = fmaxf(mA, mxA), nB = fmaxf(mB, mxB);
        // Key kv0 = 0 is visible to every row, so after the first tile both
        // maxima are finite; a fully masked later tile leaves them unchanged.
        const float cA = exp2f(mA - nA), cB = exp2f(mB - nB);
        mA = nA;
        mB = nB;
        float p[2][4];
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            p[j][0] = exp2f(s[j][0] - nA);
            p[j][1] = exp2f(s[j][1] - nA);
            p[j][2] = exp2f(s[j][2] - nB);
            p[j][3] = exp2f(s[j][3] - nB);
        }
        lA = lA * cA + p[0][0] + p[0][1] + p[1][0] + p[1][1];
        lB = lB * cB + p[0][2] + p[0][3] + p[1][2] + p[1][3];
        #pragma unroll
        for (uint j = 0; j < NT; ++j) {
            o[j][0] *= cA;
            o[j][1] *= cA;
            o[j][2] *= cB;
            o[j][3] *= cB;
        }

        // --- O += P V: P (16 x 16 keys) is the A operand straight from S ----
        const unsigned int pa[4] = {fa_pack(p[0][0], p[0][1]), fa_pack(p[0][2], p[0][3]),
                                    fa_pack(p[1][0], p[1][1]), fa_pack(p[1][2], p[1][3])};
        #pragma unroll
        for (uint np = 0; np < NT / 2; ++np) {
            unsigned int b[4];
            fa_ldsm4t(b, fa_at<D>(Vs, (lane & 7u) + (((lane >> 3) & 1u) << 3),
                                  2u * np + (lane >> 4)));
            fa_mma(o[2 * np], pa, b[0], b[1]);
            fa_mma(o[2 * np + 1], pa, b[2], b[3]);
        }
    }

    if (!warpActive) return;
    lA += __shfl_xor_sync(0xffffffffu, lA, 1);
    lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1);
    lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    const float iA = 1.0f / lA, iB = 1.0f / lB;
    const uint outStride = pc.nHeads * D;
    const uint rowA = t0 + g, rowB = t0 + g + 8u;
    #pragma unroll
    for (uint j = 0; j < NT; ++j) {
        const uint col = h * D + 8u * j + 2u * t4;
        if (rowA < pc.batchSize)
            *reinterpret_cast<float2*>(dataOut + (size_t)rowA * outStride + col) =
                make_float2(o[j][0] * iA, o[j][1] * iA);
        if (rowB < pc.batchSize)
            *reinterpret_cast<float2*>(dataOut + (size_t)rowB * outStride + col) =
                make_float2(o[j][2] * iB, o[j][3] * iB);
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) cut_main(
    const float* __restrict__ qIn, const half* __restrict__ kCache,
    const half* __restrict__ vCache, const uint* __restrict__ positions,
    const float* __restrict__ cosTable, const float* __restrict__ sinTable,
    float* __restrict__ dataOut, PushConstants pc) {
    // 48 KB: Q for 4 warps x 16 rows, one K and one V tile (at D = 256).
    __shared__ __align__(16) half Qs[FA_WARPS * 16 * FA_MAXD];
    __shared__ __align__(16) half Ks[FA_BC * FA_MAXD];
    __shared__ __align__(16) half Vs[FA_BC * FA_MAXD];
    if (pc.headDim == 256u)
        fa_body<256>(qIn, kCache, vCache, positions, cosTable, sinTable, dataOut, pc, Qs, Ks, Vs);
    else if (pc.headDim == 128u)
        fa_body<128>(qIn, kCache, vCache, positions, cosTable, sinTable, dataOut, pc, Qs, Ks, Vs);
    else
        fa_body<64>(qIn, kCache, vCache, positions, cosTable, sinTable, dataOut, pc, Qs, Ks, Vs);
}
