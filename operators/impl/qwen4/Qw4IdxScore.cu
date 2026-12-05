// Native CUDA counterpart of Qw4IdxScore.shader — keep semantics in lockstep.
//
// QSA indexer scores (qwen4exp lightning indexer, all heads weighted equally):
//   S[r][b] = scale * sum_h max(<q[t][h], pooled[b]>, 0),  t = rowOff + r
// for the pooled blocks b < nv(t) = (pos[t] + 1) / 4 (others are not
// written). fp16 inputs, fp32 accumulation on the tensor cores
// (mma.sync m16n8k16). Block: 4 warps, 64 rows x 64 blocks; warp w owns rows
// [16w, 16w + 16) and all 64 blocks (8 n8 tiles); heads run one after the
// other through shared memory.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint rows;     // queries in this call
    uint rowOff;   // first query (row of q / pos)
    uint nHeads;
    uint ldS;
    float scale;
};

// The prelude remaps the CUDA vector types; use a local 16-byte vector.
struct __align__(16) qw4s_u4 { unsigned int x, y, z, w; };

#define IS_LD 136  // shared row stride (halfs): 128 + 8 keeps ldmatrix conflict-free

static __device__ __forceinline__ unsigned int qw4s_smem(const void* p) {
    unsigned int a;
    asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

extern "C" __global__ void __launch_bounds__(128) cut_main(const half* __restrict__ q,
                                    const half* __restrict__ pooled,
                                    const unsigned int* __restrict__ pos,
                                    float* __restrict__ S,
                                    PushConstants pc) {
    __shared__ __align__(16) half Ks[64 * IS_LD];
    __shared__ __align__(16) half Qs[64 * IS_LD];
    const uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint r0 = blockIdx.y * 64u, b0 = blockIdx.x * 64u;
    // Visible blocks grow with the row; the tile is dead past the last row's.
    const uint rLast = min(r0 + 63u, pc.rows - 1u);
    const uint nvMax = (pos[pc.rowOff + rLast] + 1u) / 4u;
    if (b0 >= nvMax) return;

    for (uint c = tid; c < 64u * 16u; c += 128u) {
        const uint r = c >> 4, part = c & 15u;
        const uint b = b0 + r;
        qw4s_u4 v = {0u, 0u, 0u, 0u};
        if (b < nvMax) v = *reinterpret_cast<const qw4s_u4*>(pooled + (size_t)b * 128u + part * 8u);
        *reinterpret_cast<qw4s_u4*>(&Ks[r * IS_LD + part * 8u]) = v;
    }

    float tot[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n)
        #pragma unroll
        for (int e = 0; e < 4; ++e) tot[n][e] = 0.0f;

    for (uint h = 0; h < pc.nHeads; ++h) {
        __syncthreads();  // previous head's Qs reads are done
        for (uint c = tid; c < 64u * 16u; c += 128u) {
            const uint r = c >> 4, part = c & 15u;
            qw4s_u4 v = {0u, 0u, 0u, 0u};
            if (r0 + r < pc.rows)
                v = *reinterpret_cast<const qw4s_u4*>(q + ((size_t)(pc.rowOff + r0 + r) * pc.nHeads + h) * 128u + part * 8u);
            *reinterpret_cast<qw4s_u4*>(&Qs[r * IS_LD + part * 8u]) = v;
        }
        __syncthreads();
        float acc[8][4];
        #pragma unroll
        for (int n = 0; n < 8; ++n)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[n][e] = 0.0f;
        #pragma unroll
        for (uint kk = 0; kk < 8u; ++kk) {
            unsigned int a[4];
            const half* ap = &Qs[(warp * 16u + (lane & 15u)) * IS_LD + kk * 16u + (lane >> 4) * 8u];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(qw4s_smem(ap)));
            #pragma unroll
            for (uint n = 0; n < 8u; ++n) {
                unsigned int bf[2];
                const half* bp = &Ks[(n * 8u + (lane & 7u)) * IS_LD + kk * 16u + ((lane >> 3) & 1u) * 8u];
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(bf[0]), "=r"(bf[1]) : "r"(qw4s_smem(bp)));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(bf[0]), "r"(bf[1]));
            }
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n)
            #pragma unroll
            for (int e = 0; e < 4; ++e) tot[n][e] += fmaxf(acc[n][e], 0.0f);
    }

    const uint gid = lane >> 2, tig = lane & 3u;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint r = r0 + warp * 16u + gid + (e >> 1) * 8u;
        if (r >= pc.rows) continue;
        const uint nv = (pos[pc.rowOff + r] + 1u) / 4u;
        #pragma unroll
        for (uint n = 0; n < 8u; ++n) {
            const uint b = b0 + n * 8u + tig * 2u + (e & 1u);
            if (b < nv) S[(size_t)r * pc.ldS + b] = tot[n][e] * pc.scale;
        }
    }
}
