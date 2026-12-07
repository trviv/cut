// Native CUDA counterpart of Qw4SparseAttnMma.shader — keep semantics in lockstep.
//
// QSA prefill attention (qwen4exp) over the q4 KV cache on tensor cores. Same
// result as Qw4SparseAttn.cu with nSplit = 1: query t (position p = pos[t])
// attends to the 4 keys of each of its min(nv, K) selected blocks plus its
// incomplete tail, out[t][h * 256 + d] = softmax(q k) v.
//
// Block (kv head g, token t), 4 warps. The 8 query heads of the group are the
// n8 side of mma.sync m16n8k16, so nothing is padded:
//   S^T [16 keys x 8 heads] = K [16 keys x 256] . Q^T  (16 k-steps)
//   O^T [256 dims x 8 heads] += V^T [256 x 16 keys] . P^T  (16 m-tiles)
// P^T's B fragment is the transpose of S^T's C fragment (movmatrix.trans).
// Keys stream through a 2-stage cp.async ring of 64-key tiles kept in the
// cache's own q4 form (rows of 128 bytes + 8 fp16 scales); warp w takes keys
// [16 w, 16 w + 16) of each tile with its own online softmax, and the four
// partial results are merged at the end. A fragments are built straight from
// the nibbles: the K-step permutation maps the thread's four k values to four
// consecutive cache bytes (one 32-bit read), the V tiles map m rows r, r + 8
// to bytes 2r, 2r + 1. K's per-block scale multiplies the A fragment, V's is
// folded into P^T (it varies along the PV reduction, keys). The query is
// roped, Walsh-Hadamard rotated (256-point, as the keys) and pre-scaled by
// scale * log2(e) / 16; the output undoes V's 64-point rotation.
#include "ComputeOpsShared.h"
#include "Qw4Common.cuh"

struct PushConstants {
    uint T;
    uint nKv;
    uint qStride;
    uint outStride;
    uint K;
    uint nSplit;  // unused (always 1)
    uint ropeDims;
    float log2Base;
    float scale;
    uint selRowOff;
};

#define SM_TK 64u    // keys per tile
#define SM_KLD 144u  // shared bytes per key row (128 + 16: conflict-free fragment reads)
#define SM_QLD 264u  // shared halfs per query row

struct __align__(16) SmStage {
    unsigned char k[SM_TK * SM_KLD];
    unsigned char v[SM_TK * SM_KLD];
    uint4 ks[SM_TK];  // 8 fp16 block scales per key
    uint4 vs[SM_TK];
    unsigned int valid[SM_TK];
};

static __device__ __forceinline__ unsigned int sm_smem(const void* p) {
    unsigned int a;
    asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

static __device__ __forceinline__ void sm_cp16(void* smem, const void* gmem, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(sm_smem(smem)), "l"(gmem), "r"(valid ? 16 : 0));
}

// Two 4-bit values (bits 0-3 and 16-19 of x) -> half2(v0 - 8, v1 - 8), exact.
static __device__ __forceinline__ unsigned int sm_nib2h(unsigned int x) {
    unsigned int h = (x & 0x000F000Fu) | 0x64006400u;  // 1024 + v
    const half2 r = __hsub2(*reinterpret_cast<const half2*>(&h), __floats2half2_rn(1032.0f, 1032.0f));
    return *reinterpret_cast<const unsigned int*>(&r);
}

static __device__ __forceinline__ unsigned int sm_hmul2(unsigned int a, unsigned int b) {
    const half2 r = __hmul2(*reinterpret_cast<const half2*>(&a), *reinterpret_cast<const half2*>(&b));
    return *reinterpret_cast<const unsigned int*>(&r);
}

// Scale j (0..7) of an 8-half row, broadcast to both halves / paired with another row's.
static __device__ __forceinline__ unsigned int sm_half(const uint4& v, int j) {
    const unsigned int w = j < 2 ? v.x : j < 4 ? v.y : j < 6 ? v.z : v.w;
    return (j & 1) ? (w >> 16) : (w & 0xFFFFu);
}

static __device__ __forceinline__ void sm_mma(float c[4], unsigned int a0, unsigned int a1, unsigned int a2,
                                              unsigned int a3, unsigned int b0, unsigned int b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ unsigned int sm_trans(unsigned int x) {
    unsigned int y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
    return y;
}

extern "C" __global__ void __launch_bounds__(128) cut_main(const float* __restrict__ qsrc,
                                    const unsigned int* __restrict__ pos,
                                    const unsigned char* __restrict__ kq,
                                    const half* __restrict__ ks,
                                    const unsigned char* __restrict__ vq,
                                    const half* __restrict__ vs,
                                    const unsigned int* __restrict__ sel,
                                    float* __restrict__ out,
                                    PushConstants pc) {
    __shared__ SmStage st[2];
    __shared__ __align__(16) half Qs[8 * SM_QLD];
    const uint g = blockIdx.x, t = blockIdx.y;
    const uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint r = lane >> 2, c = lane & 3u;
    const uint p = pos[t];
    const uint nv = (p + 1u) / 4u;
    const bool dense = nv <= pc.K;
    const uint nsel = dense ? nv : pc.K;
    const uint tailStart = 4u * nv;
    const uint nKeys = 4u * nsel + (p + 1u - tailStart);
    const uint nTiles = (nKeys + SM_TK - 1u) / SM_TK;
    const unsigned int* srow = sel + (size_t)(pc.selRowOff + t) * pc.K;

    // Thread tid stages key tid / 2 of a tile: its K row + scales (even) or
    // its V row + scales (odd).
    auto issue = [&](uint tile, uint s) {
        const uint k = tid >> 1;
        const uint si = tile * SM_TK + k;
        uint kp = 0u;
        bool ok = si < nKeys;
        if (si < 4u * nsel) kp = 4u * (dense ? si / 4u : srow[si / 4u]) + (si & 3u);
        else if (ok) kp = tailStart + (si - 4u * nsel);
        const size_t rowI = (size_t)kp * pc.nKv + g;
        SmStage& S = st[s];
        if ((tid & 1u) == 0u) {
            const unsigned char* src = kq + rowI * 128u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) sm_cp16(&S.k[k * SM_KLD + j * 16], src + j * 16, ok);
            sm_cp16(&S.ks[k], ks + rowI * 8u, ok);
            S.valid[k] = ok ? 1u : 0u;
        } else {
            const unsigned char* src = vq + rowI * 128u;
            #pragma unroll
            for (int j = 0; j < 8; ++j) sm_cp16(&S.v[k * SM_KLD + j * 16], src + j * 16, ok);
            sm_cp16(&S.vs[k], vs + rowI * 8u, ok);
        }
    };

    if (nTiles > 0u) issue(0u, 0u);
    asm volatile("cp.async.commit_group;\n" ::);

    // Query heads 2 warp, 2 warp + 1: dims [8 lane, 8 lane + 8), roped,
    // rotated, scaled, as fp16 rows of Qs.
    #pragma unroll 1
    for (uint hh = 0; hh < 2u; ++hh) {
        const uint hl = 2u * warp + hh;
        const uint h = g * 8u + hl;
        float qv[8];
        const float* qp = qsrc + (size_t)t * pc.qStride + h * 256u + lane * 8u;
        #pragma unroll
        for (int e = 0; e < 8; ++e) qv[e] = qp[e];
        const uint rh = pc.ropeDims / 2u;  // pairs (j, j + 128) live in lanes l, l + 16
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float other = __shfl_xor_sync(0xffffffffu, qv[e], 16);
            const uint d = lane * 8u + e;
            const uint j = d < 128u ? d : d - 128u;
            if (j < rh) {
                float sn, cs;
                sincosf((float)p * qw4_inv_freq(j, pc.ropeDims, pc.log2Base), &sn, &cs);
                qv[e] = d < 128u ? qv[e] * cs - other * sn : other * sn + qv[e] * cs;
            }
        }
        #pragma unroll
        for (int s2 = 1; s2 < 8; s2 <<= 1)
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                if (!(e & s2)) { const float a = qv[e], b = qv[e + s2]; qv[e] = a + b; qv[e + s2] = a - b; }
        #pragma unroll
        for (uint mk = 1u; mk < 32u; mk <<= 1)
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float o = __shfl_xor_sync(0xffffffffu, qv[e], mk);
                qv[e] = (lane & mk) ? o - qv[e] : qv[e] + o;
            }
        const float qs = pc.scale * 0.0625f * 1.4426950408889634f;
        #pragma unroll
        for (int e = 0; e < 8; e += 2)
            *reinterpret_cast<half2*>(&Qs[hl * SM_QLD + lane * 8u + e]) = __floats2half2_rn(qv[e] * qs, qv[e + 1] * qs);
    }
    __syncthreads();

    // B fragments of Q^T: k-step 2b + hb covers cache bytes [0, 16) of block b,
    // low (hb = 0) or high nibbles, i.e. dims 32 b + 16 hb + byte; k values
    // 2c, 2c + 1, 2c + 8, 2c + 9 <-> bytes 4c .. 4c + 3. Head n = r.
    unsigned int qb[16][2];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint2 v = *reinterpret_cast<const uint2*>(&Qs[r * SM_QLD + 16u * i + 4u * c]);
        qb[i][0] = v.x;
        qb[i][1] = v.y;
    }

    float acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    float m0 = -1.0e30f, m1 = -1.0e30f, l0 = 0.0f, l1 = 0.0f;  // heads 2c, 2c + 1

    #pragma unroll 1
    for (uint tile = 0; tile < nTiles; ++tile) {
        if (tile + 1u < nTiles) issue(tile + 1u, (tile + 1u) & 1u);
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        const SmStage& S = st[tile & 1u];
        const uint k0 = 16u * warp;

        // S^T = K . Q^T for keys k0 + r, k0 + r + 8.
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const uint4 sA = S.ks[k0 + r], sB = S.ks[k0 + r + 8u];
            const unsigned char* kA = &S.k[(k0 + r) * SM_KLD + 4u * c];
            const unsigned char* kB = &S.k[(k0 + r + 8u) * SM_KLD + 4u * c];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const unsigned int wA = *reinterpret_cast<const unsigned int*>(kA + 16 * b);
                const unsigned int wB = *reinterpret_cast<const unsigned int*>(kB + 16 * b);
                const unsigned int dA = sm_half(sA, b) * 0x10001u, dB = sm_half(sB, b) * 0x10001u;
                const unsigned int xA0 = __byte_perm(wA, 0u, 0x4140), xA1 = __byte_perm(wA, 0u, 0x4342);
                const unsigned int xB0 = __byte_perm(wB, 0u, 0x4140), xB1 = __byte_perm(wB, 0u, 0x4342);
                sm_mma(sc, sm_hmul2(sm_nib2h(xA0), dA), sm_hmul2(sm_nib2h(xB0), dB),
                       sm_hmul2(sm_nib2h(xA1), dA), sm_hmul2(sm_nib2h(xB1), dB), qb[2 * b][0], qb[2 * b][1]);
                sm_mma(sc, sm_hmul2(sm_nib2h(xA0 >> 4), dA), sm_hmul2(sm_nib2h(xB0 >> 4), dB),
                       sm_hmul2(sm_nib2h(xA1 >> 4), dA), sm_hmul2(sm_nib2h(xB1 >> 4), dB), qb[2 * b + 1][0],
                       qb[2 * b + 1][1]);
            }
        }

        // Online softmax per head (column), log2 domain.
        const bool vA = S.valid[k0 + r] != 0u, vB = S.valid[k0 + r + 8u] != 0u;
        float x0 = fmaxf(vA ? sc[0] : -1.0e30f, vB ? sc[2] : -1.0e30f);
        float x1 = fmaxf(vA ? sc[1] : -1.0e30f, vB ? sc[3] : -1.0e30f);
        #pragma unroll
        for (int o = 4; o <= 16; o <<= 1) {
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, o));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, o));
        }
        const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
        const float corr0 = exp2f(m0 - n0), corr1 = exp2f(m1 - n1);
        m0 = n0;
        m1 = n1;
        const float pA0 = vA ? exp2f(sc[0] - n0) : 0.0f, pA1 = vA ? exp2f(sc[1] - n1) : 0.0f;
        const float pB0 = vB ? exp2f(sc[2] - n0) : 0.0f, pB1 = vB ? exp2f(sc[3] - n1) : 0.0f;
        l0 = l0 * corr0 + pA0 + pB0;
        l1 = l1 * corr1 + pA1 + pB1;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc[i][0] *= corr0; acc[i][1] *= corr1;
            acc[i][2] *= corr0; acc[i][3] *= corr1;
        }

        // P^T B fragments: keys 2c, 2c + 1 (y0) and 2c + 8, 2c + 9 (y1) of head r.
        unsigned int y0, y1;
        {
            const half2 hA = __floats2half2_rn(pA0, pA1), hB = __floats2half2_rn(pB0, pB1);
            y0 = sm_trans(*reinterpret_cast<const unsigned int*>(&hA));
            y1 = sm_trans(*reinterpret_cast<const unsigned int*>(&hB));
        }

        // O^T += V^T . P^T. V tile (b, hb): m rows r, r + 8 = bytes 2r, 2r + 1
        // of block b (dims 32 b + 16 hb + 2r, + 1); k = keys 2c, 2c+1, 2c+8, 2c+9.
        {
            const uint ka = k0 + 2u * c;
            const uint4 s0 = S.vs[ka], s1 = S.vs[ka + 1u], s8 = S.vs[ka + 8u], s9 = S.vs[ka + 9u];
            const unsigned char* v0 = &S.v[ka * SM_KLD + 2u * r];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                const unsigned int uA = (unsigned int)*reinterpret_cast<const unsigned short*>(v0 + 16 * b) |
                                        ((unsigned int)*reinterpret_cast<const unsigned short*>(v0 + SM_KLD + 16 * b) << 16);
                const unsigned int uB = (unsigned int)*reinterpret_cast<const unsigned short*>(v0 + 8 * SM_KLD + 16 * b) |
                                        ((unsigned int)*reinterpret_cast<const unsigned short*>(v0 + 9 * SM_KLD + 16 * b) << 16);
                const unsigned int bA = sm_hmul2(y0, sm_half(s0, b) | (sm_half(s1, b) << 16));
                const unsigned int bB = sm_hmul2(y1, sm_half(s8, b) | (sm_half(s9, b) << 16));
                sm_mma(acc[2 * b], sm_nib2h(uA), sm_nib2h(uA >> 8), sm_nib2h(uB), sm_nib2h(uB >> 8), bA, bB);
                sm_mma(acc[2 * b + 1], sm_nib2h(uA >> 4), sm_nib2h(uA >> 12), sm_nib2h(uB >> 4),
                       sm_nib2h(uB >> 12), bA, bB);
            }
        }
        __syncthreads();  // stage tile & 1 is refilled next iteration
    }
    asm volatile("cp.async.wait_group 0;\n" ::);

    // Merge the warps: partial O^T, m, l to shared (reusing the stages).
    #pragma unroll
    for (int o = 4; o <= 16; o <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o);
    }
    __syncthreads();
    float* accS = reinterpret_cast<float*>(&st[0]);  // [warp][head][256]
    float* mS = accS + 4 * 8 * 256;                  // [warp][head]
    float* lS = mS + 32;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint d = 32u * (i >> 1) + 16u * (i & 1) + 2u * r;
        float* a = accS + (warp * 8u + 2u * c) * 256u + d;
        a[0] = acc[i][0];
        a[256] = acc[i][1];
        a[1] = acc[i][2];
        a[257] = acc[i][3];
    }
    if (r == 0u) {
        mS[warp * 8u + 2u * c] = m0;
        mS[warp * 8u + 2u * c + 1u] = m1;
        lS[warp * 8u + 2u * c] = l0;
        lS[warp * 8u + 2u * c + 1u] = l1;
    }
    __syncthreads();

    // Thread: head tid / 16, 64-dim chunk (tid / 4) % 4, dims [16 (tid % 4), +16)
    // of it; merge, then undo V's 64-point Walsh-Hadamard rotation.
    const uint hl = tid >> 4, part = tid & 3u;
    const uint d0 = ((tid >> 2) & 3u) * 64u + part * 16u;
    float f[4], den = 0.0f, M = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) M = fmaxf(M, mS[w * 8 + hl]);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        f[w] = exp2f(mS[w * 8 + hl] - M);
        den += f[w] * lS[w * 8 + hl];
    }
    const float inv = den > 0.0f ? 0.125f / den : 0.0f;
    float o[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) s += f[w] * accS[(w * 8u + hl) * 256u + d0 + j];
        o[j] = s;
    }
    #pragma unroll
    for (int s2 = 1; s2 < 16; s2 <<= 1)
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            if (!(j & s2)) { const float a = o[j], b = o[j + s2]; o[j] = a + b; o[j + s2] = a - b; }
    #pragma unroll
    for (uint mk = 1u; mk < 4u; mk <<= 1)
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float x = __shfl_xor_sync(0xffffffffu, o[j], mk);
            o[j] = (part & mk) ? x - o[j] : o[j] + x;
        }
    float* dst = out + (size_t)t * pc.outStride + (g * 8u + hl) * 256u + d0;
    #pragma unroll
    for (int j = 0; j < 16; j += 4) {
        float4 v;
        v.x = o[j] * inv; v.y = o[j + 1] * inv; v.z = o[j + 2] * inv; v.w = o[j + 3] * inv;
        *reinterpret_cast<float4*>(dst + j) = v;
    }
}
