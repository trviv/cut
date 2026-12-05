// Native CUDA counterpart of Qw4SparseAttn.shader — keep semantics in lockstep.
//
// QSA attention (qwen4exp) over the quantized KV cache. Query t (position p =
// pos[t]) attends to the 4 keys of each of its min(nv, K) selected blocks
// (nv = (p + 1) / 4; sel row t, or blocks 0.. nv-1 when nv <= K) plus its
// incomplete tail [4 nv, p]. Block (kv head g, token t, split z): 8 warps =
// the group's 8 query heads; tiles of 32 keys are dequantized to fp16 shared
// memory once for all 8 heads. Each lane holds 8 query dims (rope applied:
// NeoX pairs (j, j + 128), j < ropeDims / 2, of the permuted head, then the
// 256-point Walsh-Hadamard rotation the cached keys carry) and 8 output dims
// (un-rotated from V's 64-point chunks at the end). Online softmax in fp32.
// nSplit == 1: out[t][h * 256 + d] = softmax(q k) v.
// nSplit > 1 (decode): split z covers its share of tiles and writes (acc, m,
// l) to part[((z * T + t) * nHeads + h) * 260 + ...] for Qw4AttnCombine.
#include "ComputeOpsShared.h"
#include "Qw4Common.cuh"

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
    uint selRowOff;  // sel row of token 0 (sel rows for tokens [selRowOff, ...))
};

#define SA_D 256u
#define SA_LD 264u  // shared row stride (halfs)
#define SA_TILE 32u

struct __align__(16) qw4a_h8 { half2 a, b, c, d; };

static __device__ __forceinline__ void qw4a_deq(const unsigned char* q, half s, float out[32]) {
    const float d = __half2float(s);
#if QW4_KV_BITS == 8
    #pragma unroll
    for (int j = 0; j < 32; ++j) out[j] = (float)(signed char)q[j] * d;
#else
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned int b = q[j];
        out[j] = ((float)(int)(b & 15u) - 8.0f) * d;
        out[j + 16] = ((float)(int)(b >> 4) - 8.0f) * d;
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ qsrc,
                                    const unsigned int* __restrict__ pos,
                                    const unsigned char* __restrict__ kq,
                                    const half* __restrict__ ks,
                                    const unsigned char* __restrict__ vq,
                                    const half* __restrict__ vs,
                                    const unsigned int* __restrict__ sel,
                                    float* __restrict__ out,
                                    PushConstants pc) {
    __shared__ __align__(16) half Ks[SA_TILE * SA_LD];
    __shared__ __align__(16) half Vs[SA_TILE * SA_LD];
    __shared__ uint keyPos[SA_TILE];
    const uint g = blockIdx.x, t = blockIdx.y, z = blockIdx.z;
    const uint tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint nRep = 8u;
    const uint h = g * nRep + warp;
    const uint nHeads = pc.nKv * nRep;
    const uint p = pos[t];
    const uint nv = (p + 1u) / 4u;
    const bool dense = nv <= pc.K;
    const uint nsel = dense ? nv : pc.K;
    const uint tailStart = 4u * nv;
    const uint nKeys = 4u * nsel + (p + 1u - tailStart);
    const uint nTiles = (nKeys + SA_TILE - 1u) / SA_TILE;
    const uint per = (nTiles + pc.nSplit - 1u) / pc.nSplit;
    const uint tBeg = z * per, tEnd = min(nTiles, tBeg + per);
    const unsigned int* srow = sel + (size_t)(pc.selRowOff + t) * pc.K;

    // Query: dims [8 lane, 8 lane + 8) of head h, roped, scaled.
    float qv[8];
    {
        const float* qp = qsrc + (size_t)t * pc.qStride + h * SA_D + lane * 8u;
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
        // 256-point Walsh-Hadamard (as Qw4KvWrite rotates K): dims d = 8 lane
        // + e, so bits 0-2 are in-lane, bits 3-7 across lanes.
        #pragma unroll
        for (int st = 1; st < 8; st <<= 1)
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                if (!(e & st)) { const float a = qv[e], b = qv[e + st]; qv[e] = a + b; qv[e + st] = a - b; }
        #pragma unroll
        for (uint mk = 1u; mk < 32u; mk <<= 1)
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float o = __shfl_xor_sync(0xffffffffu, qv[e], mk);
                qv[e] = (lane & mk) ? o - qv[e] : qv[e] + o;
            }
        #pragma unroll
        for (int e = 0; e < 8; ++e) qv[e] *= pc.scale * 0.0625f;
    }

    float m = -3.0e38f, l = 0.0f, acc[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;

    for (uint tile = tBeg; tile < tEnd; ++tile) {
        __syncthreads();  // previous tile's readers are done
        if (tid < SA_TILE) {
            const uint s = tile * SA_TILE + tid;
            uint kp = 0xFFFFFFFFu;
            if (s < 4u * nsel) kp = 4u * (dense ? s / 4u : srow[s / 4u]) + (s & 3u);
            else if (s < nKeys) kp = tailStart + (s - 4u * nsel);
            keyPos[tid] = kp;
        }
        __syncthreads();
        {
            // Thread: key tid / 8, 32-value block tid % 8 of its K and V rows.
            const uint k = tid >> 3, blk = tid & 7u;
            const uint kp = keyPos[k];
            float vals[32];
            half* kd = &Ks[k * SA_LD + blk * 32u];
            half* vd = &Vs[k * SA_LD + blk * 32u];
            if (kp != 0xFFFFFFFFu) {
                const size_t rowI = (size_t)kp * pc.nKv + g;
                qw4a_deq(kq + rowI * (SA_D * QW4_KV_BITS / 8u) + blk * QW4_KV_BLOCK_BYTES,
                         ks[rowI * (SA_D / 32u) + blk], vals);
                #pragma unroll
                for (int j = 0; j < 32; j += 2) *reinterpret_cast<half2*>(kd + j) = __floats2half2_rn(vals[j], vals[j + 1]);
                qw4a_deq(vq + rowI * (SA_D * QW4_KV_BITS / 8u) + blk * QW4_KV_BLOCK_BYTES,
                         vs[rowI * (SA_D / 32u) + blk], vals);
                #pragma unroll
                for (int j = 0; j < 32; j += 2) *reinterpret_cast<half2*>(vd + j) = __floats2half2_rn(vals[j], vals[j + 1]);
            } else {
                #pragma unroll
                for (int j = 0; j < 32; j += 2) {
                    *reinterpret_cast<half2*>(kd + j) = __floats2half2_rn(0.0f, 0.0f);
                    *reinterpret_cast<half2*>(vd + j) = __floats2half2_rn(0.0f, 0.0f);
                }
            }
        }
        __syncthreads();

        // Scores: partial dots over this lane's 8 dims for all 32 keys, then
        // a transpose-reduce (31 shuffles) leaves key `lane`'s score here.
        float ps[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const qw4a_h8 kv8 = *reinterpret_cast<const qw4a_h8*>(&Ks[j * SA_LD + lane * 8u]);
            const float2 k0 = __half22float2(kv8.a), k1 = __half22float2(kv8.b);
            const float2 k2 = __half22float2(kv8.c), k3 = __half22float2(kv8.d);
            ps[j] = qv[0] * k0.x + qv[1] * k0.y + qv[2] * k1.x + qv[3] * k1.y +
                    qv[4] * k2.x + qv[5] * k2.y + qv[6] * k3.x + qv[7] * k3.y;
        }
        #pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const bool hi = (lane & (uint)o) != 0u;
            #pragma unroll
            for (int i = 0; i < o; ++i) {
                const float send = hi ? ps[i] : ps[i + o];
                const float keep = hi ? ps[i + o] : ps[i];
                ps[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
            }
        }
        float sc = keyPos[lane] != 0xFFFFFFFFu ? ps[0] : -3.0e38f;
        float mt = sc;
        #pragma unroll
        for (int o = 16; o >= 1; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
        const float mNew = fmaxf(m, mt);
        const float corr = __expf(m - mNew);
        const float pj = keyPos[lane] != 0xFFFFFFFFu ? __expf(sc - mNew) : 0.0f;
        float psum = pj;
        #pragma unroll
        for (int o = 16; o >= 1; o >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, o);
        l = l * corr + psum;
        m = mNew;
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] *= corr;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float w = __shfl_sync(0xffffffffu, pj, j);
            const qw4a_h8 v8 = *reinterpret_cast<const qw4a_h8*>(&Vs[j * SA_LD + lane * 8u]);
            const float2 v0 = __half22float2(v8.a), v1 = __half22float2(v8.b);
            const float2 v2 = __half22float2(v8.c), v3 = __half22float2(v8.d);
            acc[0] = fmaf(w, v0.x, acc[0]); acc[1] = fmaf(w, v0.y, acc[1]);
            acc[2] = fmaf(w, v1.x, acc[2]); acc[3] = fmaf(w, v1.y, acc[3]);
            acc[4] = fmaf(w, v2.x, acc[4]); acc[5] = fmaf(w, v2.y, acc[5]);
            acc[6] = fmaf(w, v3.x, acc[6]); acc[7] = fmaf(w, v3.y, acc[7]);
        }
    }

    // Un-rotate V's 64-point Walsh-Hadamard chunks (lanes 8c .. 8c + 7 hold
    // chunk c): bits 0-2 in-lane, bits 3-5 across those 8 lanes.
    #pragma unroll
    for (int st = 1; st < 8; st <<= 1)
        #pragma unroll
        for (int e = 0; e < 8; ++e)
            if (!(e & st)) { const float a = acc[e], b = acc[e + st]; acc[e] = a + b; acc[e + st] = a - b; }
    #pragma unroll
    for (uint mk = 1u; mk < 8u; mk <<= 1)
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float o = __shfl_xor_sync(0xffffffffu, acc[e], mk);
            acc[e] = (lane & mk) ? o - acc[e] : acc[e] + o;
        }
    #pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] *= 0.125f;

    if (pc.nSplit == 1u) {
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        float* o = out + (size_t)t * pc.outStride + h * SA_D + lane * 8u;
        #pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = acc[e] * inv;
    } else {
        float* o = out + ((size_t)(z * pc.T + t) * nHeads + h) * (SA_D + 4u);
        #pragma unroll
        for (int e = 0; e < 8; ++e) o[lane * 8u + e] = acc[e];
        if (lane == 0u) { o[SA_D] = m; o[SA_D + 1u] = l; }
    }
}
