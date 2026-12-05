// Native CUDA counterpart of Qw4AttnCombine.shader — keep semantics in lockstep.
// Merges the nSplit partial (acc, m, l) rows of Qw4SparseAttn (split decode):
// out[t][h * 256 + d] = sum_z e^(m_z - M) acc_z[d] / sum_z e^(m_z - M) l_z.
#include "ComputeOpsShared.h"

struct PushConstants {
    uint T;
    uint nHeads;
    uint nSplit;
    uint outStride;
};

extern "C" __global__ void __launch_bounds__(256) cut_main(const float* __restrict__ part,
                                    float* __restrict__ out,
                                    PushConstants pc) {
    const uint h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    float M = -3.0e38f;
    for (uint z = 0; z < pc.nSplit; ++z) {
        const float* r = part + ((size_t)(z * pc.T + t) * pc.nHeads + h) * 260u;
        if (r[257] > 0.0f) M = fmaxf(M, r[256]);
    }
    float num = 0.0f, den = 0.0f;
    for (uint z = 0; z < pc.nSplit; ++z) {
        const float* r = part + ((size_t)(z * pc.T + t) * pc.nHeads + h) * 260u;
        if (r[257] > 0.0f) {
            const float w = __expf(r[256] - M);
            num = fmaf(w, r[d], num);
            den = fmaf(w, r[257], den);
        }
    }
    out[(size_t)t * pc.outStride + h * 256u + d] = den > 0.0f ? num / den : 0.0f;
}
