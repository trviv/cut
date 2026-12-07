#pragma once

// qwen4exp building blocks (hyper-connections, PLE n-gram embeddings, MoE
// routing and grouped expert matmuls). Native CUDA kernels; the HLSL stubs
// only key them (and give their workgroup size), like the qgemm group.
//
// Every kernel runs through one generic node, Qw4OpNode; the free functions
// below build and dispatch it. Buffers are Float32 unless noted, row-major,
// "stride" arguments in elements.

#include "OpNode.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cut {

class Operations;
class TensorStore;

/// One dispatch of a qwen4exp kernel: bindings are `inputs` then `output`.
class Qw4OpNode : public OpNode {
public:
  using ShaderFn = std::optional<std::vector<uint32_t>> (*)(DataType, DataType);

  Qw4OpNode(TensorStore &store,
            uint32_t kernelId,
            ShaderFn shader,
            const char *name,
            std::vector<Tensor> inputs,
            Tensor output,
            ThreadSize threads,
            std::vector<uint8_t> pushConstants);

  DataType outputDtype() const override;
  std::optional<std::vector<uint32_t>> shader() const override;
  /// The op's base key plus the kernel id in bits 52..59 (shaderKeyWith()
  /// keeps only 4 bits of its argument, too few for this group).
  size_t shaderKey() const override {
    return OpNode::shaderKey() | (static_cast<size_t>(kernelId_ & 0xFF) << 52);
  }
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override { return threads_; }
  std::vector<uint8_t> pushConstants() const override { return pc_; }
  std::string displayName() const override { return name_; }

private:
  uint32_t kernelId_;
  ShaderFn shaderFn_;
  std::string name_;
  ThreadSize threads_;
  std::vector<uint8_t> pc_;
};

namespace qw4 {

/// Hyper-connection residual update and/or grouped RMSNorm over T tokens of
/// hc streams of D floats (res row stride resStride):
///   update: res[t][s] += out[t] * 2 * sigmoid(inj[t * injStride + injOffset + s])
///   norm:   xn[t][s][i] = rmsnorm(res[t][s])[i] * w[s * D + i]
///   init (instead of update): res[t][s] = out[t]
/// Unused operands may be any tensor (e.g. res). xn may be empty when !norm.
void hcNorm(Operations &ops, TensorStore &store, const Tensor &res,
            const Tensor &w, const Tensor &xn, const Tensor &out,
            const Tensor &inj, uint32_t T, uint32_t hc, uint32_t D,
            uint32_t resStride, uint32_t xnStride, uint32_t outStride,
            uint32_t injStride, uint32_t injOffset, bool update, bool norm,
            float eps, bool init = false);

/// out[t][i] = sum_s xn[t][s][i] * sigmoid(gate[t][s][i]), out [T, D].
void hcPre(Operations &ops, TensorStore &store, const Tensor &xn,
           const Tensor &gate, const Tensor &out, uint32_t T, uint32_t hc,
           uint32_t D, uint32_t xnStride, uint32_t gateStride,
           uint32_t outStride);

/// out[t][i] = silu(src[t * srcStride + i]) for i < n.
void siluCols(Operations &ops, TensorStore &store, const Tensor &src,
              const Tensor &out, uint32_t T, uint32_t n, uint32_t srcStride,
              uint32_t outStride);

/// PLE gate (see Qw4PleGate.cu): writes gated and normed [T, hc * D].
void pleGate(Operations &ops, TensorStore &store, const Tensor &res,
             const Tensor &key, const Tensor &value, const Tensor &wq,
             const Tensor &wk, const Tensor &wc, const Tensor &gated,
             const Tensor &normed, uint32_t T, uint32_t hc, uint32_t D,
             uint32_t resStride, uint32_t keyStride, uint32_t valueStride,
             uint32_t outStride, float eps);

/// PLE dilated causal conv + SiLU + residual (see Qw4PleConv.cu).
void pleConv(Operations &ops, TensorStore &store, const Tensor &normed,
             const Tensor &gated, const Tensor &w, const Tensor &state,
             const Tensor &res, uint32_t T, uint32_t C, uint32_t K,
             uint32_t dil, uint32_t H, uint32_t xStride, uint32_t resStride);

/// Roll an H-row conv history [H, C] forward by T rows of x.
void convHist(Operations &ops, TensorStore &store, const Tensor &x,
              const Tensor &state, uint32_t T, uint32_t C, uint32_t H,
              uint32_t xStride);

/// MoE router over logits [T, lgStride]: ids UInt32 / wts Float32 [T, slots].
void moeRoute(Operations &ops, TensorStore &store, const Tensor &logits,
              const Tensor &ids, const Tensor &wts, uint32_t T, uint32_t nExp,
              uint32_t topK, uint32_t lgStride, uint32_t slots,
              uint32_t sharedIdx);

/// Layout of a Qw4MoeSort plan (UInt32 buffer).
struct MoePlan {
  uint32_t nEntries = 0, slots = 0, nExp = 0, MT = 0;
  uint32_t maxTiles = 0, rowsCap = 0, rowOfOff = 0, srcOff = 0, size = 0;
  static MoePlan make(uint32_t T, uint32_t slots, uint32_t nExp, uint32_t MT);
};

/// Group the routed entries by expert into `plan` (see Qw4MoeSort.cu).
void moeSort(Operations &ops, TensorStore &store, const Tensor &ids,
             const Tensor &plan, const MoePlan &layout);

/// Gather quantized rows (Q8QuantizeRows output) into expert-sorted order.
/// Outputs: values Int8 [rowsCap, K], scales [2*K/32, sStrideOut].
void moeGatherQ8(Operations &ops, TensorStore &store, const Tensor &xq,
                 const Tensor &xs, const Tensor &plan, const Tensor &oq,
                 const Tensor &os, const MoePlan &layout, uint32_t K,
                 uint32_t sStrideIn, uint32_t sStrideOut);

/// out[t] = sum_j wts[t][j] * Y[row(t, j)]; rowOfOff = ~0u: rows in entry order.
void moeCombine(Operations &ops, TensorStore &store, const Tensor &Y,
                const Tensor &wts, const Tensor &plan, const Tensor &out,
                uint32_t T, uint32_t slots, uint32_t D, uint32_t yStride,
                uint32_t outStride, uint32_t rowOfOff);

/// Stacked Q4NK expert weights: rows [e * N, e * N + N) belong to expert e.
struct MoeQ4 {
  Tensor values, scales, super;
};
/// Stacked Q6NK expert weights.
struct MoeQ6 {
  Tensor lo, hi, sc, d;
};

/// Expert-indexed GEMV (decode): C [M entries, N]; entry m uses expert
/// ids[m] against activation row m (aPerEntry) or m / slots.
/// fusion: 0 none, 1 silu, 2 + D, 3 * D.
void moeGemvQ4(Operations &ops, TensorStore &store, const Tensor &aq,
               const Tensor &as, const MoeQ4 &w, const Tensor &ids,
               const Tensor &C, const Tensor &D, uint32_t M, uint32_t N,
               uint32_t K, uint32_t scaleAStride, bool aPerEntry,
               uint32_t slots, uint32_t fusion);
void moeGemvQ6(Operations &ops, TensorStore &store, const Tensor &aq,
               const Tensor &as, const MoeQ6 &w, const Tensor &ids,
               const Tensor &C, const Tensor &D, uint32_t M, uint32_t N,
               uint32_t K, uint32_t scaleAStride, bool aPerEntry,
               uint32_t slots, uint32_t fusion);

/// Grouped GEMM (prefill) over plan tiles of layout.MT (32 or 64) rows;
/// C [rowsCap, N] in sorted row order.
void moeGemmQ4(Operations &ops, TensorStore &store, const Tensor &aq,
               const Tensor &as, const MoeQ4 &w, const Tensor &plan,
               const Tensor &C, const Tensor &D, const MoePlan &layout,
               uint32_t N, uint32_t K, uint32_t scaleAStride, uint32_t fusion,
               uint32_t eBase = 0, uint32_t eCount = ~0u);
void moeGemmQ6(Operations &ops, TensorStore &store, const Tensor &aq,
               const Tensor &as, const MoeQ6 &w, const Tensor &plan,
               const Tensor &C, const Tensor &D, const MoePlan &layout,
               uint32_t N, uint32_t K, uint32_t scaleAStride, uint32_t fusion,
               uint32_t eBase = 0, uint32_t eCount = ~0u);

// ---- QSA sparse attention (qwen4exp full-attention layers) ----

/// Quantized KV rows of `bits` (4 or 8) bits per value, blocks of 32 with an
/// fp16 scale: values [rows, D * bits / 8] Int8, scales [rows, D / 32]
/// Float16, row = pos * nKv + head.
struct QuantKv {
  Tensor kq, ks, vq, vs;
  uint32_t bits = 4;
};

/// Rope settings: NeoX pairs over the first ropeDims dims (attention heads:
/// pairs (j, j + 128) of the permuted 256-dim head).
struct Qw4Rope {
  uint32_t dims = 64;
  float log2Base = 0.0f;
};

/// K (roped) and V of T tokens at positions pos[t] into the cache; K / V rows
/// at columns kOff / vOff of src (row stride srcStride).
void kvWrite(Operations &ops, TensorStore &store, const Tensor &src,
             const Tensor &pos, const QuantKv &kv, uint32_t T, uint32_t nKv,
             uint32_t srcStride, uint32_t kOff, uint32_t vOff,
             const Qw4Rope &rope);

/// Pool the 4-token blocks completed by tokens [pos[0], pos[0] + T) into
/// pooled (fp16 [maxBlocks, 128]); raw keys krow [T, ldk], earlier ones from
/// carry [4, 128]. Then idxCarry saves the trailing incomplete block.
void idxPool(Operations &ops, TensorStore &store, const Tensor &krow,
             const Tensor &pos, const Tensor &w, const Tensor &carry,
             const Tensor &pooled, uint32_t T, uint32_t ldk,
             const Qw4Rope &rope, float eps);
void idxCarry(Operations &ops, TensorStore &store, const Tensor &krow,
              const Tensor &pos, const Tensor &carry, uint32_t T, uint32_t ldk);

/// Indexer queries: fp16 [T, nHeads, 128] = rope(rmsnorm(q) * w).
void idxQ(Operations &ops, TensorStore &store, const Tensor &q,
          const Tensor &pos, const Tensor &w, const Tensor &out, uint32_t T,
          uint32_t ldq, uint32_t nHeads, const Qw4Rope &rope, float eps);

/// Scores S [rows, ldS] of queries [rowOff, rowOff + rows) against pooled
/// blocks [0, nBlocks) (only b < nv(t) are written).
void idxScore(Operations &ops, TensorStore &store, const Tensor &qh,
              const Tensor &pooled, const Tensor &pos, const Tensor &S,
              uint32_t rows, uint32_t rowOff, uint32_t nHeads, uint32_t ldS,
              uint32_t nBlocks, float scale);

/// Selected block ids (ascending) into sel rows [rowOff, rowOff + rows).
void idxTopK(Operations &ops, TensorStore &store, const Tensor &S,
             const Tensor &pos, const Tensor &sel, uint32_t rows,
             uint32_t rowOff, uint32_t ldS, uint32_t K);

/// QSA attention of T queries (q rows of qsrc, stride qStride) into out
/// [T, nKv * 8 * 256] (nSplit == 1), or split partials into `out`
/// [nSplit * T * nHeads, 260] for attnCombine.
void sparseAttn(Operations &ops, TensorStore &store, const Tensor &qsrc,
                const Tensor &pos, const QuantKv &kv, const Tensor &sel,
                const Tensor &out, uint32_t T, uint32_t nKv, uint32_t qStride,
                uint32_t outStride, uint32_t K, uint32_t nSplit,
                const Qw4Rope &rope, float scale);

/// sparseAttn (nSplit == 1) on tensor cores; q4 KV cache only, outStride a
/// multiple of 4.
void sparseAttnMma(Operations &ops, TensorStore &store, const Tensor &qsrc,
                   const Tensor &pos, const QuantKv &kv, const Tensor &sel,
                   const Tensor &out, uint32_t T, uint32_t nKv,
                   uint32_t qStride, uint32_t outStride, uint32_t K,
                   const Qw4Rope &rope, float scale);
void attnCombine(Operations &ops, TensorStore &store, const Tensor &part,
                 const Tensor &out, uint32_t T, uint32_t nHeads,
                 uint32_t nSplit, uint32_t outStride);

// ---- MTP speculative decoding helpers ----

/// MTP head input: out [T * hc, 2D] rows [rmsnorm(e[t]) * enorm ;
/// rmsnorm(h[t][s]) * hnorm[s]] for embeddings e [T, D], residuals h
/// [T, hc * D].
void mtpIn(Operations &ops, TensorStore &store, const Tensor &e,
           const Tensor &h, const Tensor &enorm, const Tensor &hnorm,
           const Tensor &out, uint32_t T, uint32_t hc, uint32_t D, float eps);

/// dst[dstOff + i] = src[srcOff + r * rowStride + i], i < n, with r = sel[0]
/// (UInt32 buffer, read at run time) when sel is given, else 0.
void copy(Operations &ops, TensorStore &store, const Tensor &src,
          const Tensor &dst, uint32_t n, uint32_t srcOff = 0,
          uint32_t dstOff = 0, const Tensor &sel = {},
          uint32_t rowStride = 0);

/// dst[0, bytes) = src[srcOffset, srcOffset + bytes) (multiples of 16).
void stage(Operations &ops, TensorStore &store, const Tensor &src,
           const Tensor &dst, size_t bytes, size_t srcOffset = 0);

/// out[r] = argmax of x[r][0, n) (row stride ld), out UInt32 [rows].
void argmaxRows(Operations &ops, TensorStore &store, const Tensor &x,
                const Tensor &out, uint32_t rows, uint32_t n, uint32_t ld);

} // namespace qw4
} // namespace cut
