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
               uint32_t N, uint32_t K, uint32_t scaleAStride, uint32_t fusion);
void moeGemmQ6(Operations &ops, TensorStore &store, const Tensor &aq,
               const Tensor &as, const MoeQ6 &w, const Tensor &plan,
               const Tensor &C, const Tensor &D, const MoePlan &layout,
               uint32_t N, uint32_t K, uint32_t scaleAStride, uint32_t fusion);


} // namespace qw4
} // namespace cut
