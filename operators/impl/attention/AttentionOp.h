#pragma once

#include "OpNode.h"

namespace cut {

/// Writes a 1D vector into a specific row of a 2D cache buffer (in-place).
/// Must be dispatched directly (not graph-recorded) since it modifies
/// the cache buffer in place.
class CacheWriteOpNode : public OpNode {
public:
  CacheWriteOpNode(TensorStore &store,
                   const Tensor &newData,
                   const Tensor &runtimeParams,
                   const Tensor &cache,
                   std::optional<uint32_t> spec = {});

  DataType outputDtype() const override;
  std::optional<std::vector<uint32_t>> shader() const override;
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;

private:
  DataType dtype_;
  uint32_t kvDim_;
  uint32_t alignedKvDim_;
};

/// Computes scaled dot-product attention with GQA (grouped query attention).
/// Takes Q [nHeads * headDim], K_cache [maxSeqLen, kvDim],
/// V_cache [maxSeqLen, kvDim] and produces output [nHeads * headDim].
class AttentionOpNode : public OpNode {
public:
  AttentionOpNode(TensorStore &store,
                  const Tensor &q,
                  const Tensor &kCache,
                  const Tensor &vCache,
                  const Tensor &runtimeParams,
                  uint32_t nHeads,
                  uint32_t nKvHeads,
                  uint32_t headDim,
                  const Tensor &preallocOutput = {},
                  std::optional<uint32_t> spec = {});

  DataType outputDtype() const override;
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override;
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;

private:
  DataType dtype_;
  uint32_t nHeads_;
  uint32_t nKvHeads_;
  uint32_t headDim_;
  uint32_t kvDim_;
  uint32_t alignedKvDim_;
  uint32_t nRep_;
  float scale_;
  std::vector<uint32_t> outShape_;
};

/// Fused RoPE + CacheWrite + Attention in a single dispatch.
/// Saves 4 dispatches per layer (2 RoPE + 2 CacheWrite).
/// Inputs: q [nHeads*headDim], k [kvDim], v [kvDim],
///         kCache, vCache, runtimeParams, cosTable, sinTable.
class FusedAttentionOpNode : public OpNode {
public:
  FusedAttentionOpNode(TensorStore &store,
                       const Tensor &q,
                       const Tensor &k,
                       const Tensor &v,
                       const Tensor &kCache,
                       const Tensor &vCache,
                       const Tensor &runtimeParams,
                       const Tensor &cosTable,
                       const Tensor &sinTable,
                       uint32_t nHeads,
                       uint32_t nKvHeads,
                       uint32_t headDim,
                       const Tensor &preallocOutput = {},
                       std::optional<uint32_t> spec = {});

  DataType outputDtype() const override;
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override;
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;

private:
  DataType dtype_;
  uint32_t nHeads_;
  uint32_t nKvHeads_;
  uint32_t headDim_;
  uint32_t kvDim_;
  uint32_t alignedKvDim_;
  uint32_t nRep_;
  float scale_;
  std::vector<uint32_t> outShape_;
};

/// Batched fused attention for prefill: processes N tokens in one dispatch.
/// Inputs: q [N, qStride], k [N, kStride], v [N, vStride],
///         kCache, vCache, posBuffer [N], cosTable, sinTable.
/// Output: [N, nHeads * headDim].
/// Batched K/V cache write for prefill: writes N tokens' K/V to cache
/// positions read from `positions` ([N] uint buffer), applying RoPE to K.
/// Designed to be paired with BatchedAttentionReadCacheOpNode — the Vulkan
/// barrier between the two dispatches ensures cache writes are visible to
/// the attention reads (which fixes the cross-workgroup race in the
/// single-dispatch BatchedFusedAttention).
class BatchedKVCacheWriteOpNode : public OpNode {
public:
  BatchedKVCacheWriteOpNode(TensorStore &store,
                            const Tensor &k,
                            const Tensor &v,
                            const Tensor &kCache,
                            const Tensor &vCache,
                            const Tensor &positions,
                            const Tensor &cosTable,
                            const Tensor &sinTable,
                            uint32_t batchSize,
                            uint32_t nKvHeads,
                            uint32_t headDim,
                            uint32_t kStride,
                            uint32_t vStride,
                            uint32_t kOffset,
                            uint32_t vOffset,
                            std::optional<uint32_t> spec = {});

  DataType outputDtype() const override;
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override;
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;

private:
  DataType dtype_;
  uint32_t batchSize_;
  uint32_t kvDim_;
  uint32_t alignedKvDim_;
  uint32_t headDim_;
  uint32_t halfDim_;
  uint32_t kStride_, vStride_;
  uint32_t kOffset_, vOffset_;
};

/// Decode-time fused RoPE(q) + RoPE(k) + K/V cache row write (one dispatch,
/// single token). Attention stays a separate dispatch, so cache writes are
/// visible via the inter-dispatch barrier (unlike the retired FusedAttention,
/// which relied on cross-workgroup visibility within one dispatch).
class FusedRoPEKVWriteOpNode : public OpNode {
public:
  FusedRoPEKVWriteOpNode(TensorStore &store,
                         const Tensor &q,
                         const Tensor &k,
                         const Tensor &v,
                         const Tensor &runtimeParams,
                         const Tensor &cosTable,
                         const Tensor &sinTable,
                         const Tensor &kCache,
                         const Tensor &vCache,
                         uint32_t headDim,
                         std::optional<uint32_t> spec = {});

  DataType outputDtype() const override;
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override;
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;

private:
  DataType cacheDtype_;
  uint32_t qDim_;
  uint32_t kvDim_;
  uint32_t headDim_;
  uint32_t halfDim_;
  uint32_t alignedKvDim_;
};

/// Batched attention for prefill, reading from a pre-populated K/V cache.
/// Pair with BatchedKVCacheWriteOpNode. Applies RoPE to Q inline.
class BatchedAttentionReadCacheOpNode : public OpNode {
public:
  BatchedAttentionReadCacheOpNode(TensorStore &store,
                                  const Tensor &q,
                                  const Tensor &kCache,
                                  const Tensor &vCache,
                                  const Tensor &positions,
                                  const Tensor &cosTable,
                                  const Tensor &sinTable,
                                  uint32_t batchSize,
                                  uint32_t nHeads,
                                  uint32_t nKvHeads,
                                  uint32_t headDim,
                                  uint32_t qStride,
                                  uint32_t qOffset,
                                  const Tensor &preallocOutput = {},
                                  std::optional<uint32_t> spec = {});

  DataType outputDtype() const override;
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override;
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override;

private:
  DataType dtype_;
  uint32_t batchSize_;
  uint32_t nHeads_;
  uint32_t nKvHeads_;
  uint32_t headDim_;
  uint32_t alignedKvDim_;
  uint32_t nRep_;
  float scale_;
  uint32_t halfDim_;
  uint32_t qStride_, qOffset_;
  std::vector<uint32_t> outShape_;
  /// Runs the tensor-core BatchedFlashAttention kernel (CUDA sm_80+, Float16
  /// cache, supported head geometry) instead of the scalar one.
  bool flash_ = false;
  /// Tokens per flash workgroup: 16 per warp, 4 warps shared by nRep heads.
  uint32_t flashTokens() const { return 16u * (4u / nRep_); }
};

class BatchedFusedAttentionOpNode : public OpNode {
public:
  BatchedFusedAttentionOpNode(TensorStore &store,
                              const Tensor &q,
                              const Tensor &k,
                              const Tensor &v,
                              const Tensor &kCache,
                              const Tensor &vCache,
                              const Tensor &posBuffer,
                              const Tensor &cosTable,
                              const Tensor &sinTable,
                              uint32_t batchSize,
                              uint32_t nHeads,
                              uint32_t nKvHeads,
                              uint32_t headDim,
                              uint32_t qStride,
                              uint32_t kStride,
                              uint32_t vStride,
                              uint32_t qOffset,
                              uint32_t kOffset,
                              uint32_t vOffset,
                              const Tensor &preallocOutput = {},
                              std::optional<uint32_t> spec = {});

  DataType outputDtype() const override;
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override;
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;

private:
  DataType dtype_;
  uint32_t batchSize_;
  uint32_t nHeads_;
  uint32_t nKvHeads_;
  uint32_t headDim_;
  uint32_t kvDim_;
  uint32_t alignedKvDim_;
  uint32_t nRep_;
  float scale_;
  uint32_t qStride_, kStride_, vStride_;
  uint32_t qOffset_, kOffset_, vOffset_;
  std::vector<uint32_t> outShape_;
};

/// Fused non-causal multi-head attention for DiT models (no cache, no RoPE,
/// no masking, nKvHeads == nHeads). One workgroup per (query row, head) with
/// online softmax — no [sq, skv] score matrix is materialized.
class DiTAttentionOpNode : public OpNode {
public:
  DiTAttentionOpNode(TensorStore &store,
                     const Tensor &q,
                     const Tensor &k,
                     const Tensor &v,
                     uint32_t nHeads,
                     uint32_t headDim,
                     float scale,
                     std::optional<uint32_t> spec = {});

  DataType outputDtype() const override;
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override;
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;

private:
  DataType dtype_; // shared q/k/v input dtype (Float32 or Float16)
  uint32_t sq_, skv_, nHeads_, headDim_;
  uint32_t strideQ_, strideKV_, strideO_;
  float scale_;
  std::vector<uint32_t> outShape_;
};

// ============================================================================
// Gated DeltaNet linear attention (Qwen3.5 / Qwen3-Next) and helpers. All are
// Float32-only and read their inputs in place from fused projection outputs
// through explicit row strides / column offsets, so no slices are copied.
// ============================================================================

/// Causal depthwise conv1d (kernel size 4) over a rolling per-channel state,
/// followed by SiLU. Walks nTokens in order and leaves the last 3 inputs in
/// `state` ([3, channels]). Output: [nTokens, channels].
class SsmConvOpNode : public OpNode {
public:
  SsmConvOpNode(TensorStore &store,
                const Tensor &x,
                const Tensor &weight,
                const Tensor &state,
                uint32_t nTokens,
                uint32_t xStride,
                uint32_t xOffset,
                const Tensor &preallocOutput = {},
                bool parallel = false,
                std::optional<uint32_t> spec = {});

  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(parallel_ ? 8 : 1); }
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override {
    return parallel_ ? "SsmConvPar" : "SsmConv";
  }

private:
  uint32_t nTokens_, channels_, xStride_, xOffset_, wStride_, outStride_;
  // parallel: the prefill kernel (all tokens at once, state NOT advanced;
  // follow with SsmConvStateOpNode).
  bool parallel_;
};

/// Advances SsmConv's rolling state ([3, channels], in place) past nTokens
/// inputs read like SsmConv's x. Pairs with the parallel SsmConvOpNode.
class SsmConvStateOpNode : public OpNode {
public:
  SsmConvStateOpNode(TensorStore &store, const Tensor &x, const Tensor &state,
                     uint32_t nTokens, uint32_t xStride, uint32_t xOffset);
  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(9); }
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override { return "SsmConvState"; }

private:
  uint32_t nTokens_, channels_, xStride_, xOffset_, stateStride_;
};

/// Fused Gated DeltaNet over nTokens: q/k L2-norm, decay/beta gates,
/// delta-rule update of `state` ([nVHeads, 128, 128]) and gated RMSNorm.
/// qkv is the SsmConv output; proj holds z / beta / alpha at the given column
/// offsets. Head size is fixed at 128. Output: [nTokens, nVHeads * 128].
class GatedDeltaNetOpNode : public OpNode {
public:
  GatedDeltaNetOpNode(TensorStore &store,
                      const Tensor &qkv,
                      const Tensor &proj,
                      const Tensor &ssmA,
                      const Tensor &dtBias,
                      const Tensor &normWeight,
                      const Tensor &state,
                      uint32_t nTokens,
                      uint32_t nKHeads,
                      uint32_t nVHeads,
                      uint32_t qkvStride,
                      uint32_t projStride,
                      uint32_t zOffset,
                      uint32_t betaOffset,
                      uint32_t alphaOffset,
                      float eps,
                      const Tensor &preallocOutput = {},
                      std::optional<uint32_t> spec = {});

  /// Output gate sigmoid(z) instead of silu(z) (qwen4exp).
  void setSigmoidGate(bool on) { gateKind_ = on ? 1u : 0u; }

  static constexpr uint32_t kHeadDim = 128;

  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(2); }
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override { return "GatedDeltaNet"; }

private:
  uint32_t gateKind_ = 0;
  uint32_t nTokens_, nKHeads_, nVHeads_, qkvStride_, projStride_;
  uint32_t zOffset_, betaOffset_, alphaOffset_, outStride_;
  float eps_;
};

/// Split-K ("flash-decoding") single-token attention: AttentionSplitOpNode
/// scores nSplit() run-time-sized chunks of each head's cache in parallel,
/// AttentionCombineOpNode merges them. Same semantics as AttentionOpNode
/// (reads seqLen from runtimeParams[1], so cached command buffers stay valid).
/// A workgroup serves up to kMaxGroup query heads that share a KV head, so
/// GQA models read each K/V row once per group rather than once per head.
class AttentionSplitOpNode : public OpNode {
public:
  static constexpr uint32_t kMaxGroup = 4;
  /// Workgroups to aim for: enough to fill a large GPU at any context
  /// length (chunks of a short context are simply empty).
  static constexpr uint32_t kTargetGroups = 256;
  /// Upper bound on nSplit() (MAX_SPLIT in AttentionCombine.cu).
  static constexpr uint32_t kMaxSplits = 64;
  AttentionSplitOpNode(TensorStore &store, const Tensor &q, const Tensor &kCache,
                       const Tensor &vCache, const Tensor &runtimeParams,
                       uint32_t nHeads, uint32_t nKvHeads, uint32_t headDim);
  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override;
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override { return "AttentionSplit"; }
  /// Chunks per head (the partials AttentionCombineOpNode merges).
  uint32_t nSplit() const { return nSplit_; }

private:
  DataType cacheDtype_;
  uint32_t nHeads_, nKvHeads_, headDim_, alignedKvDim_;
  uint32_t group_ = 1, nSplit_ = 8;
};

class AttentionCombineOpNode : public OpNode {
public:
  AttentionCombineOpNode(TensorStore &store,
                         const Tensor &partial,
                         uint32_t nHeads,
                         uint32_t headDim,
                         uint32_t nSplit,
                         const Tensor &preallocOutput = {});
  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(11); }
  std::vector<uint32_t> outputShape() const override { return {nHeads_ * headDim_}; }
  ThreadSize dispatchSize() const override { return {nHeads_ * 256, 1, 1}; }
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override { return "AttentionCombine"; }

private:
  uint32_t nHeads_, headDim_, nSplit_;
};

/// Gated DeltaNet prefill path (N >= GatedDeltaNetOpNode's fused path's
/// sweet spot): GdnPrep normalizes q/k for all tokens, GdnScan runs the
/// recurrence without block synchronization (4 lanes per state column),
/// GdnGatedNorm applies the gated RMSNorm in place. Same math as the fused
/// GatedDeltaNetOpNode.
class GdnPrepOpNode : public OpNode {
public:
  GdnPrepOpNode(TensorStore &store, const Tensor &qkv, uint32_t nTokens,
                uint32_t nKHeads, uint32_t qkvStride, float eps);
  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(5); }
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override { return "GdnPrep"; }

private:
  uint32_t nTokens_, nKHeads_, qkvStride_;
  float eps_;
};

class GdnScanOpNode : public OpNode {
public:
  GdnScanOpNode(TensorStore &store, const Tensor &qkv, const Tensor &qk,
                const Tensor &proj, const Tensor &ssmA, const Tensor &dtBias,
                const Tensor &state, const Tensor &out, uint32_t nTokens,
                uint32_t nKHeads, uint32_t nVHeads, uint32_t qkvStride,
                uint32_t projStride, uint32_t betaOffset, uint32_t alphaOffset);
  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(6); }
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override { return "GdnScan"; }

private:
  uint32_t nTokens_, nKHeads_, nVHeads_, qkvStride_, projStride_;
  uint32_t betaOffset_, alphaOffset_;
};

class GdnGatedNormOpNode : public OpNode {
public:
  GdnGatedNormOpNode(TensorStore &store, const Tensor &proj,
                     const Tensor &normWeight, const Tensor &out,
                     uint32_t nTokens, uint32_t nVHeads, uint32_t projStride,
                     uint32_t zOffset, float eps);
  /// Output gate sigmoid(z) instead of silu(z) (qwen4exp).
  void setSigmoidGate(bool on) { gateKind_ = on ? 1u : 0u; }
  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(7); }
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override { return "GdnGatedNorm"; }

private:
  uint32_t gateKind_ = 0;
  uint32_t nTokens_, nVHeads_, projStride_, zOffset_;
  float eps_;
};

/// In-place per-head RMSNorm with a weight shared by all heads (QK-norm),
/// over nHeads heads of headDim elements starting at column colOffset of each
/// of nRows rows (row stride rowStride) in `data`.
class HeadRMSNormOpNode : public OpNode {
public:
  HeadRMSNormOpNode(TensorStore &store,
                    const Tensor &data,
                    const Tensor &weight,
                    uint32_t nRows,
                    uint32_t nHeads,
                    uint32_t headDim,
                    uint32_t rowStride,
                    uint32_t colOffset,
                    float eps,
                    std::optional<uint32_t> spec = {});

  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(3); }
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override { return "HeadRMSNorm"; }

private:
  uint32_t nRows_, nHeads_, headDim_, rowStride_, colOffset_;
  float eps_;
};

/// In-place data[r][c] *= sigmoid(gate[r * gateStride + gateOffset + c]) for
/// c < width over nRows rows (data row stride dataStride).
class SigmoidGateMulOpNode : public OpNode {
public:
  SigmoidGateMulOpNode(TensorStore &store,
                       const Tensor &data,
                       const Tensor &gate,
                       uint32_t nRows,
                       uint32_t width,
                       uint32_t dataStride,
                       uint32_t gateStride,
                       uint32_t gateOffset,
                       std::optional<uint32_t> spec = {});

  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(4); }
  std::vector<uint32_t> outputShape() const override;
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override { return "SigmoidGateMul"; }

private:
  uint32_t nRows_, width_, dataStride_, gateStride_, gateOffset_;
};

} // namespace cut
