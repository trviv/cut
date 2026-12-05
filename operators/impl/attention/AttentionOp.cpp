#include "AttentionOp.h"
#include "AttentionShaders.generated.h"
#include "TensorStore.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace cut {

// --- CacheWriteOpNode ---

CacheWriteOpNode::CacheWriteOpNode(TensorStore &store,
                                   const Tensor &newData,
                                   const Tensor &runtimeParams,
                                   const Tensor &cache,
                                   std::optional<uint32_t> spec)
    : OpNode(CacheWrite, store, spec) {
  const auto &cacheBuf = store.getTensor(cache);
  dtype_ = cacheBuf.getDtype();

  auto cacheShape = cacheBuf.getShape();
  kvDim_ = cacheShape.back();
  alignedKvDim_ = (kvDim_ + 3) & ~static_cast<uint32_t>(3);

  inputs_ = {newData, runtimeParams};
  // In-place: output IS the cache buffer
  output_ = cache;
}

DataType CacheWriteOpNode::outputDtype() const {
  return dtype_;
}

std::optional<std::vector<uint32_t>> CacheWriteOpNode::shader() const {
  return compiledCacheWrite(dtype_, dtype_);
}

std::vector<uint32_t> CacheWriteOpNode::outputShape() const {
  return store_->getTensor(output_).getShape();
}

ThreadSize CacheWriteOpNode::dispatchSize() const {
  uint32_t gridX = ((kvDim_ + 255) / 256) * 256;
  return {gridX, 1, 1};
}

std::vector<uint8_t> CacheWriteOpNode::pushConstants() const {
  struct PushConstants {
    uint32_t kvDim;
    uint32_t alignedKvDim;
  } pc{kvDim_, alignedKvDim_};
  return toBytes(pc);
}

// --- AttentionOpNode ---

AttentionOpNode::AttentionOpNode(TensorStore &store,
                                 const Tensor &q,
                                 const Tensor &kCache,
                                 const Tensor &vCache,
                                 const Tensor &runtimeParams,
                                 uint32_t nHeads,
                                 uint32_t nKvHeads,
                                 uint32_t headDim,
                                 const Tensor &preallocOutput,
                                 std::optional<uint32_t> spec)
    : OpNode(Attention, store, spec) {
  // The kernels stage one head of Q in a 256-float shared array and use one
  // thread per head element.
  if (headDim > 256) {
    throw std::runtime_error("Attention: headDim must be <= 256");
  }
  // Shader variant selected by cache dtype (F16 cache = F16 shader with
  // mixed-precision: Q/output remain F32, only cache reads are F16).
  dtype_ = store.getTensor(kCache).getDtype();
  nHeads_ = nHeads;
  nKvHeads_ = nKvHeads;
  headDim_ = headDim;
  kvDim_ = nKvHeads * headDim;
  alignedKvDim_ = (kvDim_ + 3) & ~static_cast<uint32_t>(3);
  nRep_ = nHeads / nKvHeads;
  scale_ = 1.0f / std::sqrt(static_cast<float>(headDim));

  outShape_ = {nHeads * headDim};

  // Output is always Float32 (attention accumulates in full precision)
  auto outDtype = store.getTensor(q).getDtype();
  inputs_ = {q, kCache, vCache, runtimeParams};
  output_ = preallocOutput ? preallocOutput
                           : store.createTensorEmpty(outShape_, outDtype);
}

DataType AttentionOpNode::outputDtype() const {
  // Output dtype matches Q (Float32), not cache dtype
  return store_->getTensor(output_).getDtype();
}

std::optional<std::vector<uint32_t>> AttentionOpNode::shader() const {
  return compiledAttention(dtype_, dtype_);
}

size_t AttentionOpNode::shaderKey() const {
  // The shader is compiled per cache dtype (F16 vs F32 cache), which is
  // not the output dtype — mix it in to avoid pipeline-cache collisions.
  return OpNode::shaderKey() | ((static_cast<size_t>(dtype_) & 0xF) << 56);
}

std::vector<uint32_t> AttentionOpNode::outputShape() const {
  return outShape_;
}

ThreadSize AttentionOpNode::dispatchSize() const {
  // One workgroup of 256 threads per attention head
  return {nHeads_ * 256, 1, 1};
}

std::vector<uint8_t> AttentionOpNode::pushConstants() const {
  struct PushConstants {
    uint32_t nHeads;
    uint32_t nKvHeads;
    uint32_t headDim;
    uint32_t kvDim;
    uint32_t alignedKvDim;
    uint32_t nRep;
    float scale;
  } pc{nHeads_, nKvHeads_, headDim_, kvDim_, alignedKvDim_, nRep_, scale_};
  return toBytes(pc);
}

// --- FusedAttentionOpNode ---

FusedAttentionOpNode::FusedAttentionOpNode(TensorStore &store,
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
                                           const Tensor &preallocOutput,
                                           std::optional<uint32_t> spec)
    : OpNode(FusedAttention, store, spec) {
  // Shader variant selected by cache dtype (F16 cache = F16 shader).
  dtype_ = store.getTensor(kCache).getDtype();
  nHeads_ = nHeads;
  nKvHeads_ = nKvHeads;
  headDim_ = headDim;
  kvDim_ = nKvHeads * headDim;
  alignedKvDim_ = (kvDim_ + 3) & ~static_cast<uint32_t>(3);
  nRep_ = nHeads / nKvHeads;
  scale_ = 1.0f / std::sqrt(static_cast<float>(headDim));

  outShape_ = {nHeads * headDim};

  // Output is always Float32 (attention accumulates in full precision)
  auto outDtype = store.getTensor(q).getDtype();
  // Order: q, k, v, kCache, vCache, runtimeParams, cosTable, sinTable
  inputs_ = {q, k, v, kCache, vCache, runtimeParams, cosTable, sinTable};
  output_ = preallocOutput ? preallocOutput
                           : store.createTensorEmpty(outShape_, outDtype);
}

DataType FusedAttentionOpNode::outputDtype() const {
  return store_->getTensor(output_).getDtype();
}

std::optional<std::vector<uint32_t>> FusedAttentionOpNode::shader() const {
  return compiledFusedAttention(dtype_, dtype_);
}

size_t FusedAttentionOpNode::shaderKey() const {
  // Shader compiled per cache dtype (see AttentionOpNode::shaderKey).
  return OpNode::shaderKey() | ((static_cast<size_t>(dtype_) & 0xF) << 56);
}

std::vector<uint32_t> FusedAttentionOpNode::outputShape() const {
  return outShape_;
}

ThreadSize FusedAttentionOpNode::dispatchSize() const {
  return {nHeads_ * 256, 1, 1};
}

std::vector<uint8_t> FusedAttentionOpNode::pushConstants() const {
  struct PushConstants {
    uint32_t nHeads;
    uint32_t nKvHeads;
    uint32_t headDim;
    uint32_t kvDim;
    uint32_t alignedKvDim;
    uint32_t nRep;
    float scale;
    uint32_t halfDim; // headDim / 2 for RoPE
  } pc{nHeads_,       nKvHeads_, headDim_, kvDim_,
       alignedKvDim_, nRep_,     scale_,   headDim_ / 2};
  return toBytes(pc);
}

// --- BatchedFusedAttentionOpNode ---

BatchedFusedAttentionOpNode::BatchedFusedAttentionOpNode(
    TensorStore &store,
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
    const Tensor &preallocOutput,
    std::optional<uint32_t> spec)
    : OpNode(BatchedFusedAttention, store, spec) {
  dtype_ = store.getTensor(kCache).getDtype();
  batchSize_ = batchSize;
  nHeads_ = nHeads;
  nKvHeads_ = nKvHeads;
  headDim_ = headDim;
  kvDim_ = nKvHeads * headDim;
  alignedKvDim_ = (kvDim_ + 3) & ~static_cast<uint32_t>(3);
  nRep_ = nHeads / nKvHeads;
  scale_ = 1.0f / std::sqrt(static_cast<float>(headDim));
  qStride_ = qStride;
  kStride_ = kStride;
  vStride_ = vStride;
  qOffset_ = qOffset;
  kOffset_ = kOffset;
  vOffset_ = vOffset;

  outShape_ = {batchSize, nHeads * headDim};

  auto outDtype = store.getTensor(q).getDtype();
  inputs_ = {q, k, v, kCache, vCache, posBuffer, cosTable, sinTable};
  output_ = preallocOutput ? preallocOutput
                           : store.createTensorEmpty(outShape_, outDtype);
}

DataType BatchedFusedAttentionOpNode::outputDtype() const {
  return store_->getTensor(output_).getDtype();
}

std::optional<std::vector<uint32_t>>
BatchedFusedAttentionOpNode::shader() const {
  return compiledBatchedFusedAttention(dtype_, dtype_);
}

size_t BatchedFusedAttentionOpNode::shaderKey() const {
  // Shader compiled per cache dtype (see AttentionOpNode::shaderKey).
  return OpNode::shaderKey() | ((static_cast<size_t>(dtype_) & 0xF) << 56);
}

std::vector<uint32_t> BatchedFusedAttentionOpNode::outputShape() const {
  return outShape_;
}

ThreadSize BatchedFusedAttentionOpNode::dispatchSize() const {
  // X = nHeads workgroups (one per head), Y = batchSize (one per token)
  return {nHeads_ * 256, batchSize_, 1};
}

std::vector<uint8_t> BatchedFusedAttentionOpNode::pushConstants() const {
  struct PushConstants {
    uint32_t batchSize;
    uint32_t nHeads;
    uint32_t nKvHeads;
    uint32_t headDim;
    uint32_t kvDim;
    uint32_t alignedKvDim;
    uint32_t nRep;
    float scale;
    uint32_t halfDim;
    uint32_t qStride;
    uint32_t kStride;
    uint32_t vStride;
    uint32_t qOffset;
    uint32_t kOffset;
    uint32_t vOffset;
  } pc{batchSize_,    nHeads_,  nKvHeads_, headDim_,     kvDim_,
       alignedKvDim_, nRep_,    scale_,    headDim_ / 2, qStride_,
       kStride_,      vStride_, qOffset_,  kOffset_,     vOffset_};
  return toBytes(pc);
}

// --- BatchedKVCacheWriteOpNode ---

BatchedKVCacheWriteOpNode::BatchedKVCacheWriteOpNode(
    TensorStore &store,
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
    std::optional<uint32_t> spec)
    : OpNode(CacheWrite, store, spec) {
  dtype_ = store.getTensor(kCache).getDtype();
  batchSize_ = batchSize;
  headDim_ = headDim;
  halfDim_ = headDim / 2;
  kvDim_ = nKvHeads * headDim;
  alignedKvDim_ = (kvDim_ + 3) & ~static_cast<uint32_t>(3);
  kStride_ = kStride;
  vStride_ = vStride;
  kOffset_ = kOffset;
  vOffset_ = vOffset;

  inputs_ = {k, v, kCache, vCache, positions, cosTable, sinTable};
  // No fresh output: writes into the supplied caches. Use kCache as the
  // "output" handle for the runtime's barrier tracker — both kCache and
  // vCache get RWStructuredBuffer access in the shader, so any subsequent
  // dispatch reading either of them will see the writes.
  output_ = kCache;
}

DataType BatchedKVCacheWriteOpNode::outputDtype() const {
  return dtype_;
}

std::optional<std::vector<uint32_t>>
BatchedKVCacheWriteOpNode::shader() const {
  return compiledBatchedKVCacheWrite(dtype_, dtype_);
}

size_t BatchedKVCacheWriteOpNode::shaderKey() const {
  // Avoid collision with CacheWriteOpNode (same OperatorEnum::CacheWrite).
  return OpNode::shaderKey() | (size_t{1} << 33);
}

std::vector<uint32_t> BatchedKVCacheWriteOpNode::outputShape() const {
  return store_->getTensor(output_).getShape();
}

ThreadSize BatchedKVCacheWriteOpNode::dispatchSize() const {
  // One workgroup of 256 threads per token; threads collaborate on writing
  // the row (K with RoPE + V).
  return {256, batchSize_, 1};
}

std::vector<uint8_t> BatchedKVCacheWriteOpNode::pushConstants() const {
  struct PushConstants {
    uint32_t batchSize;
    uint32_t kvDim;
    uint32_t alignedKvDim;
    uint32_t headDim;
    uint32_t halfDim;
    uint32_t kStride;
    uint32_t vStride;
    uint32_t kOffset;
    uint32_t vOffset;
  } pc{batchSize_,    kvDim_,    alignedKvDim_, headDim_, halfDim_,
       kStride_,      vStride_,  kOffset_,      vOffset_};
  return toBytes(pc);
}

// --- BatchedAttentionReadCacheOpNode ---

BatchedAttentionReadCacheOpNode::BatchedAttentionReadCacheOpNode(
    TensorStore &store,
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
    const Tensor &preallocOutput,
    std::optional<uint32_t> spec)
    : OpNode(Attention, store, spec) {
  // The kernels stage one head of Q in a 256-float shared array and use one
  // thread per head element.
  if (headDim > 256) {
    throw std::runtime_error("BatchedAttentionReadCache: headDim must be <= 256");
  }
  dtype_ = store.getTensor(kCache).getDtype();
  batchSize_ = batchSize;
  nHeads_ = nHeads;
  nKvHeads_ = nKvHeads;
  headDim_ = headDim;
  alignedKvDim_ = ((nKvHeads * headDim) + 3) & ~static_cast<uint32_t>(3);
  nRep_ = nHeads / nKvHeads;
  scale_ = 1.0f / std::sqrt(static_cast<float>(headDim));
  halfDim_ = headDim / 2;
  qStride_ = qStride;
  qOffset_ = qOffset;

  outShape_ = {batchSize, nHeads * headDim};
  auto outDtype = store.getTensor(q).getDtype();
  // CUT_NO_FLASH_PREFILL=1 keeps the scalar kernel, for A/B comparisons.
  static const bool flashOff = std::getenv("CUT_NO_FLASH_PREFILL") != nullptr;
  flash_ = !flashOff && store.caps().int8Mma && dtype_ == DataType::Float16 &&
           outDtype == DataType::Float32 &&
           (headDim == 64 || headDim == 128 || headDim == 256) &&
           (nRep_ == 1 || nRep_ == 2 || nRep_ == 4) &&
           nHeads == nRep_ * nKvHeads && alignedKvDim_ % 8 == 0;
  inputs_ = {q, kCache, vCache, positions, cosTable, sinTable};
  output_ = preallocOutput ? preallocOutput
                           : store.createTensorEmpty(outShape_, outDtype);
}

DataType BatchedAttentionReadCacheOpNode::outputDtype() const {
  return store_->getTensor(output_).getDtype();
}

std::optional<std::vector<uint32_t>>
BatchedAttentionReadCacheOpNode::shader() const {
  if (flash_)
    return compiledBatchedFlashAttention(dtype_, dtype_);
  return compiledBatchedAttentionReadCache(dtype_, dtype_);
}

std::string BatchedAttentionReadCacheOpNode::displayName() const {
  return flash_ ? "FlashAttentionPrefill" : OpNode::displayName();
}

size_t BatchedAttentionReadCacheOpNode::shaderKey() const {
  // Avoid collision with AttentionOpNode (same OperatorEnum::Attention).
  // Also mix in the cache dtype the shader was compiled for (see
  // AttentionOpNode::shaderKey).
  return OpNode::shaderKey() | (size_t{1} << 34) |
         (flash_ ? (size_t{1} << 35) : 0) |
         ((static_cast<size_t>(dtype_) & 0xF) << 56);
}

std::vector<uint32_t> BatchedAttentionReadCacheOpNode::outputShape() const {
  return outShape_;
}

ThreadSize BatchedAttentionReadCacheOpNode::dispatchSize() const {
  if (flash_) {
    // X = nKvHeads workgroups of 128 threads, Y = token tiles.
    return {nKvHeads_ * 128, (batchSize_ + flashTokens() - 1) / flashTokens(), 1};
  }
  // X = nHeads workgroups, Y = batchSize workgroups. Each WG has 256 threads.
  return {nHeads_ * 256, batchSize_, 1};
}

std::vector<uint8_t> BatchedAttentionReadCacheOpNode::pushConstants() const {
  struct PushConstants {
    uint32_t batchSize;
    uint32_t nHeads;
    uint32_t nKvHeads;
    uint32_t headDim;
    uint32_t alignedKvDim;
    uint32_t nRep;
    float scale;
    uint32_t halfDim;
    uint32_t qStride;
    uint32_t qOffset;
  } pc{batchSize_,    nHeads_,  nKvHeads_, headDim_, alignedKvDim_,
       nRep_,         scale_,   halfDim_,  qStride_, qOffset_};
  return toBytes(pc);
}

// ============================================================================
// DiTAttention: fused non-causal multi-head attention (no cache, no RoPE)
// ============================================================================

DiTAttentionOpNode::DiTAttentionOpNode(TensorStore &store,
                                       const Tensor &q,
                                       const Tensor &k,
                                       const Tensor &v,
                                       uint32_t nHeads,
                                       uint32_t headDim,
                                       float scale,
                                       std::optional<uint32_t> spec)
    : OpNode(Attention, store, spec) {
  const auto &qBuf = store.getTensor(q);
  const auto &kBuf = store.getTensor(k);
  const auto &vBuf = store.getTensor(v);

  dtype_ = qBuf.getDtype();
  if (kBuf.getDtype() != dtype_ || vBuf.getDtype() != dtype_ ||
      (dtype_ != DataType::Float32 && dtype_ != DataType::Float16)) {
    throw std::runtime_error(
        "DiTAttention requires q/k/v to share dtype Float32 or Float16");
  }

  const auto qShape = qBuf.getShape();
  const auto kShape = kBuf.getShape();
  const auto vShape = vBuf.getShape();
  if (qShape.size() != 2 || kShape.size() != 2 || vShape.size() != 2) {
    throw std::runtime_error("DiTAttention requires 2D inputs");
  }

  const uint32_t qCols = qShape[1];
  if (qCols != kShape[1] || qCols != vShape[1] || qCols != nHeads * headDim) {
    throw std::runtime_error(
        "DiTAttention requires Q/K/V columns == nHeads * headDim");
  }
  if (kShape[0] != vShape[0]) {
    throw std::runtime_error("DiTAttention requires K and V row counts to match");
  }
  if (headDim > 128 || headDim % 4 != 0) {
    throw std::runtime_error(
        "DiTAttention requires headDim <= 128 and a multiple of 4 "
        "(vectorized float4 global access)");
  }

  sq_ = qShape[0];
  skv_ = kShape[0];
  nHeads_ = nHeads;
  headDim_ = headDim;
  strideQ_ = (qCols + 3) & ~3u;
  strideKV_ = (kShape[1] + 3) & ~3u;
  strideO_ = strideQ_;
  scale_ = scale;

  outShape_ = {sq_, nHeads * headDim};
  inputs_ = {q, k, v};
  output_ = store.createTensorEmpty(outShape_, DataType::Float32);
}

DataType DiTAttentionOpNode::outputDtype() const { return DataType::Float32; }

std::optional<std::vector<uint32_t>> DiTAttentionOpNode::shader() const {
  return compiledDiTAttention(dtype_, DataType::Float32);
}

size_t DiTAttentionOpNode::shaderKey() const {
  // Bits 33/34 are taken by BatchedKVCacheWrite / BatchedAttentionReadCache
  // (all these nodes share OperatorEnum Attention). Mix in the input dtype
  // the shader was compiled for (see AttentionOpNode::shaderKey).
  return OpNode::shaderKey() | (size_t{1} << 35) |
         ((static_cast<size_t>(dtype_) & 0xF) << 56);
}

std::vector<uint32_t> DiTAttentionOpNode::outputShape() const {
  return outShape_;
}

ThreadSize DiTAttentionOpNode::dispatchSize() const {
  // X = ceil(sq / 16) workgroups x 256 threads (16 query rows per workgroup),
  // Y = nHeads workgroups. Same-head workgroups are adjacent in X so each
  // head's K/V stays L2-resident.
  return {((sq_ + 15) / 16) * 256, nHeads_, 1};
}

std::vector<uint8_t> DiTAttentionOpNode::pushConstants() const {
  struct PushConstants {
    uint32_t sq;
    uint32_t skv;
    uint32_t nHeads;
    uint32_t headDim;
    uint32_t strideQ;
    uint32_t strideKV;
    uint32_t strideO;
    float scale;
  } pc{sq_, skv_, nHeads_, headDim_, strideQ_, strideKV_, strideO_, scale_};
  return toBytes(pc);
}

// --- FusedRoPEKVWriteOpNode ---

FusedRoPEKVWriteOpNode::FusedRoPEKVWriteOpNode(TensorStore &store,
                                               const Tensor &q,
                                               const Tensor &k,
                                               const Tensor &v,
                                               const Tensor &runtimeParams,
                                               const Tensor &cosTable,
                                               const Tensor &sinTable,
                                               const Tensor &kCache,
                                               const Tensor &vCache,
                                               uint32_t headDim,
                                               std::optional<uint32_t> spec)
    : OpNode(CacheWrite, store, spec) {
  cacheDtype_ = store.getTensor(kCache).getDtype();
  qDim_ = store.getTensor(q).getShape()[0];
  kvDim_ = store.getTensor(k).getShape()[0];
  headDim_ = headDim;
  halfDim_ = headDim / 2;
  alignedKvDim_ = (kvDim_ + 3) & ~static_cast<uint32_t>(3);

  inputs_ = {q, k, v, runtimeParams, cosTable, sinTable, kCache, vCache};
  // Real output: the roped Q vector. The cache writes are ordered by the
  // inter-dispatch barrier the tracker emits for this output before the
  // subsequent attention dispatch (which also reads both caches).
  output_ = store.createTensorEmpty({qDim_}, DataType::Float32);
}

DataType FusedRoPEKVWriteOpNode::outputDtype() const {
  return DataType::Float32;
}

std::optional<std::vector<uint32_t>> FusedRoPEKVWriteOpNode::shader() const {
  return compiledFusedRoPEKVWrite(cacheDtype_, cacheDtype_);
}

size_t FusedRoPEKVWriteOpNode::shaderKey() const {
  // Avoid collision with CacheWriteOpNode / BatchedKVCacheWriteOpNode
  // (same OperatorEnum::CacheWrite; BatchedKVCacheWrite salts bit 33).
  return OpNode::shaderKey() | (size_t{1} << 34);
}

std::vector<uint32_t> FusedRoPEKVWriteOpNode::outputShape() const {
  return {qDim_};
}

ThreadSize FusedRoPEKVWriteOpNode::dispatchSize() const {
  uint32_t totalWork = qDim_ + 2 * kvDim_;
  uint32_t gridX = ((totalWork + 255) / 256) * 256;
  return {gridX, 1, 1};
}

std::vector<uint8_t> FusedRoPEKVWriteOpNode::pushConstants() const {
  struct PushConstants {
    uint32_t qDim;
    uint32_t kvDim;
    uint32_t headDim;
    uint32_t halfDim;
    uint32_t alignedKvDim;
  } pc{qDim_, kvDim_, headDim_, halfDim_, alignedKvDim_};
  return toBytes(pc);
}

// ============================================================================
// Gated DeltaNet linear attention + helpers
// ============================================================================

namespace {
uint32_t alignedTo4(uint32_t v) { return (v + 3) & ~3u; }
uint32_t roundUp(uint32_t v, uint32_t m) { return (v + m - 1) / m * m; }
void requireFloat32(TensorStore &store, const Tensor &t, const char *op,
                    const char *what) {
  if (store.getTensor(t).getDtype() != DataType::Float32) {
    throw std::runtime_error(std::string(op) + ": " + what +
                             " must be Float32");
  }
}
} // namespace

// --- SsmConvOpNode ---

SsmConvOpNode::SsmConvOpNode(TensorStore &store,
                             const Tensor &x,
                             const Tensor &weight,
                             const Tensor &state,
                             uint32_t nTokens,
                             uint32_t xStride,
                             uint32_t xOffset,
                             const Tensor &preallocOutput,
                             bool parallel,
                             std::optional<uint32_t> spec)
    : OpNode(LinearAttention, store, spec), nTokens_(nTokens),
      xStride_(xStride), xOffset_(xOffset), parallel_(parallel) {
  requireFloat32(store, x, "SsmConv", "x");
  requireFloat32(store, weight, "SsmConv", "weight");
  requireFloat32(store, state, "SsmConv", "state");
  const auto wShape = store.getTensor(weight).getShape();
  const auto sShape = store.getTensor(state).getShape();
  if (wShape.size() != 2 || wShape[1] != 4) {
    throw std::runtime_error("SsmConv: weight must be [channels, 4]");
  }
  channels_ = wShape[0];
  if (sShape.size() != 2 || sShape[0] != 3 || sShape[1] != channels_) {
    throw std::runtime_error("SsmConv: state must be [3, channels]");
  }
  wStride_ = alignedTo4(wShape[1]);
  outStride_ = alignedTo4(channels_);

  inputs_ = {x, weight, state};
  output_ = preallocOutput
                ? preallocOutput
                : store.createTensorEmpty(outputShape(), DataType::Float32);
}

std::optional<std::vector<uint32_t>> SsmConvOpNode::shader() const {
  return parallel_ ? compiledSsmConvPar(DataType::Float32, DataType::Float32)
                   : compiledSsmConv(DataType::Float32, DataType::Float32);
}

std::vector<uint32_t> SsmConvOpNode::outputShape() const {
  return {nTokens_, channels_};
}

ThreadSize SsmConvOpNode::dispatchSize() const {
  return {roundUp(channels_, 256), parallel_ ? nTokens_ : 1u, 1};
}

SsmConvStateOpNode::SsmConvStateOpNode(TensorStore &store, const Tensor &x,
                                       const Tensor &state, uint32_t nTokens,
                                       uint32_t xStride, uint32_t xOffset)
    : OpNode(LinearAttention, store), nTokens_(nTokens), xStride_(xStride),
      xOffset_(xOffset) {
  const auto sShape = store.getTensor(state).getShape();
  if (sShape.size() != 2 || sShape[0] != 3) {
    throw std::runtime_error("SsmConvState: state must be [3, channels]");
  }
  channels_ = sShape[1];
  stateStride_ = alignedTo4(channels_);
  inputs_ = {x};
  output_ = state; // in place
}

std::optional<std::vector<uint32_t>> SsmConvStateOpNode::shader() const {
  return compiledSsmConvState(DataType::Float32, DataType::Float32);
}

std::vector<uint32_t> SsmConvStateOpNode::outputShape() const {
  return store_->getTensor(output_).getShape();
}

ThreadSize SsmConvStateOpNode::dispatchSize() const {
  return {roundUp(channels_, 256), 1, 1};
}

std::vector<uint8_t> SsmConvStateOpNode::pushConstants() const {
  struct {
    uint32_t nTokens, channels, xStride, xOffset, stateStride;
  } pc{nTokens_, channels_, xStride_, xOffset_, stateStride_};
  return toBytes(pc);
}

std::vector<uint8_t> SsmConvOpNode::pushConstants() const {
  struct PushConstants {
    uint32_t nTokens, channels, xStride, xOffset, wStride, outStride;
  } pc{nTokens_, channels_, xStride_, xOffset_, wStride_, outStride_};
  return toBytes(pc);
}

// --- GatedDeltaNetOpNode ---

GatedDeltaNetOpNode::GatedDeltaNetOpNode(TensorStore &store,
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
                                         const Tensor &preallocOutput,
                                         std::optional<uint32_t> spec)
    : OpNode(LinearAttention, store, spec), nTokens_(nTokens),
      nKHeads_(nKHeads), nVHeads_(nVHeads), qkvStride_(qkvStride),
      projStride_(projStride), zOffset_(zOffset), betaOffset_(betaOffset),
      alphaOffset_(alphaOffset), eps_(eps) {
  for (const Tensor *t : {&qkv, &proj, &ssmA, &dtBias, &normWeight, &state}) {
    requireFloat32(store, *t, "GatedDeltaNet", "inputs");
  }
  if (nKHeads == 0 || nVHeads % nKHeads != 0) {
    throw std::runtime_error(
        "GatedDeltaNet: value heads must be a multiple of key heads");
  }
  const auto nShape = store.getTensor(normWeight).getShape();
  if (nShape.size() != 1 || nShape[0] != kHeadDim) {
    throw std::runtime_error("GatedDeltaNet: head size must be 128");
  }
  const auto sShape = store.getTensor(state).getShape();
  if (sShape.size() != 3 || sShape[0] != nVHeads || sShape[1] != kHeadDim ||
      sShape[2] != kHeadDim) {
    throw std::runtime_error("GatedDeltaNet: state must be [nVHeads, 128, 128]");
  }
  outStride_ = nVHeads * kHeadDim;

  inputs_ = {qkv, proj, ssmA, dtBias, normWeight, state};
  output_ = preallocOutput
                ? preallocOutput
                : store.createTensorEmpty(outputShape(), DataType::Float32);
}

std::optional<std::vector<uint32_t>> GatedDeltaNetOpNode::shader() const {
  return compiledGatedDeltaNet(DataType::Float32, DataType::Float32);
}

std::vector<uint32_t> GatedDeltaNetOpNode::outputShape() const {
  return {nTokens_, nVHeads_ * kHeadDim};
}

ThreadSize GatedDeltaNetOpNode::dispatchSize() const {
  return {nVHeads_ * kHeadDim, 1, 1};
}

std::vector<uint8_t> GatedDeltaNetOpNode::pushConstants() const {
  struct PushConstants {
    uint32_t nTokens, nKHeads, qkvStride, projStride;
    uint32_t zOffset, betaOffset, alphaOffset, outStride;
    float eps, qScale;
    uint32_t gateKind;
  } pc{nTokens_,  nKHeads_,    qkvStride_,  projStride_,
       zOffset_,  betaOffset_, alphaOffset_, outStride_,
       eps_,      1.0f / std::sqrt(static_cast<float>(kHeadDim)), gateKind_};
  return toBytes(pc);
}

// --- Split-K decode attention ---

AttentionSplitOpNode::AttentionSplitOpNode(TensorStore &store, const Tensor &q,
                                           const Tensor &kCache,
                                           const Tensor &vCache,
                                           const Tensor &runtimeParams,
                                           uint32_t nHeads, uint32_t nKvHeads,
                                           uint32_t headDim)
    : OpNode(Attention, store), nHeads_(nHeads), nKvHeads_(nKvHeads),
      headDim_(headDim) {
  if (headDim > 256) {
    throw std::runtime_error("AttentionSplit: headDim must be <= 256");
  }
  if (nKvHeads == 0 || nHeads % nKvHeads != 0) {
    throw std::runtime_error(
        "AttentionSplit: nHeads must be a multiple of nKvHeads");
  }
  cacheDtype_ = store.getTensor(kCache).getDtype();
  alignedKvDim_ = alignedTo4(nKvHeads * headDim);
  // Heads per workgroup: the whole GQA group when it fits, else the largest
  // power of two dividing it.
  const uint32_t nRep = nHeads / nKvHeads;
  group_ = nRep <= kMaxGroup ? nRep
                             : (nRep % 4 == 0   ? 4
                                : nRep % 2 == 0 ? 2
                                                : 1);
  const uint32_t groups = nHeads / group_;
  nSplit_ = std::clamp<uint32_t>(kTargetGroups / groups, 8, kMaxSplits);
  inputs_ = {q, kCache, vCache, runtimeParams};
  output_ = store.createTensorEmpty(outputShape(), DataType::Float32);
}

std::optional<std::vector<uint32_t>> AttentionSplitOpNode::shader() const {
  return compiledAttentionSplit(cacheDtype_, cacheDtype_);
}

size_t AttentionSplitOpNode::shaderKey() const {
  // One kernel per KV-cache dtype (the output is Float32 either way).
  return shaderKeyWith(10) | ((static_cast<size_t>(cacheDtype_) & 0xF) << 56);
}

std::vector<uint32_t> AttentionSplitOpNode::outputShape() const {
  return {nHeads_ * nSplit_ * (headDim_ + 2)};
}

ThreadSize AttentionSplitOpNode::dispatchSize() const {
  return {nHeads_ / group_ * nSplit_ * 256, 1, 1};
}

std::vector<uint8_t> AttentionSplitOpNode::pushConstants() const {
  struct {
    uint32_t nHeads, headDim, alignedKvDim, nRep;
    float scale;
    uint32_t nSplit, group;
  } pc{nHeads_,
       headDim_,
       alignedKvDim_,
       nHeads_ / nKvHeads_,
       1.0f / std::sqrt(static_cast<float>(headDim_)),
       nSplit_,
       group_};
  return toBytes(pc);
}

AttentionCombineOpNode::AttentionCombineOpNode(TensorStore &store,
                                               const Tensor &partial,
                                               uint32_t nHeads,
                                               uint32_t headDim,
                                               uint32_t nSplit,
                                               const Tensor &preallocOutput)
    : OpNode(Attention, store), nHeads_(nHeads), headDim_(headDim),
      nSplit_(nSplit) {
  inputs_ = {partial};
  output_ = preallocOutput
                ? preallocOutput
                : store.createTensorEmpty(outputShape(), DataType::Float32);
}

std::optional<std::vector<uint32_t>> AttentionCombineOpNode::shader() const {
  return compiledAttentionCombine(DataType::Float32, DataType::Float32);
}

std::vector<uint8_t> AttentionCombineOpNode::pushConstants() const {
  struct {
    uint32_t headDim, nSplit;
  } pc{headDim_, nSplit_};
  return toBytes(pc);
}

// --- Gated DeltaNet prefill stages ---

GdnPrepOpNode::GdnPrepOpNode(TensorStore &store, const Tensor &qkv,
                             uint32_t nTokens, uint32_t nKHeads,
                             uint32_t qkvStride, float eps)
    : OpNode(LinearAttention, store), nTokens_(nTokens), nKHeads_(nKHeads),
      qkvStride_(qkvStride), eps_(eps) {
  requireFloat32(store, qkv, "GdnPrep", "qkv");
  inputs_ = {qkv};
  output_ = store.createTensorEmpty(outputShape(), DataType::Float32);
}

std::optional<std::vector<uint32_t>> GdnPrepOpNode::shader() const {
  return compiledGdnPrep(DataType::Float32, DataType::Float32);
}

std::vector<uint32_t> GdnPrepOpNode::outputShape() const {
  return {nTokens_, 2 * nKHeads_ * GatedDeltaNetOpNode::kHeadDim};
}

ThreadSize GdnPrepOpNode::dispatchSize() const {
  return {2 * nKHeads_ * GatedDeltaNetOpNode::kHeadDim, nTokens_, 1};
}

std::vector<uint8_t> GdnPrepOpNode::pushConstants() const {
  struct {
    uint32_t nKHeads, qkvStride, qkStride;
    float eps, qScale;
  } pc{nKHeads_, qkvStride_, 2 * nKHeads_ * GatedDeltaNetOpNode::kHeadDim,
       eps_,
       1.0f / std::sqrt(static_cast<float>(GatedDeltaNetOpNode::kHeadDim))};
  return toBytes(pc);
}

GdnScanOpNode::GdnScanOpNode(TensorStore &store, const Tensor &qkv,
                             const Tensor &qk, const Tensor &proj,
                             const Tensor &ssmA, const Tensor &dtBias,
                             const Tensor &state, const Tensor &out,
                             uint32_t nTokens, uint32_t nKHeads,
                             uint32_t nVHeads, uint32_t qkvStride,
                             uint32_t projStride, uint32_t betaOffset,
                             uint32_t alphaOffset)
    : OpNode(LinearAttention, store), nTokens_(nTokens), nKHeads_(nKHeads),
      nVHeads_(nVHeads), qkvStride_(qkvStride), projStride_(projStride),
      betaOffset_(betaOffset), alphaOffset_(alphaOffset) {
  inputs_ = {qkv, qk, proj, ssmA, dtBias, state};
  output_ = out;
}

std::optional<std::vector<uint32_t>> GdnScanOpNode::shader() const {
  return compiledGdnScan(DataType::Float32, DataType::Float32);
}

std::vector<uint32_t> GdnScanOpNode::outputShape() const {
  return store_->getTensor(output_).getShape();
}

ThreadSize GdnScanOpNode::dispatchSize() const {
  // 4 blocks of 128 threads per value head.
  return {nVHeads_ * 4 * 128, 1, 1};
}

std::vector<uint8_t> GdnScanOpNode::pushConstants() const {
  const uint32_t D = GatedDeltaNetOpNode::kHeadDim;
  struct {
    uint32_t nTokens, nKHeads, qkvStride, qkStride, projStride, betaOffset,
        alphaOffset, outStride;
  } pc{nTokens_,   nKHeads_,    qkvStride_, 2 * nKHeads_ * D,
       projStride_, betaOffset_, alphaOffset_, nVHeads_ * D};
  return toBytes(pc);
}

GdnGatedNormOpNode::GdnGatedNormOpNode(TensorStore &store, const Tensor &proj,
                                       const Tensor &normWeight,
                                       const Tensor &out, uint32_t nTokens,
                                       uint32_t nVHeads, uint32_t projStride,
                                       uint32_t zOffset, float eps)
    : OpNode(LinearAttention, store), nTokens_(nTokens), nVHeads_(nVHeads),
      projStride_(projStride), zOffset_(zOffset), eps_(eps) {
  inputs_ = {proj, normWeight};
  output_ = out; // in place
}

std::optional<std::vector<uint32_t>> GdnGatedNormOpNode::shader() const {
  return compiledGdnGatedNorm(DataType::Float32, DataType::Float32);
}

std::vector<uint32_t> GdnGatedNormOpNode::outputShape() const {
  return store_->getTensor(output_).getShape();
}

ThreadSize GdnGatedNormOpNode::dispatchSize() const {
  return {nVHeads_ * GatedDeltaNetOpNode::kHeadDim, nTokens_, 1};
}

std::vector<uint8_t> GdnGatedNormOpNode::pushConstants() const {
  struct {
    uint32_t outStride, projStride, zOffset;
    float eps;
    uint32_t gateKind;
  } pc{nVHeads_ * GatedDeltaNetOpNode::kHeadDim, projStride_, zOffset_, eps_,
       gateKind_};
  return toBytes(pc);
}

// --- HeadRMSNormOpNode ---

HeadRMSNormOpNode::HeadRMSNormOpNode(TensorStore &store,
                                     const Tensor &data,
                                     const Tensor &weight,
                                     uint32_t nRows,
                                     uint32_t nHeads,
                                     uint32_t headDim,
                                     uint32_t rowStride,
                                     uint32_t colOffset,
                                     float eps,
                                     std::optional<uint32_t> spec)
    : OpNode(LinearAttention, store, spec), nRows_(nRows), nHeads_(nHeads),
      headDim_(headDim), rowStride_(rowStride), colOffset_(colOffset),
      eps_(eps) {
  requireFloat32(store, data, "HeadRMSNorm", "data");
  requireFloat32(store, weight, "HeadRMSNorm", "weight");
  const auto wShape = store.getTensor(weight).getShape();
  if (wShape.size() != 1 || wShape[0] != headDim) {
    throw std::runtime_error("HeadRMSNorm: weight must be [headDim]");
  }
  // In place: the normalized buffer is the "output" so the barrier tracker
  // orders later readers of it after this dispatch.
  inputs_ = {weight};
  output_ = data;
}

std::optional<std::vector<uint32_t>> HeadRMSNormOpNode::shader() const {
  return compiledHeadRMSNorm(DataType::Float32, DataType::Float32);
}

std::vector<uint32_t> HeadRMSNormOpNode::outputShape() const {
  return store_->getTensor(output_).getShape();
}

ThreadSize HeadRMSNormOpNode::dispatchSize() const {
  return {nHeads_ * 128, nRows_, 1};
}

std::vector<uint8_t> HeadRMSNormOpNode::pushConstants() const {
  struct PushConstants {
    uint32_t headDim, rowStride, colOffset;
    float eps;
  } pc{headDim_, rowStride_, colOffset_, eps_};
  return toBytes(pc);
}

// --- SigmoidGateMulOpNode ---

SigmoidGateMulOpNode::SigmoidGateMulOpNode(TensorStore &store,
                                           const Tensor &data,
                                           const Tensor &gate,
                                           uint32_t nRows,
                                           uint32_t width,
                                           uint32_t dataStride,
                                           uint32_t gateStride,
                                           uint32_t gateOffset,
                                           std::optional<uint32_t> spec)
    : OpNode(LinearAttention, store, spec), nRows_(nRows), width_(width),
      dataStride_(dataStride), gateStride_(gateStride),
      gateOffset_(gateOffset) {
  requireFloat32(store, data, "SigmoidGateMul", "data");
  requireFloat32(store, gate, "SigmoidGateMul", "gate");
  inputs_ = {gate};
  output_ = data; // in place
}

std::optional<std::vector<uint32_t>> SigmoidGateMulOpNode::shader() const {
  return compiledSigmoidGateMul(DataType::Float32, DataType::Float32);
}

std::vector<uint32_t> SigmoidGateMulOpNode::outputShape() const {
  return store_->getTensor(output_).getShape();
}

ThreadSize SigmoidGateMulOpNode::dispatchSize() const {
  return {roundUp(width_, 256), nRows_, 1};
}

std::vector<uint8_t> SigmoidGateMulOpNode::pushConstants() const {
  struct PushConstants {
    uint32_t width, dataStride, gateStride, gateOffset;
  } pc{width_, dataStride_, gateStride_, gateOffset_};
  return toBytes(pc);
}

} // namespace cut
