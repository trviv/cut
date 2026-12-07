#include "Qwen4Op.h"
#include "Qwen4Shaders.generated.h"

#include "Operations.h"
#include "TensorStore.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace cut {

namespace {
uint32_t ceilDiv(uint32_t v, uint32_t m) { return (v + m - 1) / m; }
uint32_t roundUpTo(uint32_t v, uint32_t m) { return ceilDiv(v, m) * m; }

template <typename T> std::vector<uint8_t> bytesOf(const T &v) {
  std::vector<uint8_t> b(sizeof(T));
  std::memcpy(b.data(), &v, sizeof(T));
  return b;
}

// Distinct shaderKey per kernel / variant.
enum Kernel : uint32_t {
  kHcNorm = 1,
  kHcPre,
  kSiluCols,
  kPleGate,
  kPleConv,
  kConvHist,
  kMoeRoute,
  kMoeSort,
  kMoeGatherQ8,
  kMoeCombine,
  kMoeGemvQ4,
  kMoeGemvQ6,
  kMoeGemmQ4S32,
  kMoeGemmQ4S64,
  kMoeGemmQ6S32,
  kMoeGemmQ6S64,
  kKvWrite4,
  kKvWrite8,
  kIdxPool,
  kIdxCarry,
  kIdxQ,
  kIdxScore,
  kIdxTopK,
  kSparseAttn4,
  kSparseAttn8,
  kAttnCombine,
  kMtpIn,
  kCopy,
  kArgmaxRows,
  kSparseAttnMma,
  kStage,
};

void run(Operations &ops, TensorStore &store, uint32_t id,
         Qw4OpNode::ShaderFn fn, const char *name, std::vector<Tensor> inputs,
         const Tensor &output, ThreadSize threads, std::vector<uint8_t> pc) {
  // An empty binding would reach the kernel as a null pointer.
  for (size_t i = 0; i <= inputs.size(); ++i) {
    const Tensor &t = i < inputs.size() ? inputs[i] : output;
    if (!t)
      throw std::runtime_error(std::string(name) + ": binding " +
                               std::to_string(i) + " is empty");
  }
  ops.dispatch(std::make_unique<Qw4OpNode>(store, id, fn, name,
                                           std::move(inputs), output, threads,
                                           std::move(pc)));
}
} // namespace

Qw4OpNode::Qw4OpNode(TensorStore &store,
                     uint32_t kernelId,
                     ShaderFn shader,
                     const char *name,
                     std::vector<Tensor> inputs,
                     Tensor output,
                     ThreadSize threads,
                     std::vector<uint8_t> pushConstants)
    : OpNode(Qwen4Ops, store), kernelId_(kernelId), shaderFn_(shader),
      name_(name), threads_(threads), pc_(std::move(pushConstants)) {
  if (kernelId >= 256)
    throw std::runtime_error("Qw4OpNode: kernel id out of range");
  inputs_ = std::move(inputs);
  output_ = output;
}

DataType Qw4OpNode::outputDtype() const {
  return store_->getTensor(output_).getDtype();
}

std::optional<std::vector<uint32_t>> Qw4OpNode::shader() const {
  return shaderFn_(DataType::Float32, DataType::Float32);
}

std::vector<uint32_t> Qw4OpNode::outputShape() const {
  return store_->getTensor(output_).getShape();
}

namespace qw4 {

void hcNorm(Operations &ops, TensorStore &store, const Tensor &res,
            const Tensor &w, const Tensor &xn, const Tensor &out,
            const Tensor &inj, uint32_t T, uint32_t hc, uint32_t D,
            uint32_t resStride, uint32_t xnStride, uint32_t outStride,
            uint32_t injStride, uint32_t injOffset, bool update, bool norm,
            float eps, bool init) {
  if (D % 4 != 0 || resStride % 4 != 0 || (norm && xnStride % 4 != 0) ||
      ((update || init) && outStride % 4 != 0))
    throw std::runtime_error("qw4::hcNorm: rows must be float4-aligned");
  struct {
    uint32_t D, resStride, xnStride, outStride, injStride, injOffset, flags;
    float eps;
  } pc{D, resStride, xnStride, outStride, injStride, injOffset,
       (update ? 1u : 0u) | (norm ? 2u : 0u) | (init ? 4u : 0u), eps};
  run(ops, store, kHcNorm, compiledQw4HcNorm, "Qw4HcNorm",
      {update || init ? out : res, update ? inj : res, norm ? w : res, res},
      norm ? xn : res, {hc * 256, T, 1}, bytesOf(pc));
}

void hcPre(Operations &ops, TensorStore &store, const Tensor &xn,
           const Tensor &gate, const Tensor &out, uint32_t T, uint32_t hc,
           uint32_t D, uint32_t xnStride, uint32_t gateStride,
           uint32_t outStride) {
  struct {
    uint32_t D, hc, xnStride, gateStride, outStride;
  } pc{D, hc, xnStride, gateStride, outStride};
  run(ops, store, kHcPre, compiledQw4HcPre, "Qw4HcPre", {xn, gate}, out,
      {roundUpTo(D, 256), T, 1}, bytesOf(pc));
}

void siluCols(Operations &ops, TensorStore &store, const Tensor &src,
              const Tensor &out, uint32_t T, uint32_t n, uint32_t srcStride,
              uint32_t outStride) {
  struct {
    uint32_t n, srcStride, outStride;
  } pc{n, srcStride, outStride};
  run(ops, store, kSiluCols, compiledQw4SiluCols, "Qw4SiluCols", {src}, out,
      {roundUpTo(n, 256), T, 1}, bytesOf(pc));
}

void pleGate(Operations &ops, TensorStore &store, const Tensor &res,
             const Tensor &key, const Tensor &value, const Tensor &wq,
             const Tensor &wk, const Tensor &wc, const Tensor &gated,
             const Tensor &normed, uint32_t T, uint32_t hc, uint32_t D,
             uint32_t resStride, uint32_t keyStride, uint32_t valueStride,
             uint32_t outStride, float eps) {
  struct {
    uint32_t D, resStride, keyStride, valueStride, outStride;
    float eps;
  } pc{D, resStride, keyStride, valueStride, outStride, eps};
  // gated is written too: list it as an input binding before the output.
  run(ops, store, kPleGate, compiledQw4PleGate, "Qw4PleGate",
      {res, key, value, wq, wk, wc, gated}, normed, {hc * 256, T, 1},
      bytesOf(pc));
}

void pleConv(Operations &ops, TensorStore &store, const Tensor &normed,
             const Tensor &gated, const Tensor &w, const Tensor &state,
             const Tensor &res, uint32_t T, uint32_t C, uint32_t K,
             uint32_t dil, uint32_t H, uint32_t xStride, uint32_t resStride) {
  struct {
    uint32_t C, K, dil, H, xStride, resStride;
  } pc{C, K, dil, H, xStride, resStride};
  run(ops, store, kPleConv, compiledQw4PleConv, "Qw4PleConv",
      {normed, gated, w, state}, res, {roundUpTo(C, 256), T, 1}, bytesOf(pc));
}

void convHist(Operations &ops, TensorStore &store, const Tensor &x,
              const Tensor &state, uint32_t T, uint32_t C, uint32_t H,
              uint32_t xStride) {
  if (H > 16)
    throw std::runtime_error("qw4::convHist: at most 16 history rows");
  struct {
    uint32_t C, T, H, xStride;
  } pc{C, T, H, xStride};
  run(ops, store, kConvHist, compiledQw4ConvHist, "Qw4ConvHist", {x}, state,
      {roundUpTo(C, 256), 1, 1}, bytesOf(pc));
}

void moeRoute(Operations &ops, TensorStore &store, const Tensor &logits,
              const Tensor &ids, const Tensor &wts, uint32_t T, uint32_t nExp,
              uint32_t topK, uint32_t lgStride, uint32_t slots,
              uint32_t sharedIdx) {
  if (nExp > 1024 || topK > 32)
    throw std::runtime_error("qw4::moeRoute: at most 1024 experts, top 32");
  struct {
    uint32_t T, nExp, topK, lgStride, slots, sharedIdx;
  } pc{T, nExp, topK, lgStride, slots, sharedIdx};
  run(ops, store, kMoeRoute, compiledQw4MoeRoute, "Qw4MoeRoute",
      {logits, wts}, ids, {ceilDiv(T, 8) * 256, 1, 1}, bytesOf(pc));
}

MoePlan MoePlan::make(uint32_t T, uint32_t slots, uint32_t nExp, uint32_t MT) {
  MoePlan p;
  p.nEntries = T * slots;
  p.slots = slots;
  p.nExp = nExp;
  p.MT = MT;
  // Segments pad to multiples of 8 and at most min(nExp, entries) experts
  // are used; 128 rows of slack past the last used row keep the GEMMs'
  // unconditional MT-row scale reads inside the buffers.
  const uint32_t used = std::min(nExp, p.nEntries);
  p.rowsCap = roundUpTo(p.nEntries + 8 * used, 128) + 128;
  p.maxTiles = ceilDiv(p.nEntries, MT) + used;
  p.rowOfOff = 16 + 3 * p.maxTiles;
  p.srcOff = p.rowOfOff + p.nEntries;
  p.size = p.srcOff + p.rowsCap;
  return p;
}

void moeSort(Operations &ops, TensorStore &store, const Tensor &ids,
             const Tensor &plan, const MoePlan &l) {
  if (l.nExp > 1024)
    throw std::runtime_error("qw4::moeSort: at most 1024 experts");
  struct {
    uint32_t n, slots, nExp, MT, rowOfOff, srcOff, rowsCap;
  } pc{l.nEntries, l.slots, l.nExp, l.MT, l.rowOfOff, l.srcOff, l.rowsCap};
  run(ops, store, kMoeSort, compiledQw4MoeSort, "Qw4MoeSort", {ids}, plan,
      {1024, 1, 1}, bytesOf(pc));
}

void moeGatherQ8(Operations &ops, TensorStore &store, const Tensor &xq,
                 const Tensor &xs, const Tensor &plan, const Tensor &oq,
                 const Tensor &os, const MoePlan &l, uint32_t K,
                 uint32_t sStrideIn, uint32_t sStrideOut) {
  if (K % 32 != 0)
    throw std::runtime_error("qw4::moeGatherQ8: K must be a multiple of 32");
  struct {
    uint32_t K, sStrideIn, sStrideOut, srcOff;
  } pc{K, sStrideIn, sStrideOut, l.srcOff};
  run(ops, store, kMoeGatherQ8, compiledQw4MoeGatherQ8, "Qw4MoeGatherQ8",
      {xq, xs, plan, os}, oq, {l.rowsCap * 128, 1, 1}, bytesOf(pc));
}

void moeCombine(Operations &ops, TensorStore &store, const Tensor &Y,
                const Tensor &wts, const Tensor &plan, const Tensor &out,
                uint32_t T, uint32_t slots, uint32_t D, uint32_t yStride,
                uint32_t outStride, uint32_t rowOfOff) {
  struct {
    uint32_t D, slots, yStride, outStride, rowOfOff;
  } pc{D, slots, yStride, outStride, rowOfOff};
  run(ops, store, kMoeCombine, compiledQw4MoeCombine, "Qw4MoeCombine",
      {Y, wts, plan}, out, {roundUpTo(D, 256), T, 1}, bytesOf(pc));
}

void moeGemvQ4(Operations &ops, TensorStore &store, const Tensor &aq,
               const Tensor &as, const MoeQ4 &w, const Tensor &ids,
               const Tensor &C, const Tensor &D, uint32_t M, uint32_t N,
               uint32_t K, uint32_t scaleAStride, bool aPerEntry,
               uint32_t slots, uint32_t fusion) {
  const uint32_t nb = K / 32;
  struct {
    uint32_t M, N, K, scaleAStride, scaleBStride, strideC, fusion, dmStride,
        aPerEntry, slots;
  } pc{M, N, K, scaleAStride, roundUpTo(2 * nb, 4) / 2, roundUpTo(N, 4),
       fusion, roundUpTo(2 * (K / 256), 4) / 2, aPerEntry ? 1u : 0u, slots};
  run(ops, store, kMoeGemvQ4, compiledQw4MoeGemvQ4, "Qw4MoeGemvQ4",
      {aq, as, w.values, w.scales, w.super, fusion >= 2 ? D : C, ids}, C,
      {ceilDiv(N, 16) * 32, M * 4, 1}, bytesOf(pc));
}

void moeGemvQ6(Operations &ops, TensorStore &store, const Tensor &aq,
               const Tensor &as, const MoeQ6 &w, const Tensor &ids,
               const Tensor &C, const Tensor &D, uint32_t M, uint32_t N,
               uint32_t K, uint32_t scaleAStride, bool aPerEntry,
               uint32_t slots, uint32_t fusion) {
  struct {
    uint32_t M, N, K, scaleAStride, strideC, fusion, scStride, dStride,
        aPerEntry, slots;
  } pc{M, N, K, scaleAStride, roundUpTo(N, 4), fusion, roundUpTo(K / 16, 4),
       roundUpTo(K / 256, 4), aPerEntry ? 1u : 0u, slots};
  run(ops, store, kMoeGemvQ6, compiledQw4MoeGemvQ6, "Qw4MoeGemvQ6",
      {aq, as, w.lo, w.hi, w.sc, w.d, fusion >= 2 ? D : C, ids}, C,
      {ceilDiv(N, 16) * 32, M * 4, 1}, bytesOf(pc));
}

namespace {
// Skinny tile shapes (shaders.json defines): S32 = 4 K groups x 128 threads,
// S64 = 2 x 128.
uint32_t gemmThreads(uint32_t MT) { return MT == 32 ? 512u : 256u; }
} // namespace

void moeGemmQ4(Operations &ops, TensorStore &store, const Tensor &aq,
               const Tensor &as, const MoeQ4 &w, const Tensor &plan,
               const Tensor &C, const Tensor &D, const MoePlan &l, uint32_t N,
               uint32_t K, uint32_t scaleAStride, uint32_t fusion,
               uint32_t eBase, uint32_t eCount) {
  if (l.MT != 32 && l.MT != 64)
    throw std::runtime_error("qw4::moeGemmQ4: tiles of 32 or 64 rows");
  if (K % 256 != 0)
    throw std::runtime_error("qw4::moeGemmQ4: K must be a multiple of 256");
  const uint32_t nb = K / 32;
  struct {
    uint32_t M, N, K, scaleAStride, scaleBStride, strideC, fusion, dmStride,
        kSplit, eBase, eCount;
  } pc{l.rowsCap, N, K, scaleAStride, roundUpTo(2 * nb, 4) / 2,
       roundUpTo(N, 4), fusion, roundUpTo(2 * (K / 256), 4) / 2, 0,
       eBase, eCount};
  const bool s32 = l.MT == 32;
  run(ops, store, s32 ? kMoeGemmQ4S32 : kMoeGemmQ4S64,
      s32 ? compiledQw4MoeGemmQ4S32 : compiledQw4MoeGemmQ4S64,
      s32 ? "Qw4MoeGemmQ4S32" : "Qw4MoeGemmQ4S64",
      {aq, as, w.values, w.scales, w.super, fusion >= 2 ? D : C, plan}, C,
      {ceilDiv(N, 64) * gemmThreads(l.MT), l.maxTiles, 1}, bytesOf(pc));
}

void moeGemmQ6(Operations &ops, TensorStore &store, const Tensor &aq,
               const Tensor &as, const MoeQ6 &w, const Tensor &plan,
               const Tensor &C, const Tensor &D, const MoePlan &l, uint32_t N,
               uint32_t K, uint32_t scaleAStride, uint32_t fusion,
               uint32_t eBase, uint32_t eCount) {
  if (l.MT != 32 && l.MT != 64)
    throw std::runtime_error("qw4::moeGemmQ6: tiles of 32 or 64 rows");
  if (K % 256 != 0)
    throw std::runtime_error("qw4::moeGemmQ6: K must be a multiple of 256");
  struct {
    uint32_t M, N, K, scaleAStride, strideC, fusion, scStride, dStride, kSplit,
        eBase, eCount;
  } pc{l.rowsCap, N, K, scaleAStride, roundUpTo(N, 4), fusion,
       roundUpTo(K / 16, 4), roundUpTo(K / 256, 4), 0, eBase, eCount};
  const bool s32 = l.MT == 32;
  run(ops, store, s32 ? kMoeGemmQ6S32 : kMoeGemmQ6S64,
      s32 ? compiledQw4MoeGemmQ6S32 : compiledQw4MoeGemmQ6S64,
      s32 ? "Qw4MoeGemmQ6S32" : "Qw4MoeGemmQ6S64",
      {aq, as, w.lo, w.hi, w.sc, w.d, fusion >= 2 ? D : C, plan}, C,
      {ceilDiv(N, 64) * gemmThreads(l.MT), l.maxTiles, 1}, bytesOf(pc));
}

void kvWrite(Operations &ops, TensorStore &store, const Tensor &src,
             const Tensor &pos, const QuantKv &kv, uint32_t T, uint32_t nKv,
             uint32_t srcStride, uint32_t kOff, uint32_t vOff,
             const Qw4Rope &rope) {
  struct {
    uint32_t nKv, srcStride, kOff, vOff, ropeDims;
    float log2Base;
  } pc{nKv, srcStride, kOff, vOff, rope.dims, rope.log2Base};
  const bool b8 = kv.bits == 8;
  run(ops, store, b8 ? kKvWrite8 : kKvWrite4,
      b8 ? compiledQw4KvWrite8 : compiledQw4KvWrite4,
      b8 ? "Qw4KvWrite8" : "Qw4KvWrite4", {src, pos, kv.kq, kv.ks, kv.vq},
      kv.vs, {nKv * 256, T, 2}, bytesOf(pc));
}

void idxPool(Operations &ops, TensorStore &store, const Tensor &krow,
             const Tensor &pos, const Tensor &w, const Tensor &carry,
             const Tensor &pooled, uint32_t T, uint32_t ldk,
             const Qw4Rope &rope, float eps) {
  struct {
    uint32_t T, ldk, ropeDims;
    float log2Base, eps;
  } pc{T, ldk, rope.dims, rope.log2Base, eps};
  run(ops, store, kIdxPool, compiledQw4IdxPool, "Qw4IdxPool",
      {krow, pos, w, carry}, pooled, {(T / 4 + 1) * 128, 1, 1}, bytesOf(pc));
}

void idxCarry(Operations &ops, TensorStore &store, const Tensor &krow,
              const Tensor &pos, const Tensor &carry, uint32_t T,
              uint32_t ldk) {
  struct {
    uint32_t T, ldk;
  } pc{T, ldk};
  run(ops, store, kIdxCarry, compiledQw4IdxCarry, "Qw4IdxCarry", {krow, pos},
      carry, {128, 1, 1}, bytesOf(pc));
}

void idxQ(Operations &ops, TensorStore &store, const Tensor &q,
          const Tensor &pos, const Tensor &w, const Tensor &out, uint32_t T,
          uint32_t ldq, uint32_t nHeads, const Qw4Rope &rope, float eps) {
  struct {
    uint32_t ldq, nHeads, ropeDims;
    float log2Base, eps;
  } pc{ldq, nHeads, rope.dims, rope.log2Base, eps};
  run(ops, store, kIdxQ, compiledQw4IdxQ, "Qw4IdxQ", {q, pos, w}, out,
      {nHeads * 128, T, 1}, bytesOf(pc));
}

void idxScore(Operations &ops, TensorStore &store, const Tensor &qh,
              const Tensor &pooled, const Tensor &pos, const Tensor &S,
              uint32_t rows, uint32_t rowOff, uint32_t nHeads, uint32_t ldS,
              uint32_t nBlocks, float scale) {
  struct {
    uint32_t rows, rowOff, nHeads, ldS;
    float scale;
  } pc{rows, rowOff, nHeads, ldS, scale};
  run(ops, store, kIdxScore, compiledQw4IdxScore, "Qw4IdxScore",
      {qh, pooled, pos}, S,
      {ceilDiv(std::max(nBlocks, 1u), 64) * 128, ceilDiv(rows, 64), 1},
      bytesOf(pc));
}

void idxTopK(Operations &ops, TensorStore &store, const Tensor &S,
             const Tensor &pos, const Tensor &sel, uint32_t rows,
             uint32_t rowOff, uint32_t ldS, uint32_t K) {
  if (K > 512)
    throw std::runtime_error("qw4::idxTopK: at most 512 blocks");
  struct {
    uint32_t rows, rowOff, ldS, K;
  } pc{rows, rowOff, ldS, K};
  run(ops, store, kIdxTopK, compiledQw4IdxTopK, "Qw4IdxTopK", {S, pos}, sel,
      {rows * 512, 1, 1}, bytesOf(pc));
}

void sparseAttn(Operations &ops, TensorStore &store, const Tensor &qsrc,
                const Tensor &pos, const QuantKv &kv, const Tensor &sel,
                const Tensor &out, uint32_t T, uint32_t nKv, uint32_t qStride,
                uint32_t outStride, uint32_t K, uint32_t nSplit,
                const Qw4Rope &rope, float scale) {
  struct {
    uint32_t T, nKv, qStride, outStride, K, nSplit, ropeDims;
    float log2Base, scale;
    uint32_t selRowOff;
  } pc{T, nKv, qStride, outStride, K, nSplit, rope.dims, rope.log2Base, scale,
       0};
  const bool b8 = kv.bits == 8;
  run(ops, store, b8 ? kSparseAttn8 : kSparseAttn4,
      b8 ? compiledQw4SparseAttn8 : compiledQw4SparseAttn4,
      b8 ? "Qw4SparseAttn8" : "Qw4SparseAttn4",
      {qsrc, pos, kv.kq, kv.ks, kv.vq, kv.vs, sel}, out, {nKv * 256, T, nSplit},
      bytesOf(pc));
}

void sparseAttnMma(Operations &ops, TensorStore &store, const Tensor &qsrc,
                   const Tensor &pos, const QuantKv &kv, const Tensor &sel,
                   const Tensor &out, uint32_t T, uint32_t nKv,
                   uint32_t qStride, uint32_t outStride, uint32_t K,
                   const Qw4Rope &rope, float scale) {
  if (kv.bits != 4)
    throw std::runtime_error("qw4::sparseAttnMma: q4 KV cache only");
  if (outStride % 4 != 0)
    throw std::runtime_error("qw4::sparseAttnMma: rows must be float4-aligned");
  struct {
    uint32_t T, nKv, qStride, outStride, K, nSplit, ropeDims;
    float log2Base, scale;
    uint32_t selRowOff;
  } pc{T, nKv, qStride, outStride, K, 1, rope.dims, rope.log2Base, scale, 0};
  run(ops, store, kSparseAttnMma, compiledQw4SparseAttnMma, "Qw4SparseAttnMma",
      {qsrc, pos, kv.kq, kv.ks, kv.vq, kv.vs, sel}, out, {nKv * 128, T, 1},
      bytesOf(pc));
}

void attnCombine(Operations &ops, TensorStore &store, const Tensor &part,
                 const Tensor &out, uint32_t T, uint32_t nHeads,
                 uint32_t nSplit, uint32_t outStride) {
  struct {
    uint32_t T, nHeads, nSplit, outStride;
  } pc{T, nHeads, nSplit, outStride};
  run(ops, store, kAttnCombine, compiledQw4AttnCombine, "Qw4AttnCombine",
      {part}, out, {nHeads * 256, T, 1}, bytesOf(pc));
}

void mtpIn(Operations &ops, TensorStore &store, const Tensor &e,
           const Tensor &h, const Tensor &enorm, const Tensor &hnorm,
           const Tensor &out, uint32_t T, uint32_t hc, uint32_t D, float eps) {
  struct {
    uint32_t D, hc;
    float eps;
  } pc{D, hc, eps};
  run(ops, store, kMtpIn, compiledQw4MtpIn, "Qw4MtpIn", {e, h, enorm, hnorm},
      out, {hc * 256, T, 1}, bytesOf(pc));
}

void copy(Operations &ops, TensorStore &store, const Tensor &src,
          const Tensor &dst, uint32_t n, uint32_t srcOff, uint32_t dstOff,
          const Tensor &sel, uint32_t rowStride) {
  struct {
    uint32_t n, srcOff, dstOff, rowStride, useSel;
  } pc{n, srcOff, dstOff, rowStride, sel ? 1u : 0u};
  run(ops, store, kCopy, compiledQw4Copy, "Qw4Copy", {src, sel ? sel : src},
      dst, {roundUpTo(n, 256), 1, 1}, bytesOf(pc));
}

void stage(Operations &ops, TensorStore &store, const Tensor &src,
           const Tensor &dst, size_t bytes, size_t srcOffset) {
  if (bytes % 16 != 0 || srcOffset % 16 != 0 ||
      (bytes + srcOffset) / 16 > 0xFFFFFFFFull)
    throw std::runtime_error(
        "qw4::stage: size and offset must be multiples of 16 bytes");
  struct {
    uint32_t n16, srcOff16;
  } pc{static_cast<uint32_t>(bytes / 16), static_cast<uint32_t>(srcOffset / 16)};
  // 2048 blocks of 256 threads: enough loads in flight to fill the link.
  run(ops, store, kStage, compiledQw4Stage, "Qw4Stage", {src}, dst,
      {2048 * 256, 1, 1}, bytesOf(pc));
}

void argmaxRows(Operations &ops, TensorStore &store, const Tensor &x,
                const Tensor &out, uint32_t rows, uint32_t n, uint32_t ld) {
  struct {
    uint32_t n, ld;
  } pc{n, ld};
  run(ops, store, kArgmaxRows, compiledQw4ArgmaxRows, "Qw4ArgmaxRows", {x},
      out, {rows * 1024, 1, 1}, bytesOf(pc));
}

} // namespace qw4
} // namespace cut
