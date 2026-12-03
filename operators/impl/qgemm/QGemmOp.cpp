#include "QGemmOp.h"
#include "QgemmShaders.generated.h"
#include "TensorStore.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace cut {

namespace {
uint32_t roundUpTo(uint32_t v, uint32_t m) { return (v + m - 1) / m * m; }

// Skinny-GEMM workgroup shapes: token tile and 128 x SK_KG threads of the
// S32 / S64 variants (keep in sync with their defines in shaders.json).
uint32_t skinnyTokens(uint32_t M) { return M <= 32 ? 32u : 64u; }
uint32_t skinnyThreads(uint32_t M) { return M <= 32 ? 512u : 256u; }
} // namespace

// --- Q8QuantizeRowsOpNode ---

Q8QuantizeRowsOpNode::Q8QuantizeRowsOpNode(TensorStore &store, const Tensor &x)
    : OpNode(QuantGemm, store) {
  const auto &buf = store.getTensor(x);
  const auto shape = buf.getShape();
  if (buf.getDtype() != DataType::Float32 || shape.empty() || shape.size() > 2) {
    throw std::runtime_error("Q8QuantizeRows: needs Float32 [K] or [M, K]");
  }
  M_ = shape.size() == 2 ? shape[0] : 1;
  K_ = shape.back();
  if (K_ % 32 != 0) {
    throw std::runtime_error("Q8QuantizeRows: K must be a multiple of 32");
  }
  xStride_ = roundUpTo(K_, 4);
  scaleStride_ = roundUpTo(M_, 128);
  scales_ = store.createTensorEmpty({2 * (K_ / 32), scaleStride_}, DataType::Float32);
  inputs_ = {x, scales_};
  output_ = store.createTensorEmpty({M_, K_}, DataType::Int8);
}

std::optional<std::vector<uint32_t>> Q8QuantizeRowsOpNode::shader() const {
  return compiledQ8QuantizeRows(DataType::Float32, DataType::Float32);
}

ThreadSize Q8QuantizeRowsOpNode::dispatchSize() const {
  return {roundUpTo(M_ * (K_ / 32), 256), 1, 1};
}

std::vector<uint8_t> Q8QuantizeRowsOpNode::pushConstants() const {
  struct {
    uint32_t M, K, xStride, scaleStride;
  } pc{M_, K_, xStride_, scaleStride_};
  return toBytes(pc);
}

// --- MatMulQ8I8OpNode ---

MatMulQ8I8OpNode::MatMulQ8I8OpNode(TensorStore &store,
                                   const Tensor &aValues,
                                   const Tensor &aScales,
                                   const Tensor &wValues,
                                   const Tensor &wScales,
                                   uint32_t fusion,
                                   const Tensor &d,
                                   const Tensor &out,
                                   uint32_t strideC,
                                   uint32_t splitK)
    : OpNode(QuantGemm, store), fusion_(fusion) {
  const auto aShape = store.getTensor(aValues).getShape();
  const auto asShape = store.getTensor(aScales).getShape();
  const auto wShape = store.getTensor(wValues).getShape();
  const auto wsShape = store.getTensor(wScales).getShape();
  if (aShape.size() != 2 || wShape.size() != 2 || asShape.size() != 2 ||
      wsShape.size() != 2) {
    throw std::runtime_error("MatMulQ8I8: expects 2D operands");
  }
  if (store.getTensor(wValues).getDtype() != DataType::Int8 ||
      store.getTensor(wScales).getDtype() != DataType::Float16) {
    throw std::runtime_error("MatMulQ8I8: weights must be Q8_0 (Int8 + Float16)");
  }
  M_ = aShape[0];
  K_ = aShape[1];
  N_ = wShape[0];
  if (wShape[1] != K_ || wsShape[0] != N_ || wsShape[1] != K_ / 32 ||
      asShape[0] != 2 * (K_ / 32) || asShape[1] < roundUpTo(M_, 128)) {
    throw std::runtime_error("MatMulQ8I8: operand shapes do not match "
                             "(row-major [N, K] weights required)");
  }
  if (fusion > 3 || (fusion >= 2 && !d)) {
    throw std::runtime_error("MatMulQ8I8: bad fusion mode");
  }
  scaleAStride_ = asShape[1];
  scaleBStride_ = roundUpTo(K_ / 32, 4);
  strideC_ = strideC ? strideC : roundUpTo(N_, 4);
  if (d) {
    const auto dShape = store.getTensor(d).getShape();
    if (store.getTensor(d).getDtype() != DataType::Float32 ||
        dShape.back() != N_ ||
        (dShape.size() == 2 ? dShape[0] : 1u) != M_) {
      throw std::runtime_error("MatMulQ8I8: D must be Float32 [M, N]");
    }
  }
  // Binding 4 is the fusion operand; without one any Float32 buffer stands in
  // (the kernel never reads it).
  inputs_ = {aValues, aScales, wValues, wScales, d ? d : aScales};
  output_ = out ? out : store.createTensorEmpty({M_, N_}, DataType::Float32);
  if (splitK > 0) {
    if (splitK % 8 != 0 || fusion_ != 0 || out) {
      throw std::runtime_error("MatMulQ8I8: split-K needs splitK % 8 == 0, no "
                               "epilogue and no output override");
    }
    splitK_ = splitK;
    splits_ = (K_ / 32 + splitK - 1) / splitK;
    strideC_ = roundUpTo(N_, 4);
    output_ = store.createTensorEmpty({splits_ * M_, N_}, DataType::Float32);
  }
}

std::optional<std::vector<uint32_t>> MatMulQ8I8OpNode::shader() const {
  return compiledMatMulQ8I8NK(DataType::Float32, DataType::Float32);
}

ThreadSize MatMulQ8I8OpNode::dispatchSize() const {
  return {roundUpTo(M_, 128) / 128 * 256, roundUpTo(N_, 128) / 128, splits_};
}

std::vector<uint8_t> MatMulQ8I8OpNode::pushConstants() const {
  struct {
    uint32_t M, N, K, scaleAStride, scaleBStride, strideC, fusion, kSplit;
  } pc{M_, N_, K_, scaleAStride_, scaleBStride_, strideC_, fusion_, splitK_};
  return toBytes(pc);
}

std::string MatMulQ8I8OpNode::displayName() const {
  static const char *kFusion[] = {"", "Silu", "Add", "Mul"};
  return std::string("MatMulQ8I8") + kFusion[fusion_];
}

// --- MatMulQ4NKOpNode ---

MatMulQ4NKOpNode::MatMulQ4NKOpNode(TensorStore &store,
                                   const Tensor &aValues,
                                   const Tensor &aScales,
                                   const Tensor &wValues,
                                   const Tensor &wScales,
                                   const Tensor &wSuper,
                                   uint32_t fusion,
                                   const Tensor &d,
                                   const Tensor &out,
                                   uint32_t strideC,
                                   uint32_t splitK)
    : OpNode(QuantGemm, store), fusion_(fusion) {
  const auto aShape = store.getTensor(aValues).getShape();
  const auto asShape = store.getTensor(aScales).getShape();
  const auto wShape = store.getTensor(wValues).getShape();
  const auto wsShape = store.getTensor(wScales).getShape();
  if (aShape.size() != 2 || wShape.size() != 2 || asShape.size() != 2 ||
      wsShape.size() != 2) {
    throw std::runtime_error("MatMulQ4NK: expects 2D operands");
  }
  if (store.getTensor(wValues).getDtype() != DataType::Int8 ||
      store.getTensor(wScales).getDtype() != DataType::Int8 ||
      store.getTensor(wSuper).getDtype() != DataType::Float16) {
    throw std::runtime_error("MatMulQ4NK: weights must be Int8 x2 + Float16");
  }
  M_ = aShape[0];
  K_ = aShape[1];
  N_ = wShape[0];
  const uint32_t nb = K_ / 32;
  const auto wdShape = store.getTensor(wSuper).getShape();
  if (K_ % 256 != 0 || wdShape.size() != 2 || wdShape[0] != N_ ||
      wdShape[1] != 2 * (K_ / 256) ||
      wShape[1] != K_ / 2 || wsShape[0] != N_ || wsShape[1] != 2 * nb ||
      asShape[0] != 2 * nb || asShape[1] < roundUpTo(M_, 128)) {
    throw std::runtime_error("MatMulQ4NK: operand shapes do not match");
  }
  if (fusion > 3 || (fusion >= 2 && !d)) {
    throw std::runtime_error("MatMulQ4NK: bad fusion mode");
  }
  scaleAStride_ = asShape[1];
  scaleBStride_ = roundUpTo(2 * nb, 4) / 2; // (sc, m) byte pairs per row
  dmStride_ = roundUpTo(2 * (K_ / 256), 4) / 2; // (d, dmin) pairs per row
  strideC_ = strideC ? strideC : roundUpTo(N_, 4);
  inputs_ = {aValues, aScales, wValues, wScales, wSuper, d ? d : aScales};
  output_ = out ? out : store.createTensorEmpty({M_, N_}, DataType::Float32);
  skinny_ = !gemv() && M_ <= qgemmSkinnyMaxRows();
  if (splitK > 0 && !gemv()) {
    if (splitK % 8 != 0 || fusion_ != 0 || out || skinny_) {
      throw std::runtime_error("MatMulQ4NK: split-K needs splitK % 8 == 0, no "
                               "epilogue, no output override and a tiled GEMM");
    }
    splitK_ = splitK;
    splits_ = (K_ / 32 + splitK - 1) / splitK;
    strideC_ = roundUpTo(N_, 4);
    output_ = store.createTensorEmpty({splits_ * M_, N_}, DataType::Float32);
  }
}

std::optional<std::vector<uint32_t>> MatMulQ4NKOpNode::shader() const {
  if (gemv())
    return compiledGemvQ4NK(DataType::Float32, DataType::Float32);
  if (skinny_)
    return M_ <= 32
               ? compiledMatMulQ4I8NKS32(DataType::Float32, DataType::Float32)
               : compiledMatMulQ4I8NKS64(DataType::Float32, DataType::Float32);
  return compiledMatMulQ4I8NK(DataType::Float32, DataType::Float32);
}

ThreadSize MatMulQ4NKOpNode::dispatchSize() const {
  if (gemv())
    return {roundUpTo(N_, kGemvBlockRows) / kGemvBlockRows * 32, M_ * 4, 1};
  if (skinny_)
    return {roundUpTo(N_, 64) / 64 * skinnyThreads(M_),
            roundUpTo(M_, skinnyTokens(M_)) / skinnyTokens(M_), splits_};
  return {roundUpTo(M_, 128) / 128 * 256, roundUpTo(N_, 128) / 128, splits_};
}

std::vector<uint8_t> MatMulQ4NKOpNode::pushConstants() const {
  struct Gemv {
    uint32_t M, N, K, scaleAStride, scaleBStride, strideC, fusion, dmStride;
  };
  const Gemv g{M_, N_, K_, scaleAStride_, scaleBStride_, strideC_, fusion_, dmStride_};
  if (gemv())
    return toBytes(g);
  struct {
    Gemv g;
    uint32_t kSplit;
  } pc{g, splitK_};
  return toBytes(pc);
}

std::string MatMulQ4NKOpNode::displayName() const {
  static const char *kFusion[] = {"", "Silu", "Add", "Mul"};
  if (gemv())
    return std::string("GemvQ4NK") + kFusion[fusion_];
  return std::string(skinny_ ? "MatMulQ4I8NKS" : "MatMulQ4I8NK") +
         kFusion[fusion_];
}

// --- Split-K ---

uint32_t qgemmSkinnyMaxRows() {
  static const uint32_t rows = [] {
    const char *env = std::getenv("CUT_QGEMM_SKINNY");
    return env ? std::min<uint32_t>(64, static_cast<uint32_t>(std::atoi(env)))
               : 64u;
  }();
  return rows;
}

uint32_t qgemmSplitK(uint32_t M, uint32_t N, uint32_t K) {
  static const bool off = std::getenv("CUT_NO_SPLITK") != nullptr;
  if (off)
    return 0;
  const uint32_t tiles = (roundUpTo(M, 128) / 128) * (roundUpTo(N, 128) / 128);
  // Two 128 x 128 blocks fit per SM; aim for a few hundred blocks in flight.
  constexpr uint32_t kTargetBlocks = 256;
  if (tiles * 2 >= kTargetBlocks)
    return 0;
  const uint32_t nb = K / 32;
  const uint32_t slices = std::min<uint32_t>(8, (kTargetBlocks + tiles - 1) / tiles);
  const uint32_t per = roundUpTo((nb + slices - 1) / slices, 8);
  return per >= nb ? 0 : per;
}

SplitKReduceOpNode::SplitKReduceOpNode(TensorStore &store, const Tensor &partial,
                                       uint32_t slices, uint32_t M, uint32_t N,
                                       uint32_t fusion, const Tensor &d,
                                       const Tensor &out, uint32_t strideC)
    : OpNode(QuantGemm, store), M_(M), N_(N), slices_(slices),
      ldp_(roundUpTo(N, 4)), strideC_(strideC ? strideC : roundUpTo(N, 4)),
      fusion_(fusion) {
  if (fusion > 3 || (fusion >= 2 && !d)) {
    throw std::runtime_error("SplitKReduce: bad fusion mode");
  }
  inputs_ = {partial, d ? d : partial};
  output_ = out ? out : store.createTensorEmpty({M_, N_}, DataType::Float32);
}

std::optional<std::vector<uint32_t>> SplitKReduceOpNode::shader() const {
  return compiledSplitKReduce(DataType::Float32, DataType::Float32);
}

ThreadSize SplitKReduceOpNode::dispatchSize() const {
  return {roundUpTo(M_ * N_, 256), 1, 1};
}

std::vector<uint8_t> SplitKReduceOpNode::pushConstants() const {
  struct {
    uint32_t M, N, S, ldp, strideC, fusion;
  } pc{M_, N_, slices_, ldp_, strideC_, fusion_};
  return toBytes(pc);
}

// --- RMSNormQ8OpNode ---

RMSNormQ8OpNode::RMSNormQ8OpNode(TensorStore &store, const Tensor &x,
                                 const Tensor &weight, float eps)
    : OpNode(QuantGemm, store), eps_(eps) {
  const auto &buf = store.getTensor(x);
  const auto shape = buf.getShape();
  if (buf.getDtype() != DataType::Float32 || shape.empty() || shape.size() > 2 ||
      store.getTensor(weight).getDtype() != DataType::Float32) {
    throw std::runtime_error("RMSNormQ8: needs Float32 [K] or [M, K] and weight");
  }
  M_ = shape.size() == 2 ? shape[0] : 1;
  K_ = shape.back();
  if (!supported(K_) || store.getTensor(weight).getShape().back() != K_) {
    throw std::runtime_error("RMSNormQ8: unsupported row length");
  }
  xStride_ = roundUpTo(K_, 4);
  scaleStride_ = roundUpTo(M_, 128);
  scales_ = store.createTensorEmpty({2 * (K_ / 32), scaleStride_}, DataType::Float32);
  inputs_ = {x, weight, scales_};
  output_ = store.createTensorEmpty({M_, K_}, DataType::Int8);
}

std::optional<std::vector<uint32_t>> RMSNormQ8OpNode::shader() const {
  return compiledRMSNormQ8(DataType::Float32, DataType::Float32);
}

std::vector<uint8_t> RMSNormQ8OpNode::pushConstants() const {
  struct {
    uint32_t M, K, xStride, scaleStride;
    float eps;
  } pc{M_, K_, xStride_, scaleStride_, eps_};
  return toBytes(pc);
}

// --- MatMulQ6NKOpNode ---

MatMulQ6NKOpNode::MatMulQ6NKOpNode(TensorStore &store,
                                   const Tensor &aValues,
                                   const Tensor &aScales,
                                   const Tensor &lo,
                                   const Tensor &hi,
                                   const Tensor &sc,
                                   const Tensor &d,
                                   uint32_t fusion,
                                   const Tensor &dTensor,
                                   const Tensor &out,
                                   uint32_t strideC,
                                   uint32_t splitK)
    : OpNode(QuantGemm, store), fusion_(fusion) {
  const auto aShape = store.getTensor(aValues).getShape();
  const auto asShape = store.getTensor(aScales).getShape();
  const auto loShape = store.getTensor(lo).getShape();
  const auto hiShape = store.getTensor(hi).getShape();
  const auto scShape = store.getTensor(sc).getShape();
  const auto dShape = store.getTensor(d).getShape();
  if (aShape.size() != 2 || asShape.size() != 2 || loShape.size() != 2 ||
      hiShape.size() != 2 || scShape.size() != 2 || dShape.size() != 2) {
    throw std::runtime_error("MatMulQ6NK: expects 2D operands");
  }
  if (store.getTensor(lo).getDtype() != DataType::Int8 ||
      store.getTensor(hi).getDtype() != DataType::Int8 ||
      store.getTensor(sc).getDtype() != DataType::Int8 ||
      store.getTensor(d).getDtype() != DataType::Float16) {
    throw std::runtime_error("MatMulQ6NK: weight planes have wrong dtypes");
  }
  M_ = aShape[0];
  K_ = aShape[1];
  N_ = loShape[0];
  if (K_ % 256 != 0 || loShape[1] != K_ / 2 || hiShape[0] != N_ ||
      hiShape[1] != K_ / 4 || scShape[0] != N_ || scShape[1] != K_ / 16 ||
      dShape[0] != N_ || dShape[1] != K_ / 256 || asShape[0] != 2 * (K_ / 32) ||
      asShape[1] < roundUpTo(M_, 128)) {
    throw std::runtime_error("MatMulQ6NK: operand shapes do not match");
  }
  if (fusion > 3 || (fusion >= 2 && !dTensor)) {
    throw std::runtime_error("MatMulQ6NK: bad fusion mode");
  }
  scaleAStride_ = asShape[1];
  strideC_ = strideC ? strideC : roundUpTo(N_, 4);
  scStride_ = roundUpTo(K_ / 16, 4);
  dStride_ = roundUpTo(K_ / 256, 4);
  inputs_ = {aValues, aScales, lo, hi, sc, d, dTensor ? dTensor : aScales};
  output_ = out ? out : store.createTensorEmpty({M_, N_}, DataType::Float32);
  skinny_ = !gemv() && M_ <= qgemmSkinnyMaxRows();
  if (splitK > 0 && !gemv()) {
    if (splitK % 8 != 0 || fusion_ != 0 || out || skinny_) {
      throw std::runtime_error("MatMulQ6NK: split-K needs splitK % 8 == 0, no "
                               "epilogue, no output override and a tiled GEMM");
    }
    splitK_ = splitK;
    splits_ = (K_ / 32 + splitK - 1) / splitK;
    strideC_ = roundUpTo(N_, 4);
    output_ = store.createTensorEmpty({splits_ * M_, N_}, DataType::Float32);
  }
}

std::optional<std::vector<uint32_t>> MatMulQ6NKOpNode::shader() const {
  if (gemv())
    return compiledGemvQ6NK(DataType::Float32, DataType::Float32);
  if (skinny_)
    return M_ <= 32
               ? compiledMatMulQ6I8NKS32(DataType::Float32, DataType::Float32)
               : compiledMatMulQ6I8NKS64(DataType::Float32, DataType::Float32);
  return compiledMatMulQ6I8NK(DataType::Float32, DataType::Float32);
}

ThreadSize MatMulQ6NKOpNode::dispatchSize() const {
  if (gemv())
    return {roundUpTo(N_, kGemvBlockRows) / kGemvBlockRows * 32, M_ * 4, 1};
  if (skinny_)
    return {roundUpTo(N_, 64) / 64 * skinnyThreads(M_),
            roundUpTo(M_, skinnyTokens(M_)) / skinnyTokens(M_), splits_};
  return {roundUpTo(M_, 128) / 128 * 256, roundUpTo(N_, 128) / 128, splits_};
}

std::vector<uint8_t> MatMulQ6NKOpNode::pushConstants() const {
  struct Gemv {
    uint32_t M, N, K, scaleAStride, strideC, fusion, scStride, dStride;
  };
  const Gemv g{M_, N_, K_, scaleAStride_, strideC_, fusion_, scStride_, dStride_};
  if (gemv())
    return toBytes(g);
  struct {
    Gemv g;
    uint32_t kSplit;
  } pc{g, splitK_};
  return toBytes(pc);
}

std::string MatMulQ6NKOpNode::displayName() const {
  static const char *kFusion[] = {"", "Silu", "Add", "Mul"};
  if (gemv())
    return std::string("GemvQ6NK") + kFusion[fusion_];
  return std::string(skinny_ ? "MatMulQ6I8NKS" : "MatMulQ6I8NK") +
         kFusion[fusion_];
}

} // namespace cut
