#include "QGemmOp.h"
#include "QgemmShaders.generated.h"
#include "TensorStore.h"

#include <stdexcept>
#include <string>

namespace cut {

namespace {
uint32_t roundUpTo(uint32_t v, uint32_t m) { return (v + m - 1) / m * m; }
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
                                   const Tensor &d)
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
  strideC_ = roundUpTo(N_, 4);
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
  output_ = store.createTensorEmpty({M_, N_}, DataType::Float32);
}

std::optional<std::vector<uint32_t>> MatMulQ8I8OpNode::shader() const {
  return compiledMatMulQ8I8NK(DataType::Float32, DataType::Float32);
}

ThreadSize MatMulQ8I8OpNode::dispatchSize() const {
  return {roundUpTo(M_, 128) / 128 * 256, roundUpTo(N_, 128) / 128, 1};
}

std::vector<uint8_t> MatMulQ8I8OpNode::pushConstants() const {
  struct {
    uint32_t M, N, K, scaleAStride, scaleBStride, strideC, fusion;
  } pc{M_, N_, K_, scaleAStride_, scaleBStride_, strideC_, fusion_};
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
                                   uint32_t fusion,
                                   const Tensor &d)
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
      store.getTensor(wScales).getDtype() != DataType::Float16) {
    throw std::runtime_error("MatMulQ4NK: weights must be Int8 + Float16");
  }
  M_ = aShape[0];
  K_ = aShape[1];
  N_ = wShape[0];
  const uint32_t nb = K_ / 32;
  if (wShape[1] != K_ / 2 || wsShape[0] != N_ || wsShape[1] != 2 * nb ||
      asShape[0] != 2 * nb || asShape[1] < roundUpTo(M_, 128)) {
    throw std::runtime_error("MatMulQ4NK: operand shapes do not match");
  }
  if (fusion > 3 || (fusion >= 2 && !d)) {
    throw std::runtime_error("MatMulQ4NK: bad fusion mode");
  }
  scaleAStride_ = asShape[1];
  scaleBStride_ = roundUpTo(2 * nb, 4) / 2; // (scale, min) pairs per row
  strideC_ = roundUpTo(N_, 4);
  inputs_ = {aValues, aScales, wValues, wScales, d ? d : aScales};
  output_ = store.createTensorEmpty({M_, N_}, DataType::Float32);
}

std::optional<std::vector<uint32_t>> MatMulQ4NKOpNode::shader() const {
  return gemv() ? compiledGemvQ4NK(DataType::Float32, DataType::Float32)
                : compiledMatMulQ4I8NK(DataType::Float32, DataType::Float32);
}

ThreadSize MatMulQ4NKOpNode::dispatchSize() const {
  if (gemv())
    return {roundUpTo(N_, 4) / 4 * 32, M_ * 4, 1}; // 32x4 threads per 4 rows
  return {roundUpTo(M_, 128) / 128 * 256, roundUpTo(N_, 128) / 128, 1};
}

std::vector<uint8_t> MatMulQ4NKOpNode::pushConstants() const {
  struct {
    uint32_t M, N, K, scaleAStride, scaleBStride, strideC, fusion;
  } pc{M_, N_, K_, scaleAStride_, scaleBStride_, strideC_, fusion_};
  return toBytes(pc);
}

std::string MatMulQ4NKOpNode::displayName() const {
  static const char *kFusion[] = {"", "Silu", "Add", "Mul"};
  return std::string(gemv() ? "GemvQ4NK" : "MatMulQ4I8NK") + kFusion[fusion_];
}

} // namespace cut
