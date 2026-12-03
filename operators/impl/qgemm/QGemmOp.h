#pragma once

#include "OpNode.h"

namespace cut {

/// Quantizes Float32 activations [M, K] (K a multiple of 32) to int8 in
/// Q8_0-style blocks of 32. Output: values Int8 [M, K]; scales() is a Float32
/// [2 * K/32, roundUp(M, 128)] tensor, block-major: plane 0 holds each block's
/// scale d, plane 1 d * sum(q) (needed by affine weight formats). Feeds the
/// int8 GEMM / GEMV ops below.
class Q8QuantizeRowsOpNode : public OpNode {
public:
  Q8QuantizeRowsOpNode(TensorStore &store, const Tensor &x);

  const Tensor &scales() const { return scales_; }

  DataType outputDtype() const override { return DataType::Int8; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(1); }
  std::vector<uint32_t> outputShape() const override { return {M_, K_}; }
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override { return "Q8QuantizeRows"; }

private:
  uint32_t M_, K_, xStride_, scaleStride_;
  Tensor scales_;
};

/// int8 x int8 tensor-core GEMM: C[M, N] = A * W^T for activations quantized
/// by Q8QuantizeRowsOpNode and row-major Q8_0 weights W (values Int8 [N, K],
/// scales Float16 [N, K/32]). Native CUDA only (DeviceCaps::int8Mma).
/// fusion: 0 = none, 1 = silu(C), 2 = C + D, 3 = C * D (D Float32 [M, N]).
class MatMulQ8I8OpNode : public OpNode {
public:
  MatMulQ8I8OpNode(TensorStore &store,
                   const Tensor &aValues,
                   const Tensor &aScales,
                   const Tensor &wValues,
                   const Tensor &wScales,
                   uint32_t fusion = 0,
                   const Tensor &d = {});

  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(2); }
  std::vector<uint32_t> outputShape() const override { return {M_, N_}; }
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override;

private:
  uint32_t M_, N_, K_, scaleAStride_, scaleBStride_, strideC_, fusion_;
};

/// Matmul over row-major affine Q4 ("Q4NK") weights: values Int8 [N, K/2]
/// (per 32-weight block, byte j = q[j] | q[j + 16] << 4) and per-block
/// (scale, min) Float16 pairs [N, 2 * K/32], w = q * scale + min. Activations
/// come from Q8QuantizeRowsOpNode. Small M runs the __dp4a GEMV, larger M the
/// int8 tensor-core GEMM. Native CUDA only (DeviceCaps::int8Mma).
/// fusion: 0 = none, 1 = silu(C), 2 = C + D, 3 = C * D (D Float32 [M, N]).
class MatMulQ4NKOpNode : public OpNode {
public:
  MatMulQ4NKOpNode(TensorStore &store,
                   const Tensor &aValues,
                   const Tensor &aScales,
                   const Tensor &wValues,
                   const Tensor &wScales,
                   uint32_t fusion = 0,
                   const Tensor &d = {});

  /// Rows up to this use the GEMV kernel.
  static constexpr uint32_t kGemvMaxRows = 4;

  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(gemv() ? 3 : 4); }
  std::vector<uint32_t> outputShape() const override { return {M_, N_}; }
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override;

private:
  bool gemv() const { return M_ <= kGemvMaxRows; }
  uint32_t M_, N_, K_, scaleAStride_, scaleBStride_, strideC_, fusion_;
};

} // namespace cut
