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

/// RMSNorm fused with Q8QuantizeRows: the normalized rows of x [M, K] (or
/// [K]) times weight [K] go straight to int8 blocks, with the same outputs as
/// Q8QuantizeRowsOpNode. For rows consumed only by the int8 GEMV/GEMM ops.
/// Requires K % 512 == 0 and K <= 8192 (supported()).
class RMSNormQ8OpNode : public OpNode {
public:
  RMSNormQ8OpNode(TensorStore &store, const Tensor &x, const Tensor &weight,
                  float eps);

  static bool supported(uint32_t K) { return K % 512 == 0 && K <= 8192; }

  const Tensor &scales() const { return scales_; }

  DataType outputDtype() const override { return DataType::Int8; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(7); }
  std::vector<uint32_t> outputShape() const override { return {M_, K_}; }
  ThreadSize dispatchSize() const override { return {256, M_, 1}; }
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override { return "RMSNormQ8"; }

private:
  uint32_t M_, K_, xStride_, scaleStride_;
  float eps_;
  Tensor scales_;
};

/// Split-K: a GEMM op built with splitK > 0 (K blocks per slice, a multiple
/// of 8) runs ceil(K/32 / splitK) slices along the grid's z and writes their
/// raw partial sums, epilogue-free, to its output [slices * M, N]; a
/// SplitKReduceOpNode then sums them and applies the epilogue. Under-filled
/// grids (few M and N tiles: short prompts) use it to keep every SM busy.
/// The GEMV variants ignore it.
class SplitKReduceOpNode : public OpNode {
public:
  SplitKReduceOpNode(TensorStore &store, const Tensor &partial, uint32_t slices,
                     uint32_t M, uint32_t N, uint32_t fusion, const Tensor &d,
                     const Tensor &out, uint32_t strideC);

  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(8); }
  std::vector<uint32_t> outputShape() const override { return {M_, N_}; }
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override { return "SplitKReduce"; }

private:
  uint32_t M_, N_, slices_, ldp_, strideC_, fusion_;
};

/// K blocks per split-K slice for an int8 GEMM of [M, K] x [N, K], or 0 when
/// the 128 x 128 tile grid already fills the GPU. CUT_NO_SPLITK=1 disables.
uint32_t qgemmSplitK(uint32_t M, uint32_t N, uint32_t K);

/// Rows up to this (at most 64) run the skinny Q4NK / Q6NK GEMMs (weights as
/// the m16 tensor-core operand, one 32- or 64-token tile, never split-K)
/// instead of the tiled ones. CUT_QGEMM_SKINNY=<rows> overrides (0 disables).
uint32_t qgemmSkinnyMaxRows();

/// The matmul ops below write C into a new [M, N] tensor, or into `out` when
/// given: then C's rows are `strideC` floats apart (0 = roundUp(N, 4)), which
/// lets several projections fill disjoint column ranges of one wider buffer
/// (out = a view starting at the first column). D uses the same stride.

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
                   const Tensor &d = {},
                   const Tensor &out = {},
                   uint32_t strideC = 0,
                   uint32_t splitK = 0);

  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override { return shaderKeyWith(2); }
  std::vector<uint32_t> outputShape() const override { return {M_, N_}; }
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override;

private:
  uint32_t M_, N_, K_, scaleAStride_, scaleBStride_, strideC_, fusion_;
  uint32_t splitK_ = 0, splits_ = 1; ///< split-K: K blocks per slice, slices
};

/// Matmul over row-major Q4 ("Q4NK", an exact re-encode of GGUF Q4_K)
/// weights: values Int8 [N, K/2] (per 32-weight block, byte j = q[j] |
/// q[j + 16] << 4), per-block 6-bit (sc, m) bytes Int8 [N, 2 * K/32] and
/// per-256 (d, dmin) Float16 pairs [N, 2 * K/256]; w = q * d*sc - dmin*m.
/// K must be a multiple of 256. Activations come from Q8QuantizeRowsOpNode.
/// Small M runs the __dp4a GEMV, larger M the int8 tensor-core GEMM. Native
/// CUDA only (DeviceCaps::int8Mma).
/// fusion: 0 = none, 1 = silu(C), 2 = C + D, 3 = C * D (D Float32 [M, N]).
class MatMulQ4NKOpNode : public OpNode {
public:
  MatMulQ4NKOpNode(TensorStore &store,
                   const Tensor &aValues,
                   const Tensor &aScales,
                   const Tensor &wValues,
                   const Tensor &wScales,
                   const Tensor &wSuper,
                   uint32_t fusion = 0,
                   const Tensor &d = {},
                   const Tensor &out = {},
                   uint32_t strideC = 0,
                   uint32_t splitK = 0);

  /// Rows up to this use the GEMV kernel.
  static constexpr uint32_t kGemvMaxRows = 4;
  /// Output rows per GEMV workgroup: 4 warps x GQ4_ROWS (GemvQ4NK.cu).
  static constexpr uint32_t kGemvBlockRows = 16;

  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override {
    return shaderKeyWith(gemv() ? 3 : !skinny_ ? 4 : M_ <= 32 ? 9 : 10);
  }
  std::vector<uint32_t> outputShape() const override { return {M_, N_}; }
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override;

private:
  bool gemv() const { return M_ <= kGemvMaxRows; }
  uint32_t splitK_ = 0, splits_ = 1; ///< split-K: K blocks per slice, slices
  uint32_t M_, N_, K_, scaleAStride_, scaleBStride_, strideC_, fusion_, dmStride_;
  bool skinny_ = false; ///< skinny GEMM (M <= qgemmSkinnyMaxRows())
};

/// Matmul over row-major Q6 ("Q6NK") weights, an exact re-encode of GGUF
/// Q6_K: lo Int8 [N, K/2] (low nibbles, Q4NK byte layout), hi Int8 [N, K/4]
/// (2-bit high parts), sc Int8 [N, K/16] (scale per 16 weights), d Float16
/// [N, K/256]; w = d * sc * (q - 32). K must be a multiple of 256.
/// Activations come from Q8QuantizeRowsOpNode. Small M runs the __dp4a GEMV,
/// larger M the int8 tensor-core GEMM. Native CUDA only (DeviceCaps::int8Mma).
class MatMulQ6NKOpNode : public OpNode {
public:
  MatMulQ6NKOpNode(TensorStore &store,
                   const Tensor &aValues,
                   const Tensor &aScales,
                   const Tensor &lo,
                   const Tensor &hi,
                   const Tensor &sc,
                   const Tensor &d,
                   uint32_t fusion = 0,
                   const Tensor &dTensor = {},
                   const Tensor &out = {},
                   uint32_t strideC = 0,
                   uint32_t splitK = 0);

  static constexpr uint32_t kGemvMaxRows = 4;
  /// Output rows per GEMV workgroup: 4 warps x GQ6_ROWS (GemvQ6NK.cu).
  static constexpr uint32_t kGemvBlockRows = 16;

  DataType outputDtype() const override { return DataType::Float32; }
  std::optional<std::vector<uint32_t>> shader() const override;
  size_t shaderKey() const override {
    return shaderKeyWith(gemv() ? 5 : !skinny_ ? 6 : M_ <= 32 ? 11 : 12);
  }
  std::vector<uint32_t> outputShape() const override { return {M_, N_}; }
  ThreadSize dispatchSize() const override;
  std::vector<uint8_t> pushConstants() const override;
  std::string displayName() const override;

private:
  uint32_t splitK_ = 0, splits_ = 1; ///< split-K: K blocks per slice, slices
  bool gemv() const { return M_ <= kGemvMaxRows; }
  uint32_t M_, N_, K_, scaleAStride_, strideC_, fusion_, scStride_, dStride_;
  bool skinny_ = false; ///< skinny GEMM (M <= qgemmSkinnyMaxRows())
};

} // namespace cut
