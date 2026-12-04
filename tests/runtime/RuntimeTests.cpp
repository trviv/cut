#include <gtest/gtest.h>

#include "impl/avgpool2d/AvgPool2DVariants.generated.h"
#include "impl/conv1d/Conv1DVariants.generated.h"
#include "impl/conv2d/Conv2DVariants.generated.h"
#include "impl/dequant/DequantOp.h"
#include "impl/matmul/MatMulQ4Variants.generated.h"
#include "impl/matmul/MatMulQ8Variants.generated.h"
#include "impl/matmul/MatMulVariants.generated.h"
#include "impl/maxpool2d/MaxPool2DVariants.generated.h"
#include "impl/reducedim/ReduceDimVariants.generated.h"
#include "impl/transpose/TransposeVariants.generated.h"
#include <ComputeCommon.h>
#include <ComputeOps.h>
#include <Operations.h>
#include <Runtime.h>
#include <SharedRuntime.h>

#include "harness/OpRefs.h"
#include "harness/OpRegistry.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cut {
namespace {

// ============================================================================
// Test Configuration
// ============================================================================

// All dimension counts to test (1D, 2D, 3D, 4D)
constexpr std::array<size_t, 4> kDimensionCounts = {1, 2, 3, 4};

// Dimension sizes to test (1-17)
constexpr uint32_t kMinDimSize = 1;
constexpr uint32_t kMaxDimSize = 17;

// Representative dimension sizes for comprehensive testing
// Include odd values: 1, 3, 7, 9, 13, 17

// All data types

// All binary operators (vec-vec variant tests)

// Binary operators valid for integer types (i/uvec4)

// All binary operators (vec-scalar variant tests)

// All unary operators

// Ternary operators
constexpr std::array<OperatorEnum, 2> kTernaryOps = {TernaryClamp,
                                                     TernarySelect};

// Reduction operators
constexpr std::array<OperatorEnum, 7> kReductionOps = {
    ReduceSum,  ReduceMean, ReduceMin, ReduceMax,
    ReduceProd, ReduceAny,  ReduceAll};

// Matrix operators
constexpr std::array<OperatorEnum, 3> kMatrixOps = {MatMul, Transpose, Dot};

// ============================================================================
// Helper Functions
// ============================================================================

// dataTypeName is provided by ComputeCommon.h

inline const char *backendName(BackendType backend) {
  return backend == BackendType::Vulkan ? "Vulkan" : "Unknown";
}

// IEEE 754 half-precision (float16) conversion utilities

// Helper to check if an operator has Vulkan shader support
// (New operators not yet implemented in shaders)
inline bool hasVulkanShaderSupport(OperatorEnum op) {
  switch (op) {
  // Binary operators with shader support
  case BinaryAdd:
  case BinarySub:
  case BinaryMul:
  case BinaryDiv:
  case BinaryMod:
  case BinaryPow:
  case BinaryFloorDiv:
  case BinaryEqual:
  case BinaryNotEqual:
  case BinaryLess:
  case BinaryLessEqual:
  case BinaryGreater:
  case BinaryGreaterEqual:
  case BinaryMin:
  case BinaryMax:
  case UnaryNeg:
  case UnaryAbs:
  case UnarySqrt:
  case UnarySquare:
  case UnaryReciprocal:
  case UnarySign:
  case UnaryExp:
  case UnaryLog:
  case UnaryLog2:
  case UnaryLog10:
  case UnarySin:
  case UnaryCos:
  case UnaryTan:
  case UnaryAsin:
  case UnaryAcos:
  case UnaryAtan:
  case UnarySinh:
  case UnaryCosh:
  case UnaryTanh:
  case UnaryFloor:
  case UnaryCeil:
  case UnaryRound:
  // Extended binary operators (bitwise, logical, special math)
  case BinaryBitwiseAnd:
  case BinaryBitwiseOr:
  case BinaryBitwiseXor:
  case BinaryLeftShift:
  case BinaryRightShift:
  case BinaryLogicalAnd:
  case BinaryLogicalOr:
  case BinaryLogicalXor:
  case BinaryAtan2:
  case BinaryHypot:
  case BinaryCopysign:
  case BinaryFmod:
  case BinaryLeakyRelu:
  // Extended unary operators
  case UnaryExpm1:
  case UnaryExp2:
  case UnaryLog1p:
  case UnaryCbrt:
  case UnaryDegrees:
  case UnaryRadians:
  case UnaryLogicalNot:
  case UnaryBitwiseNot:
  case UnaryRelu:
  case UnarySigmoid:
  case UnaryGelu:
  case UnarySilu:
  case UnarySoftplus:
  case UnaryIsNan:
  case UnaryIsInf:
  // Ternary operators
  case TernaryClamp:
  case TernarySelect:
  // Reduction operations
  case ReduceSum:
  case ReduceMean:
  case ReduceMin:
  case ReduceMax:
  case ReduceProd:
  case ReduceAny:
  case ReduceAll:
  // Matrix operations
  case MatMul:
  case Transpose:
  case Dot:
  // Tensor creation operations
  case Arange:
  case Linspace:
  case Zeros:
  case Ones:
  case Full:
  // Norm operations
  case Norm:
  // Extended unary activations (Phase 1)
  case UnaryRelu6:
  case UnaryElu:
  case UnarySelu:
  case UnaryCelu:
  case UnaryMish:
  case UnaryHardswish:
  case UnaryHardsigmoid:
  case UnaryHardtanh:
  case UnarySoftsign:
  case UnaryLogSigmoid:
  case UnaryTanhshrink:
  // Extended unary math (Phase 2)
  case UnaryRsqrt:
  case UnaryTrunc:
  case UnaryFrac:
  case UnaryAsinh:
  case UnaryAcosh:
  case UnaryAtanh:
  case UnaryIsFinite:
  // Extended binary operators (activations and log-sum-exp)
  case BinaryPrelu:
  case BinaryHardshrink:
  case BinarySoftshrink:
  case BinaryLogaddexp:
  case BinaryLogaddexp2:
  // Argmax/Argmin reductions
  case ReduceArgmax:
  case ReduceArgmin:
  // Cumulative scan operations
  case CumSum:
  case CumProd:
  // Prefix scan operations
  case PrefixScanExclusiveSum:
  case PrefixScanInclusiveSum:
  // Sort operations
  case SortBitonic:
  case SortRadix:
  case SortRadixOneSweep:
  // Dim-wise reductions
  case NormDim:
    return true;
  // Operators without shader support yet
  default:
    return false;
  }
}

// Generate shapes for testing given dimension count
// For multi-dimensional shapes, innermost dimension must be multiple of 4
// to avoid buffer padding issues with the current kernel implementation

// ============================================================================
// Reference Implementations for Operators
// ============================================================================






// ============================================================================
// Test Data Generation
// ============================================================================


// ============================================================================
// Parameterized Test Fixture
// ============================================================================

class RuntimeOperatorTest : public ::testing::Test {
protected:
  void SetUp() override {
    runtime_ = test::sharedRuntime();
    if (!runtime_) {
      GTEST_SKIP() << "Vulkan not available on this system";
    }
  }

  void TearDown() override { runtime_->flush(); }

  void initBackend(BackendType /* backend */) {
    // No-op: shared runtime is already initialized
  }

  Runtime *runtime_ = nullptr;
};

// ============================================================================
// Vulkan Backend Tests - All Operators
// ============================================================================

class VulkanBackendTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

// Test binary vec-vec operators across all data types.
// Retrofitted to drive the shared op-case registry (family "binary_vecvec"),
// so the correctness sweep and the op_bench perf path share one definition.
TEST_F(VulkanBackendTest, BinaryVecVecOperators) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "binary_vecvec")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    ASSERT_TRUE(static_cast<bool>(c.verify));
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0) << "no binary_vecvec cases found in registry";
}

// Test unary operators with Float32
TEST_F(VulkanBackendTest, UnaryOperators_Float32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "unary" || c.name.find("/f32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// Test unary operators with Int32 (registry-driven).
TEST_F(VulkanBackendTest, UnaryOperators_Int32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "unary" || c.name.find("/i32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// Test binary vec-scalar operators with Float32 (registry-driven).
TEST_F(VulkanBackendTest, BinaryVecScalarOperators_Float32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "binary_vecscalar" ||
        c.name.find("/f32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// ============================================================================
// Cross-Backend Consistency Tests
// ============================================================================

class DimensionSizeRangeTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(DimensionSizeRangeTest, AllSizes_1D_Float32) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryAdd;

  for (uint32_t size = kMinDimSize; size <= kMaxDimSize; ++size) {
    std::vector<uint32_t> shape = {size};
    const uint32_t elements = size;
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Size: " + std::to_string(size));

    auto dataA = generateTestData<float>(elements, 42);
    auto dataB = generateTestData<float>(elements, 123);

    auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
    auto bufferB = runtime_->createTensor(shape, dtype, dataB.data());

    auto bufferOut = runtime_->ops().binaryOp(op, bufferA, bufferB);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = dataA[i] + dataB[i];
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for size " << size;
    }
  }
}

// Test 2D shapes with various outer dimensions and aligned inner dimension
TEST_F(DimensionSizeRangeTest, AllSizes_2D_Float32) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryMul;

  // Outer dimension (h) can be any odd value, inner dimension (w) must be
  // multiple of 4
  constexpr std::array<uint32_t, 6> outerSizes = {1, 3, 7, 9, 13, 17};
  constexpr std::array<uint32_t, 4> innerSizes = {4, 8, 12, 16};
  for (uint32_t h : outerSizes) {
    for (uint32_t w : innerSizes) {
      std::vector<uint32_t> shape = {h, w};
      const uint32_t elements = h * w;
      const size_t bufferSize = elements * sizeof(float);

      SCOPED_TRACE("Shape: " + std::to_string(h) + "x" + std::to_string(w));

      auto dataA = generateTestData<float>(elements, 42);
      auto dataB = generateTestData<float>(elements, 123);

      auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
      auto bufferB = runtime_->createTensor(shape, dtype, dataB.data());

      auto bufferOut = runtime_->ops().binaryOp(op, bufferA, bufferB);

      std::vector<float> output(elements);
      runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

      for (uint32_t i = 0; i < elements; ++i) {
        float expected = dataA[i] * dataB[i];
        ASSERT_NEAR(output[i], expected, 1e-5f) << "Mismatch at index " << i;
      }
    }
  }
}

// Test 3D shapes with various outer dimensions and aligned inner dimension
TEST_F(DimensionSizeRangeTest, AllSizes_3D_Float32) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinarySub;

  // Outer dimensions can be odd values, innermost must be multiple of 4
  constexpr std::array<uint32_t, 4> outerSizes = {1, 3, 7, 9};
  constexpr std::array<uint32_t, 4> innerSizes = {4, 8, 12, 16};
  for (uint32_t d : outerSizes) {
    for (uint32_t h : outerSizes) {
      for (uint32_t w : innerSizes) {
        std::vector<uint32_t> shape = {d, h, w};
        const uint32_t elements = d * h * w;
        const size_t bufferSize = elements * sizeof(float);

        SCOPED_TRACE("Shape: " + std::to_string(d) + "x" + std::to_string(h) +
                     "x" + std::to_string(w));

        auto dataA = generateTestData<float>(elements, 42);
        auto dataB = generateTestData<float>(elements, 123);

        auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
        auto bufferB = runtime_->createTensor(shape, dtype, dataB.data());

        auto bufferOut = runtime_->ops().binaryOp(op, bufferA, bufferB);

        std::vector<float> output(elements);
        runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

        for (uint32_t i = 0; i < elements; ++i) {
          float expected = dataA[i] - dataB[i];
          ASSERT_NEAR(output[i], expected, 1e-5f) << "Mismatch at index " << i;
        }
      }
    }
  }
}

// Test 4D shapes with various outer dimensions and aligned inner dimension
TEST_F(DimensionSizeRangeTest, AllSizes_4D_Float32) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryDiv;

  // Outer dimensions can be odd values, innermost must be multiple of 4
  constexpr std::array<uint32_t, 3> outerSizes = {1, 3, 7};
  constexpr std::array<uint32_t, 4> innerSizes = {4, 8, 12, 16};
  for (uint32_t n : outerSizes) {
    for (uint32_t c : outerSizes) {
      for (uint32_t h : outerSizes) {
        for (uint32_t w : innerSizes) {
          std::vector<uint32_t> shape = {n, c, h, w};
          const uint32_t elements = n * c * h * w;
          const size_t bufferSize = elements * sizeof(float);

          SCOPED_TRACE("Shape: " + std::to_string(n) + "x" + std::to_string(c) +
                       "x" + std::to_string(h) + "x" + std::to_string(w));

          auto dataA = generateTestData<float>(elements, 42);
          auto dataB = generateTestData<float>(elements, 123);
          // Avoid division by zero
          for (auto &v : dataB) {
            if (v < 0.1f)
              v = 0.1f;
          }

          auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
          auto bufferB = runtime_->createTensor(shape, dtype, dataB.data());

          auto bufferOut = runtime_->ops().binaryOp(op, bufferA, bufferB);

          std::vector<float> output(elements);
          runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

          for (uint32_t i = 0; i < elements; ++i) {
            float expected = dataA[i] / dataB[i];
            ASSERT_NEAR(output[i], expected, 1e-4f)
                << "Mismatch at index " << i;
          }
        }
      }
    }
  }
}

// ============================================================================
// Non-Aligned Innermost Dimension Tests
// ============================================================================

// Tests for multi-dimensional shapes where innermost dimension is NOT a
// multiple of 4 (1, 3, 5, 11, 13). These tests verify that the
// calculateAlignedElements function properly handles alignment.

class NonAlignedInnermostTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

// Test 2D shapes with non-aligned innermost dimensions
TEST_F(NonAlignedInnermostTest, BinaryVecVec_2D_InnermostDim1) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryAdd;

  for (uint32_t outer : {2u, 5u, 7u}) {
    std::vector<uint32_t> shape = {outer, 1};
    const uint32_t elements = totalElements(shape);
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Shape: " + shapeToString(shape));

    auto dataA = generateTestData<float>(elements, 42);
    auto dataB = generateTestData<float>(elements, 123);

    auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
    auto bufferB = runtime_->createTensor(shape, dtype, dataB.data());

    auto bufferOut = runtime_->ops().binaryOp(op, bufferA, bufferB);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = dataA[i] + dataB[i];
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for shape " << shapeToString(shape);
    }
  }
}

TEST_F(NonAlignedInnermostTest, BinaryVecVec_2D_InnermostDim3) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryMul;

  for (uint32_t outer : {2u, 5u, 7u}) {
    std::vector<uint32_t> shape = {outer, 3};
    const uint32_t elements = totalElements(shape);
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Shape: " + shapeToString(shape));

    auto dataA = generateTestData<float>(elements, 42);
    auto dataB = generateTestData<float>(elements, 123);

    auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
    auto bufferB = runtime_->createTensor(shape, dtype, dataB.data());

    auto bufferOut = runtime_->ops().binaryOp(op, bufferA, bufferB);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = dataA[i] * dataB[i];
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for shape " << shapeToString(shape);
    }
  }
}

TEST_F(NonAlignedInnermostTest, BinaryVecVec_2D_InnermostDim5) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinarySub;

  for (uint32_t outer : {2u, 5u, 7u}) {
    std::vector<uint32_t> shape = {outer, 5};
    const uint32_t elements = totalElements(shape);
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Shape: " + shapeToString(shape));

    auto dataA = generateTestData<float>(elements, 42);
    auto dataB = generateTestData<float>(elements, 123);

    auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
    auto bufferB = runtime_->createTensor(shape, dtype, dataB.data());

    auto bufferOut = runtime_->ops().binaryOp(op, bufferA, bufferB);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = dataA[i] - dataB[i];
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for shape " << shapeToString(shape);
    }
  }
}

TEST_F(NonAlignedInnermostTest, BinaryVecVec_2D_InnermostDim11) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryAdd;

  for (uint32_t outer : {2u, 3u, 5u}) {
    std::vector<uint32_t> shape = {outer, 11};
    const uint32_t elements = totalElements(shape);
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Shape: " + shapeToString(shape));

    auto dataA = generateTestData<float>(elements, 42);
    auto dataB = generateTestData<float>(elements, 123);

    auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
    auto bufferB = runtime_->createTensor(shape, dtype, dataB.data());

    auto bufferOut = runtime_->ops().binaryOp(op, bufferA, bufferB);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = dataA[i] + dataB[i];
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for shape " << shapeToString(shape);
    }
  }
}

TEST_F(NonAlignedInnermostTest, BinaryVecVec_2D_InnermostDim13) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryMul;

  for (uint32_t outer : {2u, 3u, 5u}) {
    std::vector<uint32_t> shape = {outer, 13};
    const uint32_t elements = totalElements(shape);
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Shape: " + shapeToString(shape));

    auto dataA = generateTestData<float>(elements, 42);
    auto dataB = generateTestData<float>(elements, 123);

    auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
    auto bufferB = runtime_->createTensor(shape, dtype, dataB.data());

    auto bufferOut = runtime_->ops().binaryOp(op, bufferA, bufferB);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = dataA[i] * dataB[i];
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for shape " << shapeToString(shape);
    }
  }
}

// Test 3D shapes with non-aligned innermost dimensions
TEST_F(NonAlignedInnermostTest, BinaryVecVec_3D_NonAlignedInnermost) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryAdd;

  // Test innermost dimensions 1, 3, 5, 11, 13
  for (uint32_t innerDim : {1u, 3u, 5u, 11u, 13u}) {
    std::vector<uint32_t> shape = {2, 3, innerDim};
    const uint32_t elements = totalElements(shape);
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Shape: " + shapeToString(shape));

    auto dataA = generateTestData<float>(elements, 42);
    auto dataB = generateTestData<float>(elements, 123);

    auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
    auto bufferB = runtime_->createTensor(shape, dtype, dataB.data());

    auto bufferOut = runtime_->ops().binaryOp(op, bufferA, bufferB);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = dataA[i] + dataB[i];
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for shape " << shapeToString(shape);
    }
  }
}

// Test 4D shapes with non-aligned innermost dimensions
TEST_F(NonAlignedInnermostTest, BinaryVecVec_4D_NonAlignedInnermost) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryMul;

  // Test innermost dimensions 1, 3, 5, 11, 13
  for (uint32_t innerDim : {1u, 3u, 5u, 11u, 13u}) {
    std::vector<uint32_t> shape = {2, 2, 3, innerDim};
    const uint32_t elements = totalElements(shape);
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Shape: " + shapeToString(shape));

    auto dataA = generateTestData<float>(elements, 42);
    auto dataB = generateTestData<float>(elements, 123);

    auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
    auto bufferB = runtime_->createTensor(shape, dtype, dataB.data());

    auto bufferOut = runtime_->ops().binaryOp(op, bufferA, bufferB);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = dataA[i] * dataB[i];
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for shape " << shapeToString(shape);
    }
  }
}

// Test unary operators with non-aligned innermost dimensions
TEST_F(NonAlignedInnermostTest, Unary_2D_NonAlignedInnermost) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = UnaryNeg;

  // Test innermost dimensions 1, 3, 5, 11, 13
  for (uint32_t innerDim : {1u, 3u, 5u, 11u, 13u}) {
    std::vector<uint32_t> shape = {4, innerDim};
    const uint32_t elements = totalElements(shape);
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Shape: " + shapeToString(shape));

    auto dataIn = generateTestData<float>(elements, 42);

    auto bufferIn = runtime_->createTensor(shape, dtype, dataIn.data());

    auto bufferOut = runtime_->ops().unaryOp(op, bufferIn);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = -dataIn[i];
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for shape " << shapeToString(shape);
    }
  }
}

// Test vec-scalar operators with non-aligned innermost dimensions
TEST_F(NonAlignedInnermostTest, VecScalar_2D_NonAlignedInnermost) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryMul;
  const float scalar = 2.5f;

  // Test innermost dimensions 1, 3, 5, 11, 13
  for (uint32_t innerDim : {1u, 3u, 5u, 11u, 13u}) {
    std::vector<uint32_t> shape = {4, innerDim};
    const uint32_t elements = totalElements(shape);
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Shape: " + shapeToString(shape));

    auto dataA = generateTestData<float>(elements, 42);

    auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());

    auto bufferOut = runtime_->ops().binaryOp(op, bufferA, scalar);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = dataA[i] * scalar;
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for shape " << shapeToString(shape);
    }
  }
}

// Vulkan backend tests with non-aligned innermost dimensions
class VulkanNonAlignedInnermostTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(VulkanNonAlignedInnermostTest, BinaryVecVec_2D_NonAlignedInnermost) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryAdd;

  // Test innermost dimensions 1, 3, 5, 11, 13
  for (uint32_t innerDim : {1u, 3u, 5u, 11u, 13u}) {
    for (uint32_t outer : {2u, 3u, 5u}) {
      std::vector<uint32_t> shape = {outer, innerDim};
      const uint32_t elements = totalElements(shape);
      const size_t bufferSize = elements * sizeof(float);

      SCOPED_TRACE("Shape: " + shapeToString(shape));

      auto dataA = generateTestData<float>(elements, 42);
      auto dataB = generateTestData<float>(elements, 123);

      auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
      auto bufferB = runtime_->createTensor(shape, dtype, dataB.data());

      auto bufferOut = runtime_->ops().binaryOp(op, bufferA, bufferB);

      std::vector<float> output(elements);
      runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

      for (uint32_t i = 0; i < elements; ++i) {
        float expected = dataA[i] + dataB[i];
        ASSERT_NEAR(output[i], expected, 1e-5f)
            << "Mismatch at index " << i << " for shape "
            << shapeToString(shape);
      }
    }
  }
}

TEST_F(VulkanNonAlignedInnermostTest, BinaryVecVec_3D_NonAlignedInnermost) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryMul;

  // Test innermost dimensions 1, 3, 5, 11, 13
  for (uint32_t innerDim : {1u, 3u, 5u, 11u, 13u}) {
    std::vector<uint32_t> shape = {2, 3, innerDim};
    const uint32_t elements = totalElements(shape);
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Shape: " + shapeToString(shape));

    auto dataA = generateTestData<float>(elements, 42);
    auto dataB = generateTestData<float>(elements, 123);

    auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
    auto bufferB = runtime_->createTensor(shape, dtype, dataB.data());

    auto bufferOut = runtime_->ops().binaryOp(op, bufferA, bufferB);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = dataA[i] * dataB[i];
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for shape " << shapeToString(shape);
    }
  }
}

TEST_F(VulkanNonAlignedInnermostTest, BinaryVecVec_4D_NonAlignedInnermost) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinarySub;

  // Test innermost dimensions 1, 3, 5, 11, 13
  for (uint32_t innerDim : {1u, 3u, 5u, 11u, 13u}) {
    std::vector<uint32_t> shape = {2, 2, 3, innerDim};
    const uint32_t elements = totalElements(shape);
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Shape: " + shapeToString(shape));

    auto dataA = generateTestData<float>(elements, 42);
    auto dataB = generateTestData<float>(elements, 123);

    auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
    auto bufferB = runtime_->createTensor(shape, dtype, dataB.data());

    auto bufferOut = runtime_->ops().binaryOp(op, bufferA, bufferB);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = dataA[i] - dataB[i];
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for shape " << shapeToString(shape);
    }
  }
}

TEST_F(VulkanNonAlignedInnermostTest, Unary_NonAlignedInnermost) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = UnarySquare;

  // Test innermost dimensions 1, 3, 5, 11, 13
  for (uint32_t innerDim : {1u, 3u, 5u, 11u, 13u}) {
    std::vector<uint32_t> shape = {3, innerDim};
    const uint32_t elements = totalElements(shape);
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Shape: " + shapeToString(shape));

    auto dataIn = generateTestData<float>(elements, 42);

    auto bufferIn = runtime_->createTensor(shape, dtype, dataIn.data());

    auto bufferOut = runtime_->ops().unaryOp(op, bufferIn);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = dataIn[i] * dataIn[i];
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for shape " << shapeToString(shape);
    }
  }
}

// Test reduction operators with Float32 on Vulkan
TEST_F(VulkanBackendTest, ReductionOperators_Float32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "reduce" || c.name.find("/f32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// Test ternary clamp operator with Float32 on Vulkan
TEST_F(VulkanBackendTest, TernaryClamp_Float32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "ternary" || c.name.find("clamp/f32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// Test ternary select operator with Float32 on Vulkan (registry-driven).
TEST_F(VulkanBackendTest, TernarySelect_Float32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "ternary" || c.name.find("select/f32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// ============================================================================
// Dimension-wise Reduction Tests
// ============================================================================

// Dim reduction operators


// Test dim reduction operators on 2D tensors reducing along dim 0
TEST_F(VulkanBackendTest, DimReductionOperators_2D_Dim0) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "dimreduce" || c.name.find("/2d_dim0") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// Test dim reduction operators on 2D tensors reducing along dim 1
TEST_F(VulkanBackendTest, DimReductionOperators_2D_Dim1) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "dimreduce" || c.name.find("/2d_dim1") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// Test dim reduction on 3D tensor reducing along the middle dimension
TEST_F(VulkanBackendTest, DimReductionOperators_3D_MiddleDim) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "dimreduce" || c.name.find("/3d_mid") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// ============================================================================
// Dimension-wise Norm Tests
// ============================================================================

// Test NormDim on 2D tensors reducing along dim 0
TEST_F(VulkanBackendTest, NormDim_2D_Dim0) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "normdim/2d_dim0")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// Test NormDim on 2D tensors reducing along dim 1
TEST_F(VulkanBackendTest, NormDim_2D_Dim1) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "normdim/2d_dim1")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// Test NormDim on 3D tensor reducing along middle dimension
TEST_F(VulkanBackendTest, NormDim_3D_MiddleDim) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "normdim/3d_mid")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// Test NormDim with known values (3-4-5 triangle)
TEST_F(VulkanBackendTest, NormDim_KnownValues) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "normdim/known")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// ============================================================================
// Buffer View Tests (Runtime Level)
// ============================================================================

TEST_F(VulkanBackendTest, BufferView_BinaryOp) {
  constexpr uint32_t elements = 64;
  constexpr size_t bufferSize = elements * sizeof(float);

  // Create parent tensor with 128 floats of known data
  std::vector<float> parentData(128);
  for (uint32_t i = 0; i < 128; ++i) {
    parentData[i] = static_cast<float>(i);
  }
  auto parent =
      runtime_->createTensor({128}, DataType::Float32, parentData.data());

  // Create two views via TensorStore
  auto viewA = runtime_->store().createTensorView(parent, 0, {elements},
                                                  DataType::Float32);
  auto viewB = runtime_->store().createTensorView(parent, 256, {elements},
                                                  DataType::Float32);

  // Perform add: viewA + viewB -> result
  auto result = runtime_->ops().binaryOp(BinaryAdd, viewA, viewB);

  std::vector<float> output(elements);
  runtime_->copyFromTensor(result, output.data(), bufferSize);

  for (uint32_t i = 0; i < elements; ++i) {
    float expected = static_cast<float>(i) + static_cast<float>(i + 64);
    EXPECT_FLOAT_EQ(expected, output[i]) << "Element " << i;
  }
}

TEST_F(VulkanBackendTest, BufferView_RefCounting) {
  auto parent = runtime_->createTensor({256}, DataType::Float32);
  auto view =
      runtime_->store().createTensorView(parent, 0, {64}, DataType::Float32);

  // Drop parent handle — view's parentHandle_ keeps parent alive
  parent.reset();
  EXPECT_TRUE(view);

  // View should still be usable for a binary op with another tensor
  std::vector<float> data(64, 1.0f);
  auto other = runtime_->createTensor({64}, DataType::Float32, data.data());
  auto result = runtime_->ops().binaryOp(BinaryAdd, view, other);

  std::vector<float> output(64);
  runtime_->copyFromTensor(result, output.data(), 64 * sizeof(float));

  // Result should not crash; values depend on uninitialized parent data + 1.0
  // Just verify we got valid output without crashing
  EXPECT_EQ(output.size(), 64u);

  // Drop view — parent ref count drops, both destroyed
  view.reset();
}

// ============================================================================
// Runtime Lifecycle Tests
// ============================================================================

class RuntimeLifecycleTest : public ::testing::Test {};

TEST_F(RuntimeLifecycleTest, DefaultConstruction) {
  Runtime runtime;
  ASSERT_EQ(runtime.currentBackend(), BackendType::Vulkan);
}

TEST_F(RuntimeLifecycleTest, VulkanInitialization) {
  Runtime runtime;
  if (runtime.isVulkanAvailable()) {
    ASSERT_NO_THROW(runtime.init(BackendType::Vulkan));
    ASSERT_EQ(runtime.currentBackend(), BackendType::Vulkan);
    runtime.shutdown();
  } else {
    ASSERT_THROW(runtime.init(BackendType::Vulkan), std::runtime_error);
  }
}

TEST_F(RuntimeLifecycleTest, MultipleInitShutdown) {
  Runtime runtime;

  if (!runtime.isVulkanAvailable()) {
    GTEST_SKIP() << "Vulkan not available";
  }

  // First cycle
  runtime.init(BackendType::Vulkan);
  {
    auto buf1 = runtime.createTensorEmpty({16}, DataType::Float32);
    ASSERT_TRUE(buf1);
  } // buf1 goes out of scope here
  runtime.shutdown();

  // Second cycle
  runtime.init(BackendType::Vulkan);
  {
    auto buf2 = runtime.createTensorEmpty({16}, DataType::Float32);
    ASSERT_TRUE(buf2);
  } // buf2 goes out of scope here
  runtime.shutdown();
}

// ============================================================================
// Argmax/Argmin Tests
// ============================================================================

class ArgmaxArgminTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(ArgmaxArgminTest, GlobalArgmax_Float32) {
  const DataType dtype = DataType::Float32;
  std::vector<float> data = {1.0f, 5.0f, 3.0f, 9.0f, 2.0f, 7.0f, 4.0f, 6.0f};
  const uint32_t elements = static_cast<uint32_t>(data.size());

  auto bufferIn = runtime_->createTensor({elements}, dtype, data.data());

  auto outTensor = runtime_->ops().reduce(ReduceArgmax, bufferIn);
  float output = 0.0f;
  runtime_->copyFromTensor(outTensor, &output, sizeof(float));

  ASSERT_EQ(static_cast<int>(output), 3)
      << "Argmax should be index 3 (value 9.0)";
}

TEST_F(ArgmaxArgminTest, GlobalArgmin_Float32) {
  const DataType dtype = DataType::Float32;
  std::vector<float> data = {5.0f, 3.0f, 1.0f, 9.0f, 2.0f, 7.0f, 4.0f, 6.0f};
  const uint32_t elements = static_cast<uint32_t>(data.size());

  auto bufferIn = runtime_->createTensor({elements}, dtype, data.data());

  auto outTensor = runtime_->ops().reduce(ReduceArgmin, bufferIn);
  float output = 0.0f;
  runtime_->copyFromTensor(outTensor, &output, sizeof(float));

  ASSERT_EQ(static_cast<int>(output), 2)
      << "Argmin should be index 2 (value 1.0)";
}

TEST_F(ArgmaxArgminTest, GlobalArgmax_LargeTensor) {
  const DataType dtype = DataType::Float32;
  const uint32_t elements = 1024;
  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dist(-100.0f, 100.0f);

  std::vector<float> data(elements);
  for (auto &v : data)
    v = dist(gen);

  // Find expected argmax
  int expectedIdx = 0;
  for (uint32_t i = 1; i < elements; ++i) {
    if (data[i] > data[expectedIdx])
      expectedIdx = static_cast<int>(i);
  }

  auto bufferIn = runtime_->createTensor({elements}, dtype, data.data());

  auto outTensor = runtime_->ops().reduce(ReduceArgmax, bufferIn);
  float output = 0.0f;
  runtime_->copyFromTensor(outTensor, &output, sizeof(float));

  ASSERT_EQ(static_cast<int>(output), expectedIdx);
}

TEST_F(ArgmaxArgminTest, DimArgmax_2D_Dim0) {
  const DataType dtype = DataType::Float32;
  // 3x4 matrix, find argmax along dim 0 (across rows)
  std::vector<float> data = {
      1.0f, 9.0f, 3.0f, 2.0f, // row 0
      7.0f, 4.0f, 8.0f, 5.0f, // row 1
      6.0f, 2.0f, 1.0f, 10.0f // row 2
  };
  std::vector<uint32_t> shape = {3, 4};

  auto bufferIn = runtime_->createTensor(shape, dtype, data.data());

  auto bufferOut = runtime_->ops().reduce(ReduceArgmax, bufferIn, 0);

  std::vector<float> output(4);
  runtime_->copyFromTensor(bufferOut, output.data(), 4 * sizeof(float));

  // Expected: col 0->row 1 (7), col 1->row 0 (9), col 2->row 1 (8), col 3->row
  // 2 (10)
  ASSERT_EQ(static_cast<int>(output[0]), 1);
  ASSERT_EQ(static_cast<int>(output[1]), 0);
  ASSERT_EQ(static_cast<int>(output[2]), 1);
  ASSERT_EQ(static_cast<int>(output[3]), 2);
}

TEST_F(ArgmaxArgminTest, DimArgmin_2D_Dim0) {
  const DataType dtype = DataType::Float32;
  // Same data as above
  std::vector<float> data = {1.0f, 9.0f, 3.0f, 2.0f, 7.0f, 4.0f,
                             8.0f, 5.0f, 6.0f, 2.0f, 1.0f, 10.0f};
  std::vector<uint32_t> shape = {3, 4};

  auto bufferIn = runtime_->createTensor(shape, dtype, data.data());

  auto bufferOut = runtime_->ops().reduce(ReduceArgmin, bufferIn, 0);

  std::vector<float> output(4);
  runtime_->copyFromTensor(bufferOut, output.data(), 4 * sizeof(float));

  // Expected: col 0->row 0 (1), col 1->row 2 (2), col 2->row 2 (1), col 3->row
  // 0 (2)
  ASSERT_EQ(static_cast<int>(output[0]), 0);
  ASSERT_EQ(static_cast<int>(output[1]), 2);
  ASSERT_EQ(static_cast<int>(output[2]), 2);
  ASSERT_EQ(static_cast<int>(output[3]), 0);
}

// ============================================================================
// Cumulative Scan Tests
// ============================================================================

class CumsumCumprodTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(CumsumCumprodTest, CumSum_1D) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "cumulative/cumsum_1d")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(CumsumCumprodTest, CumProd_1D) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "cumulative/cumprod_1d")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(CumsumCumprodTest, CumSum_2D_Dim0) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "cumulative/cumsum_2d_dim0")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(CumsumCumprodTest, CumProd_2D_Dim0) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "cumulative/cumprod_2d_dim0")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(CumsumCumprodTest, CumSum_2D_Dim1) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "cumulative/cumsum_2d_dim1")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(CumsumCumprodTest, CumProd_2D_Dim1) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "cumulative/cumprod_2d_dim1")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(CumsumCumprodTest, CumSum_Large_1D_MultiPass) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "cumulative/cumsum_large_multipass")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(CumsumCumprodTest, CumSum_Large_1D_ManyWorkgroups) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "cumulative/cumsum_large_manyworkgroups")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(CumsumCumprodTest, CumSum_3D_AllDims) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "cumulative/cumsum_3d_alldims")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(CumsumCumprodTest, CumProd_Large_1D_MultiPass) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "cumulative/cumprod_large_multipass")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// Extended Activation & Math Shader Compilation Tests
// ============================================================================

class NewOpsShaderCompileTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(NewOpsShaderCompileTest, AllNewUnaryActivations_Compile) {
  const DataType dtype = DataType::Float32;
  constexpr std::array<OperatorEnum, 11> kNewUnaryActivations = {
      UnaryRelu6,    UnaryElu,        UnarySelu,        UnaryCelu,
      UnaryMish,     UnaryHardswish,  UnaryHardsigmoid, UnaryHardtanh,
      UnarySoftsign, UnaryLogSigmoid, UnaryTanhshrink};

  std::vector<float> dataIn = {-2.0f, -1.0f, 0.0f, 1.0f,
                               2.0f,  3.0f,  5.0f, 7.0f};
  const uint32_t elements = static_cast<uint32_t>(dataIn.size());
  const size_t bufferSize = elements * sizeof(float);

  auto bufferIn = runtime_->createTensor({elements}, dtype, dataIn.data());
  ComputeHandle bufferOut;

  for (OperatorEnum op : kNewUnaryActivations) {
    SCOPED_TRACE(std::string("Op: ") + operatorName(op));

    ASSERT_NO_THROW({ bufferOut = runtime_->ops().unaryOp(op, bufferIn); });

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = unaryRef(op, dataIn[i]);
      if (std::isfinite(expected)) {
        ASSERT_NEAR(output[i], expected, 1e-3f)
            << "Mismatch at index " << i << " for " << operatorName(op);
      }
    }
  }
}

TEST_F(NewOpsShaderCompileTest, AllNewUnaryMath_Compile) {
  const DataType dtype = DataType::Float32;
  constexpr std::array<OperatorEnum, 7> kNewUnaryMath = {
      UnaryRsqrt, UnaryTrunc, UnaryFrac,    UnaryAsinh,
      UnaryAcosh, UnaryAtanh, UnaryIsFinite};

  // Values suitable for all these functions (acosh requires >= 1, atanh
  // requires |x| < 1)
  std::vector<float> dataIn = {0.1f, 0.5f, 0.9f, 1.5f, 2.0f, 3.0f, 5.0f, 10.0f};
  const uint32_t elements = static_cast<uint32_t>(dataIn.size());
  const size_t bufferSize = elements * sizeof(float);

  auto bufferIn = runtime_->createTensor({elements}, dtype, dataIn.data());
  ComputeHandle bufferOut;

  for (OperatorEnum op : kNewUnaryMath) {
    SCOPED_TRACE(std::string("Op: ") + operatorName(op));

    ASSERT_NO_THROW({ bufferOut = runtime_->ops().unaryOp(op, bufferIn); });

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = unaryRef(op, dataIn[i]);
      if (std::isfinite(expected)) {
        ASSERT_NEAR(output[i], expected, 1e-4f)
            << "Mismatch at index " << i << " for " << operatorName(op);
      }
    }
  }
}

TEST_F(NewOpsShaderCompileTest, NewBinaryVecVec_Logaddexp) {
  const DataType dtype = DataType::Float32;
  std::vector<float> dataA = {1.0f,  2.0f, 3.0f, -1.0f,
                              -2.0f, 0.0f, 5.0f, 10.0f};
  std::vector<float> dataB = {2.0f, 1.0f, 3.0f, 0.0f, -3.0f, 0.0f, 4.0f, 9.0f};
  const uint32_t elements = static_cast<uint32_t>(dataA.size());
  const size_t bufferSize = elements * sizeof(float);

  auto bufA = runtime_->createTensor({elements}, dtype, dataA.data());
  auto bufB = runtime_->createTensor({elements}, dtype, dataB.data());
  ComputeHandle bufOut;

  for (OperatorEnum op : {BinaryLogaddexp, BinaryLogaddexp2}) {
    SCOPED_TRACE(std::string("Op: ") + operatorName(op));

    bufOut = runtime_->ops().binaryOp(op, bufA, bufB);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = binaryVecVecRef(op, dataA[i], dataB[i]);
      ASSERT_NEAR(output[i], expected, 1e-4f)
          << "Mismatch at index " << i << " for " << operatorName(op);
    }
  }
}

TEST_F(NewOpsShaderCompileTest, NewBinaryVecScalar_ParameterizedActivations) {
  const DataType dtype = DataType::Float32;
  std::vector<float> dataA = {-3.0f, -1.0f, -0.5f, 0.0f,
                              0.5f,  1.0f,  2.0f,  3.0f};
  const uint32_t elements = static_cast<uint32_t>(dataA.size());
  const size_t bufferSize = elements * sizeof(float);
  const float scalar = 0.5f;

  auto bufA = runtime_->createTensor({elements}, dtype, dataA.data());
  ComputeHandle bufOut;

  for (OperatorEnum op : {BinaryPrelu, BinaryHardshrink, BinarySoftshrink,
                          BinaryLogaddexp, BinaryLogaddexp2}) {
    SCOPED_TRACE(std::string("Op: ") + operatorName(op));

    bufOut = runtime_->ops().binaryOp(op, bufA, scalar);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = binaryVecScalarRef(op, dataA[i], scalar);
      if (std::isfinite(expected)) {
        ASSERT_NEAR(output[i], expected, 1e-4f)
            << "Mismatch at index " << i << " for " << operatorName(op);
      }
    }
  }
}

// ============================================================================
// Multi-Workgroup Reduce Tests
// ============================================================================

class MultiWorkgroupReduceTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(MultiWorkgroupReduceTest, ReduceSum_LargeArray) {
  // Tests that trigger multi-workgroup reduce (>65536 elements)
  for (uint32_t elements : {257u, 1000u, 4096u, 65537u, 100000u}) {
    SCOPED_TRACE("elements=" + std::to_string(elements));

    auto data = generateTestData<float>(elements, 42);
    auto bufIn =
        runtime_->createTensor({elements}, DataType::Float32, data.data());

    auto outTensor = runtime_->ops().reduce(ReduceSum, bufIn);
    float output = 0.0f;
    runtime_->copyFromTensor(outTensor, &output, sizeof(float));

    float expected = reduceRef<float>(ReduceSum, data);
    ASSERT_NEAR(output, expected, std::abs(expected) * 1e-3f + 1e-3f)
        << "ReduceSum mismatch for " << elements << " elements";
  }
}

TEST_F(MultiWorkgroupReduceTest, ReduceMean_LargeArray) {
  for (uint32_t elements : {1000u, 65537u, 100000u}) {
    SCOPED_TRACE("elements=" + std::to_string(elements));

    auto data = generateTestData<float>(elements, 42);
    auto bufIn =
        runtime_->createTensor({elements}, DataType::Float32, data.data());

    auto outTensor = runtime_->ops().reduce(ReduceMean, bufIn);
    float output = 0.0f;
    runtime_->copyFromTensor(outTensor, &output, sizeof(float));

    float expected = reduceRef<float>(ReduceMean, data);
    ASSERT_NEAR(output, expected, std::abs(expected) * 1e-3f + 1e-3f)
        << "ReduceMean mismatch for " << elements << " elements";
  }
}

TEST_F(MultiWorkgroupReduceTest, ReduceMinMax_LargeArray) {
  uint32_t elements = 100000u;
  auto data = generateTestData<float>(elements, 42);
  auto bufIn =
      runtime_->createTensor({elements}, DataType::Float32, data.data());

  // Test ReduceMin
  {
    auto outTensor = runtime_->ops().reduce(ReduceMin, bufIn);
    float output = 0.0f;
    runtime_->copyFromTensor(outTensor, &output, sizeof(float));

    float expected = reduceRef<float>(ReduceMin, data);
    ASSERT_NEAR(output, expected, 1e-5f) << "ReduceMin mismatch";
  }

  // Test ReduceMax
  {
    auto outTensor = runtime_->ops().reduce(ReduceMax, bufIn);
    float output = 0.0f;
    runtime_->copyFromTensor(outTensor, &output, sizeof(float));

    float expected = reduceRef<float>(ReduceMax, data);
    ASSERT_NEAR(output, expected, 1e-5f) << "ReduceMax mismatch";
  }
}

TEST_F(MultiWorkgroupReduceTest, ReduceProd_LargeArray) {
  // Use smaller values to avoid overflow
  uint32_t elements = 1000u;
  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dist(0.99f, 1.01f);
  std::vector<float> data(elements);
  for (auto &v : data)
    v = dist(gen);

  auto bufIn =
      runtime_->createTensor({elements}, DataType::Float32, data.data());

  auto outTensor = runtime_->ops().reduce(ReduceProd, bufIn);
  float output = 0.0f;
  runtime_->copyFromTensor(outTensor, &output, sizeof(float));

  float expected = reduceRef<float>(ReduceProd, data);
  ASSERT_NEAR(output, expected, std::abs(expected) * 1e-2f + 1e-5f)
      << "ReduceProd mismatch";
}

TEST_F(MultiWorkgroupReduceTest, SmallArrayStillWorks) {
  // Verify small arrays (<=256) still use single-workgroup path
  for (uint32_t elements : {1u, 4u, 100u, 256u}) {
    SCOPED_TRACE("elements=" + std::to_string(elements));

    auto data = generateTestData<float>(elements, 42);
    auto bufIn =
        runtime_->createTensor({elements}, DataType::Float32, data.data());

    auto outTensor = runtime_->ops().reduce(ReduceSum, bufIn);
    float output = 0.0f;
    runtime_->copyFromTensor(outTensor, &output, sizeof(float));

    float expected = reduceRef<float>(ReduceSum, data);
    ASSERT_NEAR(output, expected, std::abs(expected) * 1e-4f + 1e-5f);
  }
}

// ============================================================================
// Prefix Scan Tests
// ============================================================================

class PrefixScanTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(PrefixScanTest, ExclusiveSum_Small) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "prefixscan/exclusive_small")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(PrefixScanTest, ExclusiveSum_Large) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "prefixscan/exclusive_large")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(PrefixScanTest, InclusiveSum_Small) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "prefixscan/inclusive_small")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(PrefixScanTest, InclusiveSum_Large) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "prefixscan/inclusive_large")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// Bitonic Sort Tests (Float32)
// ============================================================================

class BitonicSortTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(BitonicSortTest, Sort_SmallArrays) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/bitonic_small")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(BitonicSortTest, Sort_LargeArray) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/bitonic_large")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(BitonicSortTest, Sort_AlreadySorted) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/bitonic_alreadysorted")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(BitonicSortTest, Sort_ReverseSorted) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/bitonic_reversesorted")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(BitonicSortTest, Sort_AllSameValues) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/bitonic_allsame")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// Radix Sort Tests (UInt32)
// ============================================================================

class RadixSortTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(RadixSortTest, Sort_SmallArrays_UInt32) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/radix_small")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(RadixSortTest, Sort_LargeArray_UInt32) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/radix_large")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(RadixSortTest, Sort_AlreadySorted_UInt32) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/radix_alreadysorted")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(RadixSortTest, Sort_ReverseSorted_UInt32) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/radix_reversesorted")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(RadixSortTest, Sort_AllSameValues_UInt32) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/radix_allsame")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// OneSweep Radix Sort Tests (UInt32) — decoupled look-back on both backends
// ============================================================================

class RadixOneSweepSortTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(RadixOneSweepSortTest, Sort_SmallArrays_UInt32) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/radix_onesweep_small")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(RadixOneSweepSortTest, Sort_LargeArray_UInt32) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/radix_onesweep_large")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(RadixOneSweepSortTest, Sort_AlreadySorted_UInt32) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/radix_onesweep_alreadysorted")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(RadixOneSweepSortTest, Sort_ReverseSorted_UInt32) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/radix_onesweep_reversesorted")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(RadixOneSweepSortTest, Sort_AllSameValues_UInt32) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "sort/radix_onesweep_allsame")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// Binary Vec-Scalar Tests - Int32 and UInt32
// ============================================================================

TEST_F(VulkanBackendTest, BinaryVecScalarOperators_Int32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "binary_vecscalar" ||
        c.name.find("/i32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

TEST_F(VulkanBackendTest, BinaryVecScalarOperators_UInt32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "binary_vecscalar" ||
        c.name.find("/u32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// ============================================================================
// Unary Operators - UInt32
// ============================================================================

TEST_F(VulkanBackendTest, UnaryOperators_UInt32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "unary" || c.name.find("/u32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// ============================================================================
// Ternary Operators - Int32 and UInt32
// ============================================================================

TEST_F(VulkanBackendTest, TernaryClamp_Int32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "ternary" || c.name.find("clamp/i32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

TEST_F(VulkanBackendTest, TernaryClamp_UInt32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "ternary" || c.name.find("clamp/u32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

TEST_F(VulkanBackendTest, TernarySelect_Int32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "ternary" || c.name.find("select/i32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

TEST_F(VulkanBackendTest, TernarySelect_UInt32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "ternary" || c.name.find("select/u32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// ============================================================================
// Reduction Operators - Int32 and UInt32
// ============================================================================

TEST_F(VulkanBackendTest, ReductionOperators_Int32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "reduce" || c.name.find("/i32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

TEST_F(VulkanBackendTest, ReductionOperators_UInt32) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "reduce" || c.name.find("/u32") == std::string::npos)
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0);
}

// ============================================================================
// Matrix Operation Tests
// ============================================================================

class MatrixOpsTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

// Registry-driven: verifies the "matmul/square" case (default matmul, 4x4 identity).
TEST_F(MatrixOpsTest, MatMul_Square) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "matmul/square")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// Registry-driven: verifies the "matmul/rectangular" case.
TEST_F(MatrixOpsTest, MatMul_Rectangular) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "matmul/rectangular")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// Registry-driven: verifies the "matmul/larger" case (several sizes).
TEST_F(MatrixOpsTest, MatMul_LargerMatrices) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "matmul/larger")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// Compare BatchedRoPE GPU output against per-token GPU RoPE output —
// same input, same tables, but applied two different ways.
// Test BatchedRoPE with the EXACT shape/strides prefillBatched uses:
// input is [N, qdim+2*kvdim] (fused QKV output), apply RoPE to Q slice
// (cols 0..qdim-1) and K slice (cols qdim..qdim+kvdim-1).
TEST_F(MatrixOpsTest, BatchedRoPE_FusedQKVLayout) {
  const uint32_t N = 15;
  const uint32_t qdim = 576;
  const uint32_t kvdim = 192;
  const uint32_t head_dim = 64;
  const uint32_t halfDim = head_dim / 2;
  const uint32_t total = qdim + 2 * kvdim;  // 960
  const uint32_t maxSeq = 64;

  std::vector<float> input(N * total);
  std::mt19937 gen(13);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &x : input) x = dist(gen);

  std::vector<float> cosTbl(maxSeq * halfDim), sinTbl(maxSeq * halfDim);
  for (uint32_t p = 0; p < maxSeq; ++p) {
    for (uint32_t i = 0; i < halfDim; ++i) {
      float theta = float(p) / std::pow(10000.0f, 2.0f * i / head_dim);
      cosTbl[p * halfDim + i] = std::cos(theta);
      sinTbl[p * halfDim + i] = std::sin(theta);
    }
  }
  auto bufCos = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32, cosTbl.data());
  auto bufSin = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32, sinTbl.data());

  std::vector<uint32_t> positions(N);
  for (uint32_t i = 0; i < N; ++i) positions[i] = i;
  auto bufPos = runtime_->createTensor({N}, DataType::UInt32, positions.data());

  auto bufIn = runtime_->createTensor({N, total}, DataType::Float32, input.data());

  // Apply batched RoPE on Q slice
  auto bufQRoped = runtime_->ops().applyBatchedRoPE(
      bufIn, bufCos, bufSin, bufPos, N, qdim, total, 0, head_dim);
  std::vector<float> qRoped(N * qdim);
  runtime_->copyFromTensor(bufQRoped, qRoped.data(), qRoped.size() * sizeof(float));

  // CPU reference for Q rotation
  for (uint32_t row = 0; row < N; ++row) {
    uint32_t pos = row;
    uint32_t n_heads = qdim / head_dim;  // 9
    for (uint32_t head = 0; head < n_heads; ++head) {
      for (uint32_t i = 0; i < halfDim; ++i) {
        uint32_t idxLo = head * head_dim + i;
        uint32_t idxHi = idxLo + halfDim;
        float c = cosTbl[pos * halfDim + i];
        float s = sinTbl[pos * halfDim + i];
        // Read Q from input at column 0..qdim-1 of row
        float x0 = input[row * total + idxLo];
        float x1 = input[row * total + idxHi];
        float eLo = x0 * c - x1 * s;
        float eHi = x0 * s + x1 * c;
        ASSERT_NEAR(qRoped[row * qdim + idxLo], eLo,
                    std::abs(eLo) * 1e-4f + 1e-5f)
          << "row=" << row << " idxLo=" << idxLo;
        ASSERT_NEAR(qRoped[row * qdim + idxHi], eHi,
                    std::abs(eHi) * 1e-4f + 1e-5f)
          << "row=" << row << " idxHi=" << idxHi;
      }
    }
  }
}

// End-to-end test of the two-dispatch split:
// 1. BatchedKVCacheWrite writes K (with RoPE) and V to cache for N tokens.
// 2. BatchedAttentionReadCache reads the cache and computes attention.
// Compare against per-token AttentionOp + per-token cacheWrite + per-token
// applyRoPE (the proven path) — outputs should match within FP tolerance.
TEST_F(MatrixOpsTest, BatchedKVCacheWrite_plus_AttentionReadCache_MatchesPerToken) {
  const uint32_t N = 5;
  const uint32_t n_heads = 2;
  const uint32_t n_kv_heads = 1;  // GQA
  const uint32_t head_dim = 32;
  const uint32_t qdim = n_heads * head_dim;
  const uint32_t kvdim = n_kv_heads * head_dim;
  const uint32_t halfDim = head_dim / 2;
  const uint32_t maxSeq = 16;

  std::vector<float> qInput(N * qdim);
  std::vector<float> kInput(N * kvdim);
  std::vector<float> vInput(N * kvdim);
  std::mt19937 gen(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &x : qInput) x = dist(gen);
  for (auto &x : kInput) x = dist(gen);
  for (auto &x : vInput) x = dist(gen);

  std::vector<float> cosTbl(maxSeq * halfDim), sinTbl(maxSeq * halfDim);
  for (uint32_t p = 0; p < maxSeq; ++p) {
    for (uint32_t i = 0; i < halfDim; ++i) {
      float theta = float(p) / std::pow(10000.0f, 2.0f * i / head_dim);
      cosTbl[p * halfDim + i] = std::cos(theta);
      sinTbl[p * halfDim + i] = std::sin(theta);
    }
  }
  auto bufCos = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32, cosTbl.data());
  auto bufSin = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32, sinTbl.data());

  // --- Reference path: per-token applyRoPE + cacheWrite + attention ---
  std::vector<float> refAttn(N * qdim);
  {
    auto kCache = runtime_->createTensorEmpty({maxSeq, kvdim}, DataType::Float32);
    auto vCache = runtime_->createTensorEmpty({maxSeq, kvdim}, DataType::Float32);
    std::vector<std::vector<uint32_t>> paramsHolder(N);
    std::vector<std::vector<float>> qRowHolder(N), kRowHolder(N), vRowHolder(N);
    for (uint32_t i = 0; i < N; ++i) {
      paramsHolder[i] = {i, i + 1};
      qRowHolder[i].assign(qInput.begin() + i * qdim, qInput.begin() + (i + 1) * qdim);
      kRowHolder[i].assign(kInput.begin() + i * kvdim, kInput.begin() + (i + 1) * kvdim);
      vRowHolder[i].assign(vInput.begin() + i * kvdim, vInput.begin() + (i + 1) * kvdim);

      auto qBuf = runtime_->createTensor({qdim}, DataType::Float32, qRowHolder[i].data());
      auto kBuf = runtime_->createTensor({kvdim}, DataType::Float32, kRowHolder[i].data());
      auto vBuf = runtime_->createTensor({kvdim}, DataType::Float32, vRowHolder[i].data());
      auto bufParams = runtime_->createTensor({2}, DataType::UInt32, paramsHolder[i].data());

      auto qRoped = runtime_->ops().applyRoPE(qBuf, bufCos, bufSin, bufParams, head_dim);
      auto kRoped = runtime_->ops().applyRoPE(kBuf, bufCos, bufSin, bufParams, head_dim);
      runtime_->ops().cacheWrite(kCache, kRoped, bufParams);
      runtime_->ops().cacheWrite(vCache, vBuf, bufParams);
      auto attn = runtime_->ops().attention(qRoped, kCache, vCache, bufParams,
                                             n_heads, n_kv_heads, head_dim);
      runtime_->copyFromTensor(attn, refAttn.data() + i * qdim, qdim * sizeof(float));
    }
  }

  // --- Batched path: BatchedKVCacheWrite + BatchedAttentionReadCache ---
  std::vector<float> batchedAttn(N * qdim);
  {
    auto kCache = runtime_->createTensorEmpty({maxSeq, kvdim}, DataType::Float32);
    auto vCache = runtime_->createTensorEmpty({maxSeq, kvdim}, DataType::Float32);
    std::vector<uint32_t> positions(N);
    for (uint32_t i = 0; i < N; ++i) positions[i] = i;
    auto bufPos = runtime_->createTensor({N}, DataType::UInt32, positions.data());

    auto qBuf = runtime_->createTensor({N, qdim}, DataType::Float32, qInput.data());
    auto kBuf = runtime_->createTensor({N, kvdim}, DataType::Float32, kInput.data());
    auto vBuf = runtime_->createTensor({N, kvdim}, DataType::Float32, vInput.data());

    runtime_->ops().batchedKVCacheWrite(kBuf, vBuf, kCache, vCache, bufPos,
                                         bufCos, bufSin,
                                         N, n_kv_heads, head_dim,
                                         /*kStride=*/kvdim, /*vStride=*/kvdim,
                                         /*kOffset=*/0, /*vOffset=*/0);
    auto attn = runtime_->ops().batchedAttentionReadCache(
        qBuf, kCache, vCache, bufPos, bufCos, bufSin,
        N, n_heads, n_kv_heads, head_dim,
        /*qStride=*/qdim, /*qOffset=*/0);
    runtime_->copyFromTensor(attn, batchedAttn.data(),
                              batchedAttn.size() * sizeof(float));
  }

  // Compare row by row.
  for (uint32_t i = 0; i < N; ++i) {
    for (uint32_t j = 0; j < qdim; ++j) {
      float r = refAttn[i * qdim + j];
      float b = batchedAttn[i * qdim + j];
      ASSERT_NEAR(b, r, std::abs(r) * 1e-3f + 1e-4f)
          << "row=" << i << " j=" << j;
    }
  }
}

// Minimal repro of the runtime issue: when applyBatchedRoPE runs and
// then per-token applyRoPE runs (consuming a view into a buffer that was
// the source of the batched op), the per-token output is all zeros.
TEST_F(MatrixOpsTest, PerTokenRoPE_AfterBatchedRoPE_Repro) {
  const uint32_t N = 4;
  const uint32_t head_dim = 32;
  const uint32_t dim = head_dim;
  const uint32_t halfDim = head_dim / 2;
  const uint32_t maxSeq = 8;

  std::vector<float> input(N * dim);
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &x : input) x = dist(gen);

  // pos=0 → cos=1, sin=0 → RoPE is identity → output should equal input.
  std::vector<float> cosTbl(maxSeq * halfDim, 1.0f);
  std::vector<float> sinTbl(maxSeq * halfDim, 0.0f);
  auto bufCos = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32, cosTbl.data());
  auto bufSin = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32, sinTbl.data());

  auto bufIn = runtime_->createTensor({N, dim}, DataType::Float32, input.data());

  // 1. Run batched RoPE (all positions = 0 for simplicity → identity).
  std::vector<uint32_t> positions(N, 0);
  auto bufPos = runtime_->createTensor({N}, DataType::UInt32, positions.data());
  auto qRoped = runtime_->ops().applyBatchedRoPE(
      bufIn, bufCos, bufSin, bufPos, N, dim, dim, 0, head_dim);
  std::vector<float> batched(N * dim);
  runtime_->copyFromTensor(qRoped, batched.data(), batched.size() * sizeof(float));
  // Sanity: batched output should equal input (identity at pos=0).
  for (uint32_t i = 0; i < std::min<uint32_t>(N * dim, 8); ++i) {
    ASSERT_FLOAT_EQ(batched[i], input[i]) << "batched i=" << i;
  }

  // 2. Now apply per-token RoPE on a view of bufIn (row 0, identity at pos=0).
  uint32_t p[2] = {0, 1};
  auto bufParams = runtime_->createTensor({2}, DataType::UInt32, p);
  auto rowView = runtime_->store().createTensorView(bufIn, 0, {dim},
                                                     DataType::Float32);
  auto perTokOut = runtime_->ops().applyRoPE(rowView, bufCos, bufSin, bufParams, head_dim);
  std::vector<float> perTok(dim);
  runtime_->copyFromTensor(perTokOut, perTok.data(), dim * sizeof(float));

  // perTok should also equal input[0..dim-1] (identity at pos=0).
  for (uint32_t i = 0; i < dim; ++i) {
    EXPECT_FLOAT_EQ(perTok[i], input[i])
        << "per-token i=" << i << " (batched got " << batched[i] << ")";
  }
}

// BatchedRoPE: applies rotary embedding to N tokens in one dispatch.
// Verify by comparing to the per-token applyRoPE op called N times.
// Test with varying positions using real cos/sin tables.
TEST_F(MatrixOpsTest, BatchedRoPE_VaryingPos) {
  const uint32_t N = 2;
  const uint32_t head_dim = 32;
  const uint32_t dim = head_dim;
  const uint32_t halfDim = head_dim / 2;
  const uint32_t maxSeq = 8;

  std::vector<float> input(N * dim);
  for (uint32_t i = 0; i < input.size(); ++i) input[i] = float(i + 1) * 0.1f;

  std::vector<float> cosTbl(maxSeq * halfDim), sinTbl(maxSeq * halfDim);
  for (uint32_t p = 0; p < maxSeq; ++p) {
    for (uint32_t i = 0; i < halfDim; ++i) {
      float theta = float(p) / std::pow(10000.0f, 2.0f * i / head_dim);
      cosTbl[p * halfDim + i] = std::cos(theta);
      sinTbl[p * halfDim + i] = std::sin(theta);
    }
  }
  auto bufCos = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32, cosTbl.data());
  auto bufSin = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32, sinTbl.data());

  std::vector<uint32_t> positions = {0, 1};  // varying positions
  auto bufPos = runtime_->createTensor({N}, DataType::UInt32, positions.data());
  auto bufIn = runtime_->createTensor({N, dim}, DataType::Float32, input.data());
  auto bufOut = runtime_->ops().applyBatchedRoPE(bufIn, bufCos, bufSin, bufPos, N, dim, dim, 0, head_dim);

  std::vector<float> got(N * dim);
  runtime_->copyFromTensor(bufOut, got.data(), got.size() * sizeof(float));

  // Only check row 0 (pos=0 → identity). Row 1 (pos=1) is non-identity.
  for (uint32_t i = 0; i < dim; ++i) {
    EXPECT_FLOAT_EQ(got[0 * dim + i], input[0 * dim + i])
      << "row=0 i=" << i;
  }
  // Row 1: should differ from input (RoPE rotation applied)
  bool anyDiff = false;
  for (uint32_t i = 0; i < dim; ++i) {
    if (std::abs(got[1 * dim + i] - input[1 * dim + i]) > 1e-4f) { anyDiff = true; break; }
  }
  EXPECT_TRUE(anyDiff) << "row 1 should be non-identity for pos=1";
}

// Simpler test: pos=0 for all tokens → RoPE is identity, so output == input.
TEST_F(MatrixOpsTest, BatchedRoPE_IdentityAllPosZero) {
  const uint32_t N = 4;
  const uint32_t head_dim = 32;
  const uint32_t dim = head_dim;  // 1 head
  const uint32_t halfDim = head_dim / 2;
  const uint32_t maxSeq = 8;

  std::vector<float> input(N * dim);
  for (uint32_t i = 0; i < input.size(); ++i) input[i] = float(i) + 1.0f;

  // cos(0)=1, sin(0)=0 for pos 0. Fill table with valid values.
  std::vector<float> cosTbl(maxSeq * halfDim, 1.0f);
  std::vector<float> sinTbl(maxSeq * halfDim, 0.0f);
  auto bufCos = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32, cosTbl.data());
  auto bufSin = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32, sinTbl.data());

  std::vector<uint32_t> positions(N, 0);  // ALL zeros
  auto bufPos = runtime_->createTensor({N}, DataType::UInt32, positions.data());
  auto bufIn = runtime_->createTensor({N, dim}, DataType::Float32, input.data());
  auto bufOut = runtime_->ops().applyBatchedRoPE(bufIn, bufCos, bufSin, bufPos, N, dim, dim, 0, head_dim);

  std::vector<float> got(N * dim);
  runtime_->copyFromTensor(bufOut, got.data(), got.size() * sizeof(float));

  // With cos=1, sin=0: output = input (identity)
  for (uint32_t row = 0; row < N; ++row) {
    for (uint32_t i = 0; i < dim; ++i) {
      float e = input[row * dim + i];
      float g = got[row * dim + i];
      EXPECT_FLOAT_EQ(g, e) << "row=" << row << " i=" << i;
    }
  }
}

TEST_F(MatrixOpsTest, BatchedRoPE_MatchesPerTokenRoPE) {
  const uint32_t N = 15;
  const uint32_t n_heads = 9;
  const uint32_t head_dim = 64;
  const uint32_t dim = n_heads * head_dim;
  const uint32_t maxSeq = 64;
  const uint32_t halfDim = head_dim / 2;

  // Random input
  std::vector<float> input(N * dim);
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &x : input) x = dist(gen);

  // Precompute cos/sin tables [maxSeq * halfDim] (theta_i = 1/10000^(2i/head_dim))
  std::vector<float> cosTbl(maxSeq * halfDim), sinTbl(maxSeq * halfDim);
  for (uint32_t pos = 0; pos < maxSeq; ++pos) {
    for (uint32_t i = 0; i < halfDim; ++i) {
      float theta = float(pos) / std::pow(10000.0f, 2.0f * i / head_dim);
      cosTbl[pos * halfDim + i] = std::cos(theta);
      sinTbl[pos * halfDim + i] = std::sin(theta);
    }
  }

  auto bufCos = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32, cosTbl.data());
  auto bufSin = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32, sinTbl.data());

  // --- CPU reference: apply RoPE row-by-row ---
  std::vector<float> expectedAll(N * dim);
  for (uint32_t row = 0; row < N; ++row) {
    uint32_t pos = row;
    for (uint32_t head = 0; head < n_heads; ++head) {
      for (uint32_t i = 0; i < halfDim; ++i) {
        uint32_t idxLo = head * head_dim + i;
        uint32_t idxHi = idxLo + halfDim;
        float c = cosTbl[pos * halfDim + i];
        float s = sinTbl[pos * halfDim + i];
        float x0 = input[row * dim + idxLo];
        float x1 = input[row * dim + idxHi];
        expectedAll[row * dim + idxLo] = x0 * c - x1 * s;
        expectedAll[row * dim + idxHi] = x0 * s + x1 * c;
      }
    }
  }

  // --- Batched ---
  std::vector<uint32_t> positions(N);
  for (uint32_t i = 0; i < N; ++i) positions[i] = i;
  auto bufPos = runtime_->createTensor({N}, DataType::UInt32, positions.data());
  auto bufIn = runtime_->createTensor({N, dim}, DataType::Float32, input.data());
  auto bufBatched = runtime_->ops().applyBatchedRoPE(bufIn, bufCos, bufSin, bufPos, N, dim, dim, 0, head_dim);
  std::vector<float> gotAll(N * dim);
  runtime_->copyFromTensor(bufBatched, gotAll.data(), gotAll.size() * sizeof(float));

  for (uint32_t row = 0; row < N; ++row) {
    for (uint32_t i = 0; i < dim; ++i) {
      float e = expectedAll[row * dim + i];
      float g = gotAll[row * dim + i];
      ASSERT_NEAR(g, e, std::abs(e) * 1e-4f + 1e-5f)
        << "row=" << row << " i=" << i;
    }
  }
}

// Test batched rmsNorm + matmul chain on a row of a [N, dim] buffer.
// Reproduces the QKV path in prefillBatched: embedding → rmsNorm → matmul.
TEST_F(MatrixOpsTest, RMSNorm_BatchedFollowedByMatMul) {
  const uint32_t N = 15, dim = 576;
  std::vector<float> hidden(N * dim);
  std::vector<float> weight(dim);
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &x : hidden) x = dist(gen);
  for (auto &x : weight) x = dist(gen) * 0.1f + 1.0f;

  auto bufH = runtime_->createTensor({N, dim}, DataType::Float32, hidden.data());
  auto bufW = runtime_->createTensor({dim}, DataType::Float32, weight.data());
  auto bufNormed = runtime_->ops().rmsNorm(bufH, bufW, 1e-5f);

  std::vector<float> normedGpu(N * dim);
  runtime_->copyFromTensor(bufNormed, normedGpu.data(), normedGpu.size() * sizeof(float));

  // CPU reference: rmsNorm per row
  for (uint32_t i = 0; i < N; ++i) {
    float ss = 0.0f;
    for (uint32_t j = 0; j < dim; ++j) ss += hidden[i*dim+j] * hidden[i*dim+j];
    float scale = 1.0f / std::sqrt(ss / dim + 1e-5f);
    for (uint32_t j = 0; j < dim; ++j) {
      float expected = hidden[i*dim+j] * scale * weight[j];
      float got = normedGpu[i*dim+j];
      ASSERT_NEAR(got, expected, std::abs(expected) * 1e-3f + 1e-4f)
        << "row=" << i << " col=" << j;
    }
  }
}

// Test all the matmul shapes prefillBatched uses, all in one parameterized
// test. Each shape is verified against a CPU reference.
TEST_F(MatrixOpsTest, MatMul_LlamaPrefillShapes_F32xF16) {
  struct Shape { uint32_t M, K, N; const char* name; };
  std::array<Shape, 5> shapes = {{
      {15, 576, 960,  "QKV"},
      {15, 576, 576,  "OutputProj"},
      {15, 576, 1536, "Gate/Up"},
      {15, 1536, 576, "Down"},
      {15, 576, 49152,"LMHead-likeButTooLarge"},  // would be slow; exercises bigger N
  }};

  std::mt19937 gen0(42);
  for (const auto &sh : shapes) {
    if (sh.M * sh.N > 500000) continue;  // skip very large to keep test fast
    SCOPED_TRACE(sh.name);
    uint32_t M = sh.M, K = sh.K, N = sh.N;

    std::vector<float> dataA(M * K);
    std::vector<uint16_t> dataB16(K * N);
    std::vector<float> dataB32(K * N);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto &x : dataA) x = dist(gen0);
    for (size_t i = 0; i < dataB32.size(); ++i) {
      dataB32[i] = dist(gen0);
      uint32_t f = *reinterpret_cast<uint32_t*>(&dataB32[i]);
      uint32_t sign = (f >> 31) & 1;
      int32_t exp = ((f >> 23) & 0xff) - 127 + 15;
      uint32_t mant = (f >> 13) & 0x3ff;
      if (exp < 0)       dataB16[i] = static_cast<uint16_t>(sign << 15);
      else if (exp > 30) dataB16[i] = static_cast<uint16_t>((sign << 15) | (0x1f << 10));
      else               dataB16[i] = static_cast<uint16_t>((sign << 15) | (exp << 10) | mant);
      uint16_t h = dataB16[i];
      sign = (h >> 15) & 1;
      uint32_t hexp = (h >> 10) & 0x1f, hmant = h & 0x3ff;
      if (hexp == 0) dataB32[i] = 0.0f;
      else if (hexp == 0x1f) dataB32[i] = sign ? -1e30f : 1e30f;
      else {
        uint32_t fexp = hexp + 127 - 15;
        uint32_t fbits = (sign << 31) | (fexp << 23) | (hmant << 13);
        dataB32[i] = *reinterpret_cast<float*>(&fbits);
      }
    }

    auto bufA = runtime_->createTensor({M, K}, DataType::Float32, dataA.data());
    auto bufB = runtime_->createTensor({K, N}, DataType::Float16, dataB16.data());
    auto bufC = runtime_->ops().matmul(bufA, bufB);

    std::vector<float> output(M * N);
    runtime_->copyFromTensor(bufC, output.data(), output.size() * sizeof(float));

    int mismatches = 0;
    for (uint32_t i = 0; i < M; ++i) {
      for (uint32_t j = 0; j < N; ++j) {
        float expected = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
          expected += dataA[i * K + k] * dataB32[k * N + j];
        }
        float got = output[i * N + j];
        float tol = std::abs(expected) * 1e-2f + 1e-3f;
        if (std::abs(got - expected) > tol) {
          if (mismatches < 3)
            std::cerr << sh.name << " mismatch at [" << i << "," << j << "]: got=" << got
                      << " expected=" << expected << "\n";
          mismatches++;
        }
      }
    }
    EXPECT_EQ(mismatches, 0) << sh.name << " mismatches: " << mismatches;
  }
}

// Regression: with Float16 A and B, the compiled kernel must write the dtype
// the node advertises (Float32) rather than the operand dtype.
//
// Kernel selection used to request an output dtype matching the input, which
// found the Float16-output kernel and wrote 2 bytes per element into the
// 4-byte Float32 tensor. Readers then saw pairs of halves reinterpreted as
// floats — values like 2.1e-18 and 1.2e13 where the answer was ~0.005.
//
// The M values are the whole point of this test. shouldUseCoopMat requires
// M % 16 == 0 && M >= 16, so every aligned M took the cooperative-matrix path,
// which always asked for Float32 and was correct. Only M below or unaligned to
// 16 reached the scalar path, so a test that checked M=16 alone would have
// passed against the bug for as long as it existed. 1, 3 and 15 are scalar; 16
// is coopmat and guards the path that was already right.
TEST_F(MatrixOpsTest, MatMul_F16xF16_WritesFloat32Output) {
  auto toHalf = [](float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 31) & 1;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0)
      return static_cast<uint16_t>(sign << 15);
    if (exp > 30)
      return static_cast<uint16_t>((sign << 15) | (0x1fu << 10));
    return static_cast<uint16_t>((sign << 15) | (exp << 10) | mant);
  };
  auto toFloat = [](uint16_t h) {
    uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, mant = h & 0x3ff;
    if (exp == 0)
      return 0.0f;
    uint32_t bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  };

  // K and N are multiples of 16 so that M alone decides scalar vs coopmat.
  const uint32_t K = 64, N = 64;
  std::mt19937 gen(1234);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  for (uint32_t M : {1u, 3u, 15u, 16u}) {
    SCOPED_TRACE("M=" + std::to_string(M));

    std::vector<uint16_t> a16(static_cast<size_t>(M) * K);
    std::vector<uint16_t> b16(static_cast<size_t>(K) * N);
    // Reference is built from the round-tripped values, so it compares against
    // what the GPU actually multiplies rather than the pre-rounding floats.
    std::vector<float> a32(a16.size()), b32(b16.size());
    for (size_t i = 0; i < a16.size(); ++i) {
      a16[i] = toHalf(dist(gen));
      a32[i] = toFloat(a16[i]);
    }
    for (size_t i = 0; i < b16.size(); ++i) {
      b16[i] = toHalf(dist(gen));
      b32[i] = toFloat(b16[i]);
    }

    auto bufA = runtime_->createTensor({M, K}, DataType::Float16, a16.data());
    auto bufB = runtime_->createTensor({K, N}, DataType::Float16, b16.data());
    auto bufC = runtime_->ops().matmul(bufA, bufB);

    // The invariant itself, checked directly: a Float16 output here would mean
    // the buffer holds half the bytes every reader expects.
    EXPECT_EQ(runtime_->getTensor(bufC).getDtype(), DataType::Float32);

    std::vector<float> out(static_cast<size_t>(M) * N);
    runtime_->copyFromTensor(bufC, out.data(), out.size() * sizeof(float));

    int mismatches = 0;
    for (uint32_t i = 0; i < M; ++i)
      for (uint32_t j = 0; j < N; ++j) {
        float expected = 0.0f;
        for (uint32_t k = 0; k < K; ++k)
          expected += a32[i * K + k] * b32[k * N + j];
        const float got = out[i * N + j];
        const float tol = std::fabs(expected) * 1e-2f + 1e-3f;
        if (std::fabs(got - expected) > tol) {
          if (mismatches < 3)
            std::cerr << "M=" << M << " mismatch at [" << i << "," << j
                      << "]: got=" << got << " expected=" << expected << "\n";
          mismatches++;
        }
      }
    EXPECT_EQ(mismatches, 0) << "M=" << M << " mismatches: " << mismatches;
  }
}

TEST_F(MatrixOpsTest, MatMul_LlamaPrefillQKV_F32xF16) {
  const uint32_t M = 15, K = 576, N = 960;

  std::vector<float> dataA(M * K);
  std::vector<uint16_t> dataB16(K * N);
  std::vector<float> dataB32(K * N);
  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &x : dataA) x = dist(gen);
  for (size_t i = 0; i < dataB32.size(); ++i) {
    dataB32[i] = dist(gen);
    // Quick f32->f16 conversion via bit manipulation (good enough for test data)
    uint32_t f = *reinterpret_cast<uint32_t*>(&dataB32[i]);
    uint32_t sign = (f >> 31) & 1;
    int32_t exp = ((f >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (f >> 13) & 0x3ff;
    if (exp < 0) { dataB16[i] = static_cast<uint16_t>(sign << 15); }
    else if (exp > 30) { dataB16[i] = static_cast<uint16_t>((sign << 15) | (0x1f << 10)); }
    else { dataB16[i] = static_cast<uint16_t>((sign << 15) | (exp << 10) | mant); }
    // Reconstruct f16 value back to f32 for reference
    uint16_t h = dataB16[i];
    sign = (h >> 15) & 1;
    uint32_t hexp = (h >> 10) & 0x1f;
    uint32_t hmant = h & 0x3ff;
    if (hexp == 0) dataB32[i] = 0.0f;
    else if (hexp == 0x1f) dataB32[i] = sign ? -1e30f : 1e30f;
    else {
      uint32_t fexp = hexp + 127 - 15;
      uint32_t fbits = (sign << 31) | (fexp << 23) | (hmant << 13);
      dataB32[i] = *reinterpret_cast<float*>(&fbits);
    }
  }

  auto bufA = runtime_->createTensor({M, K}, DataType::Float32, dataA.data());
  auto bufB = runtime_->createTensor({K, N}, DataType::Float16, dataB16.data());
  auto bufC = runtime_->ops().matmul(bufA, bufB);

  std::vector<float> output(M * N);
  runtime_->copyFromTensor(bufC, output.data(), output.size() * sizeof(float));

  // CPU reference using the f16-roundtripped values
  int mismatches = 0;
  for (uint32_t i = 0; i < M; ++i) {
    for (uint32_t j = 0; j < N; ++j) {
      float expected = 0.0f;
      for (uint32_t k = 0; k < K; ++k) {
        expected += dataA[i * K + k] * dataB32[k * N + j];
      }
      float got = output[i * N + j];
      float tol = std::abs(expected) * 1e-2f + 1e-3f;
      if (std::abs(got - expected) > tol) {
        if (mismatches < 5)
          std::cerr << "Mismatch at [" << i << "," << j << "]: got=" << got
                    << " expected=" << expected << " diff=" << (got - expected) << "\n";
        mismatches++;
      }
    }
  }
  EXPECT_EQ(mismatches, 0) << "Total mismatches: " << mismatches << " / " << (M * N);
}

// ============================================================================
// MatMul Variant Tests
// ============================================================================

// Matmul variant count and names come from MatMulVariants.generated.h
// via impl/matmul/MatMul.h (kMatMulVariantCount, getMatMulVariantName)
// The variant sweep now lives in the op-case registry (family "matmul");
// see tests/harness/OpRegistry.h shouldSkipMatMulVariant / matmulVariantsSweep.

// Registry-driven: verifies the "matmul/variants_square" case (variant sweep).
TEST_F(MatrixOpsTest, MatMulVariants_Square) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "matmul/variants_square")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// Registry-driven: verifies the "matmul/variants_rectangular" case.
TEST_F(MatrixOpsTest, MatMulVariants_Rectangular) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "matmul/variants_rectangular")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// Registry-driven: verifies the "matmul/variants_nonmultiple" case.
TEST_F(MatrixOpsTest, MatMulVariants_NonMultipleOfTileSize) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "matmul/variants_nonmultiple")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// Registry-driven: verifies the "matmul/variants_larger" case (tol = K*5e-5).
TEST_F(MatrixOpsTest, MatMulVariants_LargerMatrices) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "matmul/variants_larger")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// Registry-driven: verifies the "matmul/variants_identity" case (skips SiLU).
TEST_F(MatrixOpsTest, MatMulVariants_Identity) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "matmul/variants_identity")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// MatMulQ8 Tests
// ============================================================================

// Helper: convert float to float16 bits (IEEE 754 half-precision)

TEST_F(MatrixOpsTest, MatMulQ8_Simple) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "quantmatmul/q8_simple")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(MatrixOpsTest, MatMulQ8_WithScales) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "quantmatmul/q8_withscales")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(MatrixOpsTest, MatMulQ8_VsRegularMatMul) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "quantmatmul/q8_vsregular")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// Mistral-Small-24B geometry: exercise the M>1 Q8 matmul variant (VecT16R4x4,
// auto-selected for M=2..31) at K=5120 / N=4096 — the wq projection shape —
// against the proven M=1 GEMV decode path and a CPU reference.
// Repro for the batched-prefill corruption (docs/multi-device-followup.md P1).
TEST_F(MatrixOpsTest, MatMulQ8_MistralGeometry_BatchedVsPerRow) {
  const uint32_t M = 4, K = 5120, N = 4096;
  const uint32_t blocksPerRow = K / 32; // 160

  std::vector<float> dataA(M * K);
  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &x : dataA) x = dist(gen);

  std::vector<int8_t> dataB(K * N);
  for (size_t i = 0; i < dataB.size(); ++i) {
    dataB[i] = static_cast<int8_t>((i * 7 + 3) % 21 - 10);
  }

  // Scales exactly representable in f16 so the CPU reference is exact.
  std::vector<float> scaleFloats(blocksPerRow * N);
  for (size_t i = 0; i < scaleFloats.size(); ++i) {
    scaleFloats[i] = (1.0f + (float)(i % 7)) * 0.03125f;
  }
  std::vector<uint16_t> scaleF16(scaleFloats.size());
  for (size_t i = 0; i < scaleFloats.size(); ++i) {
    scaleF16[i] = f32_to_f16(scaleFloats[i]);
  }

  auto bufB = runtime_->createTensor({K, N}, DataType::Int8, dataB.data());
  auto bufS = runtime_->createTensor({blocksPerRow, N}, DataType::Float16,
                                     scaleF16.data());

  // --- Batched path (M=4, tiled M>1 variant) ---
  std::vector<float> batchedOut(M * N);
  {
    auto bufA = runtime_->createTensor({M, K}, DataType::Float32, dataA.data());
    auto bufC = runtime_->ops().matmul(bufA, bufB, bufS);
    runtime_->copyFromTensor(bufC, batchedOut.data(), M * N * sizeof(float));
  }

  // --- Per-row path (M=1 GEMV, the proven decode path) ---
  std::vector<float> perRowOut(M * N);
  for (uint32_t m = 0; m < M; ++m) {
    auto bufRow =
        runtime_->createTensor({K}, DataType::Float32, dataA.data() + m * K);
    auto bufOut = runtime_->ops().matmul(bufRow, bufB, bufS);
    runtime_->copyFromTensor(bufOut, perRowOut.data() + m * N,
                             N * sizeof(float));
  }

  // --- CPU reference (double accumulator) ---
  std::vector<float> ref(M * N, 0.0f);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      double sum = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        double a = dataA[m * K + k];
        double b = static_cast<double>(dataB[k * N + n]);
        double s = scaleFloats[(k / 32) * N + n];
        sum += a * b * s;
      }
      ref[m * N + n] = static_cast<float>(sum);
    }
  }

  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      float r = ref[m * N + n];
      float b = batchedOut[m * N + n];
      ASSERT_NEAR(b, r, std::abs(r) * 2e-3f + 0.05f)
          << "batched vs CPU m=" << m << " n=" << n;
    }
  }
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      float b = batchedOut[m * N + n];
      float p = perRowOut[m * N + n];
      ASSERT_NEAR(b, p, std::abs(p) * 2e-3f + 0.05f)
          << "batched vs GEMV m=" << m << " n=" << n;
    }
  }
}

// Mistral-Small-24B geometry batched attention with Float16 KV caches (what
// the real pipeline allocates): head_dim=128, n_rep=4, kvdim=1024 (> WG_SIZE
// 256, exercises the strided cache-write loop). Compares K cache contents
// first (isolates a write bug from a read bug), then attention outputs.
// Repro for the batched-prefill corruption (docs/multi-device-followup.md P1).
TEST_F(MatrixOpsTest, BatchedAttention_MistralGeometry_F16Cache_MatchesPerToken) {
  const uint32_t N = 4;
  const uint32_t n_heads = 32;
  const uint32_t n_kv_heads = 8; // GQA, n_rep = 4
  const uint32_t head_dim = 128;
  const uint32_t qdim = n_heads * head_dim;     // 4096
  const uint32_t kvdim = n_kv_heads * head_dim; // 1024
  const uint32_t halfDim = head_dim / 2;
  const uint32_t maxSeq = 16;

  std::vector<float> qInput(N * qdim);
  std::vector<float> kInput(N * kvdim);
  std::vector<float> vInput(N * kvdim);
  std::mt19937 gen(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &x : qInput) x = dist(gen);
  for (auto &x : kInput) x = dist(gen);
  for (auto &x : vInput) x = dist(gen);

  std::vector<float> cosTbl(maxSeq * halfDim), sinTbl(maxSeq * halfDim);
  for (uint32_t p = 0; p < maxSeq; ++p) {
    for (uint32_t i = 0; i < halfDim; ++i) {
      float theta = float(p) / std::pow(10000.0f, 2.0f * i / head_dim);
      cosTbl[p * halfDim + i] = std::cos(theta);
      sinTbl[p * halfDim + i] = std::sin(theta);
    }
  }
  auto bufCos = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32, cosTbl.data());
  auto bufSin = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32, sinTbl.data());

  // --- Reference path: per-token applyRoPE + cacheWrite + attention ---
  std::vector<float> refAttn(N * qdim);
  std::vector<uint16_t> refKCache(N * kvdim);
  {
    auto kCache = runtime_->createTensorEmpty({maxSeq, kvdim}, DataType::Float16);
    auto vCache = runtime_->createTensorEmpty({maxSeq, kvdim}, DataType::Float16);
    std::vector<std::vector<uint32_t>> paramsHolder(N);
    std::vector<std::vector<float>> qRowHolder(N), kRowHolder(N), vRowHolder(N);
    for (uint32_t i = 0; i < N; ++i) {
      paramsHolder[i] = {i, i + 1};
      qRowHolder[i].assign(qInput.begin() + i * qdim, qInput.begin() + (i + 1) * qdim);
      kRowHolder[i].assign(kInput.begin() + i * kvdim, kInput.begin() + (i + 1) * kvdim);
      vRowHolder[i].assign(vInput.begin() + i * kvdim, vInput.begin() + (i + 1) * kvdim);

      auto qBuf = runtime_->createTensor({qdim}, DataType::Float32, qRowHolder[i].data());
      auto kBuf = runtime_->createTensor({kvdim}, DataType::Float32, kRowHolder[i].data());
      auto vBuf = runtime_->createTensor({kvdim}, DataType::Float32, vRowHolder[i].data());
      auto bufParams = runtime_->createTensor({2}, DataType::UInt32, paramsHolder[i].data());

      auto qRoped = runtime_->ops().applyRoPE(qBuf, bufCos, bufSin, bufParams, head_dim);
      auto kRoped = runtime_->ops().applyRoPE(kBuf, bufCos, bufSin, bufParams, head_dim);
      runtime_->ops().cacheWrite(kCache, kRoped, bufParams);
      runtime_->ops().cacheWrite(vCache, vBuf, bufParams);
      auto attn = runtime_->ops().attention(qRoped, kCache, vCache, bufParams,
                                            n_heads, n_kv_heads, head_dim);
      runtime_->copyFromTensor(attn, refAttn.data() + i * qdim, qdim * sizeof(float));
    }
    runtime_->copyFromTensor(kCache, refKCache.data(), N * kvdim * sizeof(uint16_t));
  }

  // --- Batched path: BatchedKVCacheWrite + BatchedAttentionReadCache ---
  std::vector<float> batchedAttn(N * qdim);
  std::vector<uint16_t> batKCache(N * kvdim);
  {
    auto kCache = runtime_->createTensorEmpty({maxSeq, kvdim}, DataType::Float16);
    auto vCache = runtime_->createTensorEmpty({maxSeq, kvdim}, DataType::Float16);
    std::vector<uint32_t> positions(N);
    for (uint32_t i = 0; i < N; ++i) positions[i] = i;
    auto bufPos = runtime_->createTensor({N}, DataType::UInt32, positions.data());

    auto qBuf = runtime_->createTensor({N, qdim}, DataType::Float32, qInput.data());
    auto kBuf = runtime_->createTensor({N, kvdim}, DataType::Float32, kInput.data());
    auto vBuf = runtime_->createTensor({N, kvdim}, DataType::Float32, vInput.data());

    runtime_->ops().batchedKVCacheWrite(kBuf, vBuf, kCache, vCache, bufPos,
                                        bufCos, bufSin,
                                        N, n_kv_heads, head_dim,
                                        /*kStride=*/kvdim, /*vStride=*/kvdim,
                                        /*kOffset=*/0, /*vOffset=*/0);
    auto attn = runtime_->ops().batchedAttentionReadCache(
        qBuf, kCache, vCache, bufPos, bufCos, bufSin,
        N, n_heads, n_kv_heads, head_dim,
        /*qStride=*/qdim, /*qOffset=*/0);
    runtime_->copyFromTensor(attn, batchedAttn.data(),
                             batchedAttn.size() * sizeof(float));
    runtime_->copyFromTensor(kCache, batKCache.data(), N * kvdim * sizeof(uint16_t));
  }

  // Compare K cache contents (isolates BatchedKVCacheWrite from the reader).
  for (uint32_t i = 0; i < N * kvdim; ++i) {
    float r = halfToFloat(refKCache[i]);
    float b = halfToFloat(batKCache[i]);
    ASSERT_NEAR(b, r, std::abs(r) * 1e-3f + 1e-3f)
        << "K cache row=" << (i / kvdim) << " col=" << (i % kvdim);
  }

  // Compare attention outputs.
  for (uint32_t i = 0; i < N; ++i) {
    for (uint32_t j = 0; j < qdim; ++j) {
      float r = refAttn[i * qdim + j];
      float b = batchedAttn[i * qdim + j];
      ASSERT_NEAR(b, r, std::abs(r) * 2e-3f + 2e-3f)
          << "row=" << i << " j=" << j;
    }
  }
}

// Sweep the remaining Q8 matmul shapes of the Mistral-Small prefill
// (wo, gate+SiLU, up, down) — batched M=13 vs the proven per-row GEMV path.
TEST_F(MatrixOpsTest, MatMulQ8_MistralFFNShapes_BatchedVsPerRow) {
  struct ShapeCase { uint32_t M, K, N; bool silu; const char *name; };
  const ShapeCase cases[] = {
      {13, 4096, 5120, false, "wo"},
      {13, 5120, 32768, true,  "gate_silu"},
      {13, 5120, 32768, false, "up"},
      {13, 32768, 5120, false, "down"},
      {33, 5120, 32768, true, "gate_silu_m33"},
  };

  for (const auto &c : cases) {
    SCOPED_TRACE(c.name);
    const uint32_t blocksPerRow = c.K / 32;

    std::vector<float> dataA(c.M * c.K);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto &x : dataA) x = dist(gen);

    std::vector<int8_t> dataB(c.K * c.N);
    for (size_t i = 0; i < dataB.size(); ++i) {
      dataB[i] = static_cast<int8_t>((i * 7 + 3) % 21 - 10);
    }

    std::vector<float> scaleFloats(blocksPerRow * c.N);
    for (size_t i = 0; i < scaleFloats.size(); ++i) {
      scaleFloats[i] = (1.0f + (float)(i % 7)) * 0.03125f;
    }
    std::vector<uint16_t> scaleF16(scaleFloats.size());
    for (size_t i = 0; i < scaleFloats.size(); ++i) {
      scaleF16[i] = f32_to_f16(scaleFloats[i]);
    }

    auto bufB = runtime_->createTensor({c.K, c.N}, DataType::Int8, dataB.data());
    auto bufS = runtime_->createTensor({blocksPerRow, c.N}, DataType::Float16,
                                       scaleF16.data());

    std::vector<float> batchedOut(c.M * c.N);
    {
      auto bufA = runtime_->createTensor({c.M, c.K}, DataType::Float32, dataA.data());
      auto bufC = c.silu
          ? runtime_->ops().matmulUnary(cut::UnarySilu, bufA, bufB, bufS)
          : runtime_->ops().matmul(bufA, bufB, bufS);
      runtime_->copyFromTensor(bufC, batchedOut.data(), c.M * c.N * sizeof(float));
    }

    std::vector<float> perRowOut(c.M * c.N);
    for (uint32_t m = 0; m < c.M; ++m) {
      auto bufRow = runtime_->createTensor({c.K}, DataType::Float32, dataA.data() + m * c.K);
      auto bufOut = c.silu
          ? runtime_->ops().matmulUnary(cut::UnarySilu, bufRow, bufB, bufS)
          : runtime_->ops().matmul(bufRow, bufB, bufS);
      runtime_->copyFromTensor(bufOut, perRowOut.data() + m * c.N, c.N * sizeof(float));
    }

    for (uint32_t m = 0; m < c.M; ++m) {
      for (uint32_t n = 0; n < c.N; ++n) {
        float b = batchedOut[m * c.N + n];
        float p = perRowOut[m * c.N + n];
        ASSERT_NEAR(b, p, std::abs(p) * 2e-3f + 0.05f)
            << c.name << " m=" << m << " n=" << n;
      }
    }
  }
}

// Probe the TiledDot Q8 variant (spec 6) WITHOUT fusion, forced via explicit
// spec. TiledDot had no prior test coverage and FAILS this test (garbage
// output at M=33, K=5120, N=4096 on RTX 3090 / RX 9070), so it is excluded
// from auto-selection in MatMulOp.cpp. DISABLED until the shader is fixed;
// run manually with --gtest_also_run_disabled_tests.
TEST_F(MatrixOpsTest, DISABLED_MatMulQ8_TiledDotVariant_Unfused_M33) {
  if (!runtime_->store().caps().integerDotProduct) {
    GTEST_SKIP() << "no integer dot product";
  }
  const uint32_t M = 33, K = 5120, N = 4096;
  const uint32_t blocksPerRow = K / 32;

  std::vector<float> dataA(M * K);
  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &x : dataA) x = dist(gen);

  std::vector<int8_t> dataB(K * N);
  for (size_t i = 0; i < dataB.size(); ++i) {
    dataB[i] = static_cast<int8_t>((i * 7 + 3) % 21 - 10);
  }

  std::vector<float> scaleFloats(blocksPerRow * N);
  for (size_t i = 0; i < scaleFloats.size(); ++i) {
    scaleFloats[i] = (1.0f + (float)(i % 7)) * 0.03125f;
  }
  std::vector<uint16_t> scaleF16(scaleFloats.size());
  for (size_t i = 0; i < scaleFloats.size(); ++i) {
    scaleF16[i] = f32_to_f16(scaleFloats[i]);
  }

  auto bufB = runtime_->createTensor({K, N}, DataType::Int8, dataB.data());
  auto bufS = runtime_->createTensor({blocksPerRow, N}, DataType::Float16,
                                     scaleF16.data());

  std::vector<float> batchedOut(M * N);
  {
    auto bufA = runtime_->createTensor({M, K}, DataType::Float32, dataA.data());
    auto bufC = runtime_->ops().matmul(bufA, bufB, bufS, /*spec=*/6u);
    runtime_->copyFromTensor(bufC, batchedOut.data(), M * N * sizeof(float));
  }

  std::vector<float> perRowOut(M * N);
  for (uint32_t m = 0; m < M; ++m) {
    auto bufRow =
        runtime_->createTensor({K}, DataType::Float32, dataA.data() + m * K);
    auto bufOut = runtime_->ops().matmul(bufRow, bufB, bufS);
    runtime_->copyFromTensor(bufOut, perRowOut.data() + m * N,
                             N * sizeof(float));
  }

  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      float b = batchedOut[m * N + n];
      float p = perRowOut[m * N + n];
      ASSERT_NEAR(b, p, std::abs(p) * 2e-3f + 0.05f)
          << "m=" << m << " n=" << n;
    }
  }
}

// Batched rmsNorm at Mistral dim (5120) against a CPU reference.
TEST_F(MatrixOpsTest, RMSNorm_Batched_MistralDim) {
  const uint32_t N = 13, dim = 5120;

  std::vector<float> hidden(N * dim);
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &x : hidden) x = dist(gen);

  std::vector<float> weight(dim);
  for (auto &w : weight) w = dist(gen) * 0.1f + 1.0f;

  auto bufH = runtime_->createTensor({N, dim}, DataType::Float32, hidden.data());
  auto bufW = runtime_->createTensor({dim}, DataType::Float32, weight.data());
  auto bufNormed = runtime_->ops().rmsNorm(bufH, bufW, 1e-5f);
  std::vector<float> got(N * dim);
  runtime_->copyFromTensor(bufNormed, got.data(), N * dim * sizeof(float));

  for (uint32_t i = 0; i < N; ++i) {
    double ss = 0.0;
    for (uint32_t j = 0; j < dim; ++j) {
      ss += static_cast<double>(hidden[i * dim + j]) * hidden[i * dim + j];
    }
    double scale = 1.0 / std::sqrt(ss / dim + 1e-5);
    for (uint32_t j = 0; j < dim; ++j) {
      double expected = static_cast<double>(hidden[i * dim + j]) * scale * weight[j];
      ASSERT_NEAR(got[i * dim + j], static_cast<float>(expected),
                  std::abs(expected) * 1e-3f + 1e-4f)
          << "row=" << i << " col=" << j;
    }
  }
}

// Phase-2 LTX groundwork: interleaved RoPE op + composed bidirectional
// attention recipe (transpose + views + matmul + softmax + matmulBinary).
TEST_F(MatrixOpsTest, RoPEInterleaved_MatchesCPU) {
  const uint32_t S = 3, D = 16;
  std::vector<float> x(S * D);
  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &val : x) val = dist(gen);

  std::vector<float> cosTbl(S * D), sinTbl(S * D);
  for (uint32_t s = 0; s < S; ++s) {
    for (uint32_t k = 0; k < D / 2; ++k) {
      float theta = 0.37f * (s + 1) * (k + 1);
      float c = std::cos(theta), si = std::sin(theta);
      cosTbl[s * D + 2 * k] = cosTbl[s * D + 2 * k + 1] = c;
      sinTbl[s * D + 2 * k] = sinTbl[s * D + 2 * k + 1] = si;
    }
  }

  auto bufX = runtime_->createTensor({S, D}, DataType::Float32, x.data());
  auto bufCos = runtime_->createTensor({S, D}, DataType::Float32, cosTbl.data());
  auto bufSin = runtime_->createTensor({S, D}, DataType::Float32, sinTbl.data());
  auto bufOut = runtime_->ops().applyRoPEInterleaved(bufX, bufCos, bufSin);
  std::vector<float> got(S * D);
  runtime_->copyFromTensor(bufOut, got.data(), got.size() * sizeof(float));

  std::vector<float> expected(S * D);
  for (uint32_t s = 0; s < S; ++s) {
    for (uint32_t k = 0; k < D / 2; ++k) {
      float c = cosTbl[s * D + 2 * k], si = sinTbl[s * D + 2 * k];
      float x0 = x[s * D + 2 * k], x1 = x[s * D + 2 * k + 1];
      expected[s * D + 2 * k] = x0 * c - x1 * si;
      expected[s * D + 2 * k + 1] = x1 * c + x0 * si;
    }
  }

  for (uint32_t s = 0; s < S; ++s) {
    for (uint32_t k = 0; k < D; ++k) {
      ASSERT_NEAR(got[s * D + k], expected[s * D + k], 1e-5f)
          << "s=" << s << " k=" << k;
    }
  }
}

TEST_F(MatrixOpsTest, ComposedBidirectionalCrossAttention_MatchesCPU) {
  const uint32_t H = 4, Dh = 8, D = H * Dh, Sq = 6, Skv = 5;
  std::vector<float> q(Sq * D), k(Skv * D), v(Skv * D), wOut(D * D);
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &val : q) val = dist(gen);
  for (auto &val : k) val = dist(gen);
  for (auto &val : v) val = dist(gen);
  for (auto &val : wOut) val = dist(gen);

  // Scale q by 1/sqrt(Dh)
  const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
  std::vector<float> scaledQ(Sq * D);
  for (size_t i = 0; i < scaledQ.size(); ++i) scaledQ[i] = q[i] * scale;

  auto bufQ = runtime_->createTensor({Sq, D}, DataType::Float32, scaledQ.data());
  auto bufK = runtime_->createTensor({Skv, D}, DataType::Float32, k.data());
  auto bufV = runtime_->createTensor({Skv, D}, DataType::Float32, v.data());
  auto qT = runtime_->ops().transpose(bufQ);
  auto kT = runtime_->ops().transpose(bufK);
  auto vT = runtime_->ops().transpose(bufV);
  runtime_->ops().barrier();

  uint32_t alignedSq = (Sq + 3) & ~3u, alignedSkv = (Skv + 3) & ~3u;
  cut::Tensor acc;
  for (uint32_t h = 0; h < H; ++h) {
    runtime_->ops().barrier();
    auto qhT = runtime_->store().createTensorView(qT, static_cast<size_t>(h) * Dh * alignedSq * sizeof(float),
                                                  {Dh, Sq}, DataType::Float32);
    auto khT = runtime_->store().createTensorView(kT, static_cast<size_t>(h) * Dh * alignedSkv * sizeof(float),
                                                  {Dh, Skv}, DataType::Float32);
    auto vhT = runtime_->store().createTensorView(vT, static_cast<size_t>(h) * Dh * alignedSkv * sizeof(float),
                                                  {Dh, Skv}, DataType::Float32);
    auto Qh = runtime_->ops().transpose(qhT);
    auto scores = runtime_->ops().matmul(Qh, khT);
    auto probs = runtime_->ops().softmaxFused(scores, 1);
    auto Vh = runtime_->ops().transpose(vhT);
    auto outH = runtime_->ops().matmul(probs, Vh);
    auto bufWh = runtime_->createTensor({Dh, D}, DataType::Float32,
                                        wOut.data() + static_cast<size_t>(h) * Dh * D);
    if (h == 0) {
      acc = runtime_->ops().matmul(outH, bufWh);
    } else {
      acc = runtime_->ops().matmulBinary(cut::BinaryAdd, outH, bufWh, acc);
    }
  }

  std::vector<float> gpu(Sq * D);
  runtime_->copyFromTensor(acc, gpu.data(), gpu.size() * sizeof(float));

  // CPU reference
  std::vector<float> ref(Sq * D, 0.0f);
  for (uint32_t h = 0; h < H; ++h) {
    std::vector<double> scoresRef(Sq * Skv, 0.0);
    for (uint32_t i = 0; i < Sq; ++i) {
      for (uint32_t j = 0; j < Skv; ++j) {
        for (uint32_t d = 0; d < Dh; ++d) {
          scoresRef[i * Skv + j] += scaledQ[i * D + h * Dh + d] * k[j * D + h * Dh + d];
        }
      }
    }
    // Softmax over j
    std::vector<double> probs(Sq * Skv);
    for (uint32_t i = 0; i < Sq; ++i) {
      double maxScore = *std::max_element(scoresRef.begin() + i * Skv, scoresRef.begin() + (i + 1) * Skv);
      double sumExp = 0.0;
      for (uint32_t j = 0; j < Skv; ++j) {
        probs[i * Skv + j] = std::exp(scoresRef[i * Skv + j] - maxScore);
        sumExp += probs[i * Skv + j];
      }
      for (uint32_t j = 0; j < Skv; ++j) {
        probs[i * Skv + j] /= sumExp;
      }
    }
    // Context
    std::vector<double> ctx(Sq * Dh, 0.0);
    for (uint32_t i = 0; i < Sq; ++i) {
      for (uint32_t d = 0; d < Dh; ++d) {
        for (uint32_t j = 0; j < Skv; ++j) {
          ctx[i * Dh + d] += probs[i * Skv + j] * v[j * D + h * Dh + d];
        }
      }
    }
    // Accumulate into ref
    for (uint32_t i = 0; i < Sq; ++i) {
      for (uint32_t n = 0; n < D; ++n) {
        for (uint32_t d = 0; d < Dh; ++d) {
          ref[i * D + n] += ctx[i * Dh + d] * wOut[(h * Dh + d) * D + n];
        }
      }
    }
  }

  for (uint32_t i = 0; i < Sq; ++i) {
    for (uint32_t n = 0; n < D; ++n) {
      float tol = std::abs(ref[i * D + n]) * 2e-3f + 1e-3f;
      ASSERT_NEAR(gpu[i * D + n], ref[i * D + n], tol) << "i=" << i << " n=" << n;
    }
  }
}

// Row-broadcast binary op: out[r,c] = op(a[r,c], b[c]). cols=6 deliberately
// not a multiple of 4 to exercise the padding lanes.
TEST_F(MatrixOpsTest, BinaryOpRowBcast_AddMul_MatchesCPU) {
  const uint32_t rows = 5, cols = 6;
  std::vector<float> aData(rows * cols), bData(cols);
  std::mt19937 gen(3);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &v : aData) v = dist(gen);
  for (auto &v : bData) v = dist(gen);

  auto bufA = runtime_->createTensor({rows, cols}, DataType::Float32, aData.data());
  auto bufB = runtime_->createTensor({cols}, DataType::Float32, bData.data());

  std::vector<float> got(rows * cols);
  auto outAdd = runtime_->ops().binaryOpRowBcast(cut::BinaryAdd, bufA, bufB);
  runtime_->copyFromTensor(outAdd, got.data(), got.size() * sizeof(float));
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t c = 0; c < cols; ++c) {
      ASSERT_NEAR(got[r * cols + c], aData[r * cols + c] + bData[c], 1e-6f)
          << "add r=" << r << " c=" << c;
    }
  }

  auto outMul = runtime_->ops().binaryOpRowBcast(cut::BinaryMul, bufA, bufB);
  runtime_->copyFromTensor(outMul, got.data(), got.size() * sizeof(float));
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t c = 0; c < cols; ++c) {
      ASSERT_NEAR(got[r * cols + c], aData[r * cols + c] * bData[c], 1e-6f)
          << "mul r=" << r << " c=" << c;
    }
  }
}

// ============================================================================
// Gated DeltaNet (Qwen3.5 linear attention) ops
// ============================================================================

// Causal conv1d (kernel 4) + SiLU with a rolling state, reading the conv input
// at a column offset of a wider row. Split over two calls so the state
// carry-over is checked as well.
// N1/N2 below 8 exercise the sequential decode kernel, >= 8 the parallel
// prefill kernel plus the separate state update.
static void checkSsmConv(Runtime *runtime_, uint32_t N1, uint32_t N2) {
  const uint32_t C = 36, xStride = 44, xOffset = 4;
  const uint32_t N = N1 + N2;
  std::mt19937 gen(11);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> x(N * xStride), w(C * 4), state0(3 * C);
  for (auto &v : x) v = dist(gen);
  for (auto &v : w) v = dist(gen);
  for (auto &v : state0) v = dist(gen);

  // CPU reference.
  std::vector<float> ref(N * C), hist = state0;
  for (uint32_t c = 0; c < C; ++c) {
    float h[3] = {hist[c], hist[C + c], hist[2 * C + c]};
    for (uint32_t t = 0; t < N; ++t) {
      float xv = x[t * xStride + xOffset + c];
      float acc = w[c * 4] * h[0] + w[c * 4 + 1] * h[1] + w[c * 4 + 2] * h[2] +
                  w[c * 4 + 3] * xv;
      ref[t * C + c] = acc / (1.0f + std::exp(-acc));
      h[0] = h[1];
      h[1] = h[2];
      h[2] = xv;
    }
    hist[c] = h[0];
    hist[C + c] = h[1];
    hist[2 * C + c] = h[2];
  }

  auto bufW = runtime_->createTensor({C, 4}, DataType::Float32, w.data());
  auto bufState =
      runtime_->createTensor({3, C}, DataType::Float32, state0.data());
  auto bufX1 = runtime_->createTensor({N1, xStride}, DataType::Float32, x.data());
  auto bufX2 = runtime_->createTensor({N2, xStride}, DataType::Float32,
                                      x.data() + N1 * xStride);
  auto out1 = runtime_->ops().ssmConv(bufX1, bufW, bufState, N1, xStride, xOffset);
  runtime_->ops().barrier();
  auto out2 = runtime_->ops().ssmConv(bufX2, bufW, bufState, N2, xStride, xOffset);

  std::vector<float> got(N * C), gotState(3 * C);
  runtime_->copyFromTensor(out1, got.data(), N1 * C * sizeof(float));
  runtime_->copyFromTensor(out2, got.data() + N1 * C, N2 * C * sizeof(float));
  runtime_->copyFromTensor(bufState, gotState.data(), gotState.size() * sizeof(float));
  for (uint32_t i = 0; i < N * C; ++i)
    ASSERT_NEAR(got[i], ref[i], 1e-5f) << "out i=" << i;
  for (uint32_t i = 0; i < 3 * C; ++i)
    ASSERT_NEAR(gotState[i], hist[i], 0.0f) << "state i=" << i;
}

TEST_F(MatrixOpsTest, SsmConv_MatchesCPU) { checkSsmConv(runtime_, 3, 2); }

TEST_F(MatrixOpsTest, SsmConv_PrefillPath_MatchesCPU) {
  checkSsmConv(runtime_, 9, 12);
}

// Fused Gated DeltaNet step against a double-precision CPU reference: 2 key
// heads tiled across 4 value heads (v head h uses k head h % 2), z/beta/alpha
// read from a strided projection, two calls to check the state carry-over.
// N1/N2 below 8 exercise the fused decode kernel, >= 8 the three-stage
// prefill path (GdnPrep -> GdnScan -> GdnGatedNorm).
static void checkGatedDeltaNet(Runtime *runtime_, uint32_t N1, uint32_t N2) {
  const uint32_t D = 128, nK = 2, nV = 4, N = N1 + N2;
  const uint32_t keyDim = nK * D, convDim = 2 * keyDim + nV * D;
  const uint32_t zOff = 0, betaOff = nV * D, alphaOff = betaOff + nV;
  const uint32_t projStride = alphaOff + nV; // 520, a multiple of 4
  const float eps = 1e-6f;
  std::mt19937 gen(5);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> qkv(N * convDim), proj(N * projStride), ssmA(nV), dtB(nV),
      normW(D), state0(nV * D * D);
  for (auto &v : qkv) v = dist(gen);
  for (auto &v : proj) v = dist(gen);
  for (auto &v : ssmA) v = -std::exp(dist(gen));
  for (auto &v : dtB) v = dist(gen);
  for (auto &v : normW) v = 1.0f + 0.2f * dist(gen);
  for (auto &v : state0) v = 0.1f * dist(gen);

  std::vector<double> S(state0.begin(), state0.end());
  std::vector<float> ref(N * nV * D);
  for (uint32_t t = 0; t < N; ++t) {
    for (uint32_t h = 0; h < nV; ++h) {
      const uint32_t kh = h % nK;
      const float *row = &qkv[t * convDim];
      double qn = 0, kn = 0;
      for (uint32_t i = 0; i < D; ++i) {
        qn += double(row[kh * D + i]) * row[kh * D + i];
        kn += double(row[keyDim + kh * D + i]) * row[keyDim + kh * D + i];
      }
      qn = std::max(std::sqrt(qn), double(eps));
      kn = std::max(std::sqrt(kn), double(eps));
      std::vector<double> q(D), k(D), o(D);
      for (uint32_t i = 0; i < D; ++i) {
        q[i] = row[kh * D + i] / qn / std::sqrt(double(D));
        k[i] = row[keyDim + kh * D + i] / kn;
      }
      const double a = proj[t * projStride + alphaOff + h] + dtB[h];
      const double g = std::exp(ssmA[h] * std::log1p(std::exp(a)));
      const double beta = 1.0 / (1.0 + std::exp(-proj[t * projStride + betaOff + h]));
      double *Sh = &S[size_t(h) * D * D]; // Sh[k * D + j]
      for (uint32_t j = 0; j < D; ++j) {
        double kv = 0;
        for (uint32_t i = 0; i < D; ++i) {
          Sh[i * D + j] *= g;
          kv += Sh[i * D + j] * k[i];
        }
        const double d = (row[2 * keyDim + h * D + j] - kv) * beta;
        double acc = 0;
        for (uint32_t i = 0; i < D; ++i) {
          Sh[i * D + j] += k[i] * d;
          acc += Sh[i * D + j] * q[i];
        }
        o[j] = acc;
      }
      double ss = 0;
      for (uint32_t j = 0; j < D; ++j) ss += o[j] * o[j];
      const double r = 1.0 / std::sqrt(ss / D + eps);
      for (uint32_t j = 0; j < D; ++j) {
        const double z = proj[t * projStride + zOff + h * D + j];
        ref[t * nV * D + h * D + j] =
            float(o[j] * r * normW[j] * (z / (1.0 + std::exp(-z))));
      }
    }
  }

  auto mk = [&](std::vector<uint32_t> shape, const float *p) {
    return runtime_->createTensor(shape, DataType::Float32, p);
  };
  auto bA = mk({nV}, ssmA.data()), bDt = mk({nV}, dtB.data()),
       bNw = mk({D}, normW.data()), bS = mk({nV, D, D}, state0.data());
  auto q1 = mk({N1, convDim}, qkv.data()), q2 = mk({N2, convDim}, qkv.data() + N1 * convDim);
  auto p1 = mk({N1, projStride}, proj.data()),
       p2 = mk({N2, projStride}, proj.data() + N1 * projStride);
  auto o1 = runtime_->ops().gatedDeltaNet(q1, p1, bA, bDt, bNw, bS, N1, nK, nV,
                                          convDim, projStride, zOff, betaOff,
                                          alphaOff, eps);
  runtime_->ops().barrier();
  auto o2 = runtime_->ops().gatedDeltaNet(q2, p2, bA, bDt, bNw, bS, N2, nK, nV,
                                          convDim, projStride, zOff, betaOff,
                                          alphaOff, eps);

  std::vector<float> got(N * nV * D), gotS(nV * D * D);
  runtime_->copyFromTensor(o1, got.data(), N1 * nV * D * sizeof(float));
  runtime_->copyFromTensor(o2, got.data() + N1 * nV * D, N2 * nV * D * sizeof(float));
  runtime_->copyFromTensor(bS, gotS.data(), gotS.size() * sizeof(float));
  for (uint32_t i = 0; i < got.size(); ++i)
    ASSERT_NEAR(got[i], ref[i], std::abs(ref[i]) * 1e-3f + 1e-4f) << "out i=" << i;
  for (uint32_t i = 0; i < gotS.size(); ++i)
    ASSERT_NEAR(gotS[i], S[i], std::abs(S[i]) * 1e-3 + 1e-5) << "state i=" << i;
}

TEST_F(MatrixOpsTest, GatedDeltaNet_MatchesCPU) {
  checkGatedDeltaNet(runtime_, 2, 2);
}

TEST_F(MatrixOpsTest, GatedDeltaNet_PrefillPath_MatchesCPU) {
  checkGatedDeltaNet(runtime_, 20, 21);
}

// In-place per-head RMSNorm over a column window of strided rows; columns
// outside the window must be untouched.
TEST_F(MatrixOpsTest, HeadRMSNorm_InPlaceStrided_MatchesCPU) {
  const uint32_t rows = 3, nHeads = 2, headDim = 160, stride = 400, off = 40;
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> data(rows * stride), w(headDim);
  for (auto &v : data) v = dist(gen);
  for (auto &v : w) v = dist(gen);
  std::vector<float> ref = data;
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t h = 0; h < nHeads; ++h) {
      float *x = &ref[r * stride + off + h * headDim];
      double ss = 0;
      for (uint32_t i = 0; i < headDim; ++i) ss += double(x[i]) * x[i];
      const float s = float(1.0 / std::sqrt(ss / headDim + 1e-6));
      for (uint32_t i = 0; i < headDim; ++i) x[i] = x[i] * s * w[i];
    }
  }
  auto bufD = runtime_->createTensor({rows, stride}, DataType::Float32, data.data());
  auto bufW = runtime_->createTensor({headDim}, DataType::Float32, w.data());
  runtime_->ops().headRMSNorm(bufD, bufW, rows, nHeads, headDim, stride, off, 1e-6f);
  std::vector<float> got(rows * stride);
  runtime_->copyFromTensor(bufD, got.data(), got.size() * sizeof(float));
  for (uint32_t i = 0; i < got.size(); ++i)
    ASSERT_NEAR(got[i], ref[i], std::abs(ref[i]) * 1e-5f + 1e-5f) << "i=" << i;
}

// In-place data *= sigmoid(gate) with the gate at a column offset of wider rows.
TEST_F(MatrixOpsTest, SigmoidGateMul_MatchesCPU) {
  const uint32_t rows = 3, width = 300, gStride = 612, gOff = 300;
  std::mt19937 gen(9);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
  std::vector<float> data(rows * width), gate(rows * gStride);
  for (auto &v : data) v = dist(gen);
  for (auto &v : gate) v = dist(gen);
  auto bufD = runtime_->createTensor({rows, width}, DataType::Float32, data.data());
  auto bufG = runtime_->createTensor({rows, gStride}, DataType::Float32, gate.data());
  runtime_->ops().sigmoidGateMul(bufD, bufG, rows, width, width, gStride, gOff);
  std::vector<float> got(rows * width);
  runtime_->copyFromTensor(bufD, got.data(), got.size() * sizeof(float));
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t c = 0; c < width; ++c) {
      const float g = gate[r * gStride + gOff + c];
      const float want = data[r * width + c] / (1.0f + std::exp(-g));
      ASSERT_NEAR(got[r * width + c], want, 1e-5f) << "r=" << r << " c=" << c;
    }
  }
}

// int8 tensor-core GEMM over quantized activations and row-major Q8_0
// weights. M and N are deliberately not tile multiples (64 / 128) so the
// zero-filled tails are exercised; every epilogue mode is checked. The CPU
// reference quantizes A exactly like Q8QuantizeRows, so the only difference
// left is fp32 accumulation order.
TEST_F(MatrixOpsTest, MatMulQ8I8_MatchesCPU) {
  if (!runtime_->store().caps().int8Mma) {
    GTEST_SKIP() << "int8 tensor-core GEMM not available on this device";
  }
  const uint32_t M = 70, N = 200, K = 256, nb = K / 32;
  std::mt19937 gen(21);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<int> qdist(-127, 127);
  std::vector<float> a(M * K), dd(M * N);
  std::vector<int8_t> wq(N * K);
  std::vector<uint16_t> ws(N * nb);
  std::vector<float> wsF(N * nb);
  for (auto &v : a) v = dist(gen);
  for (auto &v : dd) v = dist(gen);
  for (auto &v : wq) v = static_cast<int8_t>(qdist(gen));
  for (size_t i = 0; i < ws.size(); ++i) {
    // fp16 scales that are exact in fp16 (multiples of 1/1024).
    wsF[i] = static_cast<float>(1 + (i * 37) % 200) / 1024.0f;
    uint32_t bits;
    std::memcpy(&bits, &wsF[i], sizeof(bits));
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xff) - 127 + 15;
    ws[i] = static_cast<uint16_t>((exp << 10) | ((bits >> 13) & 0x3ff));
  }

  // Reference: quantize A per 32-block like the kernel, then dequantized dot.
  std::vector<float> ref(M * N);
  for (uint32_t m = 0; m < M; ++m) {
    std::vector<int> qa(K);
    std::vector<float> sa(nb);
    for (uint32_t b = 0; b < nb; ++b) {
      float amax = 0.0f;
      for (uint32_t i = 0; i < 32; ++i)
        amax = std::max(amax, std::abs(a[m * K + b * 32 + i]));
      sa[b] = amax / 127.0f;
      const float inv = sa[b] > 0.0f ? 1.0f / sa[b] : 0.0f;
      for (uint32_t i = 0; i < 32; ++i)
        qa[b * 32 + i] = static_cast<int>(std::nearbyint(a[m * K + b * 32 + i] * inv));
    }
    for (uint32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      for (uint32_t b = 0; b < nb; ++b) {
        int isum = 0;
        for (uint32_t i = 0; i < 32; ++i)
          isum += qa[b * 32 + i] * wq[n * K + b * 32 + i];
        acc += double(isum) * sa[b] * wsF[n * nb + b];
      }
      ref[m * N + n] = static_cast<float>(acc);
    }
  }

  auto bufA = runtime_->createTensor({M, K}, DataType::Float32, a.data());
  auto bufD = runtime_->createTensor({M, N}, DataType::Float32, dd.data());
  auto bufWq = runtime_->createTensor({N, K}, DataType::Int8, wq.data());
  auto bufWs = runtime_->createTensor({N, nb}, DataType::Float16, ws.data());
  auto [qv, qs] = runtime_->ops().quantizeRowsQ8(bufA);

  std::vector<float> got(M * N);
  for (uint32_t fusion = 0; fusion <= 3; ++fusion) {
    auto out = runtime_->ops().matmulQ8I8(qv, qs, bufWq, bufWs, fusion,
                                          fusion >= 2 ? bufD : Tensor{});
    runtime_->copyFromTensor(out, got.data(), got.size() * sizeof(float));
    for (uint32_t i = 0; i < M * N; ++i) {
      float r = ref[i];
      if (fusion == 1) r = r / (1.0f + std::exp(-r));
      if (fusion == 2) r = r + dd[i];
      if (fusion == 3) r = r * dd[i];
      ASSERT_NEAR(got[i], r, std::abs(r) * 1e-4f + 1e-3f)
          << "fusion=" << fusion << " m=" << i / N << " n=" << i % N;
    }
  }
}

namespace {
uint16_t qgemmToHalf(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t sign = bits >> 31;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xff) - 127 + 15;
  return static_cast<uint16_t>((sign << 15) | (exp << 10) | ((bits >> 13) & 0x3ff));
}

// CPU reference of Q8QuantizeRows for one row: per 32-block scale d and q.
void qgemmQuantizeRow(const float *x, uint32_t K, std::vector<float> &d,
                      std::vector<int> &q) {
  d.assign(K / 32, 0.0f);
  q.assign(K, 0);
  for (uint32_t b = 0; b < K / 32; ++b) {
    float amax = 0.0f;
    for (uint32_t i = 0; i < 32; ++i)
      amax = std::max(amax, std::abs(x[b * 32 + i]));
    d[b] = amax / 127.0f;
    const float inv = d[b] > 0.0f ? 1.0f / d[b] : 0.0f;
    for (uint32_t i = 0; i < 32; ++i)
      q[b * 32 + i] = static_cast<int>(std::nearbyint(x[b * 32 + i] * inv));
  }
}

float qgemmEpilogue(float r, float d, uint32_t fusion) {
  if (fusion == 1) return r / (1.0f + std::exp(-r));
  if (fusion == 2) return r + d;
  if (fusion == 3) return r * d;
  return r;
}
} // namespace

// Row-major Q4 ("Q4NK", exact Q4_K: 6-bit sc/m per block, fp16 d/dmin per
// 256) against a CPU reference that quantizes A exactly like Q8QuantizeRows:
// GEMV (M <= 4), skinny GEMM (M = 29 / 40: 32- and 64-token tiles) and tiled
// GEMM (M = 70, not a tile multiple), every epilogue; N = 200 is not a
// multiple of either kernel's column tile. Plus the strided write into a
// column range of a wider buffer.
TEST_F(MatrixOpsTest, MatMulQ4NK_MatchesCPU) {
  if (!runtime_->store().caps().int8Mma) {
    GTEST_SKIP() << "int8 tensor-core GEMM not available on this device";
  }
  const uint32_t N = 200, K = 512, nb = K / 32, ns = K / 256;
  std::mt19937 gen(33);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<int> qdist(0, 15), sdist(0, 63);
  std::vector<uint8_t> q(N * K), packed(N * K / 2), scm(N * 2 * nb);
  std::vector<uint16_t> dm(N * 2 * ns);
  std::vector<float> dF(N * ns), dminF(N * ns);
  for (auto &v : q) v = static_cast<uint8_t>(qdist(gen));
  for (auto &v : scm) v = static_cast<uint8_t>(sdist(gen));
  for (uint32_t n = 0; n < N; ++n) {
    for (uint32_t s = 0; s < ns; ++s) {
      dF[n * ns + s] = static_cast<float>(1 + (n * 7 + s * 13) % 60) / 4096.0f;
      dminF[n * ns + s] = static_cast<float>(1 + (n * 5 + s * 3) % 50) / 2048.0f;
      dm[(n * ns + s) * 2] = qgemmToHalf(dF[n * ns + s]);
      dm[(n * ns + s) * 2 + 1] = qgemmToHalf(dminF[n * ns + s]);
    }
    for (uint32_t b = 0; b < nb; ++b)
      for (uint32_t j = 0; j < 16; ++j)
        packed[n * K / 2 + b * 16 + j] = static_cast<uint8_t>(
            q[n * K + b * 32 + j] | (q[n * K + b * 32 + j + 16] << 4));
  }
  auto weight = [&](uint32_t n, uint32_t k) {
    const uint32_t b = k / 32, s = k / 256;
    return double(q[n * K + k]) * dF[n * ns + s] * scm[(n * nb + b) * 2] -
           double(dminF[n * ns + s]) * scm[(n * nb + b) * 2 + 1];
  };
  auto bufWq = runtime_->createTensor({N, K / 2}, DataType::Int8, packed.data());
  auto bufWs = runtime_->createTensor({N, 2 * nb}, DataType::Int8, scm.data());
  auto bufWd = runtime_->createTensor({N, 2 * ns}, DataType::Float16, dm.data());

  for (uint32_t M : {1u, 3u, 29u, 40u, 70u}) {
    std::vector<float> a(M * K), dd(M * N), ref(M * N);
    for (auto &v : a) v = dist(gen);
    for (auto &v : dd) v = dist(gen);
    for (uint32_t m = 0; m < M; ++m) {
      std::vector<float> da;
      std::vector<int> qa;
      qgemmQuantizeRow(&a[m * K], K, da, qa);
      for (uint32_t n = 0; n < N; ++n) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k)
          acc += qa[k] * double(da[k / 32]) * weight(n, k);
        ref[m * N + n] = static_cast<float>(acc);
      }
    }
    auto bufA = runtime_->createTensor({M, K}, DataType::Float32, a.data());
    auto bufD = runtime_->createTensor({M, N}, DataType::Float32, dd.data());
    auto [qv, qs] = runtime_->ops().quantizeRowsQ8(bufA);
    std::vector<float> got(M * N);
    for (uint32_t fusion = 0; fusion <= 3; ++fusion) {
      auto out = runtime_->ops().matmulQ4NK(qv, qs, bufWq, bufWs, bufWd, fusion,
                                            fusion >= 2 ? bufD : Tensor{});
      runtime_->copyFromTensor(out, got.data(), got.size() * sizeof(float));
      for (uint32_t i = 0; i < M * N; ++i) {
        const float r = qgemmEpilogue(ref[i], dd[i], fusion);
        ASSERT_NEAR(got[i], r, std::abs(r) * 1e-4f + 2e-3f)
            << "M=" << M << " fusion=" << fusion << " m=" << i / N
            << " n=" << i % N;
      }
    }

    // Strided write: columns [64, 64 + N) of a [M, W] buffer.
    const uint32_t W = 320, off = 64;
    std::vector<float> wide(M * W, -7.0f);
    auto bufWide = runtime_->createTensor({M, W}, DataType::Float32, wide.data());
    auto view = runtime_->store().createTensorView(
        bufWide, off * sizeof(float), {(M - 1) * W + N}, DataType::Float32);
    runtime_->ops().matmulQ4NK(qv, qs, bufWq, bufWs, bufWd, 0, {}, view, W);
    runtime_->copyFromTensor(bufWide, wide.data(), wide.size() * sizeof(float));
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t c = 0; c < W; ++c) {
        const float v = wide[m * W + c];
        if (c < off || c >= off + N) {
          ASSERT_EQ(v, -7.0f) << "M=" << M << " clobbered m=" << m << " c=" << c;
        } else {
          const float r = ref[m * N + c - off];
          ASSERT_NEAR(v, r, std::abs(r) * 1e-4f + 2e-3f)
              << "M=" << M << " strided m=" << m << " n=" << c - off;
        }
      }
    }
  }
}

// Row-major Q6 ("Q6NK", exact Q6_K: lo/hi planes, int8 scale per 16, fp16 d
// per 256) against a CPU reference: GEMV, skinny GEMM (M = 29 / 40) and tiled
// GEMM, every epilogue.
TEST_F(MatrixOpsTest, MatMulQ6NK_MatchesCPU) {
  if (!runtime_->store().caps().int8Mma) {
    GTEST_SKIP() << "int8 tensor-core GEMM not available on this device";
  }
  const uint32_t N = 136, K = 512, nb = K / 32, ns = K / 256;
  std::mt19937 gen(34);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_int_distribution<int> qdist(0, 63), sdist(-128, 127);
  std::vector<uint8_t> q(N * K), lo(N * K / 2, 0), hi(N * K / 4, 0);
  std::vector<int8_t> sc(N * K / 16);
  std::vector<uint16_t> dH(N * ns);
  std::vector<float> dF(N * ns);
  for (auto &v : q) v = static_cast<uint8_t>(qdist(gen));
  for (auto &v : sc) v = static_cast<int8_t>(sdist(gen));
  for (uint32_t n = 0; n < N; ++n) {
    for (uint32_t s = 0; s < ns; ++s) {
      dF[n * ns + s] = static_cast<float>(1 + (n * 3 + s * 11) % 40) / 8192.0f;
      dH[n * ns + s] = qgemmToHalf(dF[n * ns + s]);
    }
    for (uint32_t b = 0; b < nb; ++b) {
      const uint8_t *qb = &q[n * K + b * 32];
      for (uint32_t j = 0; j < 16; ++j)
        lo[n * K / 2 + b * 16 + j] =
            static_cast<uint8_t>((qb[j] & 15) | ((qb[j + 16] & 15) << 4));
      for (uint32_t j = 0; j < 8; ++j) {
        uint8_t v = 0;
        for (uint32_t i = 0; i < 4; ++i)
          v |= static_cast<uint8_t>(((qb[j + 8 * i] >> 4) & 3) << (2 * i));
        hi[n * K / 4 + b * 8 + j] = v;
      }
    }
  }
  auto weight = [&](uint32_t n, uint32_t k) {
    return double(dF[n * ns + k / 256]) * sc[n * K / 16 + k / 16] *
           (int(q[n * K + k]) - 32);
  };
  auto bufLo = runtime_->createTensor({N, K / 2}, DataType::Int8, lo.data());
  auto bufHi = runtime_->createTensor({N, K / 4}, DataType::Int8, hi.data());
  auto bufSc = runtime_->createTensor({N, K / 16}, DataType::Int8, sc.data());
  auto bufD = runtime_->createTensor({N, ns}, DataType::Float16, dH.data());

  for (uint32_t M : {1u, 4u, 29u, 40u, 70u}) {
    std::vector<float> a(M * K), dd(M * N), ref(M * N);
    for (auto &v : a) v = dist(gen);
    for (auto &v : dd) v = dist(gen);
    for (uint32_t m = 0; m < M; ++m) {
      std::vector<float> da;
      std::vector<int> qa;
      qgemmQuantizeRow(&a[m * K], K, da, qa);
      for (uint32_t n = 0; n < N; ++n) {
        double acc = 0.0;
        for (uint32_t k = 0; k < K; ++k)
          acc += qa[k] * double(da[k / 32]) * weight(n, k);
        ref[m * N + n] = static_cast<float>(acc);
      }
    }
    auto bufA = runtime_->createTensor({M, K}, DataType::Float32, a.data());
    auto bufDD = runtime_->createTensor({M, N}, DataType::Float32, dd.data());
    auto [qv, qs] = runtime_->ops().quantizeRowsQ8(bufA);
    std::vector<float> got(M * N);
    for (uint32_t fusion = 0; fusion <= 3; ++fusion) {
      auto out = runtime_->ops().matmulQ6NK(qv, qs, bufLo, bufHi, bufSc, bufD,
                                            fusion, fusion >= 2 ? bufDD : Tensor{});
      runtime_->copyFromTensor(out, got.data(), got.size() * sizeof(float));
      for (uint32_t i = 0; i < M * N; ++i) {
        const float r = qgemmEpilogue(ref[i], dd[i], fusion);
        ASSERT_NEAR(got[i], r, std::abs(r) * 1e-4f + 2e-3f)
            << "M=" << M << " fusion=" << fusion << " m=" << i / N
            << " n=" << i % N;
      }
    }
  }
}

// RMSNormQ8 (RMSNorm fused with Q8QuantizeRows) against rmsNorm followed by
// quantizeRowsQ8: same int8 values (up to a rare +-1 from the reduction order
// of the norm) and scale planes.
TEST_F(MatrixOpsTest, RMSNormQ8_MatchesUnfused) {
  if (!runtime_->store().caps().int8Mma) {
    GTEST_SKIP() << "int8 kernels not available on this device";
  }
  std::mt19937 gen(35);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  for (uint32_t K : {512u, 4096u, 8192u}) {
    for (uint32_t M : {1u, 37u}) {
      std::vector<float> x(M * K), w(K);
      for (auto &v : x) v = dist(gen);
      for (auto &v : w) v = dist(gen);
      auto bufX = runtime_->createTensor({M, K}, DataType::Float32, x.data());
      auto bufW = runtime_->createTensor({K}, DataType::Float32, w.data());
      auto [fq, fs] = runtime_->ops().rmsNormQ8(bufX, bufW, 1e-6f);
      auto normed = runtime_->ops().rmsNorm(bufX, bufW, 1e-6f);
      auto [uq, us] = runtime_->ops().quantizeRowsQ8(normed);
      std::vector<int8_t> a(M * K), b(M * K);
      runtime_->copyFromTensor(fq, a.data(), a.size());
      runtime_->copyFromTensor(uq, b.data(), b.size());
      size_t off = 0;
      for (size_t i = 0; i < a.size(); ++i) {
        ASSERT_LE(std::abs(a[i] - b[i]), 1) << "K=" << K << " M=" << M << " i=" << i;
        off += a[i] != b[i];
      }
      EXPECT_LE(off, a.size() / 1000) << "K=" << K << " M=" << M;
      const uint32_t stride = (M + 127) / 128 * 128;
      std::vector<float> sa(2 * (K / 32) * stride), sb(sa.size());
      runtime_->copyFromTensor(fs, sa.data(), sa.size() * sizeof(float));
      runtime_->copyFromTensor(us, sb.data(), sb.size() * sizeof(float));
      for (uint32_t p = 0; p < K / 32; ++p) // plane 0: d
        for (uint32_t m = 0; m < M; ++m)
          ASSERT_NEAR(sa[p * stride + m], sb[p * stride + m],
                      std::abs(sb[p * stride + m]) * 1e-5f)
              << "K=" << K << " M=" << M << " block=" << p << " m=" << m;
    }
  }
}

// ============================================================================
// MatMulQ4 Tests
// ============================================================================

// Helper: pack two nibble values (0-15) into one byte: low nibble + high nibble

TEST_F(MatrixOpsTest, MatMulQ4_Simple) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "quantmatmul/q4_simple")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(MatrixOpsTest, MatMulQ4_WithScales) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "quantmatmul/q4_withscales")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(MatrixOpsTest, MatMulQ4_VsReference) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "quantmatmul/q4_vsreference")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(MatrixOpsTest, MatMulQ8_AllVariants_VsReference) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "quantmatmul/q8_allvariants")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(MatrixOpsTest, MatMulQ8_RowMajor_VsReference) {
  bool found = false;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "quantmatmul/q8_rowmajor")
      continue;
    found = true;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
  EXPECT_TRUE(found) << "quantmatmul/q8_rowmajor is not registered";
}

TEST_F(MatrixOpsTest, MatMulQ4_AllVariants_VsReference) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "quantmatmul/q4_allvariants")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// =========================================================================
// Dequantization tests
// =========================================================================

TEST_F(MatrixOpsTest, Dequant_BF16) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "dequant/bf16")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(MatrixOpsTest, Dequant_Q4K) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "dequant/q4k")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(MatrixOpsTest, Dequant_Q6K) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "dequant/q6k")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// Registry-driven: verifies the "transpose/square" case.
TEST_F(MatrixOpsTest, Transpose_Square) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "transpose/square")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// Registry-driven: verifies the "transpose/rectangular" case.
TEST_F(MatrixOpsTest, Transpose_Rectangular) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "transpose/rectangular")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// Registry-driven: verifies the "dot/basic" case.
TEST_F(MatrixOpsTest, Dot_Basic) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "dot/basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// Registry-driven: verifies the "dot/larger" case.
TEST_F(MatrixOpsTest, Dot_LargerVectors) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "dot/larger")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// Global Norm Test
// ============================================================================

class NormTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(NormTest, Norm_KnownValues) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "norm/known")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(NormTest, Norm_VariousSizes) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "norm/varioussizes")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(NormTest, Norm_MultiDimensional) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "norm/multidim")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// Convolution Operation Tests
// ============================================================================

class ConvolutionTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }

  // CPU reference for conv1d: input [N,C_in,L_in], weight [C_out,C_in,kL]
  std::vector<float> conv1dRef(const std::vector<float> &input,
                               const std::vector<float> &weight,
                               uint32_t N,
                               uint32_t C_in,
                               uint32_t L_in,
                               uint32_t C_out,
                               uint32_t kL,
                               uint32_t stride,
                               uint32_t padding) {
    uint32_t L_out = (L_in + 2 * padding - kL) / stride + 1;
    std::vector<float> output(N * C_out * L_out, 0.0f);

    for (uint32_t n = 0; n < N; n++) {
      for (uint32_t co = 0; co < C_out; co++) {
        for (uint32_t lo = 0; lo < L_out; lo++) {
          float sum = 0.0f;
          for (uint32_t ci = 0; ci < C_in; ci++) {
            for (uint32_t k = 0; k < kL; k++) {
              int li =
                  static_cast<int>(lo * stride + k) - static_cast<int>(padding);
              if (li < 0 || li >= static_cast<int>(L_in))
                continue;
              sum += input[n * C_in * L_in + ci * L_in + li] *
                     weight[co * C_in * kL + ci * kL + k];
            }
          }
          output[n * C_out * L_out + co * L_out + lo] = sum;
        }
      }
    }
    return output;
  }

  // CPU reference for conv2d: input [N,C_in,H_in,W_in], weight
  // [C_out,C_in,kH,kW]
  std::vector<float> conv2dRef(const std::vector<float> &input,
                               const std::vector<float> &weight,
                               uint32_t N,
                               uint32_t C_in,
                               uint32_t H_in,
                               uint32_t W_in,
                               uint32_t C_out,
                               uint32_t kH,
                               uint32_t kW,
                               uint32_t strideH,
                               uint32_t strideW,
                               uint32_t padH,
                               uint32_t padW) {
    uint32_t H_out = (H_in + 2 * padH - kH) / strideH + 1;
    uint32_t W_out = (W_in + 2 * padW - kW) / strideW + 1;
    std::vector<float> output(N * C_out * H_out * W_out, 0.0f);

    for (uint32_t n = 0; n < N; n++) {
      for (uint32_t co = 0; co < C_out; co++) {
        for (uint32_t ho = 0; ho < H_out; ho++) {
          for (uint32_t wo = 0; wo < W_out; wo++) {
            float sum = 0.0f;
            for (uint32_t ci = 0; ci < C_in; ci++) {
              for (uint32_t kh = 0; kh < kH; kh++) {
                for (uint32_t kw = 0; kw < kW; kw++) {
                  int hi = static_cast<int>(ho * strideH + kh) -
                           static_cast<int>(padH);
                  int wi = static_cast<int>(wo * strideW + kw) -
                           static_cast<int>(padW);
                  if (hi < 0 || hi >= static_cast<int>(H_in) || wi < 0 ||
                      wi >= static_cast<int>(W_in))
                    continue;
                  sum +=
                      input[n * C_in * H_in * W_in + ci * H_in * W_in +
                            hi * W_in + wi] *
                      weight[co * C_in * kH * kW + ci * kH * kW + kh * kW + kw];
                }
              }
            }
            output[n * C_out * H_out * W_out + co * H_out * W_out + ho * W_out +
                   wo] = sum;
          }
        }
      }
    }
    return output;
  }
};

TEST_F(ConvolutionTest, Conv1D_Basic) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "conv1d/basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(ConvolutionTest, Conv1D_WithPadding) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "conv1d/padding")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(ConvolutionTest, Conv1D_WithStride) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "conv1d/stride")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(ConvolutionTest, Conv1D_MultiChannel) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "conv1d/multichannel")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(ConvolutionTest, Conv2D_Basic) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "conv2d/basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(ConvolutionTest, Conv2D_WithPadding) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "conv2d/padding")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(ConvolutionTest, Conv2D_WithStride) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "conv2d/stride")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(ConvolutionTest, Conv2D_MultiChannel) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "conv2d/multichannel")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(ConvolutionTest, Conv2D_StridePadding) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "conv2d/stridepadding")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// Tensor Creation Operation Tests
// ============================================================================

class TensorCreationTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(TensorCreationTest, Zeros_Float32) {
  const DataType dtype = DataType::Float32;

  for (uint32_t elements : {4u, 8u, 16u, 100u}) {
    SCOPED_TRACE("elements=" + std::to_string(elements));

    auto bufferOut = runtime_->ops().full({elements}, 0.0f, dtype);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(),
                             elements * sizeof(float));

    for (uint32_t i = 0; i < elements; ++i) {
      ASSERT_EQ(output[i], 0.0f) << "Mismatch at index " << i;
    }
  }
}

TEST_F(TensorCreationTest, Ones_Float32) {
  const DataType dtype = DataType::Float32;

  for (uint32_t elements : {4u, 8u, 16u, 100u}) {
    SCOPED_TRACE("elements=" + std::to_string(elements));

    auto bufferOut = runtime_->ops().full({elements}, 1.0f, dtype);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(),
                             elements * sizeof(float));

    for (uint32_t i = 0; i < elements; ++i) {
      ASSERT_EQ(output[i], 1.0f) << "Mismatch at index " << i;
    }
  }
}

TEST_F(TensorCreationTest, Full_Float32) {
  const DataType dtype = DataType::Float32;
  const float fillValue = 3.14f;

  for (uint32_t elements : {4u, 8u, 16u, 100u}) {
    SCOPED_TRACE("elements=" + std::to_string(elements));

    auto bufferOut = runtime_->ops().full({elements}, fillValue, dtype);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(),
                             elements * sizeof(float));

    for (uint32_t i = 0; i < elements; ++i) {
      ASSERT_NEAR(output[i], fillValue, 1e-5f) << "Mismatch at index " << i;
    }
  }
}

TEST_F(TensorCreationTest, Arange_Float32) {
  const DataType dtype = DataType::Float32;

  // arange(0, 8, 1) -> [0, 1, 2, 3, 4, 5, 6, 7]
  const uint32_t elements = 8;
  const float start = 0.0f;
  const float step = 1.0f;
  const float end = start + static_cast<float>(elements) * step;

  auto bufferOut = runtime_->ops().arange(start, end, step, dtype);

  std::vector<float> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(), elements * sizeof(float));

  for (uint32_t i = 0; i < elements; ++i) {
    float expected = start + static_cast<float>(i) * step;
    ASSERT_NEAR(output[i], expected, 1e-5f) << "Mismatch at index " << i;
  }
}

TEST_F(TensorCreationTest, Arange_WithStep) {
  const DataType dtype = DataType::Float32;

  // arange(1, ?, 0.5) -> [1.0, 1.5, 2.0, 2.5, ...]
  const uint32_t elements = 8;
  const float start = 1.0f;
  const float step = 0.5f;
  const float end = start + static_cast<float>(elements) * step;

  auto bufferOut = runtime_->ops().arange(start, end, step, dtype);

  std::vector<float> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(), elements * sizeof(float));

  for (uint32_t i = 0; i < elements; ++i) {
    float expected = start + static_cast<float>(i) * step;
    ASSERT_NEAR(output[i], expected, 1e-5f) << "Mismatch at index " << i;
  }
}

TEST_F(TensorCreationTest, Linspace_Float32) {
  const DataType dtype = DataType::Float32;

  // linspace(0, 1, 8) -> [0.0, 0.143, ..., 1.0]
  const uint32_t elements = 8;
  const float start = 0.0f;
  const float end = 1.0f;

  auto bufferOut =
      runtime_->ops().linspace(start, end, static_cast<int>(elements), dtype);

  std::vector<float> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(), elements * sizeof(float));

  const float step = (end - start) / static_cast<float>(elements - 1);
  for (uint32_t i = 0; i < elements; ++i) {
    float expected = start + static_cast<float>(i) * step;
    ASSERT_NEAR(output[i], expected, 1e-5f) << "Mismatch at index " << i;
  }
}

TEST_F(TensorCreationTest, Zeros_MultiDimensional) {
  const DataType dtype = DataType::Float32;

  std::vector<uint32_t> shape = {3, 4};
  const uint32_t elements = totalElements(shape);

  auto bufferOut = runtime_->ops().full(shape, 0.0f, dtype);

  std::vector<float> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(), elements * sizeof(float));

  for (uint32_t i = 0; i < elements; ++i) {
    ASSERT_EQ(output[i], 0.0f) << "Mismatch at index " << i;
  }
}

TEST_F(TensorCreationTest, Ones_MultiDimensional) {
  const DataType dtype = DataType::Float32;

  std::vector<uint32_t> shape = {3, 4};
  const uint32_t elements = totalElements(shape);

  auto bufferOut = runtime_->ops().full(shape, 1.0f, dtype);

  std::vector<float> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(), elements * sizeof(float));

  for (uint32_t i = 0; i < elements; ++i) {
    ASSERT_EQ(output[i], 1.0f) << "Mismatch at index " << i;
  }
}

TEST_F(TensorCreationTest, Zeros_Int32) {
  const DataType dtype = DataType::Int32;

  const uint32_t elements = 16;
  int32_t fillVal = 0;
  auto bufferOut =
      runtime_->ops().full({elements}, DataReference(fillVal), dtype);

  std::vector<int32_t> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(),
                           elements * sizeof(int32_t));

  for (uint32_t i = 0; i < elements; ++i) {
    ASSERT_EQ(output[i], 0) << "Mismatch at index " << i;
  }
}

TEST_F(TensorCreationTest, Ones_UInt32) {
  const DataType dtype = DataType::UInt32;

  const uint32_t elements = 16;
  uint32_t fillVal = 1;
  auto bufferOut =
      runtime_->ops().full({elements}, DataReference(fillVal), dtype);

  std::vector<uint32_t> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(),
                           elements * sizeof(uint32_t));

  for (uint32_t i = 0; i < elements; ++i) {
    ASSERT_EQ(output[i], 1u) << "Mismatch at index " << i;
  }
}

// ============================================================================
// Temporary Tensor Deallocation Tests
// ============================================================================

// Verify that temporary tensors created by ops are deallocated after use.
// Operations like reduce, dot, softmax, etc. create intermediate
// GPU buffers internally. These must be freed when their handles go out of
// scope so that GPU memory doesn't leak.
//
// Note: GPU operations are batched in a command buffer which holds references
// to bound buffers. flush() must be called to submit and release the command
// buffer before checking that buffers are freed.

TEST_F(VulkanBackendTest, TemporaryTensors_BinaryOp) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  auto a = runtime_->createTensor({4}, DataType::Float32, data.data());
  auto b = runtime_->createTensor({4}, DataType::Float32, data.data());
  runtime_->flush();
  size_t before = runtime_->bufferCount();

  {
    auto result = runtime_->ops().binaryOp(BinaryAdd, a, b);
    runtime_->flush();
    ASSERT_EQ(runtime_->bufferCount(), before + 1);
  }
  // After scope, the result handle is destroyed and buffer should be freed
  ASSERT_EQ(runtime_->bufferCount(), before);
}

TEST_F(VulkanBackendTest, TemporaryTensors_UnaryOp) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  auto a = runtime_->createTensor({4}, DataType::Float32, data.data());
  runtime_->flush();
  size_t before = runtime_->bufferCount();

  {
    auto result = runtime_->ops().unaryOp(UnaryNeg, a);
    runtime_->flush();
    ASSERT_EQ(runtime_->bufferCount(), before + 1);
  }
  ASSERT_EQ(runtime_->bufferCount(), before);
}

TEST_F(VulkanBackendTest, TemporaryTensors_Reduce) {
  // reduce returns a 1-element output tensor. The buffer is freed when
  // the returned handle goes out of scope.
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  auto a = runtime_->createTensor({4}, DataType::Float32, data.data());
  runtime_->flush();
  size_t before = runtime_->bufferCount();

  {
    auto result = runtime_->ops().reduce(ReduceSum, a);
    float sum = 0.0f;
    runtime_->copyFromTensor(result, &sum, sizeof(float));
    ASSERT_FLOAT_EQ(sum, 10.0f);
  }
  // The output buffer should have been freed after result goes out of scope
  ASSERT_EQ(runtime_->bufferCount(), before);
}

TEST_F(VulkanBackendTest, TemporaryTensors_Dot) {
  // dot creates a temporary 1-element output buffer internally
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  auto a = runtime_->createTensor({4}, DataType::Float32, data.data());
  auto b = runtime_->createTensor({4}, DataType::Float32, data.data());
  runtime_->flush();
  size_t before = runtime_->bufferCount();

  {
    auto result = runtime_->ops().dot(a, b);
    runtime_->flush();
    // dot now returns a {1} tensor; partials tensor should be freed
    ASSERT_EQ(runtime_->bufferCount(), before + 1);
  }
  // After scope, the returned output is also freed
  ASSERT_EQ(runtime_->bufferCount(), before);
}

TEST_F(VulkanBackendTest, TemporaryTensors_VarianceScalar) {
  // variance calls reduce internally (temporary buffer)
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  auto a = runtime_->createTensor({4}, DataType::Float32, data.data());
  runtime_->flush();
  size_t before = runtime_->bufferCount();

  {
    auto var = runtime_->ops().variance(a, 0);
    runtime_->flush();
    // variance now returns a {1} tensor
    ASSERT_EQ(runtime_->bufferCount(), before + 1);
  }
  // After scope, the returned output is also freed
  ASSERT_EQ(runtime_->bufferCount(), before);
}

TEST_F(VulkanBackendTest, TemporaryTensors_VarianceDim) {
  // variance with dim creates intermediate tensors via GPU ops.
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto a = runtime_->createTensor({2, 3}, DataType::Float32, data.data());
  runtime_->flush();
  size_t before = runtime_->bufferCount();

  {
    auto result = runtime_->ops().variance(a, 0, 1);
    runtime_->flush();
    // Only the returned output should exist (intermediates freed)
    ASSERT_EQ(runtime_->bufferCount(), before + 1);
  }
  // After scope, the returned output is also freed
  ASSERT_EQ(runtime_->bufferCount(), before);
}

TEST_F(VulkanBackendTest, TemporaryTensors_Softmax) {
  // softmax creates a maxHandle intermediate tensor via reduce
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto a = runtime_->createTensor({2, 3}, DataType::Float32, data.data());
  runtime_->flush();
  size_t before = runtime_->bufferCount();

  {
    auto result = runtime_->ops().softmax(a, 1);
    runtime_->flush();
    // Only the returned output should exist (maxHandle intermediate freed)
    ASSERT_EQ(runtime_->bufferCount(), before + 1);
  }
  // After scope, all buffers freed
  ASSERT_EQ(runtime_->bufferCount(), before);
}

TEST_F(VulkanBackendTest, TemporaryTensors_LogSoftmax) {
  // logSoftmax creates a maxHandle intermediate tensor via reduce
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto a = runtime_->createTensor({2, 3}, DataType::Float32, data.data());
  runtime_->flush();
  size_t before = runtime_->bufferCount();

  {
    auto result = runtime_->ops().logSoftmax(a, 1);
    runtime_->flush();
    // Only the returned output should exist (maxHandle intermediate freed)
    ASSERT_EQ(runtime_->bufferCount(), before + 1);
  }
  ASSERT_EQ(runtime_->bufferCount(), before);
}

TEST_F(VulkanBackendTest, TemporaryTensors_ReduceWithDim) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto a = runtime_->createTensor({2, 3}, DataType::Float32, data.data());
  runtime_->flush();
  size_t before = runtime_->bufferCount();

  {
    auto result = runtime_->ops().reduce(ReduceSum, a, 1);
    runtime_->flush();
    ASSERT_EQ(runtime_->bufferCount(), before + 1);
  }
  ASSERT_EQ(runtime_->bufferCount(), before);
}

TEST_F(VulkanBackendTest, TemporaryTensors_Reshape) {
  // reshape creates a new output buffer and uses encodeCopy
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto a = runtime_->createTensor({2, 3}, DataType::Float32, data.data());
  runtime_->flush();
  size_t before = runtime_->bufferCount();

  {
    auto result = runtime_->ops().reshape(a, {3, 2});
    runtime_->flush();
    ASSERT_EQ(runtime_->bufferCount(), before + 1);
  }
  ASSERT_EQ(runtime_->bufferCount(), before);
}

TEST_F(VulkanBackendTest, TemporaryTensors_ChainedOps) {
  // Chained operations: each intermediate should be freed when no longer held
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  auto a = runtime_->createTensor({4}, DataType::Float32, data.data());
  runtime_->flush();
  size_t before = runtime_->bufferCount();

  {
    auto neg = runtime_->ops().unaryOp(UnaryNeg, a);
    auto added = runtime_->ops().binaryOp(BinaryAdd, neg, 10.0f);
    runtime_->flush();
    ASSERT_EQ(runtime_->bufferCount(), before + 2);
  }
  // Both intermediate buffers should be freed
  ASSERT_EQ(runtime_->bufferCount(), before);
}

TEST_F(VulkanBackendTest, TemporaryTensors_Matmul) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  auto a = runtime_->createTensor({2, 2}, DataType::Float32, data.data());
  auto b = runtime_->createTensor({2, 2}, DataType::Float32, data.data());
  runtime_->flush();
  size_t before = runtime_->bufferCount();

  {
    auto result = runtime_->ops().matmul(a, b);
    runtime_->flush();
    ASSERT_EQ(runtime_->bufferCount(), before + 1);
  }
  ASSERT_EQ(runtime_->bufferCount(), before);
}

TEST_F(VulkanBackendTest, TemporaryTensors_Transpose) {
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  auto a = runtime_->createTensor({2, 3}, DataType::Float32, data.data());
  runtime_->flush();
  size_t before = runtime_->bufferCount();

  {
    auto result = runtime_->ops().transpose(a);
    runtime_->flush();
    ASSERT_EQ(runtime_->bufferCount(), before + 1);
  }
  ASSERT_EQ(runtime_->bufferCount(), before);
}

// ============================================================================
// Pooling Operation Tests
// ============================================================================

class PoolingTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }

  // CPU reference for max_pool2d: input [N,C,H_in,W_in]
  std::vector<float> maxPool2dRef(const std::vector<float> &input,
                                  uint32_t N,
                                  uint32_t C,
                                  uint32_t H_in,
                                  uint32_t W_in,
                                  uint32_t kH,
                                  uint32_t kW,
                                  uint32_t sH,
                                  uint32_t sW,
                                  uint32_t pH,
                                  uint32_t pW) {
    uint32_t H_out = (H_in + 2 * pH - kH) / sH + 1;
    uint32_t W_out = (W_in + 2 * pW - kW) / sW + 1;
    std::vector<float> output(N * C * H_out * W_out);

    for (uint32_t n = 0; n < N; n++) {
      for (uint32_t c = 0; c < C; c++) {
        for (uint32_t ho = 0; ho < H_out; ho++) {
          for (uint32_t wo = 0; wo < W_out; wo++) {
            float maxVal = -std::numeric_limits<float>::infinity();
            for (uint32_t kh = 0; kh < kH; kh++) {
              for (uint32_t kw = 0; kw < kW; kw++) {
                int hi = static_cast<int>(ho * sH + kh) - static_cast<int>(pH);
                int wi = static_cast<int>(wo * sW + kw) - static_cast<int>(pW);
                if (hi >= 0 && hi < static_cast<int>(H_in) && wi >= 0 &&
                    wi < static_cast<int>(W_in)) {
                  float val = input[n * C * H_in * W_in + c * H_in * W_in +
                                    hi * W_in + wi];
                  maxVal = std::max(maxVal, val);
                }
              }
            }
            output[n * C * H_out * W_out + c * H_out * W_out + ho * W_out +
                   wo] = maxVal;
          }
        }
      }
    }
    return output;
  }

  // CPU reference for avg_pool2d: input [N,C,H_in,W_in]
  std::vector<float> avgPool2dRef(const std::vector<float> &input,
                                  uint32_t N,
                                  uint32_t C,
                                  uint32_t H_in,
                                  uint32_t W_in,
                                  uint32_t kH,
                                  uint32_t kW,
                                  uint32_t sH,
                                  uint32_t sW,
                                  uint32_t pH,
                                  uint32_t pW) {
    uint32_t H_out = (H_in + 2 * pH - kH) / sH + 1;
    uint32_t W_out = (W_in + 2 * pW - kW) / sW + 1;
    std::vector<float> output(N * C * H_out * W_out);

    for (uint32_t n = 0; n < N; n++) {
      for (uint32_t c = 0; c < C; c++) {
        for (uint32_t ho = 0; ho < H_out; ho++) {
          for (uint32_t wo = 0; wo < W_out; wo++) {
            float sum = 0.0f;
            uint32_t count = 0;
            for (uint32_t kh = 0; kh < kH; kh++) {
              for (uint32_t kw = 0; kw < kW; kw++) {
                int hi = static_cast<int>(ho * sH + kh) - static_cast<int>(pH);
                int wi = static_cast<int>(wo * sW + kw) - static_cast<int>(pW);
                if (hi >= 0 && hi < static_cast<int>(H_in) && wi >= 0 &&
                    wi < static_cast<int>(W_in)) {
                  sum += input[n * C * H_in * W_in + c * H_in * W_in +
                               hi * W_in + wi];
                  count++;
                }
              }
            }
            output[n * C * H_out * W_out + c * H_out * W_out + ho * W_out +
                   wo] = count > 0 ? sum / count : 0.0f;
          }
        }
      }
    }
    return output;
  }
};

TEST_F(PoolingTest, MaxPool2D_Basic) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "maxpool/basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(PoolingTest, MaxPool2D_WithPadding) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "maxpool/padding")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(PoolingTest, MaxPool2D_MultiChannel) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "maxpool/multichannel")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(PoolingTest, AvgPool2D_Basic) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "avgpool/basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(PoolingTest, AvgPool2D_WithPadding) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "avgpool/padding")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(PoolingTest, AvgPool2D_MultiChannel) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "avgpool/multichannel")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(PoolingTest, AdaptiveAvgPool2D_Basic) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "avgpool/adaptive_basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(PoolingTest, AdaptiveAvgPool2D_GlobalPool) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "avgpool/adaptive_global")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// Layer Normalization Tests
// ============================================================================

class LayerNormTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }

  // CPU reference for layer norm
  std::vector<float> layerNormRef(const std::vector<float> &input,
                                  size_t outerSize,
                                  size_t normSize,
                                  const std::vector<float> *weight,
                                  const std::vector<float> *bias,
                                  float eps) {
    std::vector<float> result(input.size());
    for (size_t o = 0; o < outerSize; ++o) {
      size_t base = o * normSize;

      double sum = 0.0;
      for (size_t i = 0; i < normSize; ++i)
        sum += input[base + i];
      float mean = static_cast<float>(sum / normSize);

      double varSum = 0.0;
      for (size_t i = 0; i < normSize; ++i) {
        double diff = input[base + i] - mean;
        varSum += diff * diff;
      }
      float invStd =
          1.0f / std::sqrt(static_cast<float>(varSum / normSize) + eps);

      for (size_t i = 0; i < normSize; ++i) {
        float normalized = (input[base + i] - mean) * invStd;
        if (weight)
          normalized *= (*weight)[i];
        if (bias)
          normalized += (*bias)[i];
        result[base + i] = normalized;
      }
    }
    return result;
  }
};

TEST_F(LayerNormTest, Basic_NoWeightBias) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "layernorm/basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(LayerNormTest, WithWeightAndBias) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "layernorm/weightbias")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(LayerNormTest, HigherDimensional) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "layernorm/higherdim")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// Batch Normalization Tests
// ============================================================================

class BatchNormTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }

  // CPU reference for batch norm (inference mode)
  std::vector<float> batchNormRef(const std::vector<float> &input,
                                  const std::vector<float> &runningMean,
                                  const std::vector<float> &runningVar,
                                  const std::vector<float> *weight,
                                  const std::vector<float> *bias,
                                  uint32_t N,
                                  uint32_t C,
                                  size_t spatialSize,
                                  float eps) {
    std::vector<float> result(input.size());
    for (uint32_t n = 0; n < N; ++n) {
      for (uint32_t c = 0; c < C; ++c) {
        float invStd = 1.0f / std::sqrt(runningVar[c] + eps);
        float scale = weight ? (*weight)[c] * invStd : invStd;
        float shift = bias ? (*bias)[c] - runningMean[c] * scale
                           : -runningMean[c] * scale;
        size_t base = (n * C + c) * spatialSize;
        for (size_t s = 0; s < spatialSize; ++s) {
          result[base + s] = input[base + s] * scale + shift;
        }
      }
    }
    return result;
  }
};

TEST_F(BatchNormTest, Basic_NoWeightBias) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "batchnorm/basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(BatchNormTest, WithWeightAndBias) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "batchnorm/weightbias")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(BatchNormTest, SingleSpatial) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "batchnorm/singlespatial")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// Embedding Operation Tests
// ============================================================================

class EmbeddingTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(EmbeddingTest, Basic) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "embedding/basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(EmbeddingTest, LargerTable) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "embedding/larger")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(EmbeddingTest, RepeatedIndices) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "embedding/repeated")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// Pad Operation Tests
// ============================================================================

class PadTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(PadTest, Pad1D_Basic) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "pad/1d_basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(PadTest, Pad2D_Basic) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "pad/2d_basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(PadTest, Pad2D_MultipleDims) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "pad/2d_multidims")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(PadTest, Pad4D_Image) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "pad/4d_image")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(PadTest, PadWithFillValue) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "pad/fillvalue")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// Transpose Variant Tests
// ============================================================================

// Registry-driven: verifies the "transpose/variants_square" case.
TEST_F(MatrixOpsTest, TransposeVariants_Square) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "transpose/variants_square")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// Registry-driven: verifies the "transpose/variants_rectangular" case.
TEST_F(MatrixOpsTest, TransposeVariants_Rectangular) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "transpose/variants_rectangular")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// Registry-driven: verifies the "transpose/dtypes_int8" case. The quantized
// weight upload transposes Int8, which the float32 variant sweep never covered.
TEST_F(MatrixOpsTest, Transpose_Int8_AutoVariant) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "transpose/dtypes_int8")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// Conv1D Variant Tests
// ============================================================================

TEST_F(ConvolutionTest, Conv1DVariants_Basic) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "conv1d/variants_basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(ConvolutionTest, Conv1DVariants_WithPadding) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "conv1d/variants_padding")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// Conv2D Variant Tests
// ============================================================================

TEST_F(ConvolutionTest, Conv2DVariants_Basic) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "conv2d/variants_basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(ConvolutionTest, Conv2DVariants_WithPadding) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "conv2d/variants_padding")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// MaxPool2D Variant Tests
// ============================================================================

TEST_F(PoolingTest, MaxPool2DVariants_Basic) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "maxpool/variants_basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// AvgPool2D Variant Tests
// ============================================================================

TEST_F(PoolingTest, AvgPool2DVariants_Basic) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "avgpool/variants_basic")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// ============================================================================
// ReduceDim Variant Tests
// ============================================================================

TEST_F(VulkanBackendTest, ReduceDimVariants_Dim0) {
  const DataType dtype = DataType::Float32;
  const uint32_t M = 16, N = 8;

  auto data = generateTestData<float>(M * N, 42);

  // CPU reference: sum along dim 0 → shape [N]
  std::vector<float> expected(N, 0.0f);
  for (uint32_t i = 0; i < M; ++i)
    for (uint32_t j = 0; j < N; ++j)
      expected[j] += data[i * N + j];

  for (int vi = 0; vi < 2; ++vi) { // Only generic variants (Naive, Shared)
    SCOPED_TRACE(std::string("Variant: ") + getReduceDimVariantName(vi));
    auto buf = runtime_->createTensor({M, N}, dtype, data.data());
    auto bufOut = runtime_->ops().reduce(ReduceSum, buf, 0, vi);

    std::vector<float> output(N);
    runtime_->copyFromTensor(bufOut, output.data(), N * sizeof(float));

    for (uint32_t j = 0; j < N; ++j) {
      ASSERT_NEAR(output[j], expected[j], std::abs(expected[j]) * 1e-4f + 1e-5f)
          << "Mismatch at index " << j;
    }
  }
}

TEST_F(VulkanBackendTest, ReduceDimVariants_Dim1) {
  const DataType dtype = DataType::Float32;
  const uint32_t M = 8, N = 16;

  auto data = generateTestData<float>(M * N, 42);

  // CPU reference: sum along dim 1 → shape [M]
  std::vector<float> expected(M, 0.0f);
  for (uint32_t i = 0; i < M; ++i)
    for (uint32_t j = 0; j < N; ++j)
      expected[i] += data[i * N + j];

  for (int vi = 0; vi < 2; ++vi) { // Only generic variants (Naive, Shared)
    SCOPED_TRACE(std::string("Variant: ") + getReduceDimVariantName(vi));
    auto buf = runtime_->createTensor({M, N}, dtype, data.data());
    auto bufOut = runtime_->ops().reduce(ReduceSum, buf, 1, vi);

    std::vector<float> output(M);
    runtime_->copyFromTensor(bufOut, output.data(), M * sizeof(float));

    for (uint32_t i = 0; i < M; ++i) {
      ASSERT_NEAR(output[i], expected[i], std::abs(expected[i]) * 1e-4f + 1e-5f)
          << "Mismatch at index " << i;
    }
  }
}

TEST_F(VulkanBackendTest, ReduceDimVariants_Mean) {
  const DataType dtype = DataType::Float32;
  const uint32_t M = 16, N = 8;

  auto data = generateTestData<float>(M * N, 42);

  // CPU reference: mean along dim 0 → shape [N]
  std::vector<float> expected(N, 0.0f);
  for (uint32_t i = 0; i < M; ++i)
    for (uint32_t j = 0; j < N; ++j)
      expected[j] += data[i * N + j];
  for (uint32_t j = 0; j < N; ++j)
    expected[j] /= static_cast<float>(M);

  for (int vi = 0; vi < 2; ++vi) { // Only generic variants (Naive, Shared)
    SCOPED_TRACE(std::string("Variant: ") + getReduceDimVariantName(vi));
    auto buf = runtime_->createTensor({M, N}, dtype, data.data());
    auto bufOut = runtime_->ops().reduce(ReduceMean, buf, 0, vi);

    std::vector<float> output(N);
    runtime_->copyFromTensor(bufOut, output.data(), N * sizeof(float));

    for (uint32_t j = 0; j < N; ++j) {
      ASSERT_NEAR(output[j], expected[j], std::abs(expected[j]) * 1e-4f + 1e-5f)
          << "Mismatch at index " << j;
    }
  }
}

TEST_F(VulkanBackendTest, ReduceDimVariants_Max) {
  const DataType dtype = DataType::Float32;
  const uint32_t M = 16, N = 8;

  auto data = generateTestData<float>(M * N, 42);

  // CPU reference: max along dim 0 → shape [N]
  std::vector<float> expected(N, -std::numeric_limits<float>::max());
  for (uint32_t i = 0; i < M; ++i)
    for (uint32_t j = 0; j < N; ++j)
      expected[j] = std::max(expected[j], data[i * N + j]);

  for (int vi = 0; vi < 2; ++vi) { // Only generic variants (Naive, Shared)
    SCOPED_TRACE(std::string("Variant: ") + getReduceDimVariantName(vi));
    auto buf = runtime_->createTensor({M, N}, dtype, data.data());
    auto bufOut = runtime_->ops().reduce(ReduceMax, buf, 0, vi);

    std::vector<float> output(N);
    runtime_->copyFromTensor(bufOut, output.data(), N * sizeof(float));

    for (uint32_t j = 0; j < N; ++j) {
      ASSERT_NEAR(output[j], expected[j], std::abs(expected[j]) * 1e-5f + 1e-5f)
          << "Mismatch at index " << j;
    }
  }
}

// ============================================================================
// BinaryVecScalar with Handle Tests
// ============================================================================

class BinaryVecScalarHandleTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

// Test binary vec-scalar operations where second operand is a handle of size 1
TEST_F(BinaryVecScalarHandleTest, BinaryAdd_Handle_1D) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryAdd;

  std::vector<uint32_t> shape = {16};
  const uint32_t elements = totalElements(shape);
  const size_t bufferSize = elements * sizeof(float);

  auto dataA = generateTestData<float>(elements, 42);
  float scalarValue = 2.5f;

  auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
  auto scalarBuffer = runtime_->createTensor({1}, dtype, &scalarValue);

  // Use binaryOp with compute handle of size 1
  auto bufferOut = runtime_->ops().binaryOp(op, bufferA, scalarBuffer);

  std::vector<float> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

  for (uint32_t i = 0; i < elements; ++i) {
    float expected = dataA[i] + scalarValue;
    ASSERT_NEAR(output[i], expected, 1e-5f) << "Mismatch at index " << i;
  }
}

TEST_F(BinaryVecScalarHandleTest, BinaryMul_Handle_2D) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryMul;

  std::vector<uint32_t> shape = {4, 8};
  const uint32_t elements = totalElements(shape);
  const size_t bufferSize = elements * sizeof(float);

  auto dataA = generateTestData<float>(elements, 42);
  float scalarValue = 3.0f;

  auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
  auto scalarBuffer = runtime_->createTensor({1}, dtype, &scalarValue);

  auto bufferOut = runtime_->ops().binaryOp(op, bufferA, scalarBuffer);

  std::vector<float> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

  for (uint32_t i = 0; i < elements; ++i) {
    float expected = dataA[i] * scalarValue;
    ASSERT_NEAR(output[i], expected, 1e-5f) << "Mismatch at index " << i;
  }
}

TEST_F(BinaryVecScalarHandleTest, BinarySub_Handle_3D) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinarySub;

  std::vector<uint32_t> shape = {2, 3, 4};
  const uint32_t elements = totalElements(shape);
  const size_t bufferSize = elements * sizeof(float);

  auto dataA = generateTestData<float>(elements, 42);
  float scalarValue = 1.5f;

  auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
  auto scalarBuffer = runtime_->createTensor({1}, dtype, &scalarValue);

  auto bufferOut = runtime_->ops().binaryOp(op, bufferA, scalarBuffer);

  std::vector<float> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

  for (uint32_t i = 0; i < elements; ++i) {
    float expected = dataA[i] - scalarValue;
    ASSERT_NEAR(output[i], expected, 1e-5f) << "Mismatch at index " << i;
  }
}

TEST_F(BinaryVecScalarHandleTest, BinaryDiv_Handle_4D) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryDiv;

  std::vector<uint32_t> shape = {2, 2, 3, 4};
  const uint32_t elements = totalElements(shape);
  const size_t bufferSize = elements * sizeof(float);

  auto dataA = generateTestData<float>(elements, 42);
  float scalarValue = 2.0f;

  auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
  auto scalarBuffer = runtime_->createTensor({1}, dtype, &scalarValue);

  auto bufferOut = runtime_->ops().binaryOp(op, bufferA, scalarBuffer);

  std::vector<float> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

  for (uint32_t i = 0; i < elements; ++i) {
    float expected = dataA[i] / scalarValue;
    ASSERT_NEAR(output[i], expected, 1e-5f) << "Mismatch at index " << i;
  }
}

// Test with non-aligned innermost dimensions
TEST_F(BinaryVecScalarHandleTest, BinaryMax_Handle_NonAligned) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryMax;

  // Test innermost dimensions that are not multiples of 4
  for (uint32_t innerDim : {1u, 3u, 5u, 7u, 11u, 13u}) {
    std::vector<uint32_t> shape = {3, innerDim};
    const uint32_t elements = totalElements(shape);
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Shape: " + shapeToString(shape));

    auto dataA = generateTestData<float>(elements, 42);
    float scalarValue = 5.0f;

    auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
    auto scalarBuffer = runtime_->createTensor({1}, dtype, &scalarValue);

    auto bufferOut = runtime_->ops().binaryOp(op, bufferA, scalarBuffer);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = std::max(dataA[i], scalarValue);
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for shape " << shapeToString(shape);
    }
  }
}

TEST_F(BinaryVecScalarHandleTest, BinaryMin_Handle_NonAligned) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryMin;

  // Test innermost dimensions that are not multiples of 4
  for (uint32_t innerDim : {1u, 3u, 5u, 7u, 11u, 13u}) {
    std::vector<uint32_t> shape = {4, innerDim};
    const uint32_t elements = totalElements(shape);
    const size_t bufferSize = elements * sizeof(float);

    SCOPED_TRACE("Shape: " + shapeToString(shape));

    auto dataA = generateTestData<float>(elements, 42);
    float scalarValue = 5.0f;

    auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
    auto scalarBuffer = runtime_->createTensor({1}, dtype, &scalarValue);

    auto bufferOut = runtime_->ops().binaryOp(op, bufferA, scalarBuffer);

    std::vector<float> output(elements);
    runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

    for (uint32_t i = 0; i < elements; ++i) {
      float expected = std::min(dataA[i], scalarValue);
      ASSERT_NEAR(output[i], expected, 1e-5f)
          << "Mismatch at index " << i << " for shape " << shapeToString(shape);
    }
  }
}

TEST_F(BinaryVecScalarHandleTest, BinaryPow_Handle) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryPow;

  std::vector<uint32_t> shape = {2, 8};
  const uint32_t elements = totalElements(shape);
  const size_t bufferSize = elements * sizeof(float);

  auto dataA = generateTestData<float>(elements, 42);
  // Use positive values for pow operation
  for (auto &val : dataA) {
    val = std::abs(val);
  }
  float scalarValue = 2.0f;

  auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
  auto scalarBuffer = runtime_->createTensor({1}, dtype, &scalarValue);

  auto bufferOut = runtime_->ops().binaryOp(op, bufferA, scalarBuffer);

  std::vector<float> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

  for (uint32_t i = 0; i < elements; ++i) {
    float expected = std::pow(dataA[i], scalarValue);
    ASSERT_NEAR(output[i], expected, std::abs(expected) * 1e-4f + 1e-5f)
        << "Mismatch at index " << i;
  }
}

// Test multiple operations in a sequence
TEST_F(BinaryVecScalarHandleTest, BinaryVecScalar_Handle_MultipleOps) {
  const DataType dtype = DataType::Float32;

  std::vector<uint32_t> shape = {3, 12};
  const uint32_t elements = totalElements(shape);
  const size_t bufferSize = elements * sizeof(float);

  auto dataA = generateTestData<float>(elements, 42);
  float scalar1 = 2.0f;
  float scalar2 = 3.0f;

  auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
  auto scalarBuffer1 = runtime_->createTensor({1}, dtype, &scalar1);
  auto scalarBuffer2 = runtime_->createTensor({1}, dtype, &scalar2);

  // Perform: (A * 2.0) + 3.0
  auto bufferTemp = runtime_->ops().binaryOp(BinaryMul, bufferA, scalarBuffer1);
  auto bufferOut =
      runtime_->ops().binaryOp(BinaryAdd, bufferTemp, scalarBuffer2);

  std::vector<float> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

  for (uint32_t i = 0; i < elements; ++i) {
    float expected = (dataA[i] * scalar1) + scalar2;
    ASSERT_NEAR(output[i], expected, 1e-5f) << "Mismatch at index " << i;
  }
}

// Test comparison operations with handle
TEST_F(BinaryVecScalarHandleTest, BinaryLess_Handle) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryLess;

  std::vector<uint32_t> shape = {4, 8};
  const uint32_t elements = totalElements(shape);

  auto dataA = generateTestData<float>(elements, 42);
  float scalarValue = 5.0f;

  auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
  auto scalarBuffer = runtime_->createTensor({1}, dtype, &scalarValue);

  auto bufferOut = runtime_->ops().binaryOp(op, bufferA, scalarBuffer);

  // Comparison ops produce UInt32 output
  std::vector<uint32_t> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(),
                           elements * sizeof(uint32_t));

  for (uint32_t i = 0; i < elements; ++i) {
    uint32_t expected = (dataA[i] < scalarValue) ? 1u : 0u;
    ASSERT_EQ(output[i], expected) << "Mismatch at index " << i;
  }
}

TEST_F(BinaryVecScalarHandleTest, BinaryGreater_Handle) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryGreater;

  std::vector<uint32_t> shape = {2, 3, 8};
  const uint32_t elements = totalElements(shape);

  auto dataA = generateTestData<float>(elements, 42);
  float scalarValue = 5.0f;

  auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
  auto scalarBuffer = runtime_->createTensor({1}, dtype, &scalarValue);

  auto bufferOut = runtime_->ops().binaryOp(op, bufferA, scalarBuffer);

  // Comparison ops produce UInt32 output
  std::vector<uint32_t> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(),
                           elements * sizeof(uint32_t));

  for (uint32_t i = 0; i < elements; ++i) {
    uint32_t expected = (dataA[i] > scalarValue) ? 1u : 0u;
    ASSERT_EQ(output[i], expected) << "Mismatch at index " << i;
  }
}

// Test with activation operations
TEST_F(BinaryVecScalarHandleTest, BinaryLeakyRelu_Handle) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryLeakyRelu;

  std::vector<uint32_t> shape = {4, 12};
  const uint32_t elements = totalElements(shape);
  const size_t bufferSize = elements * sizeof(float);

  auto dataA = generateTestData<float>(elements, 42);
  float alpha = 0.2f; // LeakyReLU alpha parameter

  auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
  auto alphaBuffer = runtime_->createTensor({1}, dtype, &alpha);

  auto bufferOut = runtime_->ops().binaryOp(op, bufferA, alphaBuffer);

  std::vector<float> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

  for (uint32_t i = 0; i < elements; ++i) {
    float expected = dataA[i] > 0.0f ? dataA[i] : alpha * dataA[i];
    ASSERT_NEAR(output[i], expected, 1e-5f) << "Mismatch at index " << i;
  }
}

// Test with integer types
TEST_F(BinaryVecScalarHandleTest, BinaryAdd_Handle_Int32) {
  const DataType dtype = DataType::Int32;
  const OperatorEnum op = BinaryAdd;

  std::vector<uint32_t> shape = {4, 8};
  const uint32_t elements = totalElements(shape);
  const size_t bufferSize = elements * sizeof(int32_t);

  std::vector<int32_t> dataA(elements);
  std::mt19937 gen(42);
  std::uniform_int_distribution<int32_t> dist(-100, 100);
  for (auto &val : dataA) {
    val = dist(gen);
  }
  int32_t scalarValue = 10;

  auto bufferA = runtime_->createTensor(shape, dtype, dataA.data());
  auto scalarBuffer = runtime_->createTensor({1}, dtype, &scalarValue);

  auto bufferOut = runtime_->ops().binaryOp(op, bufferA, scalarBuffer);

  std::vector<int32_t> output(elements);
  runtime_->copyFromTensor(bufferOut, output.data(), bufferSize);

  for (uint32_t i = 0; i < elements; ++i) {
    int32_t expected = dataA[i] + scalarValue;
    ASSERT_EQ(output[i], expected) << "Mismatch at index " << i;
  }
}

// Test edge case: very small tensor
TEST_F(BinaryVecScalarHandleTest, BinaryMul_Handle_SingleElement) {
  const DataType dtype = DataType::Float32;
  const OperatorEnum op = BinaryMul;

  std::vector<uint32_t> shape = {1};
  const uint32_t elements = totalElements(shape);
  const size_t bufferSize = elements * sizeof(float);

  float dataA = 4.0f;
  float scalarValue = 3.0f;

  auto bufferA = runtime_->createTensor(shape, dtype, &dataA);
  auto scalarBuffer = runtime_->createTensor({1}, dtype, &scalarValue);

  auto bufferOut = runtime_->ops().binaryOp(op, bufferA, scalarBuffer);

  float output;
  runtime_->copyFromTensor(bufferOut, &output, bufferSize);

  float expected = dataA * scalarValue;
  ASSERT_NEAR(output, expected, 1e-5f);
}

// ============================================================================
// Single-Pass Statistical Reduction Tests
// ============================================================================

// --- Variance ---

TEST_F(VulkanBackendTest, VarianceFused_Global_MatchesComposite) {
  auto data = generateTestData<float>(256, 42);
  auto buf = runtime_->createTensor({256}, DataType::Float32, data.data());

  auto varComposite = runtime_->ops().variance(buf, 0);
  auto varFused = runtime_->ops().varianceFused(buf, 0);

  float composite, fused;
  runtime_->copyFromTensor(varComposite, &composite, sizeof(float));
  runtime_->copyFromTensor(varFused, &fused, sizeof(float));

  ASSERT_NEAR(fused, composite, std::abs(composite) * 1e-4f + 1e-5f)
      << "Fused variance " << fused << " != composite " << composite;
}

TEST_F(VulkanBackendTest, VarianceFused_Global_BesselCorrection) {
  auto data = generateTestData<float>(100, 42);
  auto buf = runtime_->createTensor({100}, DataType::Float32, data.data());

  auto varComposite = runtime_->ops().variance(buf, 1);
  auto varFused = runtime_->ops().varianceFused(buf, 1);

  float composite, fused;
  runtime_->copyFromTensor(varComposite, &composite, sizeof(float));
  runtime_->copyFromTensor(varFused, &fused, sizeof(float));

  ASSERT_NEAR(fused, composite, std::abs(composite) * 1e-4f + 1e-5f)
      << "Fused variance (Bessel) " << fused << " != composite " << composite;
}

TEST_F(VulkanBackendTest, VarianceFused_Dim_MatchesComposite) {
  const uint32_t M = 16, N = 32;
  auto data = generateTestData<float>(M * N, 42);
  auto buf = runtime_->createTensor({M, N}, DataType::Float32, data.data());

  auto varComposite = runtime_->ops().variance(buf, 0, 1);
  auto varFused = runtime_->ops().varianceFused(buf, 0, 1);

  std::vector<float> compositeOut(M), fusedOut(M);
  runtime_->copyFromTensor(varComposite, compositeOut.data(),
                           M * sizeof(float));
  runtime_->copyFromTensor(varFused, fusedOut.data(), M * sizeof(float));

  for (uint32_t i = 0; i < M; ++i) {
    ASSERT_NEAR(fusedOut[i], compositeOut[i],
                std::abs(compositeOut[i]) * 1e-4f + 1e-5f)
        << "Dim variance mismatch at index " << i;
  }
}

TEST_F(VulkanBackendTest, VarianceFused_Global_KnownValues) {
  // var([1,2,3,4,5]) = 2.0 (population variance)
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
  auto buf = runtime_->createTensor({5}, DataType::Float32, data.data());
  auto result = runtime_->ops().varianceFused(buf, 0);

  float val;
  runtime_->copyFromTensor(result, &val, sizeof(float));
  ASSERT_NEAR(val, 2.0f, 1e-5f);
}

// --- RMS ---

TEST_F(VulkanBackendTest, RMS_Global_KnownValues) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "rms/known")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(VulkanBackendTest, RMS_Global_LargerArray) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "rms/larger")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(VulkanBackendTest, RMS_Dim) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "rms/dim")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// --- LogSumExp ---

TEST_F(VulkanBackendTest, LogSumExp_Global_KnownValues) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "logsumexp/known")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(VulkanBackendTest, LogSumExp_Global_LargerArray) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "logsumexp/larger")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

TEST_F(VulkanBackendTest, LogSumExp_Dim) {
  for (const auto &c : opregistry::allOpCases()) {
    if (c.name != "logsumexp/dim")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
  }
}

// --- Timing comparison tests ---

TEST_F(VulkanBackendTest, SinglePassReductions_Timing) {
  constexpr int kWarmupIters = 3;
  constexpr int kTimingIters = 10;
  const uint32_t N = 65536;

  auto data = generateTestData<float>(N, 42);

  // Print header
  std::cout << "\n=== Single-Pass vs Composite Reduction Timing ===\n";
  std::cout << "Array size: " << N << " elements, " << kTimingIters
            << " iterations\n\n";

  // --- Variance ---
  {
    // Warmup
    for (int i = 0; i < kWarmupIters; ++i) {
      auto buf = runtime_->createTensor({N}, DataType::Float32, data.data());
      auto r = runtime_->ops().variance(buf, 0);
      runtime_->flush();
    }

    // Time composite variance
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < kTimingIters; ++i) {
      auto buf = runtime_->createTensor({N}, DataType::Float32, data.data());
      auto r = runtime_->ops().variance(buf, 0);
      runtime_->flush();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double compositeMs =
        std::chrono::duration<double, std::milli>(t1 - t0).count() /
        kTimingIters;

    // Warmup fused
    for (int i = 0; i < kWarmupIters; ++i) {
      auto buf = runtime_->createTensor({N}, DataType::Float32, data.data());
      auto r = runtime_->ops().varianceFused(buf, 0);
      runtime_->flush();
    }

    // Time single-pass variance
    t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < kTimingIters; ++i) {
      auto buf = runtime_->createTensor({N}, DataType::Float32, data.data());
      auto r = runtime_->ops().varianceFused(buf, 0);
      runtime_->flush();
    }
    t1 = std::chrono::high_resolution_clock::now();
    double fusedMs =
        std::chrono::duration<double, std::milli>(t1 - t0).count() /
        kTimingIters;

    std::cout << "Variance:   composite=" << compositeMs
              << "ms  fused=" << fusedMs
              << "ms  speedup=" << compositeMs / fusedMs << "x\n";
  }

  // --- RMS (compare against composite: sqrt(mean(x*x))) ---
  {
    // Warmup composite
    for (int i = 0; i < kWarmupIters; ++i) {
      auto buf = runtime_->createTensor({N}, DataType::Float32, data.data());
      auto sq = runtime_->ops().unaryOp(UnarySquare, buf);
      auto meanSq = runtime_->ops().reduce(ReduceMean, sq);
      auto rms = runtime_->ops().unaryOp(UnarySqrt, meanSq);
      runtime_->flush();
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < kTimingIters; ++i) {
      auto buf = runtime_->createTensor({N}, DataType::Float32, data.data());
      auto sq = runtime_->ops().unaryOp(UnarySquare, buf);
      auto meanSq = runtime_->ops().reduce(ReduceMean, sq);
      auto rms = runtime_->ops().unaryOp(UnarySqrt, meanSq);
      runtime_->flush();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double compositeMs =
        std::chrono::duration<double, std::milli>(t1 - t0).count() /
        kTimingIters;

    // Warmup fused
    for (int i = 0; i < kWarmupIters; ++i) {
      auto buf = runtime_->createTensor({N}, DataType::Float32, data.data());
      auto r = runtime_->ops().rms(buf);
      runtime_->flush();
    }

    t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < kTimingIters; ++i) {
      auto buf = runtime_->createTensor({N}, DataType::Float32, data.data());
      auto r = runtime_->ops().rms(buf);
      runtime_->flush();
    }
    t1 = std::chrono::high_resolution_clock::now();
    double fusedMs =
        std::chrono::duration<double, std::milli>(t1 - t0).count() /
        kTimingIters;

    std::cout << "RMS:        composite=" << compositeMs
              << "ms  fused=" << fusedMs
              << "ms  speedup=" << compositeMs / fusedMs << "x\n";
  }

  // --- LogSumExp (compare against composite from softmax pattern) ---
  {
    // Warmup composite
    for (int i = 0; i < kWarmupIters; ++i) {
      auto buf = runtime_->createTensor({N}, DataType::Float32, data.data());
      auto maxV = runtime_->ops().reduce(ReduceMax, buf);
      auto shifted = runtime_->ops().binaryOp(BinarySub, buf, maxV);
      auto exps = runtime_->ops().unaryOp(UnaryExp, shifted);
      auto sumE = runtime_->ops().reduce(ReduceSum, exps);
      auto logS = runtime_->ops().unaryOp(UnaryLog, sumE);
      auto lse = runtime_->ops().binaryOp(BinaryAdd, maxV, logS);
      runtime_->flush();
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < kTimingIters; ++i) {
      auto buf = runtime_->createTensor({N}, DataType::Float32, data.data());
      auto maxV = runtime_->ops().reduce(ReduceMax, buf);
      auto shifted = runtime_->ops().binaryOp(BinarySub, buf, maxV);
      auto exps = runtime_->ops().unaryOp(UnaryExp, shifted);
      auto sumE = runtime_->ops().reduce(ReduceSum, exps);
      auto logS = runtime_->ops().unaryOp(UnaryLog, sumE);
      auto lse = runtime_->ops().binaryOp(BinaryAdd, maxV, logS);
      runtime_->flush();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double compositeMs =
        std::chrono::duration<double, std::milli>(t1 - t0).count() /
        kTimingIters;

    // Warmup fused
    for (int i = 0; i < kWarmupIters; ++i) {
      auto buf = runtime_->createTensor({N}, DataType::Float32, data.data());
      auto r = runtime_->ops().logSumExp(buf);
      runtime_->flush();
    }

    t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < kTimingIters; ++i) {
      auto buf = runtime_->createTensor({N}, DataType::Float32, data.data());
      auto r = runtime_->ops().logSumExp(buf);
      runtime_->flush();
    }
    t1 = std::chrono::high_resolution_clock::now();
    double fusedMs =
        std::chrono::duration<double, std::milli>(t1 - t0).count() /
        kTimingIters;

    std::cout << "LogSumExp:  composite=" << compositeMs
              << "ms  fused=" << fusedMs
              << "ms  speedup=" << compositeMs / fusedMs << "x\n";
  }

  std::cout << std::endl;
}

// ===========================================================================
// Fused Softmax / LogSoftmax Tests
// ===========================================================================

// Registry-driven family drivers. Every softmax shape in the registry is
// checked against a host reference here — including the ones that sit on the
// native CUDA kernel's warp/block, register/streaming, and ragged-tail
// boundaries — so adding a shape to the registry extends the sweep without
// touching this file.
TEST_F(RuntimeOperatorTest, SoftmaxFused_MatchesReference) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "softmax")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0) << "no softmax cases found in registry";
}

TEST_F(RuntimeOperatorTest, LogSoftmaxFused_MatchesReference) {
  int ran = 0;
  for (const auto &c : opregistry::allOpCases()) {
    if (c.family != "logsoftmax")
      continue;
    SCOPED_TRACE(c.name);
    Tensor out = c.run(*runtime_, -1);
    opregistry::VerifyResult vr = c.verify(*runtime_, out);
    EXPECT_TRUE(vr.ok) << c.name << ": " << vr.detail;
    ++ran;
  }
  EXPECT_GT(ran, 0) << "no logsoftmax cases found in registry";
}

// ===========================================================================
// Timing: Fused vs Composite Softmax + RMSNorm
// ===========================================================================

TEST_F(RuntimeOperatorTest, FusedSoftmax_Timing) {
  const uint32_t M = 128, N = 512;
  std::vector<float> data(M * N);
  for (size_t i = 0; i < data.size(); ++i)
    data[i] = static_cast<float>(i % 100) * 0.01f;

  const int kWarmupIters = 5;
  const int kTimingIters = 20;

  std::cout << "\n=== Fused Softmax/LogSoftmax Timing ===\n";
  std::cout << "Shape: [" << M << ", " << N << "], reduce dim=1\n\n";

  // --- Softmax ---
  {
    // Warmup composite
    for (int i = 0; i < kWarmupIters; ++i) {
      auto buf = runtime_->createTensor({M, N}, DataType::Float32, data.data());
      auto r = runtime_->ops().softmax(buf, 1);
      runtime_->flush();
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < kTimingIters; ++i) {
      auto buf = runtime_->createTensor({M, N}, DataType::Float32, data.data());
      auto r = runtime_->ops().softmax(buf, 1);
      runtime_->flush();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double compositeMs =
        std::chrono::duration<double, std::milli>(t1 - t0).count() /
        kTimingIters;

    // Warmup fused
    for (int i = 0; i < kWarmupIters; ++i) {
      auto buf = runtime_->createTensor({M, N}, DataType::Float32, data.data());
      auto r = runtime_->ops().softmaxFused(buf, 1);
      runtime_->flush();
    }

    t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < kTimingIters; ++i) {
      auto buf = runtime_->createTensor({M, N}, DataType::Float32, data.data());
      auto r = runtime_->ops().softmaxFused(buf, 1);
      runtime_->flush();
    }
    t1 = std::chrono::high_resolution_clock::now();
    double fusedMs =
        std::chrono::duration<double, std::milli>(t1 - t0).count() /
        kTimingIters;

    std::cout << "Softmax:     composite=" << compositeMs
              << "ms  fused=" << fusedMs
              << "ms  speedup=" << compositeMs / fusedMs << "x\n";
  }

  // --- LogSoftmax ---
  {
    for (int i = 0; i < kWarmupIters; ++i) {
      auto buf = runtime_->createTensor({M, N}, DataType::Float32, data.data());
      auto r = runtime_->ops().logSoftmax(buf, 1);
      runtime_->flush();
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < kTimingIters; ++i) {
      auto buf = runtime_->createTensor({M, N}, DataType::Float32, data.data());
      auto r = runtime_->ops().logSoftmax(buf, 1);
      runtime_->flush();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double compositeMs =
        std::chrono::duration<double, std::milli>(t1 - t0).count() /
        kTimingIters;

    for (int i = 0; i < kWarmupIters; ++i) {
      auto buf = runtime_->createTensor({M, N}, DataType::Float32, data.data());
      auto r = runtime_->ops().logSoftmaxFused(buf, 1);
      runtime_->flush();
    }

    t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < kTimingIters; ++i) {
      auto buf = runtime_->createTensor({M, N}, DataType::Float32, data.data());
      auto r = runtime_->ops().logSoftmaxFused(buf, 1);
      runtime_->flush();
    }
    t1 = std::chrono::high_resolution_clock::now();
    double fusedMs =
        std::chrono::duration<double, std::milli>(t1 - t0).count() /
        kTimingIters;

    std::cout << "LogSoftmax:  composite=" << compositeMs
              << "ms  fused=" << fusedMs
              << "ms  speedup=" << compositeMs / fusedMs << "x\n";
  }

  // --- RMSNorm: fused (existing) vs composite ---
  {
    const uint32_t dim = 512;
    std::vector<float> xData(dim), wData(dim);
    for (uint32_t i = 0; i < dim; ++i) {
      xData[i] = static_cast<float>(i) * 0.01f - 2.5f;
      wData[i] = 1.0f;
    }

    // Warmup fused RMSNorm
    for (int i = 0; i < kWarmupIters; ++i) {
      auto x = runtime_->createTensor({dim}, DataType::Float32, xData.data());
      auto w = runtime_->createTensor({dim}, DataType::Float32, wData.data());
      auto r = runtime_->ops().rmsNorm(x, w, 1e-5f);
      runtime_->flush();
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < kTimingIters; ++i) {
      auto x = runtime_->createTensor({dim}, DataType::Float32, xData.data());
      auto w = runtime_->createTensor({dim}, DataType::Float32, wData.data());
      auto r = runtime_->ops().rmsNorm(x, w, 1e-5f);
      runtime_->flush();
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double fusedMs =
        std::chrono::duration<double, std::milli>(t1 - t0).count() /
        kTimingIters;

    // Composite RMSNorm: rms(x) → divide → multiply weight
    for (int i = 0; i < kWarmupIters; ++i) {
      auto x = runtime_->createTensor({dim}, DataType::Float32, xData.data());
      auto w = runtime_->createTensor({dim}, DataType::Float32, wData.data());
      auto rmsVal = runtime_->ops().rms(x);
      auto rmsScalar =
          runtime_->ops().binaryOp(OperatorEnum::BinaryAdd, rmsVal, 1e-5f);
      auto invRms =
          runtime_->ops().unaryOp(OperatorEnum::UnaryReciprocal, rmsScalar);
      auto normalized =
          runtime_->ops().binaryOp(OperatorEnum::BinaryMul, x, invRms);
      auto result =
          runtime_->ops().binaryOp(OperatorEnum::BinaryMul, normalized, w);
      runtime_->flush();
    }

    t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < kTimingIters; ++i) {
      auto x = runtime_->createTensor({dim}, DataType::Float32, xData.data());
      auto w = runtime_->createTensor({dim}, DataType::Float32, wData.data());
      auto rmsVal = runtime_->ops().rms(x);
      auto rmsScalar =
          runtime_->ops().binaryOp(OperatorEnum::BinaryAdd, rmsVal, 1e-5f);
      auto invRms =
          runtime_->ops().unaryOp(OperatorEnum::UnaryReciprocal, rmsScalar);
      auto normalized =
          runtime_->ops().binaryOp(OperatorEnum::BinaryMul, x, invRms);
      auto result =
          runtime_->ops().binaryOp(OperatorEnum::BinaryMul, normalized, w);
      runtime_->flush();
    }
    t1 = std::chrono::high_resolution_clock::now();
    double compositeMs =
        std::chrono::duration<double, std::milli>(t1 - t0).count() /
        kTimingIters;

    std::cout << "RMSNorm:     composite=" << compositeMs
              << "ms  fused=" << fusedMs
              << "ms  speedup=" << compositeMs / fusedMs << "x\n";
  }

  std::cout << std::endl;
}

// ============================================================================
// Mapped Tensor Tests
// ============================================================================

class MappedTensorTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(MappedTensorTest, CreateAndRead) {
  // Create mapped tensor with initial data
  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  auto buf = runtime_->createTensorMapped({4}, DataType::Float32, data.data());

  // Read back — should match
  std::vector<float> output(4);
  runtime_->copyFromTensor(buf, output.data(), 4 * sizeof(float));
  for (int i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(output[i], data[i]) << "Mismatch at " << i;
  }
}

TEST_F(MappedTensorTest, UpdateViaCopy) {
  // Create mapped tensor
  std::vector<uint32_t> init = {0, 0};
  auto buf = runtime_->createTensorMapped({2}, DataType::UInt32, init.data());

  // Update via copyToTensor (should be direct memcpy, no staging)
  uint32_t newVals[2] = {42, 99};
  runtime_->copyToTensor(buf, newVals, sizeof(newVals));

  // Read back
  uint32_t output[2] = {0, 0};
  runtime_->copyFromTensor(buf, output, sizeof(output));
  EXPECT_EQ(output[0], 42u);
  EXPECT_EQ(output[1], 99u);
}

TEST_F(MappedTensorTest, GpuCanRead) {
  // Create a mapped tensor and verify the GPU can read from it
  // by using it in a binary op
  std::vector<float> dataA = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> dataB = {10.0f, 20.0f, 30.0f, 40.0f};

  auto bufA =
      runtime_->createTensorMapped({4}, DataType::Float32, dataA.data());
  auto bufB = runtime_->createTensor({4}, DataType::Float32, dataB.data());

  auto result = runtime_->ops().binaryOp(OperatorEnum::BinaryAdd, bufA, bufB);
  runtime_->flush();

  std::vector<float> output(4);
  runtime_->copyFromTensor(result, output.data(), 4 * sizeof(float));
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(output[i], dataA[i] + dataB[i], 1e-5f);
  }
}

TEST_F(MappedTensorTest, UpdateThenGpuRead) {
  // Create mapped tensor, update it via CPU memcpy, then have GPU read it
  std::vector<float> init = {0.0f, 0.0f, 0.0f, 0.0f};
  auto mapped =
      runtime_->createTensorMapped({4}, DataType::Float32, init.data());
  auto ones = runtime_->createTensor({4}, DataType::Float32);
  {
    std::vector<float> onesData = {1.0f, 1.0f, 1.0f, 1.0f};
    runtime_->copyToTensor(ones, onesData.data(), 4 * sizeof(float));
    runtime_->flush();
  }

  // CPU-side update of mapped buffer
  std::vector<float> newData = {5.0f, 6.0f, 7.0f, 8.0f};
  runtime_->copyToTensor(mapped, newData.data(), 4 * sizeof(float));

  // GPU add: mapped + ones
  auto result = runtime_->ops().binaryOp(OperatorEnum::BinaryAdd, mapped, ones);
  runtime_->flush();

  std::vector<float> output(4);
  runtime_->copyFromTensor(result, output.data(), 4 * sizeof(float));
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(output[i], newData[i] + 1.0f, 1e-5f);
  }
}

// ============================================================================
// CacheWrite Tests
// ============================================================================

class CacheWriteTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(CacheWriteTest, WriteSingleRow) {
  const uint32_t maxSeq = 8, dim = 4;

  // Cache: [maxSeq, dim] initialized to zero
  std::vector<float> cacheData(maxSeq * dim, 0.0f);
  auto cache = runtime_->createTensor({maxSeq, dim}, DataType::Float32,
                                      cacheData.data());

  // New data to write at position 3
  std::vector<float> newRow = {1.0f, 2.0f, 3.0f, 4.0f};
  auto newData =
      runtime_->createTensor({dim}, DataType::Float32, newRow.data());

  // Runtime params: {pos=3, seqLen=4}
  uint32_t params[2] = {3, 4};
  auto runtimeParams = runtime_->createTensor({2}, DataType::UInt32, params);

  runtime_->ops().cacheWrite(cache, newData, runtimeParams);
  runtime_->flush();

  // Read back the cache
  std::vector<float> output(maxSeq * dim, -1.0f);
  runtime_->copyFromTensor(cache, output.data(), maxSeq * dim * sizeof(float));

  // Row 3 should be our data, others should be 0
  for (uint32_t row = 0; row < maxSeq; ++row) {
    for (uint32_t col = 0; col < dim; ++col) {
      float expected = (row == 3) ? newRow[col] : 0.0f;
      EXPECT_NEAR(output[row * dim + col], expected, 1e-5f)
          << "Mismatch at [" << row << ", " << col << "]";
    }
  }
}

TEST_F(CacheWriteTest, WriteMultipleRows) {
  const uint32_t maxSeq = 8, dim = 4;

  std::vector<float> cacheData(maxSeq * dim, 0.0f);
  auto cache = runtime_->createTensor({maxSeq, dim}, DataType::Float32,
                                      cacheData.data());

  // Write rows 0, 1, 2
  for (uint32_t pos = 0; pos < 3; ++pos) {
    std::vector<float> row(dim);
    for (uint32_t d = 0; d < dim; ++d)
      row[d] = static_cast<float>(pos * dim + d + 1);
    auto newData = runtime_->createTensor({dim}, DataType::Float32, row.data());

    uint32_t params[2] = {pos, pos + 1};
    auto runtimeParams = runtime_->createTensor({2}, DataType::UInt32, params);

    runtime_->ops().cacheWrite(cache, newData, runtimeParams);
    runtime_->flush();
  }

  std::vector<float> output(maxSeq * dim, -1.0f);
  runtime_->copyFromTensor(cache, output.data(), maxSeq * dim * sizeof(float));

  // Rows 0-2 should have our data
  for (uint32_t pos = 0; pos < 3; ++pos) {
    for (uint32_t d = 0; d < dim; ++d) {
      float expected = static_cast<float>(pos * dim + d + 1);
      EXPECT_NEAR(output[pos * dim + d], expected, 1e-5f)
          << "Mismatch at [" << pos << ", " << d << "]";
    }
  }
  // Row 3+ should still be zero
  for (uint32_t pos = 3; pos < maxSeq; ++pos) {
    for (uint32_t d = 0; d < dim; ++d) {
      EXPECT_FLOAT_EQ(output[pos * dim + d], 0.0f);
    }
  }
}

// ============================================================================
// Attention Tests
// ============================================================================

class AttentionTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }

  // CPU reference: single-head scaled dot-product attention
  // q: [dim], kCache: [seqLen, dim], vCache: [seqLen, dim]
  std::vector<float> cpuAttention(const std::vector<float> &q,
                                  const std::vector<float> &kCache,
                                  const std::vector<float> &vCache,
                                  uint32_t seqLen,
                                  uint32_t headDim,
                                  uint32_t nHeads,
                                  uint32_t nKvHeads) {
    uint32_t dim = nHeads * headDim;
    uint32_t kvDim = nKvHeads * headDim;
    uint32_t nRep = nHeads / nKvHeads;
    float scale = 1.0f / std::sqrt(static_cast<float>(headDim));

    std::vector<float> output(dim, 0.0f);

    for (uint32_t h = 0; h < nHeads; ++h) {
      uint32_t kvH = h / nRep; // GQA mapping

      // Compute scores: q[h] dot k[t] for each cached position t
      std::vector<float> scores(seqLen);
      for (uint32_t t = 0; t < seqLen; ++t) {
        float dot = 0.0f;
        for (uint32_t d = 0; d < headDim; ++d) {
          dot += q[h * headDim + d] * kCache[t * kvDim + kvH * headDim + d];
        }
        scores[t] = dot * scale;
      }

      // Softmax
      float maxScore = *std::max_element(scores.begin(), scores.end());
      float sumExp = 0.0f;
      for (auto &s : scores) {
        s = std::exp(s - maxScore);
        sumExp += s;
      }
      for (auto &s : scores)
        s /= sumExp;

      // Weighted sum of values
      for (uint32_t d = 0; d < headDim; ++d) {
        float val = 0.0f;
        for (uint32_t t = 0; t < seqLen; ++t) {
          val += scores[t] * vCache[t * kvDim + kvH * headDim + d];
        }
        output[h * headDim + d] = val;
      }
    }
    return output;
  }
};

TEST_F(AttentionTest, SingleHeadBasic) {
  const uint32_t nHeads = 1, nKvHeads = 1, headDim = 4;
  const uint32_t dim = nHeads * headDim;
  const uint32_t seqLen = 3;
  const uint32_t maxSeq = 8;

  // Q: single query vector
  auto qData = generateTestData<float>(dim, 42);
  auto q = runtime_->createTensor({dim}, DataType::Float32, qData.data());

  // KV caches: [maxSeq, dim] — fill first seqLen rows
  auto kData = generateTestData<float>(maxSeq * dim, 100);
  auto vData = generateTestData<float>(maxSeq * dim, 200);
  auto kCache =
      runtime_->createTensor({maxSeq, dim}, DataType::Float32, kData.data());
  auto vCache =
      runtime_->createTensor({maxSeq, dim}, DataType::Float32, vData.data());

  // runtimeParams: {pos=seqLen-1, seqLen}
  uint32_t params[2] = {seqLen - 1, seqLen};
  auto runtimeParams = runtime_->createTensor({2}, DataType::UInt32, params);

  auto result = runtime_->ops().attention(q, kCache, vCache, runtimeParams,
                                          nHeads, nKvHeads, headDim);
  runtime_->flush();

  std::vector<float> output(dim);
  runtime_->copyFromTensor(result, output.data(), dim * sizeof(float));

  auto expected =
      cpuAttention(qData, kData, vData, seqLen, headDim, nHeads, nKvHeads);

  for (uint32_t i = 0; i < dim; ++i) {
    EXPECT_NEAR(output[i], expected[i], 1e-3f) << "Mismatch at index " << i;
  }
}

// Split-K decode attention against the CPU reference at the Qwen3.5 geometry
// (16 query / 4 KV heads, head_dim 256), with a fp32 and a fp16 cache, from a
// single position (most chunks empty) past 2048 positions, where each chunk
// spans several 256-key scoring tiles.
TEST_F(AttentionTest, SplitK_MatchesCPU) {
  const uint32_t nHeads = 16, nKvHeads = 4, headDim = 256, maxSeq = 6000;
  const uint32_t dim = nHeads * headDim, kvDim = nKvHeads * headDim;
  auto qData = generateTestData<float>(dim, 7);
  auto kData = generateTestData<float>(maxSeq * kvDim, 8);
  auto vData = generateTestData<float>(maxSeq * kvDim, 9);
  // Round the cache through fp16 so both dtypes share one reference.
  auto toHalf = [](float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = bits >> 31;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xff) - 127 + 15;
    if (exp <= 0) return static_cast<uint16_t>(sign << 15);
    return static_cast<uint16_t>((sign << 15) | (exp << 10) | ((bits >> 13) & 0x3ff));
  };
  auto toFloat = [](uint16_t h) {
    const uint32_t sign = h >> 15, exp = (h >> 10) & 0x1f, mant = h & 0x3ff;
    if (exp == 0) return 0.0f;
    const uint32_t bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  };
  std::vector<uint16_t> kHalf(kData.size()), vHalf(vData.size());
  for (size_t i = 0; i < kData.size(); ++i) {
    kHalf[i] = toHalf(kData[i]);
    kData[i] = toFloat(kHalf[i]);
    vHalf[i] = toHalf(vData[i]);
    vData[i] = toFloat(vHalf[i]);
  }
  auto q = runtime_->createTensor({dim}, DataType::Float32, qData.data());
  auto k32 = runtime_->createTensor({maxSeq, kvDim}, DataType::Float32, kData.data());
  auto v32 = runtime_->createTensor({maxSeq, kvDim}, DataType::Float32, vData.data());
  auto k16 = runtime_->createTensor({maxSeq, kvDim}, DataType::Float16, kHalf.data());
  auto v16 = runtime_->createTensor({maxSeq, kvDim}, DataType::Float16, vHalf.data());

  for (uint32_t seqLen : {1u, 7u, 513u, 2048u, 2049u, 6000u}) {
    uint32_t params[2] = {seqLen - 1, seqLen};
    auto rp = runtime_->createTensor({2}, DataType::UInt32, params);
    auto expected =
        cpuAttention(qData, kData, vData, seqLen, headDim, nHeads, nKvHeads);
    for (int half = 0; half < 2; ++half) {
      auto out = runtime_->ops().attentionSplitK(q, half ? k16 : k32,
                                                 half ? v16 : v32, rp, nHeads,
                                                 nKvHeads, headDim);
      runtime_->flush();
      std::vector<float> got(dim);
      runtime_->copyFromTensor(out, got.data(), dim * sizeof(float));
      for (uint32_t i = 0; i < dim; ++i) {
        ASSERT_NEAR(got[i], expected[i], 2e-3f)
            << "seqLen=" << seqLen << " half=" << half << " i=" << i;
      }
    }
  }
}

// Split-K decode attention across head groupings: no GQA (one head per
// workgroup), a group of 3, groups of 8 (two workgroups of 4 per KV head),
// and head sizes below the workgroup width. Float32 cache.
TEST_F(AttentionTest, SplitK_GqaGeometries_MatchCPU) {
  struct Geo {
    uint32_t nHeads, nKvHeads, headDim;
  };
  for (const Geo g :
       {Geo{8, 8, 64}, Geo{24, 8, 128}, Geo{32, 4, 128}, Geo{16, 2, 64}}) {
    const uint32_t maxSeq = 3000;
    const uint32_t dim = g.nHeads * g.headDim, kvDim = g.nKvHeads * g.headDim;
    auto qData = generateTestData<float>(dim, 21);
    auto kData = generateTestData<float>(maxSeq * kvDim, 22);
    auto vData = generateTestData<float>(maxSeq * kvDim, 23);
    auto q = runtime_->createTensor({dim}, DataType::Float32, qData.data());
    auto k = runtime_->createTensor({maxSeq, kvDim}, DataType::Float32,
                                    kData.data());
    auto v = runtime_->createTensor({maxSeq, kvDim}, DataType::Float32,
                                    vData.data());
    for (uint32_t seqLen : {1u, 300u, 3000u}) {
      uint32_t params[2] = {seqLen - 1, seqLen};
      auto rp = runtime_->createTensor({2}, DataType::UInt32, params);
      auto expected = cpuAttention(qData, kData, vData, seqLen, g.headDim,
                                   g.nHeads, g.nKvHeads);
      auto out = runtime_->ops().attentionSplitK(q, k, v, rp, g.nHeads,
                                                 g.nKvHeads, g.headDim);
      runtime_->flush();
      std::vector<float> got(dim);
      runtime_->copyFromTensor(out, got.data(), dim * sizeof(float));
      for (uint32_t i = 0; i < dim; ++i) {
        ASSERT_NEAR(got[i], expected[i], 2e-3f)
            << "heads=" << g.nHeads << "/" << g.nKvHeads << " hd=" << g.headDim
            << " seqLen=" << seqLen << " i=" << i;
      }
    }
  }
}

// Batched (prefill) attention over a pre-filled cache at positions past 2048,
// where the scalar kernel scores the keys in several 2048-key tiles. Identity
// RoPE tables (cos 1, sin 0) keep Q as given so cpuAttention is the reference.
// The fp32 cache runs the scalar kernel on every backend; the fp16 one the
// tensor-core flash kernel where available.
TEST_F(AttentionTest, BatchedReadCache_LongContext_MatchesCPU) {
  const uint32_t nHeads = 16, nKvHeads = 4, headDim = 256, maxSeq = 5000;
  const uint32_t dim = nHeads * headDim, kvDim = nKvHeads * headDim;
  const uint32_t halfDim = headDim / 2;
  const std::vector<uint32_t> positions = {0u, 2047u, 2048u, 4999u};
  const uint32_t N = static_cast<uint32_t>(positions.size());
  auto qData = generateTestData<float>(N * dim, 17);
  auto kData = generateTestData<float>(maxSeq * kvDim, 18);
  auto vData = generateTestData<float>(maxSeq * kvDim, 19);
  // fp16-exact cache values so both cache dtypes share one reference.
  auto toHalf = [](float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = bits >> 31;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xff) - 127 + 15;
    if (exp <= 0)
      return static_cast<uint16_t>(sign << 15);
    return static_cast<uint16_t>((sign << 15) | (exp << 10) |
                                 ((bits >> 13) & 0x3ff));
  };
  auto toFloat = [](uint16_t h) {
    const uint32_t sign = h >> 15, exp = (h >> 10) & 0x1f, mant = h & 0x3ff;
    if (exp == 0)
      return 0.0f;
    const uint32_t bits =
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
  };
  std::vector<uint16_t> kHalf(kData.size()), vHalf(vData.size());
  for (size_t i = 0; i < kData.size(); ++i) {
    kHalf[i] = toHalf(kData[i]);
    kData[i] = toFloat(kHalf[i]);
    vHalf[i] = toHalf(vData[i]);
    vData[i] = toFloat(vHalf[i]);
  }
  std::vector<float> cosTbl(maxSeq * halfDim, 1.0f),
      sinTbl(maxSeq * halfDim, 0.0f);

  auto q = runtime_->createTensor({N, dim}, DataType::Float32, qData.data());
  auto pos = runtime_->createTensor({N}, DataType::UInt32, positions.data());
  auto cosT = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32,
                                     cosTbl.data());
  auto sinT = runtime_->createTensor({maxSeq * halfDim}, DataType::Float32,
                                     sinTbl.data());
  auto k32 =
      runtime_->createTensor({maxSeq, kvDim}, DataType::Float32, kData.data());
  auto v32 =
      runtime_->createTensor({maxSeq, kvDim}, DataType::Float32, vData.data());
  auto k16 =
      runtime_->createTensor({maxSeq, kvDim}, DataType::Float16, kHalf.data());
  auto v16 =
      runtime_->createTensor({maxSeq, kvDim}, DataType::Float16, vHalf.data());

  for (int half = 0; half < 2; ++half) {
    auto out = runtime_->ops().batchedAttentionReadCache(
        q, half ? k16 : k32, half ? v16 : v32, pos, cosT, sinT, N, nHeads,
        nKvHeads, headDim, /*qStride=*/dim, /*qOffset=*/0);
    runtime_->flush();
    std::vector<float> got(N * dim);
    runtime_->copyFromTensor(out, got.data(), got.size() * sizeof(float));
    for (uint32_t t = 0; t < N; ++t) {
      std::vector<float> qRow(qData.begin() + t * dim,
                              qData.begin() + (t + 1) * dim);
      auto expected = cpuAttention(qRow, kData, vData, positions[t] + 1,
                                   headDim, nHeads, nKvHeads);
      for (uint32_t i = 0; i < dim; ++i) {
        // The flash kernel (fp16 cache on CUDA) rounds Q and the softmax
        // weights to fp16: ~0.3% of the |10| output range at 5000 keys.
        ASSERT_NEAR(got[t * dim + i], expected[i], half ? 0.04f : 2e-3f)
            << "pos=" << positions[t] << " half=" << half << " i=" << i;
      }
    }
  }
}

TEST_F(AttentionTest, MultiHeadGQA) {
  // 4 query heads, 2 KV heads (GQA with repeat=2)
  const uint32_t nHeads = 4, nKvHeads = 2, headDim = 8;
  const uint32_t dim = nHeads * headDim;     // 32
  const uint32_t kvDim = nKvHeads * headDim; // 16
  const uint32_t seqLen = 4;
  const uint32_t maxSeq = 16;

  auto qData = generateTestData<float>(dim, 42);
  auto q = runtime_->createTensor({dim}, DataType::Float32, qData.data());

  auto kData = generateTestData<float>(maxSeq * kvDim, 100);
  auto vData = generateTestData<float>(maxSeq * kvDim, 200);
  auto kCache =
      runtime_->createTensor({maxSeq, kvDim}, DataType::Float32, kData.data());
  auto vCache =
      runtime_->createTensor({maxSeq, kvDim}, DataType::Float32, vData.data());

  uint32_t params[2] = {seqLen - 1, seqLen};
  auto runtimeParams = runtime_->createTensor({2}, DataType::UInt32, params);

  auto result = runtime_->ops().attention(q, kCache, vCache, runtimeParams,
                                          nHeads, nKvHeads, headDim);
  runtime_->flush();

  std::vector<float> output(dim);
  runtime_->copyFromTensor(result, output.data(), dim * sizeof(float));

  auto expected =
      cpuAttention(qData, kData, vData, seqLen, headDim, nHeads, nKvHeads);

  for (uint32_t i = 0; i < dim; ++i) {
    EXPECT_NEAR(output[i], expected[i], 1e-2f)
        << "Mismatch at head " << (i / headDim) << " dim " << (i % headDim);
  }
}

// ============================================================================
// GEMV-specific Tests (K-parallel subgroup reduction)
// ============================================================================

class GemvTest : public RuntimeOperatorTest {
protected:
  void SetUp() override {
    RuntimeOperatorTest::SetUp();
    initBackend(BackendType::Vulkan);
  }
};

TEST_F(GemvTest, SmallN) {
  // N < 4 (tail handling in COLS_PER_WG=4)
  const uint32_t M = 1, K = 32, N = 3;
  auto dataA = generateTestData<float>(M * K, 42);
  auto dataB = generateTestData<float>(K * N, 99);

  std::vector<float> expected(M * N, 0.0f);
  for (uint32_t k = 0; k < K; ++k)
    for (uint32_t j = 0; j < N; ++j)
      expected[j] += dataA[k] * dataB[k * N + j];

  auto bufA = runtime_->createTensor({M, K}, DataType::Float32, dataA.data());
  auto bufB = runtime_->createTensor({K, N}, DataType::Float32, dataB.data());
  auto bufC = runtime_->ops().matmul(bufA, bufB);
  runtime_->flush();

  std::vector<float> output(M * N);
  runtime_->copyFromTensor(bufC, output.data(), M * N * sizeof(float));

  for (uint32_t j = 0; j < N; ++j) {
    EXPECT_NEAR(output[j], expected[j], K * 1e-5f)
        << "Mismatch at column " << j;
  }
}

TEST_F(GemvTest, LargeK) {
  // Large K to exercise multiple iterations per thread (K/32 > 1)
  const uint32_t M = 1, K = 1536, N = 576;
  auto dataA = generateTestData<float>(M * K, 1);
  auto dataB = generateTestData<float>(K * N, 2);

  std::vector<float> expected(M * N, 0.0f);
  for (uint32_t k = 0; k < K; ++k)
    for (uint32_t j = 0; j < N; ++j)
      expected[j] += dataA[k] * dataB[k * N + j];

  auto bufA = runtime_->createTensor({M, K}, DataType::Float32, dataA.data());
  auto bufB = runtime_->createTensor({K, N}, DataType::Float32, dataB.data());
  auto bufC = runtime_->ops().matmul(bufA, bufB);
  runtime_->flush();

  std::vector<float> output(M * N);
  runtime_->copyFromTensor(bufC, output.data(), M * N * sizeof(float));

  // K-parallel reduction accumulates in different order than sequential,
  // so use relative tolerance based on expected magnitude.
  for (uint32_t j = 0; j < N; ++j) {
    float tol = std::max(std::abs(expected[j]) * 1e-5f, 1e-3f);
    EXPECT_NEAR(output[j], expected[j], tol) << "Mismatch at column " << j;
  }
}

TEST_F(GemvTest, TransformerDimensions) {
  // Test dimensions matching SmolLM2-135M: dim=576, ffn=1536
  struct TestCase {
    uint32_t K, N;
  };
  std::array<TestCase, 4> cases = {
      {{576, 960}, {576, 576}, {576, 1536}, {1536, 576}}};

  for (const auto &tc : cases) {
    SCOPED_TRACE("K=" + std::to_string(tc.K) + " N=" + std::to_string(tc.N));

    auto dataA = generateTestData<float>(tc.K, 42);
    auto dataB = generateTestData<float>(tc.K * tc.N, 123);

    std::vector<float> expected(tc.N, 0.0f);
    for (uint32_t k = 0; k < tc.K; ++k)
      for (uint32_t j = 0; j < tc.N; ++j)
        expected[j] += dataA[k] * dataB[k * tc.N + j];

    auto bufA =
        runtime_->createTensor({1, tc.K}, DataType::Float32, dataA.data());
    auto bufB =
        runtime_->createTensor({tc.K, tc.N}, DataType::Float32, dataB.data());
    auto bufC = runtime_->ops().matmul(bufA, bufB);
    runtime_->flush();

    std::vector<float> output(tc.N);
    runtime_->copyFromTensor(bufC, output.data(), tc.N * sizeof(float));

    for (uint32_t j = 0; j < tc.N; ++j) {
      float tol = std::max(std::abs(expected[j]) * 1e-5f, 1e-3f);
      ASSERT_NEAR(output[j], expected[j], tol) << "Mismatch at column " << j;
    }
  }
}

TEST_F(GemvTest, MixedPrecisionF32xF16) {
  // F32 activation × F16 weights → F32 output (the common LLM inference path)
  const uint32_t M = 1, K = 128, N = 64;

  std::vector<float> dataA_f32(K), dataB_f32(K * N);
  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &v : dataA_f32)
    v = dist(gen);
  for (auto &v : dataB_f32)
    v = dist(gen);

  std::vector<float> expected(N, 0.0f);
  for (uint32_t k = 0; k < K; ++k)
    for (uint32_t j = 0; j < N; ++j)
      expected[j] += dataA_f32[k] * dataB_f32[k * N + j];

  // A stays F32, B is cast to F16 (mimics weight storage)
  auto bufA =
      runtime_->createTensor({M, K}, DataType::Float32, dataA_f32.data());
  auto bufB32 =
      runtime_->createTensor({K, N}, DataType::Float32, dataB_f32.data());
  auto bufB = runtime_->ops().cast(bufB32, DataType::Float16);
  runtime_->flush();
  auto bufC = runtime_->ops().matmul(bufA, bufB);
  runtime_->flush();

  std::vector<float> output(N);
  runtime_->copyFromTensor(bufC, output.data(), N * sizeof(float));

  // F32 accumulation with F16 weights — moderate precision loss
  for (uint32_t j = 0; j < N; ++j) {
    float tol = std::max(std::abs(expected[j]) * 5e-3f, 1e-2f);
    EXPECT_NEAR(output[j], expected[j], tol) << "Mismatch at column " << j;
  }
}

// =========================================================================
// Multi-device Runtime
// =========================================================================

/// Device index for multi-device tests, overridable via env var so the
/// same tests can exercise two distinct physical devices (default: -1,
/// i.e. two contexts on the backend's default device).
static int testDeviceIndex(const char *envVar) {
  if (const char *v = std::getenv(envVar)) {
    return std::atoi(v);
  }
  return -1;
}

class MultiDeviceTest : public ::testing::Test {};

TEST_F(MultiDeviceTest, TwoContextsOnDefaultDevice) {
  Runtime runtime;
  if (!runtime.isVulkanAvailable()) {
    GTEST_SKIP() << "Vulkan not available";
  }
  const int devA = testDeviceIndex("CUT_TEST_DEVICE_A");
  const int devB = testDeviceIndex("CUT_TEST_DEVICE_B");
  runtime.init({{BackendType::Vulkan, devA}, {BackendType::Vulkan, devB}});
  ASSERT_EQ(runtime.deviceCount(), 2u);

  for (size_t d = 0; d < 2; ++d) {
    std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
    auto in =
        runtime.createTensor({4}, DataType::Float32, data.data(), false, d);
    auto out = runtime.ops(d).binaryOp(BinaryAdd, in, in);
    runtime.flush(d);

    std::vector<float> host(4);
    runtime.copyFromTensor(out, host.data(), 4 * sizeof(float), 0, 0, d);
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_FLOAT_EQ(host[i], data[i] * 2.0f) << "device " << d;
    }
  }
}

TEST_F(MultiDeviceTest, TransferTensorAcrossDevices) {
  Runtime runtime;
  if (!runtime.isVulkanAvailable()) {
    GTEST_SKIP() << "Vulkan not available";
  }
  const int devA = testDeviceIndex("CUT_TEST_DEVICE_A");
  const int devB = testDeviceIndex("CUT_TEST_DEVICE_B");
  runtime.init({{BackendType::Vulkan, devA}, {BackendType::Vulkan, devB}});

  std::vector<float> data = {1.5f, -2.0f, 3.25f, 0.0f};
  auto a =
      runtime.createTensor({2, 2}, DataType::Float32, data.data(), false, 0);

  // Transfer to a freshly created tensor on device 1.
  auto b = runtime.transferTensor(a, 0, 1);
  std::vector<float> host1(4);
  runtime.copyFromTensor(b, host1.data(), 4 * sizeof(float), 0, 0, 1);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(host1[i], data[i]);
  }

  // Transfer into a pre-created tensor on device 1.
  auto c = runtime.createTensorEmpty({2, 2}, DataType::Float32, false, 1);
  runtime.transferTensor(a, 0, c, 1);
  std::vector<float> host2(4);
  runtime.copyFromTensor(c, host2.data(), 4 * sizeof(float), 0, 0, 1);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(host2[i], data[i]);
  }
}

TEST_F(MultiDeviceTest, TransferShapeMismatchThrows) {
  Runtime runtime;
  if (!runtime.isVulkanAvailable()) {
    GTEST_SKIP() << "Vulkan not available";
  }
  runtime.init({{BackendType::Vulkan, -1}, {BackendType::Vulkan, -1}});

  auto a = runtime.createTensorEmpty({4}, DataType::Float32, false, 0);
  auto b = runtime.createTensorEmpty({8}, DataType::Float32, false, 1);
  EXPECT_THROW(runtime.transferTensor(a, 0, b, 1), std::runtime_error);
}

TEST_F(MultiDeviceTest, SingleDeviceCompatibility) {
  Runtime runtime;
  if (!runtime.isVulkanAvailable()) {
    GTEST_SKIP() << "Vulkan not available";
  }
  runtime.init(BackendType::Vulkan);
  ASSERT_EQ(runtime.deviceCount(), 1u);

  std::vector<float> data = {1.0f, 2.0f, 3.0f, 4.0f};
  auto in = runtime.createTensor({4}, DataType::Float32, data.data());
  auto out = runtime.ops().binaryOp(BinaryAdd, in, in);
  runtime.flush();

  std::vector<float> host(4);
  runtime.copyFromTensor(out, host.data(), 4 * sizeof(float));
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(host[i], data[i] * 2.0f);
  }
}

} // namespace
} // namespace cut
