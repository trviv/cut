/// Per-operator, per-variant GPU micro-benchmark for the CUT compute library.
///
/// Measures GPU-side execution time using hardware timestamps via the Runtime
/// profiling API (Vulkan timestamp queries / CUDA events), so results reflect
/// kernel execution rather than host-side submit/wait overhead. Backend
/// selectable (Vulkan or CUDA).
///

#include "impl/matmul/MatMulVariants.generated.h"
#include "impl/transpose/TransposeVariants.generated.h"
#include "impl/matmul/MatMulOp.h"
#include "impl/matmul/MatMulQ8Variants.generated.h"
#include "impl/matmul/MatMulQ4Variants.generated.h"
#include "impl/conv2d/Conv2DOp.h"
#include "impl/conv2d/Conv2DVariants.generated.h"
#include "impl/maxpool2d/MaxPool2DVariants.generated.h"
#include "impl/avgpool2d/AvgPool2DVariants.generated.h"
#include "impl/qwen4/Qwen4Op.h"
#include "harness/OpRegistry.h"
#include <ComputeCommon.h>
#include <ComputeOps.h>
#include <Operations.h>
#include <Runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace cut;

static std::vector<float> randomFloats(size_t n, unsigned seed = 42) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> data(n);
  for (auto &v : data)
    v = dist(rng);
  return data;
}

struct Stat {
  double minUs = 0;
  double medianUs = 0;
  double meanUs = 0;
  int samples = 0;
};

static Stat computeStat(std::vector<double> v) {
  Stat s;
  if (v.empty())
    return s;
  std::sort(v.begin(), v.end());
  s.samples = static_cast<int>(v.size());
  s.minUs = v.front();
  s.medianUs = v[v.size() / 2];
  double sum = std::accumulate(v.begin(), v.end(), 0.0);
  s.meanUs = sum / v.size();
  return s;
}

// GPU timestamps exclude host-side tensor setup, so `issue` may allocate fresh
// inputs each call — which also avoids graph result caching.
static Stat timeOpGpu(Runtime &rt, const std::function<void()> &issue,
                      int warmup, int iters) {
  for (int i = 0; i < warmup; i++) {
    issue();
    rt.flush();
    rt.lastDispatchTimings();
  }
  std::vector<double> samples;
  samples.reserve(iters);
  for (int i = 0; i < iters; i++) {
    issue();
    rt.flush();
    auto timings = rt.lastDispatchTimings();
    double us = 0.0;
    for (const auto &d : timings)
      us += d.gpuMicros;
    if (us > 0.0)
      samples.push_back(us);
  }
  return computeStat(samples);
}

static std::string escapeJson(const std::string &s) {
  std::ostringstream o;
  for (auto c : s) {
    if (c == '"' || c == '\\')
      o << '\\';
    o << c;
  }
  return o.str();
}

static bool shouldSkipMatMulVariant(int vi, uint32_t M) {
  const auto &v = kMatMulVariants[vi];
  std::string name(v.name);
  if (name.find("Gemv") != std::string::npos && M != 1)
    return true;
  if (name.find("CoopMat") != std::string::npos)
    return true;
  if (name == "MatMulNaive" && M > 256)
    return true;
  return false;
}

static void benchMatMul(Runtime &rt, int warmup, int iters, std::ostream &json) {
  struct Shape {
    uint32_t M, K, N;
  };
  std::vector<Shape> shapes = {
      {64, 64, 64},     {128, 128, 128},    {256, 256, 256},
      {512, 512, 512},  {1024, 1024, 1024}, {1, 2048, 2048},
      {1, 4096, 4096},  {16, 2048, 2048},
  };

  json << "    \"MatMul\": {\n";
  json << "      \"dimensions\": [\"M\", \"K\", \"N\"],\n";
  json << "      \"variant_count\": " << kMatMulVariantCount << ",\n";
  json << "      \"variants\": [";
  for (int i = 0; i < kMatMulVariantCount; i++) {
    if (i > 0)
      json << ", ";
    json << "\"" << escapeJson(kMatMulVariants[i].name) << "\"";
  }
  json << "],\n";
  json << "      \"raw_data\": [\n";

  for (size_t si = 0; si < shapes.size(); si++) {
    const auto &s = shapes[si];
    auto hostA = randomFloats(s.M * s.K, 42);
    auto hostB = randomFloats(s.K * s.N, 123);

    std::cerr << "MatMul M=" << s.M << " K=" << s.K << " N=" << s.N << " ..."
              << std::flush;

    int bestVariant = -1;
    double bestMedian = 1e9;
    std::vector<std::pair<int, Stat>> results;

    for (int vi = 0; vi < kMatMulVariantCount; ++vi) {
      if (shouldSkipMatMulVariant(vi, s.M))
        continue;
      if (!getCompiledMatMul(vi, DataType::Float32, DataType::Float32,
                             DataType::Float32)
               .has_value())
        continue;

      Stat st = timeOpGpu(
          rt,
          [&]() {
            auto a =
                rt.createTensor({s.M, s.K}, DataType::Float32, hostA.data());
            auto b =
                rt.createTensor({s.K, s.N}, DataType::Float32, hostB.data());
            rt.ops().matmul(a, b, vi);
          },
          warmup, iters);

      results.push_back({vi, st});
      if (st.medianUs > 0 && st.medianUs < bestMedian) {
        bestMedian = st.medianUs;
        bestVariant = vi;
      }
    }

    json << "        {\n";
    json << "          \"shape\": [" << s.M << ", " << s.K << ", " << s.N
         << "],\n";
    json << "          \"results\": [\n";
    for (size_t ri = 0; ri < results.size(); ri++) {
      const auto &r = results[ri];
      double gflops = (r.second.medianUs > 0)
                          ? (2.0 * s.M * s.K * s.N) / (r.second.medianUs * 1e3)
                          : 0.0;
      json << "            {\"variant\": " << r.first << ", \"name\": \""
           << escapeJson(kMatMulVariants[r.first].name) << "\""
           << ", \"min_us\": " << std::fixed << std::setprecision(4)
           << r.second.minUs << ", \"median_us\": " << r.second.medianUs
           << ", \"mean_us\": " << r.second.meanUs
           << ", \"gflops\": " << std::setprecision(2) << gflops << "}";
      if (ri < results.size() - 1)
        json << ",";
      json << "\n";
    }
    const char *bestName =
        (bestVariant >= 0) ? kMatMulVariants[bestVariant].name : "none";
    double bestMs = (bestVariant >= 0) ? bestMedian : 0.0;
    json << "          ],\n";
    json << "          \"best_variant\": " << bestVariant << ",\n";
    json << "          \"best_name\": \"" << escapeJson(bestName) << "\",\n";
    json << "          \"best_median_us\": " << std::fixed
         << std::setprecision(4) << bestMs << "\n";
    json << "        }";
    if (si < shapes.size() - 1)
      json << ",";
    json << "\n";

    double gflops =
        (bestMs > 0) ? (2.0 * s.M * s.K * s.N) / (bestMs * 1e3) : 0.0;
    std::cerr << " best=" << bestName << " (" << std::fixed
              << std::setprecision(2) << bestMs << " us, " << gflops
              << " GFLOPS)" << std::endl;
  }

  json << "      ]\n";
  json << "    }";
}

static void
benchTranspose(Runtime &rt, int warmup, int iters, std::ostream &json) {
  struct Shape {
    uint32_t M, N;
  };
  std::vector<Shape> shapes = {
      {256, 256},   {512, 512},   {1024, 1024},
      {2048, 2048}, {1024, 128},  {128, 1024},
  };

  json << "    \"Transpose\": {\n";
  json << "      \"dimensions\": [\"M\", \"N\"],\n";
  json << "      \"variant_count\": " << kTransposeVariantCount << ",\n";
  json << "      \"variants\": [";
  for (int i = 0; i < kTransposeVariantCount; i++) {
    if (i > 0)
      json << ", ";
    json << "\"" << escapeJson(kTransposeVariants[i].name) << "\"";
  }
  json << "],\n";
  json << "      \"raw_data\": [\n";

  for (size_t si = 0; si < shapes.size(); si++) {
    const auto &s = shapes[si];
    auto host = randomFloats(s.M * s.N, 42);

    std::cerr << "Transpose M=" << s.M << " N=" << s.N << " ..." << std::flush;

    int bestVariant = -1;
    double bestMedian = 1e9;
    std::vector<std::pair<int, Stat>> results;

    for (int vi = 0; vi < kTransposeVariantCount; ++vi) {
      if (!getCompiledTranspose(vi, DataType::Float32, DataType::Float32)
               .has_value())
        continue;

      Stat st = timeOpGpu(
          rt,
          [&]() {
            auto t = rt.createTensor({s.M, s.N}, DataType::Float32, host.data());
            rt.ops().transpose(t, vi);
          },
          warmup, iters);

      results.push_back({vi, st});
      if (st.medianUs > 0 && st.medianUs < bestMedian) {
        bestMedian = st.medianUs;
        bestVariant = vi;
      }
    }

    json << "        {\n";
    json << "          \"shape\": [" << s.M << ", " << s.N << "],\n";
    json << "          \"results\": [\n";
    for (size_t ri = 0; ri < results.size(); ri++) {
      const auto &r = results[ri];
      json << "            {\"variant\": " << r.first << ", \"name\": \""
           << escapeJson(kTransposeVariants[r.first].name) << "\""
           << ", \"min_us\": " << std::fixed << std::setprecision(4)
           << r.second.minUs << ", \"median_us\": " << r.second.medianUs
           << ", \"mean_us\": " << r.second.meanUs << "}";
      if (ri < results.size() - 1)
        json << ",";
      json << "\n";
    }
    const char *bestName =
        (bestVariant >= 0) ? kTransposeVariants[bestVariant].name : "none";
    double bestMs = (bestVariant >= 0) ? bestMedian : 0.0;
    json << "          ],\n";
    json << "          \"best_variant\": " << bestVariant << ",\n";
    json << "          \"best_name\": \"" << escapeJson(bestName) << "\",\n";
    json << "          \"best_median_us\": " << std::fixed
         << std::setprecision(4) << bestMs << "\n";
    json << "        }";
    if (si < shapes.size() - 1)
      json << ",";
    json << "\n";

    std::cerr << " best=" << bestName << " (" << std::fixed
              << std::setprecision(2) << bestMs << " us)" << std::endl;
  }

  json << "      ]\n";
  json << "    }";
}

static void benchElementwise(Runtime &rt, int warmup, int iters, std::ostream &json) {
  struct Shape {
    uint32_t rows, cols;
  };
  std::vector<Shape> shapes = {
      {1024, 1024}, {2048, 2048}, {4096, 4096}, {256, 4096}
  };

  json << "    \"Elementwise\": {\n";
  json << "      \"raw_data\": [\n";

  for (size_t si = 0; si < shapes.size(); si++) {
    const auto &s = shapes[si];
    auto hostA = randomFloats(s.rows * s.cols, 42);
    auto hostB = randomFloats(s.rows * s.cols, 123);

    std::cerr << "Elementwise rows=" << s.rows << " cols=" << s.cols << " ..."
              << std::flush;

    json << "        {\n";
    json << "          \"shape\": [" << s.rows << ", " << s.cols << "],\n";
    json << "          \"results\": [\n";

    // Add
    Stat addStat = timeOpGpu(
        rt,
        [&]() {
          auto a = rt.createTensor({s.rows, s.cols}, DataType::Float32, hostA.data());
          auto b = rt.createTensor({s.rows, s.cols}, DataType::Float32, hostB.data());
          rt.ops().binaryOp(BinaryAdd, a, b);
        },
        warmup, iters);
    json << "            {\"op\": \"add\", \"min_us\": " << std::fixed << std::setprecision(4)
         << addStat.minUs << ", \"median_us\": " << addStat.medianUs
         << ", \"mean_us\": " << addStat.meanUs << "},\n";

    // ReLU
    Stat reluStat = timeOpGpu(
        rt,
        [&]() {
          auto a = rt.createTensor({s.rows, s.cols}, DataType::Float32, hostA.data());
          rt.ops().unaryOp(UnaryRelu, a);
        },
        warmup, iters);
    json << "            {\"op\": \"relu\", \"min_us\": " << std::fixed << std::setprecision(4)
         << reluStat.minUs << ", \"median_us\": " << reluStat.medianUs
         << ", \"mean_us\": " << reluStat.meanUs << "},\n";

    // GELU
    Stat geluStat = timeOpGpu(
        rt,
        [&]() {
          auto a = rt.createTensor({s.rows, s.cols}, DataType::Float32, hostA.data());
          rt.ops().unaryOp(UnaryGelu, a);
        },
        warmup, iters);
    json << "            {\"op\": \"gelu\", \"min_us\": " << std::fixed << std::setprecision(4)
         << geluStat.minUs << ", \"median_us\": " << geluStat.medianUs
         << ", \"mean_us\": " << geluStat.meanUs << "}\n";

    json << "          ]\n";
    json << "        }";
    if (si < shapes.size() - 1)
      json << ",";
    json << "\n";

    std::cerr << " done" << std::endl;
  }

  json << "      ]\n";
  json << "    }";
}

static void benchReduce(Runtime &rt, int warmup, int iters, std::ostream &json) {
  std::vector<uint32_t> sizes = {1 << 16, 1 << 18, 1 << 20, 1 << 22};

  json << "    \"Reduce\": {\n";
  json << "      \"raw_data\": [\n";

  for (size_t si = 0; si < sizes.size(); si++) {
    uint32_t N = sizes[si];
    auto host = randomFloats(N, 42);

    std::cerr << "Reduce N=" << N << " ..." << std::flush;

    Stat st = timeOpGpu(
        rt,
        [&]() {
          auto a = rt.createTensor({N}, DataType::Float32, host.data());
          rt.ops().reduce(ReduceSum, a);
        },
        warmup, iters);

    json << "        {\n";
    json << "          \"shape\": [" << N << "],\n";
    json << "          \"op\": \"reduce_sum\",\n";
    json << "          \"min_us\": " << std::fixed << std::setprecision(4)
         << st.minUs << ", \"median_us\": " << st.medianUs
         << ", \"mean_us\": " << st.meanUs << "\n";
    json << "        }";
    if (si < sizes.size() - 1)
      json << ",";
    json << "\n";

    std::cerr << " done" << std::endl;
  }

  json << "      ]\n";
  json << "    }";
}

static void benchSoftmax(Runtime &rt, int warmup, int iters, std::ostream &json) {
  struct Shape {
    uint32_t rows, cols;
  };
  std::vector<Shape> shapes = {
      {1024, 1024}, {4096, 4096}, {32, 32000}
  };

  json << "    \"Softmax\": {\n";
  json << "      \"raw_data\": [\n";

  for (size_t si = 0; si < shapes.size(); si++) {
    const auto &s = shapes[si];
    auto host = randomFloats(s.rows * s.cols, 42);

    std::cerr << "Softmax rows=" << s.rows << " cols=" << s.cols << " ..."
              << std::flush;

    Stat st = timeOpGpu(
        rt,
        [&]() {
          auto a = rt.createTensor({s.rows, s.cols}, DataType::Float32, host.data());
          rt.ops().softmax(a, 1);
        },
        warmup, iters);

    json << "        {\n";
    json << "          \"shape\": [" << s.rows << ", " << s.cols << "],\n";
    json << "          \"op\": \"softmax_dim1\",\n";
    json << "          \"min_us\": " << std::fixed << std::setprecision(4)
         << st.minUs << ", \"median_us\": " << st.medianUs
         << ", \"mean_us\": " << st.meanUs << "\n";
    json << "        }";
    if (si < shapes.size() - 1)
      json << ",";
    json << "\n";

    std::cerr << " done" << std::endl;
  }

  json << "      ]\n";
  json << "    }";
}

static void benchRMSNorm(Runtime &rt, int warmup, int iters, std::ostream &json) {
  struct Shape {
    uint32_t N, D;
  };
  std::vector<Shape> shapes = {
      {1024, 2048}, {4096, 4096}, {8192, 4096}
  };

  json << "    \"RMSNorm\": {\n";
  json << "      \"raw_data\": [\n";

  for (size_t si = 0; si < shapes.size(); si++) {
    const auto &s = shapes[si];
    auto hostX = randomFloats(s.N * s.D, 42);
    auto hostW = randomFloats(s.D, 123);

    std::cerr << "RMSNorm N=" << s.N << " D=" << s.D << " ..." << std::flush;

    Stat st = timeOpGpu(
        rt,
        [&]() {
          auto x = rt.createTensor({s.N, s.D}, DataType::Float32, hostX.data());
          auto w = rt.createTensor({s.D}, DataType::Float32, hostW.data());
          rt.ops().rmsNorm(x, w, 1e-5f);
        },
        warmup, iters);

    json << "        {\n";
    json << "          \"shape\": [" << s.N << ", " << s.D << "],\n";
    json << "          \"op\": \"rmsnorm\",\n";
    json << "          \"min_us\": " << std::fixed << std::setprecision(4)
         << st.minUs << ", \"median_us\": " << st.medianUs
         << ", \"mean_us\": " << st.meanUs << "\n";
    json << "        }";
    if (si < shapes.size() - 1)
      json << ",";
    json << "\n";

    std::cerr << " done" << std::endl;
  }

  json << "      ]\n";
  json << "    }";
}

static void benchQuantMatMul(Runtime &rt, int warmup, int iters, std::ostream &json) {
  struct Shape {
    uint32_t M, K, N;
  };
  std::vector<Shape> shapes = {
      // Decode (M=1) — unchanged, keeps existing tuning rules comparable.
      {1, 2048, 2048},   {1, 4096, 4096},   {1, 4096, 11008},
      // Prefill (M > 1): attention projections and FFN gate/up at the
      // prompt lengths the llama runner actually sees.
      {8, 2048, 2048},   {8, 2048, 5632},
      {32, 2048, 2048},  {32, 2048, 5632},
      {128, 2048, 2048}, {128, 2048, 5632},
      {512, 2048, 2048}, {512, 2048, 5632},
  };

  json << "    \"QuantMatMul\": {\n";
  json << "      \"raw_data\": [\n";

  for (size_t si = 0; si < shapes.size(); si++) {
    const auto &s = shapes[si];
    auto hostA = randomFloats(s.M * s.K, 42);

    std::vector<int8_t> q8B(s.K * s.N);
    for (size_t i = 0; i < q8B.size(); i++) {
      q8B[i] = (int8_t)((i * 7 + 3) % 21 - 10);
    }

    std::vector<uint8_t> q4B(s.K * (s.N / 2));
    for (size_t i = 0; i < q4B.size(); i++) {
      q4B[i] = (uint8_t)((i * 5 + 1) % 16) | (((uint8_t)((i * 3 + 2) % 16)) << 4);
    }

    std::vector<uint16_t> scales((s.K / 32) * s.N, 0x3C00);

    std::cerr << "QuantMatMul M=" << s.M << " K=" << s.K << " N=" << s.N << " ..."
              << std::flush;

    json << "        {\n";
    json << "          \"shape\": [" << s.M << ", " << s.K << ", " << s.N << "],\n";

    // Q8
    json << "          \"q8\": [\n";
    std::vector<std::tuple<int, Stat, double>> q8Results;
    for (int vi = 0; vi < kMatMulQ8VariantCount; ++vi) {
      const char *name = getMatMulQ8VariantName(vi);
      if (!getCompiledMatMulQ8(vi, DataType::Float32, DataType::Float16,
                               DataType::Float32)
               .has_value())
        continue;

      Stat st;
      try {
        st = timeOpGpu(
            rt,
            [&]() {
              auto bufA = rt.createTensor({s.M, s.K}, DataType::Float32, hostA.data());
              const bool nk = MatMulOpNode::isQ8RowMajorVariant(vi);
              auto bufB = nk ? rt.createTensor({s.N, s.K}, DataType::Int8, q8B.data())
                             : rt.createTensor({s.K, s.N}, DataType::Int8, q8B.data());
              auto bufS = nk ? rt.createTensor({s.N, s.K / 32}, DataType::Float16, scales.data())
                             : rt.createTensor({s.K / 32, s.N}, DataType::Float16, scales.data());
              rt.ops().matmul(bufA, bufB, bufS, vi);
            },
            warmup, iters);
      } catch (const std::exception &e) {
        std::cerr << " [skip " << name << ": " << e.what() << "]" << std::flush;
        continue;
      }

      double gflops = (st.medianUs > 0) ? (2.0 * s.M * s.K * s.N) / (st.medianUs * 1e3) : 0.0;
      q8Results.push_back({vi, st, gflops});
    }
    for (size_t ri = 0; ri < q8Results.size(); ++ri) {
      const auto &r = q8Results[ri];
      json << "            {\"variant\": " << std::get<0>(r) << ", \"name\": \""
           << escapeJson(getMatMulQ8VariantName(std::get<0>(r))) << "\""
           << ", \"median_us\": " << std::fixed << std::setprecision(4)
           << std::get<1>(r).medianUs
           << ", \"gflops\": " << std::setprecision(2) << std::get<2>(r) << "}";
      if (ri < q8Results.size() - 1)
        json << ",";
      json << "\n";
    }
    json << "          ],\n";

    // Q8 with a fused SiLU epilogue — the FFN gate projection's call shape.
    // A fused epilogue makes the runtime fall back off the cooperative-matrix
    // variant, so these numbers are what prefill actually pays.
    json << "          \"q8_silu\": [\n";
    std::vector<std::tuple<int, Stat, double>> q8SiluResults;
    for (int vi = 0; vi < kMatMulQ8VariantCount; ++vi) {
      const char *name = getMatMulQ8VariantName(vi);
      if (!getCompiledMatMulQ8(vi, DataType::Float32, DataType::Float16,
                               DataType::Float32)
               .has_value())
        continue;
      Stat st;
      try {
        st = timeOpGpu(
            rt,
            [&]() {
              auto bufA = rt.createTensor({s.M, s.K}, DataType::Float32, hostA.data());
              const bool nk = MatMulOpNode::isQ8RowMajorVariant(vi);
              auto bufB = nk ? rt.createTensor({s.N, s.K}, DataType::Int8, q8B.data())
                             : rt.createTensor({s.K, s.N}, DataType::Int8, q8B.data());
              auto bufS = nk ? rt.createTensor({s.N, s.K / 32}, DataType::Float16, scales.data())
                             : rt.createTensor({s.K / 32, s.N}, DataType::Float16, scales.data());
              rt.ops().matmulUnary(UnarySilu, bufA, bufB, bufS, vi);
            },
            warmup, iters);
      } catch (const std::exception &e) {
        std::cerr << " [skip silu " << name << ": " << e.what() << "]" << std::flush;
        continue;
      }
      double gflops = (st.medianUs > 0) ? (2.0 * s.M * s.K * s.N) / (st.medianUs * 1e3) : 0.0;
      q8SiluResults.push_back({vi, st, gflops});
    }
    for (size_t ri = 0; ri < q8SiluResults.size(); ++ri) {
      const auto &r = q8SiluResults[ri];
      json << "            {\"variant\": " << std::get<0>(r) << ", \"name\": \""
           << escapeJson(getMatMulQ8VariantName(std::get<0>(r))) << "\""
           << ", \"median_us\": " << std::fixed << std::setprecision(4)
           << std::get<1>(r).medianUs
           << ", \"gflops\": " << std::setprecision(2) << std::get<2>(r) << "}";
      if (ri < q8SiluResults.size() - 1)
        json << ",";
      json << "\n";
    }
    json << "          ],\n";

    // Q4
    json << "          \"q4\": [\n";
    std::vector<std::tuple<int, Stat, double>> q4Results;
    for (int vi = 0; vi < kMatMulQ4VariantCount; ++vi) {
      const char *name = getMatMulQ4VariantName(vi);
      if (!getCompiledMatMulQ4(vi, DataType::Float32, DataType::Float16,
                               DataType::Float32)
               .has_value())
        continue;

      Stat st;
      try {
        st = timeOpGpu(
            rt,
            [&]() {
              auto bufA = rt.createTensor({s.M, s.K}, DataType::Float32, hostA.data());
              auto bufB = rt.createTensor({s.K, s.N / 2}, DataType::Int8, q4B.data());
              auto bufS = rt.createTensor({s.K / 32, s.N}, DataType::Float16, scales.data());
              rt.ops().matmul(bufA, bufB, bufS, vi);
            },
            warmup, iters);
      } catch (const std::exception &e) {
        std::cerr << " [skip " << name << ": " << e.what() << "]" << std::flush;
        continue;
      }

      double gflops = (st.medianUs > 0) ? (2.0 * s.M * s.K * s.N) / (st.medianUs * 1e3) : 0.0;
      q4Results.push_back({vi, st, gflops});
    }
    for (size_t ri = 0; ri < q4Results.size(); ++ri) {
      const auto &r = q4Results[ri];
      json << "            {\"variant\": " << std::get<0>(r) << ", \"name\": \""
           << escapeJson(getMatMulQ4VariantName(std::get<0>(r))) << "\""
           << ", \"median_us\": " << std::fixed << std::setprecision(4)
           << std::get<1>(r).medianUs
           << ", \"gflops\": " << std::setprecision(2) << std::get<2>(r) << "}";
      if (ri < q4Results.size() - 1)
        json << ",";
      json << "\n";
    }
    json << "          ]\n";

    json << "        }";
    if (si < shapes.size() - 1)
      json << ",";
    json << "\n";

    std::cerr << " done" << std::endl;
  }

  json << "      ]\n";
  json << "    }";
}

static void benchConv2d(Runtime &rt, int warmup, int iters, std::ostream &json) {
  struct Shape {
    uint32_t N, Cin, H, W, Cout, kH, kW, stride, pad;
  };
  // The first two are the original synthetic 3x3s. The rest mirror
  // benchmarks/vendor/cuda/cudnn_conv_bench.cpp's table — the regimes that
  // decide which tile shape wins (patch embedding, U-Net/VAE 3x3, ResNet 3x3
  // and 1x1) — at batch sizes trimmed so a whole sweep fits alongside the rest
  // of op_bench. Which variant wins depends on C_out, the kernel and the
  // stride, not on the batch.
  std::vector<Shape> shapes = {
      {1, 32, 56, 56, 32, 3, 3, 1, 1},
      {1, 64, 28, 28, 64, 3, 3, 1, 1},
      {4, 3, 224, 224, 1024, 14, 14, 14, 0},   // vit-l14 patch embed
      {2, 3, 1024, 1024, 1280, 16, 16, 16, 0}, // sam-vit-h patch embed
      {2, 320, 128, 128, 320, 3, 3, 1, 1},     // sdxl-unet top block
      {4, 1280, 32, 32, 1280, 3, 3, 1, 1},     // sdxl-unet mid block
      {1, 512, 256, 256, 512, 3, 3, 1, 1},     // sd-vae decoder
      {1, 128, 1024, 1024, 128, 3, 3, 1, 1},   // sd-vae decoder, 1024px
      {32, 128, 28, 28, 128, 3, 3, 1, 1},      // resnet50 stage 2
      {32, 64, 56, 56, 64, 3, 3, 1, 1},        // resnet50 stage 1
      {32, 256, 56, 56, 64, 1, 1, 1, 0},       // resnet50 1x1 projection
  };

  json << "    \"Conv2D\": {\n";
  json << "      \"variant_count\": " << kConv2DVariantCount << ",\n";
  json << "      \"raw_data\": [\n";

  for (size_t si = 0; si < shapes.size(); si++) {
    const auto &s = shapes[si];
    auto hostIn = randomFloats(s.N * s.Cin * s.H * s.W, 42);
    auto hostW = randomFloats(s.Cout * s.Cin * s.kH * s.kW, 123);

    std::cerr << "Conv2D N=" << s.N << " Cin=" << s.Cin << " H=" << s.H
              << " W=" << s.W << " Cout=" << s.Cout << " kH=" << s.kH
              << " kW=" << s.kW << " s=" << s.stride << " p=" << s.pad << " ..."
              << std::flush;

    json << "        {\n";
    json << "          \"shape\": [" << s.N << ", " << s.Cin << ", " << s.H
         << ", " << s.W << ", " << s.Cout << ", " << s.kH << ", " << s.kW
         << ", " << s.stride << ", " << s.pad << "],\n";
    json << "          \"results\": [\n";

    std::vector<std::pair<int, Stat>> results;
    for (int vi = 0; vi < kConv2DVariantCount; ++vi) {
      if (!getCompiledConv2D(vi, DataType::Float32, DataType::Float32)
               .has_value())
        continue;
      // Skip rather than silently re-time the fallback: a variant that cannot
      // express this window is not a data point about this window.
      if (!conv2dVariantSupportsShape(vi, s.kH, s.kW, s.stride, s.stride))
        continue;

      Stat st = timeOpGpu(
          rt,
          [&]() {
            auto in = rt.createTensor({s.N, s.Cin, s.H, s.W}, DataType::Float32, hostIn.data());
            auto w = rt.createTensor({s.Cout, s.Cin, s.kH, s.kW}, DataType::Float32, hostW.data());
            rt.ops().conv2d(in, w, s.stride, s.stride, s.pad, s.pad, vi);
          },
          warmup, iters);

      results.push_back({vi, st});
    }
    for (size_t ri = 0; ri < results.size(); ++ri) {
      const auto &r = results[ri];
      json << "            {\"variant\": " << r.first << ", \"name\": \""
           << escapeJson(getConv2DVariantName(r.first)) << "\""
           << ", \"median_us\": " << std::fixed << std::setprecision(4)
           << r.second.medianUs << "}";
      if (ri < results.size() - 1)
        json << ",";
      json << "\n";
    }
    json << "          ]\n";

    json << "        }";
    if (si < shapes.size() - 1)
      json << ",";
    json << "\n";

    std::cerr << " done" << std::endl;
  }

  json << "      ]\n";
  json << "    }";
}

static void benchPool(Runtime &rt, int warmup, int iters, std::ostream &json) {
  struct Shape {
    uint32_t N, C, H, W;
  };
  std::vector<Shape> shapes = {
      {1, 64, 112, 112},
      {1, 128, 56, 56}
  };

  json << "    \"Pool\": {\n";
  json << "      \"raw_data\": [\n";

  for (size_t si = 0; si < shapes.size(); si++) {
    const auto &s = shapes[si];
    auto host = randomFloats(s.N * s.C * s.H * s.W, 42);

    std::cerr << "Pool N=" << s.N << " C=" << s.C << " H=" << s.H
              << " W=" << s.W << " ..." << std::flush;

    json << "        {\n";
    json << "          \"shape\": [" << s.N << ", " << s.C << ", " << s.H
         << ", " << s.W << "],\n";

    // MaxPool
    json << "          \"max\": [\n";
    std::vector<std::pair<int, Stat>> maxResults;
    for (int vi = 0; vi < kMaxPool2DVariantCount; ++vi) {
      if (!getCompiledMaxPool2D(vi, DataType::Float32, DataType::Float32)
               .has_value())
        continue;

      Stat st = timeOpGpu(
          rt,
          [&]() {
            auto in = rt.createTensor({s.N, s.C, s.H, s.W}, DataType::Float32, host.data());
            rt.ops().maxPool2d(in, 2, 2, 2, 2, 0, 0, vi);
          },
          warmup, iters);

      maxResults.push_back({vi, st});
    }
    for (size_t ri = 0; ri < maxResults.size(); ++ri) {
      const auto &r = maxResults[ri];
      json << "            {\"variant\": " << r.first << ", \"name\": \""
           << escapeJson(getMaxPool2DVariantName(r.first)) << "\""
           << ", \"median_us\": " << std::fixed << std::setprecision(4)
           << r.second.medianUs << "}";
      if (ri < maxResults.size() - 1)
        json << ",";
      json << "\n";
    }
    json << "          ],\n";

    // AvgPool
    json << "          \"avg\": [\n";
    std::vector<std::pair<int, Stat>> avgResults;
    for (int vi = 0; vi < kAvgPool2DVariantCount; ++vi) {
      if (!getCompiledAvgPool2D(vi, DataType::Float32, DataType::Float32)
               .has_value())
        continue;

      Stat st = timeOpGpu(
          rt,
          [&]() {
            auto in = rt.createTensor({s.N, s.C, s.H, s.W}, DataType::Float32, host.data());
            rt.ops().avgPool2d(in, 2, 2, 2, 2, 0, 0, vi);
          },
          warmup, iters);

      avgResults.push_back({vi, st});
    }
    for (size_t ri = 0; ri < avgResults.size(); ++ri) {
      const auto &r = avgResults[ri];
      json << "            {\"variant\": " << r.first << ", \"name\": \""
           << escapeJson(getAvgPool2DVariantName(r.first)) << "\""
           << ", \"median_us\": " << std::fixed << std::setprecision(4)
           << r.second.medianUs << "}";
      if (ri < avgResults.size() - 1)
        json << ",";
      json << "\n";
    }
    json << "          ]\n";

    json << "        }";
    if (si < shapes.size() - 1)
      json << ",";
    json << "\n";

    std::cerr << " done" << std::endl;
  }

  json << "      ]\n";
  json << "    }";
}

static void benchRegistry(Runtime &rt, int warmup, int iters, std::ostream &json) {
  const auto &cases = opregistry::allOpCases();
  json << "    \"Registry\": {\n";
  json << "      \"raw_data\": [\n";
  for (size_t ci = 0; ci < cases.size(); ci++) {
    const auto &c = cases[ci];
    std::cerr << "Registry " << c.name << " ..." << std::flush;
    Stat st = timeOpGpu(rt, [&]() { c.run(rt, -1); }, warmup, iters);
    json << "        {\"name\": \"" << escapeJson(c.name) << "\", \"family\": \""
         << escapeJson(c.family) << "\", \"median_us\": " << std::fixed
         << std::setprecision(4) << st.medianUs << "}";
    if (ci < cases.size() - 1) json << ",";
    json << "\n";
    std::cerr << " done" << std::endl;
  }
  json << "      ]\n";
  json << "    }";
}

// ===== Helpers for the sections below =====

// Emits one raw_data entry, handling comma separators via `first`.
static void emitEntry(std::ostream &json, bool &first,
                      const std::vector<uint32_t> &shape, const std::string &op,
                      const Stat &st) {
  if (!first)
    json << ",";
  first = false;
  json << "\n        {\"shape\": [";
  for (size_t i = 0; i < shape.size(); i++)
    json << (i ? ", " : "") << shape[i];
  json << "], \"op\": \"" << escapeJson(op) << "\", \"min_us\": " << std::fixed
       << std::setprecision(4) << st.minUs << ", \"median_us\": " << st.medianUs
       << ", \"mean_us\": " << st.meanUs << "}";
}

// Times one op variant with try/catch; logs and skips on failure so a single
// unsupported kernel never aborts the whole sweep.
static void benchEntry(Runtime &rt, int warmup, int iters, std::ostream &json,
                       bool &first, const std::vector<uint32_t> &shape,
                       const std::string &op, const std::function<void()> &issue) {
  try {
    Stat st = timeOpGpu(rt, issue, warmup, iters);
    emitEntry(json, first, shape, op, st);
  } catch (const std::exception &e) {
    std::cerr << " [skip " << op << ": " << e.what() << "]" << std::flush;
  }
}

// ===== Attention (decode, prefill, DiT) =====

static void benchAttention(Runtime &rt, int warmup, int iters, std::ostream &json) {
  struct Cfg {
    uint32_t nHeads, nKvHeads, headDim, seqLen;
  };
  // GQA group sizes from the model zoo (32/8: Llama-3 class, 9/3: Qwen4-exp
  // class), head dims 64/128, contexts 1K-32K.
  std::vector<Cfg> cfgs = {
      {32, 8, 128, 1024},
      {32, 8, 128, 4096},
      {32, 8, 128, 32768},
      {9, 3, 64, 4096},
      {32, 8, 64, 4096},
  };

  json << "    \"Attention\": {\n";
  json << "      \"raw_data\": [";
  bool first = true;

  for (const auto &c : cfgs) {
    const uint32_t qDim = c.nHeads * c.headDim;
    const uint32_t kvDim = c.nKvHeads * c.headDim;
    const uint32_t halfDim = c.headDim / 2;

    auto hostQ = randomFloats(qDim, 42);
    auto hostKV = randomFloats(c.seqLen * kvDim, 42);
    std::vector<uint32_t> params = {c.seqLen - 1, c.seqLen};
    auto hostCos = randomFloats(c.seqLen * halfDim, 7);
    auto hostSin = randomFloats(c.seqLen * halfDim, 7);

    std::cerr << "Attention H=" << c.nHeads << "/" << c.nKvHeads << " D="
              << c.headDim << " S=" << c.seqLen << " ..." << std::flush;

    const std::vector<uint32_t> shape = {c.nHeads, c.nKvHeads, c.headDim, c.seqLen};

    // Decode: single-token attention over the KV cache. The plain attention and
    // fused-attention shaders stage every score in a compile-time
    // sharedScores[MAX_SEQ_LEN=2048] array (no tiling), so they are only valid
    // for seqLen <= 2048; longer contexts go through the tiled split-K / batched
    // variants below. Guard instead of overflowing shared memory (an OOB shared
    // write faults with CUDA_ERROR_ILLEGAL_ADDRESS on CUDA; Vulkan silently
    // corrupts).
    if (c.seqLen <= 2048) {
      benchEntry(rt, warmup, iters, json, first, shape, "attention", [&]() {
        auto q = rt.createTensor({qDim}, DataType::Float32, hostQ.data());
        auto kc = rt.createTensor({c.seqLen, kvDim}, DataType::Float32, hostKV.data());
        auto vc = rt.createTensor({c.seqLen, kvDim}, DataType::Float32, hostKV.data());
        auto p = rt.createTensor({2}, DataType::UInt32, params.data());
        rt.ops().attention(q, kc, vc, p, c.nHeads, c.nKvHeads, c.headDim);
      });
    }

    benchEntry(rt, warmup, iters, json, first, shape, "attention_splitk", [&]() {
      auto q = rt.createTensor({qDim}, DataType::Float32, hostQ.data());
      auto kc = rt.createTensor({c.seqLen, kvDim}, DataType::Float32, hostKV.data());
      auto vc = rt.createTensor({c.seqLen, kvDim}, DataType::Float32, hostKV.data());
      auto p = rt.createTensor({2}, DataType::UInt32, params.data());
      rt.ops().attentionSplitK(q, kc, vc, p, c.nHeads, c.nKvHeads, c.headDim);
    });

    // Decode: RoPE + cache write + attention in one dispatch. Same MAX_SEQ_LEN
    // 2048 cap as the plain attention shader (see above).
    if (c.seqLen <= 2048) {
      benchEntry(rt, warmup, iters, json, first, shape, "fused_attention", [&]() {
        auto q = rt.createTensor({qDim}, DataType::Float32, hostQ.data());
        auto k = rt.createTensor({kvDim}, DataType::Float32, hostKV.data());
        auto v = rt.createTensor({kvDim}, DataType::Float32, hostKV.data());
        auto kc = rt.createTensor({c.seqLen, kvDim}, DataType::Float32, hostKV.data());
        auto vc = rt.createTensor({c.seqLen, kvDim}, DataType::Float32, hostKV.data());
        auto p = rt.createTensor({2}, DataType::UInt32, params.data());
        auto cos = rt.createTensor({c.seqLen * halfDim}, DataType::Float32, hostCos.data());
        auto sin = rt.createTensor({c.seqLen * halfDim}, DataType::Float32, hostSin.data());
        rt.ops().fusedAttention(q, k, v, kc, vc, p, cos, sin, c.nHeads, c.nKvHeads,
                                c.headDim);
      });
    }

    benchEntry(rt, warmup, iters, json, first, shape, "fused_rope_kv_write", [&]() {
      auto q = rt.createTensor({qDim}, DataType::Float32, hostQ.data());
      auto k = rt.createTensor({kvDim}, DataType::Float32, hostKV.data());
      auto v = rt.createTensor({kvDim}, DataType::Float32, hostKV.data());
      auto kc = rt.createTensor({c.seqLen, kvDim}, DataType::Float32, hostKV.data());
      auto vc = rt.createTensor({c.seqLen, kvDim}, DataType::Float32, hostKV.data());
      auto p = rt.createTensor({2}, DataType::UInt32, params.data());
      auto cos = rt.createTensor({c.seqLen * halfDim}, DataType::Float32, hostCos.data());
      auto sin = rt.createTensor({c.seqLen * halfDim}, DataType::Float32, hostSin.data());
      rt.ops().fusedRoPEKVWrite(q, k, v, p, cos, sin, kc, vc, c.headDim);
    });

    // Decode: plain cache write (the unfused path).
    benchEntry(rt, warmup, iters, json, first, shape, "cache_write", [&]() {
      auto k = rt.createTensor({kvDim}, DataType::Float32, hostKV.data());
      auto kc = rt.createTensor({c.seqLen, kvDim}, DataType::Float32, hostKV.data());
      auto p = rt.createTensor({2}, DataType::UInt32, params.data());
      rt.ops().cacheWrite(kc, k, p);
    });

    // Prefill: batched RoPE(K) + KV cache write, then batched attention over
    // the freshly written cache. N tokens, positions 0..N-1.
    const uint32_t N = std::min(c.seqLen, 512u);
    const uint32_t projStride = (qDim + 2 * kvDim + 3) & ~3u;
    auto hostFused = randomFloats(N * projStride, 42);
    std::vector<uint32_t> positions(N);
    std::iota(positions.begin(), positions.end(), 0);

    benchEntry(rt, warmup, iters, json, first,
               {c.nHeads, c.nKvHeads, c.headDim, N}, "batched_kv_write", [&]() {
                 auto fused = rt.createTensor({N, projStride}, DataType::Float32,
                                             hostFused.data());
                 auto kc = rt.createTensor({N, kvDim}, DataType::Float32);
                 auto vc = rt.createTensor({N, kvDim}, DataType::Float32);
                 auto pos = rt.createTensor({N}, DataType::UInt32, positions.data());
                 auto cos = rt.createTensor({c.seqLen * halfDim}, DataType::Float32,
                                           hostCos.data());
                 auto sin = rt.createTensor({c.seqLen * halfDim}, DataType::Float32,
                                           hostSin.data());
                 rt.ops().batchedKVCacheWrite(fused, fused, kc, vc, pos, cos, sin, N,
                                             c.nKvHeads, c.headDim, projStride,
                                             projStride, qDim, qDim + kvDim);
               });

    benchEntry(rt, warmup, iters, json, first,
               {c.nHeads, c.nKvHeads, c.headDim, N}, "batched_attention", [&]() {
                 auto fused = rt.createTensor({N, projStride}, DataType::Float32,
                                             hostFused.data());
                 auto kc = rt.createTensor({N, kvDim}, DataType::Float32, hostFused.data());
                 auto vc = rt.createTensor({N, kvDim}, DataType::Float32, hostFused.data());
                 auto pos = rt.createTensor({N}, DataType::UInt32, positions.data());
                 auto cos = rt.createTensor({c.seqLen * halfDim}, DataType::Float32,
                                           hostCos.data());
                 auto sin = rt.createTensor({c.seqLen * halfDim}, DataType::Float32,
                                           hostSin.data());
                 rt.ops().batchedAttentionReadCache(fused, kc, vc, pos, cos, sin, N,
                                                   c.nHeads, c.nKvHeads, c.headDim,
                                                   projStride, 0);
               });
  }

  // DiT attention: non-causal full attention, q [sq, D] vs k/v [skv, D].
  struct DitCfg {
    uint32_t sq, skv, nHeads, headDim;
  };
  std::vector<DitCfg> dits = {{512, 512, 8, 128}, {2048, 2048, 8, 128}};
  for (const auto &d : dits) {
    const uint32_t D = d.nHeads * d.headDim;
    auto hostQ = randomFloats(d.sq * D, 42);
    auto hostK = randomFloats(d.skv * D, 42);
    std::cerr << "DiTAttention sq=" << d.sq << " skv=" << d.skv << " ..." << std::flush;
    benchEntry(rt, warmup, iters, json, first,
               {d.sq, d.skv, d.nHeads, d.headDim}, "dit_attention", [&]() {
                 auto q = rt.createTensor({d.sq, D}, DataType::Float32, hostQ.data());
                 auto k = rt.createTensor({d.skv, D}, DataType::Float32, hostK.data());
                 auto v = rt.createTensor({d.skv, D}, DataType::Float32, hostK.data());
                 rt.ops().ditAttention(q, k, v, d.nHeads, d.headDim,
                                       1.0f / std::sqrt(static_cast<float>(d.headDim)));
               });
  }

  json << "\n      ]\n";
  json << "    }";
}

// ===== RoPE (decode applyRoPE, prefill batched, interleaved) =====

static void benchRoPE(Runtime &rt, int warmup, int iters, std::ostream &json) {
  const uint32_t seqLen = 4096;
  json << "    \"RoPE\": {\n";
  json << "      \"raw_data\": [";
  bool first = true;

  struct Cfg {
    uint32_t nHeads, headDim, rows;
  };
  // rows = tokens rotated per call (1 = decode step, 512 = prefill chunk).
  std::vector<Cfg> cfgs = {
      {32, 128, 1},
      {32, 128, 512},
      {9, 64, 512},
  };

  for (const auto &c : cfgs) {
    const uint32_t halfDim = c.headDim / 2;
    auto hostCos = randomFloats(seqLen * halfDim, 7);
    auto hostSin = randomFloats(seqLen * halfDim, 7);
    std::vector<uint32_t> params = {seqLen - 1, seqLen};

    std::cerr << "RoPE H=" << c.nHeads << " D=" << c.headDim << " rows=" << c.rows
              << " ..." << std::flush;

    // applyRoPE: per-token decode path, x [rows, headDim].
    auto hostX = randomFloats(c.rows * c.headDim, 42);
    benchEntry(rt, warmup, iters, json, first, {c.rows, c.headDim}, "apply_rope",
               [&]() {
                 auto x = rt.createTensor({c.rows, c.headDim}, DataType::Float32,
                                         hostX.data());
                 auto cos = rt.createTensor({seqLen * halfDim}, DataType::Float32,
                                           hostCos.data());
                 auto sin = rt.createTensor({seqLen * halfDim}, DataType::Float32,
                                           hostSin.data());
                 auto p = rt.createTensor({2}, DataType::UInt32, params.data());
                 rt.ops().applyRoPE(x, cos, sin, p, c.headDim);
               });

    // applyBatchedRoPE: prefill path over a fused QKV buffer, per-token
    // positions. inRowStride = qDim + 2*kvDim, rotating the Q slice.
    const uint32_t kvDim = (c.nHeads / 4) * c.headDim; // GQA 4:1 grouping
    const uint32_t qDim = c.nHeads * c.headDim;
    const uint32_t inRowStride = (qDim + 2 * kvDim + 3) & ~3u;
    const uint32_t N = c.rows ? c.rows : 1;
    auto hostFused = randomFloats(N * inRowStride, 42);
    std::vector<uint32_t> positions(N);
    std::iota(positions.begin(), positions.end(), 0);
    benchEntry(rt, warmup, iters, json, first, {N, qDim, c.headDim},
               "apply_batched_rope", [&]() {
                 auto x = rt.createTensor({N, inRowStride}, DataType::Float32,
                                         hostFused.data());
                 auto cos = rt.createTensor({seqLen * halfDim}, DataType::Float32,
                                           hostCos.data());
                 auto sin = rt.createTensor({seqLen * halfDim}, DataType::Float32,
                                           hostSin.data());
                 auto pos = rt.createTensor({N}, DataType::UInt32, positions.data());
                 rt.ops().applyBatchedRoPE(x, cos, sin, pos, N, qDim, inRowStride, 0,
                                           c.headDim);
               });
  }

  // applyRoPEInterleaved: Float32-only, cos/sin same shape as x.
  {
    const uint32_t rows = 256, cols = 256;
    auto hostX = randomFloats(rows * cols, 42);
    auto hostCos = randomFloats(rows * cols, 7);
    auto hostSin = randomFloats(rows * cols, 7);
    std::cerr << "RoPE interleaved " << rows << "x" << cols << " ..." << std::flush;
    benchEntry(rt, warmup, iters, json, first, {rows, cols},
               "apply_rope_interleaved", [&]() {
                 auto x = rt.createTensor({rows, cols}, DataType::Float32, hostX.data());
                 auto cos = rt.createTensor({rows, cols}, DataType::Float32, hostCos.data());
                 auto sin = rt.createTensor({rows, cols}, DataType::Float32, hostSin.data());
                 rt.ops().applyRoPEInterleaved(x, cos, sin);
               });
  }

  json << "\n      ]\n";
  json << "    }";
}

// ===== QGemM (quantize / quantized matmuls / transpose / split-K reduce) =====

static void benchQGemm(Runtime &rt, int warmup, int iters, std::ostream &json) {
  struct Shape {
    uint32_t M, K, N;
  };
  std::vector<Shape> shapes = {
      {1, 2048, 2048},    {1, 4096, 4096},
      {128, 2048, 2048},  {128, 4096, 4096},
  };

  json << "    \"QGemm\": {\n";
  json << "      \"raw_data\": [";
  bool first = true;

  for (const auto &s : shapes) {
    const uint32_t M = s.M, K = s.K, N = s.N;
    const uint32_t mPad = ((M + 127) / 128) * 128; // roundUp(M, 128)

    // Activation-side quantized buffers (Q8_0 activations for all three GEMMs).
    auto hostA = randomFloats(M * K, 42);
    std::vector<int8_t> aValues(M * K);
    for (size_t i = 0; i < aValues.size(); i++)
      aValues[i] = (int8_t)((i * 7 + 3) % 21 - 10);
    std::vector<float> aScales(2 * (K / 32) * mPad, 1.0f);

    // Q8_0 weights: values [N, K] Int8, scales [N, K/32] Float16.
    std::vector<int8_t> w8Values(N * K);
    for (size_t i = 0; i < w8Values.size(); i++)
      w8Values[i] = (int8_t)((i * 7 + 3) % 21 - 10);
    std::vector<uint16_t> w8Scales(N * (K / 32), 0x3C00); // half 1.0

    // Q4 weights: values [N, K/2] Int8, (sc, m) [N, 2*K/32] Int8,
    // (d, dmin) [N, 2*K/256] Float16.
    std::vector<int8_t> w4Values(N * (K / 2));
    for (size_t i = 0; i < w4Values.size(); i++)
      w4Values[i] = (int8_t)((i * 5 + 1) % 16 | (((uint8_t)((i * 3 + 2) % 16)) << 4));
    std::vector<int8_t> w4Scales(N * (2 * K / 32));
    for (size_t i = 0; i < w4Scales.size(); i++)
      w4Scales[i] = (int8_t)((i * 7 + 3) % 21 - 10);
    std::vector<uint16_t> w4Super(N * (2 * K / 256), 0x3C00);

    // Q6 weights: lo [N, K/2], hi [N, K/4], sc [N, K/16] Int8,
    // d [N, K/256] Float16.
    std::vector<int8_t> w6Lo(N * (K / 2));
    for (size_t i = 0; i < w6Lo.size(); i++)
      w6Lo[i] = (int8_t)((i * 5 + 1) % 16);
    std::vector<int8_t> w6Hi(N * (K / 4));
    for (size_t i = 0; i < w6Hi.size(); i++)
      w6Hi[i] = (int8_t)((i * 3 + 2) % 16);
    std::vector<int8_t> w6Sc(N * (K / 16));
    for (size_t i = 0; i < w6Sc.size(); i++)
      w6Sc[i] = (int8_t)((i * 7 + 3) % 21 - 10);
    std::vector<uint16_t> w6D(N * (K / 256), 0x3C00);

    auto hostW = randomFloats(K, 123); // rmsNormQ8 weight [K]

    std::cerr << "QGemm M=" << M << " K=" << K << " N=" << N << " ..." << std::flush;

    const std::vector<uint32_t> shape = {M, K, N};

    benchEntry(rt, warmup, iters, json, first, shape, "quantize_rows_q8", [&]() {
      auto x = rt.createTensor({M, K}, DataType::Float32, hostA.data());
      rt.ops().quantizeRowsQ8(x);
    });

    benchEntry(rt, warmup, iters, json, first, shape, "rms_norm_q8", [&]() {
      auto x = rt.createTensor({M, K}, DataType::Float32, hostA.data());
      auto w = rt.createTensor({K}, DataType::Float32, hostW.data());
      rt.ops().rmsNormQ8(x, w, 1e-5f);
    });

    benchEntry(rt, warmup, iters, json, first, shape, "matmul_q8_i8", [&]() {
      auto av = rt.createTensor({M, K}, DataType::Int8, aValues.data());
      auto as = rt.createTensor({2 * (K / 32), mPad}, DataType::Float32, aScales.data());
      auto wv = rt.createTensor({N, K}, DataType::Int8, w8Values.data());
      auto ws = rt.createTensor({N, K / 32}, DataType::Float16, w8Scales.data());
      rt.ops().matmulQ8I8(av, as, wv, ws, 0);
    });

    benchEntry(rt, warmup, iters, json, first, shape, "matmul_q4_nk", [&]() {
      auto av = rt.createTensor({M, K}, DataType::Int8, aValues.data());
      auto as = rt.createTensor({2 * (K / 32), mPad}, DataType::Float32, aScales.data());
      auto wv = rt.createTensor({N, K / 2}, DataType::Int8, w4Values.data());
      auto ws = rt.createTensor({N, 2 * K / 32}, DataType::Int8, w4Scales.data());
      auto su = rt.createTensor({N, 2 * K / 256}, DataType::Float16, w4Super.data());
      rt.ops().matmulQ4NK(av, as, wv, ws, su, 0);
    });

    benchEntry(rt, warmup, iters, json, first, shape, "matmul_q6_nk", [&]() {
      auto av = rt.createTensor({M, K}, DataType::Int8, aValues.data());
      auto as = rt.createTensor({2 * (K / 32), mPad}, DataType::Float32, aScales.data());
      auto lo = rt.createTensor({N, K / 2}, DataType::Int8, w6Lo.data());
      auto hi = rt.createTensor({N, K / 4}, DataType::Int8, w6Hi.data());
      auto sc = rt.createTensor({N, K / 16}, DataType::Int8, w6Sc.data());
      auto d = rt.createTensor({N, K / 256}, DataType::Float16, w6D.data());
      rt.ops().matmulQ6NK(av, as, lo, hi, sc, d, 0);
    });

    // Q4 nibble transpose: [N, K/2] -> [K, N/2].
    benchEntry(rt, warmup, iters, json, first, {N, K}, "transpose_q4", [&]() {
      auto packed = rt.createTensor({N, K / 2}, DataType::Int8, w4Values.data());
      rt.ops().transposeQ4(packed, N, K);
    });

    // Split-K second pass: sums `slices` partial [M, N] slabs.
    {
      const uint32_t slices = 8;
      const uint32_t ldp = ((N + 3) / 4) * 4;
      std::vector<float> partial(slices * M * ldp, 1.0f);
      benchEntry(rt, warmup, iters, json, first, {M, N}, "split_k_reduce", [&]() {
        auto p = rt.createTensor({slices * M, ldp}, DataType::Float32, partial.data());
        rt.ops().splitKReduce(p, slices, M, N, 0, {}, {}, 0);
      });
    }
  }

  json << "\n      ]\n";
  json << "    }";
}

// ===== Linear attention (SsmConv, GatedDeltaNet, HeadRMSNorm, SigmoidGateMul) =====

static void benchLinearAttention(Runtime &rt, int warmup, int iters, std::ostream &json) {
  json << "    \"LinearAttention\": {\n";
  json << "      \"raw_data\": [";
  bool first = true;

  // ssmConv: causal depthwise conv1d (kernel 4) + SiLU over N tokens.
  struct ConvCfg {
    uint32_t C, N;
  };
  std::vector<ConvCfg> convCfgs = {{512, 1}, {512, 128}, {2048, 1}, {2048, 128}};
  for (const auto &c : convCfgs) {
    auto hostX = randomFloats(c.N * c.C, 42);   // x [N, C], xStride = C
    auto hostW = randomFloats(c.C * 4, 7);     // weight [C, 4]
    auto hostState = randomFloats(3 * c.C, 7); // state [3, C]
    std::cerr << "SsmConv C=" << c.C << " N=" << c.N << " ..." << std::flush;
    benchEntry(rt, warmup, iters, json, first, {c.C, c.N}, "ssm_conv", [&]() {
      auto x = rt.createTensor({c.N, c.C}, DataType::Float32, hostX.data());
      auto w = rt.createTensor({c.C, 4}, DataType::Float32, hostW.data());
      auto st = rt.createTensor({3, c.C}, DataType::Float32, hostState.data());
      rt.ops().ssmConv(x, w, st, c.N, c.C, 0);
    });
  }

  // gatedDeltaNet: D=128 per head, nK=2 key heads, nV=4 value heads.
  // Layout mirrors the hybrid-mixer test: qkv [N, convDim], proj [N, projStride]
  // with zOff=0, betaOff=nV*D, alphaOff=betaOff+nV.
  {
    const uint32_t D = 128, nK = 2, nV = 4;
    const uint32_t convDim = 2 * nK * D + nV * D;
    const uint32_t projStride = nV * (D + 2);
    std::vector<uint32_t> ssma(nV, 0.1f), dtBias(nV, 0.0f);
    auto hostQkv = randomFloats(128 * convDim, 42);
    auto hostProj = randomFloats(128 * projStride, 7);
    auto hostNorm = randomFloats(D, 7);
    auto hostState = randomFloats(nV * D * D, 7);
    std::cerr << "GatedDeltaNet N=1/128 ..." << std::flush;
    for (uint32_t N : {1u, 128u}) {
      benchEntry(rt, warmup, iters, json, first, {N, convDim, projStride},
                 "gated_delta_net", [&]() {
                   auto qkv = rt.createTensor({N, convDim}, DataType::Float32,
                                             hostQkv.data());
                   auto proj = rt.createTensor({N, projStride}, DataType::Float32,
                                              hostProj.data());
                   auto a = rt.createTensor({nV}, DataType::Float32, ssma.data());
                   auto b = rt.createTensor({nV}, DataType::Float32, dtBias.data());
                   auto nw = rt.createTensor({D}, DataType::Float32, hostNorm.data());
                   auto st = rt.createTensor({nV, D, D}, DataType::Float32,
                                            hostState.data());
                   rt.ops().gatedDeltaNet(qkv, proj, a, b, nw, st, N, nK, nV,
                                          convDim, projStride, 0, nV * D,
                                          nV * D + nV, 1e-5f);
                 });
    }
  }

  // headRMSNorm: in-place per-head RMSNorm over nRows rows.
  {
    const uint32_t nHeads = 32, headDim = 128;
    const uint32_t rowStride = nHeads * headDim;
    auto hostW = randomFloats(headDim, 123);
    std::cerr << "HeadRMSNorm rows=1/128 ..." << std::flush;
    for (uint32_t rows : {1u, 128u}) {
      auto hostData = randomFloats(rows * rowStride, 42);
      benchEntry(rt, warmup, iters, json, first, {rows, rowStride}, "head_rms_norm",
                 [&]() {
                   auto data = rt.createTensor({rows, rowStride}, DataType::Float32,
                                              hostData.data());
                   auto w = rt.createTensor({headDim}, DataType::Float32, hostW.data());
                   rt.ops().headRMSNorm(data, w, rows, nHeads, headDim, rowStride, 0,
                                        1e-5f);
                 });
    }
  }

  // sigmoidGateMul: in-place data *= sigmoid(gate).
  {
    const uint32_t width = 4096;
    std::cerr << "SigmoidGateMul rows=1/128 ..." << std::flush;
    for (uint32_t rows : {1u, 128u}) {
      auto hostData = randomFloats(rows * width, 42);
      auto hostGate = randomFloats(rows * width, 7);
      benchEntry(rt, warmup, iters, json, first, {rows, width}, "sigmoid_gate_mul",
                 [&]() {
                   auto data = rt.createTensor({rows, width}, DataType::Float32,
                                              hostData.data());
                   auto gate = rt.createTensor({rows, width}, DataType::Float32,
                                              hostGate.data());
                   rt.ops().sigmoidGateMul(data, gate, rows, width, width, width, 0);
                 });
    }
  }

  json << "\n      ]\n";
  json << "    }";
}

// ===== Sampling (repetition penalty) =====

static void benchSampling(Runtime &rt, int warmup, int iters, std::ostream &json) {
  json << "    \"Sampling\": {\n";
  json << "      \"raw_data\": [";
  bool first = true;

  std::vector<uint32_t> vocabSizes = {32768, 151936};
  for (uint32_t V : vocabSizes) {
    for (uint32_t rows : {1u, 128u}) {
      auto hostLogits = randomFloats(rows * V, 42);
      auto hostPenalty = randomFloats(rows * V, 7);
      std::cerr << "RepetitionPenalty rows=" << rows << " V=" << V << " ..."
                << std::flush;
      benchEntry(rt, warmup, iters, json, first, {rows, V}, "repetition_penalty",
                 [&]() {
                   auto logits = rt.createTensor({rows, V}, DataType::Float32,
                                                hostLogits.data());
                   auto pen = rt.createTensor({rows, V}, DataType::Float32,
                                             hostPenalty.data());
                   rt.ops().repetitionPenalty(logits, pen);
                 });
    }
  }

  json << "\n      ]\n";
  json << "    }";
}

// ===== Cast (Float32 <-> Float16) =====

static void benchCast(Runtime &rt, int warmup, int iters, std::ostream &json) {
  json << "    \"Cast\": {\n";
  json << "      \"raw_data\": [";
  bool first = true;

  std::vector<uint32_t> sizes = {1 << 16, 1 << 20, 1 << 22};
  for (uint32_t N : sizes) {
    auto hostF32 = randomFloats(N, 42);
    std::vector<uint16_t> hostF16(N, 0x3C00); // half 1.0
    std::cerr << "Cast N=" << N << " ..." << std::flush;
    benchEntry(rt, warmup, iters, json, first, {N}, "cast_f32_to_f16", [&]() {
      auto x = rt.createTensor({N}, DataType::Float32, hostF32.data());
      rt.ops().cast(x, DataType::Float16);
    });
    benchEntry(rt, warmup, iters, json, first, {N}, "cast_f16_to_f32", [&]() {
      auto x = rt.createTensor({N}, DataType::Float16, hostF16.data());
      rt.ops().cast(x, DataType::Float32);
    });
  }

  json << "\n      ]\n";
  json << "    }";
}

// ===== Memory (expand broadcast) =====

static void benchMemory(Runtime &rt, int warmup, int iters, std::ostream &json) {
  json << "    \"Memory\": {\n";
  json << "      \"raw_data\": [";
  bool first = true;

  struct Shape {
    uint32_t rows, cols;
  };
  std::vector<Shape> shapes = {{1024, 2048}, {4096, 4096}};
  for (const auto &s : shapes) {
    auto hostA = randomFloats(s.cols, 42);
    std::cerr << "Expand " << s.rows << "x" << s.cols << " ..." << std::flush;
    benchEntry(rt, warmup, iters, json, first, {s.rows, s.cols}, "expand", [&]() {
      auto a = rt.createTensor({1, s.cols}, DataType::Float32, hostA.data());
      rt.ops().expand(a, {s.rows, s.cols});
    });
  }

  json << "\n      ]\n";
  json << "    }";
}

// ===== Qwen4-exp building blocks (hcNorm, MoE route, copy/stage, argmax) =====

static void benchQwen4(Runtime &rt, int warmup, int iters, std::ostream &json) {
  json << "    \"Qwen4\": {\n";
  json << "      \"raw_data\": [";
  bool first = true;
  auto &ops = rt.ops();
  auto &store = rt.store();

  // hcNorm: hyper-connection residual update + grouped RMSNorm over T tokens
  // of hc streams of D floats.
  {
    const uint32_t hc = 4;
    std::cerr << "Qw4HcNorm T=1/128 D=2048 hc=4 ..." << std::flush;
    for (uint32_t T : {1u, 128u}) {
      const uint32_t D = 2048;
      auto hostRes = randomFloats(T * hc * D, 42);
      auto hostW = randomFloats(hc * D, 7);
      auto hostOut = randomFloats(T * D, 7);
      auto hostInj = randomFloats(T * hc, 7);
      auto hostXn = randomFloats(T * hc * D, 7);
      benchEntry(rt, warmup, iters, json, first, {T, hc, D}, "qw4_hc_norm", [&]() {
        auto res = rt.createTensor({T, hc * D}, DataType::Float32, hostRes.data());
        auto w = rt.createTensor({hc * D}, DataType::Float32, hostW.data());
        auto xn = rt.createTensor({T, hc * D}, DataType::Float32, hostXn.data());
        auto out = rt.createTensor({T, D}, DataType::Float32, hostOut.data());
        auto inj = rt.createTensor({T, hc}, DataType::Float32, hostInj.data());
        qw4::hcNorm(ops, store, res, w, xn, out, inj, T, hc, D, hc * D, hc * D, D,
                    hc, 0, true, true, 1e-5f);
      });
    }
  }

  // moeRoute: top-K expert routing over T tokens.
  {
    const uint32_t nExp = 128, topK = 8, slots = 8;
    std::cerr << "Qw4MoeRoute T=1/128 nExp=128 ..." << std::flush;
    for (uint32_t T : {1u, 128u}) {
      auto hostLogits = randomFloats(T * nExp, 42);
      std::vector<uint32_t> ids(T * slots, 0);
      std::vector<float> wts(T * slots, 0.0f);
      benchEntry(rt, warmup, iters, json, first, {T, nExp}, "qw4_moe_route", [&]() {
        auto logits = rt.createTensor({T, nExp}, DataType::Float32, hostLogits.data());
        auto idsT = rt.createTensor({T, slots}, DataType::UInt32, ids.data());
        auto wtsT = rt.createTensor({T, slots}, DataType::Float32, wts.data());
        qw4::moeRoute(ops, store, logits, idsT, wtsT, T, nExp, topK, nExp, slots, 0);
      });
    }
  }

  // siluCols: out[t][i] = silu(src[t * srcStride + i]) for i < n.
  {
    std::cerr << "Qw4SiluCols T=1/128 n=4096 ..." << std::flush;
    for (uint32_t T : {1u, 128u}) {
      const uint32_t n = 4096;
      auto hostSrc = randomFloats(T * n, 42);
      benchEntry(rt, warmup, iters, json, first, {T, n}, "qw4_silu_cols", [&]() {
        auto src = rt.createTensor({T, n}, DataType::Float32, hostSrc.data());
        auto out = rt.createTensor({T, n}, DataType::Float32);
        qw4::siluCols(ops, store, src, out, T, n, n, n);
      });
    }
  }

  // argmaxRows: out[r] = argmax of x[r][0, n).
  {
    std::cerr << "Qw4ArgmaxRows rows=1/128 n=4096 ..." << std::flush;
    for (uint32_t rows : {1u, 128u}) {
      const uint32_t n = 4096;
      auto hostX = randomFloats(rows * n, 42);
      benchEntry(rt, warmup, iters, json, first, {rows, n}, "qw4_argmax_rows", [&]() {
        auto x = rt.createTensor({rows, n}, DataType::Float32, hostX.data());
        auto out = rt.createTensor({rows}, DataType::UInt32);
        qw4::argmaxRows(ops, store, x, out, rows, n, n);
      });
    }
  }

  // copy: dst[dstOff + i] = src[srcOff + r * rowStride + i].
  {
    const uint32_t n = 1u << 20;
    auto hostSrc = randomFloats(n, 42);
    std::cerr << "Qw4Copy n=1M ..." << std::flush;
    benchEntry(rt, warmup, iters, json, first, {n}, "qw4_copy", [&]() {
      auto src = rt.createTensor({n}, DataType::Float32, hostSrc.data());
      auto dst = rt.createTensor({n}, DataType::Float32);
      qw4::copy(ops, store, src, dst, n, 0, 0, {}, 0);
    });
  }

  // stage: bulk byte copy (host-resident expert staging path).
  {
    const size_t bytes = 1u << 20;
    auto hostSrc = randomFloats(bytes / sizeof(float), 42);
    std::cerr << "Qw4Stage bytes=1M ..." << std::flush;
    benchEntry(rt, warmup, iters, json, first, {bytes}, "qw4_stage", [&]() {
      auto src = rt.createTensor({bytes / sizeof(float)}, DataType::Float32,
                                 hostSrc.data());
      auto dst = rt.createTensor({bytes / sizeof(float)}, DataType::Float32);
      qw4::stage(ops, store, src, dst, bytes, 0);
    });
  }

  json << "\n      ]\n";
  json << "    }";
}

int main(int argc, char **argv) {
  // Silence the Vulkan per-dispatch [GPU Profile] stderr log; op_bench reads GPU
  // timings via Runtime::lastDispatchTimings() instead.
  setenv("CUT_PROFILE_QUIET", "1", 1);

  std::string backendStr = "vulkan";
  int warmup = 5;
  int iters = 20;
  std::string outputPath = "op_bench.json";

  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];
    if (arg == "--backend" && i + 1 < argc) {
      backendStr = argv[++i];
    } else if (arg == "--warmup" && i + 1 < argc) {
      warmup = std::atoi(argv[++i]);
    } else if (arg == "--iters" && i + 1 < argc) {
      iters = std::atoi(argv[++i]);
    } else if (arg == "--out" && i + 1 < argc) {
      outputPath = argv[++i];
    }
  }

  Runtime runtime;
  BackendType backend =
      (backendStr == "cuda") ? BackendType::CUDA : BackendType::Vulkan;

  if (backend == BackendType::CUDA && !runtime.isCudaAvailable()) {
    std::cerr << "CUDA backend unavailable (build with -DENABLE_CUDA_BACKEND=ON)\n";
    return 1;
  }
  if (backend == BackendType::Vulkan && !runtime.isVulkanAvailable()) {
    std::cerr << "Vulkan backend unavailable\n";
    return 1;
  }

  runtime.init(backend);
  runtime.setProfilingEnabled(true);

  std::ofstream outFile(outputPath);
  if (!outFile) {
    std::cerr << "Error: cannot open " << outputPath << " for writing"
              << std::endl;
    return 1;
  }

  outFile << "{\n";
  outFile << "  \"backend\": \"" << backendStr << "\",\n";
  outFile << "  \"warmup\": " << warmup << ",\n";
  outFile << "  \"iters\": " << iters << ",\n";
  outFile << "  \"operators\": {\n";

  benchMatMul(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchTranspose(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchElementwise(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchReduce(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchSoftmax(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchRMSNorm(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchQuantMatMul(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchConv2d(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchPool(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchRegistry(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchAttention(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchRoPE(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchQGemm(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchLinearAttention(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchSampling(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchCast(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchMemory(runtime, warmup, iters, outFile);
  outFile << ",\n";
  benchQwen4(runtime, warmup, iters, outFile);

  outFile << "\n  }\n";
  outFile << "}\n";
  outFile.close();

  std::cerr << "Wrote " << outputPath << std::endl;

  runtime.shutdown();
  return 0;
}
