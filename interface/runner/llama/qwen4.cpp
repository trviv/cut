// Qwen4 MoE (GGUF arch "qwen4exp") for the llama runner.
//
// Per layer, the residual is hc parallel streams of dim floats (the
// "hyper-connections"). Two mixers per layer each RMS-normalize the streams,
// project them to a low-rank code (plus hc "inject" scalars), expand that to
// per-element stream gates and collapse the gated streams into the one
// [dim] input of a block: first the token mixer (Gated DeltaNet with a
// sigmoid output gate, or gated attention every 4th layer), then a 256-expert
// top-8 MoE with a sigmoid-gated shared expert. Each block's output is added
// back to every stream, scaled by 2*sigmoid(inject). One layer also adds a
// PLE n-gram hash embedding (gathered on the host from a 13 GB table that
// stays in the mapped file). There is no final norm: a last mixer feeds the
// LM head. Reference: llama.cpp src/models/qwen4exp.cpp.

#include "qwen4.h"

#include "OpNode.h"
#include "Operations.h"
#include "Runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace gguf {

Qwen4State::~Qwen4State() {
  if (pleWarm.joinable())
    pleWarm.join();
  if (mapBase)
    munmap(mapBase, mapLen);
}

namespace {

uint32_t roundUp4(uint32_t v) { return (v + 3) & ~3u; }
uint32_t roundUpTo(uint32_t v, uint32_t m) { return (v + m - 1) / m * m; }

// Bytes a tensor of this shape occupies (innermost dimension padded to 4).
uint64_t allocBytes(const std::vector<uint32_t> &shape, cut::DataType dt) {
  uint64_t n = 1;
  for (size_t i = 0; i + 1 < shape.size(); ++i)
    n *= shape[i];
  n *= roundUp4(shape.back());
  const uint64_t es = dt == cut::DataType::Int8      ? 1
                      : dt == cut::DataType::Float16 ? 2
                                                     : 4;
  return n * es;
}

// Integer metadata arrays come in several widths depending on the writer.
std::vector<uint64_t> metaU64s(const Metadata &meta, const std::string &key) {
  std::vector<uint64_t> out;
  if (!meta.has(key))
    return out;
  const auto &v = meta.get(key);
  if (auto *a = std::get_if<std::vector<uint64_t>>(&v))
    return *a;
  if (auto *a = std::get_if<std::vector<int64_t>>(&v))
    for (auto x : *a)
      out.push_back(static_cast<uint64_t>(x));
  if (auto *a = std::get_if<std::vector<uint32_t>>(&v))
    for (auto x : *a)
      out.push_back(x);
  if (auto *a = std::get_if<std::vector<int32_t>>(&v))
    for (auto x : *a)
      out.push_back(static_cast<uint64_t>(static_cast<int64_t>(x)));
  return out;
}

uint32_t metaU32(const Metadata &meta, const std::string &key, uint32_t def) {
  if (!meta.has(key))
    return def;
  const auto &v = meta.get(key);
  if (auto *a = std::get_if<uint32_t>(&v))
    return *a;
  if (auto *a = std::get_if<int32_t>(&v))
    return static_cast<uint32_t>(*a);
  if (auto *a = std::get_if<uint64_t>(&v))
    return static_cast<uint32_t>(*a);
  if (auto *a = std::get_if<int64_t>(&v))
    return static_cast<uint32_t>(*a);
  return def;
}

// GGML Q5_0 block: fp16 d, 32 high bits, 16 bytes of low nibbles.
void dequantQ5_0Row(const uint8_t *src, uint32_t n, float *out) {
  for (uint32_t b = 0; b < n / 32; ++b, src += 22) {
    uint16_t dh;
    std::memcpy(&dh, src, 2);
    uint32_t qh;
    std::memcpy(&qh, src + 2, 4);
    const float d = f16ToF32(dh);
    const uint8_t *qs = src + 6;
    float *y = out + b * 32;
    for (uint32_t j = 0; j < 16; ++j) {
      const uint8_t xh0 = ((qh >> j) << 4) & 0x10;
      const uint8_t xh1 = (qh >> (j + 12)) & 0x10;
      y[j] = static_cast<float>(((qs[j] & 0x0F) | xh0) - 16) * d;
      y[j + 16] = static_cast<float>(((qs[j] >> 4) | xh1) - 16) * d;
    }
  }
}

bool pipelined() {
  static const bool off = std::getenv("CUT_PREFILL_ONE_SUBMIT") != nullptr;
  return !off;
}

} // namespace

// ============================================================================
// Loading
// ============================================================================

WeightHandle LlamaModel::uploadNK(const GGUFReader &reader,
                                  const std::string &name, size_t deviceId) {
  const auto &info = reader.get_tensor_info(name);
  const uint32_t K = static_cast<uint32_t>(info.dimensions[0]);
  uint32_t N = 1;
  for (size_t i = 1; i < info.dimensions.size(); ++i)
    N *= static_cast<uint32_t>(info.dimensions[i]);
  if (info.type == GGMLType::Q4_K) {
    std::vector<uint8_t> values, scaleMin;
    std::vector<uint16_t> superDm;
    if (requantizeQ4KToNK(reader.read_tensor_raw(name), N, K, values, scaleMin,
                          superDm)) {
      WeightHandle wh;
      wh.qValues = runtime_->createTensor({N, K / 2}, cut::DataType::Int8,
                                          values.data(), false, deviceId);
      wh.qScales = runtime_->createTensor({N, 2 * (K / 32)}, cut::DataType::Int8,
                                          scaleMin.data(), false, deviceId);
      wh.qSuper = runtime_->createTensor({N, 2 * (K / 256)},
                                         cut::DataType::Float16, superDm.data(),
                                         false, deviceId);
      wh.qCols = K;
      wh.quantType = WeightHandle::QuantType::Q4_NK;
      return wh;
    }
  }
  if (info.type == GGMLType::Q6_K) {
    WeightHandle q6 = uploadQ6NK(reader.read_tensor_raw(name), N, K, deviceId);
    if (q6.isQ6NK())
      return q6;
  }
  return uploadWeightMaybeQuantized(reader, name, N, K, deviceId);
}

// A small weight [N rows, K] as a plain fp16 [K, N] matrix (the generic
// matmul's pre-transposed layout); for formats with no quantized path.
static WeightHandle plainF16TImpl(cut::Runtime &rt, const GGUFReader &reader,
                                  const std::string &name, size_t dev) {
  const auto &info = reader.get_tensor_info(name);
  const uint32_t K = static_cast<uint32_t>(info.dimensions[0]);
  const uint32_t N = static_cast<uint32_t>(info.dimensions[1]);
  auto w = reader.read_tensor_f32(name);
  std::vector<uint16_t> t(static_cast<size_t>(K) * N);
  for (uint32_t n = 0; n < N; ++n)
    for (uint32_t k = 0; k < K; ++k)
      t[static_cast<size_t>(k) * N + n] = f32ToF16(w[static_cast<size_t>(n) * K + k]);
  WeightHandle wh;
  wh.handle = rt.createTensor({K, N}, cut::DataType::Float16, t.data(), false, dev);
  return wh;
}

void LlamaModel::loadQwen4(const GGUFReader &reader) {
  auto plainF16T = [&](const GGUFReader &r, const std::string &name,
                       size_t d) { return plainF16TImpl(*runtime_, r, name, d); };
  const auto &meta = reader.metadata();
  const std::string pre = "qwen4exp.";
  q4_ = std::make_unique<Qwen4State>();
  auto &S = *q4_;
  S.hc = metaU32(meta, pre + "hyper_connection.count", 4);
  S.lowRank = metaU32(meta, pre + "hyper_connection.low_rank", 256);
  S.nExp = metaU32(meta, pre + "expert_count", 256);
  S.topK = metaU32(meta, pre + "expert_used_count", 8);
  S.ffExp = metaU32(meta, pre + "expert_feed_forward_length", 512);
  S.idxHeads = metaU32(meta, pre + "attention.indexer.head_count", 4);
  S.idxDim = metaU32(meta, pre + "attention.indexer.key_length", 128);
  S.topBlocks = metaU32(meta, pre + "attention.indexer.top_k", 2048);
  {
    // QSA pools blocks of compress_ratio cells and keeps top_k / ratio of them.
    uint32_t ratio = 0;
    for (auto r : metaU64s(meta, pre + "attention.compress_ratios"))
      if (r)
        ratio = static_cast<uint32_t>(r);
    S.kpool = ratio ? ratio : 4;
    S.topBlocks /= S.kpool;
  }
  if (const char *e = std::getenv("CUT_QW4_KV_BITS"))
    S.kvBits = static_cast<uint32_t>(std::atoi(e));
  S.rope.dims = config_.rope_dim;
  S.rope.log2Base = std::log2(config_.rope_freq_base);
  if (S.kpool != 4 || S.idxDim != 128 || S.topBlocks > 512 ||
      (S.kvBits != 4 && S.kvBits != 8) || config_.head_dim != 256 ||
      config_.n_heads != 8 * config_.n_kv_heads) {
    throw std::runtime_error("qwen4exp: unsupported QSA / attention geometry");
  }
  const uint32_t D = config_.dim, HC = S.hc, HD = HC * D;
  const size_t dev = firstDevice_;
  // The qwen4 kernels are native CUDA (int8 tensor cores); elsewhere only
  // their slow HLSL reference versions exist.
  if (!runtime_->store(dev).caps().int8Mma) {
    throw std::runtime_error(
        "qwen4exp needs the CUDA backend on an sm_80+ GPU (e.g. "
        "CUT_DEVICES=cuda:0)");
  }
  if (config_.n_kv_heads == 0 || D % 512 != 0 || S.lowRank % 4 != 0 ||
      S.ffExp % 256 != 0) {
    throw std::runtime_error("qwen4exp: unsupported geometry");
  }
  for (uint32_t i = 1; i < config_.n_layers; ++i) {
    if (layerDevice_[i] != dev)
      throw std::runtime_error("qwen4exp: multi-device placement unsupported");
  }

  // PLE metadata.
  {
    auto layers = metaU64s(meta, pre + "ple.layers");
    if (layers.size() == 1) {
      S.pleLayer = static_cast<uint32_t>(layers[0]);
      S.pleNgram = metaU32(meta, pre + "ple.ngram_size", 0);
      S.pleHeadsPer = metaU32(meta, pre + "ple.heads_per_ngram", 0);
      S.pleConvK = metaU32(meta, pre + "ple.conv_kernel", 0);
      S.pleEos = static_cast<int>(metaU32(meta, pre + "ple.eos_token_id", 0));
      S.pleHeadDim = metaU32(meta, pre + "embedding_length_per_layer_input", 0);
      S.pleMult = metaU64s(meta, pre + "ple.layer_multipliers");
      S.pleOff = metaU64s(meta, pre + "ple.head_offsets");
      S.pleVocab = metaU64s(meta, pre + "ple.head_vocab_sizes");
      if (S.pleNgram < 2 || S.pleMult.size() < S.pleNgram ||
          S.pleOff.size() < S.pleHeads() || S.pleVocab.size() < S.pleHeads() ||
          S.pleHeads() * S.pleHeadDim != D || S.pleHist() > 16) {
        throw std::runtime_error("qwen4exp: unsupported PLE configuration");
      }
    } else if (!layers.empty()) {
      throw std::runtime_error("qwen4exp: only one PLE layer is supported");
    }
  }
  std::cout << "qwen4exp: hc " << HC << " x " << D << " (low rank "
            << S.lowRank << "), experts " << S.nExp << " top-" << S.topK
            << " + shared, ffn " << S.ffExp << ", PLE layer "
            << static_cast<int>(S.pleLayer) << "\n";

  const float invHc = 1.0f / static_cast<float>(HC);
  auto scaledVector = [&](const std::string &name, float scale) {
    auto w = reader.read_tensor_f32(name);
    for (auto &x : w)
      x *= scale;
    return uploadVector(w, dev);
  };
  auto rawConcat = [&](const std::string &a, const std::string &b) {
    auto ra = reader.read_tensor_raw(a);
    auto rb = reader.read_tensor_raw(b);
    ra.insert(ra.end(), rb.begin(), rb.end());
    return ra;
  };
  // Expert stacks of layers that do not fit in VRAM live in pinned host
  // memory, mapped into the device (the kernels read them over PCIe).
  auto upload = [&](const std::vector<uint32_t> &shape, cut::DataType dt,
                    const void *data, bool host) {
    return host ? runtime_->createTensorMapped(shape, dt, data, dev,
                                               /*preferHost=*/true)
                : runtime_->createTensor(shape, dt, data, false, dev);
  };
  auto stackedQ4 = [&](const std::string &exps, const std::string &sh,
                       uint32_t N, uint32_t K, bool host) {
    std::vector<uint8_t> values, scaleMin;
    std::vector<uint16_t> superDm;
    if (!requantizeQ4KToNK(rawConcat(exps, sh), N, K, values, scaleMin, superDm))
      throw std::runtime_error("qwen4exp: cannot re-encode " + exps);
    cut::qw4::MoeQ4 w;
    w.values = upload({N, K / 2}, cut::DataType::Int8, values.data(), host);
    w.scales = upload({N, 2 * (K / 32)}, cut::DataType::Int8, scaleMin.data(), host);
    w.super = upload({N, 2 * (K / 256)}, cut::DataType::Float16, superDm.data(), host);
    return w;
  };
  auto stackedQ6 = [&](const std::string &exps, const std::string &sh,
                       uint32_t N, uint32_t K, bool host) {
    std::vector<uint8_t> lo, hi, sc;
    std::vector<uint16_t> d;
    if (!requantizeQ6KToNK(rawConcat(exps, sh), N, K, lo, hi, sc, d))
      throw std::runtime_error("qwen4exp: cannot re-encode " + exps);
    cut::qw4::MoeQ6 w;
    w.lo = upload({N, K / 2}, cut::DataType::Int8, lo.data(), host);
    w.hi = upload({N, K / 4}, cut::DataType::Int8, hi.data(), host);
    w.sc = upload({N, K / 16}, cut::DataType::Int8, sc.data(), host);
    w.d = upload({N, K / 256}, cut::DataType::Float16, d.data(), host);
    return w;
  };

  // VRAM plan: expert stacks (sized exactly), the other weights (measured,
  // ~2.6 GB), the QSA KV cache + pooled keys for max_seq_len positions, and
  // a reserve for prefill activations / scratch / the CUDA context. Layers
  // whose experts do not fit move to host memory, last layers first.
  // CUT_QW4_HOST_EXPERT_LAYERS=<n> overrides the count. The MTP head, when
  // loaded, stays in VRAM (it runs for every drafted token).
  if (const char *e = std::getenv("CUT_QW4_MTP"))
    S.mtp.nDraft = static_cast<uint32_t>(std::atoi(e));
  if (S.mtp.nDraft &&
      metaU32(meta, pre + "nextn_predict_layers", 0) == 0)
    throw std::runtime_error("qwen4exp: CUT_QW4_MTP needs a file with an MTP head");
  if (S.mtp.nDraft > 7)
    throw std::runtime_error("qwen4exp: CUT_QW4_MTP drafts at most 7 tokens");
  const uint32_t nTotE = S.nExp + 1;
  auto q4nkBytes = [](uint64_t N, uint64_t K) {
    return N * (K / 2) + N * ((2 * K / 32 + 3) / 4 * 4) + N * ((2 * K / 256 + 3) / 4 * 4) * 2;
  };
  auto q6nkBytes = [](uint64_t N, uint64_t K) {
    return N * (K / 2) + N * (K / 4) + N * ((K / 16 + 3) / 4 * 4) + N * ((K / 256 + 3) / 4 * 4) * 2;
  };
  const uint32_t nPlan = config_.n_layers + (S.mtp.nDraft ? 1 : 0);
  std::vector<uint64_t> expertBytes(nPlan);
  uint64_t expertTotal = 0;
  for (uint32_t i = 0; i < nPlan; ++i) {
    const auto &di = reader.get_tensor_info("blk." + std::to_string(i) + ".ffn_down_exps.weight");
    expertBytes[i] = 2 * q4nkBytes(uint64_t(nTotE) * S.ffExp, D) +
                     (di.type == GGMLType::Q6_K ? q6nkBytes(uint64_t(nTotE) * D, S.ffExp)
                                                : q4nkBytes(uint64_t(nTotE) * D, S.ffExp));
    expertTotal += expertBytes[i];
  }
  uint32_t nAttn = 0;
  for (uint32_t i = 0; i < nPlan; ++i)
    nAttn += reader.has_tensor("blk." + std::to_string(i) + ".attn_q.weight");
  // Per position and attention layer: K and V values + fp16 scale per 32,
  // and a pooled fp16 indexer key per kpool positions.
  const uint64_t hdAll = uint64_t(config_.n_kv_heads) * config_.head_dim;
  const uint64_t perPos = 2 * (hdAll * S.kvBits / 8 + hdAll / 32 * 2) +
                          uint64_t(S.idxDim) * 2 / S.kpool;
  const uint64_t kvTotal = perPos * config_.max_seq_len * nAttn;
  // Measured on a 3090 (2048-token prefill chunks): ~2.55 GB of non-expert
  // weights and buffers, ~1.45 GB of prefill activations + CUDA context,
  // plus the indexer score scratch (<= 256 MB, CUT_QW4_SCORE_MB).
  const uint64_t scoreScratch =
      std::min<uint64_t>(uint64_t(256) << 20,
                         uint64_t(2048) * (config_.max_seq_len / S.kpool) * 4);
  // The MTP head adds its non-expert weights and the buffers its recorded
  // draft / verify / replay command buffers keep (one layer more than
  // without it did not fit at 128K-256K on a 24 GB card; ~0.6 GB).
  const uint64_t otherBytes = (uint64_t(2600) + (S.mtp.nDraft ? 600 : 0)) << 20;
  const uint64_t reserve = (uint64_t(1450) << 20) + scoreScratch;
  const uint64_t vram = runtime_->deviceTotalMemoryBytes(dev);
  // Prefill stages a host layer's stacks into VRAM, one matrix and a range
  // of experts at a time (CUT_QW4_STAGE=0: the GEMMs read them over PCIe,
  // ~5 GB/s against ~17 for the bulk copy). The staging buffer holds
  // CUT_QW4_STAGE_PARTS (default 4) -th of the largest stack; each tensor is
  // 256-aligned within it.
  static const bool kStage = [] {
    const char *e = std::getenv("CUT_QW4_STAGE");
    return !(e && std::atoi(e) == 0);
  }();
  static const uint32_t kStageParts = [] {
    const char *e = std::getenv("CUT_QW4_STAGE_PARTS");
    return static_cast<uint32_t>(std::max(1, e ? std::atoi(e) : 4));
  }();
  const uint32_t nTotS = (S.nExp + 1 + kStageParts - 1) / kStageParts;
  S.stageExperts = nTotS;
  struct StageLayout {
    uint64_t off = 0;
    uint64_t take(uint64_t bytes) {
      const uint64_t o = off;
      off = (off + bytes + 255) / 256 * 256;
      return o;
    }
  };
  const uint32_t F = S.ffExp;
  const std::vector<uint32_t> gvShape{nTotS * F, D / 2},
      gsShape{nTotS * F, 2 * (D / 32)}, gdShape{nTotS * F, 2 * (D / 256)};
  const std::vector<uint32_t> d4v{nTotS * D, F / 2}, d4s{nTotS * D, 2 * (F / 32)},
      d4d{nTotS * D, 2 * (F / 256)};
  const std::vector<uint32_t> d6lo{nTotS * D, F / 2}, d6hi{nTotS * D, F / 4},
      d6sc{nTotS * D, F / 16}, d6d{nTotS * D, F / 256};
  uint64_t stageBytes = 0;
  {
    StageLayout gu, q4, q6;
    gu.take(allocBytes(gvShape, cut::DataType::Int8));
    gu.take(allocBytes(gsShape, cut::DataType::Int8));
    gu.take(allocBytes(gdShape, cut::DataType::Float16));
    q4.take(allocBytes(d4v, cut::DataType::Int8));
    q4.take(allocBytes(d4s, cut::DataType::Int8));
    q4.take(allocBytes(d4d, cut::DataType::Float16));
    q6.take(allocBytes(d6lo, cut::DataType::Int8));
    q6.take(allocBytes(d6hi, cut::DataType::Int8));
    q6.take(allocBytes(d6sc, cut::DataType::Int8));
    q6.take(allocBytes(d6d, cut::DataType::Float16));
    stageBytes = std::max({gu.off, q4.off, q6.off});
  }
  std::vector<uint8_t> hostExperts(config_.n_layers, 0);
  uint32_t nHost = 0;
  {
    if (const char *e = std::getenv("CUT_QW4_HOST_EXPERT_LAYERS")) {
      nHost = std::min<uint32_t>(config_.n_layers, std::atoi(e));
    } else {
      uint64_t need = expertTotal + otherBytes + kvTotal + reserve;
      for (uint32_t i = config_.n_layers; i-- > 0 && need > vram;) {  // trunk only
        need -= expertBytes[i];
        if (nHost++ == 0 && kStage)
          need += stageBytes;
      }
    }
    for (uint32_t k = 0; k < nHost; ++k)
      hostExperts[config_.n_layers - 1 - k] = 1;
    std::cout << "qwen4exp: VRAM plan: experts " << (expertTotal >> 20)
              << " MiB, KV + indexer " << (kvTotal >> 20) << " MiB (of "
              << (vram >> 20) << " MiB); expert stacks of " << nHost
              << " layer(s) in host memory"
              << (nHost && kStage ? " (staged into VRAM for prefill)" : "")
              << "\n";
  }
  if (nHost && kStage) {
    auto &store = runtime_->store(dev);
    S.stageBuf = store.createTensorEmpty(
        {static_cast<uint32_t>(stageBytes)}, cut::DataType::Int8);
    StageLayout lay;
    auto view = [&](const std::vector<uint32_t> &shape, cut::DataType dt) {
      return store.createTensorView(S.stageBuf, lay.take(allocBytes(shape, dt)),
                                    shape, dt);
    };
    S.stageGateUp.values = view(gvShape, cut::DataType::Int8);
    S.stageGateUp.scales = view(gsShape, cut::DataType::Int8);
    S.stageGateUp.super = view(gdShape, cut::DataType::Float16);
    lay.off = 0;
    S.stageDownQ4.values = view(d4v, cut::DataType::Int8);
    S.stageDownQ4.scales = view(d4s, cut::DataType::Int8);
    S.stageDownQ4.super = view(d4d, cut::DataType::Float16);
    lay.off = 0;
    S.stageDownQ6.lo = view(d6lo, cut::DataType::Int8);
    S.stageDownQ6.hi = view(d6hi, cut::DataType::Int8);
    S.stageDownQ6.sc = view(d6sc, cut::DataType::Int8);
    S.stageDownQ6.d = view(d6d, cut::DataType::Float16);
  }

  // The MTP head (layer n_layers) is loaded for speculative decoding only.
  const uint32_t nLoad = config_.n_layers + (S.mtp.nDraft ? 1 : 0);
  layers_.resize(nLoad);
  S.layers.resize(nLoad);
  kv_caches_.resize(nLoad);
  rec_states_.resize(nLoad);
  layerDevice_.resize(nLoad, dev);
  hostExperts.resize(nLoad, 0);
  const uint32_t nTot = S.nExp + 1;
  const auto t0 = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < nLoad; ++i) {
    const std::string blk = "blk." + std::to_string(i) + ".";
    auto &L = S.layers[i];
    std::cout << "  Loading layer " << i << "...\r" << std::flush;

    loadHybridMixer(reader, i);

    L.hcAttnNorm = scaledVector(blk + "hc_attn_norm.weight", invHc);
    L.hcFfnNorm = scaledVector(blk + "hc_ffn_norm.weight", invHc);
    L.hcAttnDown = uploadNK(reader, blk + "hc_attn_down_inject.weight", dev);
    L.hcFfnDown = uploadNK(reader, blk + "hc_ffn_down_inject.weight", dev);
    L.hcAttnUp = uploadNK(reader, blk + "hc_attn_up.weight", dev);
    L.hcFfnUp = uploadNK(reader, blk + "hc_ffn_up.weight", dev);

    // Router [dim, nExp + 1]: the expert logits, then the shared-expert gate.
    {
      auto gi = reader.read_tensor_f32(blk + "ffn_gate_inp.weight");
      auto gs = reader.read_tensor_f32(blk + "ffn_gate_inp_shexp.weight");
      if (gi.size() != static_cast<size_t>(S.nExp) * D || gs.size() != D)
        throw std::runtime_error("qwen4exp: unexpected router shape");
      std::vector<float> wt(static_cast<size_t>(D) * nTot);
      for (uint32_t e = 0; e < S.nExp; ++e)
        for (uint32_t k = 0; k < D; ++k)
          wt[static_cast<size_t>(k) * nTot + e] = gi[static_cast<size_t>(e) * D + k];
      for (uint32_t k = 0; k < D; ++k)
        wt[static_cast<size_t>(k) * nTot + S.nExp] = gs[k];
      L.router = runtime_->createTensor({D, nTot}, cut::DataType::Float32,
                                        wt.data(), false, dev);
    }
    // Experts, the shared expert stacked as expert nExp.
    {
      const auto &gi = reader.get_tensor_info(blk + "ffn_gate_exps.weight");
      const auto &ui = reader.get_tensor_info(blk + "ffn_up_exps.weight");
      const auto &di = reader.get_tensor_info(blk + "ffn_down_exps.weight");
      const auto &sgi = reader.get_tensor_info(blk + "ffn_gate_shexp.weight");
      const auto &sui = reader.get_tensor_info(blk + "ffn_up_shexp.weight");
      const auto &sdi = reader.get_tensor_info(blk + "ffn_down_shexp.weight");
      if (gi.type != GGMLType::Q4_K || ui.type != GGMLType::Q4_K ||
          sgi.type != GGMLType::Q4_K || sui.type != GGMLType::Q4_K ||
          di.type != sdi.type ||
          (di.type != GGMLType::Q4_K && di.type != GGMLType::Q6_K) ||
          sgi.dimensions[1] != S.ffExp || sdi.dimensions[0] != S.ffExp) {
        throw std::runtime_error("qwen4exp: unsupported expert formats in " + blk);
      }
      const bool host = hostExperts[i] != 0;
      L.hostExperts = host;
      L.gate = stackedQ4(blk + "ffn_gate_exps.weight",
                         blk + "ffn_gate_shexp.weight", nTot * S.ffExp, D, host);
      L.up = stackedQ4(blk + "ffn_up_exps.weight", blk + "ffn_up_shexp.weight",
                       nTot * S.ffExp, D, host);
      L.downQ6 = di.type == GGMLType::Q6_K;
      if (L.downQ6)
        L.downQ6w = stackedQ6(blk + "ffn_down_exps.weight",
                              blk + "ffn_down_shexp.weight", nTot * D, S.ffExp,
                              host);
      else
        L.downQ4 = stackedQ4(blk + "ffn_down_exps.weight",
                             blk + "ffn_down_shexp.weight", nTot * D, S.ffExp,
                             host);
    }
    if (i == S.pleLayer) {
      L.ple = true;
      L.pleKey = uploadNK(reader, blk + "ple_key.weight", dev);
      L.pleValue = uploadNK(reader, blk + "ple_value.weight", dev);
      L.pleNormQ = scaledVector(blk + "ple_norm_query.weight", 1.0f);
      L.pleNormK = scaledVector(blk + "ple_norm_key.weight", 1.0f);
      L.pleNormC = scaledVector(blk + "ple_norm_conv.weight", 1.0f);
      auto cw = reader.read_tensor_f32(blk + "ple_conv1d.weight");
      if (cw.size() != static_cast<size_t>(HD) * S.pleConvK)
        throw std::runtime_error("qwen4exp: unexpected ple_conv1d shape");
      L.pleConvW = runtime_->createTensor({HD, S.pleConvK}, cut::DataType::Float32,
                                          cw.data(), false, dev);
    }

    if (!layers_[i].recurrent) {
      L.idxQ = plainF16T(reader, blk + "indexer.q_proj.weight", dev);
      L.idxK = plainF16T(reader, blk + "indexer.k_proj.weight", dev);
      L.idxQNorm = scaledVector(blk + "indexer.q_norm.weight", 1.0f);
      L.idxKNorm = scaledVector(blk + "indexer.k_norm.weight", 1.0f);
      const uint32_t rows = config_.max_seq_len * config_.n_kv_heads;
      const uint32_t hd = config_.head_dim;
      L.kv.bits = S.kvBits;
      for (auto *t : {&L.kv.kq, &L.kv.vq})
        *t = runtime_->createTensorEmpty({rows, hd * S.kvBits / 8},
                                         cut::DataType::Int8, false, dev);
      for (auto *t : {&L.kv.ks, &L.kv.vs})
        *t = runtime_->createTensorEmpty({rows, hd / 32}, cut::DataType::Float16,
                                         false, dev);
      L.pooled = runtime_->createTensorEmpty(
          {std::max(1u, config_.max_seq_len / S.kpool), S.idxDim},
          cut::DataType::Float16, false, dev);
      L.carry = runtime_->createTensorEmpty({2 * S.kpool, S.idxDim},
                                            cut::DataType::Float32, false, dev);
    } else {
      const uint32_t convDim = config_.ssm_conv_dim();
      const uint32_t nV = config_.ssm_n_v_heads, hd = config_.ssm_head_dim;
      rec_states_[i].conv = runtime_->createTensorEmpty(
          {3, convDim}, cut::DataType::Float32, false, dev);
      rec_states_[i].ssm = runtime_->createTensorEmpty(
          {nV, hd, hd}, cut::DataType::Float32, false, dev);
    }
    // Hand the uploads of this layer to the GPU so staging memory recycles.
    runtime_->flush(dev);
  }
  std::cout << "  Loaded " << config_.n_layers << " layers in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                   .count()
            << " s\n";

  if (S.mtp.nDraft) {
    auto &M = S.mtp;
    M.layer = config_.n_layers;
    const std::string blk = "blk." + std::to_string(M.layer) + ".nextn.";
    M.ehProj = uploadNK(reader, blk + "eh_proj.weight", dev);
    M.enorm = scaledVector(blk + "enorm.weight", 1.0f);
    M.hnorm = scaledVector(blk + "hnorm.weight", 1.0f);
    M.headNorm = scaledVector(blk + "hc_head_norm.weight", invHc);
    M.headDown = uploadNK(reader, blk + "hc_head_down.weight", dev);
    M.headUp = uploadNK(reader, blk + "hc_head_up.weight", dev);
    const uint32_t T = M.nDraft + 1;
    M.pendingH = runtime_->createTensorEmpty({HD}, cut::DataType::Float32, false, dev);
    M.mtpH = runtime_->createTensorEmpty({HD}, cut::DataType::Float32, false, dev);
    M.draftTok = runtime_->createTensorMapped({1}, cut::DataType::UInt32, nullptr, dev);
    M.draftPos = runtime_->createTensorMapped({1}, cut::DataType::UInt32, nullptr, dev);
    M.draftArg = runtime_->createTensorEmpty({4}, cut::DataType::UInt32, false, dev);
    M.verTok = runtime_->createTensorMapped({T}, cut::DataType::UInt32, nullptr, dev);
    M.verPos = runtime_->createTensorMapped({T}, cut::DataType::UInt32, nullptr, dev);
    M.verPle = runtime_->createTensorMapped({T, D}, cut::DataType::Float32, nullptr, dev);
    M.verArg = runtime_->createTensorEmpty({T}, cut::DataType::UInt32, false, dev);
    M.sel = runtime_->createTensorMapped({1}, cut::DataType::UInt32, nullptr, dev);
    const uint32_t convDim = config_.ssm_conv_dim();
    const uint32_t nV = config_.ssm_n_v_heads, hd = config_.ssm_head_dim;
    M.ssmSnap.resize(config_.n_layers);
    M.convSnap.resize(config_.n_layers);
    for (uint32_t l = 0; l < config_.n_layers; ++l) {
      if (!layers_[l].recurrent)
        continue;
      M.ssmSnap[l] = runtime_->createTensorEmpty({nV, hd, hd}, cut::DataType::Float32, false, dev);
      M.convSnap[l] = runtime_->createTensorEmpty({3, convDim}, cut::DataType::Float32, false, dev);
    }
    if (S.pleLayer != ~0u)
      M.pleSnap = runtime_->createTensorEmpty({S.pleHist(), HD}, cut::DataType::Float32, false, dev);
    S.capFused.resize(config_.n_layers);
    std::cout << "qwen4exp: MTP speculative decoding, " << M.nDraft
              << " draft token(s) per step\n";
  }

  // Final mixer and LM head.
  S.headNorm = scaledVector("output_hc_norm.weight", invHc);
  S.headDown = uploadNK(reader, "output_hc_down.weight", dev);
  S.headUp = uploadNK(reader, "output_hc_up.weight", dev);
  output_weight_ = uploadNK(reader, "output.weight", dev);

  // Token embedding: fp16 table in host-mapped memory (one row per token).
  {
    auto embd = reader.read_tensor_f32("token_embd.weight");
    std::vector<uint16_t> half(embd.size());
    for (size_t i = 0; i < embd.size(); ++i)
      half[i] = f32ToF16(embd[i]);
    embd.clear();
    embd.shrink_to_fit();
    embeddingTable_ = runtime_->createTensorMapped(
        {config_.vocab_size, config_.dim}, cut::DataType::Float16, half.data(),
        firstDevice_, /*preferHost=*/true);
  }

  // PLE table: rows are gathered on the host straight from the mapped file.
  if (S.pleLayer != ~0u) {
    const auto &info = reader.get_tensor_info("per_layer_token_embd.weight");
    if (info.type != GGMLType::Q5_0 || info.dimensions[0] != S.pleHeadDim)
      throw std::runtime_error("qwen4exp: PLE table must be Q5_0 rows");
    int fd = ::open(reader.path().c_str(), O_RDONLY);
    if (fd < 0)
      throw std::runtime_error("qwen4exp: cannot open the model file");
    struct stat st {};
    fstat(fd, &st);
    S.mapLen = static_cast<size_t>(st.st_size);
    S.mapBase = mmap(nullptr, S.mapLen, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (S.mapBase == MAP_FAILED) {
      S.mapBase = nullptr;
      throw std::runtime_error("qwen4exp: cannot map the model file");
    }
    madvise(S.mapBase, S.mapLen, MADV_RANDOM);
    S.pleTable = static_cast<const uint8_t *>(S.mapBase) +
                 reader.tensor_data_offset() + info.offset;
    S.pleRowBytes = S.pleHeadDim / 32 * 22;
    S.pleState = runtime_->createTensorEmpty({S.pleHist(), HD},
                                             cut::DataType::Float32, false, dev);
    S.pleDecodeBuf = runtime_->createTensorMapped({D}, cut::DataType::Float32,
                                                  nullptr, dev);
  }

  // Decode buffers (as LlamaModel::load).
  runtimeParamsBuffers_.assign(runtime_->deviceCount(), {});
  hiddenBuffers_.assign(runtime_->deviceCount(), {});
  attnOutBuffers_.assign(runtime_->deviceCount(), {});
  ssmOutBuffers_.assign(runtime_->deviceCount(), {});
  embedOutBuffers_.assign(runtime_->deviceCount(), {});
  runtimeParamsBuffers_[dev] =
      runtime_->createTensorMapped({2}, cut::DataType::UInt32, nullptr, dev);
  hiddenBuffers_[dev] = runtime_->createTensorEmpty({D}, cut::DataType::Float32,
                                                    false, dev);
  attnOutBuffers_[dev] = runtime_->createTensorEmpty(
      {config_.n_heads * config_.head_dim}, cut::DataType::Float32, false, dev);
  embedOutBuffers_[dev] = runtime_->createTensorEmpty({D}, cut::DataType::Float16,
                                                      false, dev);
  tokenIdBuffer_ =
      runtime_->createTensorMapped({1}, cut::DataType::UInt32, nullptr, dev);
  {
    std::vector<float> ones(config_.vocab_size, 1.0f);
    penaltyFactorsBuffer_ = runtime_->createTensor(
        {1, config_.vocab_size}, cut::DataType::Float32, ones.data(), false, dev);
    penaltyHost_.assign(config_.vocab_size, 1.0f);
    penaltyTouched_.clear();
  }
  argmaxResultBuffer_ =
      runtime_->createTensorEmpty({1}, cut::DataType::Float32, false, dev);
  // (No rope tables: the qwen4 attention kernels compute the angles.)
  std::cout << "qwen4exp: QSA top " << S.topBlocks << " blocks of " << S.kpool
            << ", KV cache q" << S.kvBits << " (" << config_.max_seq_len
            << " positions)\n";
  resetQwen4State();
  runtime_->flush(dev);
  runtime_->releaseLoadingResources();
}

void LlamaModel::resetQwen4State() {
  auto &S = *q4_;
  const size_t dev = firstDevice_;
  static std::vector<float> zeros;
  const uint32_t convDim = config_.ssm_conv_dim();
  const uint32_t nV = config_.ssm_n_v_heads, hd = config_.ssm_head_dim;
  const size_t need = std::max<size_t>(
      {3ull * convDim, static_cast<size_t>(nV) * hd * hd,
       static_cast<size_t>(S.pleHist()) * S.hc * config_.dim});
  if (zeros.size() < need)
    zeros.assign(need, 0.0f);
  for (uint32_t l = 0; l < config_.n_layers; ++l) {
    if (!layers_[l].recurrent)
      continue;
    runtime_->copyToTensor(rec_states_[l].conv, zeros.data(),
                           3ull * convDim * sizeof(float), 0, 0, dev);
    runtime_->copyToTensor(rec_states_[l].ssm, zeros.data(),
                           static_cast<size_t>(nV) * hd * hd * sizeof(float), 0,
                           0, dev);
  }
  if (S.mtp.pendingH)
    runtime_->copyToTensor(S.mtp.pendingH, zeros.data(),
                           static_cast<size_t>(S.hc) * config_.dim * sizeof(float),
                           0, 0, dev);
  if (S.pleState)
    runtime_->copyToTensor(S.pleState, zeros.data(),
                           static_cast<size_t>(S.pleHist()) * S.hc *
                               config_.dim * sizeof(float),
                           0, 0, dev);
  S.history.clear();
}

// ============================================================================
// PLE n-gram embeddings (host)
// ============================================================================

namespace {

// PLE table rows of tokens [base, base + n): head h of token i is
// ids[i * heads + h]. tokenAt(c) is the token at sequence position c (< 0
// before the sequence start).
template <typename TokenAt>
void pleRowIds(const Qwen4State &S, uint32_t n, int64_t base, TokenAt tokenAt,
               std::vector<uint64_t> &ids) {
  const uint32_t NH = S.pleHeads(), G = S.pleNgram;
  ids.assign(static_cast<size_t>(n) * NH, 0);
  std::vector<uint64_t> ctx(G);
  for (uint32_t i = 0; i < n; ++i) {
    const int64_t c = base + i;
    // An EOS (or the sequence start) in the window cuts everything before
    // it; the token's own EOS does not.
    ctx[0] = static_cast<uint64_t>(tokenAt(c));
    bool cut = false;
    for (uint32_t s = 1; s < G; ++s) {
      const int64_t t = cut ? -1 : tokenAt(c - s);
      cut = cut || t < 0 || t == S.pleEos;
      ctx[s] = static_cast<uint64_t>(cut ? S.pleEos : t);
    }
    for (uint32_t g = 2; g <= G; ++g) {
      uint64_t mixed = ctx[0] * S.pleMult[0];
      for (uint32_t j = 1; j < g; ++j)
        mixed ^= ctx[j] * S.pleMult[j];
      for (uint32_t h = 0; h < S.pleHeadsPer; ++h) {
        const uint32_t head = (g - 2) * S.pleHeadsPer + h;
        ids[static_cast<size_t>(i) * NH + head] =
            mixed % S.pleVocab[head] + S.pleOff[head];
      }
    }
  }
}

// fn(begin, end) over [0, total) on up to CUT_QW4_PLE_THREADS threads
// (default 8). The table is mmapped and its random rows page-fault from disk
// when the page cache does not hold them; several threads keep those reads
// in flight together.
template <typename Fn> void pleParallel(size_t total, Fn fn) {
  static const uint32_t kThreads = [] {
    const char *e = std::getenv("CUT_QW4_PLE_THREADS");
    return static_cast<uint32_t>(std::max(1, e ? std::atoi(e) : 8));
  }();
  const uint32_t nt =
      static_cast<uint32_t>(std::min<size_t>(kThreads, total / 256 + 1));
  if (nt <= 1) {
    fn(size_t{0}, total);
    return;
  }
  std::vector<std::thread> pool;
  const size_t per = (total + nt - 1) / nt;
  for (uint32_t w = 1; w < nt; ++w)
    pool.emplace_back(fn, std::min(total, w * per),
                      std::min(total, (w + 1) * per));
  fn(size_t{0}, std::min(total, per));
  for (auto &th : pool)
    th.join();
}

} // namespace

void LlamaModel::qwen4PleWarm(const std::vector<int> &tokens, uint32_t start,
                              uint32_t count) {
  auto &S = *q4_;
  if (S.pleWarm.joinable())
    S.pleWarm.join();
  if (count == 0 || !S.pleTable)
    return;
  // The rows' n-gram context: up to G - 1 tokens before the range.
  const uint32_t from = start - std::min(start, S.pleNgram - 1);
  std::vector<int> slice(tokens.begin() + from,
                         tokens.begin() + start + count);
  S.pleWarm = std::thread([&S, slice = std::move(slice), from, start,
                           count]() {
    auto tokenAt = [&](int64_t c) -> int64_t {
      return c < static_cast<int64_t>(from) ? -1 : slice[c - from];
    };
    std::vector<uint64_t> ids;
    pleRowIds(S, count, start, tokenAt, ids);
    // Touch the first and last byte of every row.
    pleParallel(ids.size(), [&](size_t b, size_t e) {
      for (size_t k = b; k < e; ++k) {
        const volatile uint8_t *row = S.pleTable + ids[k] * S.pleRowBytes;
        (void)row[0];
        (void)row[S.pleRowBytes - 1];
      }
    });
  });
}

void LlamaModel::qwen4PleRows(const std::vector<int> &tokens,
                              std::vector<float> &out) {
  auto &S = *q4_;
  const uint32_t n = static_cast<uint32_t>(tokens.size());
  const uint32_t NH = S.pleHeads(), HD = S.pleHeadDim;
  out.assign(static_cast<size_t>(n) * NH * HD, 0.0f);
  const size_t base = S.history.size();
  auto tokenAt = [&](int64_t c) -> int64_t {
    if (c < 0)
      return -1;
    return c < static_cast<int64_t>(base) ? S.history[c] : tokens[c - base];
  };
  // Row ids first (cheap), then the dequant reads on several threads.
  std::vector<uint64_t> rowIds;
  pleRowIds(S, n, static_cast<int64_t>(base), tokenAt, rowIds);
  pleParallel(rowIds.size(), [&](size_t b, size_t e) {
    for (size_t k = b; k < e; ++k)
      dequantQ5_0Row(S.pleTable + rowIds[k] * S.pleRowBytes, HD,
                     out.data() + k * HD);
  });
  S.history.insert(S.history.end(), tokens.begin(), tokens.end());
}

// ============================================================================
// Forward
// ============================================================================

cut::ComputeHandle LlamaModel::qwen4HcMix(const cut::ComputeHandle &xn,
                                          const WeightHandle &down,
                                          const WeightHandle &up, uint32_t T,
                                          cut::ComputeHandle &li) {
  auto &S = *q4_;
  const size_t dev = firstDevice_;
  auto &ops = opsAt(dev);
  auto &store = runtime_->store(dev);
  const uint32_t D = config_.dim, HD = S.hc * D;
  QuantizedActs xq;
  li = proj(dev, xn, xq, down);
  const auto liShape = store.getTensor(li).getShape();
  const uint32_t liStride = roundUp4(liShape.back());
  auto lo = store.createTensorEmpty({T, S.lowRank}, cut::DataType::Float32);
  cut::qw4::siluCols(ops, store, li, lo, T, S.lowRank, liStride, S.lowRank);
  QuantizedActs lq;
  auto g = proj(dev, lo, lq, up);
  auto m = store.createTensorEmpty({T, D}, cut::DataType::Float32);
  cut::qw4::hcPre(ops, store, xn, g, m, T, S.hc, D, HD, HD, D);
  return m;
}

cut::ComputeHandle LlamaModel::qwen4Mixer(uint32_t l, const cut::ComputeHandle &x,
                                          uint32_t T,
                                          const cut::ComputeHandle &posBuf,
                                          int mode) {
  const auto &layer = layers_[l];
  const size_t dev = layerDevice_[l];
  auto &ops = opsAt(dev);
  QuantizedActs xq;
  auto fused = projFused(dev, x, xq, layer);
  const uint32_t projStride = roundUp4(layer.fusedRows);
  ops.barrier();
  if (q4_->capture && layer.recurrent)
    q4_->capFused[l] = fused;

  cut::ComputeHandle out;
  if (layer.recurrent) {
    const uint32_t convDim = config_.ssm_conv_dim();
    const uint32_t valueDim = config_.ssm_value_dim();
    const uint32_t nV = config_.ssm_n_v_heads;
    auto &st = rec_states_[l];
    auto conv = ops.ssmConv(fused, layer.ssm_conv, st.conv, T, projStride, 0);
    ops.barrier();
    out = ops.gatedDeltaNet(conv, fused, layer.ssm_a, layer.ssm_dt,
                            layer.ssm_norm, st.ssm, T, config_.ssm_n_k_heads, nV,
                            roundUp4(convDim), projStride, convDim,
                            convDim + valueDim, convDim + valueDim + nV,
                            config_.norm_eps, {}, /*sigmoidGate=*/true);
  } else {
    out = qwen4Attention(l, x, xq, fused, T, posBuf, mode);
  }
  ops.barrier();
  QuantizedActs oq;
  return proj(dev, out, oq, layer.wo);
}

cut::ComputeHandle LlamaModel::qwen4Attention(uint32_t l,
                                              const cut::ComputeHandle &x,
                                              QuantizedActs &xq,
                                              const cut::ComputeHandle &fused,
                                              uint32_t T,
                                              const cut::ComputeHandle &posBuf,
                                              int mode) {
  auto &S = *q4_;
  auto &L = S.layers[l];
  const auto &layer = layers_[l];
  const size_t dev = layerDevice_[l];
  auto &ops = opsAt(dev);
  auto &store = runtime_->store(dev);
  const uint32_t qdim = config_.n_heads * config_.head_dim;
  const uint32_t kvdim = config_.kv_dim, nKv = config_.n_kv_heads;
  const uint32_t projStride = roundUp4(layer.fusedRows);
  const float eps = config_.norm_eps;
  // kQ4Decode reads its position from the runtime params; the recorded modes
  // (decode, batch) size the indexer for the whole cache, prefill for the
  // chunk's end.
  const bool decode = mode == kQ4Decode;
  const bool recorded = mode != kQ4Prefill;
  const cut::ComputeHandle pos = decode ? runtimeParamsBuffers_[dev] : posBuf;

  // QK-norm in place, then K (roped) and V into the quantized cache.
  ops.headRMSNorm(fused, layer.q_norm, T, config_.n_heads, config_.head_dim,
                  projStride, 0, eps);
  ops.headRMSNorm(fused, layer.k_norm, T, nKv, config_.head_dim, projStride,
                  2 * qdim, eps);
  ops.barrier();
  cut::qw4::kvWrite(ops, store, fused, pos, L.kv, T, nKv, projStride, 2 * qdim,
                    2 * qdim + kvdim, S.rope);

  // Indexer keys: pool the 4-token blocks this call completes.
  auto kraw = proj(dev, x, xq, L.idxK);
  const uint32_t ldk = roundUp4(S.idxDim);
  ops.barrier();
  cut::qw4::idxPool(ops, store, kraw, pos, L.idxKNorm, L.carry, L.pooled, T, ldk,
                    S.rope, eps);
  ops.barrier();
  cut::qw4::idxCarry(ops, store, kraw, pos, L.carry, T, ldk);

  // Block selection. While every query sees at most topBlocks blocks it
  // keeps all of them (dense causal attention) and nothing is scored; the
  // recorded decode step cannot know, so it always runs the (then trivial)
  // scoring and selection.
  // CUT_QW4_DENSE=1 (debug): attend to every cached position, no selection.
  static const bool kDense = std::getenv("CUT_QW4_DENSE") != nullptr;
  const uint32_t K = kDense ? 0xFFFFFFFFu : S.topBlocks;
  auto sel = store.createTensorEmpty({T, kDense ? 4u : K}, cut::DataType::UInt32);
  const uint32_t nBlocks =
      (recorded ? config_.max_seq_len : S.chunkEnd) / S.kpool;
  if (!kDense && (recorded || nBlocks > K)) {
    auto qraw = proj(dev, x, xq, L.idxQ);
    auto qh = store.createTensorEmpty({T, S.idxHeads * S.idxDim},
                                      cut::DataType::Float16);
    ops.barrier();
    cut::qw4::idxQ(ops, store, qraw, pos, L.idxQNorm, qh, T,
                   roundUp4(S.idxHeads * S.idxDim), S.idxHeads, S.rope, eps);
    // Scores of a sub-batch of queries at a time: [rows, nBlocks] fp32.
    const uint32_t ldS = roundUp4(nBlocks);
    static const size_t kScoreBudget = [] {
      const char *e = std::getenv("CUT_QW4_SCORE_MB");
      return (e ? std::strtoull(e, nullptr, 10) : 256ull) << 20;
    }();
    uint32_t rowsPer = static_cast<uint32_t>(
        std::min<size_t>(T, kScoreBudget / (static_cast<size_t>(ldS) * 4)));
    rowsPer = std::max(1u, rowsPer >= 64 ? rowsPer / 64 * 64 : rowsPer);
    auto scores =
        store.createTensorEmpty({rowsPer, ldS}, cut::DataType::Float32);
    ops.barrier();
    const float scale = 1.0f / std::sqrt(static_cast<float>(S.idxDim));
    for (uint32_t r0 = 0; r0 < T; r0 += rowsPer) {
      const uint32_t rows = std::min(rowsPer, T - r0);
      cut::qw4::idxScore(ops, store, qh, L.pooled, pos, scores, rows, r0,
                         S.idxHeads, ldS, nBlocks, scale);
      ops.barrier();
      cut::qw4::idxTopK(ops, store, scores, pos, sel, rows, r0, ldS, K);
      ops.barrier();
    }
  }

  // Attention over the selected blocks + tail, then the output gate.
  const float scale = 1.0f / std::sqrt(static_cast<float>(config_.head_dim));
  cut::ComputeHandle out;
  if (recorded) {
    // Few queries: split their keys across blocks, then combine.
    static const uint32_t kSplit = [] {
      const char *e = std::getenv("CUT_QW4_ATTN_SPLIT");
      return e ? static_cast<uint32_t>(std::atoi(e)) : 16u;
    }();
    out = decode ? attnOutBuffers_[dev]
                 : store.createTensorEmpty({T, qdim}, cut::DataType::Float32);
    auto part = store.createTensorEmpty({kSplit * T * config_.n_heads, 260},
                                        cut::DataType::Float32);
    cut::qw4::sparseAttn(ops, store, fused, pos, L.kv, sel, part, T, nKv,
                         projStride, qdim, K, kSplit, S.rope, scale);
    ops.barrier();
    cut::qw4::attnCombine(ops, store, part, out, T, config_.n_heads, kSplit,
                          qdim);
  } else {
    // Prefill: tensor-core kernel for the q4 cache (CUT_QW4_ATTN_MMA=0: the
    // scalar one).
    static const bool kMma = [] {
      const char *e = std::getenv("CUT_QW4_ATTN_MMA");
      return !(e && std::atoi(e) == 0);
    }();
    out = store.createTensorEmpty({T, qdim}, cut::DataType::Float32);
    if (kMma && L.kv.bits == 4 && !kDense)
      cut::qw4::sparseAttnMma(ops, store, fused, pos, L.kv, sel, out, T, nKv,
                              projStride, roundUp4(qdim), K, S.rope, scale);
    else
      cut::qw4::sparseAttn(ops, store, fused, pos, L.kv, sel, out, T, nKv,
                           projStride, roundUp4(qdim), K, 1, S.rope, scale);
  }
  ops.barrier();
  ops.sigmoidGateMul(out, fused, T, qdim, roundUp4(qdim), projStride, qdim);
  return out;
}

cut::ComputeHandle LlamaModel::qwen4Moe(uint32_t l, const cut::ComputeHandle &x,
                                        uint32_t T) {
  auto &S = *q4_;
  auto &L = S.layers[l];
  const size_t dev = layerDevice_[l];
  auto &ops = opsAt(dev);
  auto &store = runtime_->store(dev);
  const uint32_t D = config_.dim, F = S.ffExp, E = S.nExp, slots = S.slots();
  const uint32_t nTot = E + 1;

  auto logits = ops.matmul(x, L.router); // [T, nExp + 1]
  auto ids = store.createTensorEmpty({T * slots}, cut::DataType::UInt32);
  auto wts = store.createTensorEmpty({T * slots}, cut::DataType::Float32);
  ops.barrier();
  cut::qw4::moeRoute(ops, store, logits, ids, wts, T, E, S.topK, roundUp4(nTot),
                     slots, E);
  auto xq = ops.quantizeRowsQ8(x);
  const uint32_t xsStride = roundUpTo(T, 128);
  auto out = store.createTensorEmpty({T, D}, cut::DataType::Float32);
  ops.barrier();

  static const uint32_t kGemvTokens = [] {
    const char *e = std::getenv("CUT_MOE_GEMV_TOKENS");
    return e ? static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) : 4u;
  }();
  if (T <= kGemvTokens) {
    const uint32_t M = T * slots;
    auto hg = store.createTensorEmpty({M, F}, cut::DataType::Float32);
    cut::qw4::moeGemvQ4(ops, store, xq.first, xq.second, L.gate, ids, hg, {}, M,
                        F, D, xsStride, false, slots, /*silu*/ 1);
    auto hu = store.createTensorEmpty({M, F}, cut::DataType::Float32);
    cut::qw4::moeGemvQ4(ops, store, xq.first, xq.second, L.up, ids, hu, hg, M, F,
                        D, xsStride, false, slots, /*mul*/ 3);
    auto hq = ops.quantizeRowsQ8(hu);
    auto y = store.createTensorEmpty({M, D}, cut::DataType::Float32);
    if (L.downQ6)
      cut::qw4::moeGemvQ6(ops, store, hq.first, hq.second, L.downQ6w, ids, y, {},
                          M, D, F, roundUpTo(M, 128), true, slots, 0);
    else
      cut::qw4::moeGemvQ4(ops, store, hq.first, hq.second, L.downQ4, ids, y, {},
                          M, D, F, roundUpTo(M, 128), true, slots, 0);
    cut::qw4::moeCombine(ops, store, y, wts, ids, out, T, slots, D, D, D, ~0u);
    return out;
  }

  // Grouped path: sort the routed rows by expert, one GEMM per matrix.
  // Host-resident stacks are copied into the VRAM staging buffer right
  // before their GEMM, a range of experts at a time, each range's GEMM
  // skipping the other ranges' tiles (stream order keeps every copy behind
  // the GEMM that read the previous one).
  static const uint32_t kStageMin = [] {
    const char *e = std::getenv("CUT_QW4_STAGE_MIN_TOKENS");
    return e ? static_cast<uint32_t>(std::atoi(e)) : 256u;
  }();
  const bool staged = L.hostExperts && S.stageBuf && T >= kStageMin;
  const uint32_t part = staged ? S.stageExperts : nTot;
  // Copies experts [e0, e0 + cnt) of a stacked tensor (rowsPer rows each).
  auto cpRange = [&](const cut::ComputeHandle &src, const cut::ComputeHandle &dst,
                     uint32_t e0, uint32_t cnt, uint32_t rowsPer) {
    const auto &t = store.getTensor(src);
    const uint64_t rowBytes =
        allocBytes(t.getShape(), t.getDtype()) / t.getShape()[0];
    cut::qw4::stage(ops, store, src, dst, uint64_t(cnt) * rowsPer * rowBytes,
                    uint64_t(e0) * rowsPer * rowBytes);
  };
  // gemm(weights, eBase, eCount) per range, on the staged copy or in place.
  auto rangesQ4 = [&](const cut::qw4::MoeQ4 &w, const cut::qw4::MoeQ4 &dst,
                      uint32_t rowsPer, auto gemm) {
    if (!staged)
      return gemm(w, 0u, ~0u);
    for (uint32_t e0 = 0; e0 < nTot; e0 += part) {
      const uint32_t cnt = std::min(part, nTot - e0);
      ops.barrier(); // the previous GEMM is done reading the buffer
      cpRange(w.values, dst.values, e0, cnt, rowsPer);
      cpRange(w.scales, dst.scales, e0, cnt, rowsPer);
      cpRange(w.super, dst.super, e0, cnt, rowsPer);
      ops.barrier();
      gemm(dst, e0, cnt);
    }
  };
  auto rangesQ6 = [&](const cut::qw4::MoeQ6 &w, uint32_t rowsPer, auto gemm) {
    if (!staged)
      return gemm(w, 0u, ~0u);
    const auto &dst = S.stageDownQ6;
    for (uint32_t e0 = 0; e0 < nTot; e0 += part) {
      const uint32_t cnt = std::min(part, nTot - e0);
      ops.barrier();
      cpRange(w.lo, dst.lo, e0, cnt, rowsPer);
      cpRange(w.hi, dst.hi, e0, cnt, rowsPer);
      cpRange(w.sc, dst.sc, e0, cnt, rowsPer);
      cpRange(w.d, dst.d, e0, cnt, rowsPer);
      ops.barrier();
      gemm(dst, e0, cnt);
    }
  };
  const uint32_t MT = static_cast<uint64_t>(T) * S.topK / E >= 48 ? 64u : 32u;
  const auto lay = cut::qw4::MoePlan::make(T, slots, nTot, MT);
  auto plan = store.createTensorEmpty({lay.size}, cut::DataType::UInt32);
  cut::qw4::moeSort(ops, store, ids, plan, lay);
  auto xsq = store.createTensorEmpty({lay.rowsCap, D}, cut::DataType::Int8);
  auto xss = store.createTensorEmpty({2 * (D / 32), lay.rowsCap},
                                     cut::DataType::Float32);
  cut::qw4::moeGatherQ8(ops, store, xq.first, xq.second, plan, xsq, xss, lay, D,
                        xsStride, lay.rowsCap);
  auto hg = store.createTensorEmpty({lay.rowsCap, F}, cut::DataType::Float32);
  rangesQ4(L.gate, S.stageGateUp, F,
           [&](const cut::qw4::MoeQ4 &w, uint32_t e0, uint32_t cnt) {
             cut::qw4::moeGemmQ4(ops, store, xsq, xss, w, plan, hg, {}, lay, F,
                                 D, lay.rowsCap, /*silu*/ 1, e0, cnt);
           });
  auto hu = store.createTensorEmpty({lay.rowsCap, F}, cut::DataType::Float32);
  rangesQ4(L.up, S.stageGateUp, F,
           [&](const cut::qw4::MoeQ4 &w, uint32_t e0, uint32_t cnt) {
             cut::qw4::moeGemmQ4(ops, store, xsq, xss, w, plan, hu, hg, lay, F,
                                 D, lay.rowsCap, /*mul*/ 3, e0, cnt);
           });
  auto hq = ops.quantizeRowsQ8(hu);
  auto y = store.createTensorEmpty({lay.rowsCap, D}, cut::DataType::Float32);
  const uint32_t hqStride = roundUpTo(lay.rowsCap, 128);
  if (L.downQ6)
    rangesQ6(L.downQ6w, D,
             [&](const cut::qw4::MoeQ6 &w, uint32_t e0, uint32_t cnt) {
               cut::qw4::moeGemmQ6(ops, store, hq.first, hq.second, w, plan, y,
                                   {}, lay, D, F, hqStride, 0, e0, cnt);
             });
  else
    rangesQ4(L.downQ4, S.stageDownQ4, D,
             [&](const cut::qw4::MoeQ4 &w, uint32_t e0, uint32_t cnt) {
               cut::qw4::moeGemmQ4(ops, store, hq.first, hq.second, w, plan, y,
                                   {}, lay, D, F, hqStride, 0, e0, cnt);
             });
  cut::qw4::moeCombine(ops, store, y, wts, plan, out, T, slots, D, D, D,
                       lay.rowOfOff);
  return out;
}

cut::ComputeHandle LlamaModel::qwen4Forward(uint32_t T,
                                            const cut::ComputeHandle &embed,
                                            const cut::ComputeHandle &pleEmb,
                                            const cut::ComputeHandle &posBuf,
                                            int mode, bool allLogits,
                                            cut::ComputeHandle *resOut) {
  auto &S = *q4_;
  const size_t dev = firstDevice_;
  auto &ops = opsAt(dev);
  auto &store = runtime_->store(dev);
  const uint32_t D = config_.dim, HC = S.hc, HD = HC * D;
  const float eps = config_.norm_eps;

  auto res = store.createTensorEmpty({T, HD}, cut::DataType::Float32);
  auto xn = store.createTensorEmpty({T, HD}, cut::DataType::Float32);
  cut::ComputeHandle pendOut, pendLi;
  uint32_t pendLiStride = 0;

  for (uint32_t l = 0; l < config_.n_layers; ++l) {
    auto &L = S.layers[l];
    if (l == 0) {
      cut::qw4::hcNorm(ops, store, res, L.hcAttnNorm, xn, embed, res, T, HC, D,
                       HD, HD, D, 0, 0, false, true, eps, /*init*/ true);
    } else if (L.ple) {
      cut::qw4::hcNorm(ops, store, res, res, res, pendOut, pendLi, T, HC, D, HD,
                       HD, D, pendLiStride, S.lowRank, true, false, eps);
      QuantizedActs eq;
      auto key = proj(dev, pleEmb, eq, L.pleKey);
      auto value = proj(dev, pleEmb, eq, L.pleValue);
      auto gated = store.createTensorEmpty({T, HD}, cut::DataType::Float32);
      auto normed = store.createTensorEmpty({T, HD}, cut::DataType::Float32);
      ops.barrier();
      cut::qw4::pleGate(ops, store, res, key, value, L.pleNormQ, L.pleNormK,
                        L.pleNormC, gated, normed, T, HC, D, HD, HD, D, HD, eps);
      ops.barrier();
      cut::qw4::pleConv(ops, store, normed, gated, L.pleConvW, S.pleState, res,
                        T, HD, S.pleConvK, S.pleNgram, S.pleHist(), HD, HD);
      ops.barrier();
      cut::qw4::convHist(ops, store, normed, S.pleState, T, HD, S.pleHist(), HD);
      if (S.capture)
        S.capNormed = normed;
      cut::qw4::hcNorm(ops, store, res, L.hcAttnNorm, xn, res, res, T, HC, D, HD,
                       HD, D, 0, 0, false, true, eps);
    } else {
      cut::qw4::hcNorm(ops, store, res, L.hcAttnNorm, xn, pendOut, pendLi, T, HC,
                       D, HD, HD, D, pendLiStride, S.lowRank, true, true, eps);
    }
    ops.barrier();

    cut::ComputeHandle li;
    auto m = qwen4HcMix(xn, L.hcAttnDown, L.hcAttnUp, T, li);
    auto mix = qwen4Mixer(l, m, T, posBuf, mode);
    const uint32_t liStride =
        roundUp4(store.getTensor(li).getShape().back());
    ops.barrier();
    if (mode == kQ4Prefill && pipelined()) {
      ops.flush();
      runtime_->submitPipelined(dev);
    }

    cut::qw4::hcNorm(ops, store, res, L.hcFfnNorm, xn, mix, li, T, HC, D, HD,
                     HD, D, liStride, S.lowRank, true, true, eps);
    ops.barrier();
    cut::ComputeHandle li2;
    auto m2 = qwen4HcMix(xn, L.hcFfnDown, L.hcFfnUp, T, li2);
    pendOut = qwen4Moe(l, m2, T);
    pendLi = li2;
    pendLiStride = roundUp4(store.getTensor(li2).getShape().back());
    ops.barrier();
    if (mode == kQ4Prefill && pipelined()) {
      ops.flush();
      runtime_->submitPipelined(dev);
    }
  }

  // Final mixer (the output norm) and LM head, on the last token.
  auto xnh = store.createTensorEmpty({T, HD}, cut::DataType::Float32);
  cut::qw4::hcNorm(ops, store, res, S.headNorm, xnh, pendOut, pendLi, T, HC, D,
                   HD, HD, D, pendLiStride, S.lowRank, true, true, eps);
  ops.barrier();
  // The final residual (h for the MTP head).
  if (resOut)
    *resOut = res;
  cut::ComputeHandle last = xnh;
  if (T > 1 && !allLogits) {
    last = store.createTensorView(
        xnh, static_cast<size_t>(T - 1) * HD * sizeof(float), {1, HD},
        cut::DataType::Float32);
    ops.barrier();
  }
  cut::ComputeHandle lih;
  auto mh = qwen4HcMix(last, S.headDown, S.headUp, allLogits ? T : 1, lih);
  QuantizedActs hq;
  return proj(dev, mh, hq, output_weight_);
}

int LlamaModel::prefillQwen4Chunk(const std::vector<int> &tokens,
                                  uint32_t posOffset, bool lastChunk) {
  const size_t dev = firstDevice_;
  auto &ops = opsAt(dev);
  const uint32_t T = static_cast<uint32_t>(tokens.size());
  static const bool kTiming = std::getenv("CUT_PREFILL_TIMING") != nullptr;
  const auto t0 = std::chrono::steady_clock::now();

  std::vector<uint32_t> ids(tokens.begin(), tokens.end());
  auto tokenBuf = runtime_->createTensor({T}, cut::DataType::UInt32, ids.data(),
                                         false, dev);
  std::vector<uint32_t> positions(T);
  for (uint32_t i = 0; i < T; ++i)
    positions[i] = posOffset + i;
  auto posBuf = runtime_->createTensor({T}, cut::DataType::UInt32,
                                       positions.data(), false, dev);
  cut::ComputeHandle pleEmb;
  if (q4_->pleTable) {
    std::vector<float> rows;
    qwen4PleRows(tokens, rows);
    pleEmb = runtime_->createTensor({T, config_.dim}, cut::DataType::Float32,
                                    rows.data(), false, dev);
  } else {
    q4_->history.insert(q4_->history.end(), tokens.begin(), tokens.end());
  }
  const auto t1 = std::chrono::steady_clock::now();

  q4_->chunkEnd = posOffset + T;
  auto embed = embedTokens(tokenBuf);
  cut::ComputeHandle res;
  auto logits = qwen4Forward(T, embed, pleEmb, posBuf, kQ4Prefill, false,
                             q4_->mtp.nDraft ? &res : nullptr);
  if (q4_->mtp.nDraft) {
    // Fill the MTP head's cache for this chunk; keep the last residual.
    qwen4MtpCatchUp(T, tokenBuf, res, posBuf, kQ4Prefill);
    cut::qw4::copy(ops, runtime_->store(dev), res, q4_->mtp.pendingH,
                   q4_->hc * config_.dim, (T - 1) * q4_->hc * config_.dim);
  }
  static const bool kProgress = std::getenv("CUT_PREFILL_PROGRESS") != nullptr;
  if (!lastChunk) {
    runtime_->flushPendingCommands(dev);
    if (kProgress) {
      // One line per chunk: position reached and this chunk's throughput.
      const double s = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
      fprintf(stderr,
              "[prefill] %u tokens done, chunk %.2f s (%.0f tok/s), PLE "
              "gather %.3f s\n",
              posOffset + T, s, T / s,
              std::chrono::duration<double>(t1 - t0).count());
    }
    return -1;
  }
  logitsOutput_ = logits;
  auto penalized = ops.repetitionPenalty(logitsOutput_, penaltyFactorsBuffer_);
  argmaxResultBuffer_ = ops.reduce(cut::ReduceArgmax, penalized);
  invalidateDecodeGraphs();
  runtime_->flushPendingCommands(dev);
  if (dispatchProfileEnabled())
    dumpDispatchProfile(*runtime_, "qwen4 prefill");
  float best = 0.0f;
  runtime_->copyFromTensor(argmaxResultBuffer_, &best, sizeof(float), 0, 0, dev);
  if (kTiming) {
    const auto t2 = std::chrono::steady_clock::now();
    fprintf(stderr, "[prefill-timing] N=%u ple=%.3fms total=%.3fms\n", T,
            std::chrono::duration<double, std::milli>(t1 - t0).count(),
            std::chrono::duration<double, std::milli>(t2 - t0).count());
  }
  return static_cast<int>(best);
}

cut::ComputeHandle LlamaModel::forwardQwen4(int token_id, int pos) {
  const size_t dev = firstDevice_;
  auto &ops = opsAt(dev);
  const uint32_t upos = static_cast<uint32_t>(pos);
  uint32_t params[2] = {upos, upos + 1};
  runtime_->copyToTensor(runtimeParamsBuffers_[dev], params, sizeof(params), 0,
                         0, dev);
  uint32_t tid = static_cast<uint32_t>(token_id);
  runtime_->copyToTensor(tokenIdBuffer_, &tid, sizeof(uint32_t), 0, 0, dev);
  if (q4_->pleTable) {
    std::vector<float> row;
    qwen4PleRows({token_id}, row);
    runtime_->copyToTensor(q4_->pleDecodeBuf, row.data(),
                           row.size() * sizeof(float), 0, 0, dev);
  } else {
    q4_->history.push_back(token_id);
  }

  if (decodeCBCached_) {
    runtime_->resubmitAndWait(cachedDecodeCBs_[0], dev);
    if (dispatchProfileEnabled())
      dumpDispatchProfile(*runtime_, "qwen4 decode");
    return argmaxResultBuffer_;
  }
  cachedDecodeCBs_.clear();
  segmentDecodeOut_.clear();
  auto embed = embedTokens(tokenIdBuffer_, hiddenBuffers_[dev]);
  auto logits = qwen4Forward(1, embed, q4_->pleDecodeBuf, {}, kQ4Decode);
  logitsOutput_ = logits;
  auto penalized = ops.repetitionPenalty(logitsOutput_, penaltyFactorsBuffer_);
  argmaxResultBuffer_ = ops.reduce(cut::ReduceArgmax, penalized);
  cachedDecodeCBs_.push_back(runtime_->submitReusable(dev));
  decodeCBCached_ = static_cast<bool>(cachedDecodeCBs_.back());
  return argmaxResultBuffer_;
}


// ============================================================================
// MTP speculative decoding (CUT_QW4_MTP=<draft tokens>)
// ============================================================================
//
// The MTP head (layer n_layers) predicts the token after next: its entry at
// position p pairs the trunk's final residual of position p - 1 with token p.
// Prefill runs it over every prompt chunk (the "catch-up", which fills its KV
// cache). Each decode step then drafts n tokens with it (the head feeding its
// own residual forward), verifies [last token, drafts] in one trunk pass, keeps
// the matching prefix plus the trunk's next token, and catches the head up on
// the verified batch. Rejected tokens are undone: attention KV and pooled
// indexer keys are position-indexed and get overwritten; the Gated DeltaNet
// and PLE conv states are restored from a snapshot taken before the verify and
// replayed over the accepted tokens from the captured projections. Every step
// is a reusable command buffer recorded on its first run (positions and
// tokens live in mapped buffers).

cut::ComputeHandle LlamaModel::qwen4MtpForward(uint32_t T,
                                               const cut::ComputeHandle &tokens,
                                               const cut::ComputeHandle &h,
                                               const cut::ComputeHandle &posBuf,
                                               int mode, bool head,
                                               cut::ComputeHandle *resOut) {
  auto &S = *q4_;
  auto &M = S.mtp;
  const uint32_t l = M.layer;
  auto &L = S.layers[l];
  const size_t dev = firstDevice_;
  auto &ops = opsAt(dev);
  auto &store = runtime_->store(dev);
  const uint32_t D = config_.dim, HC = S.hc, HD = HC * D;
  const float eps = config_.norm_eps;

  auto embed = embedTokens(tokens);
  auto x = store.createTensorEmpty({T * HC, 2 * D}, cut::DataType::Float32);
  ops.barrier();
  cut::qw4::mtpIn(ops, store, embed, h, M.enorm, M.hnorm, x, T, HC, D, eps);
  QuantizedActs xq0;
  auto res = proj(dev, x, xq0, M.ehProj); // [T * hc, D] = [T, hc * D]
  auto xn = store.createTensorEmpty({T, HD}, cut::DataType::Float32);
  ops.barrier();
  cut::qw4::hcNorm(ops, store, res, L.hcAttnNorm, xn, res, res, T, HC, D, HD, HD,
                   D, 0, 0, false, true, eps);
  ops.barrier();
  cut::ComputeHandle li;
  auto m = qwen4HcMix(xn, L.hcAttnDown, L.hcAttnUp, T, li);
  auto mix = qwen4Mixer(l, m, T, posBuf, mode);
  const uint32_t liStride = roundUp4(store.getTensor(li).getShape().back());
  ops.barrier();
  cut::qw4::hcNorm(ops, store, res, L.hcFfnNorm, xn, mix, li, T, HC, D, HD, HD, D,
                   liStride, S.lowRank, true, true, eps);
  ops.barrier();
  cut::ComputeHandle li2;
  auto m2 = qwen4HcMix(xn, L.hcFfnDown, L.hcFfnUp, T, li2);
  auto ffn = qwen4Moe(l, m2, T);
  const uint32_t li2Stride = roundUp4(store.getTensor(li2).getShape().back());
  ops.barrier();
  auto xnh = store.createTensorEmpty({T, HD}, cut::DataType::Float32);
  cut::qw4::hcNorm(ops, store, res, M.headNorm, xnh, ffn, li2, T, HC, D, HD, HD,
                   D, li2Stride, S.lowRank, true, head, eps);
  ops.barrier();
  if (resOut)
    *resOut = res;
  if (!head)
    return {};
  cut::ComputeHandle last = xnh;
  if (T > 1) {
    last = store.createTensorView(
        xnh, static_cast<size_t>(T - 1) * HD * sizeof(float), {1, HD},
        cut::DataType::Float32);
    ops.barrier();
  }
  cut::ComputeHandle lih;
  auto mh = qwen4HcMix(last, M.headDown, M.headUp, 1, lih);
  QuantizedActs hq;
  return proj(dev, mh, hq, output_weight_);
}

void LlamaModel::qwen4MtpCatchUp(uint32_t T, const cut::ComputeHandle &tokens,
                                 const cut::ComputeHandle &res,
                                 const cut::ComputeHandle &posBuf, int mode) {
  auto &S = *q4_;
  auto &M = S.mtp;
  const size_t dev = firstDevice_;
  auto &ops = opsAt(dev);
  auto &store = runtime_->store(dev);
  const uint32_t HD = S.hc * config_.dim;
  // h for position p is the trunk residual of p - 1: the pending row, then
  // this batch's rows shifted by one.
  auto hShift = store.createTensorEmpty({T, HD}, cut::DataType::Float32);
  ops.barrier();
  cut::qw4::copy(ops, store, M.pendingH, hShift, HD);
  if (T > 1)
    cut::qw4::copy(ops, store, res, hShift, (T - 1) * HD, 0, HD);
  ops.barrier();
  qwen4MtpForward(T, tokens, hShift, posBuf, mode, false, nullptr);
}

void LlamaModel::decodeSpeculative(int first, int pos, int maxTokens,
                                   std::vector<int> &out, SpecStats *stats) {
  if (!config_.qwen4 || !q4_->mtp.nDraft)
    throw std::runtime_error("decodeSpeculative: needs qwen4exp with CUT_QW4_MTP");
  auto &S = *q4_;
  auto &M = S.mtp;
  const size_t dev = firstDevice_;
  auto &ops = opsAt(dev);
  auto &store = runtime_->store(dev);
  const uint32_t n = M.nDraft, T = n + 1, D = config_.dim, HD = S.hc * D;
  const uint32_t V = config_.vocab_size, ldV = roundUp4(V);
  if (static_cast<uint32_t>(pos) + 2 * T + maxTokens > config_.max_seq_len)
    throw std::runtime_error("decodeSpeculative: context too small");

  // Each step is a reusable command buffer, recorded the first time it runs
  // (recording executes it, so the inputs must already be in place).
  uint32_t sync = 0;
  auto exec = [&](cut::ComputeHandle &cb, const auto &record) {
    if (cb) {
      runtime_->resubmitAndWait(cb, dev);
      return;
    }
    runtime_->flushPendingCommands(dev);
    record();
    cb = runtime_->submitReusable(dev);
    runtime_->copyFromTensor(M.verArg, &sync, 4, 0, 0, dev); // wait
  };
  const uint32_t convDim = config_.ssm_conv_dim();
  const uint32_t valueDim = config_.ssm_value_dim();
  const uint32_t nV = config_.ssm_n_v_heads;
  const uint32_t ssmN = nV * config_.ssm_head_dim * config_.ssm_head_dim;

  // Seed: the first draft step reads the pending trunk residual.
  auto recSeed = [&] { cut::qw4::copy(ops, store, M.pendingH, M.mtpH, HD); };
  // Draft step: the MTP head on (token, position) with h = mtpH; its
  // residual becomes the next step's h.
  auto recDraft = [&] {
    cut::ComputeHandle res;
    auto logits = qwen4MtpForward(1, M.draftTok, M.mtpH, M.draftPos, kQ4Batch,
                                  true, &res);
    ops.barrier();
    cut::qw4::argmaxRows(ops, store, logits, M.draftArg, 1, V, ldV);
    cut::qw4::copy(ops, store, res, M.mtpH, HD);
  };
  // Verify: snapshot the recurrent states, run the trunk on the T tokens with
  // logits for every row, take each row's argmax, catch the head up.
  auto recVerify = [&] {
    for (uint32_t l = 0; l < config_.n_layers; ++l) {
      if (!layers_[l].recurrent)
        continue;
      cut::qw4::copy(ops, store, rec_states_[l].ssm, M.ssmSnap[l], ssmN);
      cut::qw4::copy(ops, store, rec_states_[l].conv, M.convSnap[l], 3 * convDim);
    }
    if (M.pleSnap)
      cut::qw4::copy(ops, store, S.pleState, M.pleSnap, S.pleHist() * HD);
    ops.barrier();
    auto embed = embedTokens(M.verTok);
    S.capture = true;
    cut::ComputeHandle res;
    auto logits = qwen4Forward(T, embed, M.verPle, M.verPos, kQ4Batch,
                               /*allLogits=*/true, &res);
    S.capture = false;
    M.verRes = res;
    ops.barrier();
    cut::qw4::argmaxRows(ops, store, logits, M.verArg, T, V, ldV);
    qwen4MtpCatchUp(T, M.verTok, res, M.verPos, kQ4Batch);
  };
  // Rollback to mAcc accepted tokens: restore the snapshot and replay them.
  auto recReplay = [&](uint32_t mAcc) {
    for (uint32_t l = 0; l < config_.n_layers; ++l) {
      const auto &layer = layers_[l];
      if (!layer.recurrent)
        continue;
      auto &st = rec_states_[l];
      cut::qw4::copy(ops, store, M.ssmSnap[l], st.ssm, ssmN);
      cut::qw4::copy(ops, store, M.convSnap[l], st.conv, 3 * convDim);
      ops.barrier();
      const uint32_t projStride = roundUp4(layer.fusedRows);
      auto conv = ops.ssmConv(S.capFused[l], layer.ssm_conv, st.conv, mAcc,
                              projStride, 0);
      ops.barrier();
      ops.gatedDeltaNet(conv, S.capFused[l], layer.ssm_a, layer.ssm_dt,
                        layer.ssm_norm, st.ssm, mAcc, config_.ssm_n_k_heads, nV,
                        roundUp4(convDim), projStride, convDim,
                        convDim + valueDim, convDim + valueDim + nV,
                        config_.norm_eps, {}, /*sigmoidGate=*/true);
    }
    if (M.pleSnap) {
      cut::qw4::copy(ops, store, M.pleSnap, S.pleState, S.pleHist() * HD);
      ops.barrier();
      cut::qw4::convHist(ops, store, S.capNormed, S.pleState, mAcc, HD,
                         S.pleHist(), HD);
    }
  };
  // Commit: the pending residual becomes verified row sel[0].
  auto recCommit = [&] {
    cut::qw4::copy(ops, store, M.verRes, M.pendingH, HD, 0, 0, M.sel, HD);
  };
  if (M.replayCB.size() != T)
    M.replayCB.assign(T, {});

  std::vector<uint32_t> d(n), tok(T), ps(T), arg(T);
  std::vector<float> ple;
  // CUT_QW4_SPEC_TIMING=1: per-phase wall time at the end.
  static const bool kTiming = std::getenv("CUT_QW4_SPEC_TIMING") != nullptr;
  using clk = std::chrono::steady_clock;
  double tDraft = 0, tVerify = 0, tRoll = 0;
  auto ms = [](clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  int y = first;
  uint32_t P = static_cast<uint32_t>(pos);
  while (static_cast<int>(out.size()) < maxTokens) {
    const auto c0 = clk::now();
    exec(M.seedCB, recSeed);
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t t = i ? d[i - 1] : static_cast<uint32_t>(y), p = P + i;
      runtime_->copyToTensor(M.draftTok, &t, 4, 0, 0, dev);
      runtime_->copyToTensor(M.draftPos, &p, 4, 0, 0, dev);
      exec(M.draftCB, recDraft);
      runtime_->copyFromTensor(M.draftArg, &d[i], 4, 0, 0, dev);
    }
    const auto c1 = clk::now();
    tok[0] = static_cast<uint32_t>(y);
    for (uint32_t i = 0; i < n; ++i)
      tok[i + 1] = d[i];
    for (uint32_t i = 0; i < T; ++i)
      ps[i] = P + i;
    const size_t histBase = S.history.size();
    if (S.pleTable) {
      qwen4PleRows(std::vector<int>(tok.begin(), tok.end()), ple);
      runtime_->copyToTensor(M.verPle, ple.data(), ple.size() * 4, 0, 0, dev);
    } else {
      S.history.insert(S.history.end(), tok.begin(), tok.end());
    }
    runtime_->copyToTensor(M.verTok, tok.data(), T * 4, 0, 0, dev);
    runtime_->copyToTensor(M.verPos, ps.data(), T * 4, 0, 0, dev);
    exec(M.verifyCB, recVerify);
    if (dispatchProfileEnabled() && stats && stats->steps == 4)
      dumpDispatchProfile(*runtime_, "qwen4 verify");
    runtime_->copyFromTensor(M.verArg, arg.data(), T * 4, 0, 0, dev);
    const auto c2 = clk::now();
    uint32_t j = 0;
    while (j < n && arg[j] == d[j])
      ++j;
    if (j < n)
      exec(M.replayCB[j + 1], [&] { recReplay(j + 1); });
    runtime_->copyToTensor(M.sel, &j, 4, 0, 0, dev);
    exec(M.commitCB, recCommit);
    S.history.resize(histBase + j + 1);
    const auto c3 = clk::now();
    tDraft += ms(c0, c1);
    tVerify += ms(c1, c2);
    tRoll += ms(c2, c3);
    for (uint32_t i = 0; i <= j; ++i)
      out.push_back(static_cast<int>(tok[i]));
    if (stats) {
      stats->steps++;
      stats->drafted += n;
      stats->accepted += j;
    }
    y = static_cast<int>(arg[j]);
    P += j + 1;
  }
  if (stats) {
    stats->nextToken = y;
    stats->nextPos = static_cast<int>(P);
  }
  if (kTiming && stats && stats->steps)
    fprintf(stderr,
            "[spec] per step: drafts %.2f ms, verify %.2f ms, rollback+commit "
            "%.2f ms (%d steps)\n",
            tDraft / stats->steps, tVerify / stats->steps, tRoll / stats->steps,
            stats->steps);
}

} // namespace gguf
