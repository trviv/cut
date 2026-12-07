#pragma once

// Internal to the llama runner: qwen4exp (Qwen4 MoE: hyper-connections, PLE
// n-gram embeddings, Gated DeltaNet + gated attention, 256-expert MoE) model
// state, shared by llama.cpp and qwen4.cpp.

#include "llama.h"

namespace cut {
class Runtime;
}

#include "impl/qwen4/Qwen4Op.h"

#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace gguf {

// Shared host-side helpers defined in llama.cpp.
bool dispatchProfileEnabled();
void dumpDispatchProfile(cut::Runtime &rt, const char *tag);
uint16_t f32ToF16(float v);
float f16ToF32(uint16_t h);
bool requantizeQ4KToNK(const std::vector<uint8_t> &raw, uint32_t N, uint32_t K,
                       std::vector<uint8_t> &values,
                       std::vector<uint8_t> &scaleMin,
                       std::vector<uint16_t> &superDm);
bool requantizeQ6KToNK(const std::vector<uint8_t> &raw, uint32_t N, uint32_t K,
                       std::vector<uint8_t> &lo, std::vector<uint8_t> &hi,
                       std::vector<uint8_t> &sc, std::vector<uint16_t> &d);

/// Per-layer qwen4exp weights beyond the mixer (which lives in LlamaLayer:
/// wqkvSegs / wo / q_norm / k_norm / ssm_*).
struct Qwen4Layer {
  // Hyper-connection mixers before the token mixer and before the MoE. The
  // norm weights [hc * dim] carry the 1/hc stream mean (exact: a power of 2).
  cut::ComputeHandle hcAttnNorm, hcFfnNorm;
  WeightHandle hcAttnDown, hcFfnDown; // [hc*dim -> lowRank + hc] (lo | inject)
  WeightHandle hcAttnUp, hcFfnUp;     // [lowRank -> hc*dim]

  // MoE: router [dim, nExp + 1] Float32 (column nExp = shared expert gate),
  // experts stacked with the shared expert as expert nExp.
  cut::ComputeHandle router;
  cut::qw4::MoeQ4 gate, up; // [(nExp+1) * ffExp, dim]
  bool downQ6 = false;
  cut::qw4::MoeQ4 downQ4; // [(nExp+1) * dim, ffExp]
  cut::qw4::MoeQ6 downQ6w;
  bool hostExperts = false; // expert stacks in pinned host memory

  // PLE (one layer).
  bool ple = false;
  WeightHandle pleKey;   // [dim -> hc*dim]
  WeightHandle pleValue; // [dim -> dim]
  cut::ComputeHandle pleNormQ, pleNormK, pleNormC; // [hc*dim]
  cut::ComputeHandle pleConvW;                     // [hc*dim, K]

  // QSA (full-attention layers): indexer projections + norms, the quantized
  // KV cache, pooled indexer keys [maxBlocks, 128] fp16 and the raw keys of
  // the trailing incomplete block [4, 128].
  WeightHandle idxQ, idxK;
  cut::ComputeHandle idxQNorm, idxKNorm;
  cut::qw4::QuantKv kv;
  cut::ComputeHandle pooled, carry;
};

// Forward modes: chunked prefill (positions from a buffer, indexer sized for
// the chunk), single-token decode (positions from the runtime params) and a
// recorded batch of a few tokens (positions from a mapped buffer).
enum : int { kQ4Prefill = 0, kQ4Decode = 1, kQ4Batch = 2 };

/// MTP speculative decoding state (CUT_QW4_MTP=<draft tokens>).
struct Qwen4Mtp {
  uint32_t nDraft = 0, layer = 0;
  WeightHandle ehProj, headDown, headUp;
  cut::ComputeHandle enorm, hnorm, headNorm;
  cut::ComputeHandle pendingH, mtpH;               // trunk / head residuals [hc*dim]
  cut::ComputeHandle draftTok, draftPos, draftArg; // draft step io
  cut::ComputeHandle verTok, verPos, verPle, verArg, sel, verRes;
  std::vector<cut::ComputeHandle> ssmSnap, convSnap;
  cut::ComputeHandle pleSnap;
  cut::ComputeHandle seedCB, draftCB, verifyCB, commitCB;
  std::vector<cut::ComputeHandle> replayCB; // [m]: roll back to m tokens
};

struct Qwen4State {
  uint32_t hc = 4, lowRank = 256, nExp = 256, topK = 8, ffExp = 512;
  uint32_t slots() const { return topK + 1; }

  std::vector<Qwen4Layer> layers;

  // Final hyper-connection mixer (it is the output norm).
  cut::ComputeHandle headNorm;
  WeightHandle headDown, headUp;

  // PLE n-gram hash embedding table, read from the mapped GGUF file.
  uint32_t pleLayer = ~0u, pleNgram = 0, pleHeadsPer = 0, pleConvK = 0;
  uint32_t pleHeadDim = 0;
  int pleEos = -1;
  std::vector<uint64_t> pleMult, pleOff, pleVocab;
  const uint8_t *pleTable = nullptr; // Q5_0 rows of pleHeadDim
  size_t pleRowBytes = 0;
  void *mapBase = nullptr;
  size_t mapLen = 0;
  cut::ComputeHandle pleState; // [H, hc*dim] conv history
  uint32_t pleHist() const { return (pleConvK - 1) * pleNgram; }
  uint32_t pleHeads() const { return (pleNgram - 1) * pleHeadsPer; }

  // Tokens of the sequence so far (PLE n-gram context).
  std::vector<int> history;
  // Chunked prefill: background thread faulting in the next chunk's table
  // rows while the GPU runs the current one.
  std::thread pleWarm;

  // Decode: PLE embedding row [dim] written by the host before each step.
  cut::ComputeHandle pleDecodeBuf;

  // QSA: indexer heads / head size, blocks selected per query, KV bits.
  uint32_t idxHeads = 4, idxDim = 128, topBlocks = 512, kvBits = 4;
  uint32_t kpool = 4;
  cut::qw4::Qw4Rope rope;
  uint32_t chunkEnd = 0; // prefill: position after the current chunk

  // Prefill staging of host-resident expert stacks, one matrix at a time:
  // a VRAM buffer viewed as part of a gate / up stack or of a Q4 / Q6 down
  // stack (all at offset 0).
  // Each stack goes through it in parts of stageExperts experts.
  cut::ComputeHandle stageBuf;
  cut::qw4::MoeQ4 stageGateUp, stageDownQ4;
  cut::qw4::MoeQ6 stageDownQ6;
  uint32_t stageExperts = 0;

  Qwen4Mtp mtp;
  // Verify-pass capture of the Gated DeltaNet input projections (per layer)
  // and the PLE conv rows, replayed on rollback.
  bool capture = false;
  std::vector<cut::ComputeHandle> capFused;
  cut::ComputeHandle capNormed;

  ~Qwen4State();
};

} // namespace gguf
