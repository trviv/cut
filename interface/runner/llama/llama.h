#pragma once

#include "gguf_reader.hpp"

#include <ComputeCommon.h>
#include <ComputeHandle.h>
#include <graph/Graph.h>
#include <graph/GraphBuilder.h>
#include <graph/GraphExecutor.h>
#include <graph/GraphOptimizer.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cut {
class Runtime;
class Operations;
} // namespace cut

namespace gguf {

/// Automatic layer placement across devices (and host RAM overflow): sets
/// CUT_DEVICE_SPLIT / CUT_HOST_LAYERS for model.load(). Honors
/// CUT_DEVICE_BUDGET_MB (per-device memory caps for testing the split
/// machinery with small models); no-op when CUT_DEVICE_SPLIT or
/// CUT_HOST_LAYERS is already set.
void autoPlaceModel(cut::Runtime &runtime, const std::string &modelPath);

/// Model hyperparameters extracted from GGUF metadata.
struct LlamaConfig {
  uint32_t dim = 0;        // embedding_length (hidden dim)
  uint32_t n_layers = 0;   // block_count
  uint32_t n_heads = 0;    // attention.head_count
  uint32_t n_kv_heads = 0; // attention.head_count_kv (for GQA)
  uint32_t vocab_size = 0; // vocab_size (from token_embd shape)
  uint32_t ffn_dim = 0;    // feed_forward_length
  uint32_t head_dim = 0;   // dim / n_heads
  uint32_t kv_dim = 0;     // head_dim * n_kv_heads
  uint32_t n_rep = 0;      // n_heads / n_kv_heads (GQA repeat factor)
  float rope_freq_base = 10000.0f;
  float norm_eps = 1e-5f;
  uint32_t max_seq_len = 512; // default matches llama.cpp n_ctx
  uint32_t rope_dim = 0;      // rotary dims per head (== head_dim unless partial)

  // Hybrid Gated DeltaNet + gated full attention (GGUF arch "qwen35", e.g.
  // Qwen3.5 / Ornith). Every full_attn_interval-th layer is full attention;
  // the rest are linear-attention (Gated DeltaNet) layers.
  bool hybrid = false;
  uint32_t full_attn_interval = 0;
  uint32_t ssm_n_k_heads = 0;  // ssm.group_count  (q/k heads)
  uint32_t ssm_n_v_heads = 0;  // ssm.time_step_rank (v heads)
  uint32_t ssm_head_dim = 0;   // ssm.state_size (q/k/v head size)
  uint32_t ssm_conv_dim() const { return (2 * ssm_n_k_heads + ssm_n_v_heads) * ssm_head_dim; }
  uint32_t ssm_value_dim() const { return ssm_n_v_heads * ssm_head_dim; }

  // Qwen4 MoE (GGUF arch "qwen4exp"): hybrid mixers as above (with a sigmoid
  // GDN output gate) plus hyper-connections, PLE embeddings and a routed MoE.
  // Its own load / forward paths live in qwen4.cpp (state: Qwen4State).
  bool qwen4 = false;
};

struct Qwen4State;

/// Weight handle that supports both plain and quantized storage.
struct WeightHandle {
  cut::ComputeHandle handle;  // plain weight (pre-transposed F16/F32)
  // Q8: Int8 [N,K] row-major (GGUF-native; [K,N] under CUT_Q8_KN=1)
  // Q4: packed nibbles [K,N/2]
  cut::ComputeHandle qValues;
  // Q8: F16 scales [N, K/32] ([K/32, N] under CUT_Q8_KN=1) / Q4: [K/32, N]
  cut::ComputeHandle qScales;
  uint32_t qCols = 0;         // original K dimension (0 = not quantized)

  // Q4_NK: row-major exact re-encode of Q4_K for the native int8 kernels
  // (CUDA sm_80+): qValues Int8 [N, K/2] (per 32-block byte j = q[j] |
  // q[j+16] << 4), qScales Int8 [N, 2*K/32] 6-bit (sc, m) per block, qSuper
  // Float16 [N, 2*K/256] (d, dmin) per 256; w = q*d*sc - dmin*m. Only proj()
  // reads it.
  //
  // Q6_NK: row-major exact re-encode of Q6_K for the same kernels: qValues
  // Int8 [N, K/2] low nibbles (Q4_NK byte layout), qHigh Int8 [N, K/4] 2-bit
  // high parts, qSub Int8 [N, K/16] scale per 16 weights, qScales Float16
  // [N, K/256] super-block scale d. Only proj() reads it.
  enum class QuantType { None, Q8_0, Q4_0, Q4_NK, Q6_NK };
  QuantType quantType = QuantType::None;
  cut::ComputeHandle qHigh; // Q6_NK only
  cut::ComputeHandle qSub;  // Q6_NK only
  cut::ComputeHandle qSuper; // Q4_NK only

  bool isQuantized() const { return quantType != QuantType::None; }
  bool isQ8() const { return quantType == QuantType::Q8_0; }
  bool isQ4() const { return quantType == QuantType::Q4_0; }
  bool isQ4NK() const { return quantType == QuantType::Q4_NK; }
  bool isQ6NK() const { return quantType == QuantType::Q6_NK; }
  /// Formats only proj() can run (not the generic matmul / graph templates).
  bool isNativeOnly() const { return isQ4NK() || isQ6NK(); }
  /// True when this handle holds a usable weight (plain or quantized).
  bool isPresent() const {
    return static_cast<bool>(handle) || static_cast<bool>(qValues);
  }
};

/// One same-format slice of a fused projection: output rows
/// [rowOffset, rowOffset + rows) come from w.
struct FusedSegment {
  uint32_t rowOffset = 0;
  WeightHandle w;
};

/// Per-layer weight handles stored on GPU.
struct LlamaLayer {
  // Attention norm
  cut::ComputeHandle attn_norm;

  // Attention weights
  WeightHandle wq;
  WeightHandle wk;
  WeightHandle wv;
  WeightHandle wo;

  // Fused QKV weight [dim, q_dim + 2*kv_dim] — set for non-quantized,
  // non-biased models. Enables single matmul + slice instead of 3 matmuls.
  WeightHandle wqkv;

  // Attention biases (optional, used by Qwen2 etc.)
  cut::ComputeHandle bq; // [dim] or empty
  cut::ComputeHandle bk; // [kv_dim] or empty
  cut::ComputeHandle bv; // [kv_dim] or empty

  // FFN norm
  cut::ComputeHandle ffn_norm;

  // FFN weights
  WeightHandle w_gate;
  WeightHandle w_up;
  WeightHandle w_down;

  // Fused gate+up weight [dim, 2*ffn_dim] — set for non-quantized F16 models.
  // Enables single matmul + slice instead of 2 separate matmuls.
  WeightHandle w_gate_up;

  // ---- Hybrid (qwen35) layers. ffn_norm holds post_attention_norm. ----
  // Rows of the fused wqkv projection output (0 = classic q|k|v layout).
  // Full-attention layers: [q | gate | k | v], with q/gate de-interleaved
  // and the partial-rotary dims of q/k permuted at load (see llama.cpp).
  // Gated DeltaNet layers: wqkv is the fused input projection
  // [conv qkv | z | beta | alpha] and wo is ssm_out.
  uint32_t fusedRows = 0;
  // Native-format split of wqkv (then wqkv is empty): consecutive Q4_K /
  // Q6_K constituents of the fused projection kept in their own formats
  // (Q4_NK / Q6_NK) instead of all requantized to Q8_0. Each segment writes
  // its rows of the shared [M, fusedRows] output (projFused()).
  std::vector<FusedSegment> wqkvSegs;
  bool recurrent = false;              // Gated DeltaNet layer
  cut::ComputeHandle q_norm, k_norm;   // [head_dim] QK-norm weights
  cut::ComputeHandle ssm_conv;         // [conv_dim, 4] depthwise conv weight
  cut::ComputeHandle ssm_a;            // [n_v_heads] = -exp(A_log)
  cut::ComputeHandle ssm_dt;           // [n_v_heads] dt bias
  cut::ComputeHandle ssm_norm;         // [ssm_head_dim] gated-norm weight
};

/// Per-layer KV cache stored on GPU.
struct KVCache {
  cut::ComputeHandle k_cache; // [max_seq_len, kv_dim] on GPU
  cut::ComputeHandle v_cache; // [max_seq_len, kv_dim] on GPU
  uint32_t seq_len = 0;       // Number of cached positions
};

/// Per-layer recurrent state of a Gated DeltaNet layer (on GPU, Float32).
struct RecurrentState {
  cut::ComputeHandle conv; // [3, conv_dim] last conv inputs, oldest first
  cut::ComputeHandle ssm;  // [n_v_heads, head_dim, head_dim] delta-rule state
};

/// A pre-built, optimized computation graph with handles to rebindable inputs.
struct GraphTemplate {
  std::unique_ptr<cut::graph::Graph> graph;
  cut::graph::Graph preOptGraph; // snapshot before optimization passes
  std::vector<uint32_t> dynamicInputIds;
  std::vector<cut::graph::PassStats> stats; // optimization statistics
};

/// Pre-built graph templates for one transformer layer.
struct LayerGraphs {
  GraphTemplate qkvProjection;
  GraphTemplate attnOutputResidual;
  GraphTemplate ffnResidual;
};

/// Result from autoregressive generation, including timing breakdown.
struct GenerationResult {
  std::vector<int> tokens; // all tokens (prompt + generated)
  double prefillMs = 0.0;  // time to process prompt tokens
  double generateMs = 0.0; // time for autoregressive generation only
  int promptTokens = 0;    // number of prompt tokens processed
  int generatedTokens = 0; // number of new tokens generated
};

/// LLaMA model that loads from GGUF and runs inference using CUT operators.
class LlamaModel {
public:
  LlamaModel();
  ~LlamaModel();

  // Non-copyable
  LlamaModel(const LlamaModel &) = delete;
  LlamaModel &operator=(const LlamaModel &) = delete;

  /// Load model from GGUF file onto GPU.
  /// @param gguf_path Path to the GGUF model file.
  /// @param runtime Initialized CUT runtime.
  /// @param n_ctx Context size (KV cache length). 0 = use default (512).
  ///              Capped to the model's context_length from GGUF metadata.
  void
  load(const std::string &gguf_path, cut::Runtime &runtime, uint32_t n_ctx = 0);

  /// Run a single forward pass for one token at the given position.
  /// @param token_id The input token ID.
  /// @param pos The sequence position (0-indexed).
  /// @return ComputeHandle to argmax result buffer.
  cut::ComputeHandle forward(int token_id, int pos);

  /// Run one greedy decode step: forward pass at @p pos, returning the
  /// argmax token id. Streaming-friendly alternative to generate().
  int decodeStep(int token_id, int pos);

  /// Copies the raw logits (before repetition penalty / stop suppression) of
  /// the last decodeStep or prefill to @p out, resized to vocab_size. For
  /// host-side sampling; decodeStep's return value stays the GPU argmax.
  void readLogits(std::vector<float> &out);

  /// Suppress (or restore) EOS and registered stop tokens in the logits.
  /// Mirrors generate()'s early-token suppression for external decode loops
  /// (e.g. the server): call with true before the first tokens, false after.
  void setStopTokensSuppressed(bool suppressed);

  /// Free the pooled prefill intermediates of the last request (keeping a
  /// small pool for the decode-sized buffers). Call when a request is done:
  /// the buffer pool keys on exact sizes, so without this every new prompt
  /// length grows resident VRAM. generate() does it itself. CUT_KEEP_POOL=1
  /// disables it.
  void releaseTransientBuffers();

  /// Prefill: process all prompt tokens in one command buffer submission.
  /// Populates KV cache for all positions. Returns argmax of last token.
  int prefill(const std::vector<int> &tokens);

  /// Batched prefill: processes all prompt tokens simultaneously using
  /// M=N matmul (GEMM) instead of N separate M=1 calls (GEMV).
  /// Gives ~10x prefill speedup on GPU.
  int prefillBatched(const std::vector<int> &tokens);

  /// One chunk of prefillBatched: tokens at positions [posOffset,
  /// posOffset + N); computes logits (and returns the argmax) only when
  /// lastChunk, else returns -1.
  int prefillBatchedChunk(const std::vector<int> &tokens, uint32_t posOffset,
                          bool lastChunk);

  /// Autoregressive generation from prompt tokens.
  /// @param prompt_tokens Input token IDs.
  /// @param max_new_tokens Maximum tokens to generate.
  /// @param repeat_penalty Repetition penalty (1.0 = disabled, >1.0 penalizes).
  /// @param repeat_last_n Lookback window for repetition penalty (0 = all).
  /// @param forceMinNewTokens If >= 0, overrides the internal minNewTokens
  ///        heuristic: EOS/stop tokens are suppressed and generation does not
  ///        stop early until this many tokens have been produced (used to force
  ///        a fixed-length decode for benchmarking). -1 = default heuristic.
  /// @return GenerationResult with tokens and timing breakdown.
  GenerationResult generate(const std::vector<int> &prompt_tokens,
                            int max_new_tokens,
                            float repeat_penalty = 1.05f,
                            int repeat_last_n = 64,
                            int forceMinNewTokens = -1);

  /// Reset KV cache for a new generation.
  void resetCache();

  /// Encode text to token IDs using BPE (SentencePiece).
  std::vector<int> tokenize(const std::string &text) const;

  /// Decode token IDs to text using the GGUF vocabulary.
  std::string detokenize(const std::vector<int> &tokens) const;

  /// Access config.
  const LlamaConfig &config() const { return config_; }

  /// Look up a token string in the vocabulary, returns -1 if not found.
  int tokenId(const std::string &token) const {
    auto it = token_to_id_.find(token);
    return it != token_to_id_.end() ? it->second : -1;
  }

  int eosTokenId() const { return eos_token_id_; }

  /// Add extra stop token IDs (in addition to eos_token_id_).
  void addStopToken(int token_id) { stopTokenIds_.push_back(token_id); }

  /// Speculative decoding counters (decodeSpeculative).
  struct SpecStats {
    int steps = 0, drafted = 0, accepted = 0;
    /// Where decoding continues (decodeStep(nextToken, nextPos) or another
    /// decodeSpeculative call).
    int nextToken = -1, nextPos = -1;
  };

  /// qwen4exp loaded with CUT_QW4_MTP=<n>: greedy speculative decoding with
  /// the model's MTP head drafting n tokens per step. Starts from `first`,
  /// the token at position `pos` (what prefill returned), and appends at
  /// least maxTokens tokens (first included; the last step's accepted tokens
  /// are all kept, so up to n more) to out; equal to greedy decodeStep()
  /// output up to numerics.
  void decodeSpeculative(int first, int pos, int maxTokens,
                         std::vector<int> &out, SpecStats *stats = nullptr);

  /// Enable or disable per-dispatch GPU profiling.
  /// When enabled, each graph execution logs per-operation GPU timing.
  void setProfilingEnabled(bool enabled);

private:
  /// Drops the recorded decode command buffers so the next decodeStep
  /// re-records them.
  void invalidateDecodeGraphs();

  // ---- qwen4exp (qwen4.cpp) ----
  std::unique_ptr<Qwen4State> q4_;
  /// Loads every qwen4exp weight and allocates its state (called by load()
  /// once the config and tokenizer are read).
  void loadQwen4(const GGUFReader &reader);
  /// The layer stack + final mixer + LM head over T tokens whose embeddings
  /// are `embed` [T, dim] and PLE embeddings `pleEmb` [T, dim]. Returns the
  /// logits of the last token. decode: T == 1, positions from the runtime
  /// params buffer (recordable once); else positions from posBuf.
  cut::ComputeHandle qwen4Forward(uint32_t T, const cut::ComputeHandle &embed,
                                  const cut::ComputeHandle &pleEmb,
                                  const cut::ComputeHandle &posBuf, int mode,
                                  bool allLogits = false,
                                  cut::ComputeHandle *resOut = nullptr);
  /// The MTP head over T tokens with trunk residuals h [T, hc*dim]: returns
  /// the last row's logits (when head) and its own residual in resOut.
  cut::ComputeHandle qwen4MtpForward(uint32_t T, const cut::ComputeHandle &tokens,
                                     const cut::ComputeHandle &h,
                                     const cut::ComputeHandle &posBuf, int mode,
                                     bool head, cut::ComputeHandle *resOut);
  /// Runs the MTP head over a processed batch (fills its KV cache).
  void qwen4MtpCatchUp(uint32_t T, const cut::ComputeHandle &tokens,
                       const cut::ComputeHandle &res,
                       const cut::ComputeHandle &posBuf, int mode);
  /// Token mixer of layer l (Gated DeltaNet or gated attention + output
  /// projection) over x [T, dim]; returns [T, dim].
  cut::ComputeHandle qwen4Mixer(uint32_t l, const cut::ComputeHandle &x,
                                uint32_t T, const cut::ComputeHandle &posBuf,
                                int mode);
  /// QSA gated attention of layer l: from the fused [q | gate | k | v]
  /// projection (and the mixer input x for the indexer) to the gated
  /// attention output [T, n_heads * head_dim] (before the output projection).
  struct QuantizedActs;
  cut::ComputeHandle qwen4Attention(uint32_t l, const cut::ComputeHandle &x,
                                    QuantizedActs &xq,
                                    const cut::ComputeHandle &fused, uint32_t T,
                                    const cut::ComputeHandle &posBuf,
                                    int mode);
  /// Routed + shared-expert MoE FFN of layer l over x [T, dim].
  cut::ComputeHandle qwen4Moe(uint32_t l, const cut::ComputeHandle &x,
                              uint32_t T);
  /// Hyper-connection mixer tail: from xn [T, hc*dim] (normed streams) the
  /// low-rank projection (lo | inject, returned in `li`) and the stream mix
  /// [T, dim].
  cut::ComputeHandle qwen4HcMix(const cut::ComputeHandle &xn,
                                const WeightHandle &down,
                                const WeightHandle &up, uint32_t T,
                                cut::ComputeHandle &li);
  int prefillQwen4Chunk(const std::vector<int> &tokens, uint32_t posOffset,
                        bool lastChunk);
  cut::ComputeHandle forwardQwen4(int token_id, int pos);
  /// Zeroes the recurrent / PLE state and the token history in place (the
  /// recorded decode command buffer stays valid).
  void resetQwen4State();
  /// PLE embeddings [n, dim] of `tokens` appended to q4_->history (the
  /// n-gram context reads the tokens before them).
  void qwen4PleRows(const std::vector<int> &tokens, std::vector<float> &out);
  /// Start faulting in the PLE table rows of tokens [start, start + count)
  /// (n-gram context from `tokens`) on a background thread; waits for the
  /// previous one. count == 0 only waits.
  void qwen4PleWarm(const std::vector<int> &tokens, uint32_t start,
                    uint32_t count);
  /// Upload a Q4_K / Q6_K tensor as Q4_NK / Q6_NK (scaled by `scale` when not
  /// 1, exactly for powers of two), else as Q8_0 / plain.
  WeightHandle uploadNK(const GGUFReader &reader, const std::string &name,
                        size_t deviceId);

  LlamaConfig config_;
  cut::Runtime *runtime_ = nullptr;

  // Weights
  cut::ComputeHandle embeddingTable_; // [vocab_size, dim] on GPU
  // When true the token embedding is gathered as a column of the (tied) LM
  // head via embeddingCol, and embeddingTable_ is left unset. Saves a full
  // [vocab, dim] copy of weights the head already holds.
  bool embedFromHead_ = false;
  cut::ComputeHandle
      tokenIdBuffer_; // 1-element UInt32 for GPU embedding lookup
  std::vector<LlamaLayer> layers_;
  cut::ComputeHandle output_norm_;
  WeightHandle output_weight_; // LM head [dim, vocab_size]

  // KV cache (per layer; empty handles for Gated DeltaNet layers)
  std::vector<KVCache> kv_caches_;
  // Recurrent state (per layer; empty handles for attention layers)
  std::vector<RecurrentState> rec_states_;
  /// Zero every Gated DeltaNet layer's conv and delta-rule state.
  void resetRecurrentState();

  // ---- Device placement (multi-GPU pipeline split) ----
  // Device id per layer (contiguous runs form pipeline segments). Parsed
  // from CUT_DEVICE_SPLIT ("n0,n1,..." = layer counts per runtime device);
  // default: all layers on device 0.
  std::vector<uint32_t> layerDevice_;
  // First layer index of each contiguous same-device segment.
  std::vector<uint32_t> segmentStart_;
  size_t firstDevice_ = 0; ///< Device of layer 0 (embedding lives here).
  size_t lastDevice_ = 0;  ///< Device of the last layer (logits/sampling).

  // ---- Per-device replicas, indexed by runtime device id ----
  // Only devices used by the placement are populated.
  std::vector<cut::ComputeHandle> ropeCosGpu_;
  std::vector<cut::ComputeHandle> ropeSinGpu_;
  std::vector<cut::ComputeHandle> runtimeParamsBuffers_; // {pos, seqLen} each
  std::vector<cut::ComputeHandle> hiddenBuffers_; // [dim] segment entry buffer
  std::vector<cut::ComputeHandle> attnOutBuffers_;
  // [ssm_value_dim] Gated DeltaNet output per device (hybrid models only).
  std::vector<cut::ComputeHandle> ssmOutBuffers_;
  // [dim] Float16 destination for the embedding lookup; cast to Float32 into
  // the forward pass. The embedding table is Float16 to halve its VRAM.
  std::vector<cut::ComputeHandle> embedOutBuffers_;

  // ---- Per-segment cached command buffers ----
  std::vector<cut::ComputeHandle> cachedDecodeCBs_;
  std::vector<cut::ComputeHandle> segmentDecodeOut_; // stable output per segment
  bool decodeCBCached_ = false;
  std::vector<cut::ComputeHandle> cachedPrefillCBs_;
  std::vector<cut::ComputeHandle> segmentPrefillOut_;
  bool prefillCBCached_ = false;

  // Per-device graph executors (indexed by device id).
  std::vector<std::unique_ptr<cut::graph::GraphExecutor>> executors_;

  // Vocabulary from GGUF metadata (token_id -> text)
  std::vector<std::string> vocab_;
  std::vector<float> scores_;
  std::unordered_map<std::string, int> token_to_id_;

  // Tokenizer type and BPE merge data
  std::string tokenizerModel_; // "llama" (SPM) or "gpt2" (BPE)
  std::string tokenizerPre_;   // tokenizer.ggml.pre (BPE pre-tokenizer)
  std::vector<std::string> merges_;
  std::unordered_map<std::string, int> mergePriority_; // "a b" -> rank
  int bos_token_id_ = 1;
  bool addBosToken_ = true;
  int eos_token_id_ = 2;
  std::vector<int> stopTokenIds_;

  // Special tokens (e.g. <|im_start|>) sorted longest-first for matching
  std::vector<std::pair<std::string, int>> specialTokens_;

  // GPT-2 byte-level encoding tables (built when tokenizerModel_ == "gpt2")
  std::string byteToUnicode_[256];                         // byte → UTF-8 char
  std::unordered_map<std::string, uint8_t> unicodeToByte_; // reverse mapping

  // Pre-allocated buffers for command buffer reuse
  cut::ComputeHandle logitsOutput_;         // stable logits handle
  cut::ComputeHandle penaltyFactorsBuffer_; // [vocab_size] Float32, device
  // Host mirror of penaltyFactorsBuffer_ and the ids whose factor is not 1.
  std::vector<float> penaltyHost_;
  std::vector<int> penaltyTouched_;
  /// Make the GPU factors 1.0 everywhere except `entries` (id, factor),
  /// writing only the entries that differ from what the buffer holds.
  void setPenaltyFactors(const std::vector<std::pair<int, float>> &entries);
  cut::ComputeHandle argmaxResultBuffer_;   // [1] Float32 — argmax output

  // GPT-2 BPE tokenization (used when tokenizerModel_ == "gpt2")
  std::vector<int> tokenizeBPE(const std::string &text) const;
  void encodeBPESegment(const std::string &segment,
                        std::vector<int> &ids) const;
  void buildGPT2ByteEncoder();

  /// Prefill forward: embedding + layers only (no logits/penalty/argmax).
  /// Uses a separate cached CB from decode. Populates KV cache at pos.
  void forwardPrefill(int token_id, int pos);

  // Helper: upload 1D float vector to GPU
  cut::ComputeHandle uploadVector(const std::vector<float> &data, size_t deviceId);

  // Helper: upload 2D float data to GPU
  cut::ComputeHandle
  uploadMatrix(const float *data, uint32_t rows, uint32_t cols, size_t deviceId);

  // Helper: upload weight in native precision (F16 stays F16, etc.)
  cut::ComputeHandle uploadWeight(const GGUFReader &reader,
                                  const std::string &name,
                                  const std::vector<uint32_t> &shape,
                                  size_t deviceId);

  // Helper: concatenate multiple F16 tensors row-wise, upload, and transpose.
  // Used for fused QKV and fused gate+up weights.
  // Optional rowPerms[i][newRow] = oldRow reorders constituent i's rows (an
  // empty entry keeps it as is); used to lay out qwen35 projections.
  cut::ComputeHandle uploadFusedF16(
      const GGUFReader &reader,
      const std::vector<std::string> &names,
      size_t deviceId,
      const std::vector<std::vector<uint32_t>> &rowPerms = {});

  // Same, for Q8_0 weights: concatenates the int8 values and f16 scales
  // row-wise so QKV / gate+up can be fused WITHOUT dequantizing.
  /// Emits the token-embedding lookup and returns the Float32 hidden state.
  cut::Tensor embedTokens(const cut::Tensor &indices,
                          const cut::Tensor &preallocOutput = {});

  WeightHandle uploadFusedQ8(
      const GGUFReader &reader,
      const std::vector<std::string> &names,
      size_t deviceId,
      const std::vector<std::vector<uint32_t>> &rowPerms = {});

  /// Fused projection for a hybrid layer: Q8 when every constituent is
  /// Q8-able (F32/F16 constituents are quantized too), else fp16.
  WeightHandle uploadFusedHybrid(
      const GGUFReader &reader,
      const std::vector<std::string> &names,
      size_t deviceId,
      const std::vector<std::vector<uint32_t>> &rowPerms = {});

  /// Load the qwen35-specific tensors of layer i (attention or Gated
  /// DeltaNet mixer, norms). FFN weights are loaded by the common path.
  void loadHybridMixer(const GGUFReader &reader, uint32_t i);

  // Read a tensor as Q8_0 blocks: raw for native Q8_0, otherwise
  // CPU-dequantized and requantized (Q5_0/K-quants -> Q8_0).
  GGUFReader::Q8SeparatedData readAsQ8(const GGUFReader &reader,
                                       const std::string &name);

  // Helper: upload weight, using Q8 separated path if Q8_0
  WeightHandle uploadWeightMaybeQuantized(const GGUFReader &reader,
                                          const std::string &name,
                                          uint32_t rows,
                                          uint32_t cols,
                                          size_t deviceId);

  // Helper: perform matmul in graph using either plain or Q8 path
  cut::Tensor graphWeight(cut::graph::GraphBuilder &builder,
                          const WeightHandle &wh,
                          const cut::Tensor &activation);

  // Precompute RoPE tables
  void precomputeRoPE();

  // Graph-based execution
  std::vector<LayerGraphs> layerGraphs_;
  GraphTemplate logitsGraph_;

  void buildGraphTemplates();
  GraphTemplate buildQKVProjectionGraph(const LlamaLayer &layer, size_t deviceId);
  GraphTemplate buildAttnOutputResidualGraph(const LlamaLayer &layer, size_t deviceId);
  GraphTemplate buildFFNResidualGraph(const LlamaLayer &layer, size_t deviceId);
  GraphTemplate buildLogitsGraph();
  std::vector<cut::Tensor>
  executeGraph(GraphTemplate &tpl,
               const std::vector<cut::ComputeHandle> &dynamicHandles,
               size_t deviceId);

  /// Split fused QKV output into Q, K, V views (with barrier),
  /// or pass through separate Q/K/V from the graph.
  void splitQKV(const std::vector<cut::Tensor> &qkv,
                cut::ComputeHandle &q,
                cut::ComputeHandle &k,
                cut::ComputeHandle &v,
                size_t deviceId);

  /// Single-token attention of q over a layer's cache into attnOutBuffers_.
  void decodeAttention(cut::Operations &ops, const cut::Tensor &q,
                       const KVCache &cache, size_t dev);

  /// Run one transformer layer: QKV projection → attention → FFN → residual.
  /// Returns the updated hidden state.
  cut::ComputeHandle runLayer(uint32_t layerIdx,
                              const cut::ComputeHandle &hidden);

  /// Whether Q4_K / Q6_K weights of a layer are uploaded as Q4_NK / Q6_NK
  /// (hybrid models on devices with int8 tensor cores; CUT_NO_Q4NK=1 disables
  /// both, CUT_NO_Q6NK=1 only Q6_NK).
  bool useQ4NK(const std::string &name, size_t deviceId) const;
  bool useQ6NK(const std::string &name, size_t deviceId) const;

  /// Upload a Q6_K tensor [N, K] re-encoded as Q6_NK. Returns an empty
  /// handle when the shape cannot be re-encoded (K % 256 != 0).
  WeightHandle uploadQ6NK(const std::vector<uint8_t> &raw, uint32_t N,
                          uint32_t K, size_t deviceId);

  /// Final norm + LM head for a [dim] hidden state on device dev: the logits
  /// graph template, or proj() when the head is in a native-only format.
  cut::ComputeHandle computeLogits(const cut::ComputeHandle &hidden, size_t dev);
  /// Layers whose output projection / FFN hold Q4_NK weights: they run those
  /// parts through proj() instead of the attnOutputResidual / ffnResidual
  /// graph templates (which are not built for them).
  std::vector<uint8_t> layerDirect_;

  /// runLayer for hybrid (qwen35) models: gated full attention or Gated
  /// DeltaNet mixer, then the shared FFN.
  cut::ComputeHandle runHybridLayer(uint32_t layerIdx,
                                    const cut::ComputeHandle &hidden);

  /// Activations quantized for the int8 GEMM, cached per input so several
  /// projections of the same tensor (gate + up) quantize it once.
  struct QuantizedActs {
    cut::ComputeHandle values, scales;
  };

  /// Projection y = x * W (+ fused epilogue) for x [M, K] or [K]: the native
  /// int8 kernels for Q4_NK weights, and for row-major Q8_0 weights at M >= 16
  /// on devices with int8 tensor cores; otherwise the generic matmul.
  /// fusion: 0 none, 1 silu(y), 2 y + d, 3 y * d.
  /// out / strideC: write C into out with rows strideC floats apart
  /// (native int8 kernels only; see QGemmOp.h).
  cut::ComputeHandle proj(size_t deviceId,
                          const cut::ComputeHandle &x,
                          QuantizedActs &xq,
                          const WeightHandle &w,
                          uint32_t fusion = 0,
                          const cut::ComputeHandle &d = {},
                          const cut::ComputeHandle &out = {},
                          uint32_t strideC = 0);

  /// RMSNorm of x by weight, quantized straight into xq for the int8 kernels
  /// (one fused dispatch instead of rmsNorm + quantizeRowsQ8). Returns false,
  /// leaving xq empty, when the device or row length does not support it;
  /// callers only use it when every consumer of the normed rows is native.
  bool normQuantized(size_t deviceId, const cut::ComputeHandle &x,
                     const cut::ComputeHandle &weight, QuantizedActs &xq);

  /// The layer's fused input projection: proj() of wqkv, or of each of its
  /// wqkvSegs into one shared [M, fusedRows] buffer.
  cut::ComputeHandle projFused(size_t deviceId,
                               const cut::ComputeHandle &x,
                               QuantizedActs &xq,
                               const LlamaLayer &layer);

  /// Native-format split of a fused projection (see LlamaLayer::wqkvSegs).
  /// Empty when any constituent is not a re-encodable Q4_K / Q6_K tensor or
  /// a segment would start off a 256-byte view boundary.
  std::vector<FusedSegment> uploadFusedNative(
      const GGUFReader &reader,
      const std::vector<std::string> &names,
      size_t deviceId,
      const std::vector<std::vector<uint32_t>> &rowPerms = {});

  /// prefillBatched mixer for one hybrid layer over N tokens: returns the
  /// hidden state after the mixer + residual (FFN not included).
  /// normedQ: normed already quantized (see normQuantized), or null.
  cut::ComputeHandle prefillHybridMixer(uint32_t layerIdx,
                                        const cut::ComputeHandle &normed,
                                        const cut::ComputeHandle &hidden,
                                        uint32_t N,
                                        const cut::ComputeHandle &posBuf,
                                        const QuantizedActs *normedQ = nullptr);

  /// Operations for a given device id.
  cut::Operations &opsAt(size_t deviceId) const;

  /// Parse CUT_DEVICE_SPLIT and fill layerDevice_/segmentStart_/first/last.
  void computeLayerPlacement();

  /// Returns true when the given layer starts a new pipeline segment.
  bool isSegmentStart(uint32_t layerIdx) const;

  // Layers whose big weight matrices live in host memory (CUT_HOST_LAYERS).
  // Compute stays on the layer's device; weights are read over PCIe.
  std::vector<uint8_t> layerHostResident_;

  /// Re-create a tensor in host-resident mapped memory (same shape/dtype).
  cut::ComputeHandle demoteToHost(const cut::ComputeHandle &t, size_t deviceId);
  /// Demote all set handles of a WeightHandle to host memory.
  void demoteWeight(WeightHandle &wh, size_t deviceId);
  /// Demote a layer's large weight matrices (norms/biases stay device-local).
  void demoteLayerWeights(LlamaLayer &layer, size_t deviceId);
};

} // namespace gguf
