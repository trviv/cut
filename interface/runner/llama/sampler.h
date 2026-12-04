/**
 * Host-side token sampling for gguf_server: temperature, top-k, top-p,
 * min-p and a presence penalty over the logits of one decode step.
 *
 * Reasoning models (Qwen3.x and derivatives such as Ornith) loop under greedy
 * decoding: once a thought or tool call repeats, repeating it again stays the
 * most likely continuation. Sampling with the model's recommended settings
 * breaks those cycles.
 */
#pragma once

#include <cstdint>
#include <random>
#include <unordered_set>
#include <vector>

namespace gguf {

struct SamplingParams {
  /// <= 0 means greedy (argmax after penalties).
  float temperature = 0.6f;
  /// Keep the k most likely tokens (0 = no limit; capped at kMaxCandidates).
  int topK = 20;
  /// Keep the smallest set of tokens whose probability reaches topP.
  float topP = 0.95f;
  /// Drop tokens less likely than minP times the most likely one.
  float minP = 0.0f;
  /// Subtracted from the logit of every token already generated in this
  /// response (OpenAI/vLLM semantics).
  float presencePenalty = 0.0f;

  bool greedy() const { return temperature <= 0.0f; }
  /// True when the GPU argmax gives the same token (no host work needed).
  bool argmaxEquivalent() const { return greedy() && presencePenalty == 0.0f; }
};

class Sampler {
public:
  /// Without topK, top-p / min-p consider at most this many tokens; the
  /// probability mass past them is negligible for any practical topP.
  static constexpr int kMaxCandidates = 1024;

  Sampler(const SamplingParams &params, uint64_t seed);

  /// Picks the next token from @p logits. Tokens in @p banned are never
  /// picked; @p generated are the tokens produced so far in this response
  /// (for the presence penalty).
  int sample(std::vector<float> &logits,
             const std::vector<int> &banned,
             const std::unordered_set<int> &generated);

private:
  SamplingParams p_;
  std::mt19937_64 rng_;
  std::vector<int> cand_;
};

} // namespace gguf
