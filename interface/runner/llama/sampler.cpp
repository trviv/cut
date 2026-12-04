#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace gguf {

Sampler::Sampler(const SamplingParams &params, uint64_t seed)
    : p_(params), rng_(seed) {}

int Sampler::sample(std::vector<float> &logits,
                    const std::vector<int> &banned,
                    const std::unordered_set<int> &generated) {
  const int vocab = static_cast<int>(logits.size());
  constexpr float kNegInf = -std::numeric_limits<float>::infinity();
  if (p_.presencePenalty != 0.0f)
    for (int t : generated)
      if (t >= 0 && t < vocab)
        logits[t] -= p_.presencePenalty;
  for (int t : banned)
    if (t >= 0 && t < vocab)
      logits[t] = kNegInf;

  if (p_.greedy())
    return static_cast<int>(std::max_element(logits.begin(), logits.end()) -
                            logits.begin());

  // Top-k candidates, most likely first. The vocabulary scan is the
  // per-token cost: a small k keeps a sorted list in one pass (almost every
  // logit fails the first comparison); a large k (or none) pre-filters to
  // tokens within 20 temperatures of the best (relative probability under
  // e^-20) and partially sorts those.
  const int limit =
      p_.topK > 0 ? std::min(p_.topK, kMaxCandidates) : kMaxCandidates;
  auto byLogit = [&](int a, int b) { return logits[a] > logits[b]; };
  cand_.clear();
  if (limit <= 64) {
    for (int i = 0; i < vocab; ++i) {
      const float v = logits[i];
      if (static_cast<int>(cand_.size()) == limit) {
        if (!(v > logits[cand_.back()]))
          continue;
        cand_.pop_back();
      }
      auto at = std::upper_bound(cand_.begin(), cand_.end(), i, byLogit);
      cand_.insert(at, i);
    }
  } else {
    const float best = *std::max_element(logits.begin(), logits.end());
    const float floor = best - 20.0f * p_.temperature;
    for (int i = 0; i < vocab; ++i)
      if (logits[i] >= floor)
        cand_.push_back(i);
    const int k = std::min(limit, static_cast<int>(cand_.size()));
    std::partial_sort(cand_.begin(), cand_.begin() + k, cand_.end(), byLogit);
    cand_.resize(k);
  }
  const int k = static_cast<int>(cand_.size());

  // Softmax at the temperature, then top-p and min-p cuts.
  std::vector<double> prob(k);
  const double top = logits[cand_[0]];
  double sum = 0.0;
  for (int i = 0; i < k; ++i) {
    prob[i] = std::exp((logits[cand_[i]] - top) / p_.temperature);
    sum += prob[i];
  }
  int keep = k;
  double cum = 0.0;
  for (int i = 0; i < k; ++i) {
    prob[i] /= sum;
    cum += prob[i];
    if (p_.minP > 0.0f && prob[i] < p_.minP * prob[0]) {
      keep = std::max(1, i);
      break;
    }
    if (cum >= p_.topP) {
      keep = i + 1;
      break;
    }
  }

  double total = 0.0;
  for (int i = 0; i < keep; ++i)
    total += prob[i];
  double r = std::uniform_real_distribution<double>(0.0, total)(rng_);
  for (int i = 0; i < keep; ++i) {
    r -= prob[i];
    if (r <= 0.0)
      return cand_[i];
  }
  return cand_[keep - 1];
}

} // namespace gguf
