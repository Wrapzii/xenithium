#pragma once
// A thinking request's reasoning budget (the server's --think-budget, per reasoning effort): after `budget` generated
// tokens without the reasoning's end (</think>), only that token may be picked at the next position, so the reasoning
// closes and the answer follows. A TokenConstraint that stays inactive (no mask: the request keeps its draft trees and
// prepared rows) until a step could reach the budget, and for good once the reasoning has ended.

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "xenithium/core/engine.hpp"

namespace xenithium::core {

// active this many tokens before the budget: more than one step's rows of a segment
inline constexpr int32_t kThinkBudgetAhead = 128;

class ThinkBudget final : public TokenConstraint {
 public:
  ThinkBudget(int32_t think_end, int32_t budget, const std::vector<uint64_t> *only_end) : end_(think_end), budget_(budget), only_end_(only_end) {}
  const uint64_t *allowed() override { return !done_ && n_ >= budget_ ? only_end_->data() : nullptr; }
  void accept(int32_t tok) override {
    ++n_;
    if (tok == end_) done_ = true;
  }
  bool active() const override { return !done_ && n_ + kThinkBudgetAhead >= budget_; }

 private:
  int32_t end_, budget_, n_ = 0;
  bool done_ = false;
  const std::vector<uint64_t> *only_end_;  // the spec's (outlives the request: SamplingParams holds the spec)
};

class ThinkBudgetSpec final : public ConstraintSpec {
 public:
  ThinkBudgetSpec(int32_t think_end, int32_t budget, int64_t vocab)
      : end_(think_end), budget_(budget), mask_(static_cast<size_t>((vocab + 63) / 64), 0) {
    mask_[static_cast<size_t>(think_end) / 64] |= 1ull << (think_end % 64);
  }
  std::unique_ptr<TokenConstraint> start() const override { return std::make_unique<ThinkBudget>(end_, budget_, &mask_); }

 private:
  int32_t end_, budget_;
  std::vector<uint64_t> mask_;
};

// "low=16384,high=65536,default=32768" (efforts xhigh | high | low | default: a request without an effort) into pairs;
// false (err set) on a malformed list. Budgets >= kThinkBudgetAhead.
inline bool parse_think_budget(std::string_view s, std::vector<std::pair<std::string, int32_t>> &out, std::string &err) {
  out.clear();
  while (!s.empty()) {
    const size_t comma = s.find(',');
    const std::string_view item = s.substr(0, comma);
    s = comma == std::string_view::npos ? std::string_view() : s.substr(comma + 1);
    const size_t eq = item.find('=');
    const std::string key(item.substr(0, eq));
    if (eq == std::string_view::npos || !(key == "xhigh" || key == "high" || key == "low" || key == "default")) {
      err = "--think-budget takes EFFORT=TOKENS[,...] with EFFORT xhigh, high, low or default";
      return false;
    }
    int64_t v = 0;
    for (const char ch : item.substr(eq + 1)) {
      if (ch < '0' || ch > '9' || v > (1ll << 30)) {
        err = "--think-budget: '" + std::string(item) + "' is not EFFORT=TOKENS";
        return false;
      }
      v = v * 10 + (ch - '0');
    }
    if (v < kThinkBudgetAhead) {
      err = "--think-budget: a budget takes at least " + std::to_string(kThinkBudgetAhead) + " tokens";
      return false;
    }
    out.emplace_back(key, static_cast<int32_t>(v));
  }
  return true;
}

}  // namespace xenithium::core
