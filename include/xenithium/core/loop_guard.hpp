#pragma once
// A degenerate-repetition detector for one request's output (SamplingParams::loop_window, the server's --loop-window):
// over the last `window` emitted tokens it counts the distinct kLoopNgram-grams. Normal text keeps almost every one of
// them distinct; a window holding at most window / kLoopDistinctDen of them repeats a stretch of at most that many
// tokens over and over (a reasoning stuck in a loop), and the engine ends the request as a length finish (with its
// usage) instead of generating until the client gives up.

#include <cstdint>
#include <deque>
#include <unordered_map>

namespace xenithium::core {

inline constexpr int kLoopNgram = 32;
inline constexpr int kLoopDistinctDen = 8;
inline constexpr int kLoopWindowMin = 256;  // the smallest window the server takes (a loop of up to 32 tokens)

class LoopGuard {
 public:
  explicit LoopGuard(int window) : window_(window) {}
  // The next emitted token; true = the last `window` tokens are a loop.
  bool push(int32_t tok) {
    last_.push_back(tok);
    if (static_cast<int>(last_.size()) > kLoopNgram) last_.pop_front();
    if (static_cast<int>(last_.size()) < kLoopNgram) return false;
    uint64_t h = 1469598103934665603ull;  // FNV-1a over the n-gram (32 tokens a push)
    for (const int32_t t : last_) {
      h ^= static_cast<uint32_t>(t);
      h *= 1099511628211ull;
    }
    hashes_.push_back(h);
    ++count_[h];
    if (static_cast<int>(hashes_.size()) > window_) {
      const auto it = count_.find(hashes_.front());
      if (--it->second == 0) count_.erase(it);
      hashes_.pop_front();
    }
    return static_cast<int>(hashes_.size()) == window_ && static_cast<int64_t>(count_.size()) * kLoopDistinctDen <= window_;
  }

 private:
  int window_;
  std::deque<int32_t> last_;
  std::deque<uint64_t> hashes_;
  std::unordered_map<uint64_t, int> count_;
};

}  // namespace xenithium::core
