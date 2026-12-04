// Xenithium · placeholder literals in a media request's text (xenithium/server/placeholder_literals.hpp).
#include "xenithium/server/placeholder_literals.hpp"

#include <string>
#include <utility>

namespace xenithium::server {

namespace {

constexpr size_t npos = std::string::npos;

// One placeholder's literal text and the marker standing in for it while the request renders again.
struct Swap {
  std::string literal, marker;
};

// Letters and digits only: no template filter and no tojson escapes or splits it.
std::string marker_absent_from(std::string_view rendered, size_t kind) {
  for (size_t nonce = 0;; ++nonce) {
    std::string m = "XenPlaceholderLiteral" + std::to_string(kind) + "n" + std::to_string(nonce) + "X";
    if (rendered.find(m) == npos) return m;
  }
}

void replace_all(std::string &s, std::string_view from, std::string_view to) {
  for (size_t at = s.find(from); at != npos; at = s.find(from, at + to.size())) s.replace(at, from.size(), to);
}

// Every string the template can print; a media part's URL is not text and stays as sent.
void swap_in(json::Value &v, std::span<const Swap> swaps) {
  if (v.is_string()) {
    for (const Swap &s : swaps) replace_all(v.str, s.literal, s.marker);
  } else if (v.is_array()) {
    for (json::Value &e : v.arr) swap_in(e, swaps);
  } else if (v.is_object()) {
    for (json::Member &m : v.obj)
      if (m.first != "image_url" && m.first != "video_url") swap_in(m.second, swaps);
  }
}

// The leftmost marker in s at or after `from`: its position and swap, or npos.
std::pair<size_t, const Swap *> next_marker(std::string_view s, size_t from, std::span<const Swap> swaps) {
  std::pair<size_t, const Swap *> best{npos, nullptr};
  for (const Swap &w : swaps) {
    const size_t at = s.find(w.marker, from);
    if (at < best.first) best = {at, &w};
  }
  return best;
}

}  // namespace

std::optional<std::vector<int32_t>> encode_placeholder_literals_as_text(const PromptSource &src, std::string_view rendered,
                                                                       const text::Tokenizer &tok, std::span<const int32_t> placeholder_ids) {
  std::vector<Swap> swaps;
  for (const int32_t id : placeholder_ids) {
    if (id < 0) continue;
    std::string literal;
    tok.decode_piece(id, literal, false);
    if (literal.empty() || tok.token_id(literal) != id) continue;
    swaps.push_back({literal, marker_absent_from(rendered, swaps.size())});
  }
  if (swaps.empty()) return std::nullopt;

  json::Value messages = src.messages;
  swap_in(messages, swaps);
  std::optional<json::Value> tools;
  if (src.tools) swap_in(tools.emplace(*src.tools), swaps);
  std::string swapped, err;
  if (!src.format.render(messages, tools ? &*tools : nullptr, src.options, swapped, err)) return std::nullopt;

  // Markers back to their literals, each one's bytes noted to be read as text
  std::string restored;
  std::vector<text::Tokenizer::TextSpan> as_text;
  for (size_t i = 0; i < swapped.size();) {
    const auto [at, swap] = next_marker(swapped, i, swaps);
    if (!swap) {
      restored.append(swapped, i);
      break;
    }
    restored.append(swapped, i, at - i);
    as_text.push_back({.begin = restored.size(), .end = restored.size() + swap->literal.size()});
    restored += swap->literal;
    i = at + swap->marker.size();
  }
  if (as_text.empty() || restored != rendered) return std::nullopt;
  return tok.encode(restored, as_text);
}

}  // namespace xenithium::server
