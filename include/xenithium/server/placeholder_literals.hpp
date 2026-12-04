// Xenithium · a media request whose text holds a placeholder's literal text. The template prints one image / video
// placeholder token per media part, and the tokenizer parses special tokens anywhere in the rendered prompt, so a
// message that quotes `<|image_pad|>` or `<|video_pad|>` (a pasted chat log, engine source) adds placeholders no
// image fills. Such a request was refused; this reads those literals as text instead. It runs only on that mismatch:
// a request served before (any model, with or without media) is encoded exactly as before.
// A format rendered as segments (ChatFormat::render_segments with data segments, Qwen4) never comes here: the server
// tokenizes its message data without special tokens, so a quoted placeholder is text already, and surplus
// placeholders can only be the template's own (refused as they are).
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "xenithium/text/chat.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::server {

struct PromptSource {
  const text::ChatFormat &format;
  const json::Value &messages;
  const json::Value *tools = nullptr;
  const text::ChatOptions &options;
};

// The prompt's ids with every placeholder literal that came from the request's text (messages, tools) encoded as
// ordinary text, the placeholders the template printed for media parts kept as tokens. placeholder_ids: the
// placeholder tokens (negative = none). Renders the request again with those literals swapped for markers absent
// from `rendered`; nullopt unless swapping them back gives `rendered` byte for byte (a template that changes text
// around them cannot be told apart, and the caller refuses as before).
[[nodiscard]] std::optional<std::vector<int32_t>> encode_placeholder_literals_as_text(const PromptSource &src, std::string_view rendered,
                                                                                    const text::Tokenizer &tok,
                                                                                    std::span<const int32_t> placeholder_ids);

}  // namespace xenithium::server
