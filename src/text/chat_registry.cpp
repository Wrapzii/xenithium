// Chat formats by arch id: one line per arch that has one.
#include "xenithium/text/chat_formats.hpp"
#include "xenithium/text/chat.hpp"

#include <fstream>
#include <sstream>

#include "xenithium/text/jinja.hpp"

namespace xenithium::text {

Flag flag_of(const json::Value *v) {
  if (!v || v->is_null()) return Flag::unset;
  if (v->is_bool()) return v->b ? Flag::yes : Flag::no;
  return Flag::other;
}

std::unique_ptr<ChatFormat> open_chat_format(std::string_view arch_id) {
  if (arch_id == "qwen38") return make_chat_format();
  // the dense Qwen3.8-27B ships the same chat_template.jinja byte for byte and the same special tokens:
  // the same format
  if (arch_id == "qwen35") return make_chat_format();
  // Llama-family checkpoints: the one served (Nanbeige4.3-33B) ships ChatML with <think> and XML tool calls
  if (arch_id == "llama") return make_chat_format(ChatTemplate::nanbeige43);
  // Recursive Flint: its own role-marker template and the GLM-4.7-style tool-call parser
  if (arch_id == "flint") return make_chat_format(ChatTemplate::flint);
  // Qwen4 (model_type qwen4_moe, served by an arch of the qwen38 family): its Python encoder, segment-wise
  if (arch_id == "qwen4") return make_chat_format(ChatTemplate::qwen4);
  return nullptr;
}

namespace {

// The checkpoint's model_type (config.json, else its text_config's), empty when unreadable.
std::string model_type(const std::string &model_dir) {
  std::ifstream f(model_dir + "/config.json", std::ios::binary);
  if (!f) return {};
  std::ostringstream ss;
  ss << f.rdbuf();
  json::Value cfg;
  if (!json::parse(ss.str(), cfg) || !cfg.is_object()) return {};
  if (const std::string *t = cfg.get_string("model_type")) return *t;
  const json::Value *tc = cfg.get_object("text_config");
  const std::string *t = tc ? tc->get_string("model_type") : nullptr;
  return t ? *t : std::string();
}

}  // namespace

std::unique_ptr<ChatFormat> open_chat_format(std::string_view arch_id, const std::string &model_dir, std::string_view source, std::string *note) {
  // A Qwen4 checkpoint has its own chat format whichever arch serves it.
  const std::string mt = model_type(model_dir);
  const bool qwen4 = arch_id == "qwen4" || mt == "qwen4_moe" || mt == "qwen4_moe_text";
  if (qwen4) arch_id = "qwen4";
  auto base = open_chat_format(arch_id);
  auto say = [&](const std::string &s) {
    if (note) *note = s;
  };
  if (!base) {
    say("no chat format for arch " + std::string(arch_id));
    return nullptr;
  }
  if (source == "builtin") {
    say("built-in renderer (arch " + std::string(arch_id) + ")");
    return base;
  }
  // Qwen4's reference encoder tokenizes message data without special-token matching, which a flat Jinja string cannot
  // express (its tokenizer-compat/chat_template.jinja is for compatibility only): "auto" keeps the built-in renderer;
  // the template stays available as "jinja" or by path.
  if (qwen4 && source == "auto") {
    say("built-in renderer (qwen4: message data is tokenized without special tokens, which the Jinja template cannot express)");
    return base;
  }
  json::Value globals;
  std::string tpl = jinja::load_chat_template(model_dir, &globals), from = "the checkpoint's chat template";
  if (source != "auto" && source != "jinja") {
    std::ifstream f{std::string(source), std::ios::binary};
    if (!f) {
      say("cannot read the chat template " + std::string(source));
      return nullptr;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    tpl = ss.str();
    from = std::string(source);
  }
  if (tpl.empty()) {
    if (source == "jinja") {
      say("the checkpoint ships no chat template");
      return nullptr;
    }
    say("built-in renderer (the checkpoint ships no chat template)");
    return base;
  }
  std::string err;
  auto t = jinja::Template::parse(tpl, &err);
  if (!t) {
    if (source != "auto") {
      say(from + " does not parse: " + err);
      return nullptr;
    }
    say("built-in renderer (" + from + " does not parse: " + err + ")");
    return base;
  }
  // a developer role the template knows is kept, else it is renamed to system
  const bool developer = tpl.find("'developer'") != std::string::npos || tpl.find("\"developer\"") != std::string::npos;
  say("Jinja renderer over " + from + (t->iterates_content() ? " (content as parts)" : " (content as one string)"));
  return make_jinja_chat_format(std::move(base), std::move(t), std::move(globals), developer, !qwen4);
}

}  // namespace xenithium:text
