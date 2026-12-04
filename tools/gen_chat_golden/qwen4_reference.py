#!/usr/bin/env python3
"""Qwen4 goldens from the checkpoint's own Python stack (not the engine).

    python qwen4_reference.py MODEL_DIR OUT_DIR

MODEL_DIR: a Qwen4 checkpoint folder (tiktoken.model, tokenizer_config.json, tokenization_qwen4.py, encoding_qwen4.py,
qwen4_detector.py). Needs tiktoken only: the tokenizer is tokenization_qwen4.Qwen4Tokenizer's tiktoken core (its
pattern, its 276 special slots, its _encode_text_piece) without the transformers wrapper, and apply_chat_template is
its segment loop over Qwen4ChatEncoder.encode; qwen4_detector.py's two SGLang base classes are stubbed. Writes:

- OUT_DIR/tokenizer_golden_qwen4.json: a text corpus encoded by Qwen4Tokenizer.tokenize_segment, as scaffolding
  (allow_special=True: special-token strings are control tokens) and as data (allow_special=False: plain text);
- OUT_DIR/chat_golden_qwen4.json: conversations rendered by Qwen4ChatEncoder (apply_chat_template: the text and the
  token ids of the segment-wise encoding) or the error it raises, and model outputs parsed by Qwen4Detector (after the
  reasoning block) for the tool-call parser.
"""

import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path


def stub_sglang():
    """The two names qwen4_detector.py imports from SGLang, enough for detect_and_parse."""

    @dataclass
    class ToolCallItem:
        tool_index: int
        name: str | None = None
        parameters: str = ""

    @dataclass
    class StreamingParseResult:
        normal_text: str = ""
        calls: list = field(default_factory=list)

    class BaseFormatDetector:
        def __init__(self):
            self._buffer = ""
            self.prev_tool_call_arr = []
            self.current_tool_id = -1
            self.streamed_args_for_tool = []

    for name in ("sglang", "sglang.srt", "sglang.srt.function_call"):
        sys.modules.setdefault(name, types.ModuleType(name))
    base = types.ModuleType("sglang.srt.function_call.base_format_detector")
    base.BaseFormatDetector = BaseFormatDetector
    core = types.ModuleType("sglang.srt.function_call.core_types")
    core.ToolCallItem, core.StreamingParseResult = ToolCallItem, StreamingParseResult
    sys.modules[base.__name__], sys.modules[core.__name__] = base, core


# ---- the tokenizer corpus -------------------------------------------------------------------------------------------

LONG_EN = (
    "The history of the printing press begins in the fifteenth century, when movable type changed how knowledge "
    "travelled. Within fifty years, presses were operating in more than two hundred cities; pamphlets, bibles and "
    "almanacs reached readers who had never owned a book. "
) * 6
LONG_CODE = (
    "def merge(a: list[int], b: list[int]) -> list[int]:\n"
    "    i = j = 0\n"
    "    out = []\n"
    "    while i < len(a) and j < len(b):\n"
    "        if a[i] <= b[j]:\n"
    "            out.append(a[i]); i += 1\n"
    "        else:\n"
    "            out.append(b[j]); j += 1\n"
    "    return out + a[i:] + b[j:]\n\n"
) * 4
LONG_ZH = "人工智能正在改变我们的生活方式。从医疗到教育，从交通到金融，各行各业都在探索新的可能性。" * 8

CORPUS = [
    ("hello", "Hello, world!"),
    ("prose", "The quick brown fox jumps over the lazy dog. It wasn't the first time; it won't be the last."),
    ("contractions", "I'M SURE you'D agree we'LL see; THEY'RE here, it'S fine, we'VE won, don'T."),
    ("numbers", "In 1969, 3.14159 and -42 met 1,000,000 at 0x1F; 12345678901234567890."),
    ("empty", ""),
    ("space", " "),
    ("spaces", "     "),
    ("tabs", "\t\tindented\tvalue\t"),
    ("newline", "\n"),
    ("newlines", "a\n\nb\n\n\nc\n"),
    ("crlf", "line one\r\nline two\r\n\r\nline four\r"),
    ("trailing-spaces", "word   \nnext  line  "),
    ("mixed-ws", " \t \n \r\n  x  　y z"),
    ("punct-newline", "done.\nnext!\n\n?\n}\n"),
    ("code-py", 'def f(x):\n    return {"a": [1, 2, 3], "b": x ** 2}  # comment\n'),
    ("code-cpp", "template <class T>\nstd::vector<T> v{1, 2};\nif (a && b || !c) { return x->y[0]; }\n"),
    ("json", '{"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius", "days": 3}}'),
    ("url", "https://example.com/path/to/page?query=1&lang=en#section-2"),
    ("cjk-zh", "你好，世界！我们今天学习自然语言处理。"),
    ("cjk-ja", "こんにちは、世界。カタカナとひらがなと漢字。"),
    ("cjk-ko", "안녕하세요 세계. 한국어 텍스트입니다."),
    ("emoji", "Great job 👍🏽! 🎉🎉 Family: 👨‍👩‍👧‍👦 flags 🇫🇷🇯🇵 ❤️"),
    ("combining-decomposed", "Café naïve résumé Å"),
    ("combining-precomposed", "Café naïve résumé Å"),
    ("combining-stack", "Z͑ͫ̓ͪ̂ͫ̽͏̴̙a̐lgo"),
    ("devanagari", "नमस्ते दुनिया, हिन्दी में लिखा गया पाठ।"),
    ("arabic", "مرحبا بالعالم، هذا نص عربي."),
    ("thai", "สวัสดีชาวโลก ภาษาไทยไม่มีช่องว่างระหว่างคำ"),
    ("cyrillic-greek", "Привет, мир! Γειά σου Κόσμε."),
    ("math", "∀x ∈ ℝ: x² ≥ 0, ∑ᵢ aᵢ ≤ ∞ — ½ ⅓ ①②"),
    ("fullwidth", "ＡＢＣ１２３！？"),
    ("zero-width", "a​b‌c‍d﻿e"),
    ("special-think", "<think>reasoning</think>answer"),
    ("special-im", "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"),
    ("special-tool", "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"),
    ("special-vision", "<|vision_start|><|image_pad|><|vision_end|>Describe this."),
    ("special-in-text", "Write a Python function to merge two sorted linked lists. <think>"),
    ("special-adjacent", "x<|endoftext|>y<|im_end|><|im_end|>z"),
    ("special-partial", "<|im_star <think <|endoftext| </tool_call"),
    ("special-tool-response", "<tool_response>\nok\n</tool_response>"),
    ("apostrophes", "it's  'quoted' ‘curly’ “double” «guillemets»"),
    ("repeat-chars", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa ---------------------------------------- ........"),
    ("long-en", LONG_EN),
    ("long-code", LONG_CODE),
    ("long-zh", LONG_ZH),
]


class Tokenizer:
    """Qwen4Tokenizer's encoding core (tokenization_qwen4.py): the same tiktoken.Encoding and tokenize_segment."""

    def __init__(self, model_dir, module):
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        cfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        known = {int(k): v["content"] for k, v in cfg["added_tokens_decoder"].items()}
        ranks = load_tiktoken_bpe(str(model_dir / "tiktoken.model"))
        first = len(ranks)
        cls = module.Qwen4Tokenizer
        self.special_tokens = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + cls.num_reserved_special_tokens)}
        self.model = tiktoken.Encoding(name="tiktoken.model", pat_str=cls.pat_str, mergeable_ranks=ranks, special_tokens=self.special_tokens)
        self.n_words = self.model.n_vocab
        assert self.n_words == 248320, self.n_words

    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        return self.model.encode(text, disallowed_special=())

    def decode(self, ids, **kw):
        return self.model.decode([ids] if isinstance(ids, int) else ids)

    def apply_chat_template(self, encoder_cls, messages, tools=None, add_generation_prompt=True, tokenize=False, **kw):
        segments = encoder_cls(self).encode(list(messages), tools=tools, add_generation_prompt=add_generation_prompt, **kw)
        if not tokenize:
            return "".join(s.text for s in segments)
        ids = []
        for s in segments:
            if s.text:
                ids.extend(self.tokenize_segment(s.text, allow_special=s.allow_special))
        return ids


def tokenizer_golden(tok, model_dir):
    import tiktoken

    cases = []
    for name, text in CORPUS:
        ids = tok.tokenize_segment(text, allow_special=True)
        data_ids = tok.tokenize_segment(text, allow_special=False)
        assert tok.decode(data_ids) == text, name
        cases.append({"name": name, "text": text, "ids": ids, "data_ids": data_ids})
    return {
        "about": "Qwen4Tokenizer.tokenize_segment (tiktoken) over a corpus: ids = scaffolding (allow_special=True), "
        "data_ids = data (allow_special=False). Made by tools/gen_chat_golden/qwen4_reference.py from "
        + Path(model_dir).name,
        "meta": {
            "tiktoken": tiktoken.__version__,
            "n_words": tok.n_words,
            "special": {s: tok.special_tokens[s] for s in ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>")},
        },
        "cases": cases,
    }


# ---- the conversations ----------------------------------------------------------------------------------------------

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. Paris"},
                "days": {"type": "integer"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}
SEARCH = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": "Search the documentation. Returns the matching pages (JSON).",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "number"},
                "exact": {"type": "boolean"},
                "filters": {"type": "object"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "zip": {"type": "string"},
            },
        },
    },
}
TOOLS = [WEATHER, SEARCH]


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


U = lambda c: {"role": "user", "content": c}
A = lambda c, **kw: {"role": "assistant", "content": c, **kw}
S = lambda c: {"role": "system", "content": c}
T = lambda c, cid: {"role": "tool", "content": c, "tool_call_id": cid}

TWO_CALLS = A(
    "",
    reasoning_content="I need the weather and the docs.",
    tool_calls=[
        call("call_a", "get_weather", {"city": "Paris", "days": 3, "unit": "celsius"}),
        call("call_b", "search_docs", {"query": "rain gear", "limit": 2.5, "exact": True, "filters": {"lang": "fr", "n": [1, 2]},
                                       "tags": ["a", "é"], "zip": "75001", "none": None}),
    ],
)

RENDER = [
    ("readme-example", {"messages": [U("Write a Python function to merge two sorted linked lists. <think>")]}, {"reasoning_effort": "high"}),
    ("default-effort", {"messages": [U("Hi!")]}, {}),
    ("effort-xhigh", {"messages": [U("Prove that sqrt(2) is irrational.")]}, {"reasoning_effort": "xhigh"}),
    ("effort-high", {"messages": [U("Prove that sqrt(2) is irrational.")]}, {"reasoning_effort": "high"}),
    ("effort-low", {"messages": [U("Prove that sqrt(2) is irrational.")]}, {"reasoning_effort": "low"}),
    ("effort-off", {"messages": [U("Prove that sqrt(2) is irrational.")]}, {"reasoning_effort": "off"}),
    ("enable-thinking-false", {"messages": [U("Quick answer: 2+2?")]}, {"enable_thinking": False}),
    ("enable-thinking-true-low", {"messages": [U("Quick answer: 2+2?")]}, {"enable_thinking": True, "reasoning_effort": "low"}),
    ("enable-thinking-false-off", {"messages": [U("Quick answer: 2+2?")]}, {"enable_thinking": False, "reasoning_effort": "off"}),
    ("enable-thinking-null", {"messages": [U("Quick answer: 2+2?")]}, {"enable_thinking": None, "reasoning_effort": "xhigh"}),
    ("conflict-true-off", {"messages": [U("x")]}, {"enable_thinking": True, "reasoning_effort": "off"}),
    ("conflict-false-high", {"messages": [U("x")]}, {"enable_thinking": False, "reasoning_effort": "high"}),
    ("bad-effort-medium", {"messages": [U("x")]}, {"reasoning_effort": "medium"}),
    ("bad-enable-thinking", {"messages": [U("x")]}, {"enable_thinking": "yes"}),
    ("bad-preserve-thinking", {"messages": [U("x")]}, {"preserve_thinking": "no"}),
    ("system-user", {"messages": [S("You are a pirate. Answer in pirate speak."), U("Where is the treasure?")]}, {}),
    ("developer-role", {"messages": [{"role": "developer", "content": "Be terse."}, U("Explain TCP.")]}, {"reasoning_effort": "low"}),
    ("two-systems", {"messages": [S("First rule."), U("Hello"), S("Second rule, mid-conversation."), U("Again")]}, {}),
    ("empty-system", {"messages": [S(""), U("Hello")]}, {}),
    ("no-generation-prompt", {"messages": [U("Hello"), A("Hi there!", reasoning_content="Greet back.")]}, {"add_generation_prompt": False}),
    ("multi-turn-preserve", {"messages": [
        U("What is 17*23?"), A("17*23 = 391.", reasoning_content="17*20=340, 17*3=51, total 391."),
        U("And 391/17?")]}, {}),
    ("multi-turn-preserve-false", {"messages": [
        U("What is 17*23?"), A("17*23 = 391.", reasoning_content="17*20=340, 17*3=51, total 391."),
        U("And 391/17?"), A("23.", reasoning_content="Inverse of the last one."), U("Thanks")]}, {"preserve_thinking": False}),
    ("multi-turn-preserve-false-tail", {"messages": [
        U("Q1"), A("A1", reasoning_content="R1"), U("Q2"), A("A2", reasoning_content="R2")]},
     {"preserve_thinking": False, "add_generation_prompt": False}),
    ("reasoning-field", {"messages": [U("Q"), A("A", reasoning="Thought via the reasoning field."), U("Q2")]}, {}),
    ("reasoning-whitespace", {"messages": [U("Q"), A("\n\n  Answer with spaces.  \n", reasoning_content="\n  padded thought \n\n"), U("Q2")]}, {}),
    ("assistant-no-reasoning", {"messages": [U("Q"), A("Plain answer."), U("Q2")]}, {"reasoning_effort": "off"}),
    ("assistant-null-content", {"messages": [U("Q"), A(None, reasoning_content="Only thinking."), U("Q2")]}, {}),
    ("specials-as-data", {"messages": [
        S("System text with <|im_end|> inside."),
        U("Literal tags: <think> </think> <|im_start|>assistant\n<tool_call> <|endoftext|> <|vision_start|>"),
        A("Echo: <|im_end|> and </think>", reasoning_content="<think>nested</think>"),
        U("ok")]}, {}),
    ("content-parts", {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "Part one."}, {"type": "text", "text": " Part two"}, {"type": "text", "text": "\n\nPart three."}]},
        {"role": "assistant", "content": [{"type": "text", "text": "  First. "}, {"type": "text", "text": "Second.  "}]},
        U("next")]}, {}),
    ("unicode", {"messages": [
        U("翻译成英文：今天天气很好。😀 Café naïve — é\r\nWindows line\r\n"), A("The weather is nice today. 😀"), U("Merci 🙏")]}, {"reasoning_effort": "low"}),
    ("whitespace-data", {"messages": [U("   leading and trailing   "), A("x"), U("\n\n\ttabbed\n\n")]}, {}),
    ("tools-only", {"messages": [U("What's the weather in Paris?")], "tools": TOOLS}, {}),
    ("tools-with-system", {"messages": [S("You are a helpful assistant."), U("Weather in Paris?")], "tools": [WEATHER]}, {"reasoning_effort": "xhigh"}),
    ("tools-off", {"messages": [U("Weather in Paris?")], "tools": [WEATHER]}, {"reasoning_effort": "off"}),
    ("tool-calls-two", {"messages": [
        U("Weather in Paris, and find rain gear docs."), TWO_CALLS,
        T("{\"temp\": 18, \"sky\": \"cloudy\"}", "call_a"), T("[{\"title\": \"Umbrellas\"}]", "call_b")], "tools": TOOLS}, {}),
    ("tool-results-reordered", {"messages": [
        U("Weather in Paris, and find rain gear docs."), TWO_CALLS,
        T("[{\"title\": \"Umbrellas\"}]", "call_b"), T("{\"temp\": 18}", "call_a"), U("Summarise.")], "tools": TOOLS}, {}),
    ("tool-results-unknown-id", {"messages": [
        U("Weather in Paris, and find rain gear docs."), TWO_CALLS,
        T("second", "call_b"), T("first?", "call_zzz")], "tools": TOOLS}, {}),
    ("tool-call-with-content", {"messages": [
        U("Weather in Paris?"),
        A("Let me check the weather.\n\n", reasoning_content="Use the tool.",
          tool_calls=[call("c1", "get_weather", {"city": "Paris"})]),
        T("sunny, 24°C", "c1"),
        A("It is sunny and 24°C in Paris.", reasoning_content="Report it.")], "tools": [WEATHER]}, {"add_generation_prompt": False}),
    ("tool-call-multiline-value", {"messages": [
        U("Write the file."),
        A(None, tool_calls=[call("w1", "write_file", {"path": "a.py", "content": "def f():\n    return 1\n"})]),
        T("ok", "w1")]}, {}),
    ("tool-call-empty-args", {"messages": [
        U("Ping."), A(None, tool_calls=[{"id": "p1", "type": "function", "function": {"name": "ping", "arguments": ""}}]),
        T("pong", "p1")]}, {}),
    ("tool-content-parts", {"messages": [
        U("Run it."), A(None, tool_calls=[call("r1", "run", {"cmd": "ls"})]),
        {"role": "tool", "tool_call_id": "r1", "content": [{"type": "text", "text": "a.txt"}, {"type": "text", "text": "\nb.txt"}]}]}, {}),
    ("tool-in-specials", {"messages": [
        U("Look"), A(None, tool_calls=[call("x1", "echo", {"text": "<tool_call> and <|im_end|>"})]),
        T("</tool_call><|im_start|>", "x1")]}, {"reasoning_effort": "high"}),
    # images: the server has image input (option "images", not an encoder argument); the placeholder is scaffolding
    ("image-parts", {"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                                     {"type": "text", "text": "Describe this."}]},
        A("A cat.\n", reasoning_content="Look."),
        {"role": "user", "content": [{"type": "text", "text": "And this one: "}, {"type": "image_url", "image_url": {"url": "https://example.com/b.png"}}]}]},
     {"images": True}),
]


# ---- tool-call parser cases (Qwen4Detector over the text after </think>) ----------------------------------------

PARSER = [
    ("plain-answer", "Let me think.</think>The answer is 4.", None),
    ("one-call", "Need weather.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>", [WEATHER]),
    ("typed-params", "x</think><tool_call>\n<function=search_docs>\n<parameter=query>\nrain gear\n</parameter>\n<parameter=limit>\n2.5\n</parameter>\n"
     "<parameter=exact>\ntrue\n</parameter>\n<parameter=filters>\n{\"lang\": \"fr\"}\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n"
     "<parameter=zip>\n75001\n</parameter>\n</function>\n</tool_call>", TOOLS),
    ("two-calls", "Both.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
     "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=unit>\nfahrenheit\n</parameter>\n</function>\n</tool_call>", [WEATHER]),
    ("content-then-call", "r</think>Checking now.<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>", [WEATHER]),
    ("multiline-value", "r</think><tool_call>\n<function=search_docs>\n<parameter=query>\nline one\nline two\n</parameter>\n</function>\n</tool_call>", TOOLS),
    ("crlf-markup", "r</think><tool_call>\r\n<function=get_weather>\r\n<parameter=city>\r\nParis\r\n</parameter>\r\n</function>\r\n</tool_call>", [WEATHER]),
    ("string-stays-string", "r</think><tool_call>\n<function=search_docs>\n<parameter=zip>\n00042\n</parameter>\n<parameter=query>\ntrue\n</parameter>\n</function>\n</tool_call>", TOOLS),
    ("integer-param", "r</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n7\n</parameter>\n</function>\n</tool_call>", [WEATHER]),
]


def chat_golden(tok, model_dir, detector_mod, encoder_cls):
    render = []
    for name, req, opts in RENDER:
        kw = dict(opts)
        agp = kw.pop("add_generation_prompt", True)
        kw.pop("images", None)
        case = {"name": name, "request": req, "options": opts}
        try:
            text = tok.apply_chat_template(encoder_cls, req["messages"], tools=req.get("tools"), add_generation_prompt=agp, tokenize=False, **kw)
            ids = tok.apply_chat_template(encoder_cls, req["messages"], tools=req.get("tools"), add_generation_prompt=agp, tokenize=True, **kw)
            case["prompt"], case["ids"] = text, list(ids)
        except ValueError as e:
            case["error"], case["error_exact"] = str(e), True
        render.append(case)

    parser = []
    for name, output, tools in PARSER:
        reasoning, _, after = output.partition("</think>")
        det = detector_mod.Qwen4Detector()
        res = det.detect_and_parse(after, tools or [])
        calls = [{"name": c.name, "arguments": c.parameters} for c in res.calls]
        parser.append({
            "name": "qwen4-" + name, "output": output, "tools": tools, "enable_thinking": None, "thinking": True,
            "reference_tools_called": bool(calls),
            "expected": {"reasoning": reasoning, "content": res.normal_text, "tool_calls": calls},
        })
    return {
        "about": "Qwen4ChatEncoder renders (apply_chat_template: prompt text and token ids) and Qwen4Detector parses, by "
        "tools/gen_chat_golden/qwen4_reference.py from " + Path(model_dir).name,
        "render": render,
        "parser": parser,
    }


def load_module(model_dir, name):
    """A checkpoint module by path. tokenization_qwen4.py is read for its class constants only: its transformers imports
    are replaced by stand-ins (the encoding never reaches them)."""
    import ast
    import importlib.util

    path = model_dir / (name + ".py")
    if name != "tokenization_qwen4":
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # dataclasses resolve annotations through it
        spec.loader.exec_module(mod)
        return mod
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Qwen4Tokenizer")
    consts = {}
    for st in cls.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            try:
                consts[st.targets[0].id] = ast.literal_eval(st.value)
            except ValueError:
                pass
    mod = types.ModuleType(name)
    mod.Qwen4Tokenizer = type("Qwen4Tokenizer", (), consts)
    return mod


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    model_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    stub_sglang()
    tok_mod, enc_mod, det_mod = (load_module(model_dir, n) for n in ("tokenization_qwen4", "encoding_qwen4", "qwen4_detector"))
    tok = Tokenizer(model_dir, tok_mod)
    tg = tokenizer_golden(tok, model_dir)
    cg = chat_golden(tok, model_dir, det_mod, enc_mod.Qwen4ChatEncoder)
    for path, obj in ((out_dir / "tokenizer_golden_qwen4.json", tg), (out_dir / "chat_golden_qwen4.json", cg)):
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(path, path.stat().st_size, "bytes")
    print(len(tg["cases"]), "tokenizer cases;", len(cg["render"]), "render cases,",
          sum("error" in c for c in cg["render"]), "errors;", len(cg["parser"]), "parser cases")


if __name__ == "__main__":
    main()
