# Qwen4-35B-A3B

Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`, `model_type` `qwen4_moe`) is the Qwen4-Exp network that arch
`qwen38` serves for Qwen3.8-Flash-Next (`qwen4_exp`), at a smaller size and with its MTP layer in the checkpoint. It is
served by `qwen38` (`Config::Family::qwen4`, matched on `model_type` `qwen4_moe` / `qwen4_moe_text` or a `Qwen4Moe*`
architecture). Every dimension comes from `config.json`; Flash-Next's paths are unchanged.

| | Qwen4-35B-A3B |
|---|---|
| hidden / HC streams / HC low rank | 2048 / 4 / 256 (Flash-Next: 2560 / 4 / 320) |
| layers | 40: 10 QSA + 30 Gated DeltaNet |
| attention heads | 16 q / 2 kv x 256 (8 q heads per kv head; Flash-Next 12) |
| GDN heads | 16 k / 32 v x 128 |
| MoE | 256 experts, top-8, inter 512, a shared expert of 512 |
| n-gram table | 160,003,584 rows x 128, FP8 e4m3 with one scale |
| MTP layer | `mtp.*` in the checkpoint (`--mtp self`) |
| native positions | 1,048,576 (no YaRN) |

What the engine adds for it:

- **Config and checkpoint:** the `qwen4_moe` registry match, the FP8 `quantization_config` (`weight_block_size`
  [128, 128], e4m3), the per-expert FP8 tensors (`weight` + F32 `weight_scale_inv` per 128 x 128 block) and the
  `mtp.*` layer in the validator.
- **FP8 routed experts** (`kernels/moe/moe_fp8.hpp`): the e4m3 codes widened in the DPAS tile with their block scales
  (W8A16), for `moe_decode` and `moe_rows`, one card or expert TP (each card holds half of every expert). The trunk
  and the MTP layer's experts load from the same FP8 checkpoint. FP8 experts run without W4A8, without the rotated
  basis, without the CPU expert path and in steps of at most 32 rows.
- **The hyper-connection register norm at hidden 2048** (rank 256) beside Flash-Next's 2560 instance.
- **QSA with 8 q heads per kv head** (one 8-row DPAS call per kv head), for decode, trees and the prefill tilings.
- **`--mtp self`**: the MTP layer from the model's own checkpoint.
- **`--kv int8-v4h`** for `qwen38`: int8 K, V rotated per 32-dim block before its int4 codes (the dense 27B's format).

## Checkpoints

| repo | size | experts | n-gram table |
|---|---:|---|---|
| `Qwen/Qwen4-35B-A3B-FP8` | 60.2 GB, 33 shards | FP8 e4m3, 128 x 128 block scales | FP8, 20.48 GB |
| `Qwen/Qwen4-35B-A3B` (BF16) | 113.6 GB, 51 files | fused BF16 `gate_up_proj` / `down_proj` | BF16, 41 GB |

- **The FP8 checkpoint loads as it is.** Its experts take 16.5 GB per card at TP2 (with the MTP layer), so two 24 GB
  cards leave a few GiB for the KV. It is the quality reference.
- **The int4 checkpoint** (sym int4 g128 experts, the format Flash-Next is served in) is baked from the BF16 one with
  `xenithium-bake`: 7.73 GiB of experts per card at TP2, so every expert stays in VRAM next to a large KV pool.
- Both ship the tokenizer as `tiktoken.model` at the top and as a conventional `tokenizer.json` (with its
  `chat_template.jinja`) under `tokenizer-compat/`, which the tokenizer loader falls back to.
- Neither has a per-layer `input_layernorm` or a final `norm`: the hyper-connections' `hc_norm` takes their place,
  and the final mixer feeds the untied `lm_head` directly.

Totals of the FP8 checkpoint, by tensor category:

| category | GiB |
|---|---:|
| routed experts (FP8 + scales) | 30.01 |
| n-gram table (FP8) | 19.07 |
| GDN (30 layers) | 1.88 |
| lm_head / embed_tokens | 0.95 / 0.95 |
| MTP layer (its experts are 805 MB of it) | 0.85 |
| vision | 0.83 |
| hyper-connections | 0.64 |
| attention q/k/v/o | 0.51 |
| shared experts, routers, indexer, PLE projections | 0.34 |
| **total** | **56.03** |

## The network, as `qwen38` runs it

- **Hyper-connections:** 4 streams of 2048. Each sublayer has its own mixer (`hc_norm` per 2048 group, a 256-rank
  `down` / `up` pair and a 4-row `inj`); 2 x 40 + 1 = 81 mixers per token.
- **n-gram PLE** (`layers.1.ple.*`, before layer 1's attention mixer): 16 heads (8 bigram, 8 trigram) over primes
  after 10,000,000, 16 random 128-byte rows per token from the table, read in place (`model/row_reader.hpp`).
- **Gated DeltaNet** (30 layers): split `in_proj_qkv` / `in_proj_z` / `in_proj_a` / `in_proj_b`, 16 k / 32 v heads,
  the sigmoid output gate (`output_gate_type`). 16 v heads per card at TP2.
- **QSA** (10 layers): 16 q / 2 kv heads x 256 with the per-head gate, partial rope (64 of 256 dims, theta 1e7), the
  built-in indexer (4 + 1 heads x 128, blocks of 4, the top 512 blocks plus the open block). With 2,048 tokens or
  fewer every block is selected. One kv head per card at TP2.
- **MoE:** softmax router over 256 experts, top 8 renormalised, SwiGLU inter 512, plus the sigmoid-gated shared expert.
- **MTP:** `fc_embedding` / `fc_hidden` with their norms, one QSA + MoE decoder layer with its own mixers and final
  mixer, the target's embedding and `lm_head`. It keeps its own KV and indexer cache.
- **Vision:** the Qwen3-VL-style tower (27 x 1152), merger out 2048, no deepstack.

## Tokenizer, chat format and tool calls

- `Tokenizer::load` falls back to `tokenizer-compat/tokenizer.json`. Its vocabulary is `tiktoken.model`'s, and its
  split pattern is the Qwen3.5 one the loader already implements.
- Qwen4's encoder renders a conversation as segments: protocol scaffolding is tokenized with special tokens, message
  data without them (a user who types `<think>` gets its BPE pieces). A checkpoint with `model_type` `qwen4_moe` gets
  the built-in Qwen4 renderer (`template_qwen4.cpp`), and the server tokenizes its prompt segment by segment
  (`Tokenizer::encode_data` for data). `--chat-template jinja` renders `tokenizer-compat/chat_template.jinja`.
- The system turn carries `Reasoning effort is set to {xhigh|high|low}.`; `reasoning_effort: "off"` pre-fills
  `<think></think>` and starts the parser after it. `preserve_thinking` is on by default.
- Tool calls are qwen3_coder XML, parsed by `qwen3_xml` with the arguments read as the checkpoint's `Qwen4Detector`
  reads them (each value typed by the schema's first type).

## Serving

The fastest launch we have (the DFlash 2 drafter with `--drafter-feat-tap 1`, the XMX prefill switches) is in
[qwen4-run.md](qwen4-run.md).

Presets: `models/presets/qwen4-35b-a3b.env` (the int4 checkpoint at `~/models/qwen4-35b-a3b-w4a16`) and
`qwen4-35b-a3b.tp2.env` (two cards).

```
./build/xenithium-server --model ~/models/qwen4-35b-a3b-w4a16 --tp 2 --mtp self --kv int8-v4h ...
./build/xenithium-server --model ~/models/qwen4-35b-a3b-fp8 --tp 2 --mtp self ...      # FP8 as published
```

KV per token per card at TP2 (11 QSA layers with the MTP layer, bf16 indexer cache):

| `--kv` | bytes / token / card | tokens in 11 GiB |
|---|---:|---:|
| `bf16` | 11,968 | 0.99 M |
| `int8` | 6,424 | 1.84 M |
| `int8-v4` / `int8-v4h` | 5,148 | 2.29 M |

The GDN state adds about 32 MB per slot per card. `int8-v4h` is refused with `--kv-split tokens`.

The n-gram table is read in place, 16 random rows per token. On a drive that is slow at random reads, keep a copy of
the safetensors files that hold it (`model-00001` .. `model-00011-of-00033` in the FP8 checkpoint, 21 GB) on an SSD
and pass that folder as `--ple-dir`.

## Gates

| gate | what it checks |
|---|---|
| `xenithium-test-head` | the HC register norm and combine at 2048 / 256 against the host, beside 2560 / 320 |
| `xenithium-test-ple` | the PLE block at Qwen4's dims |
| `xenithium-test-gdn` | 16 / 32 heads, the TP2 card dims, segments, 8-row trees and rows |
| `xenithium-test-moe` | 256 experts, top-8, inter 512: one card, TP, rows, W4A8, rotated |
| `xenithium-test-moe-fp8` | FP8 experts against the host reference on synthetic banks and, with `XEN_FP8_CKPT=DIR`, a real layer's and the MTP layer's experts: decode, rows and the TP2 halves |
| `xenithium-test-qsa` | group 8 against the host references (decode, trees, prefill tilings), `int8-v4h` stored KV exact against the host, Flash-Next's 12 / 6 digests unchanged |
| `xenithium-test-chat`, `xenithium-test-tokenizer` | the renderer, tokenizer and parser against the checkpoint's own encoder and detector (`tests/data/*_qwen4.json`) |

## Making the int4 checkpoint

`xenithium-bake` makes it from the BF16 checkpoint on the CPU, streaming one layer at a time (it ran in a 12 GiB
memory cap): round-to-nearest sym int4 g128 routed experts in the GPTQ layout, the MTP layer's experts alike, the
n-gram table as int8 rows, and the trunk BF16 as it is (the engine converts its plan matrices to int8 at load).

```
xenithium-bake rtn --src BF16_DIR --out OUT                                  # routed experts, dims from config.json
xenithium-bake mtp --src BF16_DIR --out OUT --experts-only 1 --rotate 0      # the MTP layer's experts
xenithium-bake ple --src BF16_DIR --out PLE_DIR                              # the n-gram table, int8 rows
xenithium-bake assemble --src BF16_DIR --out OUT --ple PLE_DIR --scheme rtn --native 0 [--ple-symlink 1]
```

`assemble` writes the trunk, `config.json` with its `quantization_config` and the source's other files and folders
(`tokenizer-compat/` included). With `--native 0` the engine packs the experts at load.

## Reference gates

| gate | what it checks |
|---|---|
| H1: `xenithium-test-qwen4-ref` with `XEN_QWEN4_GOLDEN=DIR` (`scripts/qwen4-golden.py DIR`) | the qwen38 host references composed into a forward pass of a tiny `qwen4_moe` (8 layers, 16 experts, the MTP layer) against transformers' fp32 forward, transformers' bf16 run as the yardstick: each module no further from fp32 than 1.25x the bf16 run's error (or within 2^-8 normwise); n-gram rows identical; routes and selected blocks identical except at a bf16 tie; greedy ids missing no more often than transformers-bf16 |
| H2: the same with `XEN_QWEN4_REAL=FILE XEN_QWEN4_CKPT=DIR` (`scripts/qwen4-real-golden.py`) | the same on the real FP8 checkpoint, transformers streamed one decoder layer at a time (experts dequantised on the host) |
| W1: `xenithium-probe w1 --model DIR [--dense-bytes 1\|2]` | every tensor of the dense plan and the MTP layer's on both cards against the checkpoint file: raw and host slices byte-equal, int8 / bf16 matrices through the card's GEMM against a double reference |

`xenithium-probe model --pf-trace-out F [--pf-trace-points P,P]` writes the first prompt's prefill trace (every
module's rows on card 0) for a per-layer diff against a reference.
