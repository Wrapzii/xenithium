# Qwen4-35B-A3B in Xenithium: the model, its math, its tensors and where they go

Phase 0 of the Qwen4 port: what the checkpoint is, exactly, and what of it this engine already has. The build plan with
its gates is [qwen4-executor.md](qwen4-executor.md). Nothing here has run on a GPU.

**In short.** Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`, `model_type` `qwen4_moe`) is the Qwen4-Exp
architecture that arch `qwen38` already serves for Qwen3.8-Flash-Next (`qwen4_exp`), at a smaller size:

- **What is new:** the size, an MTP layer shipped in the checkpoint, and a 16 / 2 attention head group.
- **What is already in `qwen38`:** Gated DeltaNet, QSA with its built-in indexer, 4-stream hyper-connections, the n-gram
  PLE and the sigmoid-gated MoE.

The real work:

- the attention kernel for 8 q heads per kv head (it is built for 12);
- the in-checkpoint MTP layer;
- the HC kernels at hidden 2048 (one fast path is built for 2560);
- the FP8 reference path;
- the int4 bake of this checkpoint;
- k8v4 with Hadamard V on this arch.

Sources (read at these commits; only short excerpts below):

| source | commit | files |
|---|---|---|
| transformers main | `d10b4b489fa661d4b91113ef4585599d32c9dd91` | `models/qwen4_moe/modeling_qwen4_moe.py`, `configuration_qwen4_moe.py`, `masking_utils.py`, `cache_utils.py` |
| vLLM main | `eca2dfecd0621212c0fe37ea9954e42143ef2758` | `vllm/models/qwen4_exp/{common,nvidia}/*` (`mtp.py`, `host_staged_embedding.py`), `recipes/models/Qwen/Qwen4-35B-A3B.yaml` |
| SGLang main | `b584b00bcc5084de6b5f603e150b47547bdba9aa` | `srt/models/qwen4_exp.py`, `qwen4_exp_mtp.py`, `qwen4_exp_ple_table.py`, the Qwen4-35B-A3B cookbook |
| GPTQModel main (v7.14.0) | 2026-12-02 | `gptqmodel/models/definitions/qwen4.py`, `qwen4_exp.py`, `docs/qwen4.md` |
| HF `Qwen/Qwen4-35B-A3B-FP8` | as published 2026-12-03 | `config.json`, the 33 shard headers, `tokenization_qwen4.py`, `encoding_qwen4.py`, `qwen4_detector.py`, `tokenizer-compat/` |

The design report the card cites ("On the Design of Qwen3.8-Next Architecture", Aug 2026) is not on arXiv; nothing
here depends on it.

## The checkpoints

| repo | size | layout |
|---|---:|---|
| `Qwen/Qwen4-35B-A3B-FP8` | 60,165,780,266 B on disk (33 shards; the tensors are 60,156,564,986 B) | FP8 e4m3 128x128 blocks for the routed experts (`weight_scale_inv` F32 per block) and the n-gram table (a per-tensor `weight_scale`); everything else BF16 |
| `Qwen/Qwen4-35B-A3B` (BF16) | 113,646,523,896 B (51 files) | fused experts `mlp.experts.gate_up_proj` [256, 1024, 2048] / `down_proj` [256, 2048, 512]; n-gram table BF16 (41 GB) |

- Both repos have the same `config.json`; the FP8 one adds `quantization_config`.
- Both ship the same `tiktoken.model`: 248,044 ranks, identical content. The files differ only in line endings (LF in the FP8 repo, CRLF in BF16).
- Other public quants: GGUF (ours: never), MLX, `RadixArk/Qwen4-35B-A3B-NVFP4` (NVFP4 experts + FP8 PLE), and a DFlash 2 drafter `RadixArk/Qwen4-35B-A3B-Dflash2`.

## Tensor inventory (FP8 checkpoint, every header read from disk)

`M.` = `model.language_model.`, `L` = layer index, `E` = expert 0-255. Counts are tensors.

| pattern | dtype | shape | count | bytes |
|---|---|---|---:|---:|
| `M.layers.L.mlp.experts.E.{gate,up}_proj.weight` | F8_E4M3 | [512, 2048] | 2 x 10,240 | 21,474,836,480 |
| `M.layers.L.mlp.experts.E.down_proj.weight` | F8_E4M3 | [2048, 512] | 10,240 | 10,737,418,240 |
| `...experts.E.{gate,up}_proj.weight_scale_inv` / `down_proj.weight_scale_inv` | F32 | [4, 16] / [16, 4] | 30,720 | 7,864,320 |
| `M.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` | F8_E4M3 | [1,250,028, 128] | 128 | 20,480,458,752 |
| `M.layers.1.ple.ple_embedding.ngram_embedding.weight_scale` | BF16 | [1] (= 0.005126953125) | 1 | 2 |
| `M.layers.1.ple.ple_embedding.{layer_multipliers, ngram_heads_offsets, ngram_heads_vocab_sizes}` | I64 | [3], [16], [16] | 3 | 280 |
| `M.layers.1.ple.key_proj.weight` / `value_proj.weight` | BF16 | [8192, 2048] / [2048, 2048] | 2 | 41,943,040 |
| `M.layers.1.ple.conv1d.weight`, `norm_{conv,key,query}.weight` | BF16 | [8192, 1, 4], 3 x [8192] | 4 | 114,688 |
| `M.layers.L.linear_attn.in_proj_qkv.weight` (30 GDN layers) | BF16 | [8192, 2048] | 30 | 1,006,632,960 |
| `M.layers.L.linear_attn.in_proj_z.weight` / `out_proj.weight` | BF16 | [4096, 2048] / [2048, 4096] | 60 | 1,006,632,960 |
| `M.layers.L.linear_attn.in_proj_{a,b}.weight` | BF16 | [32, 2048] | 60 | 7,864,320 |
| `M.layers.L.linear_attn.{conv1d [8192,1,4], A_log [32], dt_bias [32], norm [128]}` | BF16 | | 120 | 1,976,640 |
| `M.layers.L.self_attn.q_proj.weight` (10 QSA layers; q and gate per head) | BF16 | [8192, 2048] | 10 | 335,544,320 |
| `M.layers.L.self_attn.{k,v}_proj.weight` / `o_proj.weight` | BF16 | [512, 2048] / [2048, 4096] | 30 | 209,715,200 |
| `M.layers.L.self_attn.{q,k}_norm.weight` | BF16 | [256] | 20 | 10,240 |
| `M.layers.L.self_attn.indexer.index_qk_proj.weight` | BF16 | [640, 2048] | 10 | 26,214,400 |
| `M.layers.L.self_attn.indexer.{q,k}_layernorm.weight` | BF16 | [128] | 20 | 5,120 |
| `M.layers.L.mlp.gate.weight` (router) | BF16 | [256, 2048] | 40 | 41,943,040 |
| `M.layers.L.mlp.shared_expert.{gate,up,down}_proj.weight`, `shared_expert_gate` [1, 2048] | BF16 | | 160 | 251,822,080 |
| `M.layers.L.{attn,mlp}_hyper_connection.input_mix_weight_{down [256,8192], up [8192,256]}` | BF16 | | 160 | 671,088,640 |
| `M.layers.L.{attn,mlp}_hyper_connection.{block_inject_weight [4,8192], hc_norm [8192]}` | BF16 | | 160 | 6,553,600 |
| `M.hyper_connection_mixer.{hc_norm, input_mix_weight_down, input_mix_weight_up}` (final, no inject) | BF16 | | 3 | 8,404,992 |
| `M.embed_tokens.weight` / `lm_head.weight` (untied) | BF16 | [248320, 2048] | 2 | 2,034,237,440 |
| `mtp.*`: one QSA layer + MoE (FP8 experts) + HC + `fc_embedding`, `fc_hidden` [2048, 2048], `pre_fc_norm_embedding` [2048], `pre_fc_norm_hidden` [8192], own final mixer | mixed | | 1,565 | 912,139,776 |
| `model.visual.*` (27 blocks x 1152, merger 4608 -> 2048, `pos_embed` [2304, 1152]) | BF16 | | 333 | 893,142,496 |

There is no per-layer `input_layernorm` and no final `norm`: the hyper-connections' `hc_norm` (over 4 x 2048, normalised per
2048 group) takes their place, and the final mixer feeds `lm_head` directly.

### Totals by category

| category | tensors | bytes | GiB |
|---|---:|---:|---:|
| routed experts (FP8 + scales) | 61,440 | 32,220,119,040 | 30.007 |
| n-gram table (FP8) + its 4 small tensors | 131 | 20,480,459,010 | 19.074 |
| GDN (30 layers) | 270 | 2,023,107,840 | 1.884 |
| lm_head | 1 | 1,017,118,720 | 0.947 |
| embed_tokens | 1 | 1,017,118,720 | 0.947 |
| MTP (all; its experts are 805 MB of it) | 1,565 | 912,139,776 | 0.849 |
| vision | 333 | 893,142,496 | 0.832 |
| hyper-connections | 323 | 686,047,232 | 0.639 |
| attention q/k/v/o + q/k norms | 60 | 545,269,760 | 0.508 |
| shared experts + gates | 160 | 251,822,080 | 0.235 |
| PLE projections, conv, norms | 7 | 42,057,752 | 0.039 |
| routers | 40 | 41,943,040 | 0.039 |
| indexer | 30 | 26,219,520 | 0.024 |
| **total** | 64,364 | **60,156,564,986** | **56.03** |

So "35B + 20B n-gram + 2B MTP" in the card is 35.0B trunk + vision, 20.48B table parameters, and 0.86B in the MTP layer.
The card's "2B" probably counts the MTP layer's shared head as well.

## The forward pass (transformers `modeling_qwen4_moe.py`)

Notation:

- `H` = hidden 2048, `S` = 4 streams.
- `Xs` = the residual, [S][H] per token (8192 values).
- `rms_g(x; w)` = RMSNorm per 2048 group with weight `(1 + w)` (all `Qwen4MoeTextRMSNorm`s are the `1 + w` kind), eps 1e-6.

### Residual: hyper-connections (`Qwen4MoeTextGatedResidual`)

- **Input:** `Xs = repeat(embed(x), S)`, the same row in all 4 streams.
- **Each sublayer** (attention or GDN, then MoE) has its own module with `hc_norm` [8192], `down` [256, 8192],
  `up` [8192, 256] and `inj` [4, 8192]:

```
xn   = rms_g(Xs; hc_norm)                         # per stream
m    = sigmoid(up · silu(down · xn / S))          # [S][H]
u    = mean_s(m[s] * xn[s])                       # [H]  -> the block input
w    = 2 * sigmoid(inj · xn / S)                  # [S]
y    = block(u)
Xs[s] += w[s] * y                                 # every stream gets the block output, own weight
```

- **Final mixer:** the same without `inj`. `u` feeds `lm_head` with no further norm.
- **Cost:** 2 x 40 + 1 = 81 mixers, each `[8192 -> 256]` and `[256 -> 8192]` GEMVs per token: 4.2 M MACs, ~0.34 G MACs per
  token in all. That is more than the attention projections.
- **In this engine:** `qwen38` does exactly this, with `inj` appended under `down`.
  - Constants: `kernels/residual/hc.hpp` (default `hidden 2560`, `lowrank 320`).
  - The fused norm path in `hc_fused.cpp` has a register-resident special case for hidden 2560. Hidden 2048 needs its own
    instance (8 parts of 256), or the generic path.

### n-gram embedding + PLE (`Qwen4MoeTextNGramEmbedding`, `Qwen4MoeTextPLELayer`)

`ple_layer_ids [2]` is **1-based**: the block sits at the start of decoder layer index 1 (`layers.1.ple.*`), before its
attention hyper-connection: `Xs += PLE(Xs, ids)`.

**The table.**

- 16 heads: bigram heads 0-7, then trigram heads 8-15. Head `h` has its own prime vocabulary `p_h` (the 16 primes after
  9,999,999: 10,000,019 ... 10,000,339) at row offset `off_h`.
- That gives 160,003,086 rows, padded to a multiple of 512: 160,003,584 rows x 128 dims.
- The 128 `split_ngram_parts` are only file shards of the rows: 1,250,028 rows each, concatenated in order.
- FP8 value = e4m3 code x `weight_scale` (0.005126953125, one scale for the whole table).
- In the BF16 repo the table is BF16 (41 GB).

**The hash.**

- `m0..m2` = `layer_multipliers` [23703573157769, 20109073645365, 8052911324071]. They come from splitmix64 with seed
  1234 (config default) and PLE index 0; we re-derived them and they match the stored buffer.
- `x[t-k]` is replaced by EOS (248044) when it lies before the start of the sequence, or at or before the last EOS
  strictly before `t`. Padding positions also become EOS.
- The products are < 2^63 (multiplier < 2^63 / vocab), so int64 has no overflow.

```
h2 = (x[t]·m0) XOR (x[t-1]·m1)
h3 = h2 XOR (x[t-2]·m2)
row(h)  = off_h + (h2 mod p_h)          for h in 0..7
row(h)  = off_h + (h3 mod p_h)          for h in 8..15
e[t]    = concat_h table[row(h)] * weight_scale        # [2048] = 16 x 128
```

That is 16 random rows of 128 B (FP8) per token, about 2 KB.

**The block.**

```
k    = rms_g(key_proj · e; norm_key)            # [S][H]
v    = value_proj · e                           # [H]
q    = rms_g(Xs; norm_query)                    # [S][H]
g[s] = <k[s], q[s]> / sqrt(H);  g = sign(g) * sqrt(max(|g|, 1e-6))
gv[s] = sigmoid(g[s]) * v                       # [S][H]
out  = gv + silu(dconv(rms_g(gv; norm_conv)))   # depthwise conv, kernel 4, dilation 3 (taps t, t-3, t-6, t-9)
```

**Decode state per slot:** 9 rows x 8192 of conv history, plus the last 2 token ids.

**In this engine:** `qwen38` implements this block, the hash and the sharded FP8 / int8-row / BF16 tables, with host
gates (`tests/test_ple_host.cpp`). Flash-Next's table is 320,001,536 rows x 160. The row count, the 128-dim rows and
divisor 512 come from config and the headers. Check `ple_table.hpp` for constants left from Flash-Next.

### Gated DeltaNet (30 layers, `Qwen4MoeTextGatedDeltaNet`)

- **Projections:** split, as in Qwen3.5 / Qwen3.8: `in_proj_qkv` [8192 = q 2048 | k 2048 | v 4096], `in_proj_z` [4096],
  `in_proj_a`, `in_proj_b` [32]. Qwen3-Next fused them as `qkvz` / `ba`.
- **Conv:** causal depthwise over the 8192 qkv channels, kernel 4, then silu.
- **Heads:** 16 q/k heads -> 32 v heads with `repeat_interleave` (v heads 2i and 2i+1 share k head i). q and k are L2-normed;
  q is scaled by 1/sqrt(128).
- **Gates:** `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)` in fp32. The state is fp32 [32][128][128]
  (`mamba_ssm_dtype` float32).
- **Output norm:** `RMSNormGated(o) * sigmoid(z)`. The activation is `output_gate_type` = **sigmoid**, not Qwen3-Next's silu.
  The weight is plain `w` (initialised to ones), not `1 + w`.
- **In this engine:** `qwen38`'s GDN (`GdnShape::swish` = false) already is this. 32 v heads split 16 / 16 at TP2.

### Attention: QSA (10 layers, `Qwen4MoeTextAttention` + `Qwen4MoeTextQSAIndexer`)

**Projections and gate.**

- `q_proj` [8192] is per head `[q 256 | gate 256]` x 16. k/v are 2 heads x 256.
- q_norm and k_norm per head (`1 + w`).
- The output is `o_proj(attn * sigmoid(gate))`.
- Scale 1/16.

**Rope.**

- NeoX `rotate_half` over the first 64 of 256 dims (partial 0.25), theta 1e7.
- Interleaved M-RoPE [11, 11, 10] over the 32 frequencies (T, H, W pick frequencies `i % 3`). For text all three
  positions are equal, so it is plain 1-D rope.
- 1,048,576 positions are native: no YaRN.

**Indexer (per query token).**

```
iq  = rope(q_layernorm(index_qk_proj_q · x))                       # 4 heads x 128, rope on dims 0..63
ik_t = index_qk_proj_k · x                                           # 1 head x 128, raw
kc_b = rope_at(start of block b)(k_layernorm(mean(ik over the 4 tokens of block b)))
score(b) = sum_h relu(iq_h · kc_b) / sqrt(128)
```

**Selection.**

- Over the **complete** blocks before the query (`(pos + 1) // 4` of them), take the top 512 (= budget 2048 / ratio 4).
- Expand them to tokens, then add the open block's up-to-3 tokens outside the budget.
- When the query completes its own block, that block is a candidate like any other (no forced local window).
- With 2,048 or fewer tokens of context every block is selected, so the attention is exactly dense causal.
- **One selection is shared by all 16 heads** (the mask is [q, kv], broadcast over heads).

`masking_utils.build_selection_mask` / `select_compression_indices` in transformers are the reference.

**Compared with:**

- **DeepSeek-style DSA:** that indexes single tokens (weighted ReLU over 64 fp8 heads) and takes the top-2048 tokens. Qwen4
  pools 4 keys into one (mean -> norm -> rope at the block start), takes the top 512 blocks with an unweighted ReLU sum over
  4 heads, and adds the open tail.
- **Our 27B trained QSA** (`arch/qwen35/trained_qsa.cpp`, the hl80-v3 bank): a sidecar indexer we trained on a dense model,
  with F32 `_qsa_indexer.{q_proj, k_proj, q_norm, k_norm, k_block_norm}` and gated to the 5120 x 64 shape. Qwen4's indexer is
  part of the pretrained weights, so there is nothing to train, and `qwen38`'s native indexer (`kernels/attention/qsa_ref.hpp`)
  already matches these constants.

**KV quantization.** The model was trained with **quantization-aware training for an NVFP4 KV cache**; the vLLM recipe
notes this and uses an FP8 indexer cache. So 4-bit V (our k8v4) is inside what it was trained for.

**In this engine:** `qwen38` QSA has everything except the head group.

- `kernels/attention/qsa.cpp` asserts `G == 12 || G == 6` (`qsa.cpp:700`, `check_heads` at `qsa.cpp:1315`).
- Qwen4 is 16 / 2 = 8 q heads per kv head (8 per card at TP2). That is one 8-row DPAS call, the same shape the 6-in-8
  (TP4) case already uses.
- KV formats: `qwen38` takes `int8`, `bf16`, `int8-v4`, `int8-v4h` (V rotated per 32 dims, as `vrot.hpp`) and `k4v4` (rotated int4 K and V, a bf16 scale per 32 dims, 288 B per token and kv head). The last two are refused with the KV split by tokens.

### MoE (40 layers)

- **Router:** `softmax(router · u)` in fp32 over 256 experts, top 8, renormalised (`norm_topk_prob`; absent from
  config.json, default True).
- **Experts:** SwiGLU with inter 512.
- **Shared expert:** `sigmoid(shared_expert_gate · u) * SwiGLU_512(u)`.
- **Output:** the sum of the two.
- **In this engine:** exactly `qwen38`'s MoE (`kernels/moe/moe.hpp`; the router and the shared gate are one bf16 matrix).

### MTP (1 layer, in the checkpoint; vLLM `nvidia/mtp.py`, SGLang `qwen4_exp_mtp.py`)

```
e   = fc_embedding( rms(embed(x[t+1]); pre_fc_norm_embedding) )            # [H]
Hn  = rms(Xs_main; pre_fc_norm_hidden)                                       # over all 8192 (not per group), (1+w)
X0[s] = fc_hidden(Hn[s]) + e                                                 # [S][H], fc_hidden shared by the streams
X1  = decoder layer (QSA attention + MoE, its own HC modules) on X0
y   = mtp.hyper_connection_mixer(X1) -> the target's lm_head
```

- **Hidden input:** the pre-final-mixer multi-stream state of the target model. Later draft steps feed the MTP layer's
  own pre-mixer state back in.
- **Shared with the target:** the MTP layer has its own KV and indexer cache and reuses the target's embedding and
  `lm_head`.
- **Upstream defaults:** 3 draft tokens. vLLM reuses step 0's QSA selection on later draft steps
  (`index_share_for_mtp_iteration`).
- **In this engine:** `qwen38` MTP (`arch/qwen38/mtp.cpp`) has this structure (`fc_embedding` / `fc_hidden`, HC mixers) but
  loads it from a separate `--mtp` directory. Qwen4 ships it as `mtp.*` in the main checkpoint, with FP8 experts in the
  FP8 repo.

### Vision

- Qwen3-VL-style tower: patch 16, temporal 2, merge 2, 27 blocks x 1152 (16 heads), learned `pos_embed` 2304 resampled
  bilinearly, 2-D axial rope, LayerNorm. Merger LN -> 4608 -> GELU -> 2048. No deepstack.
- `image_token_id` 248056 and `video_token_id` 248057 are ordinary ids to the n-gram hash.
- **In this engine:** `arch/common/vision.cpp` and `model/vision.cpp` (refuses deepstack; Qwen4 has none). The merger's
  `out_hidden_size` is 2048 instead of 2560.

## Tokenizer, chat format, tool calls

**Vocabulary.**

- Ranks 0..248,043 are the Qwen3.5 BPE, and the pre-tokenizer regex is the Qwen3.5 one:
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
- 276 special slots: 248044 `<|endoftext|>`, 248045 `<|im_start|>`, 248046 `<|im_end|>`, 248058 / 248059 tool_call,
  248068 / 248069 think, and so on.
- `tokenizer-compat/tokenizer.json` holds the same vocabulary: we decoded all 248,044 entries byte-level against
  `tiktoken.model` and found 0 mismatches.
- So the engine's `tokenizer.json` loader can serve Qwen4 unchanged (no tiktoken loader is needed), provided the split
  regex is on its allow-list. It is: the string is `kSplitPatternLM` in `text/tokenizer.cpp:134`, character for character.

**What does change: control tokens.** `encoding_qwen4.py` renders a conversation as segments:

- Protocol scaffolding is encoded with special tokens allowed.
- Data (user, tool and assistant text) is encoded with **no** special-token matching, so a literal `<think>` typed by a
  user becomes `' <' 'think' '>'`.

The engine must do the same: render by segments, and match added tokens only in scaffolding. Otherwise prompts differ
from training. `tokenizer-compat` documents this mismatch.

**Template.**

- The system turn carries `Reasoning effort is set to {xhigh|high|low}.` (`off` = no thinking).
- `preserve_thinking` is on by default.
- The generation prompt ends with `<think>`.
- The Jinja template is `tokenizer-compat/chat_template.jinja`: the same text, which our Jinja interpreter can render.
  Pair it with the segment-aware tokenizer above.

**Tool calls.**

- The format is qwen3_coder XML: `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`
  (`qwen4_detector.py`).
- `parser_qwen3.cpp` already parses it, as `qwen3_xml`.
- Types follow the tool schema (string stays string).
- EOS is 248046 / 248044.

**In the engine (host-tested, no GPU).**

- `Tokenizer::load(dir)` falls back to `dir/tokenizer-compat/tokenizer.json`, so the checkpoint folder loads as is.
  `Tokenizer::encode_data` encodes text with no added-token matching.
  Gate: `tokenizer_golden_qwen4.json`, 45 texts against `Qwen4Tokenizer.tokenize_segment`, in both modes, ids identical.
  The texts include `<think>` and `<|im_start|>` typed as data, CJK, emoji, combining marks and `\r\n`.
- `ChatFormat::render_segments` returns the prompt as `PromptSegment`s (text + `special`). The server tokenizes each
  segment on its own: scaffolding with `encode`, data with `encode_data`. Other formats return one scaffolding segment,
  so their ids do not change.
- `template_qwen4.cpp` renders `Qwen4ChatEncoder.encode` segment for segment. It covers:
  - the (`enable_thinking`, `reasoning_effort`) table and its error messages; `off` pre-fills `<think></think>`;
  - `preserve_thinking`, tools in `<tools>`, tool calls, and tool results reordered by `tool_call_id`.
- A checkpoint whose `config.json` `model_type` is `qwen4_moe` gets this format whichever arch serves it.
  `--chat-template auto` keeps the built-in renderer. `jinja` renders `tokenizer-compat/chat_template.jinja`, the same
  text but with flat-string ids.
- `thinking_with_effort`: `reasoning_effort: "off"` alone in `chat_template_kwargs`, or a top-level `"off"`, starts the
  parser after `</think>`.
- The parser is qwen3_xml. Its arguments are read as `Qwen4Detector` reads them: CRLF accepted; the schema's first type
  decides; with no schema, `json.loads`.
- Gate: `chat_golden_qwen4.json` (`tools/gen_chat_golden/qwen4_reference.py`, the checkpoint's own encoder and
  detector). It holds 43 conversations, with text byte-exact and ids identical, and 9 detector parses. The Jinja
  template renders the same text for all 43.
- Deviations, all lenient where the reference raises:
  - tool-call `arguments` that are not JSON render no parameters;
  - `refusal` / `thinking` content parts are text;
  - content before a tool call loses its outer whitespace, as for qwen38;
  - a call cut off by the end of generation is still returned.

## Memory on two B60 (24 GB each)

### The n-gram table decides the layout

At 20.48 GB (FP8) it is a third of the checkpoint. A token reads 16 rows of 128 B from it.

| table placement | per card | consequence |
|---|---:|---|
| on the cards, heads 0-7 / 8-15 | 10.24 GB | ~2-3 GB per card left for KV: about 4 slots x 70K |
| pinned host RAM | 0 | 20.5 GB pinned does not fit a 25 GB host |
| SSD, read in place (`qwen38`'s `RowReader`, page cache for repeats) | 0 | needs 20.5 GB of SSD; the KV gets the rest of VRAM (below) |
| HDD, read in place | 0 | random reads at ~150 IOPS: unusable for decode |
| 4-bit table (lossy; NVFP4 / int4 rows) | 5.3 GB on the cards | needs its own quality gate |

Recommendation: the FP8 table as shipped, on SSD, read in place.

- This is the path `qwen38` already serves Flash-Next's 52.5 GB int8 table with. On this host the drive that has the
  room is the 29 GB-free SSD.
- The decode cost is 16 x 128 B of `pread`s per token, mostly page-cache hits.
- Moving the table onto the cards stays an option behind a flag, for when VRAM is to spare.

### Sizes per format and candidate (from the inventory)

int4 = GPTQ sym g128: 0.5 B + an fp16 scale per 128 + qzeros. int8 = per-row, as `qwen38` stores its dense matrices.

| tensors | params | BF16 | int8 | int4 g128 |
|---|---:|---:|---:|---:|
| routed experts | 32.21 B | 64.42 GB | 32.21 | 16.74 |
| MTP experts | 0.81 B | 1.61 | 0.81 | 0.42 |
| shared experts | 0.13 B | 0.25 | 0.13 | 0.07 |
| attention q/k/v/o | 0.27 B | 0.55 | 0.27 | 0.14 |
| GDN qkv / z / out | 1.01 B | 2.01 | 1.01 | 0.52 |
| lm_head | 0.51 B | 1.02 | 0.51 | 0.26 |
| embed_tokens (host-pinned in `qwen38`) | 0.51 B | 1.02 | 0.51 | — |
| hyper-connections | 0.34 B | 0.69 | 0.34 | 0.18 |
| MTP dense (attention, fc, HC, shared) | 0.05 B | 0.11 | 0.05 | 0.03 |
| router, indexer, PLE projections, GDN a/b, norms, conv | 0.06 B | 0.12 | — | — |
| vision | 0.45 B | 0.89 | — | — |
| n-gram table | 20.48 B | 40.96 | 20.48 (FP8 as shipped) | 10.64 |

### Format: a placeholder for the recipe

The per-tensor precision (int4 / int8 / bf16, with rotation or not) comes from the separate quantisation-recipe study.

The candidate below is the 27B's recipe carried over:

- **int4, GPTQ sym g128 from the BF16 base:** every Linear of the body, `lm_head` and the MTP linears.
- **bf16:** GDN `in_proj_a` / `in_proj_b`, router + shared gate, hyper-connections, indexer, PLE projections, norms, conv and
  vision.

| per card, TP2 | candidate (27B recipe) | `qwen38` defaults (int4 experts, int8 dense) |
|---|---:|---:|
| routed + MTP experts (half of each expert on each card) | 8.58 | 8.58 |
| shared experts (replicated) | 0.07 | 0.13 |
| attention (heads split) | 0.07 | 0.14 |
| GDN (heads split) | 0.26 | 0.50 |
| lm_head (vocab split) | 0.13 | 0.13 (int4) |
| hyper-connections (replicated) | 0.69 (bf16) | 0.34 (int8) |
| router, indexer, PLE projections, norms, MTP dense | 0.15 | 0.15 |
| **weights** | **~9.95 GB** | **~9.97 GB** |
| vision (`--vision 1`, split) | +0.45 | +0.45 |

The FP8 reference (experts kept as FP8, widened in the GEMM) is (32.2 + 0.8) / 2 = 16.5 GB of experts per card, plus
1.5 GB (int8 dense) or 2.9 GB (bf16 dense). That totals ~18-19.4 GB per card: it fits with the table on SSD and leaves
~3-4 GB per card of KV. Enough for the quality gate, not for serving.

### KV and state per card (TP2: one kv head per card)

- **KV, k8v4 (int8 K, int4 V), per kv head and token:**
  - K 256 B + an fp32 scale;
  - V 128 B + 8 bf16 scales (one per 32 dims).
  - That is 404 B per layer; 10 QSA layers + the MTP layer = **4,444 B per token**.
  - bf16 KV would be 11,264 B.
- **Indexer cache:** one 128-dim bf16 key per 4 tokens per layer = 64 B per token per layer. Over 11 layers that is
  **704 B per token**, replicated (352 B with an FP8 cache, as upstream uses).
- **Together: ~5.15 KB per token per card.**
- **GDN state per slot:** 30 layers x 16 v heads x 128 x 128 x fp32 = 31.5 MB per card, plus 0.74 MB of conv rows. The
  PLE conv history is 147 KB.
  - Speculative verify keeps a few copies of this per slot. It is small next to the KV.

With ~10 GB of weights, ~1-1.5 GB of runtime / graph / scratch per card and a 24 GB card, **~11 GB per card is left
for the KV pool**:

| context | pool tokens | fits |
|---|---:|---|
| 4 slots x 262,144 | 1.05 M -> 5.4 GB per card | yes, with ~5 GB to spare |
| 4 slots x 512K | 2.1 M -> 10.8 GB | about the limit |
| 1 slot x 1M | 1.05 M | yes |
| 16 slots x 128K | 2.1 M | about the limit (GDN state +0.5 GB) |

With the table on the cards instead (10.24 GB each), the pool shrinks to ~0.3 M tokens.

The KV pool is shared (`kv_pages`), so the slot count and the context are limits, not reservations.

### Host RAM (25 GB VM, ~18 GB free next to the current production)

- pinned embedding 1.02 GB (bf16) or 0.51 GB (int8);
- the table's hot rows in the page cache (whatever is free);
- the prefix cache (`XEN_PREFIX_CACHE_GIB`, keep it small, e.g. 4).

Nothing else of the model is on the host.

## Reuse, extend, new

| component | status | where / what |
|---|---|---|
| arch registry, config parse | extend | `arch/qwen38/arch.cpp`. Match `qwen4_moe` / `Qwen4Moe*`. Accept the FP8 `quantization_config` (reference) and our int4 output config. MTP in the checkpoint. Max positions 1M native: no YaRN tiers. |
| checkpoint validate / classify / dense plan | extend | Per-expert FP8 + `weight_scale_inv` names (reference path); `mtp.*` from the same checkpoint; the hard-coded "PLE on NVMe" note. |
| embedding (host-pinned rows) | reuse | `Split::host`. |
| hyper-connections | extend | `kernels/residual/hc*.cpp`. hidden 2048 / low rank 256: inject rows 256 + 4, padded. The fused norm path has a 2560-only register case; add a 2048 instance. |
| n-gram hash + PLE block + table reader | reuse (verify) | `arch/qwen38/ple*.cpp`, `kernels/embed/ple.cpp`, `model/row_reader.hpp`. Re-run `test_ple_host` goldens on Qwen4 ids; check for Flash-Next constants in `ple_table.hpp`. |
| GDN (decode, rows, chunked scan) | reuse | `kernels/linear_attention/gdn*.cpp`. 16 k / 32 v heads, sigmoid gate (`swish` false), split names. |
| QSA attention kernel | extend | `kernels/attention/qsa.cpp`: head group 8 (one 8-row DPAS call; today 12, or 6 padded to 8). |
| QSA indexer, block pooling, select | reuse | `qsa_ref.hpp` constants are the same (4 + 1 heads x 128, ratio 4, budget 2048, + open block). |
| KV `int8-v4h` (k8v4 Hadamard V) | extend | Port the `vrot` V rotation from the qwen35 GQA kernels into `qsa.cpp`; drop the `serve.cpp:63` refusal. `int8-v4` already works. |
| MoE router, shared gate, experts | reuse | `kernels/moe/*`. 256 experts top-8; inter 512 = 256 per card (2 groups of 128 in down). |
| FP8 experts (reference / fallback) | new | Wire `kernels/tile/fp8_tile.hpp` (W8A16 E4M3 widen, not referenced yet) with 128 x 128 block scales. |
| int4 experts / lm_head | reuse | GPTQ/AutoRound sym g128 layouts (`W4Layout::gptq`), `--lm-head int4`. |
| MTP layer | extend | `arch/qwen38/mtp.cpp`: load `mtp.*` from the main checkpoint (FP8 or int4 experts), QSA head group 8, step-0 index reuse. |
| block drafter | reuse | DFlash 2 path (`arch/common/dflash.cpp`). `RadixArk/Qwen4-35B-A3B-Dflash2` exists (block 8). |
| tokenizer | extend (small) | `text/tokenizer.cpp` loads `tokenizer-compat/tokenizer.json` (vocabulary identical, regex = Qwen3.5). New: a "data segment" encode without special-token matching. |
| chat template | extend | Jinja `tokenizer-compat/chat_template.jinja`; builtin renderer from `template_qwen38.cpp` with the `reasoning_effort` system line and `preserve_thinking`. |
| tool + reasoning parser | reuse | `parser_qwen3.cpp` (`qwen3_xml`), `<think>` opened by the prompt. |
| vision tower | reuse (verify) | `arch/common/vision.cpp`. Merger out 2048. |
| TP2 wire, graphs, slots, prefix cache, KV lending | reuse | As `qwen38`. |
| offline bake | extend | `tools/bake` already bakes a BF16 `qwen4_exp` (fused experts, PLE int8 rows) with in-engine calibration. Dimensions from config. |
