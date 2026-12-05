# Qwen4-35B-A3B executor: plan and gates

**Status: phase 0 (this plan and [qwen4-moe.md](qwen4-moe.md)). No engine code yet, nothing run on a GPU.** The model, its
math, the tensor inventory, the memory plan and the component table are in `qwen4-moe.md`. This file is the build order.
Each step lands with its gate, and GPU steps run only in a downtime window.

## Approach

**Extend `qwen38`; do not fork it.** Qwen4-35B-A3B is the Qwen4-Exp network that `qwen38` serves for Flash-Next, at
these dimensions:

- hidden 2048;
- 40 layers;
- 16 / 2 attention heads;
- 32 GDN v heads;
- HC low rank 256;
- inter 512;
- top-8;
- 10M n-gram base;
- MTP in the checkpoint.

So the work is:

- generalise the places that still carry Flash-Next constants;
- add an 8-head attention group;
- load MTP from the same checkpoint;
- add an FP8 reference path;
- quantise.

Every generalised kernel keeps Flash-Next's bits: its existing gates must stay green.

The CPU golden reference is the oracle for every step: transformers main `Qwen4MoeForCausalLM` (commit `d10b4b4`) on a
tiny synthetic config, and our host reference on real weights.

## Phases

### P1. Host reference and goldens (no GPU)

1. **Venv for the reference.** Make a new venv (CPU torch, transformers from a shallow clone of main) and build a tiny
   synthetic `qwen4_moe` config:
   - 4 layers (3 GDN + 1 QSA), PLE at layer id 2, 8 experts top-2, hidden 256, `hc_lowrank` 32;
   - a small n-gram base (primes after 1,000);
   - budget 16 / ratio 4, so selection is exercised at short lengths.

   GPTQModel's `tools/qwen4_synth.py` builds the same topology and can serve as a cross-check.
2. **Goldens.** Dump per-layer outputs, routes, n-gram row ids, indexer scores and selections, the final mixer output and
   logits for prompts up to 64 tokens. Include:
   - an EOS inside the sequence (the n-gram reset);
   - a prompt that crosses the budget, so selection is not dense.
3. **Host reference: `qwen38` ref ops, generalised.**
   - Bring the existing `qsa_ref.hpp`, PLE host reference and GDN host gates to the config's dimensions.
   - Add a host HC reference and an MTP fusion reference.
   - **Gate H1:** bit-identical on the elementwise steps; within 1 BF16 step on GEMM-based steps; identical route ids and
     selected blocks.
4. **Real header.** `xenithium-inspect --validate-only` on the FP8 checkpoint; the validator lists exactly the inventory
   table. Then a real-weight host forward of a few tokens through the FP8 checkpoint (expert rows widened on the host).
   - **Gate H2:** greedy ids sensible on fixed prompts; per-layer RMS matches transformers on a single layer loaded alone
     (the full model is not loadable in 25 GB of RAM).

### P2. Weights: format and placement

1. **Config and loader.**
   - Match `qwen4_moe`. Parse the FP8 `quantization_config` (block 128 x 128, `weight_scale_inv`; table `weight_scale`).
   - Load `mtp.*` from the main checkpoint.
   - Dense plan: as `qwen38` (heads split, HC / router / indexer / PLE projections replicated, vocab split, embedding
     host-pinned).
2. **FP8 experts (reference / fallback).** Store e4m3 as is plus F32 block scales, and run them through
   `kernels/tile/fp8_tile.hpp` (W8A16 widen in the DPAS tile).
   - Expert TP: each card holds half of every expert, about 16.5 GB per card with the MTP experts.
   - This build is the quality reference on the cards and the fallback if int4 fails its gate.
3. **The int4 checkpoint (see Quantisation below).** Its layout is the existing `W4Layout::gptq`. The per-tensor table
   comes from the recipe study.
4. **The n-gram table.** Keep FP8 as shipped and read it in place from SSD (`RowReader`). Optionally: on the cards, split
   by head (`--ple-device`), or a 4-bit table behind its own quality gate.
5. **Gate W1:** per tensor and card, a host readback checksum against the file bytes.

### P3. Kernels, one at a time (`test_qwen4_ops`, G3)

Each kernel is checked on dumped real rows against the host reference.

| kernel | change | gate |
|---|---|---|
| HC mix / inject / final mixer | hidden 2048, rank 256 (inject rows 260, padded); fused norm instance for 2048 | bit-identical vs host |
| PLE block + n-gram gather | dims from config; Qwen4 ids | row ids identical; output within 1 BF16 step |
| GDN decode / rows / scan | 16 / 32 heads (already generic) | as `test_gdn` |
| QSA attention, group 8 | new `G == 8` instance (one 8-row DPAS call) | within 1 BF16 step; Flash-Next G = 12 / 6 unchanged |
| indexer + select | none expected | identical selected blocks |
| FP8 expert GEMV / rows | new wiring of `fp8_tile` | ≥ 95 % within one BF16 step |
| router + shared gate | none | identical top-8 ids (ties aside) |
| `int8-v4h` KV in QSA | port the V rotation (`vrot.hpp`) | round trip vs host; attention within bound |

### P4. One card, one slot, decode (G4)

- **Setup:** the int4 build, 20 layers' experts only if needed, or the whole model with a short context. The int4 model
  is ~19 GB on one card with the table on SSD, so it fits.
- **Check:** fixed prompts, 32 greedy tokens, the same ids as the host reference (FP8 build: as transformers on the
  same weights).
- **Report:** per-position max |dlogit| and top-5 overlap.

### P5. Two cards (G5)

- **Setup:** heads split, expert TP, fp32 exchanges. HC, router and indexer replicated: route ids and selected blocks
  must be equal on both cards.
- **Check:** the same greedy ids as G4.

### P6. Prefill (G6)

- **Setup:** chunked prefill (GDN chunk scan, QSA rows with selection per query, the PLE conv across chunk edges, n-gram
  context across chunks).
- **Check:** prompt logits vs token-by-token decode on 1K-8K prompts, then on 16K and 64K prompts (selection active).
  The continuation after prefill is identical: the same next 32 greedy tokens.

### P7. Slots (G7)

- **Setup:** 4 and 16 slots in one step, with each slot's GDN state, PLE conv / n-gram context, KV pages and indexer
  cache.
- **Check:** 4 slots in one step == each alone, including slot reuse after release and prefix-cache resume. A resume must
  restore the PLE conv and the 2-token n-gram history too.

### P8. Server (G8)

Host checks:

- **Tokenizer:** `tokenizer-compat/tokenizer.json`, plus data segments encoded without special-token matching.
- **Encoder parity:** the token ids of our renderer == `encoding_qwen4.py` on a golden set: system / user / tool /
  assistant turns, `<think>` typed as text, `reasoning_effort` xhigh / high / low / off, `preserve_thinking`, two tool
  calls with typed parameters, tool results reordered by `tool_call_id`.
- **Parser:** `qwen3_xml` cases from `qwen4_detector.py`.

Then on the cards:

- an end-to-end `/v1/chat/completions` smoke test with tools and streaming;
- one image (`--vision 1`).

### P9. Speed (each change keeps G4 / G5 identity or a KL bound)

- **Decode experts:** int4 W4A16 exact, then W4A8; hot / cold expert placement as `qwen38` (everything fits in VRAM at
  TP2).
- **Dense trunk:** int8 per-row GEMVs. HC: test bf16 vs int8 (`qwen38` runs it int8).
- **Prefill:** `--prefill-moe w4a8`, `--prefill-dense w8a8-row`, oneDNN / XMX GEMMs, prefill graphs.
- **TP2:** P2P wire, bf16 wire where it is exact enough.
- **KV:** `int8-v4h` k8v4. The model was trained for NVFP4 KV, so also try an FP8 indexer cache (352 B per token instead
  of 704).
- **Graphs:** step graphs per row shape.
- **Goal:** 250-350+ tok/s per agent under concurrency.

### P10. Drafters

- **MTP:** the in-checkpoint MTP layer. 3 draft tokens upstream; step-0 index reuse; its own KV and indexer cache.
  - **Gate:** output identical to non-speculative greedy; acceptance length reported per category (bench `decode`).
- **DFlash 2:** `RadixArk/Qwen4-35B-A3B-Dflash2` through the existing block-drafter path. Try MTP vs DFlash 2 vs both
  (`XEN_DRAFTER_MTP_FROM`) at 1 / 4 / 16 streams.

## Quantisation (the int4 build)

**Source: the BF16 base `Qwen/Qwen4-35B-A3B`.** It is 113.6 GB: fused BF16 experts and a 41 GB BF16 n-gram table.
Quantising from BF16 beats FP8 -> int4, because it avoids a double rounding of the experts.

**The per-tensor table:** placeholder, fed by the recipe study. The sizes of each choice are in `qwen4-moe.md`. The
default candidate is the 27B's recipe:

- int4 GPTQ sym g128 on the body, `lm_head` and the MTP linears;
- bf16 on `in_proj_a` / `in_proj_b`, router + shared gate, HC, indexer, PLE projections, norms and vision.

**Tools, two routes. Pick one after the P1 references exist.**

1. **gptqmodel.** GPTQModel main (v7.14) defines `qwen4` / `qwen4_exp` (it takes `qwen4_moe` as an alias). Our pinned
   venv has 7.3.2, so install into a new venv.
   - **Default scope:** QSA q/k/v/o, GDN `in_proj_qkv` / `in_proj_z` / `out_proj`, the shared expert and the routed
     experts. PLE, HC, router, indexer and MTP stay in the checkpoint dtype, so the MTP linears and `lm_head` are a second
     bake (as Launch80's head + MTP bake on the 27B).
   - **Caveat:** the definition was written against the leaked config. Check it against the released checkpoint on the
     P1 tiny model (quantise -> reload -> parity) first.
2. **The engine's own bake (`tools/bake`).** It already bakes a BF16 `qwen4_exp` checkpoint with the same fused expert
   names:
   - in-engine calibration (the engine computes PLE from the table on disk);
   - layer-wise AutoRound of the experts on the cards, resumable;
   - PLE int8 rows.

   Its dimensions must come from config (P2). It avoids the Python model and the PLE table in RAM.

**Constraints on this host** (25 GB RAM VM, BF16 on HDD, ~11 + 29 GB free on the SSDs):

- **The n-gram table must never be loaded whole** (41 GB). For gptqmodel, replace `ngram_embedding` with a gather from
  a precomputed calibration row cache:
  - collect the row ids of the calibration tokens;
  - stream the table's shards once, in order (HDD sequential, ~5 min);
  - keep only those rows: ~8.4 M rows x 256 B ≤ 2.1 GB before de-duplication.
- **The calibration hidden states are 4 x wider** (the HC residual, 8192 values). 256 x 2048 tokens x 8192 x bf16 =
  8.6 GB, so keep them on the card or on disk, not in RAM.
- **MoE coverage:** at top-8 of 256, an expert sees ~1/32 of the calibration tokens on average, and the coldest far
  fewer. Use expert-balanced calibration: gptqmodel's MoE routing override (all tokens through every expert for the
  Hessian), or more samples, and log the tokens per expert with a minimum. The recipe study sets the numbers.
- **GPU:** the run needs a downtime window, because nothing runs beside live serving on the same card.
  - Settings as the 27B's GPTQ: `ZE_AFFINITY_MASK=0`, fp32-only linalg warmup off, CPU Cholesky / eigh.
  - The 27B body took 1.5 h of module time for 400 modules. Qwen4 has 30,720 expert modules (2048 x 512) plus ~200 dense
    ones; estimate 4-8 h on one card.
  - **The user must approve the window** (or production moves to one card for it).
- **Memory cap:** run under `systemd-run --user --scope -p MemoryMax=…`, offload to disk on the 29 GB-free SSD.

**Quality gate for the int4 build** (before any serving change):

1. **Reference:** the FP8 build on the cards (P2 step 2; experts FP8, table FP8), greedy, the same sampler.
2. **KL / perplexity:** `xenithium-kl dump` / `compare` on held-out text not in the calibration set (wikitext, chat, code;
   the 548-token set plus 32K-token documents). KL(FP8 || int4) per position bucket, top-1 agreement, perplexity ratio.
   - **Proposed bar:** mean KL ≤ 0.05 and perplexity ≤ +2 %, compared with what Intel's W4A16 Flash-Next reaches on the
     same harness.
3. **Agentbench:** the full agentbench (tool calls, long context), pass rate within run-to-run noise of the FP8 build.
4. The same three for any lossy table (4-bit) or KV (`int8-v4h`) choice, one change at a time.

## Status: P1-P3 as built (branch feat/qwen4-moe)

Qwen4 is served by the `qwen38` arch (`Config::Family::qwen4`, matched on `model_type` `qwen4_moe` / `qwen4_moe_text`
or a `Qwen4Moe*` architecture). Every dimension comes from config.json. The size-dependent pieces were generalised:
the HC register norm at hidden 2048 (rank 256), and the test shapes of the PLE, GDN and MoE gates. Flash-Next code paths
are unchanged, and their test cases run next to the Qwen4 ones in the same binaries.

- **H1** (`xenithium-test-qwen4-ref`, `XEN_QWEN4_GOLDEN=DIR` from `scripts/qwen4-golden.py`)
  - **What it compares.** The qwen38 host references, composed as one forward pass, are checked against the fp32
    forward of the tiny model. Transformers' own bf16 run is the yardstick: each module must be no further from fp32
    than 1.25x the bf16 run's error, or within 2^-8 normwise.
  - **Exact checks.** N-gram row ids must be identical. Routes and selected blocks must also be identical, except where
    the reference has a bf16 tie. Greedy ids may miss no more often than transformers-bf16 does.
  - **Result.** It passes, and every module is 3-15x closer to fp32 than transformers' bf16 chain. Within-one-step
    counting is not used: it is meaningless near zero, and the bf16 chain's rounding points differ from the engine's.
- **H2** (`XEN_QWEN4_REAL=golden.safetensors XEN_QWEN4_CKPT=DIR`)
  - The reference comes from `scripts/qwen4-real-golden.py`, which streams transformers over the real FP8 checkpoint
    one layer at a time. Experts are dequantised on the host, and table rows are gathered from the shards.
  - `QWEN4_FP32=1` writes the fp32 forward (`golden_fp32.safetensors`), the reference; the bf16 run is the yardstick,
    as in H1. Prompt: "The capital of France is Paris. The capital of Germany is" (12 tokens).
  - Result: every module of the engine's host forward is 25-60x closer to the fp32 forward than transformers' bf16 run.
    Normwise: gdn 4.2e-3 vs 0.11, qsa 6.1e-3 vs 0.081, moe 4.8e-3 vs 0.14, logits 1.7e-3 vs 0.094.
  - Routes (40 / 40) and selected blocks (10 / 10) are identical. Greedy ids match the fp32 forward on all 12 positions;
    the last one is " Berlin". Transformers-bf16 misses one: " France" for " Germany" at position 9.
- **W1** (`xenithium-probe w1 --model DIR [--dense-bytes 1|2]`)
  - Every tensor of the dense plan, plus the MTP layer's, is checked on both cards against the file. Raw and host
    slices must be byte-equal. int8 / bf16 matrices are run through the card's GEMM against a double reference of the
    file's slice.
  - It passes on the FP8 checkpoint in TP2. Both int8 (served) and bf16 dense: 707 tensors, 1413 of 1413
    (tensor, card) slices; worst matrix relative error 3.3e-7 (int8) and 5.3e-7 (bf16).
- **G3**
  - Passed (TP2 window): `test-head` (HC 2048 / 256 rows and combine), `test-ple` (Qwen4 dims), `test-gdn` (16 / 32
    heads, TP2 card dims, the tree core) and `test-moe` (256 experts, top-8, inter 512: one card, TP, rows, a8, rotated).
  - The two-card GDN y check now uses the one-card k split, as the four-card check already did.
  - QSA (merged from feat/qwen4-qsa):
    - Group 8: decode, trees and prefill tilings, one or two cards. Worst error 1.2e-2 of the row scale against the
      host; at most 2 bf16 steps, on 2-4 of 208,896 values (two roundings: attention, then the gate). Flash-Next's
      group 12 shows the same.
    - `int8-v4h`: stored V is exact against the host.
    - `k4v4`: stored K and V are exact.
    - Flash-Next group 12 / 6: 46 result digests are bit-identical before and after.
  - KV per token per card (TP2, 11 QSA layers, bf16 indexer cache) and the tokens that fit in an 11 GiB pool:
    | KV | bytes / token / card | tokens in 11 GiB |
    |---|---:|---:|
    | bf16 | 11,968 | 0.99 M |
    | int8 | 6,424 | 1.84 M |
    | int8-v4 / int8-v4h | 5,148 | 2.29 M |
    | k4v4 | 3,872 | 3.05 M |

    These exclude the GDN state, about 32 MB per slot per card. With int8-v4h, 4 x 512K, 16 x 128K and 2 x 1M fit.
    The quality gate for lossy KV (greedy agreement, KL and a needle test against bf16 KV) is P4 work.
- **Loader and serving**
  - FP8 config (128 x 128 block scales).
  - `--mtp self`: the MTP layer from the model's own checkpoint.
  - `--ple-dir DIR`: the n-gram table from copies of its shard files, e.g. on an SSD. It is read in place, with
    readahead off, retried reads and slow-gather logs.
  - `xenithium-bake rtn` takes its dimensions from the config.
  - Presets: `models/presets/qwen4-35b-a3b{,.tp2}.env`, with the Flash-Next Coder's served settings.
  - Table placement: the FP8 table is in `model-00001` .. `model-00011-of-00033.safetensors`, 21.04 GB. File 11 also
    holds other tensors. Copying those 11 files to an SSD directory and passing `--ple-dir` serves the table from there.

## Open questions

1. **The n-gram table.** SSD in place (needs 20.5 GB of the 29 GB free there), or on the cards (10.24 GB per card, ~4
   slots x 70K)? Or try a 4-bit table behind its own gate?
2. **The quantisation window.** 4-8 h of production downtime on one or both cards. Or gptqmodel vs the engine's own
   AutoRound bake.
3. **The per-tensor precision table.** Pending the recipe study: HC bf16 or int8 (0.34 GB per card), GDN int4 or int8
   (0.26 GB per card), shared expert int4 or int8.
4. **Vision.** Serve it on this model (`--vision 1`, +0.45 GB per card)?
5. **Context defaults:** 4 slots x 256K, or 16 x 128K, both within the pool.
