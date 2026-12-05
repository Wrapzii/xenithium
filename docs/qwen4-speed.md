# Qwen4-35B-A3B on two B60: capacity and speed plan

The targets on two Arc Pro B60 (TP2): a KV pool of at least 2,000,000 tokens, prefill at 8,000 tok/s (6,500 the
floor; the same model prefills ~12,000 tok/s on one Radeon AI PRO R9700 of similar matrix throughput), and generation
at 450 tok/s or more per request (single stream, speculative). This file has the plan. The measurements
are added below it as they come. The model and its gates are in [qwen4-moe.md](qwen4-moe.md) and
[qwen4-executor.md](qwen4-executor.md).

**Starting point.** The Flash-Next (QFN) serving path in `qwen38` is the baseline, and it is already tuned. The work
is in three steps:

1. Check that Qwen4's geometry takes the same fast kernels.
2. Check that QFN's flags carry over.
3. Optimize only where Qwen4 differs, or where the measurements miss a target.

## Geometry: Qwen4 against the QFN Coder, per card at TP2

| | QFN Coder (qwen38-coder-w4a16) | Qwen4-35B-A3B |
|---|---|---|
| hidden / HC low rank | 2560 / 320 | 2048 / 256 |
| layers (QSA + GDN) | 48 (12 + 36) | 40 (10 + 30) |
| q heads per card per kv head | 12 | 8 |
| GDN v heads per card | 24 | 16 |
| experts, top-k, inter per card | 256, top-10, 320 | 256, top-8, 256 |
| all experts in VRAM at TP2 | no (an 89 GB checkpoint: cold experts over PCIe) | yes (7.73 GiB per card) |

QFN's 110-210 tok/s single on ai01 comes with cold experts. Upstream measured Flash-Next on four B70s with every expert
hot: 344-352 tok/s single and 8.5-10.3K tok/s prefill. Qwen4 fits hot on two B60s.

## Capacity: 2M tokens of KV

### Bytes per token per card

TP2 splits the KV by heads (one kv head per card). The figures cover 10 QSA layers, plus the MTP layer with `--mtp self`.
The indexer's compressed keys are counted too: bf16 at 64 B per token per layer, or fp8 + an fp32 scale at 33 B.

| KV | per layer | with MTP (11 layers) | 2,097,152 tokens | without MTP (10 layers) |
|---|---:|---:|---:|---:|
| bf16 | 1,088 | 11,968 B | 23.38 GiB | 10,880 B |
| int8 | 584 | 6,424 B | 12.55 GiB | 5,840 B |
| int8-v4 / int8-v4h | 468 | 5,148 B | 10.05 GiB | 4,680 B |
| int8-v4h + fp8 index keys | 437 | 4,807 B | 9.39 GiB | 4,370 B |
| **k4v4** | 352 | **3,872 B** | **7.56 GiB** | 3,520 B |
| k4v4 + fp8 index keys | 321 | 3,531 B | 6.90 GiB | 3,210 B |

Notes on these formats:

- **k4v4** stores K and V as rotated int4 with a bf16 scale per 32 dims. It is inside Qwen4's training: the model was
  QAT-trained for an NVFP4 KV.
- **fp8 index keys** exist only as a host study (`test_qsa_host`), with no device kernel. That study marks them FAIL:
  the top-512 overlap is 0.978 on spread keys and 0.887 on near-tie keys. Each differing block is within 0.031 of the
  512th score.

### Weights per card

From the inventory, with the int8 trunk that `qwen38` serves (`dense_bytes` 1).

| part | per card |
|---|---:|
| routed experts: 10,240 halves of 811,008 B (int4 + fp16 g128 scales) | 7.73 GiB |
| GDN (int8, heads split) | 509 MB |
| hyper-connections (int8, replicated: each card runs all 81 mixers) | 345 MB |
| lm_head (int8, vocab split) | 255 MB |
| attention q/k/v/o (int8) + indexer (bf16, replicated) | 163 MB |
| shared experts (int8, replicated) | 127 MB |
| routers (bf16) + PLE projections | 63 MB |
| MTP layer (256 expert halves + dense) | 0.23 GiB |
| **weights** | **9.33 GiB** |

The embedding is pinned host memory.

### Other VRAM per card

- **Runtime.** `--plan`'s fitted `kRuntimeGiB` = 1.153 + 0.0525 x slots + 0.000533 x (chunk - 512).
  - At 8 slots and chunk 4096 that is 3.48 GiB. It was fitted on QFN (hidden 2560), so it is probably high for 2048.
  - It includes the GDN state: 31.5 MB per slot per card (30 layers x 16 v heads x 128 x 128 fp32), plus conv rows.
- **Bound-bucket graphs:** 0.0625 + 0.64 GiB per Mi tokens of context, so 0.22 GiB at 256K.
- **Vision tower:** 0.70 GiB. This was measured on the 27B, and the tower is the same 27 x 1152 geometry.
- **Reserve:** 3 GiB in QFN's launcher.
  - The 27B measured its real margin (xq.24): warm-up 0.33 + load extras 0.1 + runtime growth 0.80 = 1.23 GiB.
  - So 2 GiB keeps about 0.8 GiB over the measured peak.
- **Prefix cache: host RAM, not VRAM** (pinned snapshots on first use). The cards hold only one snapshot's staging
  buffer and the fork page pairs. A smaller `--prefix-cache-gib` frees no VRAM.

### What fits

The usable VRAM per card is assumed to be 23.6 GiB. The load's `free_after_dense` and `--plan` will confirm it.
"Room" is the VRAM left for the pool after weights, runtime, graphs, vision and reserve.

| setup | room | int8-v4h | k4v4 | k4v4 + fp8 idx | k4v4 without MTP |
|---|---:|---:|---:|---:|---:|
| A: 8 x 256K, chunk 4096, vision, reserve 3 (QFN's reserve) | 6.82 GiB | 1.42 M | 1.89 M | 2.07 M | 2.08 M |
| **B: as A, reserve 2** | **7.82 GiB** | 1.63 M | **2.17 M** | 2.38 M | 2.38 M |
| C: as B, vision off | 8.52 GiB | 1.78 M | 2.36 M | 2.59 M | 2.60 M |
| D: 4 x 512K, vision, reserve 2 | 7.87 GiB | 1.64 M | 2.18 M | 2.39 M | 2.40 M |
| E: reserve 1.5, vision off, chunk 2048 | 10.11 GiB | 2.11 M | 2.80 M | 3.07 M | 3.08 M |

**Plan: k4v4, `--slots 8 --context 262144 --kv-pool-tokens 2097152 --reserve 2`, vision on (setup B).**

- Every expert stays in VRAM, with about 0.3 GiB of slack by the fitted runtime. The real runtime at hidden 2048 is
  probably smaller.
- The pool is capped at slots x context, so 2M needs slots x context ≥ 2,097,152: 8 x 256K, 4 x 512K or 2 x 1M.
- Qwen4's 1M positions are native, so `--yarn-tiers off`.

Fallbacks, in order:

1. Vision off: +0.7 GiB.
2. k4v4 + fp8 index keys: −0.66 GiB of KV. This needs the device kernel and a selection gate (the host study fails on
   near ties).
3. `--kv-lend on` with an oversized pool. Cold experts are lent into the free pages. The pool can be nominally 2M even
   with int8-v4h, but it gives the experts back as the KV fills: at a full pool with int8-v4h, ~2.2 GiB of experts per
   card (~28 %) would be cold and read over PCIe. That makes it a fallback, not the plan.

int8-v4h holds 2M only in setup E: no vision, chunk 2048 (slower prefill), and a 1.5 GiB reserve.

**Lossy-KV gate for k4v4:** k4v4 against bf16 KV on the same int4 weights. bf16 KV fits at ≤ 128K (1.5 GiB per card).

1. Greedy agreement: the 32-token continuations of the G4 prompts, plus the first divergence position on 8K / 32K
   documents.
2. `xenithium-kl` KL and top-1 agreement, by position bucket, on held-out text (548-token set + 32K documents). The
   proposed bar is mean KL ≤ the int4-vs-FP8 KL of the weights, and top-1 ≥ 97 %.
3. Needle: the 8-needle probe at 32K and 121K, plus a 3-turn passphrase. It must be 16 / 16 as bf16 KV.

int8-v4h runs the same gate as a reference point.

## Speed

### The bandwidth floor of a decode step, per card

**Bytes per step.** One row reads 1,658 MB per card:

- the 8 routed expert halves of 40 layers: 260 MB;
- half the shared experts: 63 MB;
- the dense trunk: GDN 509, HC 345, lm_head 255, attention 163, routers + PLE 63.

At ~400 GB/s achievable (88 % of 456) that is **4.1 ms: a 240 tok/s ceiling without a drafter**. Of the 1,658 MB,
1,398 MB is fixed per step whatever the row count.

**Experts per step.** A verify step of R rows reads the union of the rows' experts. With independent routing that is
256 (1 - (1 - 8/256)^R) per layer: 8 / 30.5 / 57 / 101 at R = 1 / 4 / 8 / 16. The real union is smaller where adjacent
tokens share experts; the baseline will measure it.

**Overheads.** Besides the reads, each step has fixed costs:

- the TP reduces: ~8 µs each, 2-3 per layer;
- the QSA indexer: it scores every compressed key, 16 MB per layer at 256K (0.4 ms per step), and selects the top 512;
- the attention over at most 2,051 selected tokens;
- the GDN cores and state (63 MB of read + write);
- the drafter pass;
- sampling.

On the 27B and QFN these added ~2 ms.

| step | bytes per card | floor | + ~2 ms fixed | tokens per step for 450 tok/s |
|---|---:|---:|---:|---:|
| R = 1 (raw) | 1.66 GB | 4.1 ms | ~6 ms (~165 tok/s) | not reachable raw |
| R = 4 (MTP depth 3) | 2.39 GB | 6.0 ms | ~8 ms + MTP ~1 ms | 4.1 of 4: not reachable |
| R = 8 (DFlash 2 block 8 / MTP chain) | 3.26 GB | 8.1 ms | ~10 ms + drafter ~1.5 ms | ≥ 5.2 |
| R = 16 (draft trees) | 4.67 GB | 11.7 ms | ~14 ms + drafter | ≥ 6.9 |

So **450 tok/s single needs 8-row steps that accept ≥ 5.2 tokens**, or copies. QFN on four B70s accepts 3.8-3.9 tokens
per step; the 27B with DSpine accepts 4.95 on the easy mix, and lookup copies reach 15 tokens per step.

Expected results:

- Code, JSON, edits and copies: plausible.
- Prose: unlikely without making the step cheaper.

Per-category numbers will be reported against the target, not one blended figure. The MTP drafter must not read the
full lm_head per draft step (3 x 255 MB = 1.9 ms per step), so `--draft-vocab` matters for MTP.

**Levers that shorten every step.** Each lossy one needs its quality gate.

- **Lossy:**
  - GDN int8 -> int4 (`--gdn-w4 int4`): −255 MB, −0.64 ms.
  - lm_head int4: −127 MB, −0.32 ms.
  - HC int4 or HC split over the cards: −172 MB, −0.43 ms. The split adds 81 small exchanges, which the code
    comments measured as a loss.
- **Lossless:** step graphs (already on), fewer launches and fused reduces, a cheaper 16-row GDN core (the 27B's
  open item), the fa-body decode attention for long chains (xq.21).

### Prefill: 8,000 tok/s = a 4,096-row chunk in 512 ms (6,500: 630 ms)

Plan: profile a whole chunk end to end (`XEN_PF_PROFILE=1` phases, `XEN_PF_LOG` gathers) and attack the largest
pieces: the n-gram gather, attention + indexer, the GDN chunk path, launches / syncs, the TP2 exchanges.

**Compute.** It is not the limit:

- About 6 GFLOP per token; the GEMMs at ~150 int8 TOPS per card come to ~80 ms per chunk.
- The rest is the GDN chunk scan, QSA prefill attention with selection, HC, norms, activation quantisation and the
  split sums.
- Upstream Flash-Next reads 10K tok/s on four B70s; on the 27B, the GEMMs were ~50 % of a chunk.

**Risk 1: the n-gram table gather.**

- A token reads 16 random rows from the SSD table: 65,536 preads per 4,096-row chunk.
- Measured on ai01 (O_DIRECT 4 KiB random reads, `qwen4-speed-tools/randread`):

  | disk | 8 threads | 32 threads (`ple_threads` default) | 64 threads |
  |---|---:|---:|---:|
  | `/mnt/projects` (sdd, where the bake puts the table) | 34K IOPS | 63K | 77K |
  | root (sda) | 42K | 81K | 102K |

- 6,500 tok/s needs 104K row reads/s minus page-cache hits. Cold, the gather alone takes 1.04 s per chunk at 32
  threads.
- `pf_ple_rows` runs when the PLE layer (layer 1) is next. So the gather overlaps only layer 0 and is effectively on the
  critical path.
- Fix (lossless):
  - gather the next chunk's rows while the current chunk computes (the whole prompt's tokens are known up front);
  - de-duplicate the row ids within a chunk;
  - raise `ple_threads` to 64.
- With full overlap, 6,500 tok/s needs a ~26 % page-cache hit rate at 77K IOPS. The baseline measures the hit rate.

**Shapes.** The prefill MoE runs Qwen4's thin per-card shapes: gate|up N = 512 and K = 2048; down K = 256. That is
128 rows per expert on average in a 4,096-row chunk. QFN's flags (`--prefill-moe w4a8 --prefill-dense w8a8-row
--prefill-gemm onednn`) carry over; their bodies have to be timed at these shapes.

### Fast-path audit: do QFN's tuned kernels run at Qwen4's shapes?

From the code (the measurements will confirm):

| op | QFN path | Qwen4 at TP2 | to check on the GPU |
|---|---|---|---|
| HC mix / combine + norm | `hc_fused` register norm at 2560 | its own 2048 instance (`norm_reg<.., 256>`, 9f7e183); `hc_fast_supported` holds (2048 % 512, rank 256 % 16) | — |
| HC owner-sum mixer (`hc_sum_combine_norm`) | 2560 only | not taken; it is a four-card path, and QFN TP2 does not take it either | none (TP4 only) |
| QSA decode attention | G = 12; int8 K by `kLines` for G < 12 | G = 8, one 8-row DPAS instance, in the `kLines` K path | time per layer against G = 12 |
| k4v4 scores | — | int4 codes widened to fp32 -> bf16, then bf16 DPAS, with a group scale per 16-dim partial: **not native int DPAS** | the candidate below |
| indexer score / select | as QFN | the same constants (4 + 1 heads x 128, ratio 4, budget 2048) | time at 64K / 256K |
| MoE decode | w4a16 rows, inter 320 per card | inter 256 per card (2 groups of 128); every shape check throws rather than falling back | union per step, µs per expert |
| GDN cores | 24 v heads per card | 16 v heads per card | one wave on 20 Xe cores (16 < 20) |
| prefill MoE / dense | w4a8 blocks, w8a8-row, oneDNN from 1,024 rows | the same flags | oneDNN verbose: `jit:gemm` s8 x s4 at these shapes |
| step graphs | per QSA bound bucket, recorded ahead | the same | the warm-up log counts |
| drafter | DFlash 2 trees 7, tree-seqs 2 | MTP self (depth 3) now; DFlash 2 for Qwen4 not downloaded | acceptance by category |

**Native int DPAS for k4v4.** It is a candidate, lossy in q, and it needs the KV gate.

- q is quantised to int8 per 32-dim group; the K codes stay s4 (or are sign-extended to s8).
- One s8 DPAS call covers K depth 32, which is exactly one scale group. So each call's int32 result is one group's
  exact partial, and the fp32 group scales apply after it.
- The sums are exact integers before the scales; the only new rounding is q's int8.
- Decode attention reads at most 2,051 tokens per query, so this pays only in multi-row verify steps (8-16 rows x 8
  heads = 64-128 q rows per kv head) and in prefill.

### How each op is measured (Qwen4 step against a QFN step)

- **`XEN_DEC_PROFILE=1`:** in-graph stamps per part (embed / HC / PLE / QSA / GDN / MoE / head), the MoE split
  (router / route / gate_up / down / combine) and the QSA stages. It prints ms per step per card every 512 replayed
  steps and counts launches per part.
- **Kernel identity per op:** one eager step (`--graphs 0`) under the UR tracing layer
  (`UR_ENABLE_LAYERS=UR_LAYER_TRACING`). It maps `urKernelCreate` names to launches. The kernel names carry their
  template arguments (`HcNormReg<true,256>`, `MoeGateUpK<...>`, the QSA `attn<KV,G,...>`), so a generic or fallback
  instance shows by name. The same step is run on the QFN Coder checkpoint for the side-by-side.
- **Prefill:** `XEN_PF_PROFILE=1` gives the phases per chunk. `XEN_PF_LOG` and the row reader's slow-gather log give
  the PLE gather.

## Measurement plan (once the `feat/qwen4-int4` server gate passes)

All GPU work runs through `gpu-window.sh`, with windows of 30 min or less, and on `:8110`.

1. **Baseline**, QFN's flags + `--mtp self`, at int8-v4h and k4v4:
   - KV pool size and VRAM free after warm-up;
   - prefill of a cold 8K / 32K / 128K prompt;
   - decode per request at 1 and 4 concurrent, with and without the drafter, at 8K / 64K / 256K context;
   - tokens per step, by bench category.
2. **Fast-path audit:** the per-op kernel names and the profile, next to a QFN step.
3. **Gates:** the k4v4 KV gate, then the pool at 2,097,152.
4. **Optimisation, in order of expected gain**, each change A/B'd on its own with the gates green:
   - the PLE gather ahead;
   - `--draft-vocab` / MTP depth / DFlash 2 (if the download is approved);
   - lossless step fixes from the profile;
   - then the gated lossy levers.

## The DFlash 2 drafter for Qwen4

`RadixArk/Qwen4-35B-A3B-Dflash2` (revision `cb9d9b2`, 790 MB, on `/mnt/wdblue/models/qwen4-35b-a3b-dflash2`):

- **Shape:** 5 GQA layers, hidden 2048, 16 / 2 heads, block 8, a 2,048-token window. Its features come from target
  layers 19 / 23 / 27 / 31 / 35.
- **Its card's acceptance lengths** (tokens per verify step, greedy): GSM8K 5.80, MATH-500 5.39, HumanEval 4.93, MBPP
  4.82, MT-Bench 3.01; pooled 4.66 (T = 1: 4.35). SPEED-Bench coding at T = 1 gives 3.91.
- **What that means for 450 tok/s.** Against the floor table above, 450 tok/s single needs the 8-row step at about
  10.3 ms on the pooled mix (4.66 / 450). MT-Bench-like chat would need 6.7 ms, so it will not get there; code and math
  sit on the edge.

Two things in its config that the loader refused before 57d5ebd:

- `is_causal: true`. SGLang runs these sliding layers as DECODER attention, so block rows attend causally. Its grouped
  convolution is causal in both modes.
- `num_target_layers: null`.

The fix hands `is_causal` to `df_attn`, the causal block DSpine already runs, and takes a null layer count from the
target.

## Prep done before the GPU phase

- **21bcbbf: the PLE gather ahead** (`StepModel::prefill_ahead`). Each call reads only distinct rows, with 64 readers.
  - Host test, `xenithium-test-ple-host` on the Qwen4 FP8 table: a 9,600-id read of a text with a repeated phrase reads
    5,704 distinct rows. The bytes equal the plain gather.
  - Read-ahead prefix take, miss and stale-drop cases: all pass.
  - The test's 3 Flash-Next golden-hash checks fail on a Qwen4 table, as expected. Its QFN int8-row run overflows the
    test's head_dim-sized buffer; that bug is in the existing test, not in this change.
- **57d5ebd: DFlash 2** with a causal block and a null `num_target_layers`.
- **Tools** in `~/agent-work/qwen4-speed-tools`:
  - `randread` (disk IOPS);
  - `q4bench.py` (prefill TTFT, decode per request by category / context / concurrency);
  - `urtrace_agg.py` (kernel names per launch from a `SYCL_UR_TRACE=2` log);
  - `launch-q4.sh` (the plan's flags; `KV`, `DRAFTER=mtp|dflash|none` and the other overrides).

## Results

### 2026-12-04 baseline (int4 RTN checkpoint, this branch at 889a7cb; prefill rows path under repair elsewhere)

**Context: the prefill bug.** The int4 chain (`~/agent-work/qwen4-int4/chain-20261204-054801`) found that the prefill
rows path scores prompts badly: ppl 14,466 against decode rows 6.4.

- The state after a prefill continues correctly: the handoff gate passes.
- Short chat prompts decode coherent text.
- Long prompts, reasoning and tool calls fail.

So the decode numbers below use prompts under ~60 tokens, and prefill speed waits for the fix.

**Capacity** (window `gw-w1`, `launch-q4.sh`, k4v4, 8 slots x 262,144, `--reserve 2`, vision on). **2M target met at
load:**

- KV pool 2,097,152 tokens: 7.56 GiB per card with the MTP layer, 6.88 without it.
- Hot experts 10,240 of 10,240 on both cards.
- VRAM free per card at the end of the load: MTP 1.15 GiB, DFlash 2 2.57 GiB, no drafter 4.29 GiB. That counts all
  bound-bucket graphs up to 262K tokens: 227 graphs (2.05 GiB) with MTP, 93 with DFlash. The 27B measured ~0.8 GiB of
  runtime growth past warm-up, so the MTP setup keeps ~0.35 GiB.
- The pool has not yet been filled (that needs prefill).

**Decode per request** (server, `q4bench.py decode`, greedy, thinking off, 512 tokens; tok/s with tokens per step in
parentheses):

| category | raw | MTP self (depth 3) | DFlash 2 (tree 7, seqs 2) |
|---|---:|---:|---:|
| code | 133.9 | 173.2 (2.57) | 179.5 (2.44) |
| prose | 132.2 | 131.2 (1.59) | 145.6 (1.63) |
| math | 134.8 | 180.3 (2.88) | 201.6 (4.06) |
| json | 138.1 | 252.1 (2.96) | 161.4 (3.08) |
| edit (repeat a line) | 141.0 | 290.3 (3.04) | 413.8 (5.55) |
| chat | 132.6 | 178.5 (2.10) | 204.7 (2.32) |
| 4 concurrent, per request (mean) | 93.9 | 104.7 | 91.5 |

**Step costs.**

- Raw step: GPU span 6.52 ms per card (`XEN_DEC_PROFILE`), host wall ~7.4 ms.
- MTP, from `probe mtp` on the decode path (correct context):
  - verify of 4 rows 9.2-9.4 ms, drafter 2.75 ms (pass 1 0.95 + two chain passes 0.87 each), step 12.0-12.2 ms;
  - acceptance per draft position: code 0.89 / 0.50 / 0.14, json 0.94 / 0.63 / 0.25, prose 0.61 / 0.20 / 0.04.
- The DFlash 2 acceptance is well below its card: code 2.44 here against HumanEval 4.93. The card measured with thinking
  on; it is under check (host-reference gate, feature shift).

**Raw step by part** (card 0, ms; the floor is bytes at 400 GB/s):

| part | ms | floor | note |
|---|---:|---:|---|
| hyper-connection mixers | 1.22 | 0.86 | 81 mixers, ~15 µs each |
| PLE block | 0.42-0.56 | ~0.05 | the host gather and upload are on the step's path |
| QSA attention | 0.72 | 0.41 | projections 0.27, prep 0.12, attention 0.12, o_proj + sum 0.18 |
| GDN | 1.86 | 1.43 | incl. the 63 MB state read + write |
| MoE | 1.77-1.93 | 0.81 | router 0.16, route 0.50, gate_up 0.63, down 0.35, combine + all-reduce 0.39-0.53 (int4 gate gate-probe split) |
| lm_head + pick | 0.52 | 0.64 | |
| span | 6.52 | 4.14 | |

**Kernel audit against QFN.** Eager trace (`SYCL_UR_TRACE=2`), one 64-token greedy request; `kagg.py` counts launches
by kernel name.

- Totals: Qwen4 1,313 launches per token over both cards, QFN Coder 1,652. That is 16.4 per layer per card against
  17.2.
- Every decode op takes the same fast kernel as QFN:

| op | Qwen4 kernel | QFN kernel |
|---|---|---|
| dense projections | `DenseM4<4, int4, 16 / 8 / 4 / 2>` | same family |
| HC norm | `HcNormReg<true, 256>` | `HcNormReg<true, 320>` |
| HC up-mix | `HcUpMix<4, int4, 2, 4>` | same |
| MoE | `MoeRouteK<4, 32, false>`, `MoeGateUpK<4, 8>`, `MoeDownK<4, 2, ..., 64>`, `MoeCombineK<4, sum>`, one `PairReduceK` per layer | same, with `MoeRouteK<..., true>` + `MoeCpuWaitK` |
| GDN | `GdnCoreK<4, ..., 4>` | same |
| QSA | `QsaPrepK<k4v4>`, `QsaAttnK<k4v4, 8 heads per KV head>`, `QsaMergeK` | `QsaPrepK<int8-v4>`, `QsaAttnK<int8-v4, 12>` |
| lm_head | `PickChunks` + `PickMerge` | same |

- The only route difference: Qwen4 holds all its experts hot, so it has no CPU-expert wait. QFN keeps a cold tail on
  the host.
- Nothing falls back.
- At 4 rows (an MTP verify, traced), every op takes its 4-row form: `DenseM4<4, i8, ..., 4>`, `MoeGateUpK<4, 8, false,
  4>`, `MoeDownK<..., 4, 64, ...>`, `GdnCoreK<4, false, 4, 4, ...>`, `PairReduceK<..., 128>`. The MTP passes run
  `MtpFrontNorm`, `MtpFrontAdd`, `DraftGumbel` and `mtp_lm_pick`.
- The dense trunk is int8 (`DenseKind::i8`) in decode. The only bf16 matrices are the MoE router (+ shared gate) and the
  QSA indexer projection, which the loader requires (moe.cpp, qsa.cpp), as on QFN.

**Drafters** (probes on the decode path; pre-race-fix build, so the prompt's first token can differ run to run):

- **MTP self, depth 3** (`probe mtp`, 384 tokens, chat prompts, thinking off):

| prompt | tokens per step | accepted per draft position | ms per step | vs plain |
|---|---:|---|---|---:|
| code | 2.51 | 0.89 / 0.50 / 0.14 | 12.2 (verify 9.4 + drafter 2.76) | x1.42 |
| prose | 1.85 | 0.61 / 0.20 / 0.04 | 11.9 | x1.11 |
| json | 2.80 | 0.94 / 0.63 / 0.25 | 12.0 | x1.67 |

  - The drafter pass costs: pass 1 over 4 rows 0.95 ms; each later pass 0.87 ms.
  - Lossless gate: PASS on every prompt.
- **DFlash 2, chain depth 7** (`probe dflash`, 5 prompts, 384 tokens each):
  - Host-reference gate (`--dflash-check`, causal block): PASS.
    - block hidden cos ≥ 0.99985;
    - drafts == the host walk;
    - context K / V cos 1.0.
  - Feature shift 0: 2.38 tokens per step. Acceptance by draft position 58 / 40 / 33 / 31 / 29 / 25 / 24 %.
  - Feature shift 1: 2.19 tokens per step.
  - Spec 168 tok/s against plain 129 (200 without the graph recording).
  - Lossless gate: FAIL on 2 of 5 prompts, at token 0. That is the prompt call (the prefill race, fixed by 3682156), so
    it is re-gated on the fixed build.
  - The card's AL is 4.66 pooled, but measured with thinking on, on GSM8K / MATH / HumanEval / MBPP / MT-Bench, with an
    NVFP4 target. Its MT-Bench row, 3.0, is the closest to these chat prompts.
  - The Flash-Next drafter on this engine beats its card (≈3.8 tokens per step with trees against a card AL of 2.94 on
    HumanEval). So the HC feature taps are validated on a sister model.

**Drafter A/Bs on the race-fixed build** (`gw-w6`; DFlash 2 at chain depth 7 on 5 prompts; MTP on code / prose):

| setting | tokens per step | spec tok/s | notes |
|---|---:|---:|---|
| DFlash 2, thinking off | 2.38 | 164 | |
| DFlash 2, thinking on | 2.35 | 162 | |
| DFlash 2, thinking on, `--dflash-cut 0` | 2.42 | 177 | |
| DFlash 2, thinking on, bf16 drafter matrices | 2.34 | 170 | |
| MTP, draft vocabulary all | 2.51 / 1.85 | | step 12.05 ms, drafter 2.74 ms |
| MTP, draft vocabulary 98,432 (the server's) | 2.51 / 1.84 | | step 10.78 ms, drafter 1.69 ms |
| MTP, draft vocabulary 32,768 | 2.34 / 1.76 | | step 10.10 ms, drafter 1.20 ms: a wash |

- DFlash 2's lossless gate still fails on 1-3 of 5 prompts, differently per run. MTP passes: its probe never calls
  `Model::prefill`, while the DFlash probe prefills the same slot twice (plain, then spec).
- That points at the prompt call (slot state between prefills), which the build agent is tracking.

**16 slots** (`gw-w7`; k4v4, pool 2,097,152, 262K context each, vision on, the server's 16-row steps). Prefill is one
cold prompt at a time; decode uses short chat prompts.

- Capacity holds: pool 6.88 GiB per card (7.56 with MTP).
- VRAM free after every bucket graph: none 4.00 GiB, DFlash 2 1.43, MTP 0.42.
- Prefill: 6,849 tokens 2,607 tok/s; 32,710 tokens 4,699 tok/s; 138,328 tokens 4,730 tok/s (with the QSA drain).
- Decode:

| drafter | 1 user | 4 users: per user / aggregate | 16 users: per user / aggregate |
|---|---:|---|---|
| none | 138.5 | 95.0 / ~362 | 46.8 / ~660 |
| MTP | 213 (code 215, json 253) | 123 / ~426 | 45.4 / ~632 |
| DFlash 2 | 206 (edit 382, math 252) | 113 / ~338 | 42.3 / ~548 |

- At 16 sequences a 16-row step has no room for drafts: tokens per step fall to 1.02-1.03. QFN's 4-card setup reaches
  3.0 tokens per step at 16 streams with 64-row steps. TP2 takes them with `--step-rows 64`, which costs 0.42 GiB of
  scratch per card and so fits beside DFlash 2, not beside MTP.

**The prompt call is not repeatable on short prompts** (`gw-w8`, race-fixed build):

- `probe model --rows pf` on the 5 chat prompts, twice in a row: ppl 962.27, then 984.98. `--rows 1` gives 1013.17.
- Every DFlash 2 lossless failure diverges at token 0, the prefill's own token, with graphs on and off.
- So acceptance is counted only on passing runs (`gw-w9`, thinking on, cut 0): 5 of 5 pass, 2.415 tokens per step,
  spec 176 vs plain 132.5 tok/s. Per draft position: 58.6 / 34.3 / 20.9 / 13.0 / 8.1 / 4.4 / 2.9 %.

**Prefill, per 4,096-row chunk** (`gw-w10`, `XEN_PF_PROFILE`, 8 slots, no drafter, chunk 4096, depth ≥ 8K; ms):

| stage | ms | inside |
|---|---:|---|
| HC mixers | 168-174 | every card runs all 81 mixers on every row at TP2: the owner lanes are 4-card only |
| QSA | 256-273 | attention 162 (125 at depth 0), score 13-22, select 20-21, o_proj + sum 15, prep 8 |
| GDN | 153-155 | projections 41.5, prep 16.3, scan pre 17.3, state 20.6, out + sum 45.2 |
| MoE | 203-207 | the per-segment W4A8 kernels: the block kernels took 160 or 320 columns per card only |
| PLE | 15-21 | the first chunk of a cold prompt: 767-990 (65K random table rows before layer 2) |
| head | 1.2 | |

The total is ~800 ms per chunk. 8,000 tok/s needs ≤ 512.

**Prefill A/B in tok/s** (27.7K / 132.7K tokens):

| run | 27.7K | 132.7K |
|---|---:|---:|
| drain, read-ahead on (profiled) | 3,676 | 4,386 |
| drain, read-ahead off | 3,803 | 3,685 |
| no drain (`XEN_QWEN4_PF_NODRAIN=1`; rows wrong, speed only) | 4,855 | 5,042 |

- The drain costs 20-28%.
- PLE read-ahead is worth +19% at 128K.

**64-row steps need four cards** ("steps above 32 rows need four cards"): TP2 takes 32 at most.

**Per-op step times against QFN** (in-graph stamps, `probe seqs`, `XEN_PROBE_SEQS_CTX=4096`, TP2, graphs on, the same
build; ms per step, max over the cards; Qwen4 / QFN Coder):

| shape | wall | HC mix | PLE | QSA | GDN | MoE | experts | route | combine | lm_head |
|---|---|---|---|---|---|---|---|---|---|---|
| 1x4 | 10.33 / 17.37 | 1.54 / 2.68 | 0.71 / 0.69 | 1.28 / 2.13 | 2.55 / 4.25 | 3.29 / 6.62 | 2.02 / 4.79 | 0.55 / 0.76 | 0.51 / 0.60 | 0.64 / 0.78 |
| 4x1 | 11.58 / 18.92 | 1.54 / 2.68 | 0.95 / 0.41 | 1.41 / 2.27 | 3.03 / 5.21 | 3.77 / 7.46 | 2.46 / 5.60 | 0.56 / 0.77 | 0.48 / 0.55 | 0.64 / 0.78 |
| 2x4 | 12.91 / 22.89 | 1.73 / 3.21 | 1.05 / 0.78 | 1.55 / 2.45 | 2.98 / 5.52 | 4.64 / 9.94 | 3.06 / 7.75 | 0.56 / 0.78 | 0.82 / 1.04 | 0.69 / 0.83 |
| 8x1 | 14.60 / 26.15 | 1.73 / 3.21 | 0.64 / 0.82 | 1.79 / 2.81 | 4.17 / 7.11 | 5.31 / 11.19 | 3.70 / 8.99 | 0.57 / 0.79 | 0.82 / 1.03 | 0.69 / 0.83 |
| 1x8 | 12.06 / - | 1.74 | 0.13 | 1.51 | 3.12 | 4.58 | 2.99 | 0.56 | 0.81 | 0.69 |

- QFN over Qwen4, against the geometry ratio:
  - HC x1.75 (geometry x1.88);
  - QSA x1.66, GDN x1.67;
  - experts x2.37 (geometry x2.34: per-expert bytes x1.56, top-10 vs 8 x1.25, layers x1.2);
  - route per layer 13.9 vs 15.9 µs.
- Verdict: no op costs Qwen4 more per byte than QFN.
- The ppl gate's 4-row medians (32.3 ms on one card, 53.5 at TP2) came from 3 steps of a 12-token file: first-use graph
  recording. Its own replay table reads 6.93 / 8.67 ms at 1 / 4 rows.
- The probe's first shape after the fork (1x1) reads high on both models (span > wall): left out.

- For the prefill phase, the 33-token prompt prefill took `MrGateUp8` + `PfPipeA8R`, where QFN takes
  `MrGateUp8Blk<20, 2>` + `PfDirectA8R` / `PfDirectA8RKs`. Check this once the rows path is repaired: it may be a shape
  pick (inter 256 vs 320) or a missed fast path.
  - **Answered:** the shape pick. The W4A8 block kernels took 160 or 320 columns per card, and Qwen4's 256 fell back to
    the segment kernels. 4bcca50 adds the 256-column forms (gate_up `<16, 1|2>`, down `<8, 4, 64>`). test-moe's
    qwen4-dims W4A8 cases pass with them: bit-identical reruns, the 8- and 32-row shapes match their split steps bit
    for bit, and they sit 1.2e-2 relative rms from W4A16 (the int8 bound is 2e-2).

### 2026-12-04 the build with one wait before the head (cb04461) and the W4A8 blocks at 256 (0dc57ee + 4bcca50)

The build agent's cb04461 replaces the drain after each QSA block with one host wait before the head (`pf_finish`).
So every prefill number in this section runs without the drain.

**DFlash 2 lossless re-gate** (window `gw-w12`, `probe dflash`, 5 prompts x 384 tokens, depth 7, greedy):

| prompts | gate | tokens per step | first / 2nd / 3rd position accepted | spec vs plain |
|---|---|---|---|---|
| thinking off | PASS every prompt | 2.394 | 55.2 / 33.2 / 21.2 % | 171 vs 131 tok/s |
| thinking on | PASS every prompt | 2.415 | 58.6 / 34.3 / 20.9 % | 173 vs 132 tok/s |

- Per prompt (thinking off): code 2.61, prose 1.60, math 4.26, json 2.64, chat 2.14 tokens per step.
- The drafter card's 4.664 greedy AL is pooled: GSM8K 5.80 (1,319 calls), MATH-500 5.39, HumanEval 4.93, MBPP 4.82,
  AIME 4.33, MT-Bench 3.01. The like-for-like check against it is the GSM8K / HumanEval-style set below.
- Taps: the feature is the 4-stream mean of the residual entering layer t + 1. That is how SGLang's DeepSeek-V4 mHC
  feeds its draft head (`mhc_stream_mean` of the attention input of the capture layers). The Qwen4 taps live in a
  fork (`radixark/sglang-day0-qwen4`) that is not public.

**KL of the prompt rows** (kl.tok, 12,288 tokens):

- rows 1: ppl 1.2680, greedy hits 11,591.
- rows pf: ppl 1.3040, greedy hits 11,577.
- Decode after prefill passes the gate.

**Prefill** (window `gw-w11`, 8 slots, k4v4, no drafter, tok/s by TTFT):

| build / flags | 27.7K | 132.7K |
|---|---|---|
| W4A8 blocks at 256 (default) | 4,532 | 5,200 |
| `--prefill-moe w4a16` | 4,181 | 5,205 |
| `--prefill-graphs 1` | 4,144 | 5,335 |
| segment kernels, NODRAIN (window 10, for reference) | 4,855 | 5,042 |

- The 27.7K column swings with the cold first chunk's PLE read: 56.5K distinct rows in 0.75-1.0 s.
- Read-ahead covers every later chunk (`XEN_PF_LOG`: 40 of 40 taken, 0 ms waited). So a smaller first chunk only
  moves the stall to chunk 1, and I dropped it.
- At 8,000 tok/s the table needs ~112K distinct rows/s. The root SSD gave ~102K IOPS at 64 threads, so past
  ~6.5K tok/s the PLE reads become the limit unless the table gets a faster home.
- The blocks give only +3% at 128K. Graphs are within noise.

**16 users at 32-row steps** (window `gw-w13`, 16 slots, `--step-rows 32 --unequal-segments 1`, the 2,097,152-token
pool; tok/s per request, aggregate including TTFT):

| drafter | 1 user | 4 users mean / aggregate | 16 users mean / min / aggregate | tokens per step at 16 |
|---|---|---|---|---|
| DFlash 2 | 132-193 by category (edit 443) | 117 / 351 | 48.1 / 39.0 / 606 | 1.72 |
| MTP | - | 112 / 329 | 53.8 / 44.8 / 690 | 1.90 |
| raw | - | - | 41.6 / 39.4 / 580 | - |

- At 16-row steps (window 7) the same runs were: DFlash 548 aggregate at 1.03 tokens per step, MTP 632, raw 660.
- The drafters only help at 16 users once the steps are 32 rows.
- VRAM free after the bound-bucket graphs: MTP 0.05 GiB (too tight to ship), DFlash 0.72, raw 4.0.
- The gain over raw at 16 users is x1.04-1.19: the 16-row verify step costs ~24 ms against 6.9 ms at 1 row.

## Windows 15-19: FP8 control, int8-v4h, bench quick (2026-12-04)

The user dropped k4v4 (quality against the FP8 reference). From here every serving number is int8-v4h (K int8 + a
scale per token, V int4 rotated per 32 dims). The earlier probe numbers (ppl / KL, `probe dflash`, `probe mtp`,
`probe seqs`) ran int8 KV (K and V int8): the probe's default; the server numbers (launch-q4.sh) ran k4v4.

**DFlash 2 acceptance is not a quantization artifact** (`probe dflash`, greedy, thinking on, 384 tokens a prompt):

| target | 17-prompt mix | GSM8K-style | HumanEval-style |
|---|---|---|---|
| int4 RTN (window 15) | 2.889 | 3.27 | 3.49 |
| FP8 control (window 18) | 2.999 | 3.30 | 3.39 |

- int4 at 1,536 tokens on the GSM8K-style set: 2.631 (the card's 5.80 is not a length effect either).
- The FP8 control's lossless check failed on 2 of 17 prompts at token 0 (the FP8-expert prefill path; handed on).

**int8-v4h capacity** (per card: 5,148 B a token with the MTP layer's KV, 4,680 B without; k4v4 3,872 / 3,520):

| setup | pool | experts hot | VRAM free before / after the bound-bucket graphs |
|---|---|---|---|
| 8 slots, MTP (window 19) | 1,572,864 | 10,240 of 10,240 | 3.25 / 1.40 GiB |
| 8 slots, DFlash 2 (window 19) | 1,966,080 | 10,240 of 10,240 | 1.82 / 0.94 GiB |

- The graphs past 64K took 1.47 GiB (MTP, 162 graphs) and 0.68 GiB (DFlash 2, 69). `--graphs-ahead-max` (default
  65,536) now leaves those buckets to first use.
- The PLE prefill scratch's emb and fp32 kv rows go in 1,024-row slices (`kPleRowsSub`): 0.13 GiB less a card at
  4,096-row chunks, the same bits (test-ple runs 300 rows in 128-row slices).
- The embedding is host-resident already (`Split::host`); the PLE table is read in place from the SSD.

**Bench quick** (window 19, `xenithium-bench run --suite quick`, T 0.7 / top-p 0.95 / top-k 20, thinking default,
seed 1, natural replies; 8 slots, int8-v4h; runs in `runs/bench/`):

| metric | TP2 MTP | TP2 DFlash 2 | TP1 MTP (one B60, 2 slots) | upstream B65 TP1 MTP |
|---|---|---|---|---|
| decode, benchmark mix | 208 | 214 | 156 | 171 |
| 4 streams, total | 413 | 401 | (2 slots) | 363 |
| 8 streams, total | 520 | 479 | (2 slots) | - |
| prefill at 32K | 5,659 | 5,923 | 3,814 | 3,729 |
| decode at 32K depth | 217 | 158 | 155 | 174 |
| tokens per step (server) | 2.29 | 2.29 | 2.31 | 1.98 |
| step (update gap), ms | 11.0-11.3 | 10.1-10.9 | 15.0-15.6 | - |

- DFlash 2 at T 0.7 keeps 2.29 tokens a step, as MTP does; greedy it keeps 2.9-3.0. Its lead is the step (10.5 vs
  11.1 ms), not acceptance.
- TP2 over our own TP1: decode x1.33, prefill x1.48 on two cards. The step goes 15.4 -> 11.1 ms, not to ~7.7: the HC
  mixers run on both cards (1.8 ms of a 13.8 ms 8-row step; 168 of ~750 ms a 4,096-row prefill chunk), two pair sums a
  layer, and the launches per layer do not halve.
- One B60 at TP1 roughly matches the B65 run (prefill 3,814 vs 3,729, decode 156 vs 171): the per-card gap is TP2's
  overhead.
