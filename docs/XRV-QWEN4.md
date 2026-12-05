# XRV for Qwen4: the group-8 QSA attention and its XMX prefill kernel

Qwen4-35B-A3B's QSA layers have 16 q / 2 kv heads (8 q heads per kv head, one kv head per card at TP2) and int8-v4h KV:
K int8 with an fp32 scale per token, V int4 rotated per 32-dim block (Hadamard-32) with a bf16 scale per 32 dims.

## What XRV covers

- `tools/xrv/qsa_pf_emu.cpp` (`xenithium-xrv-qsa-pf-emu`, host only): a float64 reference of the sparse attention over
  the dequantised cache, and CPU transcripts of four production kernels with their operand layouts and index arithmetic:
  - qsa.cpp `attn<i8v4, 8, TPW>` at the decode tiling (TPW 1) and the prefill's (TPW 8);
  - qsa_pf.cpp (XEN_QSA_PF_XMX=1);
  - qsa_pf2.cpp (XEN_QSA_PF_XMX=2, and =3: P V on u8 x s4 DPAS);
  - the tree-verify instances (`attn<..., TREE>` at the decode tiling: virtual positions, path rows by ancestor words);
  - merge_kv.
  - With no arguments it runs a synthetic suite at test_qsa's bound (int8-v4 / int8-v4h; gaussian, peaky, and q with
    a 64x outlier dim). `make` writes a fixture, `cpu` checks a fixture's golden and the CPU candidates, and
    `compare` checks a device output against the golden.
- Fixtures `tests/data/xrv/qsa-g8-i8v4h-{prefill,decode}-synthetic` (kernel id `qsa.attention.g8`):
  - prefill: 16 rows at positions 2040..2055, crossing the 512-block budget (every block, then the selection);
  - decode: 4 rows at 700;
  - tree (`qsa-g8-i8v4h-tree-synthetic`, `make-tree`): an 8-row draft tree (parents 0,1,1,0,4,5,4) at 2049, where
    the selection is active and always holds the block straddling the step's first position, so the path's row slots
    are read through the ancestor words. Its float64 reference walks the path itself (rows.hpp's tree words restated).
  - The golden is the float64 reference rounded the way production rounds it.
  - Tolerance: scaled error <= 1/64 (test_qsa's) and bf16 mismatches <= 0.5 % (XRV's K8V4 bound). The SIMD paths
    measure 0.04-0.22 % here.
- `tools/xrv/qsa_attention_g8_xpu.cpp` (`xenithium-xrv-qsa-attention-g8`): replays a fixture through
  `xrv::qsa_attention` (attn_kv + merge_kv, include/xenithium/kernels/attention/qsa_xrv_attn.hpp) on one card. Use
  `--tiles 1` for the decode tiling, or `--tiles 8` with XEN_QSA_PF_XMX for the prefill kernel. It writes output.u16le
  and prints device-event and host-wall timing.

      xenithium-xrv-qsa-pf-emu cpu tests/data/xrv/qsa-g8-i8v4h-prefill-synthetic
      XEN_QSA_PF_XMX=2 xenithium-xrv-qsa-attention-g8 --fixture tests/data/xrv/qsa-g8-i8v4h-prefill-synthetic --tiles 8 --output /tmp/o.u16le
      xenithium-xrv-qsa-pf-emu compare tests/data/xrv/qsa-g8-i8v4h-prefill-synthetic /tmp/o.u16le

## The speculation path

Each kernel has a host tool (make / cpu / compare; host only, `tools/xrv/xrv_host.hpp`), an XPU adapter and
synthetic fixtures in `tests/data/xrv`:

| Kernel id | Kernels | Fixtures | Golden | Bound |
|---|---|---|---|---|
| `qsa.attention.g8` (tree) | `attn_kv` / `merge_kv<true>` | `qsa-g8-i8v4h-tree-synthetic` | float64, path by ancestor words | 1/64 scaled, 0.5 % bits |
| `gdn.tree_core` | gdn_core8.cpp 8-row tree core, SLM save and `XEN_GDN_TREE_NOSAVE=1` (`xrv::gdn_core`) | `gdn-tree8-save{1,2}-synthetic` | float64 restatement of gdn.hpp per row, each tree row a chain over its ancestors | y 1/64 scaled, 2 % bits; S 1e-4 of the head rms; windows and the unchanged S exact |
| `dflash.attention.g8` | `df_attn`, causal | `dflash-attn-g8-causal-synthetic` | float64 | 1/64 scaled, 1 % bits |
| `dflash.topk` | `df_topk` (one card) | `dflash-topk-synthetic` | an independent sort | exact |
| `dflash.tree` | `df_tree` (budget 15, with / without a binding cut), `df_select` | `dflash-tree{,-cut}-synthetic` | the host walk (`df_tree_ref` / `df_select_ref` restated) | exact |
| `qsa.kv_move` | `qsa_kv_move` (2 layers) | `qsa-move-{offchain,page-cross,chain}-synthetic` | restated move (SHA-256 in the manifest), and the step's accept words | exact |

Details of each fixture:
- **GDN.** Two steps on records: an 8-row tree (accept 0), then a committing row that replays the accepted path from
  the tree step's log. Its fixture uses Qwen4's per-head shape (hidden 2048, 2 value heads per key head) with 2 / 4
  heads.
- **DFlash.** At the Qwen4 drafter's shape: 16 / 2 heads, block 8, window 2,048 wrapping a 2,080-token ring.
- **qsa_kv_move.** The off-chain path, a page-crossing path whose block-closing keys come from step row r0 8, and the
  leading chain (no move).
- **Bounds.** The fp32 restatements measure 0.0-0.07 % against the float64 goldens (`cpu`).

## Prefill MoE and the HC mixer: the baseline a rewrite has to beat

These two are device replays with generated data. They have no fixtures in git: 256 distinct experts are 192 MB per card.
- `xenithium-xrv-moe-rows`: `moe_rows` on one TP2 card in split mode, the way prefill calls it, at a 4,096-row chunk.
  - Weights: 256 distinct experts with int4 GPTQ-style weights, cut by `moe_split_tp`.
  - Routing: Zipf-style, with weights (rank + 1 + A)^-S.
  - Both paths: W4A16 and `prefill_moe_a8`, on the production block kernels or the segment kernels.
  - Output: per-kernel ms, achieved TOPS against the nominal peak (EUs x max clock x 256 bf16 / 512 int8 ops), and the
    unique experts' weight GB/s.
  - Check: a float64 reference of the card's expert sum on sampled rows. W4A16 is bounded; W4A8 is lossy by design, so
    its error is reported.
  - `--route` checks the decode `moe_route` record, with ties, NaN and signed zeros.
  - Top 8 of 256 over 4,096 rows is 32,768 assignments, an average of 128 rows per expert. The skew moves rows from
    the tail to the head: at S 1, A 20 the head reaches about 560 rows and about 60 experts get 10-60 (a host simulation, an estimate).
- `xenithium-xrv-hc-rows`: `hc_mixer_rows` at 4 x 2048, rank 256 + 4 injection rows.
  - Output: per-stage ms (combine + norm, down + silu, up + gate mix) and the GEMMs' TFLOPS against the bf16 peak.
  - Check: `hc_mix_ref` on sampled rows (residual, output, down output).

Not covered yet: k4v4 on the CPU, the KV split by tokens, PLE, the GDN chain cores, and fixtures captured from real
public text.

## The prefill MoE rewrite: the fused W4A8 kernel

Status: the code and its CPU proof are done; no device numbers yet. `xw2` measures the baseline and `xw3` the new
kernel with the same reporting.

### The kernel (`src/kernels/moe/moe_rows_t8.cpp`, `XEN_MOE_PF_FUSED=32|64|64w`)

One launch runs gate_up, SwiGLU, the int8 h and down for each tile, at 256 columns per card (TP2 of 512).
- **Bits:** the same as the W4A8 block pair (`gate_up8_blk` + `down8_blk`). Every (row, column) keeps that pair's int32
  chains, fp32 scale order and rounding points; only the tiling and the order of tiles change.
- **Grouping:**
  - `group()` already sorts the rows by expert into one contiguous list.
  - With the variable set, it lists tiles of 32 or 64 rows by expert, so an expert's tiles run together on its
    weights in L2.
  - `XEN_MOE_PF_LPT=1` lists them longest first instead: every full tile, then the partial tiles by rows, descending.
    The L2 model below shows why that is not the default.
  - Padding is only to the next 8 rows (one DPAS M), at most 7 rows per expert. That is 2.8 % of the rows at a
    4,096-row chunk, measured on the CPU.
- **Register tiles:** a work-group per tile, 16 threads, each owning one 16-column gate tile and one up tile.
  - 64 rows x 16 columns x 2 projections of fp32 accumulators is 128 of 256 GRF.
  - The int32 group sums are folded per 8-row block, so only one block's partial sums are live.
  - Each 1 KB s4 weight block a thread loads feeds 8 blocks x 4 calls = 32 DPAS per projection (block pair: 16).
- **Fusion:**
  - h never leaves the work-group: the bf16 SwiGLU, the segment amax across threads, and the int8 h are written into
    SLM as the down's A tiles.
  - down then reads them for 1 or 2 output tiles per pass. Its codes are reordered once per (tile, segment) and used for
    every 8-row block.
- **SLM:** 25 KB (32 rows) or 33 KB (64 rows) per work-group, against 2 x 8.4 KB for the block pair's gate_up.
- **Not done yet:** the prefetch of the next weight block is only the loads' scheduling. A register double buffer
  would not fit beside 64-row accumulators.

### The CPU proof (`xenithium-xrv-moe-fused-emu`, measured)

The emulator mirrors the kernel's indexing:
- the tile list;
- the SLM slots and layouts, filled with stale bytes before every tile;
- each thread's B operand addresses into the real packed blobs (`pack.cpp`, and `moe_split_tp`'s TP cut for each card);
- s8 x s4 DPAS on the s4 nibbles;
- `w4a8::to_s4`, the quantisers, and the down segments.

Each form's y, h, int8 h and h scales are checked against a plain loop over the unpacked GPTQ ints in the block pair's
operation order. Results:

| case | forms | y bits differing | h / hq / hs differing |
|---|---|---|---|
| 256 rows, Zipf S 1 A 20, both cards | 32, 64 | 0 / 4,194,304 each | 0 / 0 / 0 |
| 256 rows, Zipf S 2.5 A 3 (experts up to 251 rows: full 64-row tiles, 8-row blocks 1-8), both cards | 32, 64, 64w | 0 / 4,194,304 each | 0 / 0 / 0 |
| two planted index errors (a down piece's half; the staging block order) | all | 1,047,613 / 1,048,219 of 1,048,576 | caught |

- The in-expert list order is shuffled in every case, as the device's atomics shuffle it.
- Against float64 W4A8 (the same int8 x and h), the card's expert sum is within 1.63e-3 rel rms (bf16 y per expert).
- W4A8's own error against float64 W4A16 is 2.8e-2 rel rms on this synthetic data (Gaussian x, 0.2 % of values at 20x:
  the outliers widen the 128-k groups' int8 steps). Real-text KL decides.

### The s8 x s4 default

`--prefill-moe auto` serves W4A16 at TP2. W4A8 becomes the default only if its KL on `kl.tok` (int8-v4h, rows pf,
4,096-row chunks, against w20's rows-1 reference) is negligible next to W4A16's. `xw3` measures both, plus the fused
kernel, which must reproduce the block pair's ppl and KL exactly.

Proposed bar (to be agreed):
- KL mean within +0.002 of W4A16's;
- KL p99 within +10 %;
- top-1 agreement within -0.1 point.

### Where the time can go: floors per 4,096-row chunk (estimates)

- **Per MoE layer, one card, expert TP:**
  - 32,768 assignments make 68.7 G ops of gate_up and 34.4 G ops of down.
  - Nominal peaks (EUs x 2.4 GHz x 256 / 512 ops) are 98 TFLOPS bf16 and 197 TOPS int8.
  - That is 1.05 ms (W4A16) or 0.52 ms (W4A8) of DPAS at 100 %.
- **Memory traffic per layer (at 456 GB/s):**
  - the card's 192 MB of expert weights, at least once: 0.42 ms;
  - y: 128 MB written by down and read by combine, 0.28 ms each way;
  - the fp32 partial: 32 MB, 0.07 ms.
- **The y round trip is the largest movable cost.** Expert TP writes a bf16 y per assignment on both cards. A
  deterministic in-kernel combine needs the ascending-expert order per row, which a tile of one expert cannot give.

| option | per layer, floor | per chunk (40 layers), floor | what bounds it |
|---|---|---|---|
| W4A16 block kernels (served today) | 0.70 + 0.42 + 0.35 = 1.47 ms | 59 ms | gate_up DPAS; down's y writes; combine |
| W4A8 block pair (`--prefill-moe w4a8`, exists) | 0.35 + 0.42 + 0.35 = 1.12 ms | 45 ms | down's y writes; combine |
| fused W4A8, 32 or 64 rows | max(0.52, 0.70) + 0.35 = 1.05 ms | 42 ms | weights + y bytes; combine |
| fused W4A16 (bf16 tiles, same structure; not written) | max(1.05, 0.70) + 0.35 = 1.40 ms | 56 ms | DPAS |
| fused W4A8 + EP2 | max(0.52, 0.56) + 0.21 = 0.77 ms x 1.00-1.16 imbalance | 31-36 ms | DPAS ~ weights + half y |

The floors say what each option can still win. What it does win depends on how far today's kernels sit above their
floors.
- `xw2` measures that as achieved TOPS against peak, per kernel.
- `xw1` measures the MoE share of the 655 ms chunk (w20, XEN_PF_PROFILE).

What the new tiling changes, per DPAS (estimates):
- **gate_up:** the L2 bytes per DPAS halve (64 B -> 32 B for W4A8). Each tile restreams its expert's 768 KB, so the
  64-row tiles halve those restreams too: 1,148 -> 631 tiles at a 4,096-row chunk (Zipf), 0.88 -> 0.48 GB from L2.
- **The h round trip** (8 MB) and one launch go away.
- **Scheduling:** longest first changes the modelled makespan by under 3 %, but costs DRAM.
  - Tile cost model: max(10.2, 5.1 x 8-row blocks) us on 40 work-groups.
  - The work is DPAS-bound (0.54-0.55 ms per layer per card in that model).
  - In the L2 model below, a partial tile moved away from its expert's full tiles streams the expert's weights from
    DRAM again: 344 MB of weights per layer against 201 MB by expert.
  - So the default is by expert, and `xw3` times both (`64` and `64l`).

### The y round trip (CPU study, `xenithium-xrv-moe-combine-emu`)

Can the combine take the expert outputs straight from the fused kernel instead of the 128 MB of bf16 y written and read
back per layer?
- **The fp32 partial in SLM:** no. A row's 8 experts are in 8 different tiles (work-groups), and SLM is per work-group.
  No tile holds two of a row's terms.
- **Accumulating straight into the card partial:**
  - fp32 atomics follow the tile schedule, so the bits change from run to run. Measured: 285,271 of 524,288 sums
    differ between two orders. That breaks every bit-exact gate (cards, rows pf == decode, reruns).
  - int64 fixed-point atomics, value x 2^-40 rounded once per term, are associative, so every order gives the same
    bits. Measured: three orders, 0 sums differ.
    - Error against float64: 3.8e-8 rel rms, against today's combine's 5.7e-8.
    - The bits differ from today's combine (a numerics change).
    - The range is |sum| < 2^22 (largest in the test 4.8e3), so it needs an overflow flag.
- **DRAM bytes per layer per card** (L2 model: 18 MB LRU write-back, 64-B lines, 40 tiles in flight interleaved row by
  row, each tile streaming its expert's 768 KB first; 4,096-row Zipf chunk). These are estimates: atomic throughput
  is not modelled, and they only add to these figures.

| way | weights | partial (read + write) | y | total | at 456 GB/s |
|---|---|---|---|---|---|
| bf16 y, tiles by expert (block pair's and fused default order) | 201 MB | - | 302 MB | 503 MB | 1.10 ms |
| bf16 y, 64-row tiles longest first | 344 MB | - | 302 MB | 646 MB | 1.42 ms |
| fp32 atomics into the partial (+ its clear) | 344 MB | 404 MB | - | 781 MB | 1.71 ms |
| int64 atomics (+ clear + the pass to fp32) | 346 MB | 842 MB | - | 1,356 MB | 2.97 ms |
| fp32 atomics, 2,048-row passes | 525 MB | 342 MB | - | 902 MB | 1.98 ms |
| int64 atomics, 1,024-row passes | 887 MB | 604 MB | - | 1,659 MB | 3.64 ms |
| EP2, bf16 y | as today | - | 134 MB | | |

- **Why atomics lose:** rows land in random places of a 32 MB (fp32) or 64 MB (int64) partial, beyond the 18 MB L2.
  Every term then moves whole 64-B lines both ways, where the y path writes and reads each value once, in sequence.
- **Why smaller passes lose:** they fit the partial in L2 but stream the weights again per pass.
- **Verdict:** keep the y round trip. It is the cheapest deterministic path.
- **What can still move:**
  - the weight streams: by-expert order, now the fused default, at 201 MB against 192 MB;
  - y's bytes: EP2 halves them (134 MB per card);
  - combine fused into the next consumer: saves the fp32 partial's write and read, about 64 MB.

### The combine fused into its consumer (`XEN_MOE_PF_OWNSUM=1`)

- **Path today (two cards, split mode with sends):**
  1. moe_rows' combine writes the card's fp32 partial for every row and sends the peer's rows.
  2. `pair_split_finish` reads the owner's rows back, adds the peer's copy and the shared term, and writes bf16.
- **With the flag:**
  - moe_rows combines only the peer's rows (they must be sent).
  - The owner's sum kernel (`PairSumYK`, comm/wire.cpp) combines its own rows from y itself: the row's experts in
    ascending id, acc = y x w + acc from 0 (combine's chain), then + peer, then the shared term.
  - The partial's own rows are never written or read: 16 MB each way per card per layer at a 4,096-row chunk, about
    2.8 ms per chunk over 40 layers at 456 GB/s (estimate). It also saves one launch per layer.
- **Bits:** the same chain as before. CPU check (`xenithium-xrv-moe-combine-emu`, measured): 512 rows on two cards, owner
  halves, shuffled list: 0 of 1,048,576 outputs differ from combine -> partial -> sum.
- **The device proof** is `xw4`: `--lp-out` dumps of kl.tok with and without the flag must be byte-identical (W4A16 and
  W4A8).
- **Scope:** two cards with the producers' sends only (prefill.cpp `own_sum`). The lanes, TP4 and the bf16 wire keep
  today's path.

### EP2 for prefill (design, CPU estimates; `xenithium-xrv-moe-ep2-emu`)

- **What exists:**
  - `--moe-tp 0` is a static EP2: whole-expert blobs (`expert_card_layout(..., tp = false)`, the full layout: gate|up in
    the s4 order as [128-k group][64 tiles: 32 gate, 32 up][1 KB], down in the nibble order as [k / 128][128 tiles][1 KB]).
  - Prefill there runs the decode kernels on 4-row slices.
- **The fused kernel at 512 columns (written: `moe_rows_fused8` form `kMoeFusedEp`).** The TP kernel's body,
  templated on the column tiles (NT 16 / 32) and the down pieces per blob piece (SUB 2 / 4):
  - 32-row tiles; each of the 16 threads owns gate|up tiles j and j + 16 (the accumulators of 32 rows x 32 columns x 2
    are 128 GRF, as the TP kernel's 64-row form);
  - h in four 128-k segments (the amax over each segment's 8 tiles);
  - down's 32-k piece g at codes + (g / 4) x 128 KB + t x 1 KB + (g % 4) x 256 (the full layout's 1 KB blocks);
  - SLM 33,792 bytes.
- **The row exchange:** unchanged. Each card still produces an fp32 partial for every row (the sum over its experts),
  and `pair_split_finish` (with the fused own-row sum above) sums the two cards' partials. Same bytes as today.
- **Numerics:** each assignment's y becomes one bf16 of the whole down sum instead of two half-sums summed in fp32. That
  is a numerics change and needs KL. `xw4` measures `--moe-tp 0`'s KL as a proxy (the decode kernels' EP numerics).
- **Placement and balance per chunk:** per layer, card time = max(DPAS, DRAM). DPAS uses the tile model; DRAM is the
  used experts' weights + bf16 y written and read + the fp32 partial at 456 GB/s, summed over 40 layers (estimates). The
  routing is synthetic: Zipf S 1 A 20 per layer, with chunk drift sigma 0.7.

| placement | ms per chunk | assignments max / mean (mean, worst) | VRAM per card |
|---|---|---|---|
| expert TP, fused (today's layout) | 43.7 | - | - |
| EP2 static, by id | 32.7 | 1.060, 1.222 | an EP copy or EP decode |
| EP2 static, greedy by calibration counts | 32.5 | 1.045, 1.189 | as above |
| EP2 + the 16 hottest on both cards, greedy per chunk | 32.1 | 1.002, 1.006 | +0.98 GB |
| EP2 + the 32 hottest | 32.0 | 1.001, 1.004 | +1.97 GB |
| EP2 dynamic (every expert on both) | 32.0 | 1.000, 1.000 | +7.86 GB |

- **Drift sensitivity:**
  - At sigma 0 (stable routing): static-greedy 32.0 ms, worst imbalance 1.016.
  - At sigma 1.5: static-greedy 32.9 ms, worst 1.40; hot-32 31.9 ms, worst 1.15.
- **Why EP2 wins:** each card writes and reads back half of the y (134 instead of 268 MB per layer). The weights' bytes
  per card are the same. Imbalance matters less than in the DPAS-only model, because the DRAM side carries the
  weights, which do not depend on rows.
- **Estimated gain:** about 11 ms per 4,096-row chunk (43.7 -> 32.5) on the routed experts. Real routing (`xw4`'s route
  trace on PG-19) replaces the synthetic table.
- **Costs:**
  - VRAM: the decode keeps expert TP, so a prefill-only EP2 copy costs 7.7 GB per card unless decode moves to EP2 too
    (it exists, `--moe-tp 0`; its decode speed is not measured here);
  - the numerics change;
  - the 512-column kernel;
  - a per-layer owner map in `group()` (ids -> card) for the hot-R placement.
- **Verdict:** worth building after the fused TP kernel and the KL bar, and only if EP decode is not slower or the 7.7 GB
  can be spared. Static-greedy placement from route counts gets within 2 % of dynamic in this model; hot-16 replication
  gets within 0.3 %. (The VRAM column counts R / 2 replicas per card: the hot experts' primaries split over the cards.)

### EP2 prefill: the implementation (flags; GPU unverified)

Everything is off by default and sits behind `--moe-tp 0`:
- **`moe_rows` EP mode** (`MoeRowsScratch::ep_place`, the layer's [experts] placement: 0 / 1 = the card, 2 = both):
  - `group()` lists the card's assignments only; the other card's slots read -1, which the combine and the own-row sum
    skip.
  - A replicated expert goes to one card per call: rows descending (ties by id) onto the card with fewer assigned rows
    (ties: card 0), from the rows per expert. Both cards see the same counts, so they decide alike.
  - The blob table is [experts] by id; the fused kernel runs form `kMoeFusedEp`; split mode, two cards, W4A8 only.
- **Placement** (`EpPlace`, `ModelOptions::moe_ep_place`, probe `--moe-ep-place F`): per layer a permutation, so card c
  still holds ids [128 c, 128 c + 128) and decode's EP route and blob table work unchanged.
  - The loader packs checkpoint expert perm[id] as id; the router's rows are permuted the same way at load
    (`dense_permute_rows_bf16`).
  - Replicas sit after the card's hot blobs in its layer allocation and need every expert in VRAM.
  - `xenithium-xrv-moe-ep2-emu --trace F --place-out P --place-hot 16` writes the file from a route trace: the 16
    hottest replicated (primaries 8 per card), the rest static greedy by rows.
  - Ties between equal router logits now pick the lower new id.
- **The EP2 prefill** (`ModelOptions::prefill_moe_ep`, probe `--pf-moe-ep 1`, with `--moe-tp 0 --pf-moe-a8 1`): calls
  with the split sum (24+ rows) run `moe_rows` over whole experts (`Card::ep_tab` / `ep_place` per layer). Shorter
  calls run the decode slices as before.
- **Invariance:** a row's bits do not depend on the call under a static placement (0 / 1 only). With replicas, a
  replicated expert's card depends on the call's rows, so the order of the two partials' terms changes with the call.
- **CPU proof (measured, `xenithium-xrv-moe-fused-emu`, 128 rows, Zipf S 1 A 20):**
  - Both cards, static by id and static greedy + hot 16: y, h, hq and hs bit-identical to the plain loop in blk8's
    order over 512 columns.
  - Every assignment on exactly one card (513 / 511 with hot 16; 484 / 540 by id).
  - p0 + p1 against float64 W4A8: rel rms 1.60e-3 (TP2: 1.59e-3); against TP2's p0 + p1: 2.25e-3, the bf16 y of one
    whole sum instead of two halves.
  - A planted error (the TP cut's down pieces on the full layout) flips 460k of 1M y values.
- **GPU check:** `xw5`.


## The XMX prefill kernel's failure: root cause

test_qsa failed at group 8 on every 4-bit-V KV that reached the first XMX form. On the GPU the worst error was
4.0-5.4e-2 of max(|ref|, rms), with 64-71 % of o_proj inputs differing. The CPU transcript of that kernel reproduces it:

| Data | Worst | Differ |
|---|---|---|
| int8-v4h, 300 rows at 2000 | 4.56e-2 | 67.7 % |
| int8-v4, 300 rows at 2000 | 4.59e-2 | 67.7 % |
| 37 rows at 6 | 4.1e-2 | 62 % |

Swapping only q for fp32 q, with the same B operands and the same V int4 path, scales, rotation, online softmax and
partials, gives 0.05-0.24 %, the SIMD path's level. So the V path is correct.

**The cause is q's rounding to one int8 code per (head, 32-dim group).** It moves the scores by up to 2.9e-2 against
float64.

A 16-bit code, two int8 digits with a power-of-two scale, passes test_qsa's shapes (0.24-0.40 %). It still fails with a
64x q outlier dim: 19 % differ, scores off by 5e-3.

**The fix: q as a 24-bit code.** Q = rne(q 65536 / s), where s is the smallest power of two >= amax / 127. Q is split
into balanced base-256 digits, each in [-128, 127], and they run on chained s8 x s8 DPAS:

- the error is at most amax 2^-24;
- every element >= amax 2^-15 keeps bf16 q's bits;
- scores land within 6.6e-6 of float64, outlier case included;
- both XMX forms now match the SIMD 8-tile path on every emulated case.

Measured on the CPU, worst / differ against the decode path:

| Data | SIMD 8-tile | Form 1 (q24 per group) | Form 2 (q24 per head) |
|---|---|---|---|
| int8-v4h gauss 300 @ 2000 | 1.25e-2 / 0.21 % | 1.21e-2 / 0.23 % | 1.25e-2 / 0.21 % |
| int8-v4h peaky 96 @ 2000 | 6.3e-3 / 0.10 % | 4.4e-3 / 0.11 % | 6.0e-3 / 0.12 % |
| int8-v4h peaky 16 @ 9000 | 2.9e-3 / 0.09 % | 1.0e-3 / 0.09 % | 2.9e-3 / 0.09 % |
| int8-v4h 64x outlier 48 @ 2000 | 9.0e-3 / 0.22 % | 5.3e-3 / 0.22 % | 9.0e-3 / 0.22 % |
| int8-v4 gauss 300 @ 2000 | 1.10e-2 / 0.22 % | 1.10e-2 / 0.24 % | 1.10e-2 / 0.22 % |

The GPU still has to confirm these, along with the KL on kl.tok.

## Speed: where the time goes and the plan

Measured:
- prefill chunks of 4,096 rows take ~655 ms with the SIMD kernel (w20, int8-v4h, chunk 0) and 814.6 ms with the
  first XMX form;
- card 0's QSA attention stage is 162.56 ms per chunk at position 16384 (w14, k4v4 KV, 10 QSA layers), so 16.3 ms per
  layer;
- one layer is ~34 GMAC (4,096 rows x 8 heads x 2,051 tokens x 256 x 2), about 4 % of the B60's bf16 XMX peak.

The kernels are bound by the work around the DPAS (operand widening, shuffles, softmax, SLM) and by latency, not by
the XMX.

Why the first form lost:
- its four items each computed the whole tile's scores (4x the DPAS, K loads and softmax);
- it was built at 256 GRF (the XL list: half the threads per EU of the SIMD kernel's 128);
- each 16-token step waited on a dependent sel -> page -> K load chain with nothing in flight.

Estimates below use an instruction-count model per (row, 64 tokens) at the SIMD kernel's issue efficiency. They are
not measurements. ms is attention per 4,096-row chunk at full selection, against the SIMD path's measured ~163.

| Option | ALU per row-tile (est.) | ms / chunk (est.) | Exact? |
|---|---|---|---|
| SIMD (today) | ~16.4K | 163 (measured) | reference |
| Form 1 + q24 (XEN_QSA_PF_XMX=1) | ~17.6K at 256 GRF | 330-400 | yes (q24) |
| q.k on bf16 / fp16 DPAS, K widened in registers | ~11.8K | ~115 | yes (as SIMD) |
| Form 2 (XEN_QSA_PF_XMX=2, built) | ~10.1K | 90-130 | yes (q24) |
| Form 2 + packed int4 -> bf16 unpack, offset folded into the accumulator | ~6.8K | ~70 | needs an emulator proof (offset cancellation ~1e-5) |
| Form 2 + P V on s8 x s4 DPAS (V nibbles transposed per 4-token block) | ~4.9K | ~50 | needs an emulator proof (P as a 16-bit code per 32 tokens) |
| Row batching (rows that share tokens reuse the V operand) | V cost / R | 35-45 at R = 2-4 | exact; only where rows share tokens (every row below 2,048 blocks; selections overlap by an unmeasured amount) |
| One s8 code with per-row / per-tile scales | - | - | rejected: measured 62-68 % differ (per group), 19 % (16-bit, outlier) |

Form 2 is implemented, in `qsa_pf2.cpp` at 128 GRF:
- the four items split the tile's scores by tokens (16 each) through SLM;
- q is one 24-bit code per head, quantised once per work-group into SLM, so the 8 dim groups' DPAS chain in int32
  (hi.k << 8 + mid.k; lo.k on its own) with one convert and one multiply per 16 tokens;
- the softmax is split by heads (two per item);
- the next step's slots and K scales are found a step ahead and its K / V rows prefetched to L1.

Remaining in form 2, about 85 % of its instructions per the model: the V int4 -> bf16 unpack and the VNNI shuffle,
the same as the SIMD kernel's. That is the next lever, as the two P V rows above.

Form 3 (XEN_QSA_PF_XMX=3, built) takes the integer P V row and skips the packed-unpack row: no widening at all.
- V's int4 codes go to the DPAS as stored. An 8 x 8 nibble transpose (three delta swaps on 32-lane dwords) gives 8
  tokens of one dim per dword, the s4 operand.
- P' = P x the token's V scale is a 24-bit unsigned code per (head, 32-dim group, 32 tokens) against a power-of-two
  S (floored at 2^-100). Its three bytes run on u8 x s4 DPAS: hi and mid chain in int32 (< 2^25), lo apart.
- A 16-bit P code measured 1.2-3.8 % of outputs off the decode path's bf16 (CPU). 24 bits measure 0.05-0.22 %, as
  close to float64 as form 2 or closer, and 0.024-0.031 % against the fixtures' goldens.
- Estimate (not measured): ~50 ms of attention per 4,096-row chunk.
- Risk: the u8 x s4 operand layout. B dword (k / 8) 16 + n holds 8 consecutive k, as qsa_pf.cpp's k4v4 scores assume.
  That layout has only indirect GPU evidence; test_qsa and the replays at =3 settle it.

### Forms 2 and 3: register pressure and schedule (the disassembly, measured)

`ocloc disasm` of the AOT device images (bmg, both forms at 128 GRF, before the switches below):
- both kernels use 640 B of scratch per thread; 167 scratch messages each (7 stores, 160 fills), all inside the step
  loop's scores phase (A);
- phase A is ~1,570 instructions per 16-token step, ~1,080 of them movs, for 24 DPAS; phase C is ~920 (pf2: 648 movs,
  no DPAS; pf3: 475 movs, 12 DPAS, the nibble transpose's shifts / bfn / sel);
- the source: A loads each token's 32-dword half row (16 x 128 B, 32 GRF) and builds every B operand by a strided copy
  per dword row (16 movs per row, 8 rows per dim group). The half rows, the three accumulators (24 GRF), the output
  (32 GRF) and the q operands do not fit 128 GRF, so the half rows spill.

Two switches (A / B, read per call; both keep the bits):
- XEN_QSA_PF_KG=1: the B operand per dim group by one LSC gather (16 lanes = the item's tokens, 8 dwords each). The
  load's element-major order is the operand's [dword row][token]: no half rows, no copy, 8 GRF per group.
- XEN_QSA_PF_PREF=0 / 1 / 2: none, K and V to L1 (the default), K to L1 and V to L2 only (V is read once per step, so
  L1 may be better spent on K).

`xb9` builds them and prints each instance's GRF, scratch and step-loop counts from its disassembly. `xw6` runs
test_qsa at KG=1 and the replays per form x (KG, PREF), each byte-compared with the default's output. Gain: not
measured (estimate: phase A's movs fall from ~1,080 to ~100 per step; the time depends on the gather's latency).

What the GPU has to show (the window scripts):
- test_qsa at XEN_QSA_PF_XMX=0 / 1 / 2 / 3;
- XRV replays of both fixtures and two 2,048-row timing fixtures, at full selection and at chunk 0, each per form;
- KL on kl.tok against rows 1, per form;
- card 0's attention ms by stage on 32K tokens of public text, per form.
