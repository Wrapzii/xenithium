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

What the GPU has to show (the window scripts):
- test_qsa at XEN_QSA_PF_XMX=0 / 1 / 2 / 3;
- XRV replays of both fixtures and two 2,048-row timing fixtures, at full selection and at chunk 0, each per form;
- KL on kl.tok against rows 1, per form;
- card 0's attention ms by stage on 32K tokens of public text, per form.
