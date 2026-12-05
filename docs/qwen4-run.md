# Running Qwen4-35B-A3B at full speed (two B60)

This is the launch we serve Qwen4-35B-A3B with on our 2x Arc Pro B60 test box: the fastest settings we have measured.
The model, its gates and the other launch forms are in [qwen4-35b-a3b.md](qwen4-35b-a3b.md).

## What to download

- The target: [`Wrapzii/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound`](https://huggingface.co/Wrapzii/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound)
  (int4 experts, W4A16 AutoRound).
- The drafter: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (DFlash 2
  block drafter, 790 MB).

```
huggingface-cli download Wrapzii/Qwen4-35B-A3B-Abliterated-W4A16-AutoRound --local-dir ~/models/qwen4-35b-a3b-w4a16
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/qwen4-35b-a3b-dflash2
```

Optional: the n-gram (PLE) table is read in place, 16 random rows per token. If the model sits on a drive that is slow
at random reads, copy the safetensors files that hold the table to an SSD folder and pass it as `--ple-dir`
(otherwise leave the flag out).

## Build

```
scripts/build-host.sh xenithium-server
```

## Launch

```
source scripts/oneapi-env.sh

# prefill: the integer-XMX QSA prefill (form 3, 4,096-row batches, 256-GRF library, q codes from global memory),
# two-card owner lanes, PLE rows read ahead, row-block-major dense GEMM, bf16 GDN y stores
export XEN_QSA_PF_XMX=3 XEN_QSA_PF_BATCH=4096 XEN_QSA_PF_GRF=256 XEN_QSA_PF_QG=1
export XEN_PF_OWNER2=2 XEN_PF_PLE_AHEAD=1 XEN_PF_GEMM_RB=2 XEN_GDN_YQ16=1
# while others decode, a long prompt gets about a third of the loop
export XEN_PREFILL_SHARE=0.15

./build/xenithium-server --model ~/models/qwen4-35b-a3b-w4a16 --served-model-name qwen4-35b-a3b \
  --ple-dir ~/models/qwen4-ple \
  --host 0.0.0.0 --port 8000 --tp 2 \
  --slots 6 --context 1048576 --yarn-tiers off \
  --kv int8-v4h --kv-split heads --kv-pool-tokens 2097152 --reserve 2 \
  --kv-lend on --kv-lend-pressure lru --kv-lend-grace-s 3600 --kv-lend-park-s 3600 \
  --drafter 1 --drafter-model ~/models/qwen4-35b-a3b-dflash2 --drafter-tree 7 --drafter-tree-seqs 2 \
  --drafter-feat-tap 1 \
  --step-rows 0 --adaptive-depth 1 --unequal-segments 0 --lookup 4 \
  --graphs 1 --wire bf16 --decode-moe w4a16 --gdn-w4 int8 \
  --prefill-chunk 4096 --prefill-moe w4a8 --prefill-dense w8a8-row --prefill-wire auto --prefill-gemm onednn \
  --prefill-stall-ms 500 --prefill-graphs 0 --prefill-cold-stage 64 \
  --prefix-cache 1 --prefix-cache-gib 4 --prefix-mark-min 2048 --prefix-live 0 \
  --moe-cpu auto --sample-threads 8 --temperature 0.8 --chat-template auto --vision 1 \
  --reasoning-effort low --loop-window 2048
```

Drop `--ple-dir` if you did not copy the table. `XEN_REQ_LOG=1` and `XEN_TOOL_PARSE_LOG=1` add per-request and
tool-parse log lines; they do not change the output.

## What the important flags do

- `--drafter-feat-tap 1`: each DFlash 2 drafter feature is the capture layer's attention input (the hyper-connection
  mixer's learned mix of the streams) instead of the mean of the streams (0, the default). The output is the same;
  on agent / tool prompts acceptance went from 2.37 to 3.32 tokens per step, about +30 % decode.
- `XEN_QSA_PF_XMX=3` and the other `XEN_QSA_PF_*` / `XEN_PF_*` switches: the XMX prefill stack. On this setup it
  prefills ~8,600 tok/s at 32K and ~8,000 tok/s at 128K.
- `XEN_PREFILL_SHARE=0.15 --prefill-stall-ms 500`: while another request decodes, a new prompt prefills in fewer,
  larger calls with a smaller share of GPU time. On this setup a decoder keeps 85 % of its solo speed during another
  request's 55K-token prefill (71 % with 0.33 / 100), and that prompt's time to first token is unchanged (25.7 s vs 26.1 s).
- `--kv int8-v4h --kv-pool-tokens 2097152`: 8-bit K, rotated 4-bit V; six slots of 1M context share a 2M-token pool.
- `--drafter-tree 7 --drafter-tree-seqs 2`: 7-node draft trees in steps of up to two sequences, chains above.
- `--reasoning-effort low`: the default effort of a request that sends none (a request's own value wins).
- `--loop-window 2048`: a request whose last 2,048 tokens repeat themselves ends as a length finish.
- `--temperature 0.8`: the default for requests that send no temperature.

Every flag is described in [server-env.md](server-env.md) and in `xenithium-server --help`.
