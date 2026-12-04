#!/usr/bin/env python3
"""Gate H2 reference: transformers' Qwen4 forward on the REAL checkpoint, streamed one decoder layer at a time.

The 25 GB host cannot hold the model (60 GB FP8, 41 GB n-gram table), so each layer is built on its own from
transformers main's modules, its weights read tensor by tensor (FP8 experts dequantised to bf16: code x block scale,
the dequantise-on-load form), run on the hidden states of all prompt tokens, dumped and freed. The n-gram table is
never loaded: its embedding gathers the 16 rows per token from the FP8 shards (bf16(code) x bf16(scale) in bf16).
The MTP layer is not run (transformers does not define it).

Dumps (golden_real.safetensors, the same names as scripts/qwen4-golden.py, prompt "real"): ids, L{l}.in, .ple,
.ngram_ids, .attn_mix, .attn_inj, .attn_out, .sel, .mid, .mlp_mix, .mlp_inj, .router_logits, .route_ids, .route_w,
.mlp_out, .out; final_mix, logits; greedy (the argmax ids).

Usage: qwen4-real-golden.py CKPT_DIR OUT.safetensors ID [ID ...]

QWEN4_FP32=1: the same forward in fp32 throughout (FP8 experts as code x scale in fp32, bf16 weights widened), the
reference qwen4-ref measures both the engine's host forward and the bf16 run against (gate H2; as golden_fp32 for H1).
"""
import json
import os
import sys

import torch

FP32 = os.environ.get("QWEN4_FP32") == "1"
DT = torch.float32 if FP32 else torch.bfloat16
from safetensors import safe_open
from safetensors.torch import save_file

from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as qm
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

P = "model.language_model."


class Ck:
    def __init__(self, d):
        self.d = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.h = {}

    def f(self, name):
        fn = self.map[name]
        if fn not in self.h:
            self.h[fn] = safe_open(os.path.join(self.d, fn), framework="pt")
        return self.h[fn]

    def get(self, name):
        return self.f(name).get_tensor(name)

    def has(self, name):
        return name in self.map

    def row(self, name, r):
        return self.f(name).get_slice(name)[r:r + 1]


def dequant_fp8(w, s, B=128):
    """value = code x scale[row / B][col / B] (fp32), as the run's dtype."""
    out = w.to(torch.float32)
    rs = s.repeat_interleave(B, 0)[: out.shape[0]].repeat_interleave(B, 1)[:, : out.shape[1]]
    return (out * rs).to(DT)


class TableEmbedding(torch.nn.Module):
    """ngram_embedding replacement: rows gathered from the FP8 shards."""

    def __init__(self, ck, prefix, parts, rows_per_shard):
        super().__init__()
        self.ck, self.prefix, self.parts, self.rps = ck, prefix, parts, rows_per_shard
        self.scale = ck.get(prefix + "weight_scale").to(DT)
        self.weight = torch.empty(0)

    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        rows = []
        for r in flat:
            s, o = divmod(r, self.rps)
            code = self.ck.row(f"{self.prefix}shard_{s}.weight", o)
            rows.append(code.to(DT) * self.scale)
        return torch.cat(rows, 0).reshape(*ids.shape, -1)


def load_module(mod, ck, prefix, cfg, skip=()):
    """Every parameter / buffer of mod from the checkpoint (fused experts from the per-expert FP8 tensors)."""
    for name, p in list(mod.named_parameters()):
        if any(name.startswith(s) for s in skip):
            continue
        full = prefix + name
        if name.endswith("experts.gate_up_proj") or name.endswith("experts.down_proj"):
            base = full[: -len("gate_up_proj")] if name.endswith("gate_up_proj") else full[: -len("down_proj")]
            E = cfg.num_experts
            t = torch.empty(tuple(p.shape), dtype=DT)  # filled in place (fp32 experts are 3.2 GB a layer)
            for e in range(E):
                if name.endswith("gate_up_proj"):
                    g = dequant_fp8(ck.get(f"{base}{e}.gate_proj.weight"), ck.get(f"{base}{e}.gate_proj.weight_scale_inv"))
                    t[e, : g.shape[0]] = g
                    t[e, g.shape[0]:] = dequant_fp8(ck.get(f"{base}{e}.up_proj.weight"), ck.get(f"{base}{e}.up_proj.weight_scale_inv"))
                else:
                    t[e] = dequant_fp8(ck.get(f"{base}{e}.down_proj.weight"), ck.get(f"{base}{e}.down_proj.weight_scale_inv"))
        else:
            key = full if ck.has(full) else full  # names match the checkpoint
            t = ck.get(key)
        assert tuple(t.shape) == tuple(p.shape), (full, t.shape, p.shape)
        with torch.no_grad():
            if FP32:
                p.data = t.to(torch.float32)
            else:
                p.data = t.to(torch.bfloat16) if t.dtype != torch.bfloat16 and p.dtype == torch.bfloat16 else t
    for name, b in list(mod.named_buffers()):
        full = prefix + name
        if ck.has(full):
            t = ck.get(full)
            assert torch.equal(t.to(b.dtype), b), ("derived buffer differs from the checkpoint", full)


def main():
    ckdir, out = sys.argv[1], sys.argv[2]
    ids = [int(x) for x in sys.argv[3:]]
    cfgj = json.load(open(os.path.join(ckdir, "config.json")))
    tc = dict(cfgj["text_config"])
    for k in ("model_type", "dtype"):
        tc.pop(k, None)
    cfg = Qwen4MoeTextConfig(**tc)
    cfg._attn_implementation = "eager"
    ck = Ck(ckdir)
    torch.set_grad_enabled(False)
    T = len(ids)
    x = torch.tensor([ids])
    emb = ck.get(P + "embed_tokens.weight")
    h = emb[x].to(DT)
    del emb
    rot = qm.Qwen4MoeTextRotaryEmbedding(cfg)
    pos = torch.arange(T).view(1, 1, -1).expand(3, 1, -1)
    pe = rot(h, pos)
    mask = create_compression_mask(config=cfg, inputs_embeds=h, attention_mask=None, cache=None)
    hs = h.repeat(1, 1, cfg.hc_count)
    rec = {"ids": x}

    def put(k, v):
        rec[k] = v.detach().clone()

    for l in range(cfg.num_hidden_layers):
        torch.set_default_dtype(DT)
        with torch.device("meta"):
            layer = qm.Qwen4MoeTextDecoderLayer(cfg, l)
        torch.set_default_dtype(torch.float32)
        if layer.ple is not None:  # never materialise the 160 M-row table
            layer.ple.ple_embedding.ngram_embedding = torch.nn.Identity()
        layer = layer.to_empty(device="cpu")
        skip = ()
        if layer.ple is not None:
            skip = ("ple.ple_embedding.ngram_embedding",)
            pre = f"{P}layers.{l}.ple.ple_embedding.ngram_embedding."
            rps = ck.f(pre + "shard_0.weight").get_slice(pre + "shard_0.weight").get_shape()[0]
            # the derived buffers (multipliers / sizes / offsets) were built on meta: rebuild them on the CPU (load_module
            # then checks them against the checkpoint's)
            hv, ho = [], []
            tot = 0
            for hh in range(layer.ple.ple_embedding.ngram_heads):
                sz = qm._find_nth_prime_after(cfg.ngram_vocab_size_base - 1, hh + 1)
                hv.append(sz)
                ho.append(tot)
                tot += sz
            emb_mod = layer.ple.ple_embedding
            emb_mod.layer_multipliers = qm._build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, 0, cfg.seed)
            emb_mod.ngram_heads_vocab_sizes = torch.tensor(hv, dtype=torch.long)
            emb_mod.ngram_heads_offsets = torch.tensor(ho, dtype=torch.long)
            emb_mod.ngram_embedding = TableEmbedding(ck, pre, cfg.split_ngram_parts, rps)
            layer.ple.register_forward_hook(lambda m, a, o, l=l: put(f"L{l}.ple", o))
            emb_mod.ngram_embedding.register_forward_pre_hook(lambda m, a, l=l: put(f"L{l}.ngram_ids", a[0]))
        load_module(layer, ck, f"{P}layers.{l}.", cfg, skip)
        put(f"L{l}.in", hs)

        def hc_hook(prefix, l):
            def f(m, a, o):
                put(f"L{l}.{prefix}_mix", o[0])
                put(f"L{l}.{prefix}_inj", o[2])
            return f

        layer.attn_hyper_connection.register_forward_hook(hc_hook("attn", l))
        layer.mlp_hyper_connection.register_forward_hook(hc_hook("mlp", l))
        blk = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        blk.register_forward_hook(lambda m, a, o, l=l: put(f"L{l}.attn_out", o[0] if isinstance(o, tuple) else o))
        if layer.layer_type != "linear_attention":
            layer.self_attn.indexer.register_forward_hook(lambda m, a, o, l=l: put(f"L{l}.sel", o))
        layer.mlp_hyper_connection.register_forward_pre_hook(lambda m, a, l=l: put(f"L{l}.mid", a[0]))

        def gate_hook(m, a, o, l=l):
            put(f"L{l}.router_logits", o[0])
            put(f"L{l}.route_w", o[1])
            put(f"L{l}.route_ids", o[2])

        layer.mlp.gate.register_forward_hook(gate_hook)
        layer.mlp.register_forward_hook(lambda m, a, o, l=l: put(f"L{l}.mlp_out", o))
        hs = layer(hs, position_embeddings=pe, attention_mask=mask, conv_mask=None, cache=None, ple_input_ids=x)
        put(f"L{l}.out", hs)
        print(f"layer {l} rms {hs.float().pow(2).mean().sqrt().item():.4f}", flush=True)
        del layer
    mix = qm.Qwen4MoeTextGatedResidual(cfg, use_combine=False).to(DT)
    load_module(mix, ck, P + "hyper_connection_mixer.", cfg)
    fin = mix(hs)
    put("final_mix", fin)
    lm = ck.get("lm_head.weight")
    logits = torch.cat([fin @ lm[i : i + 16384].T.to(DT) for i in range(0, lm.shape[0], 16384)], -1)  # no 4 GB fp32 copy
    put("logits", logits)
    rec["greedy"] = logits[0].argmax(-1)
    print("greedy", rec["greedy"].tolist())
    save_file({f"real.{k}": (v[0] if v.dim() > 1 and v.shape[0] == 1 else v).contiguous() for k, v in rec.items()}, out)


if __name__ == "__main__":
    main()
