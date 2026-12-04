#!/usr/bin/env python3
"""Golden reference for the qwen38 arch's Qwen4 (qwen4_moe) support: a tiny synthetic Qwen4-35B-A3B.

Builds a small `qwen4_moe` model with transformers main (models/qwen4_moe, commit d10b4b4 or later) on the CPU in
bf16, with every weight random (seeded), writes it as a checkpoint in the published layout (config.json with
text_config, `model.language_model.*` names, fused BF16 experts as the BF16 repo, the n-gram table in
`shard_{i}` parts, an `mtp.*` layer), runs the prompts below and dumps each module's inputs and outputs:

  ids, embed, per layer l: L{l}.in (the multi-stream state), L{l}.ple (the PLE block's addition),
  L{l}.ngram_ids, L{l}.attn_mix (block input), L{l}.attn_inj (injection weights), L{l}.attn_out (GDN or QSA output),
  L{l}.sel (QSA selection, -1 padded), L{l}.mid (state after the attention combine), L{l}.mlp_mix, L{l}.mlp_inj,
  L{l}.router_logits, L{l}.route_ids, L{l}.route_w, L{l}.mlp_out, L{l}.out; final_mix, logits;
  MTP (one step, teacher-forced: position p takes the target's last state at p and token p + 1):
  mtp.x0, mtp.mix_in, mtp.out (pre-mixer state), mtp.final, mtp.logits.

The MTP layer follows vLLM's qwen4_exp/nvidia/mtp.py (transformers ignores mtp.*):
  e = fc_embedding(rms(embed(x[p+1]); pre_fc_norm_embedding)); Hn = rms(Xs_p; pre_fc_norm_hidden) over all S*H;
  X0[s] = fc_hidden(Hn[s]) + e; one full-attention decoder layer; its own final mixer; the target's lm_head.

Usage: qwen4-golden.py OUT_DIR   (writes OUT_DIR/model: the checkpoint, OUT_DIR/golden.safetensors, OUT_DIR/prompts.json)
"""
import copy
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as qm
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

VOCAB, EOS = 2048, 2000
TEXT = dict(
    vocab_size=VOCAB, hidden_size=256, num_hidden_layers=8, num_attention_heads=16, num_key_value_heads=2, head_dim=256,
    hidden_act="silu", max_position_embeddings=4096, rms_norm_eps=1e-6, tie_word_embeddings=False,
    rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25, mrope_interleaved=True,
                         mrope_section=[11, 11, 10]),
    partial_rotary_factor=0.25, attention_bias=False, linear_conv_kernel_dim=4, linear_key_head_dim=128,
    linear_value_head_dim=128, linear_num_key_heads=2, linear_num_value_heads=4, moe_intermediate_size=128,
    shared_expert_intermediate_size=128, num_experts_per_tok=4, num_experts=16, full_attention_interval=4,
    layer_types=["linear_attention" if (l + 1) % 4 else "full_attention" for l in range(8)],
    bos_token_id=EOS, eos_token_id=EOS, hc_count=4, hc_lowrank=32, ple_layer_ids=[2], ple_embed_dim=256,
    ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=1000,
    make_ngram_vocab_size_divisible_by=512, seed=1234, split_ngram_parts=4, indexer_n_heads=4, indexer_kv_heads=1,
    indexer_head_dim=128, indexer_budget=16, indexer_compress_ratio=4, output_gate_type="sigmoid",
    mamba_ssm_dtype="float32", mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False,
    mtp=dict(hybrid=True, layer_types=["full_attention"], num_hidden_layers=1, rope_theta=10000000,
             mtp_use_hidden_state_from_layer=None),
    model_type="qwen4_moe_text", dtype="bfloat16",
)


def randomize(module, gen):
    """Every parameter random at a scale that keeps activations O(1): Linear ~ N(0, 1 / in), norms (1 + w) ~ N(0, 0.1)."""
    for name, p in module.named_parameters():
        with torch.no_grad():
            if name.endswith("A_log"):
                p.copy_(torch.log(torch.empty(p.shape).uniform_(1, 16, generator=gen)))
            elif name.endswith("dt_bias"):
                p.copy_(torch.empty(p.shape).uniform_(-1, 1, generator=gen))
            elif "norm" in name.split(".")[-2] or name.endswith("norm.weight") or "layernorm" in name:
                if name.endswith("linear_attn.norm.weight"):  # plain w (RMSNormGated), around 1
                    p.copy_(1 + 0.1 * torch.randn(p.shape, generator=gen))
                else:
                    p.copy_(0.1 * torch.randn(p.shape, generator=gen))
            elif "ngram_embedding" in name:
                p.copy_(torch.randn(p.shape, generator=gen))
            elif "embed_tokens" in name:
                p.copy_(torch.randn(p.shape, generator=gen))
            elif "conv1d" in name:
                p.copy_(0.5 * torch.randn(p.shape, generator=gen))
            elif p.dim() == 3:  # fused experts [E, out, in]
                p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(p.shape[-1]))
            elif p.dim() == 2:
                p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(p.shape[-1]))
            else:
                p.copy_(0.1 * torch.randn(p.shape, generator=gen))


class Mtp(torch.nn.Module):
    """The checkpoint's mtp.* (vLLM semantics), built from transformers' modules."""

    def __init__(self, cfg):
        super().__init__()
        c = copy.deepcopy(cfg)
        c.num_hidden_layers, c.layer_types, c.ple_layer_ids = 1, ["full_attention"], []
        self.cfg = c
        H, S = c.hidden_size, c.hc_count
        self.fc_embedding = torch.nn.Linear(H, H, bias=False)
        self.fc_hidden = torch.nn.Linear(H, H, bias=False)
        self.pre_fc_norm_embedding = qm.Qwen4MoeTextRMSNorm(H, eps=c.rms_norm_eps)
        self.pre_fc_norm_hidden = qm.Qwen4MoeTextRMSNorm(S * H, eps=c.rms_norm_eps)  # one norm over all S * H
        self.layers = torch.nn.ModuleList([qm.Qwen4MoeTextDecoderLayer(c, 0)])
        self.hyper_connection_mixer = qm.Qwen4MoeTextGatedResidual(c, use_combine=False)
        self.rotary_emb = qm.Qwen4MoeTextRotaryEmbedding(c)


def capture(model):
    rec = {}
    hooks = []
    tm = model.model

    def put(k, v):
        rec[k] = v.detach().clone()

    for l, layer in enumerate(tm.layers):
        hooks.append(layer.register_forward_pre_hook(lambda m, a, kw, l=l: put(f"L{l}.in", kw.get("hidden_states", a[0] if a else None)), with_kwargs=True))
        hooks.append(layer.register_forward_hook(lambda m, a, o, l=l: put(f"L{l}.out", o)))
        if layer.ple is not None:
            hooks.append(layer.ple.register_forward_hook(lambda m, a, o, l=l: put(f"L{l}.ple", o)))
            hooks.append(layer.ple.ple_embedding.ngram_embedding.register_forward_pre_hook(lambda m, a, l=l: put(f"L{l}.ngram_ids", a[0])))

        def hc_hook(prefix, l):
            def f(m, a, o):
                put(f"L{l}.{prefix}_mix", o[0])
                put(f"L{l}.{prefix}_inj", o[2])
            return f

        hooks.append(layer.attn_hyper_connection.register_forward_hook(hc_hook("attn", l)))
        hooks.append(layer.mlp_hyper_connection.register_forward_hook(hc_hook("mlp", l)))
        blk = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        hooks.append(blk.register_forward_hook(lambda m, a, o, l=l: put(f"L{l}.attn_out", o[0] if isinstance(o, tuple) else o)))
        if layer.layer_type != "linear_attention":
            hooks.append(layer.self_attn.indexer.register_forward_hook(lambda m, a, o, l=l: put(f"L{l}.sel", o)))
        hooks.append(layer.mlp_hyper_connection.register_forward_pre_hook(lambda m, a, l=l: put(f"L{l}.mid", a[0])))

        def gate_hook(m, a, o, l=l):
            put(f"L{l}.router_logits", o[0])
            put(f"L{l}.route_w", o[1])
            put(f"L{l}.route_ids", o[2])

        hooks.append(layer.mlp.gate.register_forward_hook(gate_hook))
        hooks.append(layer.mlp.register_forward_hook(lambda m, a, o, l=l: put(f"L{l}.mlp_out", o)))
    hooks.append(tm.hyper_connection_mixer.register_forward_hook(lambda m, a, o: put("final_mix", o)))
    hooks.append(tm.embed_tokens.register_forward_hook(lambda m, a, o: put("embed", o)))
    return rec, hooks


def run_mtp(mtp, model, ids, last_state):
    """Teacher-forced MTP over positions 0..T-2 (one pass, causal, its own KV): position p takes the target's
    pre-final-mixer state at p and token p + 1; rope position p."""
    T = ids.shape[1] - 1
    c = mtp.cfg
    H, S = c.hidden_size, c.hc_count
    emb = model.model.embed_tokens(ids[:, 1:])
    e = mtp.fc_embedding(mtp.pre_fc_norm_embedding(emb))
    hn = mtp.pre_fc_norm_hidden(last_state[:, :T])
    x0 = (mtp.fc_hidden(hn.unflatten(-1, (S, H))) + e.unsqueeze(-2)).flatten(-2)
    pos = torch.arange(T).view(1, 1, -1).expand(3, 1, -1)
    pe = mtp.rotary_emb(x0, pos)
    mask = create_compression_mask(config=c, inputs_embeds=x0, attention_mask=None, cache=None)
    rec = {}
    layer = mtp.layers[0]
    h1 = layer.attn_hyper_connection.register_forward_hook(lambda m, a, o: rec.__setitem__("mix_in", o[0].detach().clone()))
    out = layer(x0, position_embeddings=pe, attention_mask=mask, conv_mask=None, cache=None, ple_input_ids=None)
    h1.remove()
    fin = mtp.hyper_connection_mixer(out)
    logits = model.lm_head(fin)
    return {"mtp.x0": x0, "mtp.mix_in": rec["mix_in"], "mtp.out": out, "mtp.final": fin, "mtp.logits": logits}


def prompts():
    g = torch.Generator().manual_seed(7)
    rnd = lambda n: torch.randint(0, EOS, (n,), generator=g).tolist()
    p = {}
    p["short"] = rnd(5)
    p["plain40"] = rnd(40)
    eos = rnd(64)
    eos[10] = EOS
    eos[30] = EOS
    eos[31] = EOS
    p["eos64"] = eos
    p["repeat64"] = (rnd(16) * 4)[:64]  # repeated n-grams: the same table rows, selection with near ties
    return p


def save_checkpoint(model, mtp, cfg_dict, out):
    os.makedirs(out, exist_ok=True)
    sd = {}
    for k, v in model.state_dict().items():
        if k.startswith("lm_head."):
            name = k
        elif k.startswith("model."):
            name = "model.language_model." + k[len("model."):]
        else:
            raise RuntimeError(k)
        if name.endswith("ngram_embedding.weight"):
            parts = cfg_dict["text_config"]["split_ngram_parts"]
            rows = v.shape[0]
            assert rows % parts == 0, (rows, parts)
            base = name[: -len("weight")]
            for i, chunk in enumerate(v.chunk(parts, dim=0)):
                sd[f"{base}shard_{i}.weight"] = chunk.contiguous()
            continue
        if name.endswith((".ple.ple_embedding.layer_multipliers", ".ple_embedding.ngram_heads_offsets", ".ple_embedding.ngram_heads_vocab_sizes")):
            sd[name] = v.to(torch.int64).contiguous()
            continue
        sd[name] = v.contiguous()
    for k, v in mtp.state_dict().items():
        if k.startswith("rotary_emb."):
            continue
        sd["mtp." + k] = v.contiguous()
    save_file(sd, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg_dict, f, indent=2)


def main():
    out = sys.argv[1]
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1234)
    cfg = Qwen4MoeTextConfig(**{k: v for k, v in TEXT.items() if k not in ("model_type", "dtype")})
    cfg._attn_implementation = "eager"
    model = qm.Qwen4MoeForCausalLM(cfg)
    randomize(model, gen)
    mtp = Mtp(cfg)
    mtp.layers[0].self_attn.config._attn_implementation = "eager"
    randomize(mtp, gen)
    model = model.to(torch.bfloat16).eval()
    mtp = mtp.to(torch.bfloat16).eval()
    # buffers (multipliers, offsets, sizes) must stay int64 after the cast
    ple = model.model.layers[1].ple.ple_embedding
    assert ple.layer_multipliers.dtype == torch.int64
    cfg_dict = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "tie_word_embeddings": False,
                "text_config": TEXT, "transformers_version": "5.26.0.dev0"}
    save_checkpoint(model, mtp, cfg_dict, os.path.join(out, "model"))

    ps = prompts()

    def run_all(model, mtp, fname):
        gold = {}
        for name, ids in ps.items():
            x = torch.tensor([ids], dtype=torch.long)
            rec, hooks = capture(model)
            with torch.no_grad():
                o = model(input_ids=x, use_cache=False)
            for h in hooks:
                h.remove()
            rec["logits"] = o.logits
            rec["ids"] = x
            last = rec[f"L{cfg.num_hidden_layers - 1}.out"]
            with torch.no_grad():
                rec.update(run_mtp(mtp, model, x, last))
            for k, v in rec.items():
                gold[f"{name}.{k}"] = v[0].contiguous() if v.dim() > 1 and v.shape[0] == 1 else v.contiguous()
            print(fname, name, len(ids), "greedy", o.logits[0].argmax(-1)[-8:].tolist())
        save_file(gold, os.path.join(out, fname))
        print("tensors", len(gold))

    # bf16: the model as it runs; fp32: the same (bf16-valued) weights in fp32 throughout, the numerics both the
    # engine and transformers' bf16 chain approximate (qwen4-ref measures each against it)
    run_all(model, mtp, "golden.safetensors")
    run_all(model.float(), mtp.float(), "golden_fp32.safetensors")
    with open(os.path.join(out, "prompts.json"), "w") as f:
        json.dump(ps, f)


if __name__ == "__main__":
    main()
