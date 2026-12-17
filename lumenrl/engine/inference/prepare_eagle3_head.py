"""Prepare & domain-align a 1-layer EAGLE3 draft head for ATOM lossless spec-decode.

Uses exact EAGLE3 Training-Time Test (TTT) KV-cache simulation: step-1 and step-2
queries attend to step-0's cached ``(K_0, V_0)`` prefix plus only the newly
appended diagonal draft steps ``(k_1, v_1)``, ``(k_2, v_2)`` -- matching ATOM
``EagleProposer``'s runtime KV pool bit-for-bit.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file


def build_atom_eagle3(
    target_dir: str,
    raw_eagle_dir: str,
    out_dir: str,
    dataset_parquet: str | None = None,
    align_prompts: int = 80,
    max_new_tokens: int = 1024,
    epochs: int = 6,
    lr: float = 2.5e-4,
) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    raw_path = Path(raw_eagle_dir)
    raw_cfg = json.loads((raw_path / "config.json").read_text(encoding="utf-8"))
    sd = torch.load(raw_path / "pytorch_model.bin", map_location="cuda:0", weights_only=True)
    d2t = sd["d2t"].to(torch.int64)
    d_vocab = int(d2t.numel())

    tok = AutoTokenizer.from_pretrained(target_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    target = AutoModelForCausalLM.from_pretrained(
        target_dir, torch_dtype=torch.bfloat16, device_map="cuda:0",
    ).eval()
    embed_w = target.model.embed_tokens.weight.detach().clone().bfloat16()
    rotary_emb = target.model.rotary_emb
    n_layers = int(target.config.num_hidden_layers)
    aux_ids = [1, n_layers // 2 - 1, n_layers - 4]

    if dataset_parquet and align_prompts > 0:
        import pandas as pd

        df = pd.read_parquet(dataset_parquet)
        prompts = []
        for _, row in df.iloc[:align_prompts].iterrows():
            p = row["prompt"]
            txt = p if isinstance(p, str) else tok.apply_chat_template(list(p), tokenize=False, add_generation_prompt=True)
            prompts.append(tok.encode(txt))

        feat_cache_file = out_path / "_ttt_feats_cache.pt"
        if feat_cache_file.is_file():
            cached_feats = torch.load(feat_cache_file, map_location="cpu", weights_only=True)
            print(f"[eagle3-align] Loaded {len(cached_feats)} cached rollout features", flush=True)
        else:
            t0 = time.perf_counter()
            seqs = []
            bs = 16
            for s_i in range(0, len(prompts), bs):
                chunk = prompts[s_i : s_i + bs]
                max_l = max(len(x) for x in chunk)
                inp = torch.full((len(chunk), max_l), tok.pad_token_id, dtype=torch.long, device="cuda:0")
                am = torch.zeros((len(chunk), max_l), dtype=torch.long, device="cuda:0")
                for i, x in enumerate(chunk):
                    inp[i, max_l - len(x) :] = torch.tensor(x, device="cuda:0")
                    am[i, max_l - len(x) :] = 1
                with torch.no_grad():
                    gen = target.generate(
                        inp, attention_mask=am, max_new_tokens=max_new_tokens,
                        do_sample=True, temperature=1.0, pad_token_id=tok.pad_token_id,
                    )
                for i, x in enumerate(chunk):
                    s = gen[i, max_l - len(x) :]
                    resp = s[len(x) :]
                    eos_pos = (resp == tok.eos_token_id).nonzero(as_tuple=False)
                    if eos_pos.numel() > 0:
                        s = s[: len(x) + int(eos_pos[0].item()) + 1]
                    if s.numel() >= len(x) + 16:
                        seqs.append((s, len(x)))
            print(f"[eagle3-align] Generated {len(seqs)} rollouts in {time.perf_counter() - t0:.1f}s", flush=True)

            map_idx_tmp = (torch.arange(d_vocab, device="cuda:0") + d2t).contiguous()
            cached_feats = []
            with torch.no_grad():
                for s, plen in seqs:
                    out = target(s.unsqueeze(0), output_hidden_states=True)
                    fc_in = torch.cat([out.hidden_states[i + 1] for i in aux_ids], dim=-1).cpu()
                    sub_logits = out.logits[0, :, map_idx_tmp].float()
                    top_v, top_i = torch.topk(sub_logits, k=32, dim=-1)
                    top_p = torch.softmax(top_v, dim=-1).bfloat16().cpu()
                    cached_feats.append((s.cpu(), plen, fc_in, top_i.int().cpu(), top_p))
            torch.save(cached_feats, feat_cache_file)
        del target
        torch.cuda.empty_cache()

        class _TrainableEagle3(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Parameter(sd["fc.weight"].clone().bfloat16())
                self.in_ln = nn.Parameter(sd["midlayer.input_layernorm.weight"].clone().bfloat16())
                self.hid_ln = nn.Parameter(sd["midlayer.hidden_norm.weight"].clone().bfloat16())
                self.q_w = nn.Parameter(sd["midlayer.self_attn.q_proj.weight"].clone().bfloat16())
                self.k_w = nn.Parameter(sd["midlayer.self_attn.k_proj.weight"].clone().bfloat16())
                self.v_w = nn.Parameter(sd["midlayer.self_attn.v_proj.weight"].clone().bfloat16())
                self.o_w = nn.Parameter(sd["midlayer.self_attn.o_proj.weight"].clone().bfloat16())
                self.post_ln = nn.Parameter(sd["midlayer.post_attention_layernorm.weight"].clone().bfloat16())
                self.gate_w = nn.Parameter(sd["midlayer.mlp.gate_proj.weight"].clone().bfloat16())
                self.up_w = nn.Parameter(sd["midlayer.mlp.up_proj.weight"].clone().bfloat16())
                self.down_w = nn.Parameter(sd["midlayer.mlp.down_proj.weight"].clone().bfloat16())
                self.norm_w = nn.Parameter(sd["norm.weight"].clone().bfloat16())
                self.lm_head = nn.Parameter(sd["lm_head.weight"].clone().bfloat16())

            @staticmethod
            def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(w.dtype) * w

            def qkv(self, emb: torch.Tensor, h: torch.Tensor, pos: torch.Tensor):
                cat_in = torch.cat([self._rms(emb, self.in_ln), self._rms(h, self.hid_ln)], dim=-1)
                B, S, _ = cat_in.shape
                q = F.linear(cat_in, self.q_w).view(B, S, 32, 128).transpose(1, 2)
                k = F.linear(cat_in, self.k_w).view(B, S, 8, 128).transpose(1, 2)
                v = F.linear(cat_in, self.v_w).view(B, S, 8, 128).transpose(1, 2)
                cos, sin = rotary_emb(v, pos)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                return q, k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1)

            def post_attn(self, h_in: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
                res = h_in + F.linear(attn_out, self.o_w)
                mlp_in = self._rms(res, self.post_ln)
                mlp_out = F.linear(F.silu(F.linear(mlp_in, self.gate_w)) * F.linear(mlp_in, self.up_w), self.down_w)
                return res + mlp_out

            def head_logits(self, h_out: torch.Tensor) -> torch.Tensor:
                return F.linear(self._rms(h_out, self.norm_w), self.lm_head)

        head = _TrainableEagle3().cuda()
        map_idx = (torch.arange(d_vocab, device="cuda:0") + d2t).contiguous()
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
        scale = 1.0 / math.sqrt(128.0)

        def _soft_ce(logits_2d: torch.Tensor, top_i: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor:
            lse = torch.logsumexp(logits_2d.float(), dim=-1, keepdim=True)
            gathered = torch.gather(logits_2d.float(), -1, top_i.long())
            return -((gathered - lse) * top_p.float()).sum(-1).mean()

        t_ft = time.perf_counter()
        for ep in range(epochs):
            tot_top1_s1 = 0.0
            tot_top1_s2 = 0.0
            tot_top1_s3 = 0.0
            cnt = 0
            for s_cpu, plen, fc_cpu, ti_cpu, tp_cpu in cached_feats:
                s = s_cpu.cuda(non_blocking=True)
                fc_in = fc_cpu.cuda(non_blocking=True)
                ti = ti_cpu.cuda(non_blocking=True)
                tp = tp_cpu.cuda(non_blocking=True)
                S = s.numel()
                if S < plen + 8:
                    continue

                opt.zero_grad(set_to_none=True)
                L0 = S - 1
                # ATOM EagleProposer uses positions = target_positions + 1 at step 0!
                pos0 = torch.arange(1, L0 + 1, device="cuda:0").unsqueeze(0)
                h0 = F.linear(fc_in[:, :L0], head.fc)
                emb0 = F.embedding(s[1:].unsqueeze(0), embed_w)
                q0, k0, v0 = head.qkv(emb0, h0, pos0)
                attn0 = F.scaled_dot_product_attention(q0, k0, v0, is_causal=True).transpose(1, 2).reshape(1, L0, 4096)
                h1 = head.post_attn(h0, attn0)
                l1 = head.head_logits(h1[0, plen - 1 : L0 - 1])
                loss1 = _soft_ce(l1, ti[plen : L0], tp[plen : L0])

                # Step 1 TTT: attend to prefix k0[0..t] + diagonal k1[t] (exact match to runtime KV pool!)
                L1 = L0 - 1
                with torch.no_grad():
                    pred1_tok = map_idx[head.head_logits(h1[0, :L1]).argmax(-1)]
                    # Mix 50% teacher token / 50% self-predicted token so step 1+ handles its own predictions
                    use_self = (torch.rand(L1, device="cuda:0") < 0.5)
                    tok1_in = torch.where(use_self, pred1_tok, s[2 : 2 + L1])
                emb1 = F.embedding(tok1_in.unsqueeze(0), embed_w)
                pos1 = torch.arange(2, 2 + L1, device="cuda:0").unsqueeze(0)
                q1, k1, v1 = head.qkv(emb1, h1[:, :L1], pos1)
                # Causal mask over k0[:, :, :L1]: query t attends to k0[:, :, 0..t] + k1[:, :, t]
                causal_m = torch.tril(torch.ones((L1, L1), dtype=torch.bool, device="cuda:0"))
                sc_pref1 = torch.matmul(q1.float(), k0[:, :, :L1].float().transpose(-1, -2)) * scale
                sc_pref1 = sc_pref1.masked_fill(~causal_m, float("-inf"))
                sc_self1 = (q1.float() * k1.float()).sum(-1, keepdim=True) * scale
                w1 = torch.softmax(torch.cat([sc_pref1, sc_self1], dim=-1), dim=-1).to(torch.bfloat16)
                attn1 = (torch.matmul(w1[..., :-1], v0[:, :, :L1]) + w1[..., -1:] * v1).transpose(1, 2).reshape(1, L1, 4096)
                h2 = head.post_attn(h1[:, :L1], attn1)
                l2 = head.head_logits(h2[0, plen - 1 : L1 - 1])
                loss2 = _soft_ce(l2, ti[plen + 1 : L0], tp[plen + 1 : L0])

                # Step 2 TTT: attend to k0[0..t] + k1[t] + k2[t]!
                L2 = L1 - 1
                with torch.no_grad():
                    pred2_tok = map_idx[head.head_logits(h2[0, :L2]).argmax(-1)]
                    tok2_in = torch.where(torch.rand(L2, device="cuda:0") < 0.5, pred2_tok, s[3 : 3 + L2])
                emb2 = F.embedding(tok2_in.unsqueeze(0), embed_w)
                pos2 = torch.arange(3, 3 + L2, device="cuda:0").unsqueeze(0)
                q2, k2, v2 = head.qkv(emb2, h2[:, :L2], pos2)
                causal_m2 = torch.tril(torch.ones((L2, L2), dtype=torch.bool, device="cuda:0"))
                sc_pref2 = torch.matmul(q2.float(), k0[:, :, :L2].float().transpose(-1, -2)) * scale
                sc_pref2 = sc_pref2.masked_fill(~causal_m2, float("-inf"))
                sc_mid2 = (q2.float() * k1[:, :, :L2].float()).sum(-1, keepdim=True) * scale
                sc_self2 = (q2.float() * k2.float()).sum(-1, keepdim=True) * scale
                w2 = torch.softmax(torch.cat([sc_pref2, sc_mid2, sc_self2], dim=-1), dim=-1).to(torch.bfloat16)
                attn2 = (
                    torch.matmul(w2[..., :-2], v0[:, :, :L2])
                    + w2[..., -2:-1] * v1[:, :, :L2]
                    + w2[..., -1:] * v2
                ).transpose(1, 2).reshape(1, L2, 4096)
                h3 = head.post_attn(h2[:, :L2], attn2)
                l3 = head.head_logits(h3[0, plen - 1 : L2 - 1])
                loss3 = _soft_ce(l3, ti[plen + 2 : L0], tp[plen + 2 : L0])

                (loss1 + 0.8 * loss2 + 0.6 * loss3).backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()

                with torch.no_grad():
                    tot_top1_s1 += (l1.argmax(-1) == ti[plen : L0, 0]).float().mean().item()
                    tot_top1_s2 += (l2.argmax(-1) == ti[plen + 1 : L0, 0]).float().mean().item()
                    tot_top1_s3 += (l3.argmax(-1) == ti[plen + 2 : L0, 0]).float().mean().item()
                    cnt += 1
            print(
                f"[eagle3-align] epoch {ep + 1}/{epochs}: top1_match step1={100*tot_top1_s1/cnt:.1f}% | step2={100*tot_top1_s2/cnt:.1f}% | step3={100*tot_top1_s3/cnt:.1f}%",
                flush=True,
            )
        print(f"[eagle3-align] Finished 3-step TTT alignment in {time.perf_counter() - t_ft:.1f}s", flush=True)

        export_tensors = {
            "embed_tokens.weight": embed_w.cpu(),
            "fc.weight": head.fc.detach().cpu(),
            "midlayer.input_layernorm.weight": head.in_ln.detach().cpu(),
            "midlayer.hidden_norm.weight": head.hid_ln.detach().cpu(),
            "midlayer.self_attn.q_proj.weight": head.q_w.detach().cpu(),
            "midlayer.self_attn.k_proj.weight": head.k_w.detach().cpu(),
            "midlayer.self_attn.v_proj.weight": head.v_w.detach().cpu(),
            "midlayer.self_attn.o_proj.weight": head.o_w.detach().cpu(),
            "midlayer.post_attention_layernorm.weight": head.post_ln.detach().cpu(),
            "midlayer.mlp.gate_proj.weight": head.gate_w.detach().cpu(),
            "midlayer.mlp.up_proj.weight": head.up_w.detach().cpu(),
            "midlayer.mlp.down_proj.weight": head.down_w.detach().cpu(),
            "norm.weight": head.norm_w.detach().cpu(),
            "lm_head.weight": head.lm_head.detach().cpu(),
        }
    else:
        export_tensors = {
            "embed_tokens.weight": embed_w.cpu(),
            **{k: v.bfloat16().cpu() for k, v in sd.items() if k not in ("d2t", "t2d")},
        }

    save_file(export_tensors, str(out_path / "model.safetensors"))
    (out_path / "d2t.json").write_text(json.dumps(d2t.cpu().tolist()), encoding="utf-8")

    atom_cfg = dict(raw_cfg)
    atom_cfg["architectures"] = ["Eagle3LlamaModel"]
    atom_cfg["vocab_size"] = int(embed_w.shape[0])
    atom_cfg["draft_vocab_size"] = d_vocab
    atom_cfg["eagle_config"] = {
        "use_aux_hidden_state": True,
        "eagle_aux_hidden_state_layer_ids": aux_ids,
    }
    (out_path / "config.json").write_text(json.dumps(atom_cfg, indent=2), encoding="utf-8")
    print(f"[eagle3-align] Saved ATOM Eagle3 checkpoint to {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--raw-eagle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--align-prompts", type=int, default=80)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=6)
    args = ap.parse_args()
    build_atom_eagle3(
        args.target, args.raw_eagle, args.out,
        dataset_parquet=args.dataset,
        align_prompts=args.align_prompts,
        max_new_tokens=args.max_new_tokens,
        epochs=args.epochs,
    )
