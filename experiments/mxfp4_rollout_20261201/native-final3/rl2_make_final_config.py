#!/usr/bin/env python3
"""Build a run config from the FINAL recipe (big-recipe/RECIPE.md): base = Lumen-RL
examples/DAPO/configs/dapo_qwen3_8b_ray_atom_fp8_longrun.yaml, plus only the FINAL diff table.

(a) precision: rollout mxfp4_2d or BF16 (online_quant_config removed), vllm_cfg.quantization '',
    quantization.rollout.precision; quantization.training stays as in the base (BF16 actor).
(b) optimization: decode graph capture sizes 1..N with enforce_eager false (N=0 keeps eager);
    FSDP2 reshard_after_forward (actor-update optimization).
(c) environment: checkpoint_dir per TAG, resume false, W&B off (sidecar uploads), num_training_steps.
Everything else is the base file byte-for-byte in meaning; the base sha256 is enforced.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import yaml

BASE_SHA256 = "cd9b31f822b06c47535fcf9fb33bb98cbce103316f6278fb144a5681ea28722c"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--arm", choices=("mxfp4", "bf16"), required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--checkpoint-dir", required=True)
    p.add_argument("--graph-max", type=int, default=64, help="capture sizes 1..N; 0 = eager decode")
    p.add_argument("--reshard-after-forward", choices=("true", "false"), default="true")
    p.add_argument("--long-run", action="store_true",
                   help="allow the base save_steps/save_total_limit checkpoints to be written")
    p.add_argument("--exclude-layer", action="append", default=None,
                   help="MXFP4-only layers kept in BF16 in rollout and actor training")
    args = p.parse_args()

    raw = args.base.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise SystemExit("NO-GO FINAL base yaml sha256 mismatch")
    if args.output.exists():
        raise SystemExit(f"NO-GO refusing to overwrite {args.output}")
    if args.steps < 1 or not 0 <= args.graph_max <= 64:
        raise SystemExit("NO-GO steps must be >= 1 and graph-max in 0..64")
    cfg = yaml.safe_load(raw)
    gen = cfg["policy"]["generation"]
    atom, vllm = gen["atom_cfg"], gen["vllm_cfg"]
    changes = []

    def put(where: str, node: dict, key: str, value) -> None:
        changes.append(f"{where}.{key}: {node.get(key, '<absent>')!r} -> {value!r}")
        node[key] = value

    if args.arm == "mxfp4":
        put("atom_cfg.online_quant_config", atom["online_quant_config"], "global_quant_config", "mxfp4_2d")
        if args.exclude_layer:
            put("atom_cfg.online_quant_config", atom["online_quant_config"], "exclude_layer", list(args.exclude_layer))
            training = cfg["quantization"]["training"]
            put("quantization.training", training, "mxfp4", True)
            put("quantization.training", training, "mxfp4_exclude_layers", list(args.exclude_layer))
    else:
        if args.exclude_layer:
            raise SystemExit("NO-GO --exclude-layer is only meaningful for the mxfp4 arm")
        changes.append(f"atom_cfg.online_quant_config: {atom['online_quant_config']!r} -> <removed>")
        del atom["online_quant_config"]
    put("vllm_cfg", vllm, "quantization", "")
    put("quantization.rollout", cfg["quantization"]["rollout"], "precision", args.arm)
    if args.graph_max > 0:
        put("atom_cfg", atom, "engine_kwargs", {
            "enforce_eager": False,
            "compilation_config": {"level": 0,
                                   "cudagraph_capture_sizes": list(range(1, args.graph_max + 1))},
        })
        put("vllm_cfg", vllm, "enforce_eager", False)
    if args.reshard_after_forward == "false":
        put("policy.training.fsdp_cfg", cfg["policy"]["training"]["fsdp_cfg"], "reshard_after_forward", False)
    put("checkpointing", cfg["checkpointing"], "checkpoint_dir", args.checkpoint_dir)
    put("checkpointing", cfg["checkpointing"], "resume", False)
    put("logger", cfg["logger"], "wandb_enabled", False)
    put("<root>", cfg, "num_training_steps", args.steps)
    if cfg["checkpointing"]["save_steps"] <= args.steps and not args.long_run:
        raise SystemExit("NO-GO save_steps would write a checkpoint in this short test")

    with args.output.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False, default_flow_style=False)
    for line in changes:
        print("FINAL_DIFF " + line if len(line) < 300 else "FINAL_DIFF " + line[:200] + " ...]")
    print(f"CONFIG_CREATED {args.output} arm={args.arm} steps={args.steps} graph_max={args.graph_max} "
          f"reshard_after_forward={args.reshard_after_forward}")


if __name__ == "__main__":
    main()
