#!/usr/bin/env python3
"""Fail closed unless a generated config is exactly the pinned FINAL recipe plus allowed deltas."""
from __future__ import annotations
import copy
import hashlib
import sys
from pathlib import Path
import yaml

BASE_SHA256 = "cd9b31f822b06c47535fcf9fb33bb98cbce103316f6278fb144a5681ea28722c"

def fail(message):
    raise SystemExit("NO-GO FINAL config: " + message)

if len(sys.argv) != 7:
    fail("usage: base.yaml actual.yaml mxfp4|bf16 checkpoint-dir steps graph-max")
base_path, actual_path = Path(sys.argv[1]), Path(sys.argv[2])
arm, checkpoint_dir, steps, graph_max = sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
base_raw = base_path.read_bytes()
if hashlib.sha256(base_raw).hexdigest() != BASE_SHA256:
    fail("base YAML SHA-256 mismatch")
if arm not in ("mxfp4", "bf16") or steps != 3 or graph_max != 64:
    fail("arm/steps/graph must be mxfp4|bf16, 3, 64")
base = yaml.safe_load(base_raw)
actual = yaml.safe_load(actual_path.read_text(encoding="utf-8"))
expected = copy.deepcopy(base)
gen = expected["policy"]["generation"]
atom, vllm = gen["atom_cfg"], gen["vllm_cfg"]
if arm == "mxfp4":
    atom["online_quant_config"]["global_quant_config"] = "mxfp4_2d"
    atom["online_quant_config"]["exclude_layer"] = ["lm_head"]
    expected["quantization"]["training"]["mxfp4"] = True
    expected["quantization"]["training"]["mxfp4_exclude_layers"] = ["lm_head"]
else:
    del atom["online_quant_config"]
vllm["quantization"] = ""
expected["quantization"]["rollout"]["precision"] = arm
atom["engine_kwargs"] = {"enforce_eager": False, "compilation_config": {
    "level": 0, "cudagraph_capture_sizes": list(range(1, graph_max + 1))}}
vllm["enforce_eager"] = False
expected["checkpointing"]["checkpoint_dir"] = checkpoint_dir
expected["checkpointing"]["resume"] = False
expected["logger"]["wandb_enabled"] = False
expected["num_training_steps"] = steps
if actual != expected:
    fail("generated config differs from base outside the declared arm, graph, checkpoint, W&B and 3-step deltas")
print(f"FINAL_CONFIG_VALID arm={arm} steps={steps} graph_max=64 lm_head_bf16={arm == 'mxfp4'}")
