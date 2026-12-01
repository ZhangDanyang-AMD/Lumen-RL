#!/usr/bin/env python3
"""Print "<trainer_timeout_s> <actor_update_timeout_s> <watchdog_stall_s>" for a generated rl2 config.

The trainer timeout is a cap assuming up to ROUND_CAP filter rounds per step; stalls are caught
earlier by the watchdog. A filter round is decode-tail bound: ceil(sequences per replica /
max_num_seqs) waves of max_response_length tokens. Per-token decode costs are rack65 step-2
measurements with headroom (BF16/BF16 eager ~28 ms, MXFP4+C4 ~9 ms at <=32 sequences per replica);
per-row update costs come from the cold-cache 32-row MXFP4 run, scaled by sequence length.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import yaml

TPOT_S = {"bf16bf16": 0.030, "mxfp4": 0.010}
UPDATE_ROW_S = {"bf16bf16": 0.5, "mxfp4": 1.0}
ROUND_CAP = 4
REPLICAS = 8
STARTUP_S = 1500.0
REF_SEQ = 5120
REF_SEQS = 32


def round_seconds(precision: str, sequences: int, max_num_seqs: int, max_resp: int) -> float:
    per_replica = math.ceil(sequences / REPLICAS)
    waves = math.ceil(per_replica / max(1, max_num_seqs))
    tpot = TPOT_S[precision] * math.sqrt(max(1.0, min(per_replica, max_num_seqs) / REF_SEQS))
    return 60.0 + 1.5 * waves * max_resp * tpot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--precision", choices=sorted(TPOT_S), required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    pol, dapo = cfg["policy"], cfg["algorithm"]["dapo"]
    vcfg = pol["generation"]["vllm_cfg"]
    steps = int(cfg["num_training_steps"])
    g = int(dapo["num_generations"])
    train_prompts = max(1, int(pol["train_global_batch_size"]) // g)
    gen_prompts = int(pol.get("gen_batch_size") or 0) or train_prompts
    fg = dapo.get("filter_groups") or {}
    rounds = int(fg.get("max_num_gen_batches") or 1) if fg.get("enable") else 1
    rounds = max(1, min(rounds, ROUND_CAP))
    max_resp = int(pol["max_response_length"])
    max_seq = int(pol["max_total_sequence_length"])
    max_num_seqs = int(vcfg.get("max_num_seqs") or REF_SEQS)

    round_s = round_seconds(args.precision, gen_prompts * g, max_num_seqs, max_resp)
    rows = train_prompts * g
    update_s = 120 + UPDATE_ROW_S[args.precision] * rows * max(1.0, max_seq / REF_SEQ)
    step_s = rounds * round_s + 2 * update_s + 180

    ev = cfg.get("eval") or {}
    n_val = 0
    val_steps = int(cfg.get("val_steps") or 0)
    if val_steps > 0:
        n_val += steps // val_steps
    if ev.get("enabled"):
        interval = max(1, int(ev.get("interval") or 1))
        n_val += sum(1 for s in range(steps) if s % interval == 0)
    val_prompts = int(ev.get("num_samples") or 0) or 30
    val_rows = val_prompts * max(1, int(ev.get("num_generations") or 1))
    val_s = 60 + round_seconds(args.precision, val_rows, max_num_seqs, max_resp)

    total = 1.25 * (STARTUP_S + steps * step_s + n_val * val_s)
    timeout = int(math.ceil(total / 60.0) * 60)
    actor_timeout = int(max(900, 3 * update_s))
    stall = int(min(2400, max(900, 1.5 * update_s)))
    print(timeout, actor_timeout, stall)


if __name__ == "__main__":
    main()
