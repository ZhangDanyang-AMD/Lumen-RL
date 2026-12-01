#!/usr/bin/env python3
"""Fail-closed per-step summary of a short Lumen-RL run log.

Requires exactly one callback per requested step, the ``LumenRL finished``
marker and no ``Training failed`` marker. Reports per step the aggregate KL
(``rollout_corr/kl``), rollout, actor-update and other phase times, generated
tokens and rollout throughput. Only numbers and counts are written.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

STEP_RE = re.compile(r"callbacks:\s+step=(\d+)(?=\s)")
METRIC_RE = re.compile(r"(?:^|\s)([A-Za-z0-9_./@-]+)=([^\s]+)")
FILTER_RE = re.compile(r"\[step (\d+)\] filter_groups round (\d+): kept (\d+)/(\d+) prompt groups \(total (\d+)/(\d+)\)")
FINISHED_RE = re.compile(r"Request \S+ finished with reason (\w+)\. Input tokens: (\d+), output tokens: (\d+)")
SHUFFLE_RE = re.compile(r"prompt shuffle: N=(\d+) seed=(\d+) first8=(\[[^\]]*\])")
EVAL_START_RE = re.compile(r"\[eval\] step=(\d+): evaluating (\d+) prompts x (\d+) samples")
EVAL_CB_RE = re.compile(r"\beval step=(\d+) (.*)$")
TS_RE = re.compile(r"^(?:\S*\s)?(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
KL_LIMIT = 1e-3  # user decision 2026-11-25 for the FINAL recipe (was 1e-4)
RESPONSE_CAP = 4096

PHASES = {
    "step_s": "timing/step_s",
    "rollout_gen_s": "timing/gen_s",
    "actor_update_s": "timing/train_s",
    "old_log_prob_s": "timing_s/old_log_prob",
    "ref_s": "timing/ref_s",
    "reward_s": "timing_s/reward",
    "adv_s": "timing_s/adv",
    "weight_sync_s": "timing/weight_sync_s",
    "testing_s": "timing_s/testing",
}
EXTRA = (
    "rollout_corr/kl", "ppo_kl", "throughput/gen_tok_per_s", "seq/mean_response_len",
    "seq/max_len", "response_length/mean", "response_length/max", "response_length/clip_ratio",
    "prompt_length/mean", "reward/mean", "reward/accuracy", "entropy",
    "mismatch/abs_mean", "mismatch/k3", "rollout_corr/kl_abs",
    "rollout_corr/token_abs_logprob_diff_tokens", "perf/total_num_tokens", "train/num_gen_batches",
    "val/num_samples", "val/score_mean", "val/response_length_mean",
)
VAL_PREFIXES = ("val-core/", "val-aux/math_dapo/reward/")


def _number(raw: str, key: str, step: int) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"step {step}: invalid {key}={raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"step {step}: non-finite {key}={raw!r}")
    return value


def summarize(log: Path, steps: int) -> dict:
    callbacks: dict[int, list[dict[str, str]]] = {}
    finished = failed = False
    markers = {"capturing_lines": 0, "aligned_graph_errors": 0, "online_quant_none_ranks": set(),
               "online_quant_rows": 0, "tracebacks": 0, "prompt_shuffle": None}
    filters: dict[int, list[tuple[int, int, int, int]]] = {}
    rollout: dict[int, dict] = {}
    pending = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "capped": 0}
    evals: list[dict] = []
    in_eval = None
    with log.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fin = FINISHED_RE.search(line)
            if fin:
                acc = in_eval if in_eval is not None else pending
                acc["requests"] += 1
                acc["input_tokens"] += int(fin.group(2))
                acc["output_tokens"] += int(fin.group(3))
                acc["capped"] += int(fin.group(1) == "max_tokens")
                continue
            ev = EVAL_START_RE.search(line)
            if ev:
                ts = TS_RE.search(line)
                in_eval = {"trainer_step": int(ev.group(1)), "prompts": int(ev.group(2)),
                           "samples_per_prompt": int(ev.group(3)), "start": ts.group(1) if ts else None,
                           "requests": 0, "input_tokens": 0, "output_tokens": 0, "capped": 0}
                evals.append(in_eval)
                continue
            evcb = EVAL_CB_RE.search(line)
            if evcb and "callbacks" not in line:
                target = in_eval if in_eval is not None else (evals[-1] if evals else None)
                if target is not None:
                    target["callback_metrics"] = dict(METRIC_RE.findall(" " + evcb.group(2)))
                    ts = TS_RE.search(line)
                    target["end"] = ts.group(1) if ts else None
                in_eval = None
            flt = FILTER_RE.search(line)
            if flt:
                kept, gen, total, want = (int(flt.group(i)) for i in (3, 4, 5, 6))
                filters.setdefault(int(flt.group(1)) + 1, []).append((kept, gen, total, want))
            shuffle = SHUFFLE_RE.search(line)
            if shuffle:
                markers["prompt_shuffle"] = {"n": int(shuffle.group(1)), "seed": int(shuffle.group(2)),
                                             "first8": shuffle.group(3)}
            finished |= "LumenRL finished" in line
            failed |= "Training failed" in line
            if "Traceback" in line:
                markers["tracebacks"] += 1
            if "Capturing" in line and "bs" in line:
                markers["capturing_lines"] += 1
            if "AlignedGraphError" in line:
                markers["aligned_graph_errors"] += 1
            server = re.search(r"ATOMRayServer\[([0-7])\].*online_quant=(.*)\)\.", line)
            if server:
                markers["online_quant_rows"] += 1
                if server.group(2).strip() == "None":
                    markers["online_quant_none_ranks"].add(server.group(1))
            match = STEP_RE.search(line)
            if match is None:
                continue
            step = int(match.group(1))
            metrics = dict(METRIC_RE.findall(line[match.end():]))
            callbacks.setdefault(step, []).append(metrics)
            rollout[step] = pending
            pending = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "capped": 0}
            if in_eval is not None:
                in_eval["callback_step"] = step
                in_eval = None

    if failed:
        raise ValueError("log contains a Training failed marker")
    if not finished:
        raise ValueError("log is missing the LumenRL finished marker")
    if set(callbacks) != set(range(1, steps + 1)):
        raise ValueError(f"expected callback steps 1..{steps}, got {sorted(callbacks)}")
    duplicates = {step: len(rows) for step, rows in callbacks.items() if len(rows) != 1}
    if duplicates:
        raise ValueError(f"expected one callback per step, got {duplicates}")

    rows = []
    for step in range(1, steps + 1):
        metrics = callbacks[step][0]
        row: dict = {"step": step}
        for name, key in PHASES.items():
            if key in metrics:
                row[name] = _number(metrics[key], key, step)
        for required in ("step_s", "rollout_gen_s", "actor_update_s"):
            if required not in row or row[required] <= 0:
                raise ValueError(f"step {step}: missing or non-positive {required}")
        if "rollout_corr/kl" not in metrics:
            raise ValueError(f"step {step}: missing rollout_corr/kl")
        for key in EXTRA:
            if key in metrics:
                row[key] = _number(metrics[key], key, step)
        for key in metrics:
            if key.startswith(VAL_PREFIXES):
                row[key] = _number(metrics[key], key, step)
        for key in sorted(metrics):
            if key.startswith("timing/weight_sync_") or key.startswith("weight_sync/"):
                try:
                    row[key] = _number(metrics[key], key, step)
                except ValueError:
                    pass
        known = sum(row.get(name, 0.0) for name in PHASES if name != "step_s")
        row["other_s"] = row["step_s"] - row["rollout_gen_s"] - row["actor_update_s"]
        row["unattributed_s"] = row["step_s"] - known
        if "throughput/gen_tok_per_s" in row:
            # Trainer metric: tokens of the kept (trained) rows only, over all generation time.
            row["trained_rows_tokens"] = round(row["throughput/gen_tok_per_s"] * row["rollout_gen_s"])
        gen = rollout.get(step, {})
        if gen.get("requests"):
            row["rollout_requests"] = gen["requests"]
            row["rollout_output_tokens"] = gen["output_tokens"]
            row["rollout_mean_output_len"] = gen["output_tokens"] / gen["requests"]
            row["rollout_tok_per_s"] = gen["output_tokens"] / row["rollout_gen_s"]
            row["rollout_capped_at_response_cap"] = gen["capped"]
            row["rollout_capped_fraction"] = gen["capped"] / gen["requests"]
        rounds = filters.get(step, [])
        if rounds:
            row["filter_rounds"] = len(rounds)
            row["filter_kept_groups"] = sum(r[0] for r in rounds)
            row["filter_generated_groups"] = sum(r[1] for r in rounds)
            row["train_prompt_groups"] = rounds[-1][3]
            if gen.get("requests"):
                row["generations_per_group"] = gen["requests"] // row["filter_generated_groups"]
                row["update_rows"] = row["train_prompt_groups"] * row["generations_per_group"]
                if "rollout_corr/token_abs_logprob_diff_tokens" in row:
                    row["update_response_tokens"] = int(row["rollout_corr/token_abs_logprob_diff_tokens"])
                elif "response_length/mean" in row:
                    row["update_response_tokens"] = round(row["response_length/mean"] * row["update_rows"])
        row["kl_within_limit"] = abs(row["rollout_corr/kl"]) <= KL_LIMIT
        rows.append(row)

    markers["online_quant_none_ranks"] = len(markers["online_quant_none_ranks"])
    return {
        "status": "RL_SHORT_RUN_VALID",
        "requested_steps": steps,
        "kl_definition": (
            "rollout_corr/kl = sum(rollout_logp - actor_logp) / sum(mask) over response tokens "
            "of the update batch; selected (sampled) token only, signed token-weighted mean "
            "(k1 estimate of KL(rollout || actor)); actor_logp from the training forward "
            "before the optimizer step"
        ),
        "kl_abs_limit": KL_LIMIT,
        "all_steps_kl_within_limit": all(row["kl_within_limit"] for row in rows),
        "markers": markers,
        "validations": evals,
        "steps": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        print(f"NO-GO refusing to overwrite {args.output}")
        return 2
    try:
        result = summarize(args.log, args.steps)
    except (OSError, ValueError) as exc:
        print(f"NO-GO short RL run validation: {exc}")
        return 2
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(rendered + "\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
