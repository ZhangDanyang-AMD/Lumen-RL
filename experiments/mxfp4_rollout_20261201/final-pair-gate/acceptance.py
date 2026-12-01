#!/usr/bin/env python3
"""Reduce two completed rack65 FINAL3 runs into separate evidence gates."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

GRAPH_SHA256 = "fcc3110bc78b7a9ce42931833326f7de0129942f2b3c7b03fad05fc83fe67938"
IMAGE_ID = "sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888"
RUNTIME_TREE_SHA256 = "3ad4a11a8f8d440e0ef45ed5e8b39cd6f42b8729fc22c9709a77998a6f86e85c"
BASE_CONFIG_SHA256 = "cd9b31f822b06c47535fcf9fb33bb98cbce103316f6278fb144a5681ea28722c"
CONFIG_VALIDATOR_SHA256 = "d0e167dc618e161dfe79b7565f765424d5f99a7644e46724c79d3b57bf65756f"
ORIGINAL_RUNNER_SHA256 = "71f539e51c14fa001b565de0a6d461656414de61768d71171647259cab344a9d"
OVERLAY_PINS = {
    "native_mxfp4_preflight.py": "584a65facfa9298e2d32d50b8b11305e6e57a5ceaed8c0b572d1fcaf0374b490",
    "native_aiter_import_compat.py": "d0219eebf820bed452e97d100cc876446d061044ec28a371cd2a9da93b9053e4",
    "refit_main.py": "7885cb7cbb190b7078768b45e44a3cc3ebbe2a4f06597dbfd81474e580017422",
}
BASE_REFIT_SHA256 = "678abbffc5cf69f9d58b940b107823d844c05170db050f6a08a31bba932f6831"
KL_LIMIT = 1e-3
SPEEDUP_LIMIT = 1.2
GENERATIONS_PER_GROUP = 16

FINISHED_RE = re.compile(
    r"Request \S+ finished with reason (\w+)\. Input tokens: (\d+), output tokens: (\d+)"
)
FILTER_RE = re.compile(
    r"\[step (\d+)\] filter_groups round (\d+): kept (\d+)/(\d+) prompt groups "
    r"\(total (\d+)/(\d+)\)"
)
CALLBACK_RE = re.compile(r"callbacks:\s+step=(\d+)(?=\s)")
EVAL_START_RE = re.compile(r"\[eval\] step=(\d+): evaluating (\d+) prompts x (\d+) samples")
EVAL_CB_RE = re.compile(r"\beval step=(\d+) (.*)$")
HASH_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})  (.+)$")
CONFIG_RE = re.compile(r"FINAL_CONFIG_VALID arm=(mxfp4|bf16) steps=3 graph_max=64\b")
IDLE_GATE_SCHEMA = "rl2-aggregate-gpu-idle/v1"
KFD_HELPER_SHA256 = "7b8f92416ed35519e59f402e2c2c2e94b12376d9b265ec07b14454d11b1fc82d"


def _read_json(path: Path) -> tuple[dict | None, str | None]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"cannot read {path.name}: {exc}"
    if not isinstance(value, dict):
        return None, f"{path.name} root must be a JSON object"
    return value, None


def _finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _parse_checksum_file(path: Path) -> tuple[dict[str, str], list[str]]:
    problems = []
    entries: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return {}, [f"cannot read {path.name}: {exc}"]
    for line in lines:
        match = HASH_LINE_RE.fullmatch(line)
        if not match:
            problems.append(f"malformed {path.name} line: {line[:120]!r}")
            continue
        digest, relative = match.group(1).lower(), match.group(2)
        if relative.startswith("/") or ".." in Path(relative).parts:
            problems.append(f"unsafe path in {path.name}: {relative}")
        if relative in entries:
            problems.append(f"duplicate path in {path.name}: {relative}")
        entries[relative] = digest
    return entries, problems


def _positive_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_sha256(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _exit_receipt(root: Path) -> tuple[dict | None, Path | None, list[str]]:
    matches = sorted(root.glob("gates/*/owned-exit-receipt.json"))
    if len(matches) != 1:
        return None, None, [f"expected exactly one owned-exit-receipt.json, found {len(matches)}"]
    receipt, error = _read_json(matches[0])
    return receipt, matches[0].parent if receipt is not None else None, ([error] if error else [])


def _check_idle_gate(gate: Path, phase: str) -> list[str]:
    path = gate / f"gpu-idle-{phase}.jsonl"
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{phase} idle evidence unreadable: {exc}"]
    problems = []
    if len(rows) != 3:
        problems.append(f"{phase} idle evidence has {len(rows)} samples, expected 3")
    sample_ids = [row.get("sample") if isinstance(row, dict) else None for row in rows]
    if sample_ids != [1, 2, 3] or any(type(sample) is not int for sample in sample_ids):
        problems.append(f"{phase} idle samples are not 1,2,3")
    for sample, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            problems.append(f"{phase} sample {sample} is not an object")
            continue
        if row.get("status") != "pass":
            problems.append(f"{phase} sample {sample} did not pass")
        if row.get("schema") != IDLE_GATE_SCHEMA:
            problems.append(f"{phase} sample {sample} has an unexpected aggregate idle schema")
        if row.get("phase") != phase:
            problems.append(f"{phase} sample {sample} records a different phase")
        if row.get("idle_gate_mode") != "aggregate_only":
            problems.append(f"{phase} sample {sample} is not explicitly aggregate-only")
        if row.get("shared_process_inspection_performed") is not False:
            problems.append(f"{phase} sample {sample} must explicitly record no shared process inspection")
        devices = row.get("devices")
        gpu_ids = [device.get("gpu") for device in devices if isinstance(device, dict)] if isinstance(devices, list) else []
        if (not isinstance(devices, list) or len(devices) != 8
                or len(gpu_ids) != 8 or any(type(gpu) is not int for gpu in gpu_ids)
                or set(gpu_ids) != set(range(8))):
            problems.append(f"{phase} sample {sample} does not cover GPUs 0..7")
        elif any(not isinstance(d, dict) or not isinstance(d.get("utilization_pct"), int)
                 or isinstance(d.get("utilization_pct"), bool) or d["utilization_pct"] != 0
                 or not _finite_number(d.get("vram_used_bytes"))
                 or d["vram_used_bytes"] < 0 or d["vram_used_bytes"] > 1_000_000_000
                 for d in devices):
            problems.append(f"{phase} sample {sample} is not idle on all GPUs")
        codes = row.get("command_exit_codes")
        if not isinstance(codes, dict) or set(codes) != {"rocm_smi_state", "rocm_smi_clocks"} \
                or any(type(codes.get(k)) is not int or codes[k] != 0
                       for k in ("rocm_smi_state", "rocm_smi_clocks")):
            problems.append(f"{phase} sample {sample} has a failed device query")
        if not isinstance(row.get("clock_snapshot"), str) or not row["clock_snapshot"].strip():
            problems.append(f"{phase} sample {sample} lacks a successful clock snapshot")
        try:
            stamp = dt.datetime.fromisoformat(str(row.get("timestamp_utc", "")).replace("Z", "+00:00"))
            if stamp.tzinfo is None or stamp.utcoffset() != dt.timedelta(0):
                raise ValueError("timestamp is not timezone-aware UTC")
        except (TypeError, ValueError):
            problems.append(f"{phase} sample {sample} has no valid UTC timestamp")
    return problems


def _lifecycle(root: Path, arm: str, summary: dict | None, receipt: dict | None,
               gate: Path | None) -> dict:
    problems: list[str] = []
    if receipt is None:
        problems.append("missing terminal gate receipt")
    else:
        fields = ("wrapper_exit_code", "kfd_exit_code", "kfd_cleanup_exit_code",
                  "runner_exit_code", "post_idle_exit_code", "owned_cleanup_exit_code")
        for field in fields:
            if receipt.get(field) != 0:
                problems.append(f"gate {field} is not zero")
        if receipt.get("status") != "passed":
            problems.append("gate terminal status is not passed")
        if receipt.get("comparison_class") != "aggregate_idle_pair_candidate":
            problems.append("gate is not marked as an aggregate-idle pair candidate")
        if receipt.get("performance_pair_accepted") is not False:
            problems.append("individual gate must not claim pair acceptance")
        if receipt.get("idle_gate_schema") != IDLE_GATE_SCHEMA:
            problems.append("gate terminal does not bind the aggregate idle schema")
        if receipt.get("kfd_helper_sha256") != KFD_HELPER_SHA256:
            problems.append("gate terminal does not bind the pinned public KFD helper")
        if receipt.get("image_id") != IMAGE_ID:
            problems.append("gate image ID is not the pinned image")
        containers = receipt.get("container_ids")
        if not isinstance(containers, dict):
            containers = {}
        for kind in ("kfd", "training"):
            cid = containers.get(kind)
            if not isinstance(cid, str) or not re.fullmatch(r"[a-f0-9]{64}", cid):
                problems.append(f"gate lacks a valid {kind} container ID")
        if not receipt.get("run_root"):
            problems.append("gate terminal lacks run_root")
    if gate is None:
        problems.append("cannot locate unique gate directory")
    else:
        try:
            kfd_helper_digest = (gate / "kfd-helper.sha256").read_text(encoding="utf-8").strip()
            if kfd_helper_digest != KFD_HELPER_SHA256:
                problems.append("gate KFD helper hash file differs from the reviewed public helper pin")
        except OSError:
            problems.append("missing pinned public KFD helper hash receipt")
        for phase in ("before-kfd", "before-workload", "after-workload"):
            problems.extend(_check_idle_gate(gate, phase))
        kfd, error = _read_json(gate / "kfd-preflight.json")
        if error:
            problems.append(error)
        elif (kfd.get("status") != "pass" or kfd.get("skip_used") is not False
              or kfd.get("image_id") != IMAGE_ID or kfd.get("device_count") != 8
              or kfd.get("gpu_smoke_kernel_sums") != [136] * 8):
            problems.append("KFD receipt is not a same-image, unskipped eight-device pass")
        else:
            start_path = root / "start-utc.txt"
            try:
                started = dt.datetime.fromisoformat(start_path.read_text(encoding="utf-8").strip().replace("Z", "+00:00"))
                kfd_at = dt.datetime.fromisoformat(kfd["timestamp_utc"].replace("Z", "+00:00"))
                age = (started - kfd_at).total_seconds()
                if age < 0 or age > 300:
                    problems.append(f"KFD receipt age at workload start is outside [0,300]s: {age:.1f}")
            except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
                problems.append(f"cannot verify KFD freshness at workload start: {exc}")
    expected_steps = [1, 2, 3]
    if summary is None:
        problems.append("missing RL summary")
    else:
        if summary.get("status") != "RL_SHORT_RUN_VALID" or summary.get("requested_steps") != 3:
            problems.append("summary does not report a completed three-step run")
        steps = summary.get("steps")
        if (not isinstance(steps, list) or not all(isinstance(row, dict) for row in steps)
                or [row.get("step") for row in steps] != expected_steps):
            problems.append("summary must contain exactly callback steps 1,2,3")
    log = root / "train.log"
    try:
        raw_log = log.read_text(encoding="utf-8", errors="replace")
        if "LumenRL finished" not in raw_log:
            problems.append("raw trainer log lacks LumenRL finished")
        if "Training failed" in raw_log:
            problems.append("raw trainer log contains Training failed")
        callback_steps = [int(m.group(1)) for m in CALLBACK_RE.finditer(raw_log)]
        if callback_steps != expected_steps:
            problems.append(f"raw trainer callbacks are {callback_steps}, expected {expected_steps}")
    except OSError as exc:
        problems.append(f"cannot read raw trainer log: {exc}")
    return {"passed": not problems, "reasons": problems}


def _graph_proof(root: Path, arm: str) -> dict:
    graph, error = _read_json(root / "native-graph-receipts.json")
    problems = [error] if error else []
    if graph is not None:
        if graph.get("schema") != "rl2-native-graph-receipts/v2":
            problems.append("unexpected graph receipt schema")
        if graph.get("selected_key") != [64, 0] or graph.get("region_graph_sha256") != GRAPH_SHA256:
            problems.append("graph receipt does not identify pinned B64 bucket")
        if graph.get("replay_window") != "after_callback_step_1":
            problems.append("graph receipt is not post-step-1")
        replicas = graph.get("replicas")
        expected = {str(i) for i in range(8)}
        if not isinstance(replicas, dict) or set(replicas) != expected:
            problems.append("graph replay evidence does not cover replicas 0..7")
        else:
            for rank in sorted(expected, key=int):
                row = replicas[rank]
                if (not isinstance(row, dict) or not _positive_int(row.get("pid"))
                        or not _positive_int(row.get("segments"))
                        or not _positive_int(row.get("successful_replay_count"))
                        or row.get("window") != "post_step1"):
                    problems.append(f"replica {rank} lacks successful post-step-1 graph replay evidence")
            if arm == "mxfp4":
                refit = graph.get("post_refit")
                if not isinstance(refit, dict):
                    problems.append("MXFP4 graph receipt lacks committed refit proof")
                else:
                    pids = refit.get("pids")
                    if (refit.get("rank_count") != 8 or refit.get("targets_per_rank") != 144
                            or not _positive_int(refit.get("generation"))
                            or not isinstance(pids, dict) or set(pids) != expected):
                        problems.append("MXFP4 refit proof is not one complete 144-target generation")
                    elif any(not isinstance(replicas[rank], dict)
                             or pids[rank] != replicas[rank].get("pid") for rank in expected):
                        problems.append("graph replay PIDs do not match committed MXFP4 refit workers")
            elif "post_refit" in graph:
                problems.append("BF16 reference unexpectedly reports native MXFP4 refit")
    return {"passed": not problems, "reasons": problems,
            "selected_key": [64, 0], "worker_count": 8 if not problems else None}


def _sampled_kl(root: Path, summary: dict | None) -> dict:
    problems: list[str] = []
    values: dict[str, float | None] = {}
    if summary is None:
        return {"passed": False, "limit": KL_LIMIT, "steps": values,
                "reasons": ["missing RL summary"]}
    definition = str(summary.get("kl_definition", ""))
    if "sampled" not in definition.lower() and "selected" not in definition.lower():
        problems.append("summary does not label KL as sampled-token KL")
    if summary.get("kl_abs_limit") != KL_LIMIT:
        problems.append("summary KL limit differs from 1e-3")
    rows = summary.get("steps")
    if (not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows)
            or [r.get("step") for r in rows] != [1, 2, 3]):
        problems.append("sampled KL requires exactly steps 1,2,3")
    else:
        for row in rows:
            step = str(row["step"])
            value = row.get("rollout_corr/kl")
            if not _finite_number(value):
                values[step] = None
                problems.append(f"step {step} lacks finite rollout_corr/kl")
                continue
            values[step] = float(value)
            within = abs(value) <= KL_LIMIT
            if row.get("kl_within_limit") is not within:
                problems.append(f"step {step} kl_within_limit marker disagrees with the value")
            if not within:
                problems.append(f"step {step} sampled-token |KL| exceeds 1e-3")
    return {"passed": not problems, "limit": KL_LIMIT, "steps": values,
            "definition": "signed, token-weighted sampled-token rollout-correction KL; not full-vocabulary KL",
            "reasons": problems}


def _parse_metadata(line: str) -> tuple[dict[str, str], str | None]:
    fields = {}
    for token in line.strip().split():
        if "=" not in token:
            return {}, f"malformed source metadata token {token!r}"
        key, value = token.split("=", 1)
        if not key or key in fields:
            return {}, f"duplicate or empty source metadata key {key!r}"
        fields[key] = value
    return fields, None


def _source_identity(root: Path, arm: str, terminal: dict | None, gate: Path | None) -> dict:
    problems: list[str] = []
    manifest_path = root / "source-and-policy.sha256"
    try:
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return {"passed": False, "reasons": [f"cannot read source-and-policy.sha256: {exc}"]}
    if len(lines) < 3:
        return {"passed": False, "reasons": ["source manifest is incomplete"]}
    metadata, error = _parse_metadata(lines[0])
    if error:
        problems.append(error)
    if not isinstance(metadata, dict):
        metadata = {}
    expected_precision = "mxfp4" if arm == "mxfp4" else "bf16bf16"
    for key, expected_value in (("precision", expected_precision), ("steps", "3"),
                                ("lumenrl", "Lumen-RL-final"), ("c1", "0"),
                                ("aligned_graph", "0"), ("static_dispatch", "0"),
                                ("reshard_after_forward", "true"), ("final", "1"),
                                ("graph_max", "64"), ("actor_hwq", "none"),
                                ("extra", ""), ("actor_profile_call", ""),
                                ("triton_cache_seed", "none"), ("sets", "none"),
                                ("capture_max", "32"), ("train_global_batch_size", "14"),
                                ("max_token_len_per_gpu", "5120")):
        if metadata.get(key) != expected_value:
            problems.append(f"source metadata {key}={metadata.get(key)!r}, expected {expected_value!r}")
    expected_config_arm = "mxfp4" if arm == "mxfp4" else "bf16"
    try:
        stdout = next(iter(sorted((root / "gates").glob("*/rl2step.stdout.log")))).read_text(
            encoding="utf-8", errors="replace")
        config_rows = CONFIG_RE.findall(stdout)
        if config_rows.count(expected_config_arm) != 1:
            problems.append("outer runner log lacks exactly one matching FINAL_CONFIG_VALID receipt")
    except (StopIteration, OSError):
        problems.append("outer runner log is missing")

    run_root_remote = str((terminal or {}).get("run_root", "")).rstrip("/")
    if not run_root_remote:
        problems.append("terminal receipt has no canonical run root")
    hashes: dict[str, str] = {}
    config_hash = None
    for line in lines[1:]:
        match = HASH_LINE_RE.fullmatch(line)
        if not match:
            problems.append(f"malformed source hash line: {line[:120]!r}")
            continue
        digest, label = match.group(1).lower(), match.group(2)
        prefix = run_root_remote + "/" if run_root_remote else "\0"
        if label.startswith(prefix):
            relative = label[len(prefix):]
            if relative == "train-config.yaml":
                if config_hash is not None:
                    problems.append("source manifest repeats the arm config hash")
                config_hash = digest
                continue
            label = "RUN_ROOT/" + relative
        if label in hashes:
            problems.append(f"duplicate canonical source label {label}")
        hashes[label] = digest
    if config_hash is None:
        problems.append("source manifest lacks the generated arm config hash")
    config_validation = {"passed": False, "runner_receipt": False,
                         "raw_config_hash_matches_source_manifest": False,
                         "base_sha256": None, "validator_sha256": None,
                         "host_execution": "not_verified"}
    config_path = root / "train-config.yaml"
    actual_config_hash = _file_sha256(config_path)
    config_validation["config_sha256"] = actual_config_hash
    if config_hash is not None and actual_config_hash == config_hash:
        config_validation["raw_config_hash_matches_source_manifest"] = True
    else:
        problems.append("raw train-config.yaml does not match its source-manifest hash")

    expected_config_arm = "mxfp4" if arm == "mxfp4" else "bf16"
    try:
        stdout_files = sorted((root / "gates").glob("*/rl2step.stdout.log"))
        if len(stdout_files) != 1:
            raise FileNotFoundError(f"expected one outer runner log, found {len(stdout_files)}")
        stdout = stdout_files[0].read_text(encoding="utf-8", errors="replace")
        config_rows = CONFIG_RE.findall(stdout)
        if config_rows.count(expected_config_arm) == 1 and len(config_rows) == 1:
            config_validation["runner_receipt"] = True
            config_validation["host_execution"] = "pinned_validator_receipt_in_outer_runner_log"
        else:
            problems.append("outer runner log lacks exactly one matching FINAL_CONFIG_VALID receipt")
    except (OSError, FileNotFoundError) as exc:
        problems.append(f"outer runner config-validation log is unavailable: {exc}")

    package_entries, package_problems = _parse_checksum_file(root / "SHA256SUMS")
    problems.extend(package_problems)
    package_manifest_hash = hashes.get("RUN_ROOT/SHA256SUMS")
    if _file_sha256(root / "SHA256SUMS") != package_manifest_hash:
        problems.append("staged SHA256SUMS bytes differ from the run source-manifest hash")
    for relative, expected_hash in package_entries.items():
        actual_hash = _file_sha256(root / relative)
        if actual_hash != expected_hash:
            problems.append(f"staged package member hash mismatch: {relative}")
    for label, expected_hash in hashes.items():
        if not label.startswith("RUN_ROOT/"):
            continue
        relative = label.removeprefix("RUN_ROOT/")
        if relative in {"train-config.yaml", "SHA256SUMS"}:
            continue
        if package_entries.get(relative) != expected_hash:
            problems.append(f"source-manifest hash is not pinned by SHA256SUMS: {relative}")

    repair, repair_error = _read_json(root / "DEPLOYMENT_REPAIR.json")
    if repair_error:
        problems.append(repair_error)
    if _file_sha256(root / "DEPLOYMENT_REPAIR.json") != hashes.get("RUN_ROOT/DEPLOYMENT_REPAIR.json"):
        problems.append("deployment repair receipt differs from the run source-manifest hash")
    native_names = set(OVERLAY_PINS)
    native_overlay_labels = {
        f"RUN_ROOT/overlay/lumenrl/engine/inference/atom_patch/{name}" for name in native_names
    }
    present_native_labels = set(hashes) & native_overlay_labels
    if arm == "mxfp4" and present_native_labels != native_overlay_labels:
        problems.append("MXFP4 source manifest must contain exactly the three approved native overlay hashes")
    if arm == "bf16bf16" and present_native_labels:
        problems.append("BF16 source manifest unexpectedly contains native-only overlay hashes")
    native_overlay_hashes = {}
    for name, expected_hash in OVERLAY_PINS.items():
        relative = f"overlay/lumenrl/engine/inference/atom_patch/{name}"
        if package_entries.get(relative) != expected_hash:
            problems.append(f"package manifest does not pin the approved overlay {name}")
        if arm == "mxfp4":
            observed = hashes.get(f"RUN_ROOT/{relative}")
            native_overlay_hashes[name] = observed
            if observed != expected_hash:
                problems.append(f"MXFP4 source hash differs from the approved overlay {name}")

    if repair is not None:
        source_files = repair.get("source_files")
        merged_files = repair.get("merged_files")
        new_modules = {"native_mxfp4_preflight.py", "native_aiter_import_compat.py"}
        if (repair.get("model_overlay_bytes_changed") is not False
                or repair.get("original_source_modified") is not False):
            problems.append("deployment receipt does not attest unchanged model/source bytes")
        if repair.get("original_runner_sha256") != ORIGINAL_RUNNER_SHA256:
            problems.append("deployment receipt original runner pin differs")
        repaired_runner = repair.get("repaired_runner_sha256")
        if (not isinstance(source_files, dict) or not isinstance(merged_files, dict)
                or len(source_files) != 12 or len(merged_files) != 14):
            problems.append("deployment receipt must describe 12 base and 14 merged atom_patch files")
        else:
            safe = all(isinstance(rel, str) and not Path(rel).is_absolute()
                       and ".." not in Path(rel).parts and _is_sha256(value)
                       for rel, value in (source_files | merged_files).items())
            if not safe:
                problems.append("deployment receipt has unsafe paths or malformed hashes")
            expected_merged_names = set(source_files) | new_modules
            if (set(merged_files) != expected_merged_names
                    or any(name in source_files for name in new_modules)):
                problems.append("merged atom_patch inventory differs from the expected 12+2 file set")
            if source_files.get("refit_main.py") != BASE_REFIT_SHA256:
                problems.append("base refit_main.py hash differs from rack65 source pin")
            actual_merged: dict[str, str] = {}
            merged_root = root / "merged-atom-patch"
            for path in sorted(merged_root.rglob("*")) if merged_root.exists() else []:
                if path.is_symlink():
                    problems.append(f"merged atom_patch contains symlink: {path.relative_to(merged_root)}")
                elif path.is_file():
                    actual_merged[path.relative_to(merged_root).as_posix()] = _file_sha256(path) or ""
            if actual_merged != merged_files:
                problems.append("local merged atom_patch bytes/inventory differ from deployment receipt")
            for relative, base_hash in source_files.items():
                if relative != "refit_main.py" and merged_files.get(relative) != base_hash:
                    problems.append(f"unmodified atom_patch source changed in merged tree: {relative}")
            for name, approved_hash in OVERLAY_PINS.items():
                if merged_files.get(name) != approved_hash:
                    problems.append(f"merged atom_patch does not contain approved {name}")
                if package_entries.get(f"merged-atom-patch/{name}") != approved_hash:
                    problems.append(f"SHA256SUMS does not pin merged {name}")
        if repaired_runner != package_entries.get("run_native_mxfp4_final3_rack65.sh"):
            problems.append("deployment receipt repaired-runner hash differs from package manifest")
        if hashes.get("RUN_ROOT/run_native_mxfp4_final3_rack65.sh") != repaired_runner:
            problems.append("run source manifest repaired-runner hash differs from deployment receipt")

    base_hash = _file_sha256(root / "final-base-longrun.yaml")
    validator_hash = _file_sha256(root / "rl2_validate_final_config.py")
    config_validation["base_sha256"] = base_hash
    config_validation["validator_sha256"] = validator_hash
    if (base_hash != BASE_CONFIG_SHA256
            or package_entries.get("final-base-longrun.yaml") != BASE_CONFIG_SHA256
            or hashes.get("RUN_ROOT/final-base-longrun.yaml") != BASE_CONFIG_SHA256):
        problems.append("FINAL base YAML does not match the frozen base pin")
    if (validator_hash != CONFIG_VALIDATOR_SHA256
            or package_entries.get("rl2_validate_final_config.py") != CONFIG_VALIDATOR_SHA256
            or hashes.get("RUN_ROOT/rl2_validate_final_config.py") != CONFIG_VALIDATOR_SHA256):
        problems.append("FINAL config validator does not match its frozen pin")
    config_validation["passed"] = (config_validation["runner_receipt"]
                                    and config_validation["raw_config_hash_matches_source_manifest"]
                                    and not any("FINAL base YAML" in p or "FINAL config validator" in p
                                                or "train-config.yaml" in p for p in problems))
    config_validation["local_independent_revalidation"] = (
        "not_run_local_yaml_unavailable" if importlib.util.find_spec("yaml") is None else "not_run")
    terminal_hashes = {}
    if terminal is not None:
        terminal_hashes = {"launcher_sha256": terminal.get("launcher_sha256"),
                           "runtime_tree_sha256": terminal.get("runtime_tree_sha256"),
                           "image_id": terminal.get("image_id")}
        if terminal_hashes["runtime_tree_sha256"] != RUNTIME_TREE_SHA256:
            problems.append("runtime tree is not the pinned rack65 runtime")
        if terminal_hashes["image_id"] != IMAGE_ID:
            problems.append("terminal image identity differs from pinned image")
    if gate is not None:
        for name, value in (("launcher.sha256", terminal_hashes.get("launcher_sha256")),
                            ("runtime-tree.sha256", terminal_hashes.get("runtime_tree_sha256"))):
            try:
                actual = (gate / name).read_text(encoding="utf-8").strip()
                if actual != value:
                    problems.append(f"{name} does not match terminal identity")
            except OSError:
                problems.append(f"missing {name}")
    shared_hashes = {label: digest for label, digest in hashes.items()
                     if label != "RUN_ROOT/train-config.yaml" and label not in native_overlay_labels}
    return {"passed": not problems, "reasons": problems, "metadata": metadata,
            "canonical_file_count": len(shared_hashes), "hashes": hashes,
            "shared_hashes": shared_hashes, "native_overlay_hashes": native_overlay_hashes,
            "config_validation": config_validation,
            "terminal_hashes": terminal_hashes}


def _raw_rollouts(root: Path) -> dict:
    path = root / "train.log"
    problems: list[str] = []
    requests: dict[int, dict[str, int]] = {}
    generated_groups: dict[int, int] = {}
    pending = {"requests": 0, "output_tokens": 0, "input_tokens": 0}
    eval_active = False
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return {"passed": False, "reasons": [f"cannot read raw trainer log: {exc}"],
                "steps": {}, "trailing_pending": None}
    for line in lines:
        ev = EVAL_START_RE.search(line)
        if ev:
            eval_active = True
        done = FINISHED_RE.search(line)
        if done and not eval_active:
            pending["requests"] += 1
            pending["input_tokens"] += int(done.group(2))
            pending["output_tokens"] += int(done.group(3))
        filt = FILTER_RE.search(line)
        if filt:
            # The filter log step precedes the trainer update by one.
            update_step = int(filt.group(1)) + 1
            generated_groups[update_step] = generated_groups.get(update_step, 0) + int(filt.group(4))
        eval_cb = EVAL_CB_RE.search(line)
        if eval_cb:
            eval_active = False
        cb = CALLBACK_RE.search(line)
        if cb:
            step = int(cb.group(1))
            requests[step] = pending
            pending = {"requests": 0, "output_tokens": 0, "input_tokens": 0}
            eval_active = False
    for step in (2, 3):
        got = requests.get(step)
        groups = generated_groups.get(step)
        if got is None:
            problems.append(f"raw log has no completed rollout window for step {step}")
        if not _positive_int(groups):
            problems.append(f"raw log lacks filter-generated groups for step {step}")
        elif got is not None and got["requests"] != groups * GENERATIONS_PER_GROUP:
            problems.append(
                f"step {step} raw request count {got['requests']} != {groups} generated groups × 16"
            )
    return {"passed": not problems, "reasons": problems,
            "steps": {str(step): requests[step] for step in (2, 3) if step in requests},
            "generated_groups": {str(step): generated_groups.get(step) for step in (2, 3)},
            "generations_per_group": GENERATIONS_PER_GROUP,
            "trailing_pending": pending}


def _speed_run(summary: dict | None, raw: dict) -> dict:
    problems: list[str] = []
    if summary is None:
        return {"passed": False, "reasons": ["missing RL summary"], "output_tokens": None,
                "generation_seconds": None, "tokens_per_second": None, "steps": {}}
    if not raw.get("passed"):
        problems.extend(f"raw rollout accounting: {reason}" for reason in raw.get("reasons", []))
    summary_rows = summary.get("steps")
    if not isinstance(summary_rows, list):
        summary_rows = []
        problems.append("summary steps are missing")
    rows = {row.get("step"): row for row in summary_rows if isinstance(row, dict)}
    step_data = {}
    raw_steps = raw.get("steps", {})
    for step in (2, 3):
        row = rows.get(step)
        actual = raw_steps.get(str(step))
        if row is None or actual is None:
            problems.append(f"step {step} lacks summary or raw rollout data")
            continue
        tokens = actual.get("output_tokens")
        generation = row.get("rollout_gen_s")
        if not _positive_int(tokens):
            problems.append(f"step {step} raw completed output token count is missing or non-positive")
        if not _finite_number(generation) or generation <= 0:
            problems.append(f"step {step} generation time is missing or non-positive")
        if row.get("rollout_output_tokens") != tokens:
            problems.append(f"step {step} raw output tokens disagree with rl2-summary.json")
        if row.get("rollout_requests") != actual.get("requests"):
            problems.append(f"step {step} raw request count disagrees with rl2-summary.json")
        groups = raw.get("generated_groups", {}).get(str(step))
        if row.get("filter_generated_groups") != groups:
            problems.append(f"step {step} filter-generated group count disagrees with rl2-summary.json")
        if row.get("generations_per_group") != GENERATIONS_PER_GROUP:
            problems.append(f"step {step} summary generations_per_group is not exactly 16")
        step_data[str(step)] = {"output_tokens": tokens, "generation_seconds": generation}
    if problems or set(step_data) != {"2", "3"}:
        return {"passed": False, "reasons": problems, "output_tokens": None,
                "generation_seconds": None, "tokens_per_second": None, "steps": step_data}
    total_tokens = sum(step_data[str(s)]["output_tokens"] for s in (2, 3))
    total_seconds = sum(step_data[str(s)]["generation_seconds"] for s in (2, 3))
    return {"passed": True, "reasons": [], "steps": step_data,
            "output_tokens": total_tokens, "generation_seconds": total_seconds,
            "tokens_per_second": total_tokens / total_seconds,
            "numerator_source": "raw FINISHED_RE output-token counts for completed rollout requests",
            "denominator_source": "sum of rollout_gen_s for training steps 2 and 3",
            "excluded_steps": [1]}


def compare_runs(mxfp4_root: Path, bf16_root: Path) -> dict:
    roots = {"mxfp4": Path(mxfp4_root).resolve(), "bf16bf16": Path(bf16_root).resolve()}
    contexts = {}
    for arm, root in roots.items():
        summary, summary_error = _read_json(root / "rl2-summary.json")
        receipt, gate, gate_errors = _exit_receipt(root)
        lifecycle = _lifecycle(root, arm, summary, receipt, gate)
        lifecycle["reasons"] = gate_errors + lifecycle["reasons"]
        lifecycle["passed"] = not lifecycle["reasons"]
        graph = _graph_proof(root, arm)
        kl = _sampled_kl(root, summary)
        raw = _raw_rollouts(root)
        speed = _speed_run(summary, raw)
        if summary_error:
            lifecycle["passed"] = False
            lifecycle["reasons"].insert(0, summary_error)
        identity = _source_identity(root, arm, receipt, gate)
        contexts[arm] = {"root": str(root), "summary": summary, "receipt": receipt,
                         "gate": gate, "lifecycle": lifecycle, "graph": graph, "kl": kl,
                         "raw": raw, "speed": speed, "identity": identity}

    mx_id = contexts["mxfp4"]["identity"]
    bf_id = contexts["bf16bf16"]["identity"]
    identity_reasons = []
    if not mx_id["passed"]:
        identity_reasons.extend(f"MXFP4: {reason}" for reason in mx_id["reasons"])
    if not bf_id["passed"]:
        identity_reasons.extend(f"BF16: {reason}" for reason in bf_id["reasons"])
    mx_meta = mx_id.get("metadata", {})
    bf_meta = bf_id.get("metadata", {})
    allowed_metadata_differences = {"precision", "timeout_s", "actor_update_timeout_s"}
    if set(mx_meta) != set(bf_meta):
        identity_reasons.append("source metadata keys differ")
    for key in sorted(set(mx_meta) & set(bf_meta) - allowed_metadata_differences):
        if mx_meta[key] != bf_meta[key]:
            identity_reasons.append(f"non-arm source metadata differs for {key}")
    mx_hashes = mx_id.get("shared_hashes", {})
    bf_hashes = bf_id.get("shared_hashes", {})
    if mx_hashes != bf_hashes:
        identity_reasons.append("canonical source/deployment hashes differ")
    for key in ("launcher_sha256", "runtime_tree_sha256", "image_id", "kfd_helper_sha256"):
        if mx_id.get("terminal_hashes", {}).get(key) != bf_id.get("terminal_hashes", {}).get(key):
            identity_reasons.append(f"terminal {key} differs between arms")
    host_names = []
    for arm in ("mxfp4", "bf16bf16"):
        gate = contexts[arm]["gate"]
        kfd, error = _read_json(gate / "kfd-preflight.json") if gate else (None, "missing gate directory")
        host_names.append(kfd.get("host") if kfd else None)
        if error:
            identity_reasons.append(f"{arm} KFD host identity missing")
    if host_names[0] != host_names[1] or not host_names[0]:
        identity_reasons.append("A/B KFD hosts differ or are missing")
    identity = {"passed": not identity_reasons, "reasons": identity_reasons,
                "canonical_hash_count": len(mx_hashes),
                "allowed_metadata_differences": sorted(allowed_metadata_differences),
                "launcher_sha256": mx_id.get("terminal_hashes", {}).get("launcher_sha256"),
                "runtime_tree_sha256": mx_id.get("terminal_hashes", {}).get("runtime_tree_sha256"),
                "individually_validated_not_cross_compared": {
                    "arm_config": "raw train-config.yaml hash matches its source-manifest entry",
                    "native_mxfp4_overlays": mx_id.get("native_overlay_hashes", {}),
                },
                "launcher_metadata_note": (
                    "train_global_batch_size and max_token_len_per_gpu in the source header are launcher "
                    "provenance fields; effective values come from the hash-bound train-config.yaml "
                    "and its frozen validator receipt"
                ),
                "config_validation": {
                    "mxfp4": mx_id.get("config_validation"),
                    "bf16bf16": bf_id.get("config_validation"),
                    "local_semantic_rerun": "not_run; frozen host validator receipt and raw config hash are verified",
                },
                "host": host_names[0]}

    mx_speed = contexts["mxfp4"]["speed"]
    bf_speed = contexts["bf16bf16"]["speed"]
    speed_reasons = []
    if not mx_speed["passed"]:
        speed_reasons.extend(f"MXFP4: {reason}" for reason in mx_speed["reasons"])
    if not bf_speed["passed"]:
        speed_reasons.extend(f"BF16: {reason}" for reason in bf_speed["reasons"])
    ratio = None
    if mx_speed["passed"] and bf_speed["passed"]:
        base_rate = bf_speed["tokens_per_second"]
        if base_rate <= 0:
            speed_reasons.append("BF16 weighted rollout rate is non-positive")
        else:
            ratio = mx_speed["tokens_per_second"] / base_rate
            if ratio < SPEEDUP_LIMIT:
                speed_reasons.append(f"speedup {ratio:.6f} is below {SPEEDUP_LIMIT:.2f}x")
    speed = {"passed": not speed_reasons and ratio is not None,
             "minimum_ratio": SPEEDUP_LIMIT, "ratio": ratio, "mxfp4": mx_speed,
             "bf16bf16": bf_speed, "reasons": speed_reasons}

    lifecycle = {arm: contexts[arm]["lifecycle"] for arm in roots}
    graph = {arm: contexts[arm]["graph"] for arm in roots}
    kl = {arm: contexts[arm]["kl"] for arm in roots}
    run_complete = all(item["passed"] for item in lifecycle.values())
    graph_proven = all(item["passed"] for item in graph.values())
    kl_passed = all(item["passed"] for item in kl.values())
    performance_accepted = run_complete and graph_proven and identity["passed"] and speed["passed"]
    full_acceptance = performance_accepted and kl_passed
    return {
        "schema": "native-final3-local-acceptance/v1",
        "overall_accepted": full_acceptance,
        "performance_candidate_accepted": performance_accepted,
        "lifecycle": lifecycle,
        "graph_proof": graph,
        "sampled_token_kl": {"limit": KL_LIMIT, "mxfp4": kl["mxfp4"], "bf16bf16": kl["bf16bf16"]},
        "full_vocabulary_kl": {"status": "not_measured",
                                "reason": "This run summary contains sampled-token KL, not full-vocabulary logits."},
        "identity": identity,
        "speed": speed,
        "raw_rollout_accounting": {arm: contexts[arm]["raw"] for arm in roots},
        "notes": ["Speed uses raw completed rollout output tokens for steps 2-3 divided by summed rollout_gen_s.",
                  "Step 1 is excluded as warmup.",
                  "Unassigned trailing requests are reported separately and are not added to a training step.",
                  "No full-vocabulary accuracy claim is made."],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mxfp4_run_root", type=Path)
    parser.add_argument("bf16_run_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = compare_runs(args.mxfp4_run_root, args.bf16_run_root)
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        if args.output.exists():
            parser.error(f"refusing to overwrite {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["overall_accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
