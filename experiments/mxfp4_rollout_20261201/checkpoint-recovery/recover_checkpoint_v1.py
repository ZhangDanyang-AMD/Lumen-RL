#!/usr/bin/env python3
"""Recover CPU checkpoint verification for the one pinned SMCI v11 exit-10 case.

This tool never edits the training run. It accepts only the recorded rank-00
snapshot-inventory permission failure, validates step-50 checkpoint contents
with the frozen v11 verifier, and writes a separate report outside the run.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


RUN_ID_EXPECTED = "bf16-final50-smci-v11-20261201"
RUN_ROOT_EXPECTED = "/data2/xdai/bf16-final50-resume-20261201/results/run-bf16-final50-smci-v11-20261201"
RUN_ROOT_NAME_EXPECTED = "run-bf16-final50-smci-v11-20261201"
IMAGE_ID_EXPECTED = "sha256:03f01e2ac1e94913e448025fa866f4925e34002a269878779e434bc793215e7f"
RUN_ROOT_FROM_DIAGNOSTIC = f"{RUN_ROOT_EXPECTED}/diag/latest/rank-00/latest_update.pt"
DIAGNOSTIC_SHA256 = "f36baabe32481748c86a5f2091aa8ba00da29a30606453aecba123d1aef3a0db"
OBSERVATION_SHA256 = "a4b3b42d43ae9b3f185121e1b4d5365ed5ac0ce64dc26b777e202b5e536022a8"
RECOVERY_OUTPUT_ROOT_EXPECTED = "/data2/xdai/bf16-final50-resume-20261201/results/v11-postexit-cpu-recovery-20261201"
RECOVERY_SOURCE_PINS = {
    "smci_v10_snapshot_inventory.py": "301914418154c2303aaa25d491a5d32a228d87531e9de6fa5a8bced656dadf4b",
    "rl2_summarize.py": "bb8123722fa4766b235ca96bc0c7ed50ab2515a753eaba2550fc65a79b733ef2",
}
POSTEXIT_EVIDENCE_HASHES = {
    "inventory-receipt.json": "6be5223e131233e9be164d1b38cfbccb910715603fd34730f9282ea1274e081a",
    "inventory.log": "9fa2e4dddc842b43937c30143fab084c11602c25fe0822a91bbb278595ba71f2",
    "summary-receipt.json": "ba44eaf71db4349767bdd6ab9fd12727e408bbf6ccb979522e029fe5be422673",
    "rl2-summary.rebuilt.json": "99972481115a027e865ef13e45361e1e694bacc164502f7c223cfd4477c2b02a",
    "recovery-host-receipt.json": "c18e3c7b983fd2a4394972c8065c1c10dfc4194252911d99e603c8a33733cc83",
    "inventory-inspect.json": "3a97ccefd3304af166f3e26e034283168d910d88cea1ea27e08c913a358a1db5",
    "summary-inspect.json": "6e2baa874bc2c73cce6337af81a406f43b450824003725a3cfd1d1bb0768d499",
}
REPORT_NAME = "smci-v11-independent-checkpoint-recovery-v1.json"
STEP = 50
WORLD_SIZE = 8
EXPECTED_IDLE_GATE_NAMES = {
    "gpu-idle-before.json",
    "gpu-idle-after-exit.json",
    "gpu-idle-before-training.json",
    "gpu-idle-after-kfd.json",
    "gpu-idle-after-training-settled.json",
}
EXPECTED_ERROR_MARKERS = {
    "Traceback (most recent call last)": 0,
    "HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION": 0,
    "FINAL50_DOCKER_EXIT": 0,
    "RuntimeError:": 0,
}
EXPECTED_CHECKPOINT_PATHS = {
    "checkpoint_50.pt",
    *{
        f"actor/{kind}_world_size_8_rank_{rank}.pt"
        for rank in range(WORLD_SIZE)
        for kind in ("model", "optim", "extra_state")
    },
}


_REFERENCE_PATH = Path(__file__).with_name("verify_checkpoint_v11_reference.py")
_REFERENCE_SPEC = importlib.util.spec_from_file_location("verify_checkpoint_v11_reference", _REFERENCE_PATH)
if _REFERENCE_SPEC is None or _REFERENCE_SPEC.loader is None:
    raise RuntimeError(f"cannot load frozen v11 verifier reference: {_REFERENCE_PATH}")
v11 = importlib.util.module_from_spec(_REFERENCE_SPEC)
_REFERENCE_SPEC.loader.exec_module(v11)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _read_pinned_json(path: Path, label: str, expected_sha256: str) -> tuple[dict[str, Any], str]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular non-symlink file")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"{label} SHA-256 does not match the pinned post-exit evidence")
    return _read_json(path, label), actual


def _as_json_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be embedded as JSON text")
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} embedded JSON is invalid") from exc
    if not isinstance(decoded, dict):
        raise ValueError(f"{label} embedded JSON must be an object")
    return decoded


def _validate_checkpoint_inventory(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) != len(EXPECTED_CHECKPOINT_PATHS):
        raise ValueError("diagnostic checkpoint inventory must contain exactly the 25 expected files")
    rows: dict[str, dict[str, Any]] = {}
    for row in value:
        if not isinstance(row, dict):
            raise ValueError("diagnostic checkpoint inventory contains a malformed row")
        relative = row.get("path")
        size = row.get("size")
        mode = row.get("mode")
        if (
            not isinstance(relative, str)
            or relative in rows
            or type(size) is not int
            or size <= 0
            or mode != "0o644"
        ):
            raise ValueError("diagnostic checkpoint inventory contains an invalid path, size, or mode")
        rows[relative] = row
    if set(rows) != EXPECTED_CHECKPOINT_PATHS:
        raise ValueError("diagnostic checkpoint inventory path set differs from the exact step-50 layout")
    return [rows[name] for name in sorted(rows)]


def validate_failure_evidence(
    run_root: Path,
    diagnostic_path: Path,
    observation_path: Path,
) -> dict[str, Any]:
    """Validate the one byte-pinned recovery exception; all other exits fail closed."""
    root = Path(run_root).resolve(strict=True)
    if not root.is_dir() or root.name != RUN_ROOT_NAME_EXPECTED or str(root) != RUN_ROOT_EXPECTED:
        raise ValueError(f"run root must be the pinned v11 directory: {RUN_ROOT_EXPECTED}")

    diagnostic, diagnostic_hash = _read_pinned_json(
        Path(diagnostic_path), "post-exit diagnostic", DIAGNOSTIC_SHA256,
    )
    observation, observation_hash = _read_pinned_json(
        Path(observation_path), "post-exit observation", OBSERVATION_SHA256,
    )
    status = _as_json_object(diagnostic.get("run-status.json"), "diagnostic run-status.json")
    wrapper = _as_json_object(diagnostic.get("wrapper-exit.json"), "diagnostic wrapper-exit.json")
    try:
        live_status = _read_json(root / "run-status.json", "run-status.json")
        live_wrapper = _read_json(root / "wrapper-exit.json", "wrapper-exit.json")
    except OSError as exc:
        raise ValueError(f"cannot read original run status receipts: {exc}") from exc
    if status != live_status or wrapper != live_wrapper:
        raise ValueError("pinned diagnostics and original run status receipts differ")
    observed_status = observation.get("run-status.json")
    observed_wrapper = observation.get("wrapper-exit.json")
    if not isinstance(observed_status, dict) or not isinstance(observed_wrapper, dict):
        raise ValueError("post-exit observation lacks the status receipts")
    if any(observed_status.get(key) != status.get(key) for key in (
        "exit_code", "snapshot_inventory_exit", "run_id", "image",
    )):
        raise ValueError("post-exit observation and run status disagree")
    if observed_wrapper != wrapper:
        raise ValueError("post-exit observation and wrapper exit receipt disagree")

    if (
        status.get("run_id") != RUN_ID_EXPECTED
        or status.get("image") != IMAGE_ID_EXPECTED
        or type(status.get("exit_code")) is not int
        or status.get("exit_code") != 10
        or type(status.get("snapshot_inventory_exit")) is not int
        or status.get("snapshot_inventory_exit") != 1
    ):
        raise ValueError("recovery is permitted only for the pinned exit-10 case with inventory exit 1")
    if (
        wrapper.get("exit_code") != 10
        or wrapper.get("cleanup_checked") is not True
        or wrapper.get("numa_changed") is not False
    ):
        raise ValueError("wrapper cleanup and NUMA receipts do not satisfy the recovery gate")

    stdout = diagnostic.get("snapshot-inventory.stdout")
    expected_error = (
        f"PermissionError: [Errno 13] Permission denied: '{RUN_ROOT_FROM_DIAGNOSTIC}'"
    )
    if (
        not isinstance(stdout, str)
        or stdout.count("PermissionError:") != 1
        or expected_error not in stdout
        or "snapshot.is_file()" not in stdout
        or stdout.count("PermissionError:") != stdout.count("Permission denied:")
    ):
        raise ValueError("snapshot inventory error does not match the exact rank-00 permission failure")
    if diagnostic.get("snapshot-inventory.json") is not None or diagnostic.get("rl2-summary.json") is not None:
        raise ValueError("diagnostic evidence must show inventory and summary were not written")

    completion_lines = diagnostic.get("completion_lines")
    if not isinstance(completion_lines, list) or not any(
        f"/ckpt/global_step_{STEP}/checkpoint_{STEP}.pt (step={STEP})" in line
        for line in completion_lines if isinstance(line, str)
    ) or not any(
        f"/ckpt/global_step_{STEP} (global_step={STEP})" in line
        for line in completion_lines if isinstance(line, str)
    ):
        raise ValueError("diagnostic does not contain both step-50 checkpoint save markers")
    checkpoint_inventory = _validate_checkpoint_inventory(diagnostic.get("checkpoint_inventory"))

    if (
        observation.get("run_root") != RUN_ROOT_EXPECTED
        or observation.get("run_root_exists") is not True
        or observation.get("owned_wrapper_live") is not False
        or observation.get("log_window_complete") is not True
        or observation.get("completed_steps_in_log_window") != STEP
        or observation.get("checkpoint_children") != ["latest_checkpointed_iteration.txt", "global_step_50"]
    ):
        raise ValueError("post-exit observation does not bind a settled 50-step checkpoint run")
    phases = observation.get("latest_actor_phases")
    if not isinstance(phases, dict) or set(phases) != {str(rank) for rank in range(WORLD_SIZE)}:
        raise ValueError("post-exit observation does not list all eight actors at update 50")
    for rank in range(WORLD_SIZE):
        phase = phases[str(rank)]
        if not isinstance(phase, dict) or (
            phase.get("rank") != rank or phase.get("phase") != "update_done" or phase.get("sequence") != STEP
        ):
            raise ValueError("post-exit observation does not list all eight actors at update 50")
    if observation.get("error_marker_counts") != EXPECTED_ERROR_MARKERS:
        raise ValueError("post-exit observation records training error markers")
    gates = observation.get("idle_gates")
    if not isinstance(gates, dict) or not EXPECTED_IDLE_GATE_NAMES.issubset(gates):
        raise ValueError("post-exit observation lacks required idle gate receipts")
    for name in EXPECTED_IDLE_GATE_NAMES:
        gate = gates[name]
        if not isinstance(gate, dict) or (
            gate.get("status") != "pass" or gate.get("sample_count") != 3 or gate.get("world_size") != WORLD_SIZE
        ):
            raise ValueError("post-exit idle gate did not pass for the eight-device host")

    return {
        "recovery_reason": "snapshot_inventory_rank00_permission_denied",
        "runner_final_exit_code": 10,
        "snapshot_inventory_exit": 1,
        "run_status_sha256": sha256_file(root / "run-status.json"),
        "wrapper_exit_sha256": sha256_file(root / "wrapper-exit.json"),
        "diagnostic_sha256": diagnostic_hash,
        "observation_sha256": observation_hash,
        "original_inventory_stdout_sha256": hashlib.sha256(stdout.encode("utf-8")).hexdigest(),
        "checkpoint_inventory": checkpoint_inventory,
        "step50_actor_updates_observed": True,
        "checkpoint_save_markers_observed": True,
        "idle_gates": sorted(EXPECTED_IDLE_GATE_NAMES),
    }


def _safe_run_file(root: Path, relative: str) -> Path:
    path = root / Path(relative)
    if path.is_symlink():
        raise ValueError(f"refusing checkpoint symlink: {relative}")
    resolved = path.resolve(strict=True)
    if root not in resolved.parents or not resolved.is_file():
        raise ValueError(f"checkpoint path is missing or escapes run root: {relative}")
    return resolved


def _require_cpu_isolation() -> None:
    if os.name != "posix" or not hasattr(os, "geteuid") or os.geteuid() != 0:
        raise ValueError("real checkpoint recovery must run as root inside the isolated CPU container")
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        if os.environ.get(key) not in {"", "-1"}:
            raise ValueError(f"{key} must be explicitly empty or -1 in the CPU-only recovery container")
    for device in (Path("/dev/kfd"), Path("/dev/dri")):
        if device.exists():
            raise ValueError(f"GPU device path must not be present in the CPU-only recovery container: {device}")


def _read_inspect(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label}: {exc}") from exc
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain one Docker inspect object")
    return value


def _validate_rebuilt_summary(summary: dict[str, Any]) -> dict[str, Any]:
    steps = summary.get("steps")
    if (
        summary.get("status") != "RL_SHORT_RUN_VALID"
        or summary.get("requested_steps") != STEP
        or not isinstance(steps, list)
        or [row.get("step") if isinstance(row, dict) else None for row in steps] != list(range(1, STEP + 1))
    ):
        raise ValueError("rebuilt post-exit summary must contain exactly one ordered callback for each step 1..50")
    markers = summary.get("markers")
    if not isinstance(markers, dict) or markers.get("tracebacks") != 0 or markers.get("aligned_graph_errors") != 0:
        raise ValueError("rebuilt summary reports training tracebacks or aligned-graph errors")
    kl_flags = [row.get("kl_within_limit") if isinstance(row, dict) else None for row in steps]
    if any(type(flag) is not bool for flag in kl_flags):
        raise ValueError("rebuilt summary lacks a Boolean KL-threshold result for every step")
    if summary.get("all_steps_kl_within_limit") is not all(kl_flags) or summary.get("all_steps_kl_within_limit") is not False:
        raise ValueError("rebuilt summary must preserve its recorded failed KL threshold result")
    if type(summary.get("kl_abs_limit")) not in (int, float) or summary["kl_abs_limit"] != 0.001:
        raise ValueError("rebuilt summary KL threshold differs from the pinned 0.001 limit")
    validations = summary.get("validations")
    validation_steps = [
        row.get("trainer_step") if isinstance(row, dict) else None for row in validations
    ] if isinstance(validations, list) else None
    callback_steps = [
        row.get("callback_step") if isinstance(row, dict) else None for row in validations
    ] if isinstance(validations, list) else None
    if validation_steps != [10, 20, 30, 40, 50] or callback_steps != validation_steps:
        raise ValueError("rebuilt summary lacks the five expected 10-step validation checkpoints")
    return {
        "status": summary["status"],
        "requested_steps": summary["requested_steps"],
        "step_count": len(steps),
        "validation_steps": [10, 20, 30, 40, 50],
        "all_steps_kl_within_limit": False,
        "kl_abs_limit": summary["kl_abs_limit"],
        "kl_qualification": False,
        "kl_qualification_reason": (
            "The rebuilt short-run summary reports at least one measured step outside its 0.001 threshold; "
            "it is retained as evidence and is not a checkpoint-content rejection criterion."
        ),
        "tracebacks": 0,
        "aligned_graph_errors": 0,
    }


def _validate_inventory_stdout(path: Path) -> dict[str, Any]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise ValueError(f"cannot read root inventory stdout: {exc}") from exc
    candidates = [line for line in lines if line.strip()]
    if not candidates:
        raise ValueError("root inventory stdout is empty")
    try:
        value = json.loads(candidates[-1])
    except json.JSONDecodeError as exc:
        raise ValueError("root inventory stdout does not end in a JSON receipt") from exc
    if not isinstance(value, dict) or (
        value.get("status") != "pass"
        or value.get("rank_snapshot_count") != WORLD_SIZE
        or value.get("latest_sequence_by_rank") != [STEP] * WORLD_SIZE
        or value.get("errors") != []
        or value.get("output") != "/out/snapshot-inventory.root.json"
    ):
        raise ValueError("root inventory stdout does not attest eight step-50 snapshots")
    return value


def _validate_full_inventory_json(path: Path) -> dict[str, Any]:
    inventory = v11._read_json(path, "root snapshot inventory")
    if (
        inventory.get("status") != "pass"
        or inventory.get("world_size") != WORLD_SIZE
        or inventory.get("errors") != []
        or inventory.get("payload_policy") != "opaque SHA-256 only; no torch.load or tensor/token value decoding"
        or inventory.get("run_root") != RUN_ROOT_EXPECTED
        or inventory.get("snapshot_root") != f"{RUN_ROOT_EXPECTED}/diag/latest"
        or inventory.get("training_log") != f"{RUN_ROOT_EXPECTED}/train.log"
        or inventory.get("latest_sequence_by_rank") != [STEP] * WORLD_SIZE
        or inventory.get("orphan_temporary_files") != []
    ):
        raise ValueError("root snapshot inventory JSON does not attest the pinned eight-rank snapshot set")
    rows = inventory.get("rank_snapshots")
    if not isinstance(rows, list) or len(rows) != WORLD_SIZE:
        raise ValueError("root snapshot inventory must contain exactly eight rank rows")
    by_rank: dict[int, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("root snapshot inventory has a malformed rank row")
        rank = row.get("rank")
        if type(rank) is not int or rank < 0 or rank >= WORLD_SIZE or rank in by_rank:
            raise ValueError("root snapshot inventory has duplicate or invalid ranks")
        expected_relative = f"diag/latest/rank-{rank:02d}/latest_update.pt"
        if (
            row.get("path") != expected_relative
            or type(row.get("size_bytes")) is not int or row["size_bytes"] <= 0
            or re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256", ""))) is None
            or type(row.get("event_count")) is not int or row["event_count"] < 1
            or row.get("file_mode_octal") != "0o600"
            or row.get("directory_mode_octal") != "0o700"
            or row.get("latest_sequence") != STEP
            or row.get("latest_event_size_bytes") != row.get("size_bytes")
        ):
            raise ValueError(f"root snapshot inventory row {rank} violates the v11 snapshot contract")
        by_rank[rank] = row
    if set(by_rank) != set(range(WORLD_SIZE)):
        raise ValueError("root snapshot inventory ranks are not exactly 0..7")
    return {
        "status": inventory["status"],
        "world_size": inventory["world_size"],
        "latest_sequence_by_rank": inventory["latest_sequence_by_rank"],
        "errors": inventory["errors"],
        "snapshot_sha256_by_rank": [by_rank[rank]["sha256"] for rank in range(WORLD_SIZE)],
    }


def _validate_cpu_recovery_container(
    inspect_path: Path,
    receipt: dict[str, Any],
    *,
    kind: str,
) -> dict[str, Any]:
    inspect = _read_inspect(inspect_path, f"{kind} container inspect")
    cid = receipt.get("cid")
    if (
        not isinstance(cid, str)
        or re.fullmatch(r"[0-9a-f]{64}", cid) is None
        or inspect.get("Id") != cid
        or inspect.get("Image") != IMAGE_ID_EXPECTED
        or not isinstance(inspect.get("State"), dict)
        or inspect["State"].get("ExitCode") != 0
        or inspect["State"].get("Status") not in {"created", "exited"}
        or inspect["State"].get("Running") is not False
        or not isinstance(inspect.get("Config"), dict)
        or inspect["Config"].get("User") != "0:0"
    ):
        raise ValueError(f"{kind} container did not exit 0 in the pinned root CPU image")
    host = inspect.get("HostConfig")
    if not isinstance(host, dict) or (
        host.get("NetworkMode") != "none"
        or host.get("Privileged") is not False
        or host.get("Devices") not in (None, [])
        or host.get("DeviceRequests") not in (None, [])
        or host.get("Runtime") not in (None, "", "runc")
    ):
        raise ValueError(f"{kind} container network or device isolation does not satisfy the CPU-only contract")
    mounts = inspect.get("Mounts")
    if not isinstance(mounts, list):
        raise ValueError(f"{kind} container inspect lacks mount receipts")
    by_destination = {item.get("Destination"): item for item in mounts if isinstance(item, dict)}
    run_mount = by_destination.get(RUN_ROOT_EXPECTED)
    out_mount = by_destination.get("/out")
    source_mount = by_destination.get("/source")
    if (
        set(by_destination) != {RUN_ROOT_EXPECTED, "/out", "/source"}
        or not isinstance(run_mount, dict) or run_mount.get("Source") != RUN_ROOT_EXPECTED or run_mount.get("RW") is not False
        or not isinstance(out_mount, dict) or out_mount.get("Source") != RECOVERY_OUTPUT_ROOT_EXPECTED or out_mount.get("RW") is not True
        or not isinstance(source_mount, dict) or source_mount.get("RW") is not False
    ):
        raise ValueError(f"{kind} container must mount run and code read-only, with only /out writable")
    env_rows = inspect["Config"].get("Env")
    env = {}
    if isinstance(env_rows, list):
        for row in env_rows:
            if isinstance(row, str) and "=" in row:
                key, value = row.split("=", 1)
                env[key] = value
    visibility = {key: env.get(key) for key in (
        "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
    )}
    if any(value not in {"", "-1"} for value in visibility.values()):
        raise ValueError(f"{kind} container does not explicitly disable GPU visibility")
    if not isinstance(inspect["Config"].get("Cmd"), list):
        raise ValueError(f"{kind} container inspect lacks command arguments")
    command = " ".join(str(item) for item in inspect["Config"]["Cmd"])
    if kind == "inventory":
        command_markers = ("smci_v10_snapshot_inventory.py", "--world-size 8", "--output /out/snapshot-inventory.root.json")
    else:
        command_markers = ("rl2_summarize.py", "--steps 50", "--output /out/rl2-summary.rebuilt.json")
    if not all(marker in command for marker in command_markers):
        raise ValueError(f"{kind} container command differs from the pinned root-only recovery action")
    return {
        "container_id": cid,
        "inspect_state_at_capture": inspect["State"]["Status"],
        "host_receipt_exit_code": receipt["exit_code"],
        "image": IMAGE_ID_EXPECTED,
        "network": "none",
        "source_and_run_mounts_read_only": True,
        "output_mount_writable": True,
        "device_mappings": 0,
        "gpu_device_requests": 0,
        "gpu_visibility": visibility,
    }


def _validate_original_run_contract(
    root: Path,
    summary: dict[str, Any],
    expected_original_inventory_stdout_sha256: str,
) -> dict[str, Any]:
    """Reuse v11's original source, actor, launch, resource, and KFD gates."""
    v11.RUN_ROOT_EXPECTED = str(root)
    def required(relative: str) -> Path:
        return v11._required_file(root, relative)

    identity_path = required("launch-identity.txt")
    identity = dict(line.split("=", 1) for line in identity_path.read_text(encoding="utf-8").splitlines() if "=" in line)
    if identity.get("RUN_ID") != RUN_ID_EXPECTED or identity.get("IMAGE") != IMAGE_ID_EXPECTED or identity.get("RL2_ACTOR_HWQ") != "8":
        raise ValueError("launch identity differs from pinned v11 run, image, or actor hardware queue count")

    preflight_path = required("preflight.json")
    preflight = v11._read_json(preflight_path, "preflight.json")
    if any(preflight.get(key) != value for key, value in v11.EXPECTED_PREFLIGHT.items()):
        raise ValueError("preflight receipt differs from pinned v11 source/image/ATOM/BF16 policy")

    launch_path = required("launch-env.json")
    launch = v11._read_json(launch_path, "launch-env.json")
    if Path(str(launch.get("RUN_ROOT", ""))).resolve() != root or launch.get("IMAGE_ID") != IMAGE_ID_EXPECTED:
        raise ValueError("launch environment does not bind the pinned run root and image")
    if (
        launch.get("actor_hwq") != WORLD_SIZE
        or launch.get("LUMENRL_ACTOR_RUNTIME_ENV_JSON") != v11.EXPECTED_TRAINING_ACTOR_ENV
        or launch.get("steps") != STEP
        or launch.get("resume") is not False
        or launch.get("mxfp4_quantization") is not False
        or launch.get("output") != "durable"
        or launch.get("scratch") != "/dev/shm"
        or launch.get("numa_balancing") != 0
        or launch.get("numa_changed") is not False
        or launch.get("driver_HIP_LAUNCH_BLOCKING") is not None
        or launch.get("rollout_HIP_LAUNCH_BLOCKING") is not None
    ):
        raise ValueError("launch environment differs from the pinned fresh 50-step BF16 recipe")

    actor_env_path = required("actor-env-receipt.json")
    actor_env = v11._validate_actor_env_receipt(actor_env_path)
    resource_path = required("launch-resource-receipt.json")
    resource = v11._read_json(resource_path, "launch-resource-receipt.json")
    if (
        resource.get("status") != "pass"
        or resource.get("numa_balancing") != 0
        or resource.get("numa_changed") is not False
        or resource.get("durable_required_bytes") != 166_000_000_000
        or resource.get("durable_free_bytes", 0) < 166_000_000_000
    ):
        raise ValueError("launch resource receipt fails the pinned NUMA or durable-space gate")
    cpu_path = required("cpu-preflight.log")
    if "CPU_ONLY_CONFIG_IMPORT_PREFLIGHT=PASS" not in cpu_path.read_text(encoding="utf-8", errors="replace"):
        raise ValueError("pinned-image CPU import preflight marker is missing")
    kfd_path = required("kfd-smoke.log")
    if "KFD_SMOKE=PASS devices=8 alloc_sync=8" not in kfd_path.read_text(encoding="utf-8", errors="replace"):
        raise ValueError("fresh eight-device KFD smoke pass marker is missing")
    cid_path = required("train.cid")
    cid = cid_path.read_text(encoding="utf-8").strip()
    if re.fullmatch(r"[0-9a-f]{64}", cid) is None:
        raise ValueError("train.cid is not a Docker container identity")
    manifest_path = required("staged-source-manifest.sha256")
    if not manifest_path.read_bytes().strip():
        raise ValueError("staged source manifest is empty")

    log_path = required("train.log")
    found_success = False
    found_failure = False
    with log_path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            found_success |= "LumenRL finished" in line
            found_failure |= "Training failed" in line
    if not found_success or found_failure:
        raise ValueError("original train.log lacks the success marker or contains a training failure marker")

    # This marker is deliberately absent on the original exit-10 path: the
    # frozen runner writes it only after both inventory and summary succeed.
    if (root / "checkpoint-independent-verification-pending.txt").exists():
        raise ValueError("unexpected original pending marker exists on the exit-10 runner path")
    for absent in ("snapshot-inventory.json", "rl2-summary.json"):
        if (root / absent).exists():
            raise ValueError(f"unexpected original runner output exists after its recorded failure: {absent}")
    original_inventory_stdout = required("snapshot-inventory.stdout")
    if sha256_file(original_inventory_stdout) != expected_original_inventory_stdout_sha256:
        raise ValueError("original snapshot-inventory.stdout differs from the pinned diagnostic evidence")

    return {
        "preflight_sha256": sha256_file(preflight_path),
        "launch_identity_sha256": sha256_file(identity_path),
        "launch_env_sha256": sha256_file(launch_path),
        "actor_env_receipt": actor_env,
        "resource_receipt_sha256": sha256_file(resource_path),
        "cpu_preflight_sha256": sha256_file(cpu_path),
        "kfd_smoke_sha256": sha256_file(kfd_path),
        "train_container_id": cid,
        "staged_source_manifest_sha256": sha256_file(manifest_path),
        "train_log_sha256": sha256_file(log_path),
        "original_inventory_error_log_sha256": sha256_file(original_inventory_stdout),
        "original_pending_marker_expected_absent": True,
        "rebuilt_summary_status": summary["status"],
        "rebuilt_summary_step_count": len(summary["steps"]),
    }


def validate_reconstructed_run_evidence(
    root: Path,
    recovery_dir: Path,
    *,
    expected_original_inventory_stdout_sha256: str,
) -> dict[str, Any]:
    """Validate the root-only inventory and rebuilt summary without rewriting originals."""
    root = Path(root).resolve(strict=True)
    evidence_root = Path(recovery_dir).resolve(strict=True)
    if str(evidence_root) != RECOVERY_OUTPUT_ROOT_EXPECTED or not evidence_root.is_dir():
        raise ValueError(f"CPU recovery evidence must be in the pinned external output directory: {RECOVERY_OUTPUT_ROOT_EXPECTED}")
    checked: dict[str, str] = {}
    for name, expected in POSTEXIT_EVIDENCE_HASHES.items():
        path = evidence_root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"required reconstructed recovery evidence is missing or unsafe: {name}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"reconstructed evidence SHA-256 mismatch: {name}")
        checked[name] = actual

    host = _read_json(evidence_root / "recovery-host-receipt.json", "recovery host receipt")
    inventory_receipt = _read_json(evidence_root / "inventory-receipt.json", "root inventory execution receipt")
    summary_receipt = _read_json(evidence_root / "summary-receipt.json", "rebuilt summary execution receipt")
    for label, receipt, kind in (
        ("inventory", inventory_receipt, "inventory"),
        ("summary", summary_receipt, "summary"),
    ):
        if (
            receipt.get("kind") != kind
            or type(receipt.get("exit_code")) is not int or receipt.get("exit_code") != 0
            or receipt.get("cleanup") is not True
            or receipt.get("original_runner_exit") != 10
            or receipt.get("run_root_readonly") is not True
            or receipt.get("gpu_devices_exposed") is not False
            or not isinstance(receipt.get("cid"), str)
        ):
            raise ValueError(f"{label} CPU recovery host receipt fails its exit, cleanup, or isolation contract")
    if (
        host.get("status") != "reconstructed_postexit_evidence"
        or host.get("original_runner_exit") != 10
        or host.get("image") != IMAGE_ID_EXPECTED
        or host.get("run_root") != RUN_ROOT_EXPECTED
        or host.get("output_root") != RECOVERY_OUTPUT_ROOT_EXPECTED
        or host.get("source_pins") != RECOVERY_SOURCE_PINS
        or host.get("receipts") != [inventory_receipt, summary_receipt]
    ):
        raise ValueError("combined CPU recovery receipt does not bind the pinned run, source, and both operations")

    inspect_inventory = _validate_cpu_recovery_container(
        evidence_root / "inventory-inspect.json", inventory_receipt, kind="inventory",
    )
    inspect_summary = _validate_cpu_recovery_container(
        evidence_root / "summary-inspect.json", summary_receipt, kind="summary",
    )
    inventory = _validate_inventory_stdout(evidence_root / "inventory.log")
    full_inventory = _validate_full_inventory_json(evidence_root / "snapshot-inventory.root.json")
    summary = v11._read_json(evidence_root / "rl2-summary.rebuilt.json", "rebuilt post-exit summary")
    summary_report = _validate_rebuilt_summary(summary)
    execution_contract = _validate_original_run_contract(
        root, summary, expected_original_inventory_stdout_sha256,
    )
    return {
        "status": "reconstructed_postexit_evidence",
        "original_runner_exit_code": 10,
        "evidence_sha256": checked,
        "source_pins": RECOVERY_SOURCE_PINS,
        "inventory": {
            "status": inventory["status"],
            "rank_snapshot_count": inventory["rank_snapshot_count"],
            "latest_sequence_by_rank": inventory["latest_sequence_by_rank"],
            "errors": inventory["errors"],
            "root_inventory_json_downloaded": False,
            "root_inventory_json_read_in_recovery_container": True,
            "root_inventory_json_sha256": sha256_file(evidence_root / "snapshot-inventory.root.json"),
            "rank_snapshot_hashes": full_inventory["snapshot_sha256_by_rank"],
            "stdout_sha256": checked["inventory.log"],
            "host_receipt": inventory_receipt,
            "container": inspect_inventory,
        },
        "summary": {
            **summary_report,
            "rebuilt_summary_sha256": checked["rl2-summary.rebuilt.json"],
            "host_receipt": summary_receipt,
            "container": inspect_summary,
        },
        "training_contract": execution_contract,
    }


def verify_checkpoint(
    run_root: Path,
    report_path: Path,
    *,
    diagnostic_path: Path | None = None,
    observation_path: Path | None = None,
    recovery_evidence_dir: Path | None = None,
    evidence: dict[str, Any] | None = None,
    checkpoint_loader: Callable[[Path], Any] | None = None,
    write_report: bool = True,
) -> dict[str, Any]:
    """Verify the unchanged step-50 checkpoint and write only to external output."""
    root = Path(run_root).resolve(strict=True)
    if not root.is_dir() or root.name != RUN_ROOT_NAME_EXPECTED or str(root) != RUN_ROOT_EXPECTED:
        raise ValueError(f"run root must be the pinned v11 directory: {RUN_ROOT_EXPECTED}")
    output = Path(report_path).resolve(strict=False)
    if output == root or root in output.parents:
        raise ValueError("recovery report must be written outside the read-only run root")
    if output.exists() or output.is_symlink():
        raise ValueError(f"refusing to overwrite existing recovery report: {output}")
    if not output.parent.is_dir():
        raise ValueError("recovery report parent directory must already exist")
    if evidence is None:
        if diagnostic_path is None or observation_path is None:
            raise ValueError("pinned diagnostic and post-exit observation paths are required")
        evidence = validate_failure_evidence(root, diagnostic_path, observation_path)
    if recovery_evidence_dir is not None:
        evidence["reconstructed_run"] = validate_reconstructed_run_evidence(
            root,
            recovery_evidence_dir,
            expected_original_inventory_stdout_sha256=evidence["original_inventory_stdout_sha256"],
        )
    reconstructed = evidence.get("reconstructed_run")
    if not isinstance(reconstructed, dict):
        raise ValueError("root-only rebuilt inventory and summary evidence are required")
    if evidence.get("recovery_reason") != "snapshot_inventory_rank00_permission_denied":
        raise ValueError("unsupported recovery reason")
    if evidence.get("runner_final_exit_code") != 10 or evidence.get("snapshot_inventory_exit") != 1:
        raise ValueError("recovery evidence does not attest the pinned exit-10 inventory failure")
    if checkpoint_loader is None:
        _require_cpu_isolation()
        loader = v11._torch_load_cpu
    else:
        loader = checkpoint_loader

    inventory_rows = evidence.get("checkpoint_inventory")
    if not isinstance(inventory_rows, list):
        raise ValueError("recovery evidence lacks the pinned checkpoint inventory")
    rows_by_path = {row["path"]: row for row in inventory_rows if isinstance(row, dict) and isinstance(row.get("path"), str)}
    if set(rows_by_path) != EXPECTED_CHECKPOINT_PATHS:
        raise ValueError("checkpoint inventory differs from the exact 25-file step-50 layout")
    before: dict[str, dict[str, Any]] = {}
    for relative in sorted(EXPECTED_CHECKPOINT_PATHS):
        run_relative = f"ckpt/global_step_50/{relative}"
        path = _safe_run_file(root, run_relative)
        metadata = path.stat()
        expected_row = rows_by_path[relative]
        if metadata.st_size != expected_row.get("size") or metadata.st_size <= 0:
            raise ValueError(f"checkpoint inventory differs from the actual file size: {relative}")
        if os.name == "posix" and stat.S_IMODE(metadata.st_mode) != 0o644:
            raise ValueError(f"checkpoint mode differs from the pinned 0644 inventory: {relative}")
        before[run_relative] = {"size_bytes": metadata.st_size, "sha256": sha256_file(path)}
    marker_relative = "ckpt/latest_checkpointed_iteration.txt"
    marker = _safe_run_file(root, marker_relative)
    if marker.read_text(encoding="utf-8").strip() != str(STEP):
        raise ValueError("latest checkpoint marker does not identify step 50")
    before[marker_relative] = {"size_bytes": marker.stat().st_size, "sha256": sha256_file(marker)}

    # The frozen v11 implementation validates Ray layout, serialization, all
    # actor/model/optimizer/scheduler/RNG state, and the controller state.
    v11.RUN_ROOT_EXPECTED = str(root)
    checkpoint_payload, returned_files = v11._checkpoint_files(root, loader)
    returned_relatives = {path.relative_to(root).as_posix() for path in returned_files}
    expected_relatives = {f"ckpt/global_step_50/{relative}" for relative in EXPECTED_CHECKPOINT_PATHS}
    expected_relatives.add(marker_relative)
    if returned_relatives != expected_relatives:
        raise ValueError("verified checkpoint file set differs from the pinned 26-file manifest")
    after = {
        relative: {"size_bytes": (root / relative).stat().st_size, "sha256": sha256_file(root / relative)}
        for relative in sorted(before)
    }
    if before != after:
        raise ValueError("checkpoint files changed during CPU deserialization")

    controller = checkpoint_payload["controller"]
    controller_state = checkpoint_payload["controller_state"]
    file_records = [
        {"relative_path": relative, **record}
        for relative, record in sorted(before.items())
    ]
    report = {
        "schema_version": 1,
        "status": "checkpoint_independently_verified",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": RUN_ID_EXPECTED,
        "image": IMAGE_ID_EXPECTED,
        "run_root": str(root),
        "training_outcome": {
            "runner_final_exit_code": 10,
            "runner_final_exit_code_0_observed": False,
            "snapshot_inventory_exit": 1,
            "step50_actor_updates_observed": evidence.get("step50_actor_updates_observed") is True,
            "checkpoint_save_markers_observed": evidence.get("checkpoint_save_markers_observed") is True,
            "execution_interpretation": (
                "The runner ended with exit code 10 after snapshot inventory failed on the pinned rank-00 "
                "permission error. This report verifies checkpoint contents independently and does not "
                "change or supersede that runner status."
            ),
            "reconstructed_inventory_status": reconstructed["inventory"]["status"],
            "reconstructed_summary_status": reconstructed["summary"]["status"],
            "training_contract_receipts_passed": True,
        },
        "reconstructed_postexit_evidence": reconstructed,
        "kl_qualification": {
            "qualified": False,
            "all_steps_kl_within_limit": reconstructed["summary"]["all_steps_kl_within_limit"],
            "limit": reconstructed["summary"]["kl_abs_limit"],
            "reason": reconstructed["summary"]["kl_qualification_reason"],
            "checkpoint_content_result_independent_of_kl": True,
        },
        "recovery_basis": {
            "reason": evidence["recovery_reason"],
            "diagnostic_sha256": evidence.get("diagnostic_sha256"),
            "post_exit_observation_sha256": evidence.get("observation_sha256"),
            "run_status_sha256": evidence.get("run_status_sha256"),
            "wrapper_exit_sha256": evidence.get("wrapper_exit_sha256"),
            "post_exit_idle_gates_passed": evidence.get("idle_gates"),
            "source_run_modified": False,
            "checkpoint_deserialization": "CPU only; GPU device nodes absent; no process group or CUDA initialized",
        },
        "checkpoint": {
            "relative_path": "ckpt/global_step_50",
            "global_step": STEP,
            "latest_checkpointed_iteration": STEP,
            "controller_wrapper_step": controller["step"],
            "controller_state_step": controller_state["step"],
            "controller_format": controller_state["format"],
            "controller_algo": controller_state["algo"],
            "controller_metrics_count": len(controller_state["metrics"]),
            "prompt_cursor": controller_state.get("controller_state", {}).get("prompt_cursor"),
        },
        "actor_shards": {"rank_count": WORLD_SIZE, "world_size": WORLD_SIZE,
                         "ranks": checkpoint_payload["rank_rows"]},
        "state_coverage": {
            "model": True,
            "optimizer": True,
            "lr_scheduler": True,
            "rng": True,
            "rng_ranks_detected": list(range(WORLD_SIZE)),
            "rng_streams": ["cpu", "cuda", "python"],
            "model_deserialization": (
                "pinned-image CPU torch.load(map_location='cpu') checked controller and all model/optimizer/extra shards"
                if checkpoint_loader is None else "test-only injected loader; pinned-image torch.load not exercised"
            ),
        },
        "files": file_records,
        "file_manifest_coverage": {
            "checkpoint_files_hashed": len(file_records),
            "includes_latest_iteration_marker": True,
            "includes_controller_metadata": True,
            "includes_all_actor_shards": True,
            "diagnostic_checkpoint_files_matched": len(EXPECTED_CHECKPOINT_PATHS),
        },
    }
    if write_report:
        try:
            with output.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            try:
                output.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--cpu-recovery-evidence-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    report = verify_checkpoint(
        args.run_root,
        args.report,
        diagnostic_path=args.diagnostic,
        observation_path=args.observation,
        recovery_evidence_dir=args.cpu_recovery_evidence_dir,
    )
    print(json.dumps({
        "status": report["status"],
        "runner_final_exit_code": report["training_outcome"]["runner_final_exit_code"],
        "checkpoint_global_step": report["checkpoint"]["global_step"],
        "kl_qualification": report["kl_qualification"]["qualified"],
        "report": str(args.report.resolve()),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
