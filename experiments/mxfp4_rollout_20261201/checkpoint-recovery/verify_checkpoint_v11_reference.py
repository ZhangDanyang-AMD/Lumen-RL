#!/usr/bin/env python3
"""Independently verify a completed SMCI BF16 FINAL50 v11 checkpoint.

This is a read-only CPU verifier. It writes the v11 report only after the
finished-run contract, all 8 Ray actor states, controller metadata, scheduler
and RNG state, serialization integrity, and before/after checkpoint hashes
have passed. The command-line entry always uses the real pinned-image
``torch.load`` path; ``checkpoint_loader`` injection exists only for local
synthetic unit tests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RUN_ID_EXPECTED = "bf16-final50-smci-v11-20261201"
RUN_ROOT_EXPECTED = "/data2/xdai/bf16-final50-resume-20261201/results/run-bf16-final50-smci-v11-20261201"
RUN_ROOT_NAME_EXPECTED = "run-bf16-final50-smci-v11-20261201"
IMAGE_ID_EXPECTED = "sha256:03f01e2ac1e94913e448025fa866f4925e34002a269878779e434bc793215e7f"
REPORT_NAME = "independent-checkpoint-verification-v11.json"
STEP = 50
WORLD_SIZE = 8
EXPECTED_TRAINING_ACTOR_ENV = {"GPU_MAX_HW_QUEUES": "8", "HIP_LAUNCH_BLOCKING": "1"}
EXPECTED_PREFLIGHT = {
    "status": "pass",
    "source_sha256": "4439471c6c220a920773d24c4ea58b80c10b798c06684bd2282f96013b243ac2",
    "template_sha256": "e5284c2772267bda08959cbb1b51be15cfdd5f4cdcc6412e620ec889c832781b",
    "lumen_manifest_sha256": "bd933f63a52139b5ab230d1c175dd59f5c9a87d0d307cd9b93893198efeb88e6",
    "image_digest": "03f01e2ac1e94913e448025fa866f4925e34002a269878779e434bc793215e7f",
    "atom_config_sha256": "aabbafb2e19f707a761eec3a1944aae9e936254d042f20db1820da84f035276b",
    "bf16_policy_sha256": "1ea16f15c41d350925902ed139f63b337a950182ba71c55d1cb9e0c5263c4df8",
}
ACTOR_KINDS = ("model", "optim", "extra_state")
TORCH_LOAD_AUDIT: dict[str, Any] = {"attempted": 0, "successful": 0, "paths": []}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _required_file(root: Path, relative: str) -> Path:
    path = root / relative
    if path.is_symlink():
        raise ValueError(f"refusing symlink evidence path: {relative}")
    resolved = path.resolve(strict=True)
    if root not in resolved.parents or not resolved.is_file():
        raise ValueError(f"required evidence file is missing or unsafe: {relative}")
    return resolved


def _required_dir(root: Path, relative: str) -> Path:
    path = root / relative
    if path.is_symlink():
        raise ValueError(f"refusing symlink evidence directory: {relative}")
    resolved = path.resolve(strict=True)
    if root not in resolved.parents or not resolved.is_dir():
        raise ValueError(f"required evidence directory is missing or unsafe: {relative}")
    return resolved


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _torch_load_cpu(path: Path) -> Any:
    """Deserialize one real checkpoint object on CPU without initializing HIP."""
    import torch

    distributed = getattr(torch, "distributed", None)
    if distributed is None or not distributed.is_available():
        raise ValueError("pinned Torch has no distributed support for Ray checkpoint inspection")
    if distributed.is_initialized() or torch.cuda.is_initialized():
        raise ValueError("CPU verifier must start with no process group and CUDA uninitialized")
    TORCH_LOAD_AUDIT["attempted"] += 1
    error: BaseException | None = None
    value = None
    try:
        try:
            value = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError as exc:
            if "weights_only" not in str(exc):
                raise
            if distributed.is_initialized() or torch.cuda.is_initialized():
                raise ValueError("Torch state changed before the compatibility retry") from exc
            value = torch.load(path, map_location="cpu")
    except BaseException as exc:
        error = exc
    if distributed.is_initialized():
        raise ValueError("torch.load left a process group initialized") from error
    if torch.cuda.is_initialized():
        raise ValueError("torch.load unexpectedly initialized CUDA") from error
    if error is not None:
        raise error
    TORCH_LOAD_AUDIT["successful"] += 1
    TORCH_LOAD_AUDIT["paths"].append(str(Path(path)))
    return value


def _serialization_integrity(path: Path) -> dict[str, Any]:
    """Check torch.save ZIP CRCs; legacy pickle streams are validated by torch.load."""
    try:
        with zipfile.ZipFile(path) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise ValueError(f"checkpoint ZIP CRC failure: {path.name}/{bad_member}")
            members = archive.namelist()
            if not members:
                raise ValueError(f"checkpoint ZIP has no members: {path.name}")
            return {"container": "zip", "member_count": len(members), "crc": "passed"}
    except zipfile.BadZipFile:
        return {"container": "legacy_torch_serialization", "member_count": None, "crc": "not_applicable"}


def _load_nonempty(path: Path, loader: Callable[[Path], Any], label: str) -> Any:
    if path.is_symlink() or not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f"{label} must be a nonempty regular file")
    _serialization_integrity(path)
    try:
        return loader(path)
    except Exception as exc:
        raise ValueError(f"CPU checkpoint deserialization failed for {label}: {type(exc).__name__}: {exc}") from exc


def _validate_actor_env_receipt(path: Path) -> dict[str, Any]:
    receipt = _read_json(path, "actor-env-receipt.json")
    if receipt.get("status") != "pass" or receipt.get("actor_runtime_env") != EXPECTED_TRAINING_ACTOR_ENV:
        raise ValueError("actor environment receipt does not attest the v11 training-only environment")
    training = receipt.get("training_actors")
    before = receipt.get("rollout_actors_before_engine_start")
    after = receipt.get("rollout_actors_after_engine_start")
    driver = receipt.get("driver")
    if not isinstance(training, list) or not isinstance(before, list) or not isinstance(after, list):
        raise ValueError("actor environment receipt lacks the three eight-process inventories")
    if not isinstance(driver, Mapping) or driver.get("process_role") != "lumen_training_driver":
        raise ValueError("actor environment receipt has no valid driver process record")
    if driver.get("HIP_LAUNCH_BLOCKING") is not None or driver.get("GPU_MAX_HW_QUEUES") is not None:
        raise ValueError("training-only environment leaked into the driver")

    def index_rows(rows: list[Any], role: str, rank_key: str, training_actor: bool) -> dict[int, dict[str, Any]]:
        if len(rows) != WORLD_SIZE:
            raise ValueError(f"actor environment receipt must contain eight {role} rows")
        indexed: dict[int, dict[str, Any]] = {}
        pids: set[int] = set()
        for row in rows:
            if not isinstance(row, dict) or row.get("process_role") != role:
                raise ValueError(f"invalid actor process record for {role}")
            rank = row.get(rank_key)
            pid = row.get("pid")
            if type(rank) is not int or rank < 0 or rank >= WORLD_SIZE or rank in indexed:
                raise ValueError(f"{role} ranks must be unique integers 0..7")
            if type(pid) is not int or pid <= 0 or pid in pids:
                raise ValueError(f"{role} PIDs must be distinct positive integers")
            pids.add(pid)
            if training_actor:
                if row.get("HIP_LAUNCH_BLOCKING") != "1" or row.get("GPU_MAX_HW_QUEUES") != "8":
                    raise ValueError("training actor environment flags differ from the v11 contract")
            elif row.get("HIP_LAUNCH_BLOCKING") is not None or row.get("GPU_MAX_HW_QUEUES") is not None:
                raise ValueError("training-only environment leaked into a rollout actor")
            indexed[rank] = row
        if set(indexed) != set(range(WORLD_SIZE)):
            raise ValueError(f"{role} receipt ranks are not exactly 0..7")
        return indexed

    training_by_rank = index_rows(training, "lumen_training_actor", "rank", True)
    before_by_rank = index_rows(before, "atom_rollout_actor", "replica_rank", False)
    after_by_rank = index_rows(after, "atom_rollout_actor", "replica_rank", False)
    if {rank: row["pid"] for rank, row in before_by_rank.items()} != {
        rank: row["pid"] for rank, row in after_by_rank.items()
    }:
        raise ValueError("rollout actor process identities changed across engine startup")
    all_pids = [driver.get("pid")] + [row["pid"] for row in training_by_rank.values()] + [
        row["pid"] for row in after_by_rank.values()
    ]
    if any(type(pid) is not int or pid <= 0 for pid in all_pids) or len(set(all_pids)) != len(all_pids):
        raise ValueError("driver, training actors and rollout actors must have distinct process IDs")
    return {
        "path": str(path), "sha256": sha256_file(path),
        "training_actor_count": len(training_by_rank),
        "rollout_actor_count": len(after_by_rank),
        "training_actor_ranks": sorted(training_by_rank),
        "rollout_actor_ranks": sorted(after_by_rank),
    }


def _verify_run_evidence(root: Path) -> dict[str, Any]:
    status_path = _required_file(root, "run-status.json")
    status = _read_json(status_path, "run-status.json")
    if status.get("run_id") != RUN_ID_EXPECTED or status.get("image") != IMAGE_ID_EXPECTED:
        raise ValueError("run-status.json does not bind the pinned v11 run ID and image")
    if type(status.get("exit_code")) is not int or status["exit_code"] != 0:
        raise ValueError(f"run-status exit_code must be 0, got {status.get('exit_code')!r}")
    if type(status.get("snapshot_inventory_exit")) is not int or status["snapshot_inventory_exit"] != 0:
        raise ValueError("snapshot inventory did not exit successfully")

    wrapper_path = _required_file(root, "wrapper-exit.json")
    wrapper = _read_json(wrapper_path, "wrapper-exit.json")
    if wrapper.get("exit_code") != 0 or wrapper.get("numa_changed") is not False:
        raise ValueError("outer training wrapper did not exit 0 without changing NUMA")

    identity_path = _required_file(root, "launch-identity.txt")
    identity = dict(line.split("=", 1) for line in identity_path.read_text(encoding="utf-8").splitlines() if "=" in line)
    if identity.get("RUN_ID") != RUN_ID_EXPECTED or identity.get("IMAGE") != IMAGE_ID_EXPECTED:
        raise ValueError("launch identity differs from the pinned v11 run and image")
    if identity.get("RL2_ACTOR_HWQ") != "8":
        raise ValueError("launch identity does not set actor hardware queues to 8")

    preflight_path = _required_file(root, "preflight.json")
    preflight = _read_json(preflight_path, "preflight.json")
    if any(preflight.get(key) != value for key, value in EXPECTED_PREFLIGHT.items()):
        raise ValueError("preflight receipt differs from the pinned v11 source/image/ATOM/BF16 policy")

    launch_path = _required_file(root, "launch-env.json")
    launch = _read_json(launch_path, "launch-env.json")
    if Path(str(launch.get("RUN_ROOT", ""))).resolve() != root:
        raise ValueError("launch-env.json RUN_ROOT does not match this run root")
    if launch.get("IMAGE_ID") != IMAGE_ID_EXPECTED:
        raise ValueError("launch-env.json image differs from pinned v11 image")
    if launch.get("actor_hwq") != WORLD_SIZE or launch.get("LUMENRL_ACTOR_RUNTIME_ENV_JSON") != EXPECTED_TRAINING_ACTOR_ENV:
        raise ValueError("launch environment does not bind eight actors and their runtime map")
    if (
        launch.get("steps") != STEP or launch.get("resume") is not False
        or launch.get("mxfp4_quantization") is not False
        or launch.get("output") != "durable" or launch.get("scratch") != "/dev/shm"
        or launch.get("numa_balancing") != 0 or launch.get("numa_changed") is not False
    ):
        raise ValueError("launch environment differs from the fresh 50-step BF16 v11 recipe")
    if launch.get("driver_HIP_LAUNCH_BLOCKING") is not None or launch.get("rollout_HIP_LAUNCH_BLOCKING") is not None:
        raise ValueError("training-only HIP launch blocking leaked to driver or rollout")

    actor_env_path = _required_file(root, "actor-env-receipt.json")
    actor_env = _validate_actor_env_receipt(actor_env_path)
    summary_path = _required_file(root, "rl2-summary.json")
    summary = _read_json(summary_path, "rl2-summary.json")
    steps = summary.get("steps")
    if summary.get("status") != "RL_SHORT_RUN_VALID" or summary.get("requested_steps") != STEP:
        raise ValueError("rl2-summary.json does not attest a valid 50-step run")
    if not isinstance(steps, list) or [
        row.get("step") if isinstance(row, dict) else None for row in steps
    ] != list(range(1, STEP + 1)):
        raise ValueError("rl2-summary.json must contain exactly one ordered callback for each step 1..50")

    log_path = _required_file(root, "train.log")
    found_success = False
    found_failure = False
    with log_path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            found_success |= "LumenRL finished" in line
            found_failure |= "Training failed" in line
    if not found_success or found_failure:
        raise ValueError("train.log lacks the successful LumenRL finish marker or contains a failure marker")

    pending_path = _required_file(root, "checkpoint-independent-verification-pending.txt")
    if pending_path.read_text(encoding="utf-8").strip() != (
        "Training and summary succeeded; independent Ray-layout checkpoint verification is still required."
    ):
        raise ValueError("independent-verification pending marker differs from v11 producer contract")
    snapshot_path = _required_file(root, "snapshot-inventory.json")
    snapshot = _read_json(snapshot_path, "snapshot-inventory.json")
    if snapshot.get("status") != "pass" or snapshot.get("world_size") != WORLD_SIZE or snapshot.get("errors") != []:
        raise ValueError("v11 diagnostic snapshot inventory does not pass for all eight actors")
    ranks = snapshot.get("rank_snapshots")
    if not isinstance(ranks, list) or sorted(row.get("rank") for row in ranks if isinstance(row, dict)) != list(range(WORLD_SIZE)):
        raise ValueError("v11 diagnostic snapshot inventory does not list all ranks 0..7")

    resource_path = _required_file(root, "launch-resource-receipt.json")
    resource = _read_json(resource_path, "launch-resource-receipt.json")
    if (
        resource.get("status") != "pass" or resource.get("numa_balancing") != 0
        or resource.get("numa_changed") is not False
        or resource.get("durable_required_bytes") != 166_000_000_000
        or resource.get("durable_free_bytes", 0) < 166_000_000_000
    ):
        raise ValueError("launch resource receipt does not preserve v11 NUMA and durable-space gates")
    cpu_preflight = _required_file(root, "cpu-preflight.log")
    if "CPU_ONLY_CONFIG_IMPORT_PREFLIGHT=PASS" not in cpu_preflight.read_text(encoding="utf-8", errors="replace"):
        raise ValueError("pinned-image CPU import preflight pass marker is missing")
    kfd_path = _required_file(root, "kfd-smoke.log")
    if "KFD_SMOKE=PASS devices=8 alloc_sync=8" not in kfd_path.read_text(encoding="utf-8", errors="replace"):
        raise ValueError("fresh eight-device KFD smoke pass marker is missing")
    cid_path = _required_file(root, "train.cid")
    cid = cid_path.read_text(encoding="utf-8").strip()
    if re.fullmatch(r"[0-9a-f]{64}", cid) is None:
        raise ValueError("train.cid is not a 64-digit Docker container identity")
    staged_manifest_path = _required_file(root, "staged-source-manifest.sha256")
    if not staged_manifest_path.read_bytes().strip():
        raise ValueError("staged source manifest is empty")

    return {
        "status_path": status_path, "status": status,
        "wrapper_path": wrapper_path, "wrapper": wrapper,
        "preflight_path": preflight_path, "preflight": preflight,
        "launch_path": launch_path, "launch": launch,
        "actor_env_path": actor_env_path, "actor_env": actor_env,
        "summary_path": summary_path, "summary": summary,
        "log_path": log_path, "snapshot_path": snapshot_path,
        "resource_path": resource_path, "cpu_preflight_path": cpu_preflight,
        "kfd_path": kfd_path, "cid_path": cid_path, "cid": cid,
        "staged_manifest_path": staged_manifest_path,
    }


def _load_actor_state(actor_dir: Path, loader: Callable[[Path], Any]) -> tuple[list[dict[str, Any]], list[Path]]:
    required_names = {
        f"{kind}_world_size_{WORLD_SIZE}_rank_{rank}.pt"
        for rank in range(WORLD_SIZE) for kind in ACTOR_KINDS
    }
    optional_names = {f"optim_parameter_state_world_size_{WORLD_SIZE}_rank_{rank}.pt" for rank in range(WORLD_SIZE)}
    entries = list(actor_dir.iterdir())
    if any(path.is_symlink() or not path.is_file() for path in entries):
        raise ValueError("actor checkpoint directory may contain only regular non-symlink files")
    actual = {path.name for path in entries}
    if not required_names.issubset(actual):
        missing = sorted(required_names - actual)
        raise ValueError(f"step-50 checkpoint is incomplete; missing actor state files: {missing}")
    if actual - required_names - optional_names:
        raise ValueError(f"actor checkpoint has unexpected files: {sorted(actual - required_names - optional_names)}")
    if actual & optional_names and actual & optional_names != optional_names:
        raise ValueError("optional optimizer parameter-state shard must exist for all eight ranks or none")

    rank_rows: list[dict[str, Any]] = []
    files: list[Path] = []
    for rank in range(WORLD_SIZE):
        names = {
            "model": f"model_world_size_{WORLD_SIZE}_rank_{rank}.pt",
            "optimizer": f"optim_world_size_{WORLD_SIZE}_rank_{rank}.pt",
            "extra_state": f"extra_state_world_size_{WORLD_SIZE}_rank_{rank}.pt",
        }
        loaded = {kind: _load_nonempty(actor_dir / name, loader, name) for kind, name in names.items()}
        model, optimizer, extra = loaded["model"], loaded["optimizer"], loaded["extra_state"]
        if not isinstance(model, Mapping) or not model:
            raise ValueError(f"rank {rank} model shard must be a nonempty state mapping")
        if not isinstance(optimizer, Mapping) or not isinstance(optimizer.get("state"), Mapping) or not optimizer["state"]:
            raise ValueError(f"rank {rank} optimizer shard must contain nonempty optimizer state")
        if not isinstance(optimizer.get("param_groups"), list) or not optimizer["param_groups"]:
            raise ValueError(f"rank {rank} optimizer shard has no parameter groups")
        scheduler = extra.get("lr_scheduler") if isinstance(extra, Mapping) else None
        rng = extra.get("rng") if isinstance(extra, Mapping) else None
        if (
            not isinstance(extra, Mapping) or extra.get("global_step") != STEP
            or not isinstance(scheduler, Mapping) or scheduler.get("last_epoch") != STEP
            or not isinstance(rng, Mapping) or not {"cpu", "cuda", "python"}.issubset(rng)
            or any(rng.get(key) is None for key in ("cpu", "cuda", "python"))
        ):
            raise ValueError(f"rank {rank} extra state must contain step 50, scheduler step 50, and CPU/CUDA/Python RNG")
        row: dict[str, Any] = {
            "rank": rank,
            "model": {"relative_path": names["model"], "state_entries": len(model)},
            "optimizer": {"relative_path": names["optimizer"], "state_entries": len(optimizer["state"]),
                          "param_groups": len(optimizer["param_groups"])},
            "extra_state": {"relative_path": names["extra_state"], "global_step": extra["global_step"],
                            "scheduler_last_epoch": scheduler["last_epoch"], "rng_keys": sorted(rng)},
        }
        for kind, name in names.items():
            path = actor_dir / name
            row[kind].update({"size_bytes": path.stat().st_size, "sha256": sha256_file(path),
                              "serialization_integrity": _serialization_integrity(path)})
            files.append(path)
        optional = f"optim_parameter_state_world_size_{WORLD_SIZE}_rank_{rank}.pt"
        if optional in actual:
            path = actor_dir / optional
            if path.stat().st_size <= 0:
                raise ValueError(f"rank {rank} optional optimizer parameter-state shard is empty")
            row["optimizer_parameter_state"] = {"relative_path": optional, "size_bytes": path.stat().st_size,
                                                  "sha256": sha256_file(path),
                                                  "serialization_integrity": _serialization_integrity(path),
                                                  "deserialization": "not loaded; optimizer-specific API unavailable"}
            files.append(path)
        rank_rows.append(row)
        del loaded, model, optimizer, extra, scheduler, rng
        import gc
        gc.collect()
    return rank_rows, files


def _checkpoint_files(root: Path, loader: Callable[[Path], Any]) -> tuple[dict[str, Any], list[Path]]:
    ckpt = _required_dir(root, "ckpt")
    expected_root_entries = {f"global_step_{STEP}", "latest_checkpointed_iteration.txt"}
    actual_root_entries = {item.name for item in ckpt.iterdir()}
    if actual_root_entries != expected_root_entries:
        raise ValueError(
            "checkpoint root is incomplete or has unexpected generations; expected only global_step_50 "
            "and latest_checkpointed_iteration.txt"
        )
    latest_path = _required_file(root, "ckpt/latest_checkpointed_iteration.txt")
    if latest_path.read_text(encoding="utf-8").strip() != str(STEP):
        raise ValueError("latest_checkpointed_iteration.txt does not identify global_step_50")
    step_rel = f"ckpt/global_step_{STEP}"
    step_dir = _required_dir(root, step_rel)
    expected_step_entries = {f"checkpoint_{STEP}.pt", "actor"}
    if {item.name for item in step_dir.iterdir()} != expected_step_entries:
        raise ValueError("global_step_50 must contain checkpoint_50.pt and actor/ only")
    actor_dir = _required_dir(root, f"{step_rel}/actor")
    controller_path = _required_file(root, f"{step_rel}/checkpoint_{STEP}.pt")
    rank_rows, actor_paths = _load_actor_state(actor_dir, loader)
    controller = _load_nonempty(controller_path, loader, f"checkpoint_{STEP}.pt")
    if not isinstance(controller, Mapping) or controller.get("step") != STEP:
        raise ValueError("controller wrapper checkpoint must record step 50")
    state = controller.get("state_dict")
    if (
        not isinstance(state, Mapping) or state.get("step") != STEP
        or state.get("format") != "verl_ray_sharded"
        or not isinstance(state.get("metrics"), Mapping)
        or not isinstance(state.get("algo"), str) or not state.get("algo")
    ):
        raise ValueError("controller state does not match the step-50 Ray-sharded format")
    controller_state = state.get("controller_state")
    if (
        not isinstance(controller_state, Mapping) or controller_state.get("version") != 1
        or type(controller_state.get("prompt_cursor")) is not int or controller_state["prompt_cursor"] < 0
    ):
        raise ValueError("controller_state does not satisfy its version-1 cursor contract")
    files = actor_paths + [controller_path, latest_path]
    return ({
        "controller": controller, "controller_state": state, "rank_rows": rank_rows,
        "files": files,
    }, files)


def verify_run(
    run_root: Path,
    checkpoint_loader: Callable[[Path], Any] | None = None,
    *,
    write_report: bool = True,
) -> dict[str, Any]:
    root = Path(run_root).resolve(strict=True)
    if not root.is_dir() or root.name != RUN_ROOT_NAME_EXPECTED or str(root) != RUN_ROOT_EXPECTED:
        raise ValueError(f"run root must be the pinned v11 directory: {RUN_ROOT_EXPECTED}")
    report_path = root / REPORT_NAME
    if report_path.exists():
        raise ValueError(f"refusing to overwrite existing independent report: {report_path}")
    evidence = _verify_run_evidence(root)
    loader = checkpoint_loader or _torch_load_cpu
    if checkpoint_loader is None:
        TORCH_LOAD_AUDIT.clear()
        TORCH_LOAD_AUDIT.update({"attempted": 0, "successful": 0, "paths": []})

    # Full hashes before loading bind every byte, including optional state shards.
    checkpoint_payload, files = _checkpoint_files(root, loader)
    before = {
        path.relative_to(root).as_posix(): {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in files
    }
    post_controller = checkpoint_payload["controller"]
    controller_state = checkpoint_payload["controller_state"]
    latest_path = root / "ckpt" / "latest_checkpointed_iteration.txt"
    latest_sha = sha256_file(latest_path)
    after = {
        path.relative_to(root).as_posix(): {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in files
    }
    if before != after:
        raise ValueError("checkpoint files changed during CPU deserialization")
    file_records = [
        {"relative_path": relative, **record}
        for relative, record in sorted(before.items())
    ]
    model_deserialization = (
        "passed: pinned-image CPU torch.load(map_location='cpu') checked controller and all model/optimizer/extra shards"
        if checkpoint_loader is None else
        "test-only injected loader; real pinned-image torch.load was not exercised"
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "verified",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": RUN_ID_EXPECTED,
        "image": IMAGE_ID_EXPECTED,
        "run_root": str(root),
        "training_outcome": {
            "training_exit_code_0_observed": True,
            "runner_final_exit_code": 0,
            "raw_training_exit_code": 0,
            "training_exit_basis": "run-status.json exit_code=0 plus wrapper-exit.json exit_code=0 after 50-step summary and snapshot inventory succeeded",
            "summary_status": evidence["summary"].get("status"),
            "summary_step_count": len(evidence["summary"].get("steps", [])),
            "train_log_sha256": sha256_file(evidence["log_path"]),
        },
        "execution_contract": {
            "preflight_sha256": sha256_file(evidence["preflight_path"]),
            "run_status_sha256": sha256_file(evidence["status_path"]),
            "wrapper_exit_sha256": sha256_file(evidence["wrapper_path"]),
            "launch_env_sha256": sha256_file(evidence["launch_path"]),
            "actor_env_receipt": evidence["actor_env"],
            "snapshot_inventory_sha256": sha256_file(evidence["snapshot_path"]),
            "resource_receipt_sha256": sha256_file(evidence["resource_path"]),
            "train_container_id": evidence["cid"],
            "staged_source_manifest_sha256": sha256_file(evidence["staged_manifest_path"]),
            "checkpoint_deserialization": "CPU only; process group and CUDA must remain uninitialized",
        },
        "checkpoint": {
            "relative_path": f"ckpt/global_step_{STEP}",
            "global_step": STEP,
            "latest_checkpointed_iteration": STEP,
            "controller_wrapper_step": post_controller["step"],
            "controller_state_step": controller_state["step"],
            "controller_format": controller_state["format"],
            "controller_algo": controller_state["algo"],
            "controller_metrics_count": len(controller_state["metrics"]),
            "prompt_cursor": controller_state.get("controller_state", {}).get("prompt_cursor")
            if isinstance(controller_state.get("controller_state"), Mapping) else None,
        },
        "actor_shards": {"rank_count": WORLD_SIZE, "world_size": WORLD_SIZE, "ranks": checkpoint_payload["rank_rows"]},
        "state_coverage": {
            "model": True,
            "optimizer": True,
            "lr_scheduler": True,
            "rng": True,
            "rng_ranks_detected": list(range(WORLD_SIZE)),
            "rng_streams": ["cpu", "cuda", "python"],
            "model_deserialization": model_deserialization,
        },
        "files": file_records,
        "file_manifest_coverage": {
            "checkpoint_files_hashed": len(file_records),
            "includes_latest_iteration_marker": True,
            "includes_controller_metadata": True,
            "includes_all_actor_shards": True,
        },
        "ancillary_files": {
            "latest_iteration_sha256": latest_sha,
            "run_status_sha256": sha256_file(evidence["status_path"]),
            "wrapper_exit_sha256": sha256_file(evidence["wrapper_path"]),
            "summary_sha256": sha256_file(evidence["summary_path"]),
            "preflight_sha256": sha256_file(evidence["preflight_path"]),
        },
    }
    if write_report:
        with report_path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--image", required=True, help="assert the pinned immutable training image digest")
    args = parser.parse_args(argv)
    if args.image != IMAGE_ID_EXPECTED:
        print(f"NO-GO: expected image {IMAGE_ID_EXPECTED}", file=sys.stderr)
        return 2
    try:
        result = verify_run(args.run_root)
    except Exception as exc:
        print(f"NO-GO independent v11 checkpoint verification: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({key: result[key] for key in ("status", "run_id", "run_root", "checkpoint", "file_manifest_coverage")}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
