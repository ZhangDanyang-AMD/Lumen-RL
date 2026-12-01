"""CPU contracts for the Rack65 outer model-gate runner."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


IMAGE_ID = "sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888"
MODEL_CONFIG_SHA256 = "3bd01d7ad7a2e203ecbbe84e24087a51c6d2a108ee4bcc42d0016bf49564983a"
SELECTED_RENDER_NODE = "/dev/dri/renderD128"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_object(document: Any) -> dict[str, Any]:
    if isinstance(document, list) and len(document) == 1:
        document = document[0]
    if not isinstance(document, dict):
        raise RuntimeError("docker inspect must contain exactly one container object")
    return document


def validate_container(
    document: Any,
    *,
    image_id: str,
    name: str,
    run_tag: str,
    expected_mounts: list[dict[str, Any]],
    expected_env: dict[str, str],
    expected_devices: list[str] | None = None,
    expected_command: list[str] | None = None,
    purpose: str = "native-caller-model-gate",
    final: bool = False,
) -> dict[str, Any]:
    """Fail closed on image, ownership, exact devices, mounts, environment, and exit state."""
    row = _inspect_object(document)
    config = row.get("Config") or {}
    state = row.get("State") or {}
    labels = config.get("Labels") or {}
    if row.get("Name") != f"/{name}":
        raise RuntimeError("container name does not match the unique run name")
    if row.get("Image") != image_id or config.get("Image") != image_id:
        raise RuntimeError("container does not use the exact pinned image id")
    if labels.get("owner") != "xdai" or labels.get("purpose") != purpose:
        raise RuntimeError("container ownership or purpose labels differ")
    if labels.get("run_tag") != run_tag:
        raise RuntimeError("container run tag differs")
    host = row.get("HostConfig") or {}
    if host.get("ReadonlyRootfs") is not True:
        raise RuntimeError("container root filesystem must be read-only")
    if host.get("NetworkMode") != "none":
        raise RuntimeError("diagnostic container must use an isolated network namespace")
    devices = host.get("Devices") or []
    host_devices = {str(item.get("PathOnHost")) for item in devices}
    wanted_devices = set(
        ["/dev/kfd", SELECTED_RENDER_NODE]
        if expected_devices is None
        else expected_devices
    )
    if host_devices != wanted_devices:
        raise RuntimeError("container GPU/KFD device mapping differs from the reviewed allowlist")

    observed_mounts = {}
    for mount in row.get("Mounts") or []:
        destination = str(mount.get("Destination", ""))
        if destination in observed_mounts:
            raise RuntimeError(f"duplicate container mount destination: {destination}")
        observed_mounts[destination] = {
            "source": str(Path(str(mount.get("Source", ""))).resolve()),
            "read_only": mount.get("RW") is False,
        }
    expected = {
        str(item["destination"]): {
            "source": str(Path(str(item["source"])).resolve()),
            "read_only": bool(item["read_only"]),
        }
        for item in expected_mounts
    }
    if observed_mounts != expected:
        raise RuntimeError(f"container bind mounts differ from the reviewed allowlist: {observed_mounts!r}")

    env = {}
    for item in config.get("Env") or []:
        key, separator, value = str(item).partition("=")
        if separator:
            env[key] = value
    for key, value in expected_env.items():
        if env.get(key) != value:
            raise RuntimeError(f"container startup environment mismatch: {key}")
    wanted_command = expected_command or ["-m", "model_gate_driver", "--model", "/model"]
    if config.get("Cmd") != wanted_command:
        raise RuntimeError("container command differs from its fixed diagnostic entry point")
    if final and (
        state.get("Running") is not False
        or state.get("ExitCode") != 0
        or state.get("OOMKilled") is not False
    ):
        raise RuntimeError("model-gate container did not finish successfully without OOM")
    return {
        "status": "pass",
        "container_id": row.get("Id"),
        "image_id": row.get("Image"),
        "name": row.get("Name"),
        "run_tag": run_tag,
        "mount_count": len(observed_mounts),
        "selected_gpu_node": SELECTED_RENDER_NODE,
        "final_state_checked": final,
    }


def make_model_source_receipt(
    document: Any,
    *,
    model_source_path: str,
    container_model_path: str,
    config_path: str,
) -> dict[str, Any]:
    """Create receipt only from a verified read-only model bind in inspect output."""
    row = _inspect_object(document)
    wanted_source = str(Path(model_source_path).resolve())
    wanted_container = str(container_model_path)
    matches = [
        mount
        for mount in row.get("Mounts", [])
        if str(mount.get("Destination", "")) == wanted_container
        and str(Path(str(mount.get("Source", ""))).resolve()) == wanted_source
        and mount.get("RW") is False
    ]
    if len(matches) != 1:
        raise RuntimeError("docker inspect does not prove the exact read-only Qwen3-8B-Base bind")
    config_hash = sha256_file(config_path)
    if config_hash != MODEL_CONFIG_SHA256:
        raise RuntimeError("Qwen3-8B-Base config.json hash differs from the pinned Base asset")
    if row.get("Image") != IMAGE_ID:
        raise RuntimeError("model source bind belongs to a different container image")
    return {
        "schema": "native-mxfp4-model-source-mount-v1",
        "source_host_path": wanted_source,
        "source_asset": "Qwen3-8B-Base",
        "container_path": wanted_container,
        "mount_read_only": True,
        "outer_mount_verified": True,
        "image_id": IMAGE_ID,
        "config_sha256": config_hash,
    }


def validate_kfd_receipt(
    receipt: dict[str, Any], *, host: str, now: datetime | None = None, max_age_seconds: int = 300
) -> dict[str, Any]:
    """Validate fresh, unskipped eight-device KFD execution evidence."""
    if receipt.get("schema") != "native-caller-model-gate-kfd-v1":
        raise RuntimeError("KFD receipt schema mismatch")
    if receipt.get("status") != "pass" or receipt.get("skip_used") is not False:
        raise RuntimeError("KFD smoke did not pass unskipped")
    if receipt.get("host") != host or receipt.get("image_id") != IMAGE_ID:
        raise RuntimeError("KFD receipt host or image identity mismatch")
    if receipt.get("host_kfd_node") is not True or receipt.get("container_kfd_access") is not True:
        raise RuntimeError("KFD receipt does not prove host and container KFD access")
    if receipt.get("device_count") != 8 or receipt.get("gpu_smoke_kernel_sums") != [136] * 8:
        raise RuntimeError("KFD receipt lacks the exact eight-device smoke")
    if receipt.get("arch") != "gfx950":
        raise RuntimeError("KFD receipt architecture differs from MI355X/gfx950")
    try:
        stamp = datetime.fromisoformat(str(receipt["timestamp_utc"]).replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("KFD receipt lacks a valid UTC timestamp") from exc
    if stamp.tzinfo is None:
        raise RuntimeError("KFD receipt timestamp must include its UTC offset")
    current = now or datetime.now(timezone.utc)
    age = (current.astimezone(timezone.utc) - stamp.astimezone(timezone.utc)).total_seconds()
    if age < 0 or age > max_age_seconds:
        raise RuntimeError(f"KFD receipt is not fresh (age_seconds={age:.3f})")
    return {
        "status": "pass",
        "host": host,
        "image_id": IMAGE_ID,
        "device_count": 8,
        "receipt_age_seconds": round(age, 3),
    }


def verify_package_manifest(root: str | Path, manifest_name: str = "payload_manifest.json") -> dict[str, Any]:
    """Require exact payload allowlist and file hashes; reject unlisted files."""
    package = Path(root).resolve(strict=True)
    manifest_path = (package / manifest_name).resolve(strict=True)
    if not manifest_path.is_relative_to(package):
        raise RuntimeError("payload manifest escaped the package root")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise RuntimeError("payload manifest has no file inventory")
    expected = {manifest_name}
    for relative, digest in files.items():
        path = (package / relative).resolve(strict=True)
        if not path.is_relative_to(package) or not path.is_file():
            raise RuntimeError(f"payload path escapes package or is not a file: {relative}")
        if sha256_file(path) != digest:
            raise RuntimeError(f"payload file hash mismatch: {relative}")
        expected.add(relative)
    observed = {
        path.relative_to(package).as_posix()
        for path in package.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS.txt"
    }
    if observed != expected:
        raise RuntimeError(f"payload includes missing or unlisted files: {sorted(observed ^ expected)}")
    top_level_allowlist = {
        "native-caller-fixed-workload-v1", "native-precision-pair-v1", "sample_gpu_clocks_v1.py",
        "fusion", "fusion-startup", "fusion-observer", "fusion-import-gate",
        "candidate", "model_gate", "build_payload_manifest.py", "evaluate_idle_series.py",
        "kfd_preflight.py", "outer_contract.py", "parse_idle_snapshot.py", "README.md",
        "run_rack65_model_gate.sh", "test_outer_contract.py", "validate_container_inspect.py",
        "validate_kfd_receipt.py", "verify_host_gpu_map.py", "verify_payload.py",
        manifest_name, "SHA256SUMS.txt",
    }
    observed_top_level = {path.relative_to(package).parts[0] for path in package.rglob("*") if path.is_file()}
    if observed_top_level != top_level_allowlist:
        raise RuntimeError(
            f"runner payload top-level roots differ from the reviewed allowlist: "
            f"{sorted(observed_top_level ^ top_level_allowlist)}"
        )
    expected_model_gate = {
        "gate_manifest.json", "gate_contract.py", "model_gate_driver.py",
        "model_gate_observer.py", "README.md", "DECISIONS.md", "test_gate_contract.py",
        "test_model_gate_observer.py", "startup/sitecustomize.py",
    }
    observed_model_gate = {
        path.relative_to(package / "model_gate").as_posix()
        for path in (package / "model_gate").rglob("*")
        if path.is_file()
    }
    if observed_model_gate != expected_model_gate:
        raise RuntimeError(
            f"model-gate payload has files outside its reviewed allowlist: "
            f"{sorted(observed_model_gate ^ expected_model_gate)}"
        )
    candidate_manifest_path = package / "candidate" / "candidate_manifest.json"
    gate_manifest_path = package / "model_gate" / "gate_manifest.json"
    candidate_hash = sha256_file(candidate_manifest_path)
    gate_manifest = json.loads(gate_manifest_path.read_text(encoding="utf-8"))
    expected_candidate_hash = str(gate_manifest.get("candidate_manifest_sha256", "")).lower()
    if (
        candidate_hash != expected_candidate_hash
        or candidate_hash != str(manifest.get("candidate_manifest_sha256", "")).lower()
    ):
        raise RuntimeError("frozen candidate manifest identity differs from both package and gate pins")
    candidate = json.loads(candidate_manifest_path.read_text(encoding="utf-8"))
    if candidate.get("enabled_by_default") is not False:
        raise RuntimeError("candidate package must remain default-off")
    candidate_files = candidate.get("candidate_files_sha256")
    if not isinstance(candidate_files, dict) or not candidate_files:
        raise RuntimeError("candidate manifest lacks its complete candidate file inventory")
    candidate_expected = {Path("candidate") / "candidate_manifest.json"}
    for relative, digest in candidate_files.items():
        path = (package / "candidate" / relative).resolve(strict=True)
        if not path.is_relative_to((package / "candidate").resolve(strict=True)) or sha256_file(path) != digest:
            raise RuntimeError(f"frozen candidate file hash mismatch: {relative}")
        candidate_expected.add(Path("candidate") / relative)
    candidate_observed = {
        path.relative_to(package).as_posix()
        for path in (package / "candidate").rglob("*")
        if path.is_file()
    }
    if candidate_observed != {Path(item).as_posix() for item in candidate_expected}:
        raise RuntimeError("frozen candidate directory has missing or unlisted files")
    checksum_path = package / "SHA256SUMS.txt"
    try:
        checksum_rows = [
            row.split("  ", 1)
            for row in checksum_path.read_text(encoding="utf-8").splitlines()
            if row.strip()
        ]
        checksums = {relative: digest for digest, relative in checksum_rows}
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"invalid package SHA256SUMS.txt: {exc}") from exc
    expected_checksums = {relative: digest for relative, digest in files.items()}
    expected_checksums[manifest_name] = sha256_file(manifest_path)
    if len(checksums) != len(checksum_rows) or checksums != expected_checksums:
        raise RuntimeError("SHA256SUMS.txt differs from the closed package manifest")
    return {"status": "pass", "file_count": len(files), "candidate_manifest_sha256": candidate_hash}
