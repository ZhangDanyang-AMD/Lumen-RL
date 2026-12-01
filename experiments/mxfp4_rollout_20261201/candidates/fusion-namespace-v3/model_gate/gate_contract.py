"""CPU-side contracts for the native MXFP4 real-model diagnostic."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


PINNED_MODEL_CONFIG_SHA256 = "3bd01d7ad7a2e203ecbbe84e24087a51c6d2a108ee4bcc42d0016bf49564983a"
EXPECTED_TARGET_COUNT = 144
EXPECTED_QKV_COUNT = 36
EXPECTED_O_COUNT = 36
EXPECTED_SELECTED_COUNT = 72
EXPECTED_MODEL_RUNNER = "atom.rollout.model_runner_ext.RLHFModelRunner"
EXPECTED_GRAPH_KEY = [1, 0]
EXPECTED_KERNEL = "_ZN5aiter45f4gemm_bf16_per1x32Fp4_BpreShuffle_256x256_psE"
_TARGET_SUFFIXES = (
    ".self_attn.qkv_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_up_proj.weight",
    ".mlp.down_proj.weight",
)
_SELECTED_SUFFIXES = (".self_attn.qkv_proj", ".self_attn.o_proj")
EXPECTED_TARGET_NAMES = sorted(
    f"model.layers.{layer}{suffix}"
    for layer in range(36)
    for suffix in _TARGET_SUFFIXES
)
EXPECTED_SELECTED_NAMES = sorted(
    f"model.layers.{layer}{suffix}"
    for layer in range(36)
    for suffix in _SELECTED_SUFFIXES
)
_GATE_MANIFEST = json.loads(
    (Path(__file__).with_name("gate_manifest.json")).read_text(encoding="utf-8")
)
_EXPECTED_CANDIDATE_MANIFEST_SHA256 = _GATE_MANIFEST["candidate_manifest_sha256"]
_WORKER_SOURCE_KEYS = (
    "model_runner",
    "rlhf_model_runner",
    "weight_updater",
    "native_quant_main",
    "native_refit_main",
    "native_preflight",
    "region_graph",
    "aiter_gemm",
    "aiter_config",
    "aiter_gemm_common",
    "aiter_weight_shuffle",
    "aiter_scale_shuffle",
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_candidate_manifest(
    candidate_root: str | Path, expected_manifest_sha256: str
) -> dict[str, Any]:
    """Fail closed unless the frozen candidate manifest and every listed file match."""
    root = Path(candidate_root).resolve(strict=True)
    manifest_path = root / "candidate_manifest.json"
    actual_manifest_hash = sha256_file(manifest_path)
    if actual_manifest_hash != expected_manifest_sha256.lower():
        raise RuntimeError(
            "candidate manifest hash mismatch: "
            f"{actual_manifest_hash} != {expected_manifest_sha256.lower()}"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot read candidate manifest: {exc}") from exc
    if manifest.get("schema") != "native-mxfp4-native-caller-candidate-manifest-v1":
        raise RuntimeError("candidate manifest schema mismatch")
    if manifest.get("enabled_by_default") is not False:
        raise RuntimeError("candidate must remain default-off")
    files = manifest.get("candidate_files_sha256")
    if not isinstance(files, dict) or not files:
        raise RuntimeError("candidate manifest has no file hash inventory")
    for relative, expected in sorted(files.items()):
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise RuntimeError(f"candidate manifest path escapes package: {relative}")
        actual = sha256_file(path)
        if actual != str(expected).lower():
            raise RuntimeError(
                f"candidate file hash mismatch: {relative}: {actual} != {expected}"
            )
    return manifest


def validate_gate_evidence(
    *,
    startup_events: list[dict[str, Any]],
    graph_events: list[dict[str, Any]],
    pre_refit_workers: list[dict[str, Any]],
    post_refit_workers: list[dict[str, Any]],
    pre_refit_token_ids: list[int],
    post_refit_token_ids: list[int],
    prefill_workers: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate one TP1 real-worker load/refit/ReqGraph/prefill receipt set."""
    if len(startup_events) != 1:
        raise RuntimeError(f"expected one actual ModelRunner startup event, got {len(startup_events)}")
    startup = startup_events[0]
    if startup.get("event") != "worker_startup":
        raise RuntimeError("worker startup event is missing")
    if startup.get("worker_class") != EXPECTED_MODEL_RUNNER:
        raise RuntimeError("actual worker is not RLHFModelRunner")
    if startup.get("rank") != 0 or startup.get("world_size") != 1:
        raise RuntimeError("diagnostic must use exactly one TP1 ModelRunner worker")
    if startup.get("model_config_sha256") != PINNED_MODEL_CONFIG_SHA256:
        raise RuntimeError("loaded Base model config hash mismatch")
    if startup.get("inventory_target_count") != EXPECTED_TARGET_COUNT:
        raise RuntimeError("worker startup inventory is not the complete 144-target model")
    if startup.get("registered_qkv_o_count") != EXPECTED_SELECTED_COUNT:
        raise RuntimeError("worker did not register all 72 QKV/O layers")
    if startup.get("target_names") != EXPECTED_TARGET_NAMES:
        raise RuntimeError("worker startup receipt does not contain the complete pinned 144-target inventory")
    if startup.get("selected_layer_names") != EXPECTED_SELECTED_NAMES:
        raise RuntimeError("worker startup receipt does not contain the complete pinned QKV/O inventory")
    if startup.get("projection_counts") != {"qkv_proj": EXPECTED_QKV_COUNT, "o_proj": EXPECTED_O_COUNT}:
        raise RuntimeError("worker QKV/O registration split mismatch")
    if startup.get("candidate_enabled") is not True:
        raise RuntimeError("native caller candidate was not installed in the real worker")
    if startup.get("candidate_manifest_sha256") != _EXPECTED_CANDIDATE_MANIFEST_SHA256:
        raise RuntimeError("worker candidate manifest identity differs from the pinned candidate")
    worker_hashes = startup.get("source_hashes")
    if not isinstance(worker_hashes, dict):
        raise RuntimeError("worker startup receipt lacks imported source identities")
    for key in _WORKER_SOURCE_KEYS:
        expected_hash = _GATE_MANIFEST["source_sha256"].get(key)
        if not expected_hash or worker_hashes.get(key) != expected_hash:
            raise RuntimeError(f"worker source identity differs from pinned source: {key}")

    before = _one_worker(pre_refit_workers, "pre-refit")
    after = _one_worker(post_refit_workers, "post-refit")
    prefill = _one_worker(prefill_workers, "prefill")
    worker_pid = startup.get("pid")
    if not isinstance(worker_pid, int) or worker_pid <= 0:
        raise RuntimeError("worker startup receipt lacks its process identity")
    if any(row.get("pid") != worker_pid for row in (before, after, prefill)):
        raise RuntimeError("refit receipt PID differs from the actual startup worker")
    _validate_native_receipt(before, expected_generation=0, initial=True)
    _validate_native_receipt(after, expected_generation=1, initial=False)
    _validate_native_receipt(prefill, expected_generation=1, initial=False)
    if before.get("native_model_gate_storage") != after.get("native_model_gate_storage"):
        raise RuntimeError("source or prepared storage addresses changed across refit")
    if after.get("native_model_gate_storage") != prefill.get("native_model_gate_storage"):
        raise RuntimeError("source or prepared storage addresses changed before prefill")
    if len(before.get("native_model_gate_storage", {})) != EXPECTED_SELECTED_COUNT:
        raise RuntimeError("pre-refit worker storage inventory is not complete")
    if pre_refit_token_ids != post_refit_token_ids:
        raise RuntimeError("same-checkpoint outputs differ across refit")

    required_events = {
        ("replay", "pre_refit_replay"),
        ("replay", "post_refit"),
    }
    observed = set()
    for event in graph_events:
        if (
            event.get("pid") == worker_pid
            and event.get("graph_type") == "ReqGraph"
            and event.get("key") == EXPECTED_GRAPH_KEY
            and event.get("segments", 0) > 0
        ):
            observed.add((event.get("event"), event.get("phase")))
    if not ({("capture", "startup"), ("capture", "pre_refit")} & observed):
        raise RuntimeError("actual ModelRunner ReqGraph evidence is incomplete: no pre-refit capture")
    if not required_events.issubset(observed):
        missing = sorted(required_events - observed)
        raise RuntimeError(f"actual ModelRunner ReqGraph evidence is incomplete: {missing}")

    caller = prefill["native_mxfp4_caller"]
    dispatches = caller.get("last_dispatch_by_registered_layer", {})
    qkv_rows = [row for name, row in dispatches.items() if name.endswith(".self_attn.qkv_proj")]
    o_rows = [row for name, row in dispatches.items() if name.endswith(".self_attn.o_proj")]
    if len(qkv_rows) != EXPECTED_QKV_COUNT or len(o_rows) != EXPECTED_O_COUNT:
        raise RuntimeError("prefill worker receipt does not include all 36 QKV and 36 O linears")
    for projection, rows, n in (("qkv_proj", qkv_rows, 6144), ("o_proj", o_rows, 4096)):
        for row in rows:
            if (
                row.get("strategy") != "asm"
                or row.get("wrapper") != "aiter.ops.gemm_op_a4w4.gemm_a4w4_asm"
                or row.get("kernel_name") != EXPECTED_KERNEL
                or row.get("shape") != [32768, n, 4096]
                or row.get("generation") != 1
                or row.get("status") != "wrapper_returned"
            ):
                raise RuntimeError(f"{projection} worker dispatch did not use the admitted ASM M=32768 path")
    if caller.get("counters", {}).get("asm_hit", 0) < EXPECTED_SELECTED_COUNT:
        raise RuntimeError("worker ASM hit count is below one QKV/O call per selected layer")

    comparison = prefill.get("native_model_gate_asm_plain_compare")
    if (
        not isinstance(comparison, dict)
        or comparison.get("schema") != "native-mxfp4-asm-plain-output-compare-v1"
        or comparison.get("phase") != "m32768_prefill"
        or comparison.get("status") != "complete"
        or comparison.get("unexpected_asm_dispatch_calls") != 0
        or not isinstance(comparison.get("projections"), dict)
    ):
        raise RuntimeError("missing or incomplete real ASM/plain output comparison")
    for projection, n in (("qkv_proj", 6144), ("o_proj", 4096)):
        row = comparison["projections"].get(projection)
        expected_shape = [32768, n, 4096]
        if not isinstance(row, dict):
            raise RuntimeError(f"ASM/plain output comparison lacks {projection}")
        exact_counts = {
            "asm_dispatch_calls": EXPECTED_QKV_COUNT if projection == "qkv_proj" else EXPECTED_O_COUNT,
            "unique_layers": EXPECTED_QKV_COUNT if projection == "qkv_proj" else EXPECTED_O_COUNT,
            "duplicate_layer_calls": 0,
            "plain_calls": EXPECTED_QKV_COUNT if projection == "qkv_proj" else EXPECTED_O_COUNT,
            "compared_calls": EXPECTED_QKV_COUNT if projection == "qkv_proj" else EXPECTED_O_COUNT,
            "exact_equal_calls": EXPECTED_QKV_COUNT if projection == "qkv_proj" else EXPECTED_O_COUNT,
            "finite_calls": EXPECTED_QKV_COUNT if projection == "qkv_proj" else EXPECTED_O_COUNT,
            "unexpected_shape_calls": 0,
            "wrong_generation_calls": 0,
        }
        if any(row.get(key) != expected for key, expected in exact_counts.items()):
            raise RuntimeError(f"ASM/plain output comparison counts or bitwise equality failed for {projection}")
        if row.get("shape") != expected_shape:
            raise RuntimeError(f"ASM/plain output comparison shape mismatch for {projection}")
        expected_layer_names = sorted(
            f"model.layers.{layer}.self_attn.{projection}" for layer in range(36)
        )
        if row.get("layer_names") != expected_layer_names:
            raise RuntimeError(f"ASM/plain output comparison layer coverage mismatch for {projection}")
        expected_elements = exact_counts["compared_calls"] * expected_shape[0] * expected_shape[1]
        if row.get("output_elements") != expected_elements:
            raise RuntimeError(f"ASM/plain output comparison element count mismatch for {projection}")
        for metric in ("max_abs_diff", "rms_abs_diff"):
            value = row.get(metric)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value != 0.0:
                raise RuntimeError(f"ASM/plain output comparison is not exact for {projection}: {metric}")

    return {
        "schema": "native-mxfp4-real-model-gate-result-v1",
        "status": "valid_complete_pass",
        "worker_count": 1,
        "worker_class": EXPECTED_MODEL_RUNNER,
        "target_count": EXPECTED_TARGET_COUNT,
        "registered_qkv_o_count": EXPECTED_SELECTED_COUNT,
        "refit_generation": 1,
        "reqgraph_b1_capture_and_replay": True,
        "same_checkpoint_output_token_match": True,
        "m32768_qkv_asm_layers": len(qkv_rows),
        "m32768_o_asm_layers": len(o_rows),
        "m32768_asm_plain_exact_equal_layers": EXPECTED_SELECTED_COUNT,
        "m32768_asm_plain_bitwise_equivalent": True,
        "performance_qualified": False,
        "changed_weight_refit_qualified": False,
    }


def _one_worker(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    if len(rows) != 1 or rows[0].get("rank") != 0:
        raise RuntimeError(f"{label} receipt must contain exactly TP rank 0")
    return rows[0]


def _validate_native_receipt(
    row: dict[str, Any], *, expected_generation: int, initial: bool
) -> None:
    expected_native_generation = None if initial else expected_generation
    if row.get("refit_installed") is not True:
        raise RuntimeError("native worker refit is not installed")
    if row.get("mxfp4_2d_target_count") != EXPECTED_TARGET_COUNT:
        raise RuntimeError("native receipt does not confirm all 144 MXFP4 targets")
    if row.get("refit_generation") != expected_native_generation:
        raise RuntimeError("native worker refit generation mismatch")
    caller = row.get("native_mxfp4_caller")
    if not isinstance(caller, dict):
        raise RuntimeError("native worker receipt lacks the actual caller snapshot")
    if (
        caller.get("enabled") is not True
        or caller.get("generation") != expected_generation
        or caller.get("pending_generation") is not None
        or caller.get("failed_closed") is not False
        or caller.get("registered_layers") != EXPECTED_SELECTED_COUNT
    ):
        raise RuntimeError("native caller is disabled, incomplete, pending, or failed closed")
    if row.get("native_model_gate_storage") is None:
        raise RuntimeError("worker receipt lacks model-gate storage addresses")
