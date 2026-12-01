"""Fail-closed contract and descriptive reducer for one native-caller ABBA block."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from typing import Any


ABBA_ARMS = ("A1", "B1", "B2", "A2")
WARMUP_COUNT = 1
TIMED_REQUEST_COUNT = 3
PROMPT_LENGTHS = (16384, 16384)
EXPECTED_M = 32768
EXPECTED_DECODE_M = 2
EXPECTED_K = 4096


def arm_candidate_opt_in(arm: str) -> str | None:
    if arm not in ABBA_ARMS:
        raise ValueError(f"unknown ABBA arm: {arm}")
    return "1" if arm.startswith("B") else None


def token_ids_sha256(token_ids: list[int]) -> str:
    digest = hashlib.sha256()
    for token_id in token_ids:
        value = int(token_id)
        if value < 0 or value > 0xFFFFFFFF:
            raise ValueError("token IDs must fit unsigned 32-bit values")
        digest.update(value.to_bytes(4, "little", signed=False))
    return digest.hexdigest()


def validate_outputs(outputs: Any) -> list[list[int]]:
    if not isinstance(outputs, list) or len(outputs) != 2:
        raise RuntimeError("prefill request must return exactly two outputs")
    tokens: list[list[int]] = []
    for row in outputs:
        if not isinstance(row, dict) or not isinstance(row.get("token_ids"), (list, tuple)):
            raise RuntimeError("public generate_batch output lacks token_ids")
        token_row = [int(value) for value in row["token_ids"]]
        if len(token_row) != 1:
            raise RuntimeError("each prefill request must return exactly 1 token")
        tokens.append(token_row)
    return tokens


def validate_single_output(output: Any, *, expected_tokens: int) -> list[int]:
    if not isinstance(output, dict) or not isinstance(output.get("token_ids"), (list, tuple)):
        raise RuntimeError("public generate output lacks token_ids")
    tokens = [int(value) for value in output["token_ids"]]
    if len(tokens) != expected_tokens:
        raise RuntimeError(f"public generate must return exactly {expected_tokens} tokens")
    return tokens


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def stable_cell_identity(cell: dict[str, Any]) -> dict[str, Any]:
    """Project only pinned source, serving, recipe, and device identity fields."""
    runtime = cell.get("runtime")
    model_receipt = cell.get("model_source_receipt")
    recipe = cell.get("final_recipe_receipt")
    gpu = cell.get("selected_gpu")
    requested = cell.get("requested_engine_config")
    if not all(isinstance(value, dict) for value in (runtime, model_receipt, recipe, gpu, requested)):
        raise RuntimeError("stable ABBA identity receipts are incomplete")
    source_hashes = runtime.get("source_hashes")
    source_fields = recipe.get("source_serving_fields")
    if not isinstance(source_hashes, dict) or not isinstance(source_fields, dict):
        raise RuntimeError("stable ABBA source or FINAL recipe hashes are missing")
    base_hash = recipe.get("source_base_yaml_sha256")
    generator_hash = recipe.get("source_generator_sha256")
    image_id = runtime.get("image_expected")
    image_receipt = model_receipt.get("image_id")
    if not all(isinstance(value, str) and value for value in (base_hash, generator_hash, image_id, image_receipt)):
        raise RuntimeError("pinned image or FINAL recipe source identity is incomplete")
    if image_id != image_receipt:
        raise RuntimeError("outer image pin and read-only model mount receipt disagree")
    quantization_recipe = {
        "rollout_precision": source_fields.get("rollout_precision"),
        "online_quant_config": requested.get("online_quant_config"),
        "candidate_manifest_sha256": cell.get("candidate_manifest_sha256"),
    }
    quantization_recipe_sha256 = _canonical_sha256(quantization_recipe)
    gpu_identity = {
        "uuid": gpu.get("uuid"),
        "pci": gpu.get("pci"),
        "map_sha256": gpu.get("map_sha256"),
    }
    if any(not isinstance(value, str) or not value for value in gpu_identity.values()):
        raise RuntimeError("stable ABBA GPU UUID/PCI/map identity is incomplete")
    return {
        "image_id": image_id,
        "source_hashes": source_hashes,
        "model_asset": model_receipt.get("source_asset"),
        "model_config_sha256": cell.get("model_config_sha256"),
        "model_mount_read_only": model_receipt.get("mount_read_only"),
        "model_mount_verified": model_receipt.get("outer_mount_verified"),
        "candidate_manifest_sha256": cell.get("candidate_manifest_sha256"),
        "final_recipe_source_hashes": {
            "base_yaml": base_hash,
            "generator": generator_hash,
        },
        "requested_engine_config": requested,
        "quantization_recipe": quantization_recipe,
        "quantization_recipe_sha256": quantization_recipe_sha256,
        "gpu": gpu_identity,
    }


def _effective_config_differences(cells_by_arm: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
        if isinstance(value, dict):
            result: dict[str, Any] = {}
            for key, item in value.items():
                path = f"{prefix}.{key}" if prefix else str(key)
                result.update(flatten(item, path))
            return result
        return {prefix: value}

    flattened = {
        arm: flatten(cell.get("effective_engine_config", {}))
        for arm, cell in cells_by_arm.items()
    }
    all_paths = sorted(set().union(*(mapping.keys() for mapping in flattened.values())))
    differences = []
    for path in all_paths:
        by_arm = {arm: mapping.get(path) for arm, mapping in flattened.items()}
        if any(value != next(iter(by_arm.values())) for value in list(by_arm.values())[1:]):
            differences.append({"path": path, "values_by_arm": by_arm})
    return differences


def _expected_names() -> set[str]:
    return {
        f"model.layers.{layer}.self_attn.{projection}"
        for layer in range(36)
        for projection in ("qkv_proj", "o_proj")
    }


def _hash_list(value: Any, count: int, label: str) -> None:
    if not isinstance(value, list) or len(value) != count:
        raise RuntimeError(f"{label} must contain exactly {count} SHA-256 values")
    if any(not isinstance(item, str) or len(item) != 64 or any(ch not in "0123456789abcdef" for ch in item) for item in value):
        raise RuntimeError(f"{label} contains a malformed SHA-256 value")


def validate_cell_result(
    cell: dict[str, Any], *, expected_arm: str | None = None, allow_pending: bool = False
) -> None:
    arm = cell.get("arm")
    if arm not in ABBA_ARMS or (expected_arm is not None and arm != expected_arm):
        raise RuntimeError(f"unexpected benchmark arm: {arm!r}")
    accepted_statuses = {"complete", "captured_pending_validation"} if allow_pending else {"complete"}
    if (
        cell.get("schema") != "native-caller-fixed-workload-cell-v1"
        or cell.get("status") not in accepted_statuses
    ):
        raise RuntimeError("benchmark cell is incomplete or has an unsupported schema")
    candidate = arm.startswith("B")
    if cell.get("candidate_enabled") is not candidate:
        raise RuntimeError("candidate opt-in does not match the declared arm")
    if cell.get("refit_generation") != 1:
        raise RuntimeError("benchmark requests must run after committed refit generation 1")
    if cell.get("cleanup", {}).get("server_shutdown") is not True:
        raise RuntimeError("engine shutdown receipt is required before accepting a benchmark cell")
    model_hash = cell.get("model_config_sha256")
    manifest_hash = cell.get("candidate_manifest_sha256")
    for value, name in ((model_hash, "model_config_sha256"), (manifest_hash, "candidate_manifest_sha256")):
        if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise RuntimeError(f"{name} must be a lowercase SHA-256")
    if not isinstance(cell.get("requested_engine_config"), dict) or not isinstance(cell.get("final_recipe_receipt"), dict):
        raise RuntimeError("cell must retain the FINAL-derived recipe and requested serving config")
    b1_receipt = cell.get("public_b1_replay_request")
    if (
        not isinstance(b1_receipt, dict)
        or b1_receipt.get("phase") != "post_refit_public_b1"
        or b1_receipt.get("output_token_count") != 2
    ):
        raise RuntimeError("an independent post-refit public B1 generate request must return exactly two tokens")
    if not isinstance(b1_receipt.get("wall_ms"), (int, float)) or b1_receipt["wall_ms"] <= 0:
        raise RuntimeError("post-refit B1 request wall time must be positive")
    if (
        not isinstance(b1_receipt.get("started_unix_ns"), int)
        or not isinstance(b1_receipt.get("finished_unix_ns"), int)
    ):
        raise RuntimeError("post-refit B1 request must retain both host-clock timestamps")
    _hash_list(b1_receipt.get("prompt_sha256"), 1, "post-refit B1 prompt_sha256")
    _hash_list(b1_receipt.get("output_sha256"), 1, "post-refit B1 output_sha256")

    expected_refit_generations = (("startup_workers", None), ("post_refit_workers", 1), ("final_workers", 1))
    for label, generation in expected_refit_generations:
        rows = cell.get(label)
        if not isinstance(rows, list) or len(rows) != 1 or rows[0].get("rank") != 0:
            raise RuntimeError(f"{label} must contain exactly one TP rank 0 worker receipt")
        row = rows[0]
        if row.get("mxfp4_2d_target_count") != 144 or row.get("refit_installed") is not True or row.get("refit_generation") != generation:
            raise RuntimeError(f"{label} does not attest the expected native refit generation")
        caller = row.get("native_mxfp4_caller")
        if candidate:
            if not isinstance(caller, dict) or caller.get("enabled") is not True or caller.get("registered_layers") != 72:
                raise RuntimeError(f"{label} lacks the candidate's 72-layer worker receipt")
            if caller.get("generation") != (0 if generation is None else generation):
                raise RuntimeError(f"{label} candidate generation does not match native refit")
        elif isinstance(caller, dict) and caller.get("enabled") is True:
            raise RuntimeError(f"{label} unexpectedly enabled the candidate on the plain arm")
    final_recorder = cell["final_workers"][0].get("native_caller_fixed_workload")
    if not isinstance(final_recorder, dict) or not isinstance(final_recorder.get("samples"), list):
        raise RuntimeError("final worker receipt lacks the measured dispatch/event samples")
    startup_event = cell.get("worker_startup_event")
    if (
        not isinstance(startup_event, dict)
        or startup_event.get("candidate_enabled") is not candidate
        or startup_event.get("selected_layer_count") != 72
        or set(startup_event.get("selected_layer_names", [])) != _expected_names()
    ):
        raise RuntimeError("worker startup evidence does not identify the requested arm and all 72 layers")
    if cell.get("prompt_lengths") != list(PROMPT_LENGTHS):
        raise RuntimeError("prompt lengths must be exactly [16384, 16384]")

    requests = cell.get("requests")
    if not isinstance(requests, list) or len(requests) != WARMUP_COUNT + TIMED_REQUEST_COUNT:
        raise RuntimeError("cell must contain one warmup and exactly three timed requests")
    for index, request in enumerate(requests):
        expected_role = "warmup" if index == 0 else "timed"
        if request.get("role") != expected_role:
            raise RuntimeError("request order must be one warmup followed by three timed requests")
        wall_ms = request.get("wall_ms")
        if not isinstance(wall_ms, (int, float)) or not math.isfinite(wall_ms) or wall_ms <= 0:
            raise RuntimeError("request wall-clock time must be positive and finite")
        if (
            not isinstance(request.get("started_unix_ns"), int)
            or not isinstance(request.get("finished_unix_ns"), int)
        ):
            raise RuntimeError("each public request must retain both host-clock timestamps")
        if request.get("output_token_count") != [1, 1]:
            raise RuntimeError("each request must return exactly one token for each prompt")
        _hash_list(request.get("prompt_sha256"), 2, "request prompt_sha256")
        _hash_list(request.get("output_sha256"), 2, "output_sha256")

    names = cell.get("registered_layers")
    if not isinstance(names, list) or len(names) != 72 or set(names) != _expected_names():
        raise RuntimeError("worker must confirm the exact 36 QKV plus 36 O layer inventory")

    samples = cell.get("worker_samples")
    if not isinstance(samples, list):
        raise RuntimeError("worker_samples must be a list")
    expected_strategy = "asm" if candidate else "plain"
    expected_n = {"qkv_proj": 6144, "o_proj": 4096}
    for request_index in range(WARMUP_COUNT + TIMED_REQUEST_COUNT):
        expected_phase = "prefill_warmup" if request_index == 0 else f"prefill_timed_{request_index - 1}"
        for m, strategy, component in (
            (EXPECTED_M, expected_strategy, "prefill"),
            (EXPECTED_DECODE_M, "plain", "decode_tail"),
        ):
            rows = [
                row for row in samples
                if row.get("request_index") == request_index
                and row.get("m") == m
                and row.get("component") == component
            ]
            if len(rows) != 72 or {row.get("name") for row in rows} != _expected_names():
                raise RuntimeError(
                    f"request {request_index}: expected all 72 QKV/O calls at M={m}"
                )
            for row in rows:
                projection = "qkv_proj" if row["name"].endswith("qkv_proj") else "o_proj"
                elapsed = row.get("cuda_event_ms")
                if (
                    row.get("n") != expected_n[projection]
                    or row.get("k") != EXPECTED_K
                    or row.get("generation") != 1
                    or row.get("dispatch_strategy") != strategy
                    or row.get("phase") != expected_phase
                    or not isinstance(elapsed, (int, float))
                    or not math.isfinite(elapsed)
                    or elapsed <= 0
                ):
                    raise RuntimeError(f"{strategy} dispatch/event receipt is invalid for {row.get('name')} M={m}")
    if (
        sum(row.get("m") == EXPECTED_M for row in samples) != 72 * (WARMUP_COUNT + TIMED_REQUEST_COUNT)
        or sum(row.get("m") == EXPECTED_DECODE_M for row in samples) != 72 * (WARMUP_COUNT + TIMED_REQUEST_COUNT)
    ):
        raise RuntimeError("M=32768 prefill and M=2 decode tail must each contain exactly 72 calls per request")

    graph_events = cell.get("graph_events")
    if not isinstance(graph_events, list):
        raise RuntimeError("graph_events receipt is missing")
    if not any(
        event.get("event") == "capture"
        and event.get("graph_type") == "ReqGraph"
        and event.get("key") == [1, 0]
        for event in graph_events
    ):
        raise RuntimeError("ReqGraph B1 capture receipt is missing")
    if not any(
        event.get("event") == "replay"
        and event.get("graph_type") == "ReqGraph"
        and event.get("key") == [1, 0]
        and event.get("phase") == "post_refit_public_b1"
        for event in graph_events
    ):
        raise RuntimeError("independent post-refit public B1 request did not produce a ReqGraph replay receipt")


def _cell_medians(cell: dict[str, Any]) -> tuple[float, float, float, float]:
    timed_requests = [row for row in cell["requests"] if row["role"] == "timed"]
    wall_ms = statistics.median(float(row["wall_ms"]) for row in timed_requests)
    prefill_event_by_request: dict[int, float] = {}
    decode_event_by_request: dict[int, float] = {}
    for row in cell["worker_samples"]:
        request_index = int(row["request_index"])
        if request_index > 0 and row.get("m") == EXPECTED_M:
            prefill_event_by_request[request_index] = prefill_event_by_request.get(request_index, 0.0) + float(row["cuda_event_ms"])
        elif request_index > 0 and row.get("m") == EXPECTED_DECODE_M:
            decode_event_by_request[request_index] = decode_event_by_request.get(request_index, 0.0) + float(row["cuda_event_ms"])
    if set(prefill_event_by_request) != {1, 2, 3} or set(decode_event_by_request) != {1, 2, 3}:
        raise RuntimeError("timed CUDA event receipts must cover all prefill and M=2 decode requests")
    prefill_ms = statistics.median(prefill_event_by_request[index] for index in (1, 2, 3))
    decode_ms = statistics.median(decode_event_by_request[index] for index in (1, 2, 3))
    return wall_ms, prefill_ms, decode_ms, prefill_ms + decode_ms


def summarize_abba_block(cells: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(cells, list) or len(cells) != len(ABBA_ARMS):
        raise RuntimeError("ABBA block must contain exactly one each of A1, B1, B2, and A2")
    by_arm = {cell.get("arm"): cell for cell in cells}
    if set(by_arm) != set(ABBA_ARMS):
        raise RuntimeError("ABBA block must contain exactly one each of A1, B1, B2, and A2")
    for arm in ABBA_ARMS:
        validate_cell_result(by_arm[arm], expected_arm=arm)

    identities = {arm: stable_cell_identity(cell) for arm, cell in by_arm.items()}
    first_identity = identities[ABBA_ARMS[0]]
    for arm in ABBA_ARMS[1:]:
        if identities[arm] != first_identity:
            differing = [
                key for key in first_identity
                if identities[arm].get(key) != first_identity.get(key)
            ]
            raise RuntimeError(f"ABBA cells differ in stable identity fields {differing}")

    prompt_schedules = {
        arm: [tuple(request["prompt_sha256"]) for request in by_arm[arm]["requests"]]
        for arm in ABBA_ARMS
    }
    if len({tuple(schedule) for schedule in prompt_schedules.values()}) != 1:
        raise RuntimeError("all four ABBA arms must use identical per-request prompt hashes")

    medians = {arm: _cell_medians(by_arm[arm]) for arm in ABBA_ARMS}
    baseline_wall = (medians["A1"][0] + medians["A2"][0]) / 2.0
    candidate_wall = (medians["B1"][0] + medians["B2"][0]) / 2.0
    baseline_prefill_cuda = (medians["A1"][1] + medians["A2"][1]) / 2.0
    candidate_prefill_cuda = (medians["B1"][1] + medians["B2"][1]) / 2.0
    baseline_decode_cuda = (medians["A1"][2] + medians["A2"][2]) / 2.0
    candidate_decode_cuda = (medians["B1"][2] + medians["B2"][2]) / 2.0
    baseline_selected_cuda = (medians["A1"][3] + medians["A2"][3]) / 2.0
    candidate_selected_cuda = (medians["B1"][3] + medians["B2"][3]) / 2.0
    output_schedules = {
        arm: [tuple(request["output_sha256"]) for request in by_arm[arm]["requests"]]
        for arm in ABBA_ARMS
    }
    outputs_match = len({tuple(schedule) for schedule in output_schedules.values()}) == 1
    return {
        "schema": "native-caller-fixed-workload-abba-summary-v1",
        "status": "descriptive_single_block",
        "statistical_unit": "server_arm_cell; n=1 ABBA block",
        "cell_order": list(ABBA_ARMS),
        "baseline_median_wall_ms": baseline_wall,
        "candidate_median_wall_ms": candidate_wall,
        "candidate_minus_baseline_wall_ms": candidate_wall - baseline_wall,
        "baseline_median_m32768_qkv_o_event_ms": baseline_prefill_cuda,
        "candidate_median_m32768_qkv_o_event_ms": candidate_prefill_cuda,
        "candidate_minus_baseline_m32768_qkv_o_event_ms": candidate_prefill_cuda - baseline_prefill_cuda,
        "baseline_median_m2_qkv_o_event_ms": baseline_decode_cuda,
        "candidate_median_m2_qkv_o_event_ms": candidate_decode_cuda,
        "candidate_minus_baseline_m2_qkv_o_event_ms": candidate_decode_cuda - baseline_decode_cuda,
        "baseline_median_selected_qkv_o_total_event_ms": baseline_selected_cuda,
        "candidate_median_selected_qkv_o_total_event_ms": candidate_selected_cuda,
        "candidate_minus_baseline_selected_qkv_o_total_event_ms": candidate_selected_cuda - baseline_selected_cuda,
        "output_token_hashes_match_across_arms": outputs_match,
        "stable_identity": first_identity,
        "effective_engine_config_dynamic_differences": _effective_config_differences(by_arm),
        "performance_claim_allowed": False,
    }
