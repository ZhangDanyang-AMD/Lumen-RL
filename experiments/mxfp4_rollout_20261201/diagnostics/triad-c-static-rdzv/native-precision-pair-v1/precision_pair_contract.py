"""CPU-only contract for the fixed-length BF16/MXFP4 diagnostic."""

from __future__ import annotations

import math
import statistics
from typing import Any


ARMS = ("A1", "B1", "B2", "A2")
ARM_PRECISIONS = {"A1": "bf16", "B1": "mxfp4", "B2": "mxfp4", "A2": "bf16"}
CONTEXT_LENGTHS = (2048, 8192)
BATCH_SIZE = 64
OUTPUT_TOKENS = 256
WARMUP_COUNT = 1
TIMED_REQUEST_COUNT = 3
CELL_SCHEMA = "native-precision-pair-cell-v1"
PAIR_SCHEMA = "native-precision-pair-summary-v1"


def arm_precision(arm: str) -> str:
    try:
        return ARM_PRECISIONS[arm]
    except KeyError as exc:
        raise ValueError(f"unknown precision-pair arm: {arm}") from exc


def graph_capture_sizes() -> list[int]:
    return list(range(1, BATCH_SIZE + 1))


def case_plan() -> list[dict[str, Any]]:
    return [
        {
            "context_tokens": context,
            "batch_size": BATCH_SIZE,
            "output_tokens": OUTPUT_TOKENS,
            "requests": ["warmup"] + ["timed"] * TIMED_REQUEST_COUNT,
        }
        for context in CONTEXT_LENGTHS
    ]


def expected_target_names() -> list[str]:
    suffixes = (
        ".self_attn.qkv_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.gate_up_proj.weight",
        ".mlp.down_proj.weight",
    )
    return [f"model.layers.{layer}{suffix}" for layer in range(36) for suffix in suffixes]


def expected_selected_layer_names() -> list[str]:
    suffixes = (".self_attn.qkv_proj", ".self_attn.o_proj")
    return [f"model.layers.{layer}{suffix}" for layer in range(36) for suffix in suffixes]


def _sha256(value: Any, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise RuntimeError(f"{label} must be a lowercase SHA-256")


def _sha256_list(value: Any, count: int, label: str) -> None:
    if not isinstance(value, list) or len(value) != count:
        raise RuntimeError(f"{label} must contain exactly {count} hashes")
    for item in value:
        _sha256(item, label)


def _finite_positive(value: Any, label: str) -> None:
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value <= 0:
        raise RuntimeError(f"{label} must be positive and finite")


def validate_cell(cell: dict[str, Any], *, expected_arm: str | None = None) -> None:
    arm = cell.get("arm")
    precision = cell.get("precision")
    if arm not in ARM_PRECISIONS or (expected_arm is not None and arm != expected_arm):
        raise RuntimeError(f"unexpected precision-pair arm: {arm!r}")
    if precision != arm_precision(arm):
        raise RuntimeError(f"arm {arm} has wrong precision setting: {precision!r}")
    if cell.get("schema") != CELL_SCHEMA or cell.get("status") != "complete":
        raise RuntimeError("precision-pair cell is incomplete or has an unsupported schema")
    if cell.get("cleanup", {}).get("server_shutdown") is not True:
        raise RuntimeError("clean AsyncLLMEngine shutdown receipt is required")

    _sha256(cell.get("checkpoint_identity_sha256"), "checkpoint_identity_sha256")
    _sha256(cell.get("runtime_identity_sha256"), "runtime_identity_sha256")
    checkpoint = cell.get("checkpoint")
    if not isinstance(checkpoint, dict):
        raise RuntimeError("checkpoint content-hash receipt is missing")
    _sha256(checkpoint.get("config_sha256"), "checkpoint.config_sha256")
    shards = checkpoint.get("shard_sha256")
    if not isinstance(shards, dict) or not shards:
        raise RuntimeError("checkpoint shard content hashes are missing")
    for name, digest in shards.items():
        if not isinstance(name, str) or not name.endswith(".safetensors"):
            raise RuntimeError("checkpoint shard receipt contains an unexpected file")
        _sha256(digest, f"checkpoint.shard_sha256[{name}]")

    recipe = cell.get("requested_recipe")
    effective = cell.get("effective_config")
    if not isinstance(recipe, dict) or not isinstance(effective, dict):
        raise RuntimeError("requested recipe and effective engine config are required")
    if recipe.get("precision") != precision:
        raise RuntimeError("generated FINAL recipe precision disagrees with the selected arm")
    if recipe.get("graph_capture_sizes") != graph_capture_sizes():
        raise RuntimeError("generated FINAL recipe must capture graph sizes 1 through 64")
    if recipe.get("max_num_seqs") != BATCH_SIZE or effective.get("max_num_seqs") != BATCH_SIZE:
        raise RuntimeError("requested and effective max_num_seqs must both be 64")
    minimum_model_len = max(CONTEXT_LENGTHS) + OUTPUT_TOKENS
    if (
        not isinstance(recipe.get("max_model_len"), int)
        or recipe["max_model_len"] < minimum_model_len
        or not isinstance(effective.get("max_model_len"), int)
        or effective["max_model_len"] < minimum_model_len
    ):
        raise RuntimeError("requested and effective max_model_len must hold 8192 prompt plus 256 output tokens")
    online_quant = recipe.get("online_quant_config")
    effective_quant = effective.get("online_quant_config")
    if precision == "bf16":
        if online_quant not in (None, {}, "") or effective_quant not in (None, {}, ""):
            raise RuntimeError("BF16 arm must not retain an MXFP4 online quantization recipe")
    else:
        expected_quant = {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]}
        if online_quant != expected_quant or effective_quant != expected_quant:
            raise RuntimeError("MXFP4 arm must quantize mxfp4_2d while excluding lm_head")

    policy = cell.get("generation_policy")
    if (
        not isinstance(policy, dict)
        or policy.get("do_sample") is not False
        or policy.get("ignore_eos") is not True
        or policy.get("output_tokens") != OUTPUT_TOKENS
        or policy.get("classification") != "diagnostic_only"
    ):
        raise RuntimeError("fixed generation must use greedy ignore_eos and remain diagnostic-only")

    inventory = cell.get("worker_inventory")
    if (
        not isinstance(inventory, dict)
        or inventory.get("status") != "complete"
        or not isinstance(inventory.get("modules"), list)
        or not inventory.get("modules")
    ):
        raise RuntimeError("real worker precision inventory/storage receipt is missing")
    target_names = inventory.get("target_names")
    if not isinstance(target_names, list) or target_names != expected_target_names():
        raise RuntimeError("worker inventory does not match the trusted 144-module target-name set")
    selected_names = inventory.get("selected_layer_names")
    if not isinstance(selected_names, list) or selected_names != expected_selected_layer_names():
        raise RuntimeError("worker inventory does not match the trusted 72 QKV/O layer-name set")
    by_name = {row.get("name"): row for row in inventory["modules"] if isinstance(row, dict)}
    if len(by_name) != 144 or set(by_name) != set(target_names):
        raise RuntimeError("worker storage receipt does not describe every trusted target exactly once")
    quantized_count = inventory.get("precision_quantized_module_count")
    head = inventory.get("lm_head")
    if not isinstance(head, dict) or head.get("mxfp4_2d") is not False:
        raise RuntimeError("lm_head must be explicitly confirmed as an unquantized module")
    if "bfloat16" not in str(head.get("weight_dtype", "")).lower() or not isinstance(head.get("weight_storage_bytes"), int) or head["weight_storage_bytes"] <= 0:
        raise RuntimeError("lm_head must have live BF16 weight storage")
    if precision == "bf16" and quantized_count != 0:
        raise RuntimeError("BF16 worker inventory contains MXFP4-2D modules")
    if precision == "mxfp4" and quantized_count != 144:
        raise RuntimeError("MXFP4 worker inventory must confirm 144 quantized targets")
    for name in target_names:
        row = by_name[name]
        if precision == "bf16":
            if row.get("mxfp4_2d") is not False or "bfloat16" not in str(row.get("weight_dtype", "")).lower():
                raise RuntimeError(f"BF16 target has quantized or non-BF16 storage: {name}")
        elif (
            row.get("mxfp4_2d") is not True
            or row.get("weight_packed") is not True
            or not isinstance(row.get("weight_storage_bytes"), int)
            or row["weight_storage_bytes"] <= 0
            or not isinstance(row.get("scale_storage_bytes"), int)
            or row["scale_storage_bytes"] <= 0
        ):
            raise RuntimeError(f"MXFP4 target lacks packed weight/scale storage: {name}")

    short = cell.get("short_refit_check")
    if not isinstance(short, dict):
        raise RuntimeError("same-checkpoint pre/post-refit short-request receipts are missing")
    _sha256(short.get("prompt_sha256"), "short_refit_check.prompt_sha256")
    for phase in ("pre_refit", "post_refit"):
        row = short.get(phase)
        if not isinstance(row, dict) or row.get("output_token_count") != 2:
            raise RuntimeError(f"{phase} short request must return exactly two tokens")
        _sha256(row.get("output_sha256"), f"short_refit_check.{phase}.output_sha256")
    if short["pre_refit"]["output_sha256"] != short["post_refit"]["output_sha256"]:
        raise RuntimeError("same-checkpoint public refit changed the fixed short-request output")

    public_sync = cell.get("public_shm_refit_call")
    if (
        not isinstance(public_sync, dict)
        or public_sync.get("method") != "AsyncLLMEngine.load_weights"
        or public_sync.get("source") != "same read-only model_path safetensors iterator"
        or public_sync.get("bucket_size_mb") != 2048
        or public_sync.get("num_gpus") != 1
        or public_sync.get("mode") != "shm"
        or public_sync.get("status") != "returned_successfully"
    ):
        raise RuntimeError("public refit must use the same read-only checkpoint over the FINAL SHM path")

    sync = cell.get("weight_sync")
    if (
        not isinstance(sync, dict)
        or sync.get("status") != "complete"
        or sync.get("load_weights_calls") != 1
        or sync.get("transport_method") != "update_weights_from_shm"
        or not isinstance(sync.get("worker_update_completions"), int)
        or sync["worker_update_completions"] < 1
        or not isinstance(sync.get("updated_parameter_count"), int)
        or sync["updated_parameter_count"] < 1
        or not isinstance(sync.get("bucket_update_counts"), dict)
        or not sync["bucket_update_counts"]
    ):
        raise RuntimeError("one public SHM refit and a real worker update receipt are required")

    graph = cell.get("graph_receipt")
    if not isinstance(graph, dict):
        raise RuntimeError("graph observer receipt is missing")
    if graph.get("configured_capture_sizes") != graph_capture_sizes():
        raise RuntimeError("effective engine recipe did not request all graph sizes 1 through 64")
    observed_captures = graph.get("observed_capture_sizes")
    if not isinstance(observed_captures, list):
        raise RuntimeError("actual ReqGraph capture evidence is missing")
    if BATCH_SIZE not in observed_captures:
        raise RuntimeError("ReqGraph batch-64 capture evidence is missing")
    observed_replays = graph.get("replays_by_phase")
    if not isinstance(observed_replays, dict):
        raise RuntimeError("per-request ReqGraph replay evidence is missing")

    contexts = cell.get("contexts")
    if not isinstance(contexts, list) or [row.get("context_tokens") for row in contexts] != list(CONTEXT_LENGTHS):
        raise RuntimeError("cell must contain contexts 2048 and 8192 in the frozen order")
    for case in contexts:
        context = case["context_tokens"]
        prompt_tokens_by_request = case.get("prompt_tokens_by_request")
        if (
            not isinstance(prompt_tokens_by_request, list)
            or len(prompt_tokens_by_request) != WARMUP_COUNT + TIMED_REQUEST_COUNT
            or any(tokens != [context] * BATCH_SIZE for tokens in prompt_tokens_by_request)
        ):
            raise RuntimeError(f"context {context}: prompt token lengths are not exactly {context}")
        prompt_hashes_by_request = case.get("prompt_sha256_by_request")
        if not isinstance(prompt_hashes_by_request, list) or len(prompt_hashes_by_request) != WARMUP_COUNT + TIMED_REQUEST_COUNT:
            raise RuntimeError(f"context {context}: prompt schedule is incomplete")
        for index, hashes in enumerate(prompt_hashes_by_request):
            _sha256_list(hashes, BATCH_SIZE, f"context {context} request {index} prompt hashes")
        if len({tuple(hashes) for hashes in prompt_hashes_by_request}) != len(prompt_hashes_by_request):
            raise RuntimeError(f"context {context}: repeated request prompts could hit the prefix cache")
        requests = case.get("requests")
        if not isinstance(requests, list) or len(requests) != WARMUP_COUNT + TIMED_REQUEST_COUNT:
            raise RuntimeError(f"context {context}: expected one warmup and three timed batches")
        for index, request in enumerate(requests):
            role = "warmup" if index == 0 else "timed"
            if request.get("role") != role:
                raise RuntimeError(f"context {context}: batch order must be warmup then three timed runs")
            _finite_positive(request.get("wall_ms"), f"context {context} wall_ms")
            start, end = request.get("started_unix_ns"), request.get("finished_unix_ns")
            if not isinstance(start, int) or not isinstance(end, int) or end <= start:
                raise RuntimeError(f"context {context}: request host timestamps are invalid")
            if request.get("prompt_sha256") != prompt_hashes_by_request[index]:
                raise RuntimeError(f"context {context}: request prompt hash schedule mismatch")
            counts = request.get("output_token_count")
            if counts != [OUTPUT_TOKENS] * BATCH_SIZE:
                raise RuntimeError(f"context {context}: each of 64 requests must return exactly 256 tokens")
            _sha256_list(request.get("output_sha256"), BATCH_SIZE, f"context {context} output hashes")
            phase = f"context{context}_{role}_{index}"
            if not isinstance(observed_replays.get(phase), int) or observed_replays[phase] < 1:
                raise RuntimeError(f"context {context} {role} request has no observed graph-64 replay")


def _case_prompt_hashes(cell: dict[str, Any]) -> dict[int, list[str]]:
    return {int(row["context_tokens"]): row["prompt_sha256_by_request"] for row in cell["contexts"]}


def _timed_medians(cell: dict[str, Any]) -> dict[int, float]:
    return {
        int(case["context_tokens"]): statistics.median(
            float(request["wall_ms"]) for request in case["requests"] if request["role"] == "timed"
        )
        for case in cell["contexts"]
    }


def summarize_pair(cells: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(cells, list) or len(cells) != len(ARMS):
        raise RuntimeError("one descriptive precision pair requires exactly four A1/B1/B2/A2 cells")
    by_arm = {cell.get("arm"): cell for cell in cells}
    if set(by_arm) != set(ARMS):
        raise RuntimeError("precision pair must include exactly A1/B1/B2/A2")
    for arm in ARMS:
        validate_cell(by_arm[arm], expected_arm=arm)
    anchor = by_arm[ARMS[0]]
    for arm in ARMS[1:]:
        cell = by_arm[arm]
        for field in ("checkpoint_identity_sha256", "runtime_identity_sha256"):
            if cell.get(field) != anchor.get(field):
                raise RuntimeError(f"precision cells differ in common {field}")
        if cell.get("checkpoint") != anchor.get("checkpoint"):
            raise RuntimeError("precision cells do not use identical checkpoint config and shard bytes")
    schedules = {arm: _case_prompt_hashes(by_arm[arm]) for arm in ARMS}
    if any(schedules[arm] != schedules[ARMS[0]] for arm in ARMS[1:]):
        raise RuntimeError("all precision arms must use the identical prompt token schedule")
    short_prompts = {arm: by_arm[arm]["short_refit_check"]["prompt_sha256"] for arm in ARMS}
    if len(set(short_prompts.values())) != 1:
        raise RuntimeError("all precision arms must use the same short pre/post-refit prompt")

    medians = {arm: _timed_medians(by_arm[arm]) for arm in ARMS}
    bf16_wall = {
        context: (medians["A1"][context] + medians["A2"][context]) / 2.0
        for context in CONTEXT_LENGTHS
    }
    mxfp4_wall = {
        context: (medians["B1"][context] + medians["B2"][context]) / 2.0
        for context in CONTEXT_LENGTHS
    }
    token_agreement = {}
    for context in CONTEXT_LENGTHS:
        bf_output = by_arm["A1"]["contexts"][CONTEXT_LENGTHS.index(context)]["requests"][-1]["output_sha256"]
        mx_output = by_arm["B1"]["contexts"][CONTEXT_LENGTHS.index(context)]["requests"][-1]["output_sha256"]
        token_agreement[str(context)] = sum(a == b for a, b in zip(bf_output, mx_output))
    return {
        "schema": PAIR_SCHEMA,
        "status": "descriptive_single_abba_block",
        "statistical_unit": "precision-pair ABBA block; n=1",
        "arm_order": list(ARMS),
        "precision_by_arm": {arm: arm_precision(arm) for arm in ARMS},
        "batch_size": BATCH_SIZE,
        "output_tokens": OUTPUT_TOKENS,
        "context_lengths": list(CONTEXT_LENGTHS),
        "ignore_eos_classification": "fixed-length diagnostic only; never FINAL acceptance",
        "median_batch_wall_ms_by_arm": medians,
        "mean_pair_wall_ms_by_precision": {"bf16": bf16_wall, "mxfp4": mxfp4_wall},
        "mxfp4_over_bf16_batch_wall_ratio": {
            str(context): mxfp4_wall[context] / bf16_wall[context]
            for context in CONTEXT_LENGTHS
        },
        "final_timed_batch_matching_output_hashes_by_context": token_agreement,
        "common_checkpoint_identity_sha256": anchor["checkpoint_identity_sha256"],
        "common_runtime_identity_sha256": anchor["runtime_identity_sha256"],
        "performance_qualified": False,
    }
