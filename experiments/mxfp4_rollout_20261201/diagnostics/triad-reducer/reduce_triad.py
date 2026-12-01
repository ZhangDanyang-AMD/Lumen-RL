"""CPU-only reducer for private A/B/C MXFP4 response-logprob evidence.

The reducer reads private token schedules, B full logits, and C per-token
log-probs, validates their common identity and token-position contracts, then
exports aggregate A-B, B-C, and A-C statistics only.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import statistics
import struct
import time
from pathlib import Path
from typing import Any, Mapping


OUTPUT_SCHEMA = "mx-logprob-triad-reducer-public-v1"
SCHEDULE_SCHEMA = "mx-logprob-triad-schedule-v1"
B_RECEIPT_SCHEMA = "mx-logprob-triad-b1-receipt-v1"
C_RECEIPT_SCHEMA = "mx-logprob-triad-actor-c-private-v1"
IDENTITY_KEYS = (
    "checkpoint_identity_sha256",
    "model_config_sha256",
    "runtime_identity_sha256",
    "tokenizer_identity_sha256",
)
UINT32_MAX = (1 << 32) - 1


def canonical_sha256(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _token_ids_sha256(values: list[int] | tuple[int, ...]) -> str:
    digest = hashlib.sha256()
    for value in values:
        if type(value) is not int or not 0 <= value <= UINT32_MAX:
            raise ValueError("token identity contains an invalid uint32")
        digest.update(struct.pack("<I", value))
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be an existing regular file")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} root must be a JSON object")
    return value


def _validate_schedule(schedule: Mapping[str, Any]) -> dict[str, Any]:
    if schedule.get("schema") != SCHEDULE_SCHEMA or schedule.get("arm") != "mxfp4_native":
        raise ValueError("A schedule schema or arm is unsupported")
    run_id = schedule.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("A schedule run_id is missing")
    prompt, response = schedule.get("prompt_token_ids"), schedule.get("response_token_ids")
    if not isinstance(prompt, list) or not prompt or not isinstance(response, list) or not response or len(response) > 256:
        raise ValueError("A schedule prompt or response token array has an invalid length")
    prompt_hash, response_hash = _token_ids_sha256(prompt), _token_ids_sha256(response)
    if schedule.get("prompt_token_ids_sha256") != prompt_hash or schedule.get("response_token_ids_sha256") != response_hash:
        raise ValueError("A schedule token hashes do not match the private token arrays")
    mask = schedule.get("attention_mask")
    if not isinstance(mask, list) or len(mask) != len(prompt) + len(response) or any(type(x) is not int or x != 1 for x in mask):
        raise ValueError("A schedule attention mask is not the full all-one sequence")
    if schedule.get("temperature") != 1.0 or schedule.get("top_k") != -1 or schedule.get("top_p") != 1.0 or schedule.get("max_new_tokens") != 256:
        raise ValueError("A schedule sampling recipe is unsupported")
    eos = schedule.get("eos_token_id")
    if type(eos) is not int or not 0 <= eos <= UINT32_MAX:
        raise ValueError("A schedule EOS ID is malformed")
    if (eos in response and (response[-1] != eos or response.count(eos) != 1)) or (eos not in response and len(response) != 256):
        raise ValueError("A response must stop at first EOS or the 256-token cap")
    identity = schedule.get("identity")
    if not isinstance(identity, dict) or set(identity) != set(IDENTITY_KEYS) or any(not _is_sha256(identity.get(k)) for k in IDENTITY_KEYS):
        raise ValueError("A schedule identity hashes are incomplete")
    checkpoint_manifest = schedule.get("checkpoint_manifest")
    if not isinstance(checkpoint_manifest, dict) or not isinstance(checkpoint_manifest.get("artifacts"), dict) or not isinstance(checkpoint_manifest.get("shards"), dict) or not checkpoint_manifest["shards"]:
        raise ValueError("A checkpoint manifest is incomplete")
    checkpoint_identity = canonical_sha256({
        "artifacts": checkpoint_manifest["artifacts"],
        "shards": checkpoint_manifest["shards"],
    })
    if checkpoint_identity != identity["checkpoint_identity_sha256"] or checkpoint_manifest["artifacts"].get("config.json") != identity["model_config_sha256"]:
        raise ValueError("A checkpoint manifest differs from its common identity hashes")
    runtime_manifest = schedule.get("runtime_identity_manifest")
    if not isinstance(runtime_manifest, dict) or canonical_sha256(runtime_manifest) != identity["runtime_identity_sha256"]:
        raise ValueError("A runtime manifest differs from its common identity hash")
    tokenizer_hashes = schedule.get("tokenizer_files_sha256")
    if not isinstance(tokenizer_hashes, dict) or not tokenizer_hashes or canonical_sha256(tokenizer_hashes) != identity["tokenizer_identity_sha256"]:
        raise ValueError("A tokenizer manifest differs from its common identity hash")
    serving = schedule.get("serving_config")
    serving_hash = schedule.get("serving_config_sha256")
    if not isinstance(serving, dict) or not _is_sha256(serving_hash) or canonical_sha256(serving) != serving_hash:
        raise ValueError("A schedule full serving-config digest is invalid")
    semantic_serving = {key: value for key, value in serving.items() if key != "effective_engine_config_raw"}
    semantic_hash = schedule.get("serving_config_semantic_sha256")
    if not _is_sha256(semantic_hash) or canonical_sha256(semantic_serving) != semantic_hash:
        raise ValueError("A schedule serving-config semantic digest is invalid")
    effective = serving.get("effective_engine_config")
    if not isinstance(effective, dict) or effective.get("tensor_parallel_size") != 1 or effective.get("true_vocab_size") not in (0, None):
        raise ValueError("A serving recipe must use TP1 and leave true-vocabulary masking disabled")
    if effective.get("online_quant_config") != {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]}:
        raise ValueError("A serving recipe does not bind the pinned MXFP4-2D and lm_head exclusion")
    if schedule.get("tokenizer_asset_manifest_schema") != "hf-tokenizer-assets-v1":
        raise ValueError("A schedule tokenizer matcher is unsupported")
    generation_logprobs = schedule.get("generation_logprobs")
    if not isinstance(generation_logprobs, list) or len(generation_logprobs) != len(response):
        raise ValueError("A chosen-token log-probability count does not match the response")
    if any(type(v) not in (int, float) or not math.isfinite(float(v)) for v in generation_logprobs):
        raise ValueError("A chosen-token log-probabilities must be finite numbers")
    return {
        "run_id": run_id,
        "prompt": prompt,
        "response": response,
        "mask": mask,
        "identity": identity,
        "checkpoint_manifest": checkpoint_manifest,
        "runtime_identity_manifest": runtime_manifest,
        "tokenizer_files_sha256": tokenizer_hashes,
        "prompt_sha256": prompt_hash,
        "response_sha256": response_hash,
        "attention_sha256": hashlib.sha256(bytes(mask)).hexdigest(),
        "serving_config_sha256": serving_hash,
        "serving_config_semantic_sha256": semantic_hash,
        "eos_token_id": eos,
        "schedule_sha256": canonical_sha256(schedule),
        "a_logprobs": [float(v) for v in generation_logprobs],
        "serving_config": serving,
    }


def _validate_b_receipt(receipt: Mapping[str, Any], schedule: Mapping[str, Any], width: int) -> list[dict[str, Any]]:
    n = len(schedule["response"])
    if receipt.get("schema") != B_RECEIPT_SCHEMA or receipt.get("status") != "complete":
        raise ValueError("B receipt is incomplete or has an unsupported schema")
    if receipt.get("run_id") != schedule["run_id"] or receipt.get("arm") != "mxfp4_native":
        raise ValueError("B receipt run or arm differs from A")
    if receipt.get("identity") != schedule["identity"]:
        raise ValueError("B checkpoint/runtime/tokenizer identities differ from A")
    if receipt.get("checkpoint_manifest") != schedule["checkpoint_manifest"] or receipt.get("runtime_identity_manifest") != schedule["runtime_identity_manifest"] or receipt.get("tokenizer_files_sha256") != schedule["tokenizer_files_sha256"]:
        raise ValueError("B checkpoint/runtime/tokenizer manifests differ from A")
    if receipt.get("sampling") != {"temperature": 1.0, "top_k": -1, "top_p": 1.0, "max_new_tokens": 256}:
        raise ValueError("B sampling settings differ from the A schedule")
    if receipt.get("prompt_token_ids_sha256") != schedule["prompt_sha256"] or receipt.get("response_token_ids_sha256") != schedule["response_sha256"]:
        raise ValueError("B token hashes differ from the A schedule")
    if receipt.get("attention_mask_sha256") != schedule["attention_sha256"]:
        raise ValueError("B attention mask differs from A")
    if receipt.get("serving_config_sha256") != schedule["serving_config_sha256"]:
        raise ValueError("B full serving-config hash differs from A")
    if receipt.get("logits_semantics") != "RLHFModelRunner postprocess sampler-input logits after any configured true-vocabulary masking":
        raise ValueError("B logits semantics are not the pinned sampler-input boundary")
    if receipt.get("actual_logit_support_width") != width or receipt.get("logit_shape") != [n, width]:
        raise ValueError("B full-logit shape differs from the NPY payload")
    if receipt.get("sample_steps") != n or receipt.get("returned_response_token_count") != n:
        raise ValueError("B sampled row count differs from A response length")
    if receipt.get("returned_response_token_ids_sha256") != schedule["response_sha256"]:
        raise ValueError("B returned response IDs differ from A")
    if receipt.get("eos_token_id_sha256") != _token_ids_sha256([schedule["eos_token_id"]]):
        raise ValueError("B EOS token identity differs from A")
    sampler = receipt.get("sampler_support")
    if not isinstance(sampler, dict):
        raise ValueError("B sampler support receipt is missing")
    if (
        sampler.get("width_by_forward") != [width] * n
        or sampler.get("finite_count_by_forward") != [width] * n
        or sampler.get("contiguous_prefix_by_forward") != [True] * n
    ):
        raise ValueError("B sampler-input logit support is not full-width and contiguous")
    rows = receipt.get("per_forward")
    if not isinstance(rows, list) or len(rows) != n:
        raise ValueError("B per-forward receipt count differs from response length")
    prompt_len = len(schedule["prompt"])
    for step, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("sample_step") != step or row.get("target_token_id_sha256") != _token_ids_sha256([schedule["response"][step]]):
            raise ValueError("B per-forward target order differs from A response token order")
        if step == 0:
            if row.get("is_prefill") is not True or row.get("input_ids_sha256") != schedule["prompt_sha256"] or row.get("scheduled_tokens") != prompt_len or row.get("position_first") != 0 or row.get("position_last") != prompt_len - 1:
                raise ValueError("B prefill input or position receipt differs from A prompt")
        else:
            prior = schedule["response"][step - 1]
            position = prompt_len + step - 1
            if row.get("is_prefill") is not False or row.get("input_ids_sha256") != _token_ids_sha256([prior]) or row.get("scheduled_tokens") != 1 or row.get("position_first") != position or row.get("position_last") != position:
                raise ValueError("B decode input or position receipt differs from A teacher-forced prefix")
    return rows


def _validate_c_receipt(receipt: Mapping[str, Any], schedule: Mapping[str, Any]) -> list[float]:
    n = len(schedule["response"])
    width = len(schedule["prompt"]) + n
    if receipt.get("schema") != C_RECEIPT_SCHEMA or receipt.get("status") != "private_actor_forward_complete":
        raise ValueError("C actor receipt is incomplete or has an unsupported schema")
    if receipt.get("run_id") != schedule["run_id"] or receipt.get("arm") != "mxfp4_native" or receipt.get("precision") != "mxfp4":
        raise ValueError("C actor run or precision differs from A")
    if receipt.get("identity") != schedule["identity"] or receipt.get("response_token_ids_sha256") != schedule["response_sha256"] or receipt.get("prompt_token_ids_sha256") != schedule["prompt_sha256"]:
        raise ValueError("C checkpoint/runtime/tokenizer/token identities differ from A")
    if receipt.get("checkpoint_manifest") != schedule["checkpoint_manifest"] or receipt.get("runtime_identity_manifest") != schedule["runtime_identity_manifest"] or receipt.get("tokenizer_files_sha256") != schedule["tokenizer_files_sha256"]:
        raise ValueError("C checkpoint/runtime/tokenizer manifests differ from A")
    if receipt.get("attention_mask_sha256") != schedule["attention_sha256"] or receipt.get("schedule_sha256") != schedule["schedule_sha256"]:
        raise ValueError("C mask or canonical schedule identity differs from A")
    if receipt.get("serving_config_sha256") != schedule["serving_config_sha256"]:
        raise ValueError("C serving-config identity differs from A")
    if receipt.get("tokenizer_asset_manifest_schema") not in (None, "hf-tokenizer-assets-v1"):
        raise ValueError("C tokenizer asset matcher differs from A")
    verified_tokenizer = receipt.get("verified_tokenizer_identity")
    if (
        not isinstance(verified_tokenizer, dict)
        or verified_tokenizer.get("status") != "schedule_identity_bound"
        or verified_tokenizer.get("matcher") != "hf-tokenizer-assets-v1"
        or verified_tokenizer.get("sha256") != schedule["identity"]["tokenizer_identity_sha256"]
        or verified_tokenizer.get("files_sha256") != schedule["tokenizer_files_sha256"]
        or verified_tokenizer.get("asset_count") != len(schedule["tokenizer_files_sha256"])
    ):
        raise ValueError("C verified tokenizer identity differs from A")
    if receipt.get("response_token_count") != n or receipt.get("sequence_width") != width:
        raise ValueError("C response or full-sequence width differs from A")
    expected_positions = list(range(len(schedule["prompt"]) - 1, width - 1))
    if receipt.get("response_logprob_positions") != expected_positions:
        raise ValueError("C shifted response-logprob positions differ from A/B alignment")
    if receipt.get("optimizer_step_applied") is not False or receipt.get("train_step_called") is not False or receipt.get("optimizer_step_called") is not False:
        raise ValueError("C receipt does not prove a no-update actor forward")
    if receipt.get("actor_alignment_mode") != "LUMENRL_ATOM_OP_ALIGNMENT=0; LUMENRL_ATOM_TRUE_VOCAB_SIZE unset":
        raise ValueError("C actor route does not prove the pinned unmasked native alignment mode")
    inventory = receipt.get("live_precision_inventory")
    if (
        not isinstance(inventory, dict)
        or inventory.get("status") != "verified"
        or inventory.get("precision") != "mxfp4_dynamic_from_fp32_or_bf16_actor_master"
        or inventory.get("target_count") != 7 * inventory.get("layer_count", 0)
        or inventory.get("mxfp4_marker_count") != inventory.get("target_count")
        or inventory.get("activation_quantizer_marker_count") != inventory.get("target_count")
        or inventory.get("packed_weight_count") != 0
        or inventory.get("lm_head", {}).get("mxfp4_marked") is not False
    ):
        raise ValueError("C live actor precision inventory is not verified")
    compute = receipt.get("actor_compute_precision_receipt")
    if (
        not isinstance(compute, dict)
        or compute.get("status") != "verified"
        or compute.get("dtype") != "torch.bfloat16"
        or compute.get("target_count") != inventory.get("target_count")
        or compute.get("lm_head_count") != 1
    ):
        raise ValueError("C actor compute precision receipt is not verified")
    dispatch = receipt.get("public_aiter_mxfp4_gemm_dispatch")
    counts = dispatch.get("counts") if isinstance(dispatch, dict) else None
    operands = dispatch.get("actual_operand_receipt") if isinstance(dispatch, dict) else None
    if (
        not isinstance(counts, dict)
        or not isinstance(counts.get("attempts"), int)
        or counts["attempts"] <= 0
        or counts.get("returns", 0) <= 0
        or counts.get("exceptions") != 0
        or not isinstance(operands, dict)
        or operands.get("calls") != counts["attempts"]
    ):
        raise ValueError("C does not prove a successful public AITER MXFP4 GEMM dispatch")
    signatures = operands.get("operand_signatures")
    if not isinstance(signatures, list) or len(signatures) != counts["attempts"]:
        raise ValueError("C public AITER operand signatures are incomplete")
    for signature in signatures:
        _validate_mxfp4_operand_signature(signature)

    model_input = receipt.get("actual_model_input")
    if not isinstance(model_input, dict) or model_input.get("input_ids_shape") != [1, width] or model_input.get("input_ids_dtype") != "torch.int64":
        raise ValueError("C actual input shape or dtype differs from the A schedule")
    input_bytes = b"".join(struct.pack("<q", value) for value in [*schedule["prompt"], *schedule["response"]])
    expected_input_hash = hashlib.sha256(input_bytes).hexdigest()
    if model_input.get("input_ids_sha256") != expected_input_hash:
        raise ValueError("C actual model input IDs differ from A token order")
    pos_shape = model_input.get("position_ids_shape")
    pos_hash = model_input.get("position_ids_sha256")
    if not isinstance(pos_shape, list) or any(type(dim) is not int or dim <= 0 for dim in pos_shape) or math.prod(pos_shape) != width or not _is_sha256(pos_hash):
        raise ValueError("C actual position ID shape or hash receipt is missing")
    expected_pos_bytes = b"".join(struct.pack("<q", value) for value in range(width))
    if pos_hash != hashlib.sha256(expected_pos_bytes).hexdigest():
        raise ValueError("C actual position ID values are not the shared unpadded sequence positions")
    input_descriptor = {
        key: model_input.get(key)
        for key in ("input_ids_sha256", "input_ids_shape", "input_ids_dtype", "position_ids_sha256", "position_ids_shape")
    }
    if model_input.get("sha256") != canonical_sha256(input_descriptor):
        raise ValueError("C actual input descriptor hash is inconsistent")
    model_output = receipt.get("actual_model_output")
    if (
        not isinstance(model_output, dict)
        or model_output.get("shape") != [1, width - 1]
        or model_output.get("dtype") not in ("torch.float32", "torch.bfloat16", "torch.float16")
        or model_output.get("scope") != "complete shifted log_probs returned by LumenActorWorker.compute_log_probs"
        or not _is_sha256(model_output.get("sha256"))
    ):
        raise ValueError("C shifted model output shape or hash is malformed")
    values = receipt.get("private_response_log_probs")
    if not isinstance(values, list) or len(values) != n or any(type(value) not in (int, float) or not math.isfinite(float(value)) for value in values):
        raise ValueError("C private response log-probabilities do not align to A")
    response_hash = hashlib.sha256(b"".join(struct.pack("<f", float(value)) for value in values)).hexdigest()
    if receipt.get("private_response_log_probs_sha256_f32le") != response_hash:
        raise ValueError("C private response log-probability digest is invalid")
    return [float(value) for value in values]


def _read_float32_npy(path: Path, expected_shape: tuple[int, int]) -> tuple[dict[str, Any], int]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("B logits path must be an existing regular file")
    with path.open("rb") as stream:
        magic = stream.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError("B logits artifact is not a NumPy .npy file")
        version_bytes = stream.read(2)
        if len(version_bytes) != 2:
            raise ValueError("B logits NPY header is truncated")
        major, minor = version_bytes
        if major == 1:
            header_len = struct.unpack("<H", stream.read(2))[0]
            length_bytes = 2
        elif major in (2, 3):
            header_len = struct.unpack("<I", stream.read(4))[0]
            length_bytes = 4
        else:
            raise ValueError("B logits NPY version is unsupported")
        header_bytes = stream.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError("B logits NPY header is truncated")
        try:
            header = ast.literal_eval(header_bytes.decode("latin1").strip())
        except (SyntaxError, ValueError) as exc:
            raise ValueError("B logits NPY header is invalid") from exc
        if not isinstance(header, dict) or header.get("fortran_order") is not False or tuple(header.get("shape", ())) != expected_shape:
            raise ValueError("B logits NPY shape or memory order differs from its receipt")
        descr = header.get("descr")
        if descr not in ("<f4", "=f4"):
            raise ValueError("B logits NPY dtype must be little-endian float32")
        data_offset = 6 + 2 + length_bytes + header_len
    expected_size = data_offset + math.prod(expected_shape) * 4
    if path.stat().st_size != expected_size:
        raise ValueError("B logits NPY byte length does not match the declared shape")
    return header, data_offset


def _validate_mxfp4_operand_signature(signature: Any) -> None:
    if not isinstance(signature, dict):
        raise ValueError("C AITER operand signature must be an object")
    dtypes = signature.get("dtypes")
    shapes = signature.get("shapes")
    sizes = signature.get("element_sizes")
    if not isinstance(dtypes, list) or len(dtypes) < 4 or dtypes[:4] != ["torch.uint8"] * 4:
        raise ValueError("C AITER MXFP4 GEMM operands must use packed uint8 payload/scale dtype")
    if not isinstance(shapes, list) or len(shapes) < 4 or not isinstance(sizes, list) or len(sizes) < 4 or sizes[:4] != [1] * 4:
        raise ValueError("C AITER MXFP4 GEMM operand shape/storage receipts are incomplete")
    normalized = []
    for shape in shapes[:4]:
        if not isinstance(shape, list) or len(shape) != 2 or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError("C AITER MXFP4 GEMM payload/scale operands must have positive 2D shapes")
        normalized.append(tuple(shape))
    activation, weight, activation_scale, weight_scale = normalized
    if activation[1] % 16:
        raise ValueError("C AITER MXFP4 packed K must encode complete 32-value blocks")
    scale_cols = activation[1] // 16
    if weight[1] != activation[1] or activation_scale != (activation[0], scale_cols) or weight_scale != (weight[0], scale_cols):
        raise ValueError("C AITER MXFP4 packed payload and scale shapes do not align")


def _npy_logprobs(path: Path, offset: int, targets: list[int], width: int) -> list[float]:
    values: list[float] = []
    with path.open("rb") as stream:
        stream.seek(offset)
        for target in targets:
            raw = stream.read(width * 4)
            if len(raw) != width * 4:
                raise ValueError("B logits NPY row is truncated")
            row = [value[0] for value in struct.iter_unpack("<f", raw)]
            if len(row) != width or any(not math.isfinite(value) for value in row):
                raise ValueError("B unmasked sampler-input logits must be finite across the full support")
            if not 0 <= target < width:
                raise ValueError("A response token is outside B logit support")
            maximum = max(row)
            log_z = maximum + math.log(math.fsum(math.exp(value - maximum) for value in row))
            values.append(row[target] - log_z)
    return values


def _pearson(lhs: list[float], rhs: list[float]) -> float | None:
    if len(lhs) < 2:
        return None
    ml, mr = statistics.fmean(lhs), statistics.fmean(rhs)
    dl, dr = [v - ml for v in lhs], [v - mr for v in rhs]
    denom = math.sqrt(math.fsum(v * v for v in dl) * math.fsum(v * v for v in dr))
    return math.fsum(x * y for x, y in zip(dl, dr)) / denom if denom > 0 else None


def _comparison(lhs_name: str, lhs: list[float], rhs_name: str, rhs: list[float]) -> dict[str, Any]:
    if len(lhs) != len(rhs) or not lhs:
        raise ValueError("pairwise log-probability vectors must have equal nonzero lengths")
    errors = [a - b for a, b in zip(lhs, rhs)]
    abs_errors = [abs(value) for value in errors]
    sorted_abs = sorted(abs_errors)
    p95_index = min(len(sorted_abs) - 1, math.ceil(0.95 * len(sorted_abs)) - 1)
    return {
        "lhs": lhs_name,
        "rhs": rhs_name,
        "token_count": len(lhs),
        "lhs_mean": statistics.fmean(lhs),
        "rhs_mean": statistics.fmean(rhs),
        "mean_signed_error_lhs_minus_rhs": statistics.fmean(errors),
        "mean_absolute_error": statistics.fmean(abs_errors),
        "root_mean_square_error": math.sqrt(statistics.fmean(value * value for value in errors)),
        "max_absolute_error": max(abs_errors),
        "p95_absolute_error": sorted_abs[p95_index],
        "pearson_correlation": _pearson(lhs, rhs),
    }


def reduce_triad(
    schedule: Mapping[str, Any],
    b_receipt: Mapping[str, Any],
    b_logits_path: Path,
    c_receipt: Mapping[str, Any],
    *,
    artifact_hashes: Mapping[str, str],
) -> dict[str, Any]:
    a = _validate_schedule(schedule)
    width = b_receipt.get("actual_logit_support_width")
    if type(width) is not int or width <= 0:
        raise ValueError("B actual sampler support width is missing")
    _validate_b_receipt(b_receipt, a, width)
    if b_receipt.get("logits_file") != b_logits_path.name or b_receipt.get("logits_sha256") != sha256_file(b_logits_path):
        raise ValueError("B logits file name or content hash differs from its receipt")
    _, data_offset = _read_float32_npy(b_logits_path, (len(a["response"]), width))
    b_values = _npy_logprobs(b_logits_path, data_offset, a["response"], width)
    c_values = _validate_c_receipt(c_receipt, a)
    if not isinstance(artifact_hashes, Mapping) or any(not _is_sha256(v) for v in artifact_hashes.values()):
        raise ValueError("reducer input artifact hashes are incomplete")
    return {
        "schema": OUTPUT_SCHEMA,
        "status": "complete",
        "classification": "single-prompt descriptive diagnostic; not a population estimate",
        "run_id": a["run_id"],
        "identity": dict(a["identity"]),
        "token_schedule_sha256": a["schedule_sha256"],
        "prompt_token_ids_sha256": a["prompt_sha256"],
        "response_token_ids_sha256": a["response_sha256"],
        "attention_mask_sha256": a["attention_sha256"],
        "serving_config_sha256": a["serving_config_sha256"],
        "serving_config_semantic_sha256": a["serving_config_semantic_sha256"],
        "response_token_count": len(a["response"]),
        "b_logit_shape": b_receipt["logit_shape"],
        "b_logit_dtype": "float32",
        "b_logit_support_width": width,
        "b_logprob_method": "stable log-softmax of each B sampler-input full-logit row at the A response token",
        "c_logprob_dtype": c_receipt["actual_model_output"]["dtype"],
        "input_artifact_sha256": dict(artifact_hashes),
        "comparisons": {
            "A-B": _comparison("A", a["a_logprobs"], "B", b_values),
            "B-C": _comparison("B", b_values, "C", c_values),
            "A-C": _comparison("A", a["a_logprobs"], "C", c_values),
        },
        "publication_scope": "aggregate statistics only; no token IDs, logits, or per-token log-probabilities",
        "created_unix_ns": time.time_ns(),
    }


def reduce_files(schedule_path: Path, b_receipt_path: Path, b_logits_path: Path, c_receipt_path: Path) -> dict[str, Any]:
    schedule = _read_json(schedule_path, "A schedule")
    b_receipt = _read_json(b_receipt_path, "B receipt")
    c_receipt = _read_json(c_receipt_path, "C receipt")
    artifacts = {
        "a_schedule": sha256_file(schedule_path),
        "b_receipt": sha256_file(b_receipt_path),
        "b_logits": sha256_file(b_logits_path),
        "c_receipt": sha256_file(c_receipt_path),
    }
    return reduce_triad(schedule, b_receipt, b_logits_path, c_receipt, artifact_hashes=artifacts)


def _write_output(path: Path, result: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError("refusing to overwrite an existing public reducer output")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(dict(result), sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--b-receipt", type=Path, required=True)
    parser.add_argument("--b-logits", type=Path, required=True)
    parser.add_argument("--c-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = reduce_files(args.schedule, args.b_receipt, args.b_logits, args.c_receipt)
    _write_output(args.output, result)
    print(json.dumps({"status": "complete", "output": str(args.output), "comparisons": list(result["comparisons"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
