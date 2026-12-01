"""Private no-update Lumen actor endpoint for the MXFP4 logprob triad."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
import time
from typing import Any, Mapping


SCHEMA = "mx-logprob-triad-schedule-v1"
PRIVATE_RESULT_SCHEMA = "mx-logprob-triad-actor-c-private-v1"
TOKENIZER_ASSET_MATCHER = "hf-tokenizer-assets-v1"
UINT32_MAX = (1 << 32) - 1
EXPECTED_QWEN3_PROJECTIONS = frozenset({
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
})
LAYER_PROJECTION = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
EXPECTED_IDENTITY_KEYS = (
    "checkpoint_identity_sha256",
    "model_config_sha256",
    "runtime_identity_sha256",
    "tokenizer_identity_sha256",
)
PINNED_LUMEN_SOURCE_HASHES = {
    "lumen/__init__.py": "65773f060b2786feb411e60cfd9c73cb8b65e88452932c0ebdc9d5f252337de5",
    "lumen/config.py": "ade36c97e2d8c2c6b3c3704bf0b9c807441a5cb17d8488dc12c012f2a43a6317",
    "lumen/quantize/__init__.py": "4b079987a4a7cdc3f7e07133570d79809278c78d8e2037210f5532d175632c7a",
    "lumen/modules/quantize.py": "9fe77d869ac69bfe74e494445503a5efbb67a3d426ab8569931347426a81ddbc",
    "lumen/ops/quantize/linear.py": "fccc90508884b12a4a22cf0d9377b03a959bfd15568bc9a7b2b473b3525b2819",
}
PINNED_AITER_MODULES = {
    "aiter_gemm": "aiter.ops.gemm_op_a4w4",
    "aiter_config": "aiter.jit.core",
    "aiter_gemm_common": "aiter.ops.gemm_op_common",
    "aiter_weight_shuffle": "aiter.ops.shuffle",
    "aiter_scale_shuffle": "aiter.ops.triton.utils.shuffle",
}
NATIVE_SERVING_ENV = {
    "LUMENRL_ATOM_OP_ALIGNMENT": "0",
    "LUMEN_ATOM_MAIN_AITER_COMPAT": "0",
    "LUMEN_ATOM_NATIVE_MXFP4_GRAPH": "1",
    "LUMEN_ATOM_MXFP4_2D": "1",
    "ATOM_FORCE_ATTN_TRITON": "0",
    "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM": "1",
    "LUMEN_FAST_QUANT_DISPATCH": "1",
}
GRAPH_CAPTURE_KEYS = {"cudagraph_capture_sizes", "cuda_graph_capture_sizes"}


@dataclass(frozen=True)
class ValidatedSchedule:
    run_id: str
    scratch_root: str
    prompt_token_ids: tuple[int, ...]
    response_token_ids: tuple[int, ...]
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    response_logprob_positions: tuple[int, ...]
    prompt_token_ids_sha256: str
    response_token_ids_sha256: str
    attention_mask_sha256: str
    schedule_sha256: str
    identity: dict[str, str]
    checkpoint_manifest: dict[str, Any]
    runtime_identity_manifest: dict[str, Any]
    tokenizer_files_sha256: dict[str, str]
    serving_config: dict[str, Any]
    serving_config_sha256: str
    serving_graph_size: int
    temperature: float
    top_k: int
    top_p: float
    max_new_tokens: int
    eos_token_id: int | None


def _token_ids_sha256(values: tuple[int, ...] | list[int]) -> str:
    return hashlib.sha256(b"".join(struct.pack("<I", item) for item in values)).hexdigest()


def _mask_sha256(values: tuple[int, ...] | list[int]) -> str:
    return hashlib.sha256(bytes(values)).hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_mxfp4_operand_signature(signature: Mapping[str, Any]) -> None:
    """Validate Lumen's packed uint8 `(M,K/2) × (N,K/2)` GEMM contract.

    The E2M1 values are two nibbles packed into each uint8 payload byte. Lumen
    passes those byte tensors and uint8 E8M0 scale tensors directly to AITER;
    `torch.float4_e2m1fn_x2` is not the runtime tensor dtype at this boundary.
    """
    dtypes = signature.get("dtypes")
    shapes = signature.get("shapes")
    if not isinstance(dtypes, list) or len(dtypes) < 4 or any(dtype != "torch.uint8" for dtype in dtypes[:4]):
        raise ValueError("public MXFP4 GEMM must receive uint8 payload and E8M0 scale tensors")
    if not isinstance(shapes, list) or len(shapes) < 4:
        raise ValueError("public MXFP4 GEMM receipt must include four tensor shapes")
    element_sizes = signature.get("element_sizes")
    if isinstance(element_sizes, list) and len(element_sizes) >= 4 and any(size != 1 for size in element_sizes[:4]):
        raise ValueError("public MXFP4 payload and E8M0 scales must use one-byte uint8 storage")
    normalized: list[tuple[int, int]] = []
    for shape in shapes[:4]:
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 2
            or any(type(dim) is not int or dim <= 0 for dim in shape)
        ):
            raise ValueError("public MXFP4 payload and scale tensors must have positive 2D shapes")
        normalized.append((shape[0], shape[1]))
    activation, weight, activation_scale, weight_scale = normalized
    packed_k = activation[1]
    if packed_k % 16:
        raise ValueError("packed MXFP4 K dimension must encode a multiple of 32 values")
    expected_scale_cols = packed_k // 16
    if (
        weight[1] != packed_k
        or activation_scale != (activation[0], expected_scale_cols)
        or weight_scale != (weight[0], expected_scale_cols)
    ):
        raise ValueError("public MXFP4 GEMM payload/scale shapes do not match packed K and row dimensions")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_pinned_lumen_sources() -> dict[str, str]:
    """Verify the exact five Lumen files frozen for FINAL3 actor MXFP4."""
    import importlib

    root_module = importlib.import_module("lumen")
    root_file = Path(root_module.__file__).resolve(strict=True)
    package_root = root_file.parent
    actual = {}
    for relative, expected in PINNED_LUMEN_SOURCE_HASHES.items():
        path = (package_root / Path(relative).relative_to("lumen")).resolve(strict=True)
        _require(path.is_relative_to(package_root), f"pinned Lumen source escaped package root: {relative}")
        digest = _file_sha256(path)
        if digest != expected:
            raise RuntimeError(f"live Lumen source differs from FINAL3 pin: {relative} sha256={digest}")
        actual[relative] = digest
    return actual


def verify_common_aiter_sources(expected_sources: Mapping[str, Any]) -> dict[str, str]:
    """Compare source files from the A/B runtime identity manifest against this actor runtime."""
    import importlib

    expected_aiter = {key: value for key, value in expected_sources.items() if key.startswith("aiter_")}
    _require(bool(expected_aiter), "runtime manifest has no pinned common AITER source hashes")
    _require(set(expected_aiter).issubset(PINNED_AITER_MODULES),
             f"runtime manifest contains unknown AITER source keys: {sorted(set(expected_aiter) - set(PINNED_AITER_MODULES))}")
    actual = {}
    for key, module_name in PINNED_AITER_MODULES.items():
        if key not in expected_aiter:
            continue
        module = importlib.import_module(module_name)
        path = inspect.getsourcefile(module) or getattr(module, "__file__", None)
        _require(path is not None and Path(path).is_file(), f"cannot locate common AITER source: {module_name}")
        digest = _file_sha256(Path(path))
        if digest != expected_aiter[key]:
            raise RuntimeError(f"common AITER source differs from A/B runtime manifest: {key}")
        actual[key] = digest
    return actual


def tokenizer_asset_hashes(model_path: Path) -> dict[str, str]:
    """Hash the pinned tokenizer asset set using model-relative POSIX paths."""
    root = Path(model_path).resolve(strict=True)
    hashes: dict[str, str] = {}
    exact_names = {
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"
    }

    def is_tokenizer_asset(relative: Path) -> bool:
        name = relative.name
        lower = name.lower()
        return (
            lower in exact_names
            or lower.startswith("vocab")
            or lower.startswith("merges")
            or lower.startswith("chat_template")
            or lower.endswith((".model", ".tiktoken"))
        )

    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if not is_tokenizer_asset(relative):
            continue
        if path.is_dir() and not path.is_symlink():
            continue
        _require(not path.is_symlink(), f"tokenizer asset must not be a symlink: {relative.as_posix()}")
        resolved = path.resolve(strict=True)
        _require(resolved.is_relative_to(root) and resolved.is_file(),
                 f"tokenizer asset escaped the mounted model root: {relative.as_posix()}")
        digest = hashlib.sha256()
        with resolved.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        hashes[relative.as_posix()] = digest.hexdigest()
    _require(bool(hashes), "mounted model root contains no recognized tokenizer assets")
    return dict(sorted(hashes.items()))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _walk_mappings(value: Any):
    if isinstance(value, Mapping):
        yield value
        for nested in value.values():
            yield from _walk_mappings(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            yield from _walk_mappings(nested)


def _validate_native_serving_config(config: Mapping[str, Any]) -> None:
    captures = []
    found_env: dict[str, str] = {}
    for row in _walk_mappings(config):
        for key in GRAPH_CAPTURE_KEYS:
            if key not in row:
                continue
            value = row[key]
            _require(isinstance(value, list) and all(isinstance(item, int) and not isinstance(item, bool) for item in value),
                     f"serving {key} must be an integer list")
            captures.append(value)
        for key in NATIVE_SERVING_ENV:
            if key in row:
                value = row[key]
                if isinstance(value, bool):
                    value = "1" if value else "0"
                found_env[key] = str(value)
    expected_capture_sizes = list(range(1, 65))
    _require(bool(captures) and all(value == expected_capture_sizes for value in captures),
             "native FINAL3 serving graph captures must be exactly 1..64")
    _require(found_env == NATIVE_SERVING_ENV,
             f"serving config does not prove the pinned native MXFP4 route: found={found_env}")


def _token_list(value: Any, name: str, *, nonempty: bool) -> tuple[int, ...]:
    _require(isinstance(value, list), f"{name} must be a JSON integer list")
    _require(bool(value) if nonempty else True, f"{name} must not be empty")
    _require(
        all(isinstance(token, int) and not isinstance(token, bool) and 0 <= token <= UINT32_MAX for token in value),
        f"{name} must contain uint32 token IDs",
    )
    return tuple(value)


def validate_schedule(payload: Mapping[str, Any]) -> ValidatedSchedule:
    """Validate unified A/B/C input and derive Lumen's shifted response slice."""
    _require(isinstance(payload, Mapping), "schedule root must be an object")
    _require(payload.get("schema") == SCHEMA, "unsupported triad schedule schema")
    run_id = payload.get("run_id")
    _require(isinstance(run_id, str) and re.fullmatch(r"[A-Za-z0-9._-]{1,96}", run_id) is not None,
             "run_id must be a short identifier")
    scratch_root = payload.get("scratch_root")
    _require(isinstance(scratch_root, str) and bool(scratch_root), "scratch_root is required")
    _require(payload.get("arm") == "mxfp4_native", "C accepts only the native MXFP4 schedule")

    prompt = _token_list(payload.get("prompt_token_ids"), "prompt_token_ids", nonempty=True)
    response = _token_list(payload.get("response_token_ids"), "response_token_ids", nonempty=True)
    _require(len(response) <= 256, "response is longer than the fixed 256-token diagnostic limit")
    prompt_hash = payload.get("prompt_token_ids_sha256")
    response_hash = payload.get("response_token_ids_sha256")
    _require(_is_sha256(prompt_hash) and prompt_hash == _token_ids_sha256(prompt),
             "prompt token-ID hash does not match little-endian uint32 IDs")
    _require(_is_sha256(response_hash) and response_hash == _token_ids_sha256(response),
             "response token-ID hash does not match little-endian uint32 IDs")

    attention = payload.get("attention_mask")
    _require(isinstance(attention, list) and len(attention) == len(prompt) + len(response),
             "attention_mask length must equal prompt plus response IDs")
    _require(all(isinstance(item, int) and not isinstance(item, bool) and item in (0, 1) for item in attention),
             "attention_mask must contain only integer 0/1 values")
    attention_tuple = tuple(attention)
    _require(any(attention_tuple), "attention_mask must contain real tokens")
    first_active = attention_tuple.index(1)
    _require(first_active == 0 and all(attention_tuple),
             "batch-one triad attention_mask must be all ones for the full prompt/response sequence")

    temperature = payload.get("temperature")
    top_k = payload.get("top_k")
    top_p = payload.get("top_p")
    max_new_tokens = payload.get("max_new_tokens")
    eos_token_id = payload.get("eos_token_id")
    _require(isinstance(temperature, (int, float)) and not isinstance(temperature, bool) and float(temperature) == 1.0,
             "native FINAL3 diagnostic requires temperature=1.0")
    _require(top_k == -1 and not isinstance(top_k, bool), "native FINAL3 diagnostic requires top_k=-1")
    _require(isinstance(top_p, (int, float)) and not isinstance(top_p, bool) and float(top_p) == 1.0,
             "native FINAL3 diagnostic requires top_p=1.0")
    _require(max_new_tokens == 256 and not isinstance(max_new_tokens, bool), "max_new_tokens must be 256")
    _require(isinstance(eos_token_id, int) and not isinstance(eos_token_id, bool)
             and 0 <= eos_token_id <= UINT32_MAX,
             "eos_token_id must be a uint32 ID")
    has_eos = eos_token_id in response
    _require(
        (has_eos and response[-1] == eos_token_id and response.count(eos_token_id) == 1)
        or (not has_eos and len(response) == 256),
        "response IDs must end at the first EOS or reach the 256-token diagnostic limit",
    )

    identity = payload.get("identity")
    _require(isinstance(identity, Mapping), "identity mapping is missing")
    _require(set(identity) == set(EXPECTED_IDENTITY_KEYS), "identity must contain exactly the four triad identity hashes")
    _require(all(_is_sha256(identity.get(name)) for name in EXPECTED_IDENTITY_KEYS), "one or more triad identity hashes are malformed")

    checkpoint_manifest = payload.get("checkpoint_manifest")
    _require(isinstance(checkpoint_manifest, Mapping), "schedule must include the checkpoint hash manifest")
    checkpoint_artifacts = checkpoint_manifest.get("artifacts")
    checkpoint_shards = checkpoint_manifest.get("shards")
    _require(isinstance(checkpoint_artifacts, Mapping) and isinstance(checkpoint_shards, Mapping)
             and "config.json" in checkpoint_artifacts and bool(checkpoint_shards),
             "checkpoint_manifest must bind config.json and nonempty checkpoint shards")
    _require(all(isinstance(name, str) and _is_sha256(digest)
                 for name, digest in [*checkpoint_artifacts.items(), *checkpoint_shards.items()]),
             "checkpoint manifest paths or SHA-256 values are malformed")
    checkpoint_manifest = {"artifacts": dict(checkpoint_artifacts), "shards": dict(checkpoint_shards)}
    _require(identity["checkpoint_identity_sha256"] == _canonical_sha256(checkpoint_manifest),
             "checkpoint_identity_sha256 does not bind checkpoint_manifest")
    _require(identity["model_config_sha256"] == checkpoint_artifacts["config.json"],
             "model_config_sha256 differs from checkpoint config artifact")

    runtime_manifest = payload.get("runtime_identity_manifest")
    _require(isinstance(runtime_manifest, Mapping)
             and identity["runtime_identity_sha256"] == _canonical_sha256(runtime_manifest),
             "runtime_identity_sha256 does not bind runtime_identity_manifest")

    tokenizer_files = payload.get("tokenizer_files_sha256")
    _require(isinstance(tokenizer_files, Mapping) and bool(tokenizer_files),
             "schedule must include the tokenizer asset hash manifest")
    tokenizer_files = dict(tokenizer_files)
    _require(all(
        isinstance(name, str) and bool(name) and not name.startswith("/") and "\\" not in name
        and ".." not in Path(name).parts and Path(name).as_posix() == name and _is_sha256(digest)
        for name, digest in tokenizer_files.items()
    ), "tokenizer asset manifest paths or hashes are malformed")
    _require(identity["tokenizer_identity_sha256"] == _canonical_sha256(tokenizer_files),
             "tokenizer identity does not match the canonical tokenizer asset manifest")
    _require(payload.get("tokenizer_asset_manifest_schema") == TOKENIZER_ASSET_MATCHER,
             "tokenizer asset manifest schema is not the pinned hf-tokenizer-assets-v1 matcher")

    serving = payload.get("serving_config")
    serving_hash = payload.get("serving_config_sha256")
    _require(isinstance(serving, Mapping), "full A/B serving_config mapping is missing from the shared schedule")
    _require(_is_sha256(serving_hash) and serving_hash == _canonical_sha256(serving),
             "serving_config_sha256 does not match canonical JSON")
    _validate_native_serving_config(serving)
    graph_size = payload.get("serving_graph_size")
    _require(graph_size == 64 and not isinstance(graph_size, bool), "shared native serving graph size must be 64")

    input_ids = prompt + response
    # Lumen returns shifted [B,S-1] log-probs; each response target at input index t
    # is scored by the logit row at t-1.
    response_positions = tuple(range(len(prompt) - 1, len(input_ids) - 1))
    _require(len(response_positions) == len(response), "response target/logprob shift is inconsistent")
    return ValidatedSchedule(
        run_id=run_id,
        scratch_root=scratch_root,
        prompt_token_ids=prompt,
        response_token_ids=response,
        input_ids=input_ids,
        attention_mask=attention_tuple,
        response_logprob_positions=response_positions,
        prompt_token_ids_sha256=prompt_hash,
        response_token_ids_sha256=response_hash,
        attention_mask_sha256=_mask_sha256(attention_tuple),
        schedule_sha256=_canonical_sha256(payload),
        identity=dict(identity),
        checkpoint_manifest=checkpoint_manifest,
        runtime_identity_manifest=dict(runtime_manifest),
        tokenizer_files_sha256=tokenizer_files,
        serving_config=dict(serving),
        serving_config_sha256=serving_hash,
        serving_graph_size=graph_size,
        temperature=float(temperature),
        top_k=top_k,
        top_p=float(top_p),
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
    )


def response_logprob_values(log_probs: Any, schedule: ValidatedSchedule) -> list[float]:
    """Select finite chosen-token values at the exact prompt/response shift."""
    shape = getattr(log_probs, "shape", None)
    if shape is None:
        try:
            shape = (len(log_probs), len(log_probs[0]))
        except (TypeError, IndexError) as exc:
            raise ValueError("actor log_probs must have [1,S-1] shape") from exc
    if tuple(int(v) for v in shape) != (1, len(schedule.input_ids) - 1):
        raise ValueError(f"actor log_probs shape {tuple(shape)} is incompatible with [1,S-1]")
    values = []
    for position in schedule.response_logprob_positions:
        item = log_probs[0, position] if hasattr(log_probs, "shape") else log_probs[0][position]
        value = float(item.item() if callable(getattr(item, "item", None)) else item)
        if not math.isfinite(value):
            raise ValueError("actor response log_probs contain a nonfinite value")
        values.append(value)
    if len(values) != len(schedule.response_token_ids):
        raise ValueError("actor response log_probs count differs from sampled response IDs")
    return values


def _module_prefix(module_name: str, module: Any) -> str:
    prefix = getattr(module, "prefix", None)
    return prefix if isinstance(prefix, str) and prefix else module_name


def _tensor_storage_bytes(tensor: Any) -> int:
    if tensor is None or not callable(getattr(tensor, "numel", None)) or not callable(getattr(tensor, "element_size", None)):
        return 0
    return int(tensor.numel()) * int(tensor.element_size())


def validate_live_precision_inventory(model: Any, model_config: Mapping[str, Any]) -> dict[str, Any]:
    """Verify real Lumen actor master weights and the model's Qwen3 projection topology.

    The pinned Lumen actor keeps uniform FP32 or BF16 master parameters and
    quantizes them at forward time. Module markers prove configured weight and
    activation quantization; forward hooks later prove BF16 FSDP views.
    """
    named = getattr(model, "named_modules", None)
    _require(callable(named), "initialized Lumen actor model does not expose named_modules")
    _require(isinstance(model_config, Mapping), "mounted model config is required for live target validation")
    num_layers = model_config.get("num_hidden_layers")
    _require(isinstance(num_layers, int) and not isinstance(num_layers, bool) and num_layers > 0,
             "model config lacks a positive num_hidden_layers value")
    by_prefix: dict[str, Any] = {}
    heads = []
    for raw_name, module in named():
        prefix = _module_prefix(str(raw_name), module)
        if prefix in by_prefix and by_prefix[prefix] is not module:
            raise RuntimeError(f"duplicate live module prefix: {prefix}")
        by_prefix[prefix] = module
        if prefix == "lm_head" or prefix.endswith(".lm_head"):
            if getattr(module, "weight", None) is not None:
                heads.append((prefix, module, module.weight))

    _require(model_config.get("model_type") == "qwen3", "the pinned actor adapter expects a Qwen3 base model")
    layers: dict[int, dict[str, str]] = {}
    projection_names = EXPECTED_QWEN3_PROJECTIONS
    for prefix in by_prefix:
        match = LAYER_PROJECTION.fullmatch(prefix)
        if not match:
            continue
        layer_index, projection = int(match.group(1)), match.group(2)
        if projection in projection_names:
            targets = layers.setdefault(layer_index, {})
            if projection in targets:
                raise RuntimeError(f"duplicate live actor projection: model.layers.{layer_index}.{projection}")
            targets[projection] = prefix

    _require(set(layers) == set(range(num_layers)),
             f"live actor layer IDs {sorted(layers)} differ from model config 0..{num_layers - 1}")
    target_prefixes = []
    for index in range(num_layers):
        actual = set(layers[index])
        if actual != EXPECTED_QWEN3_PROJECTIONS:
            raise RuntimeError(f"unsupported live Qwen3 projection layout in layer {index}: {sorted(actual)}")
        target_prefixes.extend(layers[index][name] for name in sorted(actual))

    rows = []
    for prefix in target_prefixes:
        module = by_prefix[prefix]
        weight = getattr(module, "weight", None)
        _require(weight is not None, f"live actor projection weight is missing: {prefix}")
        weight_dtype = str(getattr(weight, "dtype", "unknown"))
        weight_shape = [int(v) for v in getattr(weight, "shape", ())]
        weight_bytes = _tensor_storage_bytes(weight)
        if (not any(kind in weight_dtype.lower() for kind in ("bfloat16", "float32")) or len(weight_shape) != 2
                or any(dim <= 0 for dim in weight_shape)
                or not callable(getattr(weight, "element_size", None))
                or weight_bytes != math.prod(weight_shape) * int(weight.element_size())):
            raise RuntimeError(f"live Lumen actor master projection is not a nonempty FP32/BF16 matrix: {prefix}")
        if (
            getattr(module, "_quant_enabled", False) is not True
            or getattr(module, "_quant_scaling_type", None) != "mxfp4"
            or getattr(module, "_lumen_scaling_type", None) != "mxfp4"
            or getattr(module, "_lumen_quantize_activation", False) is not True
            or getattr(module, "_lumen_block_size", None) != 32
            or getattr(module, "_quant_manager", None) is None
            or getattr(module, "_lumen_scaling_manager", None) is None
        ):
            raise RuntimeError(f"live Qwen3 projection lacks pinned MXFP4 weight/activation markers: {prefix}")
        rows.append({
            "name": f"{prefix}.weight",
            "module_class": f"{type(module).__module__}.{type(module).__qualname__}",
            "weight_dtype": weight_dtype,
            "weight_shape": weight_shape,
            "weight_storage_bytes": weight_bytes,
            "storage": f"{weight_dtype} actor master parameter; MXFP4 conversion is forward-time",
            "quant_scaling_type": "mxfp4",
            "quantize_activation": True,
            "quant_block_size": 32,
        })
    _require(len(heads) == 1, f"expected exactly one live lm_head, found {len(heads)}")
    head_name, head_module, head_weight = heads[0]
    head_dtype = str(getattr(head_weight, "dtype", "unknown"))
    if getattr(head_module, "_quant_enabled", False) or getattr(head_module, "_quant_scaling_type", None) == "mxfp4":
        raise RuntimeError("live lm_head must remain excluded from MXFP4 quantization")
    if not any(kind in head_dtype.lower() for kind in ("bfloat16", "float32")):
        raise RuntimeError("live lm_head master storage must be FP32 or BF16 before FSDP compute casting")
    head_storage = _tensor_storage_bytes(head_weight)
    _require(head_storage > 0, "live BF16 lm_head has no parameter storage")
    return {
        "status": "verified",
        "precision": "mxfp4_dynamic_from_fp32_or_bf16_actor_master",
        "target_count": len(rows),
        "target_names_sha256": _canonical_sha256([row["name"] for row in rows]),
        "target_names": [row["name"] for row in rows],
        "layer_count": num_layers,
        "projection_layout": "qwen3_separate_qkv_gate_up",
        "projection_dtype_counts": dict(Counter(row["weight_dtype"] for row in rows)),
        "packed_weight_count": 0,
        "mxfp4_marker_count": len(rows),
        "activation_quantizer_marker_count": sum(row["quantize_activation"] for row in rows),
        "targets": rows,
        "lm_head": {
            "name": f"{head_name}.weight",
            "mxfp4_marked": False,
            "weight_dtype": head_dtype,
            "weight_shape": [int(v) for v in getattr(head_weight, "shape", ())],
            "weight_storage_bytes": head_storage,
        },
    }


def _install_compute_precision_hooks(model: Any, inventory: Mapping[str, Any]) -> tuple[dict[str, Any], list[Any]]:
    """Observe the actual FSDP compute dtypes for all actor targets and lm_head."""
    by_prefix = {
        _module_prefix(str(name), module): module
        for name, module in model.named_modules()
    }
    target_names = [str(row["name"])[:-len(".weight")] for row in inventory["targets"]]
    head_name = str(inventory["lm_head"]["name"])[:-len(".weight")]
    expected = [*target_names, head_name]
    _require(len(set(expected)) == len(expected), "compute precision hook targets must be unique")
    observed: dict[str, list[dict[str, Any]]] = {name: [] for name in expected}
    handles = []

    for name in expected:
        module = by_prefix.get(name)
        _require(module is not None, f"live actor module disappeared before forward hook setup: {name}")

        def make_hook(module_name: str):
            def before_forward(current: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
                input_value = args[0] if args else kwargs.get("input")
                observed[module_name].append({
                    "input_dtype": str(getattr(input_value, "dtype", "unknown")),
                    "weight_dtype": str(getattr(getattr(current, "weight", None), "dtype", "unknown")),
                })
            return before_forward

        handles.append(module.register_forward_pre_hook(make_hook(name), with_kwargs=True))
    return observed, handles


def validate_compute_precision_receipt(
    observed: Mapping[str, list[Mapping[str, Any]]], inventory: Mapping[str, Any]
) -> dict[str, Any]:
    """Require each target projection and lm_head to execute once in BF16 views."""
    target_names = [str(row["name"])[:-len(".weight")] for row in inventory["targets"]]
    head_name = str(inventory["lm_head"]["name"])[:-len(".weight")]
    expected = [*target_names, head_name]
    if set(observed) != set(expected):
        raise ValueError("actor compute dtype receipt target set changed")
    rows = []
    for name in expected:
        calls = observed[name]
        if len(calls) != 1:
            raise RuntimeError(f"actor projection forward call count differs from one: {name}={len(calls)}")
        call = calls[0]
        if "bfloat16" not in str(call.get("input_dtype", "")).lower() or "bfloat16" not in str(call.get("weight_dtype", "")).lower():
            raise RuntimeError(f"actor compute did not use BF16 input and FSDP weight views: {name}={call}")
        rows.append({"name": name, **dict(call), "forward_calls": 1})
    return {
        "status": "verified",
        "target_count": len(target_names),
        "lm_head_count": 1,
        "dtype": "torch.bfloat16",
        "target_names_sha256": _canonical_sha256(target_names),
        "lm_head_name": head_name,
        "forward_calls": rows,
    }


def _install_public_gemm_operand_receipt(linear_module: Any) -> tuple[Any, dict[str, Any]]:
    """Observe packed uint8 payload/scale operands at public AITER MXFP4 GEMM."""
    original = getattr(linear_module, "gemm_afp4wfp4", None)
    _require(callable(original), "public AITER gemm_afp4wfp4 wrapper disappeared")
    receipt: dict[str, Any] = {"calls": 0, "operand_signatures": []}

    def observed(*args: Any, **kwargs: Any):
        receipt["calls"] += 1
        tensors = [arg for arg in args[:4] if callable(getattr(arg, "dtype", None)) or hasattr(arg, "dtype")]
        signature = {
            "positional_tensor_count": len(tensors),
            "dtypes": [str(getattr(arg, "dtype", "unknown")) for arg in args[:4]],
            "shapes": [[int(value) for value in getattr(arg, "shape", ())] for arg in args[:4]],
            "strides": [[int(value) for value in getattr(arg, "stride", lambda: ())()] for arg in args[:4]],
            "element_sizes": [int(arg.element_size()) if callable(getattr(arg, "element_size", None)) else None for arg in args[:4]],
        }
        receipt["operand_signatures"].append(signature)
        try:
            _validate_mxfp4_operand_signature(signature)
        except ValueError as exc:
            raise RuntimeError(f"public AITER GEMM did not receive the pinned packed MXFP4 layout: {signature}") from exc
        return original(*args, **kwargs)

    observed.__name__ = getattr(original, "__name__", "gemm_afp4wfp4")
    observed.__qualname__ = getattr(original, "__qualname__", observed.__name__)
    observed.__module__ = getattr(original, "__module__", "aiter.ops.triton.gemm.basic.gemm_afp4wfp4")
    linear_module.gemm_afp4wfp4 = observed
    return observed, receipt


def private_result_payload(
    schedule: ValidatedSchedule,
    *,
    actor_config_sha256: str,
    actor_source_hashes: Mapping[str, str],
    precision_inventory: Mapping[str, Any],
    model_input: Mapping[str, Any],
    model_output: Mapping[str, Any],
    response_log_probs: list[float],
    dispatch_receipt: Mapping[str, Any],
    compute_precision_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    if len(response_log_probs) != len(schedule.response_token_ids) or not all(math.isfinite(v) for v in response_log_probs):
        raise ValueError("private actor response log_probs do not align to the schedule")
    if not _is_sha256(actor_config_sha256):
        raise ValueError("actor runtime config SHA-256 is malformed")
    if not actor_source_hashes or any(not _is_sha256(v) for v in actor_source_hashes.values()):
        raise ValueError("live actor source hashes are missing or malformed")
    counts = dispatch_receipt.get("counts") if isinstance(dispatch_receipt.get("counts"), Mapping) else dispatch_receipt
    attempts, returns, exceptions = (counts.get("attempts"), counts.get("returns"), counts.get("exceptions"))
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (attempts, returns, exceptions)):
        raise ValueError("public AITER dispatch counts are malformed")
    if attempts <= 0 or returns <= 0 or exceptions != 0:
        raise ValueError("public AITER MXFP4 GEMM dispatch was not successful")
    actual_operands = dispatch_receipt.get("actual_operand_receipt")
    signatures = actual_operands.get("operand_signatures") if isinstance(actual_operands, Mapping) else None
    if (
        not isinstance(actual_operands, Mapping)
        or actual_operands.get("calls") != attempts
        or not isinstance(signatures, list)
        or len(signatures) != attempts
    ):
        raise ValueError("public AITER GEMM receipt is incomplete")
    try:
        for row in signatures:
            if not isinstance(row, Mapping):
                raise ValueError("operand signature is not an object")
            _validate_mxfp4_operand_signature(row)
    except ValueError as exc:
        raise ValueError("public AITER GEMM receipt did not verify packed uint8 MXFP4 payload/scale layout") from exc
    if (
        compute_precision_receipt.get("status") != "verified"
        or compute_precision_receipt.get("dtype") != "torch.bfloat16"
        or compute_precision_receipt.get("target_count") != precision_inventory.get("target_count")
        or compute_precision_receipt.get("lm_head_count") != 1
    ):
        raise ValueError("live actor forward compute precision receipt is not verified")
    if (
        precision_inventory.get("status") != "verified"
        or precision_inventory.get("precision") != "mxfp4_dynamic_from_fp32_or_bf16_actor_master"
        or precision_inventory.get("target_count") != 7 * precision_inventory.get("layer_count", 0)
        or precision_inventory.get("mxfp4_marker_count") != precision_inventory.get("target_count")
        or precision_inventory.get("activation_quantizer_marker_count") != precision_inventory.get("target_count")
        or precision_inventory.get("packed_weight_count") != 0
        or precision_inventory.get("lm_head", {}).get("mxfp4_marked") is not False
        or not any(dtype in str(precision_inventory.get("lm_head", {}).get("weight_dtype", "")).lower()
                   for dtype in ("bfloat16", "float32"))
    ):
        raise ValueError("live actor precision inventory is not verified")
    if not _is_sha256(model_input.get("sha256")) or not _is_sha256(model_output.get("sha256")):
        raise ValueError("actual model input/output hash receipts are missing")
    response_values_hash = hashlib.sha256(b"".join(struct.pack("<f", float(value)) for value in response_log_probs)).hexdigest()
    return {
        "schema": PRIVATE_RESULT_SCHEMA,
        "status": "private_actor_forward_complete",
        "run_id": schedule.run_id,
        "arm": "mxfp4_native",
        "precision": "mxfp4",
        "identity": dict(schedule.identity),
        "checkpoint_manifest": schedule.checkpoint_manifest,
        "runtime_identity_manifest": schedule.runtime_identity_manifest,
        "tokenizer_files_sha256": schedule.tokenizer_files_sha256,
        "verified_tokenizer_identity": {
            "status": "schedule_identity_bound",
            "sha256": schedule.identity["tokenizer_identity_sha256"],
            "asset_count": len(schedule.tokenizer_files_sha256),
            "files_sha256": schedule.tokenizer_files_sha256,
            "matcher": TOKENIZER_ASSET_MATCHER,
        },
        "prompt_token_ids_sha256": schedule.prompt_token_ids_sha256,
        "response_token_ids_sha256": schedule.response_token_ids_sha256,
        "attention_mask_sha256": schedule.attention_mask_sha256,
        "schedule_sha256": schedule.schedule_sha256,
        "prompt_token_count": len(schedule.prompt_token_ids),
        "response_token_count": len(schedule.response_token_ids),
        "sequence_width": len(schedule.input_ids),
        "response_logprob_positions": list(schedule.response_logprob_positions),
        "temperature": schedule.temperature,
        "top_k": schedule.top_k,
        "top_p": schedule.top_p,
        "max_new_tokens": schedule.max_new_tokens,
        "eos_token_id": schedule.eos_token_id,
        "serving_config": schedule.serving_config,
        "serving_config_sha256": schedule.serving_config_sha256,
        "serving_graph_size": schedule.serving_graph_size,
        "actor_endpoint_path": "LumenActorWorker.compute_log_probs packed full-sequence forward",
        "actor_alignment_mode": "LUMENRL_ATOM_OP_ALIGNMENT=0; LUMENRL_ATOM_TRUE_VOCAB_SIZE unset",
        "actor_runtime_config_sha256": actor_config_sha256,
        "actor_source_hashes": dict(actor_source_hashes),
        "live_precision_inventory": dict(precision_inventory),
        "actor_compute_precision_receipt": dict(compute_precision_receipt),
        "actual_model_input": dict(model_input),
        "actual_model_output": dict(model_output),
        "private_response_log_probs": [float(value) for value in response_log_probs],
        "private_response_log_probs_sha256_f32le": response_values_hash,
        "public_aiter_mxfp4_gemm_dispatch": dict(dispatch_receipt),
        "optimizer_step_applied": False,
        "train_step_called": False,
        "optimizer_step_called": False,
        "published_scope": "private only; root must publish aggregate statistics, never token IDs or per-token log-probs",
    }


def write_private_result(path: Path, result: Mapping[str, Any]) -> None:
    """Create an exclusive mode-0600 JSON receipt without overwriting prior evidence."""
    path = Path(path)
    if not path.parent.is_dir():
        raise FileNotFoundError("private output directory must already exist")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(str(path), flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def _checkpoint_hashes(model_path: Path) -> dict[str, Any]:
    root = model_path.resolve(strict=True)
    config = (root / "config.json").resolve(strict=True)
    _require(config.is_relative_to(root), "model config escaped the mounted checkpoint root")
    index = root / "model.safetensors.index.json"
    if index.is_file():
        index = index.resolve(strict=True)
        _require(index.is_relative_to(root), "safetensors index escaped the mounted checkpoint root")
        index_doc = json.loads(index.read_text(encoding="utf-8"))
        shard_names = sorted(set(index_doc.get("weight_map", {}).values()))
        _require(bool(shard_names), "safetensors index has no referenced shards")
        shards = [(root / name).resolve(strict=True) for name in shard_names]
        _require(all(path.is_relative_to(root) for path in shards), "safetensors index references a path outside checkpoint root")
    else:
        shards = sorted(root.glob("*.safetensors"), key=lambda path: path.name)
    _require(bool(shards), "mounted checkpoint has no safetensors shards")

    def file_sha(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    artifacts = {"config.json": file_sha(config)}
    if index.is_file():
        artifacts[index.name] = file_sha(index)
    shard_hashes = {path.name: file_sha(path) for path in sorted(shards, key=lambda p: p.name)}
    return {
        "config_sha256": artifacts["config.json"],
        "index_sha256": artifacts.get("model.safetensors.index.json"),
        "shard_sha256": shard_hashes,
        "manifest": {"artifacts": artifacts, "shards": shard_hashes},
        "checkpoint_identity_sha256": _canonical_sha256({"artifacts": artifacts, "shards": shard_hashes}),
    }


def _validate_actor_config(cfg: Mapping[str, Any], model_path: Path) -> tuple[dict[str, Any], str]:
    policy = cfg.get("policy") or {}
    quant = cfg.get("quantization") or {}
    training_quant = quant.get("training") or {}
    rollout_quant = quant.get("rollout") or {}
    _require(str(policy.get("training_backend", "")).lower() in ("fsdp", "fsdp2"),
             "the no-update actor adapter requires the FINAL3 Lumen FSDP backend")
    _require(training_quant.get("mxfp4") is True, "FINAL3 Lumen actor config must enable training MXFP4")
    _require(training_quant.get("mxfp4_exclude_layers") == ["lm_head"], "FINAL3 Lumen actor must exclude only lm_head")
    _require(rollout_quant.get("precision") == "mxfp4", "FINAL3 rollout precision must be MXFP4")
    atom_config = (policy.get("generation") or {}).get("atom_cfg") or {}
    expected_online = {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]}
    _require(atom_config.get("online_quant_config") == expected_online,
             "FINAL3 serving config must request MXFP4-2D and exclude lm_head")
    resolved_policy = dict(policy)
    resolved_policy["model_name"] = str(model_path)
    config = dict(cfg)
    config["policy"] = resolved_policy
    raw_config_path = model_path / "config.json"
    _require(raw_config_path.is_file(), "read-only model config.json is absent")
    config_sha256 = hashlib.sha256(raw_config_path.read_bytes()).hexdigest()
    return config, config_sha256


def _tensor_bytes_sha256(tensor: Any, torch: Any) -> str:
    if not torch.is_tensor(tensor):
        raise TypeError("model hash hook expected a tensor")
    host = tensor.detach().contiguous().to(device="cpu")
    raw = host.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _install_model_hash_hooks(model: Any, torch: Any) -> tuple[dict[str, Any], list[Any]]:
    receipt: dict[str, Any] = {"forward_calls": 0}
    handles = []

    def pre_hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
        receipt["forward_calls"] += 1
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        positions = kwargs.get("position_ids")
        if not torch.is_tensor(ids):
            raise RuntimeError("actual Lumen actor model input IDs were not observed")
        receipt["input_ids_sha256"] = _tensor_bytes_sha256(ids, torch)
        receipt["input_ids_shape"] = [int(v) for v in ids.shape]
        receipt["input_ids_dtype"] = str(ids.dtype)
        if positions is not None:
            receipt["position_ids_sha256"] = _tensor_bytes_sha256(positions, torch)
            receipt["position_ids_shape"] = [int(v) for v in positions.shape]
        descriptors = {
            "input_ids_sha256": receipt["input_ids_sha256"],
            "input_ids_shape": receipt["input_ids_shape"],
            "input_ids_dtype": receipt["input_ids_dtype"],
            "position_ids_sha256": receipt.get("position_ids_sha256"),
            "position_ids_shape": receipt.get("position_ids_shape"),
        }
        receipt["sha256"] = _canonical_sha256(descriptors)

    handles.append(model.register_forward_pre_hook(pre_hook, with_kwargs=True))
    return receipt, handles


def _check_actor_environment() -> dict[str, Any]:
    alignment = os.environ.get("LUMENRL_ATOM_OP_ALIGNMENT")
    true_vocab = os.environ.get("LUMENRL_ATOM_TRUE_VOCAB_SIZE")
    if alignment != "0":
        raise RuntimeError("native FINAL3 actor path requires LUMENRL_ATOM_OP_ALIGNMENT=0")
    if true_vocab is not None:
        raise RuntimeError("native FINAL3 actor path requires LUMENRL_ATOM_TRUE_VOCAB_SIZE to be unset")
    main_compat = os.environ.get("LUMEN_ATOM_MAIN_AITER_COMPAT")
    native_graph = os.environ.get("LUMEN_ATOM_NATIVE_MXFP4_GRAPH")
    if main_compat != "0" or native_graph != "1":
        raise RuntimeError("native FINAL3 actor path requires main AITER compat=0 and native graph=1")
    return {
        "LUMENRL_ATOM_OP_ALIGNMENT": alignment,
        "LUMENRL_ATOM_TRUE_VOCAB_SIZE": "unset",
        "LUMEN_ATOM_MAIN_AITER_COMPAT": main_compat,
        "LUMEN_ATOM_NATIVE_MXFP4_GRAPH": native_graph,
        "attribution_note": "FINAL3 native branch uses alignment=0; prior aligned branch used alignment=1 and true-vocab=151669",
    }


def _validate_read_only_helper(path: Path) -> Path:
    """Require the reusable dispatch helper to come from an explicit read-only mount."""
    path = Path(path)
    _require(path.is_absolute(), "--helper-path must be an absolute path on the read-only helper mount")
    _require(not path.is_symlink(), "--helper-path must not be a symlink")
    resolved = path.resolve(strict=True)
    info = resolved.stat()
    _require(stat.S_ISREG(info.st_mode), "--helper-path must name a regular file")
    if os.name == "posix":
        readonly_flag = getattr(os, "ST_RDONLY", None)
        _require(readonly_flag is not None, "cannot inspect read-only mount flags for --helper-path")
        mount_flags = os.statvfs(resolved).f_flag
        _require(mount_flags & readonly_flag != 0, "--helper-path must be on a read-only mount")
    return resolved


def _secure_output_paths(input_path: Path, output_path: Path, private_root: Path, schedule: ValidatedSchedule) -> None:
    root = private_root.resolve(strict=True)
    _require(root.is_dir(), "private-root must be a directory")
    _require(Path(schedule.scratch_root).resolve(strict=True) == root, "schedule scratch_root differs from --private-root")
    source = input_path.resolve(strict=True)
    _require(not input_path.is_symlink() and source.is_relative_to(root), "input schedule must be a non-symlink inside private-root")
    target_parent = output_path.parent.resolve(strict=True)
    _require(target_parent.is_relative_to(root), "private output must be inside private-root")
    _require(not output_path.exists() and not output_path.is_symlink(), "private output already exists")
    if os.name == "posix":
        _require(stat.S_IMODE(root.stat().st_mode) & 0o077 == 0, "private-root must not grant group/other access")
        _require(stat.S_IMODE(source.stat().st_mode) & 0o077 == 0, "input schedule must not grant group/other access")
        _require(root.stat().st_uid == os.geteuid() and source.stat().st_uid == os.geteuid(),
                 "private schedule/root must be owned by the current user")


def run_forward(args: argparse.Namespace) -> dict[str, Any]:
    """Execute C once on one GPU, directly through LumenActorWorker.compute_log_probs."""
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    from omegaconf import OmegaConf

    input_path = Path(args.input)
    output_path = Path(args.output)
    private_root = Path(args.private_root)
    input_payload = json.loads(input_path.read_text(encoding="utf-8"))
    schedule = validate_schedule(input_payload)
    _secure_output_paths(input_path, output_path, private_root, schedule)
    actor_environment = _check_actor_environment()

    config_path = Path(args.config).resolve(strict=True)
    actor_config_raw = config_path.read_bytes()
    actor_config_sha256 = hashlib.sha256(actor_config_raw).hexdigest()
    os.environ["DATA_ROOT"] = str(Path(args.data_root).resolve(strict=True))
    cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    _require(isinstance(cfg, dict), "resolved FINAL3 actor config must be a mapping")
    model_path = Path(args.model_path).resolve(strict=True)
    resolved_cfg, model_config_sha256 = _validate_actor_config(cfg, model_path)
    resolved_cfg.setdefault("cluster", {})["gpus_per_node"] = 1
    controller = resolved_cfg.get("controller") or {}
    ray_cfg = controller.get("ray") or {}
    actor_cfg = ray_cfg.get("actor") or {}
    if "num_workers" in actor_cfg:
        actor_cfg["num_workers"] = 1
    ray_cfg["actor"] = actor_cfg
    controller["ray"] = ray_cfg
    resolved_cfg["controller"] = controller
    checkpoint_hashes = _checkpoint_hashes(model_path)
    _require(checkpoint_hashes["checkpoint_identity_sha256"] == schedule.identity["checkpoint_identity_sha256"],
             "mounted Base checkpoint identity differs from private schedule")
    _require(checkpoint_hashes["manifest"] == schedule.checkpoint_manifest,
             "mounted Base checkpoint artifact hashes differ from private schedule manifest")
    _require(model_config_sha256 == schedule.identity["model_config_sha256"],
             "mounted model config hash differs from private schedule")
    tokenizer_hashes = tokenizer_asset_hashes(model_path)
    _require(tokenizer_hashes == schedule.tokenizer_files_sha256,
             "mounted tokenizer asset manifest differs from the private schedule")
    tokenizer_identity_sha256 = _canonical_sha256(tokenizer_hashes)
    _require(tokenizer_identity_sha256 == schedule.identity["tokenizer_identity_sha256"],
             "mounted tokenizer identity hash differs from the private schedule")
    model_config_payload = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    expected_image = schedule.runtime_identity_manifest.get("image")
    observed_image = os.environ.get("NATIVE_MXFP4_MODEL_GATE_IMAGE_ID")
    _require(isinstance(expected_image, str) and observed_image == expected_image,
             "actor container image attestation differs from shared A/B runtime identity")
    expected_runtime_sources = schedule.runtime_identity_manifest.get("source_hashes")
    _require(isinstance(expected_runtime_sources, Mapping), "runtime identity manifest lacks pinned source hashes")

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != 1 or rank != 0 or local_rank != 0:
        raise RuntimeError(f"expected one Lumen actor process; got rank={rank}, local_rank={local_rank}, world={world}")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"adapter requires exactly one visible GPU; got {torch.cuda.device_count()}")
    torch.cuda.set_device(0)
    dist.init_process_group(
        backend="cpu:gloo,cuda:nccl",
        device_id=torch.device("cuda:0"),
        timeout=timedelta(minutes=args.timeout_minutes),
    )
    worker = None
    gemm_receipt_pair = None
    hook_handles = []
    precision_forward_observed = None
    gemm_operand_observed = None
    try:
        helper_path = _validate_read_only_helper(args.helper_path)
        spec = importlib.util.spec_from_file_location("_triad_forward_actor_helpers", helper_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("existing forward_actor_log_probs helper source is unavailable")
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        common_aiter_sources = verify_common_aiter_sources(expected_runtime_sources)
        pinned_lumen_sources = verify_pinned_lumen_sources()
        gemm_receipt_pair, dispatch = helper.install_mxfp4_gemm_receipt()
        _typed_gemm_wrapper, gemm_operand_observed = _install_public_gemm_operand_receipt(gemm_receipt_pair[0])

        from lumenrl.workers.actor_worker import LumenActorWorker
        from lumenrl.core.protocol import DataProto
        import lumenrl.workers.actor_worker as actor_module
        import lumenrl.engine.training.fsdp_engine as fsdp_module
        import lumenrl.engine.training.fsdp_backend as backend_module
        import lumenrl.engine.training.packing as packing_module
        import lumenrl.core.protocol as protocol_module

        worker = LumenActorWorker(rank=rank, world_size=world, config=resolved_cfg)
        worker.init_model(forward_only=False)
        model = worker._engine.module
        precision_inventory = validate_live_precision_inventory(model, model_config_payload)
        precision_forward_observed, precision_handles = _install_compute_precision_hooks(model, precision_inventory)
        hook_handles.extend(precision_handles)
        model_classes = helper.module_class_counts(model)
        model_hashes, model_hash_handles = _install_model_hash_hooks(model, torch)
        hook_handles.extend(model_hash_handles)

        update_calls = {"train_step": 0, "optimizer_step": 0}

        def forbid_update(method_name: str):
            def _forbidden(*_args: Any, **_kwargs: Any):
                update_calls[method_name] += 1
                raise RuntimeError(f"no-update actor adapter forbids {method_name}")
            return _forbidden

        worker.train_step = forbid_update("train_step")
        if getattr(worker._engine, "optimizer_step", None) is not None:
            worker._engine.optimizer_step = forbid_update("optimizer_step")

        ids = torch.tensor([schedule.input_ids], dtype=torch.long)
        attention = torch.tensor([schedule.attention_mask], dtype=torch.long)
        tensors = {"input_ids": ids, "attention_mask": attention}
        batch = DataProto(tensors=tensors, meta={"temperature": schedule.temperature, "calculate_entropy": False})
        started = time.monotonic()
        output = worker.compute_log_probs(batch)
        torch.cuda.synchronize(0)
        elapsed = time.monotonic() - started
        result_tensors = output.tensors if hasattr(output, "tensors") else output
        log_probs = result_tensors.get("log_probs")
        _require(torch.is_tensor(log_probs), "LumenActorWorker.compute_log_probs returned no log_probs tensor")
        values = response_logprob_values(log_probs.detach().float().cpu(), schedule)
        if log_probs.shape != (1, len(schedule.input_ids) - 1):
            raise ValueError("Lumen actor returned a shifted log_probs shape incompatible with the full IDs")
        returned_ids = result_tensors.get("input_ids")
        if returned_ids is None or not torch.equal(returned_ids.detach().cpu(), ids.cpu()):
            raise RuntimeError("Lumen actor output did not preserve actual input token identity/order")
        if model_hashes.get("forward_calls") != 1 or not _is_sha256(model_hashes.get("sha256")):
            raise RuntimeError(f"actor model input hash is incomplete: calls={model_hashes.get('forward_calls')}")
        if dispatch["counts"]["attempts"] <= 0 or dispatch["counts"]["returns"] <= 0 or dispatch["counts"]["exceptions"]:
            raise RuntimeError(f"MXFP4 actor forward did not prove successful public AITER GEMM dispatch: {dispatch['counts']}")
        if gemm_operand_observed is None or gemm_operand_observed["calls"] != dispatch["counts"]["attempts"]:
            raise RuntimeError("AITER public GEMM operand type receipt is incomplete")
        compute_precision_receipt = validate_compute_precision_receipt(precision_forward_observed, precision_inventory)
        if any(update_calls.values()):
            raise RuntimeError(f"forbidden update method was called: {update_calls}")

        live_sources = helper.source_receipt([actor_module, fsdp_module, backend_module, packing_module])
        live_sources["triad.forward_actor_helpers"] = hashlib.sha256(helper_path.read_bytes()).hexdigest()
        live_sources.update({f"{name}": digest for name, digest in pinned_lumen_sources.items()})
        protocol_path = inspect.getsourcefile(protocol_module)
        if not protocol_path or not Path(protocol_path).is_file():
            raise RuntimeError("cannot identify the live DataProto source")
        live_sources["lumenrl.core.protocol"] = hashlib.sha256(Path(protocol_path).read_bytes()).hexdigest()
        receipt = private_result_payload(
            schedule,
            actor_config_sha256=actor_config_sha256,
            actor_source_hashes=live_sources,
            precision_inventory=precision_inventory,
            model_input={key: value for key, value in model_hashes.items() if key in {
                "sha256", "input_ids_sha256", "input_ids_shape", "input_ids_dtype", "position_ids_sha256", "position_ids_shape"
            }},
            model_output={
                "sha256": _tensor_bytes_sha256(log_probs, torch),
                "shape": [int(v) for v in log_probs.shape],
                "dtype": str(log_probs.dtype),
                "scope": "complete shifted log_probs returned by LumenActorWorker.compute_log_probs",
            },
            response_log_probs=values,
            dispatch_receipt={
                **dispatch,
                "actual_operand_receipt": gemm_operand_observed,
                "source_modules_sha256": {"aiter_public_gemm": dispatch["identity"]["source_sha256"]},
            },
            compute_precision_receipt=compute_precision_receipt,
        )
        receipt["actor_runtime_environment"] = actor_environment
        receipt["actor_config_precision"] = {
            "training_mxfp4": True,
            "training_exclusion": ["lm_head"],
            "rollout_precision": "mxfp4",
            "online_quant_config": {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]},
            "model_config_sha256": model_config_sha256,
            "actor_runtime_config_sha256": actor_config_sha256,
        }
        receipt["verified_checkpoint_identity_sha256"] = checkpoint_hashes["checkpoint_identity_sha256"]
        receipt["verified_checkpoint_manifest"] = checkpoint_hashes["manifest"]
        receipt["verified_tokenizer_identity"] = {
            "status": "verified",
            "sha256": tokenizer_identity_sha256,
            "asset_count": len(tokenizer_hashes),
            "files_sha256": tokenizer_hashes,
            "matcher": TOKENIZER_ASSET_MATCHER,
        }
        receipt["actor_compute_precision_receipt"] = compute_precision_receipt
        actor_runtime_actual = {
            "image_attestation": observed_image,
            "image_attestation_matches_shared_runtime": True,
            "torch_version": str(torch.__version__),
            "rocm_version": str(getattr(torch.version, "hip", None)),
            "actor_source_hashes": dict(live_sources),
            "pinned_lumen_source_hashes": pinned_lumen_sources,
            "common_aiter_source_hashes": common_aiter_sources,
            "public_aiter_gemm": dict(dispatch["identity"]),
            "public_aiter_gemm_actual_operands": gemm_operand_observed,
        }
        actor_runtime_actual["actor_runtime_observation_sha256"] = _canonical_sha256(actor_runtime_actual)
        receipt["actor_runtime_actual"] = actor_runtime_actual
        receipt["forward_elapsed_seconds"] = elapsed
        receipt["model_module_class_counts"] = model_classes
        receipt["dataproto_fields"] = ["input_ids", "attention_mask"]
        receipt["optimizer_update_calls"] = update_calls
        receipt["returned_input_ids_identity"] = "verified_equal"
        write_private_result(output_path, receipt)
        return {
            "status": "private_actor_forward_complete",
            "run_id": schedule.run_id,
            "response_token_count": len(values),
            "model_input_sha256": model_hashes["sha256"],
            "model_output_sha256": _tensor_bytes_sha256(log_probs, torch),
            "private_result_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
            "optimizer_step_applied": False,
        }
    finally:
        for handle in hook_handles:
            handle.remove()
        if gemm_receipt_pair is not None:
            linear_module, original_gemm = gemm_receipt_pair
            linear_module.gemm_afp4wfp4 = original_gemm
        if dist.is_initialized():
            torch.cuda.synchronize(0)
            dist.destroy_process_group()
        if worker is not None:
            worker._engine = None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="FINAL3 Lumen actor YAML")
    parser.add_argument("--model-path", type=Path, required=True, help="read-only Base checkpoint mount")
    parser.add_argument("--input", type=Path, required=True, help="private mx-logprob-triad-schedule-v1 JSON")
    parser.add_argument("--output", type=Path, required=True, help="new private C result JSON path")
    parser.add_argument("--private-root", type=Path, required=True, help="mode-0700 directory for schedule and result")
    parser.add_argument("--data-root", required=True, help="local DATA_ROOT needed to resolve FINAL3 actor config")
    parser.add_argument("--helper-path", type=Path, required=True, help="absolute read-only mount of forward_actor_log_probs.py")
    parser.add_argument("--timeout-minutes", type=int, default=20)
    args = parser.parse_args()
    if args.timeout_minutes <= 0:
        parser.error("--timeout-minutes must be positive")
    result = run_forward(args)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
