"""Run one real TP1 AsyncLLMEngine caller/refit/ReqGraph integration gate.

The driver runs inside the parent container. The actual worker is spawned by
the target's pinned ``ATOMRayServer`` and reports its identity through the
worker-local ``model_gate_observer``.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import importlib
import inspect
import json
import os
import struct
import subprocess
import sys
import tempfile
import traceback
from enum import Enum
from pathlib import Path
from typing import Any, Iterator

from gate_contract import (
    PINNED_MODEL_CONFIG_SHA256,
    sha256_file,
    validate_gate_evidence,
    verify_candidate_manifest,
)


HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "gate_manifest.json").read_text(encoding="utf-8"))
EVENTS_ENV = "NATIVE_MXFP4_MODEL_GATE_EVENTS"
PHASE_ENV = "NATIVE_MXFP4_MODEL_GATE_PHASE_FILE"
CANDIDATE_ENV = "NATIVE_MXFP4_CALLER_ROOT"
GATE_ENV = "NATIVE_MXFP4_MODEL_GATE_ROOT"
NATIVE_SOURCE_ENV = "NATIVE_MXFP4_NATIVE_SOURCE_ROOT"
FINAL_BASE_ENV = "NATIVE_MXFP4_FINAL_BASE_CONFIG"
FINAL_GENERATOR_ENV = "NATIVE_MXFP4_FINAL_CONFIG_GENERATOR"
_SHORT_PROMPT = "A small systems diagnostic prompt for deterministic local inference."
_SECOND_PROMPT = "A second systems diagnostic prompt for deterministic local inference."

RUNTIME_PATHS = {
    "rl_trainer_rollout_config": (NATIVE_SOURCE_ENV, "overlay/lumenrl/trainer/rl_trainer.py"),
    "model_runner": ("LUMEN_ATOM_MAIN_ROOT", "atom/model_engine/model_runner.py"),
    "rlhf_model_runner": ("LUMEN_ATOM_MAIN_ROOT", "atom/rollout/model_runner_ext.py"),
    "weight_updater": ("LUMEN_ATOM_MAIN_ROOT", "atom/rollout/weight_updater.py"),
    "async_engine": ("LUMEN_ATOM_MAIN_ROOT", "atom/rollout/async_engine.py"),
    "region_graph": ("LUMEN_ATOM_MAIN_ROOT", "atom/utils/region_graph.py"),
    "atom_ray_server": ("LUMENRL_ROOT", "lumenrl/engine/inference/atom_ray_server.py"),
    "native_quant_main": ("LUMENRL_ROOT", "lumenrl/engine/inference/atom_patch/quant_main.py"),
    "native_refit_main": ("LUMENRL_ROOT", "lumenrl/engine/inference/atom_patch/refit_main.py"),
    "native_preflight": ("LUMENRL_ROOT", "lumenrl/engine/inference/atom_patch/native_mxfp4_preflight.py"),
    "native_aiter_import_compat": ("LUMENRL_ROOT", "lumenrl/engine/inference/atom_patch/native_aiter_import_compat.py"),
    "aiter_gemm": ("RL2_EXPECTED_AITER_ROOT", "aiter/ops/gemm_op_a4w4.py"),
    "aiter_config": ("RL2_EXPECTED_AITER_ROOT", "aiter/jit/core.py"),
    "aiter_gemm_common": ("RL2_EXPECTED_AITER_ROOT", "aiter/ops/gemm_op_common.py"),
    "aiter_weight_shuffle": ("RL2_EXPECTED_AITER_ROOT", "aiter/ops/shuffle.py"),
    "aiter_scale_shuffle": ("RL2_EXPECTED_AITER_ROOT", "aiter/ops/triton/utils/shuffle.py"),
}


def _require_environment() -> dict[str, str]:
    gate_root = os.environ.get(GATE_ENV)
    if gate_root is None or Path(gate_root).resolve(strict=True) != HERE.resolve():
        raise RuntimeError(f"{GATE_ENV} must point to this gate package: {HERE}")
    image_id = os.environ.get("NATIVE_MXFP4_MODEL_GATE_IMAGE_ID")
    if image_id != MANIFEST["approved_target_image"]:
        raise RuntimeError(
            "NATIVE_MXFP4_MODEL_GATE_IMAGE_ID must be the verified exact image "
            f"{MANIFEST['approved_target_image']}; got {image_id!r}"
        )
    environment = MANIFEST["required_environment"]
    for name, expected in environment.items():
        actual = os.environ.get(name)
        if actual != expected:
            raise RuntimeError(f"required startup environment {name}={expected!r}; got {actual!r}")
    paths = {
        GATE_ENV: str(HERE),
        CANDIDATE_ENV: os.environ.get(CANDIDATE_ENV, ""),
        "LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE": os.environ.get(
            "LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE", ""
        ),
        "LUMEN_ATOM_RL_PATCH_BOOT_SITE": os.environ.get("LUMEN_ATOM_RL_PATCH_BOOT_SITE", ""),
        "LUMEN_ATOM_MAIN_ROOT": os.environ.get("LUMEN_ATOM_MAIN_ROOT", ""),
        "LUMENRL_ROOT": os.environ.get("LUMENRL_ROOT", ""),
        "RL2_EXPECTED_AITER_ROOT": os.environ.get("RL2_EXPECTED_AITER_ROOT", ""),
        "LUMENRL_SMCI_GPU_IDENTITY_MANIFEST": os.environ.get("LUMENRL_SMCI_GPU_IDENTITY_MANIFEST", ""),
        NATIVE_SOURCE_ENV: os.environ.get(NATIVE_SOURCE_ENV, ""),
        FINAL_BASE_ENV: os.environ.get(FINAL_BASE_ENV, ""),
        FINAL_GENERATOR_ENV: os.environ.get(FINAL_GENERATOR_ENV, ""),
        EVENTS_ENV: os.environ.get(EVENTS_ENV, ""),
        PHASE_ENV: os.environ.get(PHASE_ENV, ""),
        "NATIVE_MXFP4_MODEL_GATE_OUTPUT": os.environ.get("NATIVE_MXFP4_MODEL_GATE_OUTPUT", ""),
    }
    for name in (CANDIDATE_ENV, "LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE", "LUMEN_ATOM_RL_PATCH_BOOT_SITE", "LUMEN_ATOM_MAIN_ROOT", "LUMENRL_ROOT", "RL2_EXPECTED_AITER_ROOT", "LUMENRL_SMCI_GPU_IDENTITY_MANIFEST", NATIVE_SOURCE_ENV, FINAL_BASE_ENV, FINAL_GENERATOR_ENV, EVENTS_ENV, PHASE_ENV, "NATIVE_MXFP4_MODEL_GATE_OUTPUT"):
        if not paths[name]:
            raise RuntimeError(f"required environment variable is missing: {name}")
    for name in (
        "LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE",
        "LUMEN_ATOM_RL_PATCH_BOOT_SITE",
        "LUMENRL_SMCI_GPU_IDENTITY_MANIFEST",
    ):
        if not Path(paths[name]).is_file():
            raise RuntimeError(f"required startup file does not exist: {paths[name]}")
    events_path = Path(paths[EVENTS_ENV])
    phase_path = Path(paths[PHASE_ENV])
    output_path = Path(paths["NATIVE_MXFP4_MODEL_GATE_OUTPUT"])
    output_paths = {
        path.resolve(strict=False)
        for path in (events_path, phase_path, output_path)
    }
    if len(output_paths) != 3:
        raise RuntimeError("worker events, phase marker, and result output must be distinct paths")
    events_path.parent.mkdir(parents=True, exist_ok=True)
    phase_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() or phase_path.exists():
        raise RuntimeError("run output and phase paths must be unique and unused")
    if events_path.exists():
        existing_events = [
            json.loads(line)
            for line in events_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if any(
            row.get("event") != "model_gate_observer_installed"
            or row.get("pid") != os.getpid()
            for row in existing_events
        ):
            raise RuntimeError("worker-event path contains prior-run or foreign-process data")
    return paths


def _pinned_recipe_identity(
    native_source_root: str | Path,
    recipe_paths: dict[str, str | Path],
    expected_hashes: dict[str, str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Verify the existing, read-only FINAL recipe files at their pinned root."""
    root = Path(native_source_root).resolve(strict=True)
    source_paths: dict[str, str] = {}
    source_hashes: dict[str, str] = {}
    expected_names = {
        "final_base_config": "final-base-longrun.yaml",
        "final_config_generator": "rl2_make_final_config.py",
    }
    if set(recipe_paths) != set(expected_names):
        raise RuntimeError("FINAL recipe source inventory must contain exactly base YAML and generator")
    for key, expected_name in expected_names.items():
        path = Path(recipe_paths[key]).resolve(strict=True)
        if path.parent != root or path.name != expected_name or not path.is_file():
            raise RuntimeError(f"{key} must be the pinned {expected_name} directly under {root}")
        digest = sha256_file(path)
        if digest != expected_hashes.get(key):
            raise RuntimeError(f"target FINAL recipe source hash mismatch: {key}: {digest}")
        source_paths[key] = str(path)
        source_hashes[key] = digest
    return source_paths, source_hashes


def _derive_serving_engine_config(generated_config: dict[str, Any]) -> dict[str, Any]:
    """Map only the serving fields consumed by ATOM from the FINAL-derived YAML."""
    try:
        policy = generated_config["policy"]
        generation = policy["generation"]
        atom = generation["atom_cfg"]
        vllm = generation["vllm_cfg"]
        online_quant = atom["online_quant_config"]
        atom_engine = atom["engine_kwargs"]
        compilation = atom_engine["compilation_config"]
    except (KeyError, TypeError) as exc:
        raise RuntimeError("FINAL-derived config is missing required ATOM serving fields") from exc
    if generated_config.get("quantization", {}).get("rollout", {}).get("precision") != "mxfp4":
        raise RuntimeError("FINAL-derived config is not the MXFP4 rollout arm")
    if vllm.get("quantization") != "" or vllm.get("enforce_eager") is not False:
        raise RuntimeError("FINAL-derived config has an unexpected vLLM quantization/eager setting")
    if atom_engine.get("enforce_eager") is not False or compilation != {
        "level": 0,
        "cudagraph_capture_sizes": [1],
    }:
        raise RuntimeError("FINAL-derived config does not request the reviewed B1 graph capture")
    if online_quant != {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]}:
        raise RuntimeError("FINAL-derived config does not match the reviewed MXFP4/lm_head serving policy")
    if atom.get("tensor_parallel_size") != 1:
        raise RuntimeError("FINAL-derived config is not a TP1 serving configuration")
    max_model_len = atom.get("max_model_len") or vllm.get("max_model_len")
    quant_cfg = atom.get("online_quant_config")
    serving = {
        "tensor_parallel_size": int(atom.get("tensor_parallel_size", 1) or 1),
        "data_parallel_size": int(atom.get("data_parallel_size", 1) or 1),
        "enable_expert_parallel": int(atom.get("expert_parallel_size", 1) or 1) > 1,
        "gpu_memory_utilization": float(atom.get("gpu_memory_utilization") or vllm["gpu_memory_utilization"]),
        "max_num_batched_tokens": vllm["max_num_batched_tokens"],
        "max_num_seqs": vllm["max_num_seqs"],
        "enforce_eager": bool(vllm["enforce_eager"]),
        "enable_chunked_prefill": vllm["enable_chunked_prefill"],
        "enable_prefix_caching": atom["enable_prefix_caching"],
        "trust_remote_code": bool(vllm.get("trust_remote_code", False)),
    }
    kv_cache_dtype = str(atom.get("kv_cache_dtype", "auto") or "auto")
    if kv_cache_dtype != "auto":
        serving["kv_cache_dtype"] = kv_cache_dtype
    if max_model_len:
        serving["max_model_len"] = int(max_model_len)
    if quant_cfg:
        serving["online_quant_config"] = quant_cfg
    serving.update(dict(atom_engine))
    return serving


def _generate_final_serving_config(
    runtime: dict[str, Any], output_parent: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the pinned generator into a disposable private file, never trainer code."""
    base_path = Path(runtime["source_paths"]["final_base_config"]).resolve(strict=True)
    generator = Path(runtime["source_paths"]["final_config_generator"]).resolve(strict=True)
    output_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="native-mxfp4-recipe-", dir=output_parent) as temporary:
        generated_path = Path(temporary) / "serving-config.yaml"
        command = [
            sys.executable,
            str(generator),
            str(base_path),
            str(generated_path),
            "--arm", "mxfp4",
            "--steps", "1",
            "--checkpoint-dir", str(Path(temporary) / "unused-checkpoint"),
            "--graph-max", "1",
            "--exclude-layer", "lm_head",
        ]
        generator_environment = os.environ.copy()
        # The candidate/worker sitecustomize chain must never execute in the
        # pure config-generation subprocess.
        generator_environment["PYTHONPATH"] = ""
        generator_environment["PYTHONDONTWRITEBYTECODE"] = "1"
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env=generator_environment,
        )
        if completed.returncode != 0 or not generated_path.is_file():
            raise RuntimeError(
                "pinned FINAL config generator failed: "
                f"rc={completed.returncode}; stderr={completed.stderr[-2000:]}"
            )
        try:
            import yaml

            generated = yaml.safe_load(generated_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"cannot parse disposable FINAL-derived config: {type(exc).__name__}: {exc}") from exc
        engine_config = _derive_serving_engine_config(generated)
        generation = generated["policy"]["generation"]
        atom_cfg = generation["atom_cfg"]
        vllm_cfg = generation["vllm_cfg"]
        report = {
            "schema": "native-mxfp4-final-recipe-derivation-v1",
            "source_base_yaml_sha256": runtime["source_hashes"]["final_base_config"],
            "source_generator_sha256": runtime["source_hashes"]["final_config_generator"],
            "arm": generated["quantization"]["rollout"]["precision"],
            "steps_requested_from_generator": generated.get("num_training_steps"),
            "trainer_started": False,
            "checkpoint_created": False,
            "wandb_enabled": generated.get("logger", {}).get("wandb_enabled"),
            "graph_capture_sizes": atom_cfg["engine_kwargs"]["compilation_config"]["cudagraph_capture_sizes"],
            "source_serving_fields": {
                "policy_model_name": generated["policy"].get("model_name"),
                "max_total_sequence_length": generated["policy"].get("max_total_sequence_length"),
                "max_response_length": generated["policy"].get("max_response_length"),
                "atom_cfg": atom_cfg,
                "vllm_cfg": vllm_cfg,
                "rollout_precision": generated["quantization"]["rollout"]["precision"],
            },
            "engine_config": engine_config,
            "public_weight_sync_bucket_size_mb": int(vllm_cfg["update_weights_bucket_megabytes"]),
            "diagnostic_deltas": [
                "The pinned FINAL generator was invoked with --steps 1 solely to materialize a serving config; the trainer is not imported or started and no checkpoint is written.",
                "Graph capture is restricted from the FINAL sweep to B1 [1] for this integration gate.",
                "Generation uses deterministic two-token short requests and two 16,384-token prompts to exercise refit, ReqGraph, and the M=32768 model-worker path.",
                "The direct local AsyncLLMEngine gate does not start the FINAL Ray HTTP client, rollout controller, validation loop, dataset, or W&B sidecar.",
                "The FINAL sampling defaults and calculate_log_probs source value are recorded, while gate requests explicitly use deterministic token IDs and do not request or export log probabilities.",
            ],
            "generated_config_sha256": sha256_file(generated_path),
            "generator_stdout_sha256": hashlib.sha256(completed.stdout.encode()).hexdigest(),
        }
    if report["steps_requested_from_generator"] != 1 or report["wandb_enabled"] is not False:
        raise RuntimeError("disposable FINAL config unexpectedly enables training side effects")
    if report["public_weight_sync_bucket_size_mb"] != 2048:
        raise RuntimeError("FINAL-derived public weight-sync bucket size changed from its reviewed value")
    return engine_config, report


def collect_runtime_identity() -> dict[str, Any]:
    source_hashes: dict[str, str] = {}
    source_paths: dict[str, str] = {}
    for key, (root_env, relative) in RUNTIME_PATHS.items():
        root = Path(os.environ[root_env]).resolve(strict=True)
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise RuntimeError(f"runtime source escaped its root: {relative}")
        digest = sha256_file(path)
        source_paths[key] = str(path)
        source_hashes[key] = digest
        expected = MANIFEST["source_sha256"].get(key)
        if expected and digest != expected:
            raise RuntimeError(f"runtime source hash mismatch for {key}: {digest} != {expected}")
    recipe_paths, recipe_hashes = _pinned_recipe_identity(
        os.environ[NATIVE_SOURCE_ENV],
        {
            "final_base_config": os.environ[FINAL_BASE_ENV],
            "final_config_generator": os.environ[FINAL_GENERATOR_ENV],
        },
        MANIFEST["source_sha256"],
    )
    source_paths.update(recipe_paths)
    source_hashes.update(recipe_hashes)
    for key, env_name in (
        ("rl_compat_sitecustomize", "LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE"),
        ("rl_boot_sitecustomize", "LUMEN_ATOM_RL_PATCH_BOOT_SITE"),
    ):
        path = Path(os.environ[env_name]).resolve(strict=True)
        if not path.is_file():
            raise RuntimeError(f"required RL startup source is not a file: {path}")
        digest = sha256_file(path)
        expected = MANIFEST["source_sha256"].get(key)
        if digest != expected:
            raise RuntimeError(f"RL startup source hash mismatch: {key}: {digest} != {expected}")
        source_paths[key] = str(path)
        source_hashes[key] = digest
    return {
        "source_paths": source_paths,
        "source_hashes": source_hashes,
        "torch_version": None,
        "python_version": sys.version,
        "image_expected": MANIFEST["approved_target_image"],
        "outer_image_attestation": os.environ.get("NATIVE_MXFP4_MODEL_GATE_IMAGE_ID"),
    }


def _model_config(model_path: Path) -> tuple[Path, str]:
    config_path = model_path / "config.json"
    digest = sha256_file(config_path)
    if digest != PINNED_MODEL_CONFIG_SHA256:
        raise RuntimeError(f"Base model config hash mismatch: {digest}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for key, expected in {
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 36,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
    }.items():
        if config.get(key) != expected:
            raise RuntimeError(f"Base model config field mismatch: {key}")
    return config_path, digest


def _verify_model_source_receipt(model_path: Path, config_sha256: str) -> dict[str, Any]:
    receipt_path_text = os.environ.get("NATIVE_MXFP4_MODEL_SOURCE_RECEIPT")
    if not receipt_path_text:
        raise RuntimeError("NATIVE_MXFP4_MODEL_SOURCE_RECEIPT is required")
    receipt_path = Path(receipt_path_text).resolve(strict=True)
    if not receipt_path.is_file():
        raise RuntimeError("model source receipt must be a regular file")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("schema") != MANIFEST["model_source_receipt_schema"]:
        raise RuntimeError("model source mount receipt schema mismatch")
    source_host_path = str(receipt.get("source_host_path", ""))
    if not source_host_path.startswith("/") or not source_host_path.rstrip("/").endswith("/data/models/Qwen3-8B-Base"):
        raise RuntimeError("outer mount receipt does not identify $S/data/models/Qwen3-8B-Base")
    if receipt.get("source_asset") != MANIFEST["approved_model_asset"]:
        raise RuntimeError("outer mount receipt identifies a different model asset")
    if Path(str(receipt.get("container_path", ""))).resolve(strict=True) != model_path.resolve(strict=True):
        raise RuntimeError("model source receipt container path differs from --model")
    if receipt.get("mount_read_only") is not True or receipt.get("outer_mount_verified") is not True:
        raise RuntimeError("outer runner has not verified a read-only model bind mount")
    if receipt.get("image_id") != MANIFEST["approved_target_image"]:
        raise RuntimeError("model source receipt belongs to a different container image")
    if receipt.get("config_sha256") != config_sha256:
        raise RuntimeError("model source receipt config hash differs from loaded Base config")
    return receipt


def _verify_selected_gpu_map() -> dict[str, Any]:
    path = Path(os.environ["LUMENRL_SMCI_GPU_IDENTITY_MANIFEST"]).resolve(strict=True)
    mapping = json.loads(path.read_text(encoding="utf-8"))
    physical = mapping.get("physical")
    expected = {
        "render": "renderD128",
        "unique_id": "32a6661453f47532",
        "pci": "0000:75:00.0",
    }
    selected = physical.get("3") if isinstance(physical, dict) else None
    if not isinstance(selected, dict) or any(selected.get(key) != value for key, value in expected.items()):
        raise RuntimeError("GPU map entry 3 no longer identifies the approved physical model-gate GPU")
    if os.environ.get("LUMENRL_EXPECTED_GPU_UUID") != expected["unique_id"]:
        raise RuntimeError("model-gate expected GPU UUID differs from the reviewed physical map")
    if os.environ.get("LUMENRL_EXPECTED_GPU_PCI") != expected["pci"]:
        raise RuntimeError("model-gate expected GPU PCI address differs from the reviewed physical map")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "physical_map_index": 3,
        **expected,
    }


def _json_config_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _json_config_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {str(key): _json_config_value(item) for key, item in value.items()}
    if isinstance(value, set):
        return [_json_config_value(item) for item in sorted(value, key=repr)]
    if isinstance(value, (list, tuple)):
        return [_json_config_value(item) for item in value]
    return repr(value)


def _effective_engine_config(engine: Any) -> dict[str, Any]:
    config = getattr(engine, "config", None)
    if config is None or not dataclasses.is_dataclass(config):
        raise RuntimeError("AsyncLLMEngine does not expose its effective ATOM Config dataclass")
    return {
        field.name: _json_config_value(getattr(config, field.name))
        for field in dataclasses.fields(config)
    }


def _set_phase(phase: str) -> None:
    path = Path(os.environ[PHASE_ENV])
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(phase + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _read_events() -> list[dict[str, Any]]:
    path = Path(os.environ[EVENTS_ENV])
    if not path.is_file():
        return []
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            result.append(json.loads(line))
    return result


def _hash_token_ids(token_ids: list[int]) -> str:
    digest = hashlib.sha256()
    for token in token_ids:
        digest.update(struct.pack("<I", int(token)))
    return digest.hexdigest()


def _load_safetensors(model_path: Path) -> Iterator[tuple[str, Any]]:
    from safetensors import safe_open

    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(index.get("weight_map", {}).values()))
        if not shard_names:
            raise RuntimeError("Base safetensors index has an empty weight map")
    else:
        shard_names = sorted(path.name for path in model_path.glob("*.safetensors"))
    if not shard_names:
        raise RuntimeError("local Base checkpoint has no safetensors shards")
    for shard_name in shard_names:
        shard = (model_path / shard_name).resolve(strict=True)
        if not shard.is_relative_to(model_path.resolve()):
            raise RuntimeError(f"checkpoint shard escapes the local model directory: {shard_name}")
        with safe_open(str(shard), framework="pt", device="cpu") as safe_file:
            for name in safe_file.keys():
                yield name, safe_file.get_tensor(name)


def _exact_prompt(tokenizer: Any, seed: str, size: int) -> list[int]:
    seed_ids = list(tokenizer.encode(seed, add_special_tokens=False))
    if not seed_ids:
        raise RuntimeError("local tokenizer returned no seed token IDs")
    repeats = (size + len(seed_ids) - 1) // len(seed_ids)
    tokens = (seed_ids * repeats)[:size]
    if len(tokens) != size:
        raise RuntimeError("failed to make a prompt with the requested exact length")
    return tokens


def _check_initial_worker_receipts(rows: list[dict[str, Any]]) -> None:
    if len(rows) != 1 or rows[0].get("rank") != 0:
        raise RuntimeError(f"expected one real TP1 startup refit receipt, got {rows!r}")
    row = rows[0]
    caller = row.get("native_mxfp4_caller", {})
    if (
        row.get("mxfp4_2d_target_count") != 144
        or row.get("refit_installed") is not True
        or row.get("refit_generation") is not None
        or caller.get("enabled") is not True
        or caller.get("generation") != 0
        or caller.get("registered_layers") != 72
    ):
        raise RuntimeError(f"real worker did not start with the expected native caller: {row!r}")


async def _run(model_path: Path) -> dict[str, Any]:
    paths = _require_environment()
    candidate_manifest = verify_candidate_manifest(
        paths[CANDIDATE_ENV], MANIFEST["candidate_manifest_sha256"]
    )
    model_config_path, model_config_sha = _model_config(model_path)
    model_source_receipt = _verify_model_source_receipt(model_path, model_config_sha)
    selected_gpu_map = _verify_selected_gpu_map()
    runtime = collect_runtime_identity()
    if runtime["outer_image_attestation"] not in (
        None,
        MANIFEST["approved_target_image"],
        MANIFEST["approved_target_image"].removeprefix("sha256:"),
    ):
        raise RuntimeError("outer runner supplied an image identity different from the pinned image")

    output_path = Path(os.environ.get("NATIVE_MXFP4_MODEL_GATE_OUTPUT", "model-gate-result.json"))
    engine_config, final_recipe_receipt = _generate_final_serving_config(runtime, output_path.parent)

    from lumenrl.engine.inference.atom_ray_server import ATOMRayServer
    from transformers import AutoTokenizer
    import torch

    if int(torch.cuda.device_count()) != 1:
        raise RuntimeError("real-model integration gate requires exactly the approved single visible GPU")
    torch.cuda.set_device(0)
    selected_gpu = torch.cuda.get_device_properties(0)
    selected_gpu_arch = str(getattr(selected_gpu, "gcnArchName", ""))
    if not selected_gpu_arch.startswith("gfx950"):
        raise RuntimeError(f"selected model-gate GPU is not gfx950: {selected_gpu_arch}")

    _set_phase("startup")

    kwargs = dict(engine_config)
    kwargs["model"] = str(model_path)
    server = ATOMRayServer(
        model_name=str(model_path),
        engine_kwargs=kwargs,
        replica_rank=0,
        base_seed=10086,
    )
    result: dict[str, Any] = {
        "schema": "native-mxfp4-real-model-gate-run-v2",
        "status": "running",
        "model_path": str(model_path),
        "model_config_path": str(model_config_path),
        "model_config_sha256": model_config_sha,
        "candidate_manifest_sha256": sha256_file(Path(paths[CANDIDATE_ENV]) / "candidate_manifest.json"),
        "candidate_manifest_status": candidate_manifest.get("status"),
        "runtime": runtime,
        "requested_engine_kwargs": kwargs,
        "final_recipe_derivation": final_recipe_receipt,
        "model_source_mount_receipt": model_source_receipt,
        "selected_gpu": {
            "logical_index": 0,
            "render_node": "renderD128",
            "physical_map_index": 3,
            "uuid": "32a6661453f47532",
            "pci": "0000:75:00.0",
            "arch": selected_gpu_arch,
            "map_sha256": selected_gpu_map["sha256"],
        },
        "evidence": {},
        "cleanup": {"server_shutdown": False},
    }
    try:
        if not await server.launch():
            raise RuntimeError("ATOMRayServer.launch returned false")
        result["effective_engine_config"] = _effective_engine_config(server.engine)
        result["engine_identity"] = {
            "class": f"{type(server.engine).__module__}.{type(server.engine).__name__}",
            "runner_qualname": "atom.rollout.model_runner_ext.RLHFModelRunner",
        }
        runtime["torch_version"] = str(torch.__version__)
        async_module = importlib.import_module("atom.rollout.async_engine")
        if sha256_file(async_module.__file__) != MANIFEST["source_sha256"]["async_engine"]:
            raise RuntimeError("loaded AsyncLLMEngine source hash differs from the pinned source")
        engine_class = type(server.engine)
        if f"{engine_class.__module__}.{engine_class.__name__}" != "atom.rollout.async_engine.AsyncLLMEngine":
            raise RuntimeError("ATOMRayServer did not launch the pinned public AsyncLLMEngine")
        initial_workers = await server.get_refit_and_c1_receipts(expect_committed=False)
        _check_initial_worker_receipts(initial_workers)
        result["evidence"]["startup_workers"] = initial_workers

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), local_files_only=True, trust_remote_code=False
        )
        short_prompt = list(tokenizer.encode(_SHORT_PROMPT, add_special_tokens=False))
        if not short_prompt:
            raise RuntimeError("local tokenizer returned an empty short prompt")
        _set_phase("pre_refit")
        before_output = await server.generate(
            short_prompt,
            {"max_tokens": 2, "do_sample": False, "seed": 10086},
            request_id="native-caller-gate-short-before-refit",
        )
        before_tokens = [int(value) for value in before_output["token_ids"]]
        if len(before_tokens) != 2:
            raise RuntimeError(f"short pre-refit request returned {len(before_tokens)} tokens, expected 2")
        _set_phase("pre_refit_replay")
        before_replay_output = await server.generate(
            short_prompt,
            {"max_tokens": 2, "do_sample": False, "seed": 10086},
            request_id="native-caller-gate-short-pre-refit-replay",
        )
        before_replay_tokens = [int(value) for value in before_replay_output["token_ids"]]
        if before_replay_tokens != before_tokens:
            raise RuntimeError("repeat pre-refit request changed deterministic output token IDs")
        before_workers = await server.get_refit_and_c1_receipts(expect_committed=False)

        # This is the public AsyncLLMEngine SHM update API. The iterable reads
        # the same Base checkpoint that was just loaded by the engine.
        server.engine.load_weights(
            _load_safetensors(model_path),
            bucket_size_mb=final_recipe_receipt["public_weight_sync_bucket_size_mb"],
            num_gpus=1,
            mode="shm",
        )
        after_workers = await server.get_refit_and_c1_receipts(expect_committed=True)

        _set_phase("post_refit")
        after_output = await server.generate(
            short_prompt,
            {"max_tokens": 2, "do_sample": False, "seed": 10086},
            request_id="native-caller-gate-short-after-refit",
        )
        after_tokens = [int(value) for value in after_output["token_ids"]]
        after_graph_workers = await server.get_refit_and_c1_receipts(expect_committed=True)

        tokenizer_ids_0 = _exact_prompt(tokenizer, _SHORT_PROMPT, 16384)
        tokenizer_ids_1 = _exact_prompt(tokenizer, _SECOND_PROMPT, 16384)
        if len(tokenizer_ids_0) + len(tokenizer_ids_1) != 32768:
            raise RuntimeError("prefill prompt token budget is not exactly 32,768")
        _set_phase("m32768_prefill")
        prefill_outputs = await server.generate_batch(
            [tokenizer_ids_0, tokenizer_ids_1],
            {"max_tokens": 1, "do_sample": False, "seed": 10086},
        )
        if len(prefill_outputs) != 2:
            raise RuntimeError(f"public batch route returned {len(prefill_outputs)} outputs, expected 2")
        output_lengths = [len(row.get("token_ids", [])) for row in prefill_outputs]
        if output_lengths != [1, 1]:
            raise RuntimeError(f"large-prefill batch returned token counts {output_lengths}, expected [1, 1]")
        prefill_workers = await server.get_refit_and_c1_receipts(expect_committed=True)

        events = _read_events()
        startup_events = [row for row in events if row.get("event") == "worker_startup"]
        graph_events = [row for row in events if row.get("event") in ("capture", "replay")]
        result["evidence"].update({
            "pre_refit_workers": before_workers,
            "post_refit_workers": after_workers,
            "post_refit_graph_workers": after_graph_workers,
            "prefill_workers": prefill_workers,
            "startup_events": startup_events,
            "graph_events": graph_events,
            "same_checkpoint_output": {
                "token_count": len(before_tokens),
                "before_sha256": _hash_token_ids(before_tokens),
                "pre_refit_replay_sha256": _hash_token_ids(before_replay_tokens),
                "after_sha256": _hash_token_ids(after_tokens),
                "bitwise_token_match": before_tokens == after_tokens,
                "pre_refit_replay_token_match": before_tokens == before_replay_tokens,
            },
            "prefill": {
                "route": "ATOMRayServer.generate_batch",
                "prompt_lengths": [len(tokenizer_ids_0), len(tokenizer_ids_1)],
                "total_prompt_tokens": len(tokenizer_ids_0) + len(tokenizer_ids_1),
                "output_count": len(prefill_outputs),
                "prompt_sha256": [_hash_token_ids(tokenizer_ids_0), _hash_token_ids(tokenizer_ids_1)],
            },
        })
        gate_result = validate_gate_evidence(
            startup_events=startup_events,
            graph_events=graph_events,
            pre_refit_workers=before_workers,
            post_refit_workers=after_workers,
            pre_refit_token_ids=before_tokens,
            post_refit_token_ids=after_tokens,
            prefill_workers=prefill_workers,
        )
        result["evidence"]["gate_validation"] = gate_result
        result["status"] = gate_result["status"]
        return result
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        result["worker_events"] = _read_events()
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        except OSError:
            pass
        raise
    finally:
        if server.engine is not None:
            engine = server.engine
            shutdown = getattr(engine, "shutdown", None)
            method_name = "shutdown"
            if not callable(shutdown):
                shutdown = getattr(engine, "close", None)
                method_name = "close"
            result["cleanup"]["engine_shutdown_method"] = method_name
            try:
                if not callable(shutdown):
                    raise RuntimeError("AsyncLLMEngine exposes neither shutdown() nor close()")
                shutdown_result = shutdown()
                if inspect.isawaitable(shutdown_result):
                    await shutdown_result
                result["cleanup"]["server_shutdown"] = True
            except BaseException as cleanup_error:
                result["status"] = "failed"
                result["cleanup"]["server_shutdown"] = False
                result["cleanup"]["error"] = (
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )
            finally:
                server.engine = None
        else:
            result["cleanup"]["server_shutdown"] = True
        result["worker_events"] = _read_events()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="container path for the outer-attested Qwen3-8B-Base mount")
    parser.add_argument("--output", default=os.environ.get("NATIVE_MXFP4_MODEL_GATE_OUTPUT", "model-gate-result.json"))
    args = parser.parse_args(argv)
    os.environ["NATIVE_MXFP4_MODEL_GATE_OUTPUT"] = args.output
    model_path = Path(args.model).resolve(strict=True)
    if not model_path.is_dir():
        raise SystemExit(f"model path is not a directory: {model_path}")
    try:
        result = asyncio.run(_run(model_path))
    except BaseException as exc:
        print(f"NATIVE_MXFP4_MODEL_GATE_NO_GO {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        output_path = Path(args.output)
        if not output_path.exists():
            try:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(
                    json.dumps(
                        {
                            "schema": "native-mxfp4-real-model-gate-run-v2",
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(),
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            except OSError:
                pass
        return 1
    if result.get("status") != "valid_complete_pass":
        print(f"NATIVE_MXFP4_MODEL_GATE_NO_GO status={result.get('status')!r}", file=sys.stderr, flush=True)
        return 1
    print("NATIVE_MXFP4_MODEL_GATE_VALID_COMPLETE_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
