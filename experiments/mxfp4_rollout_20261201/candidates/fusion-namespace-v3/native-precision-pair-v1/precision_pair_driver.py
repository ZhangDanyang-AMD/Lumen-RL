"""Run one observer-backed, fixed-length Qwen3-8B precision diagnostic cell.

This uses the public ``ATOMRayServer.generate_batch`` API. ``ignore_eos`` is
deliberately limited to this fixed-workload diagnostic and never qualifies a
FINAL natural-generation result.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import traceback
from functools import lru_cache
from enum import Enum
from pathlib import Path
from typing import Any

from precision_pair_contract import (
    ARMS,
    BATCH_SIZE,
    CELL_SCHEMA,
    CONTEXT_LENGTHS,
    OUTPUT_TOKENS,
    WARMUP_COUNT,
    TIMED_REQUEST_COUNT,
    arm_precision,
    expected_selected_layer_names,
    expected_target_names,
    graph_capture_sizes,
    validate_cell,
)


HERE = Path(__file__).resolve().parent
ARM_ENV = "NATIVE_MXFP4_FIXED_WORKLOAD_ARM"
PRECISION_ENV = "NATIVE_PRECISION_PAIR_PRECISION"
ROOT_ENV = "NATIVE_PRECISION_PAIR_ROOT"
GATE_ROOT_ENV = "NATIVE_MXFP4_MODEL_GATE_ROOT"
CANDIDATE_ROOT_ENV = "NATIVE_MXFP4_CALLER_ROOT"
EVENTS_ENV = "NATIVE_MXFP4_MODEL_GATE_EVENTS"
PHASE_ENV = "NATIVE_MXFP4_MODEL_GATE_PHASE_FILE"
OUTPUT_ENV = "NATIVE_MXFP4_MODEL_GATE_OUTPUT"
MODEL_RECEIPT_ENV = "NATIVE_MXFP4_MODEL_SOURCE_RECEIPT"
IMAGE_ENV = "NATIVE_MXFP4_MODEL_GATE_IMAGE_ID"
ASM_ENV = "LUMEN_ATOM_MXFP4_NATIVE_A4W4_ASM"
EXPECTED_IMAGE = "sha256:7e88217bda74072f418157e6f637726030df36537a81209c26b6691971a0b888"


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _atomic_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _read_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError("observer JSONL contains a non-object row")
            rows.append(value)
    return rows


def _set_phase(path: Path, phase: str) -> None:
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(phase + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_hashes(model_path: Path) -> dict[str, Any]:
    config = model_path / "config.json"
    index = model_path / "model.safetensors.index.json"
    if index.is_file():
        index_doc = json.loads(index.read_text(encoding="utf-8"))
        shard_names = sorted(set(index_doc.get("weight_map", {}).values()))
        if not shard_names:
            raise RuntimeError("read-only Base safetensors index has no referenced shards")
        shards = [(model_path / name).resolve(strict=True) for name in shard_names]
        if any(not path.is_relative_to(model_path.resolve(strict=True)) for path in shards):
            raise RuntimeError("safetensors index references a path outside the read-only model root")
    else:
        shards = sorted(model_path.glob("*.safetensors"), key=lambda path: path.name)
    shards = sorted(shards, key=lambda path: path.name)
    if not shards:
        raise RuntimeError("read-only Base checkpoint has no safetensors shards")
    artifact_hashes = {"config.json": _sha256_file(config)}
    if index.is_file():
        artifact_hashes[index.name] = _sha256_file(index)
    shard_hashes = {path.name: _sha256_file(path) for path in shards}
    identity = {"artifacts": artifact_hashes, "shards": shard_hashes}
    return {
        "config_sha256": artifact_hashes["config.json"],
        "index_sha256": artifact_hashes.get("model.safetensors.index.json"),
        "shard_sha256": shard_hashes,
        "checkpoint_identity_sha256": _canonical_sha256(identity),
        "hashing_method": "SHA-256 over config, optional safetensors index, and each sorted shard file",
    }


def _load_trusted_inventory(candidate_root: Path) -> dict[str, Any]:
    path = (candidate_root / "native_inventory.py").resolve(strict=True)
    spec = importlib.util.spec_from_file_location("_precision_pair_native_inventory", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the pure trusted name inventory")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    inventory = module.load_trusted_inventory(candidate_root / "native_model_inventory.json")
    if inventory.get("target_names") != expected_target_names():
        raise RuntimeError("trusted candidate inventory does not match the contract's 144 target names")
    if inventory.get("selected_layer_names") != expected_selected_layer_names():
        raise RuntimeError("trusted candidate inventory does not match the contract's 72 QKV/O names")
    return inventory


def _expected_environment(precision: str) -> dict[str, str]:
    mx = "1" if precision == "mxfp4" else "0"
    bf16_predicate = "1" if precision == "bf16" else "0"
    return {
        ASM_ENV: "0",
        "LUMEN_ATOM_NATIVE_MXFP4_GRAPH": mx,
        "LUMEN_ATOM_MXFP4_2D": mx,
        "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM": mx,
        "LUMEN_FAST_QUANT_DISPATCH": mx,
        "RL2_BF16_GLUON_PREDICATE": bf16_predicate,
        "LUMEN_ATOM_CLEAN_MAIN_RECIPE": "0",
        "ATOM_FORCE_ATTN_TRITON": "0",
        "ATOM_ALIGNED_KV_PACK": "0",
        "LUMEN_ATOM_ALIGNED_GRAPH": "0",
        "LUMEN_ATOM_RL_PATCH": "1",
        "LUMEN_ATOM_MAIN_LIFECYCLE": "1",
        "LUMEN_ATOM_MAIN_AITER_COMPAT": "0",
        "LUMENRL_ATOM_OP_ALIGNMENT": "0",
        "LUMEN_DISABLE_HF_ATTN_PATCH": "1",
    }


def _check_environment(arm: str, model_path: Path, output_path: Path) -> tuple[Any, dict[str, Any]]:
    if arm not in ARMS:
        raise ValueError(f"--arm must be one of {ARMS}")
    precision = arm_precision(arm)
    if os.environ.get(ARM_ENV) != arm or os.environ.get(PRECISION_ENV) != precision:
        raise RuntimeError("declared arm, outer arm, and precision environment disagree")
    if Path(os.environ[ROOT_ENV]).resolve(strict=True) != HERE:
        raise RuntimeError(f"{ROOT_ENV} must resolve to this diagnostic package")
    if os.environ.get(IMAGE_ENV) != EXPECTED_IMAGE:
        raise RuntimeError("outer image attestation differs from the pinned model-gate image")
    for name, value in _expected_environment(precision).items():
        if os.environ.get(name) != value:
            raise RuntimeError(f"precision startup environment mismatch: {name}={os.environ.get(name)!r}, expected {value!r}")

    gate_root = Path(os.environ[GATE_ROOT_ENV]).resolve(strict=True)
    candidate_root = Path(os.environ[CANDIDATE_ROOT_ENV]).resolve(strict=True)
    gate = importlib.import_module("model_gate_driver")
    if Path(gate.__file__).resolve().parent != gate_root:
        raise RuntimeError("model_gate_driver was imported from an unpinned package root")
    for name in (MODEL_RECEIPT_ENV, "LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE", "LUMEN_ATOM_RL_PATCH_BOOT_SITE"):
        if not os.environ.get(name):
            raise RuntimeError(f"required environment variable is missing: {name}")
    for name in ("LUMEN_ATOM_NATIVE_CALLER_BASE_SITECUSTOMIZE", "LUMEN_ATOM_RL_PATCH_BOOT_SITE"):
        if not Path(os.environ[name]).is_file():
            raise RuntimeError(f"startup source is missing: {os.environ[name]}")

    events = Path(os.environ[EVENTS_ENV])
    phase = Path(os.environ[PHASE_ENV])
    if output_path.exists() or phase.exists():
        raise RuntimeError("result output and phase marker must be fresh paths")
    if len({events.resolve(strict=False), phase.resolve(strict=False), output_path.resolve(strict=False)}) != 3:
        raise RuntimeError("events, phase, and result output paths must be distinct")
    existing_events = _read_events(events)
    parent_installs = [row for row in existing_events if row.get("event") == "precision_pair_observer_installed" and row.get("pid") == os.getpid()]
    if len(parent_installs) != 1:
        raise RuntimeError("precision-pair startup observer did not install exactly once in the driver process")

    model_path = model_path.resolve(strict=True)
    if not model_path.is_dir():
        raise RuntimeError(f"model path is not a directory: {model_path}")
    config_path, model_config_sha = gate._model_config(model_path)
    model_receipt = gate._verify_model_source_receipt(model_path, model_config_sha)
    gpu_map = gate._verify_selected_gpu_map()
    runtime = gate.collect_runtime_identity()
    if runtime.get("image_expected") != EXPECTED_IMAGE or runtime.get("outer_image_attestation") != EXPECTED_IMAGE:
        raise RuntimeError("runtime source identity and outer image attestation disagree")
    inventory = _load_trusted_inventory(candidate_root)
    if output_path.resolve() == events.resolve() or output_path.resolve() == phase.resolve():
        raise RuntimeError("result output overlaps observer paths")
    return gate, {
        "precision": precision,
        "model_path": model_path,
        "model_config_path": config_path,
        "model_config_sha256": model_config_sha,
        "model_source_receipt": model_receipt,
        "gpu_map": gpu_map,
        "runtime": runtime,
        "inventory": inventory,
        "events_path": events,
        "phase_path": phase,
    }


def _derive_serving_config(generated: dict[str, Any], precision: str) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        policy = generated["policy"]
        generation = policy["generation"]
        atom = generation["atom_cfg"]
        vllm = generation["vllm_cfg"]
        atom_engine = atom["engine_kwargs"]
        compilation = atom_engine["compilation_config"]
    except (KeyError, TypeError) as exc:
        raise RuntimeError("generated FINAL recipe is missing ATOM serving fields") from exc
    if generated.get("quantization", {}).get("rollout", {}).get("precision") != precision:
        raise RuntimeError("pinned FINAL generator materialized the wrong precision arm")
    if vllm.get("quantization") != "" or vllm.get("enforce_eager") is not False:
        raise RuntimeError("generated serving recipe must be unquantized at vLLM level and use graph execution")
    if atom_engine.get("enforce_eager") is not False:
        raise RuntimeError("generated ATOM serving recipe must use graph execution")
    if compilation != {"level": 0, "cudagraph_capture_sizes": graph_capture_sizes()}:
        raise RuntimeError("generated FINAL recipe must request graph capture sizes 1 through 64")
    if int(vllm.get("max_num_seqs", 0)) != BATCH_SIZE:
        raise RuntimeError("generated FINAL recipe must admit a batch of 64 sequences")
    quant = atom.get("online_quant_config")
    expected_quant = {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]}
    if precision == "mxfp4" and quant != expected_quant:
        raise RuntimeError("MXFP4 recipe must retain MXFP4-2D and exclude lm_head")
    if precision == "bf16" and quant not in (None, {}, ""):
        raise RuntimeError("BF16 recipe must remove the online MXFP4 quantization config")
    if int(atom.get("tensor_parallel_size", 1) or 1) != 1:
        raise RuntimeError("precision-pair runner requires TP1")
    max_model_len = atom.get("max_model_len") or vllm.get("max_model_len")
    if max_model_len is not None and int(max_model_len) < max(CONTEXT_LENGTHS) + OUTPUT_TOKENS:
        raise RuntimeError("model max length cannot hold the 8192+256 fixed workload")
    serving = {
        "tensor_parallel_size": int(atom.get("tensor_parallel_size", 1) or 1),
        "data_parallel_size": int(atom.get("data_parallel_size", 1) or 1),
        "enable_expert_parallel": int(atom.get("expert_parallel_size", 1) or 1) > 1,
        "gpu_memory_utilization": float(atom.get("gpu_memory_utilization") or vllm["gpu_memory_utilization"]),
        "max_num_batched_tokens": int(vllm["max_num_batched_tokens"]),
        "max_num_seqs": int(vllm["max_num_seqs"]),
        "enforce_eager": bool(vllm["enforce_eager"]),
        "enable_chunked_prefill": vllm["enable_chunked_prefill"],
        "enable_prefix_caching": atom["enable_prefix_caching"],
        "trust_remote_code": bool(vllm.get("trust_remote_code", False)),
    }
    if max_model_len:
        serving["max_model_len"] = int(max_model_len)
    kv_cache_dtype = str(atom.get("kv_cache_dtype", "auto") or "auto")
    if kv_cache_dtype != "auto":
        serving["kv_cache_dtype"] = kv_cache_dtype
    if quant:
        serving["online_quant_config"] = quant
    serving.update(dict(atom_engine))
    receipt = {
        "precision": precision,
        "max_num_seqs": serving["max_num_seqs"],
        "max_num_batched_tokens": serving["max_num_batched_tokens"],
        "enforce_eager": serving["enforce_eager"],
        "compilation_config": dict(compilation),
        "graph_capture_sizes": graph_capture_sizes(),
        "online_quant_config": quant,
        "enable_prefix_caching": serving["enable_prefix_caching"],
        "max_model_len": serving.get("max_model_len"),
        "public_weight_sync_bucket_size_mb": int(vllm["update_weights_bucket_megabytes"]),
        "source_precision": generated["quantization"]["rollout"]["precision"],
    }
    return serving, receipt


def _generate_serving_config(gate: Any, runtime: dict[str, Any], precision: str, output_parent: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    base_path = Path(runtime["source_paths"]["final_base_config"]).resolve(strict=True)
    generator = Path(runtime["source_paths"]["final_config_generator"]).resolve(strict=True)
    output_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="precision-pair-recipe-", dir=output_parent) as temporary:
        generated_path = Path(temporary) / "serving-config.yaml"
        command = [
            sys.executable, str(generator), str(base_path), str(generated_path),
            "--arm", precision, "--steps", "1",
            "--checkpoint-dir", str(Path(temporary) / "unused-checkpoint"),
            "--graph-max", str(BATCH_SIZE),
        ]
        if precision == "mxfp4":
            command.extend(("--exclude-layer", "lm_head"))
        environment = os.environ.copy()
        environment["PYTHONPATH"] = ""
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        completed = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False, env=environment)
        if completed.returncode != 0 or not generated_path.is_file():
            raise RuntimeError(f"pinned FINAL generator failed: rc={completed.returncode}; stderr={completed.stderr[-2000:]}")
        import yaml

        generated = yaml.safe_load(generated_path.read_text(encoding="utf-8"))
        generated_sha = gate.sha256_file(generated_path)
        engine_config, serving_receipt = _derive_serving_config(generated, precision)
        generation = generated["policy"]["generation"]
        recipe = {
            "schema": "native-precision-pair-final-recipe-v1",
            "source_base_yaml_sha256": runtime["source_hashes"]["final_base_config"],
            "source_generator_sha256": runtime["source_hashes"]["final_config_generator"],
            "generated_config_sha256": generated_sha,
            "generator_stdout_sha256": hashlib.sha256(completed.stdout.encode()).hexdigest(),
            "steps_requested": 1,
            "trainer_started": False,
            "checkpoint_created": False,
            "wandb_enabled": generated.get("logger", {}).get("wandb_enabled"),
            "source_serving_fields": {
                "policy_model_name": generated["policy"].get("model_name"),
                "max_total_sequence_length": generated["policy"].get("max_total_sequence_length"),
                "max_response_length": generated["policy"].get("max_response_length"),
                "atom_cfg": generation["atom_cfg"],
                "vllm_cfg": generation["vllm_cfg"],
                "rollout_precision": generated["quantization"]["rollout"]["precision"],
            },
            **serving_receipt,
            "diagnostic_deltas": [
                "FINAL generator was run with --steps 1 only to materialize serving configuration; no trainer started.",
                "Fixed synthetic token-ID prompts use batch 64, context 2048 only, and 256 output tokens.",
                "Generation sets ignore_eos=true, so this workload is diagnostic-only and is not FINAL natural-EOS acceptance.",
            ],
        }
        if recipe["steps_requested"] != 1 or recipe["wandb_enabled"] is not False:
            raise RuntimeError("disposable FINAL recipe unexpectedly enables training side effects")
        return engine_config, recipe


def _effective_engine_config(engine: Any) -> dict[str, Any]:
    config = getattr(engine, "config", None)
    if config is None or not dataclasses.is_dataclass(config):
        raise RuntimeError("AsyncLLMEngine does not expose its effective ATOM Config dataclass")

    def convert(value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, Enum):
            return value.name
        if isinstance(value, Path):
            return str(value)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return {field.name: convert(getattr(value, field.name)) for field in dataclasses.fields(value)}
        if isinstance(value, dict):
            return {str(key): convert(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        if isinstance(value, set):
            return [convert(item) for item in sorted(value, key=repr)]
        return repr(value)

    return {field.name: convert(getattr(config, field.name)) for field in dataclasses.fields(config)}


@lru_cache(maxsize=8)
def _candidate_tokens(vocab_size: int, excluded_ids: tuple[int, ...]) -> tuple[int, ...]:
    excluded = set(excluded_ids)
    return tuple(token for token in range(vocab_size) if token not in excluded)


def _deterministic_tokens(vocab_size: int, *, seed: int, count: int, excluded: set[int]) -> list[int]:
    candidates = _candidate_tokens(vocab_size, tuple(sorted(excluded)))
    if len(candidates) < 128:
        raise RuntimeError("checkpoint vocabulary is too small after excluding special tokens")
    rng = random.Random(seed)
    return [candidates[rng.randrange(len(candidates))] for _ in range(count)]


def _prompt_schedule(vocab_size: int, excluded: set[int], context: int) -> tuple[list[list[list[int]]], list[list[str]]]:
    prompts_by_request: list[list[list[int]]] = []
    hashes_by_request: list[list[str]] = []
    for request_index in range(WARMUP_COUNT + TIMED_REQUEST_COUNT):
        prompts = []
        for row in range(BATCH_SIZE):
            seed = context * 1_000_000 + request_index * BATCH_SIZE + row + 101
            prompts.append(_deterministic_tokens(vocab_size, seed=seed, count=context, excluded=excluded))
        hashes = [token_ids_sha256(prompt) for prompt in prompts]
        if len(set(hashes)) != BATCH_SIZE:
            raise RuntimeError(f"context {context} request {request_index} has duplicate synthetic prompts")
        prompts_by_request.append(prompts)
        hashes_by_request.append(hashes)
    if len({tuple(row) for row in hashes_by_request}) != len(hashes_by_request):
        raise RuntimeError(f"context {context} repeats an identical batch and could hit prefix cache")
    return prompts_by_request, hashes_by_request


def token_ids_sha256(token_ids: list[int]) -> str:
    digest = hashlib.sha256()
    for token in token_ids:
        value = int(token)
        if value < 0 or value > 0xFFFFFFFF:
            raise ValueError("token IDs must fit unsigned 32-bit values")
        digest.update(value.to_bytes(4, "little", signed=False))
    return digest.hexdigest()


def _tokens_from_output(output: Any, expected: int, label: str) -> list[int]:
    if not isinstance(output, dict) or not isinstance(output.get("token_ids"), (list, tuple)):
        raise RuntimeError(f"{label} output lacks public token_ids")
    tokens = [int(value) for value in output["token_ids"]]
    if len(tokens) != expected:
        raise RuntimeError(f"{label} must return exactly {expected} tokens, got {len(tokens)}")
    return tokens


def _tokens_from_batch(outputs: Any, label: str) -> list[list[int]]:
    if not isinstance(outputs, list) or len(outputs) != BATCH_SIZE:
        raise RuntimeError(f"{label} must return exactly {BATCH_SIZE} public generate_batch outputs")
    return [_tokens_from_output(output, OUTPUT_TOKENS, label) for output in outputs]


def _graph_receipt(events: list[dict[str, Any]]) -> dict[str, Any]:
    captures: set[int] = set()
    replays: dict[str, int] = {}
    rows = [row for row in events if row.get("event") == "precision_pair_graph_phase_summary"]
    if not rows:
        raise RuntimeError("observer did not emit ReqGraph phase summaries")
    for row in rows:
        phase = row.get("phase")
        counters = row.get("counters")
        if not isinstance(phase, str) or not isinstance(counters, list):
            raise RuntimeError("malformed ReqGraph phase summary")
        for counter in counters:
            key = counter.get("key")
            graph_type = str(counter.get("graph_type", ""))
            if graph_type != "ReqGraph" or key != [BATCH_SIZE, 0]:
                continue
            batch = BATCH_SIZE
            if int(counter.get("capture_count", 0)) > 0:
                captures.add(batch)
            replay_count = int(counter.get("replay_count", 0))
            if batch == BATCH_SIZE and replay_count > 0:
                replays[phase] = replays.get(phase, 0) + replay_count
    return {
        "configured_capture_sizes": graph_capture_sizes(),
        "observed_capture_sizes": sorted(captures),
        "replays_by_phase": replays,
        "event_row_count": len(rows),
    }


def _worker_events(events: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    starts = [row for row in events if row.get("event") == "precision_pair_worker_startup"]
    if len(starts) != 1 or starts[0].get("rank") != 0 or starts[0].get("world_size") != 1:
        raise RuntimeError(f"expected exactly one real TP1 worker startup receipt; got {len(starts)}")
    startup = starts[0]
    inventory = startup.get("worker_inventory")
    if not isinstance(inventory, dict):
        raise RuntimeError("worker startup receipt lacks real precision inventory/storage")
    updates = [row for row in events if row.get("event") == "precision_pair_weight_sync_complete"]
    if len(updates) != 1 or updates[0].get("rank") != 0:
        raise RuntimeError(f"expected one completed public SHM worker update receipt; got {len(updates)}")
    return inventory, updates[0]


async def _run_arm(arm: str, model_path: Path, output_path: Path) -> dict[str, Any]:
    gate, identity = _check_environment(arm, model_path, output_path)
    precision = identity["precision"]
    runtime = identity["runtime"]
    checkpoint = _checkpoint_hashes(identity["model_path"])
    checkpoint_identity = checkpoint["checkpoint_identity_sha256"]
    engine_config, recipe = _generate_serving_config(gate, runtime, precision, output_path.parent)
    model_config = json.loads(identity["model_config_path"].read_text(encoding="utf-8"))

    import torch

    if int(torch.cuda.device_count()) != 1:
        raise RuntimeError("precision-pair diagnostic requires exactly one approved visible GPU")
    torch.cuda.set_device(0)
    gpu_properties = torch.cuda.get_device_properties(0)
    arch = str(getattr(gpu_properties, "gcnArchName", ""))
    if not arch.startswith("gfx950"):
        raise RuntimeError(f"selected GPU is not the pinned CDNA4 gfx950 device: {arch}")
    runtime["torch_version"] = str(torch.__version__)
    runtime_identity = {
        "image": runtime["image_expected"],
        "source_hashes": runtime["source_hashes"],
        "model_config_sha256": identity["model_config_sha256"],
        "trusted_target_names_sha256": _canonical_sha256(identity["inventory"]["target_names"]),
        "model_mount": {
            key: identity["model_source_receipt"].get(key)
            for key in ("source_asset", "mount_read_only", "outer_mount_verified", "image_id", "config_sha256")
        },
        "selected_gpu_map_sha256": identity["gpu_map"]["sha256"],
        "selected_gpu": {
            "uuid": identity["gpu_map"]["unique_id"],
            "pci": identity["gpu_map"]["pci"],
            "render": identity["gpu_map"]["render"],
        },
    }
    runtime_identity_hash = _canonical_sha256(runtime_identity)
    output_path = output_path.resolve()
    result: dict[str, Any] = {
        "schema": CELL_SCHEMA,
        "status": "running",
        "arm": arm,
        "precision": precision,
        "model_path": str(identity["model_path"]),
        "model_config_sha256": identity["model_config_sha256"],
        "checkpoint": {key: checkpoint[key] for key in ("config_sha256", "index_sha256", "shard_sha256", "hashing_method")},
        "checkpoint_identity_sha256": checkpoint_identity,
        "runtime": runtime,
        "runtime_identity": runtime_identity,
        "runtime_identity_sha256": runtime_identity_hash,
        "model_source_receipt": identity["model_source_receipt"],
        "selected_gpu": {
            "uuid": identity["gpu_map"]["unique_id"],
            "pci": identity["gpu_map"]["pci"],
            "render": identity["gpu_map"]["render"],
            "physical_map_index": identity["gpu_map"]["physical_map_index"],
            "map_sha256": identity["gpu_map"]["sha256"],
            "arch": arch,
        },
        "requested_engine_config": dict(engine_config),
        "effective_config": {},
        "requested_recipe": recipe,
        "generation_policy": {
            "do_sample": False,
            "ignore_eos": True,
            "output_tokens": OUTPUT_TOKENS,
            "classification": "diagnostic_only",
            "api": "ATOMRayServer.generate_batch",
            "seed": 10086,
            "prompt_kind": "deterministic synthetic token IDs; not natural-language evaluation data",
        },
        "cleanup": {"server_shutdown": False},
        "short_refit_check": {},
        "weight_sync_source": "gate._load_safetensors(model_path) and public AsyncLLMEngine.load_weights(mode='shm')",
        "contexts": [],
    }
    _atomic_write(output_path, result)

    from lumenrl.engine.inference.atom_ray_server import ATOMRayServer

    server = None
    try:
        _set_phase(identity["phase_path"], "engine_startup")
        kwargs = dict(engine_config)
        kwargs["model"] = str(identity["model_path"])
        server = ATOMRayServer(
            model_name=str(identity["model_path"]),
            engine_kwargs=kwargs,
            replica_rank=0,
            base_seed=10086,
        )
        if not await server.launch():
            raise RuntimeError("ATOMRayServer.launch returned false")
        result["effective_config"] = gate._effective_engine_config(server.engine)
        result["engine_identity"] = {
            "class": f"{type(server.engine).__module__}.{type(server.engine).__name__}",
            "runner_qualname": "atom.rollout.model_runner_ext.RLHFModelRunner",
        }
        _validate_effective_config(result["effective_config"], recipe, precision)

        vocab_size = int(model_config.get("vocab_size", 0))
        if vocab_size <= 0:
            raise RuntimeError("pinned Base model config does not expose a positive vocab_size")
        eos_ids = model_config.get("eos_token_id", [])
        excluded = {int(eos_ids)} if isinstance(eos_ids, int) else {int(value) for value in eos_ids or []}
        special = model_config.get("bos_token_id")
        if isinstance(special, int):
            excluded.add(special)
        short_prompt = _deterministic_tokens(vocab_size, seed=0xD1A600, count=128, excluded=excluded)
        result["short_refit_check"]["prompt_sha256"] = token_ids_sha256(short_prompt)
        sampling_short = {"max_tokens": 2, "do_sample": False, "seed": 10086, "ignore_eos": True}

        _set_phase(identity["phase_path"], "short_pre_refit")
        pre = await server.generate(short_prompt, dict(sampling_short), request_id="precision-pair-pre-refit")
        pre_tokens = _tokens_from_output(pre, 2, "pre-refit short request")
        result["short_refit_check"]["pre_refit"] = {
            "output_token_count": len(pre_tokens),
            "output_sha256": token_ids_sha256(pre_tokens),
        }
        _atomic_write(output_path, result)

        bucket_mb = int(recipe["public_weight_sync_bucket_size_mb"])
        refit_started = time.perf_counter_ns()
        refit_started_unix_ns = time.time_ns()
        result["public_shm_refit_call"] = {
            "method": "AsyncLLMEngine.load_weights",
            "source": "same read-only model_path safetensors iterator",
            "bucket_size_mb": bucket_mb,
            "num_gpus": 1,
            "mode": "shm",
            "started_unix_ns": refit_started_unix_ns,
        }
        server.engine.load_weights(
            gate._load_safetensors(identity["model_path"]),
            bucket_size_mb=bucket_mb,
            num_gpus=1,
            mode="shm",
        )
        torch.cuda.synchronize()
        result["public_shm_refit_call"].update({
            "finished_unix_ns": time.time_ns(),
            "wall_ms": (time.perf_counter_ns() - refit_started) / 1e6,
            "status": "returned_successfully",
        })
        _set_phase(identity["phase_path"], "short_post_refit")
        post = await server.generate(short_prompt, dict(sampling_short), request_id="precision-pair-post-refit")
        post_tokens = _tokens_from_output(post, 2, "post-refit short request")
        result["short_refit_check"]["post_refit"] = {
            "output_token_count": len(post_tokens),
            "output_sha256": token_ids_sha256(post_tokens),
        }
        result["short_refit_check"]["pre_post_output_hashes_match"] = (
            result["short_refit_check"]["pre_refit"]["output_sha256"]
            == result["short_refit_check"]["post_refit"]["output_sha256"]
        )
        _atomic_write(output_path, result)

        for context in CONTEXT_LENGTHS:
            prompts_by_request, hashes_by_request = _prompt_schedule(vocab_size, excluded, context)
            case: dict[str, Any] = {
                "context_tokens": context,
                "batch_size": BATCH_SIZE,
                "output_tokens": OUTPUT_TOKENS,
                "prompt_kind": "deterministic synthetic token IDs",
                "prompt_tokens_by_request": [[context] * BATCH_SIZE for _ in prompts_by_request],
                "prompt_sha256_by_request": hashes_by_request,
                "requests": [],
            }
            result["contexts"].append(case)
            for request_index, prompts in enumerate(prompts_by_request):
                role = "warmup" if request_index == 0 else "timed"
                phase_name = f"context{context}_{role}_{request_index}"
                _set_phase(identity["phase_path"], phase_name)
                started = time.perf_counter_ns()
                started_unix_ns = time.time_ns()
                outputs = await server.generate_batch(
                    prompts,
                    {"max_tokens": OUTPUT_TOKENS, "do_sample": False, "seed": 10086, "ignore_eos": True},
                )
                finished_unix_ns = time.time_ns()
                tokens = _tokens_from_batch(outputs, phase_name)
                request_row = {
                    "role": role,
                    "request_index": request_index,
                    "phase": phase_name,
                    "wall_ms": (time.perf_counter_ns() - started) / 1e6,
                    "started_unix_ns": started_unix_ns,
                    "finished_unix_ns": finished_unix_ns,
                    "prompt_sha256": hashes_by_request[request_index],
                    "output_token_count": [len(row) for row in tokens],
                    "output_sha256": [token_ids_sha256(row) for row in tokens],
                }
                case["requests"].append(request_row)
                _atomic_write(output_path, result)

        # Force the observer to flush the final timed phase before shutdown.
        # This diagnostic request is outside the timed workload.
        _set_phase(identity["phase_path"], "diagnostic_flush")
        flush_output = await server.generate(
            short_prompt,
            dict(sampling_short),
            request_id="precision-pair-diagnostic-flush",
        )
        flush_tokens = _tokens_from_output(flush_output, 2, "diagnostic flush request")
        result["diagnostic_flush_request"] = {
            "phase": "diagnostic_flush",
            "output_token_count": len(flush_tokens),
            "output_sha256": token_ids_sha256(flush_tokens),
            "timed": False,
        }

        result["status"] = "captured_pending_validation"
        _atomic_write(output_path, result)
        return result
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        return result
    finally:
        if server is not None and server.engine is not None:
            engine = server.engine
            shutdown = getattr(engine, "shutdown", None)
            method = "shutdown"
            if not callable(shutdown):
                shutdown = getattr(engine, "close", None)
                method = "close"
            result["cleanup"]["engine_shutdown_method"] = method
            try:
                if not callable(shutdown):
                    raise RuntimeError("AsyncLLMEngine exposes neither shutdown() nor close()")
                shutdown_result = shutdown()
                if inspect.isawaitable(shutdown_result):
                    await shutdown_result
                result["cleanup"]["server_shutdown"] = True
            except BaseException as cleanup_error:
                result["cleanup"]["server_shutdown"] = False
                result["cleanup"]["error"] = f"{type(cleanup_error).__name__}: {cleanup_error}"
                result["status"] = "failed"
            finally:
                server.engine = None
        else:
            result["cleanup"]["server_shutdown"] = True
        if result.get("status") != "failed" and result.get("cleanup", {}).get("server_shutdown") is True:
            try:
                events = _read_events(identity["events_path"])
                worker_inventory, sync_event = _worker_events(events)
                graph = _graph_receipt(events)
                result["worker_inventory"] = worker_inventory
                result["weight_sync"] = {
                    "status": "complete",
                    "load_weights_calls": 1,
                    "worker_update_completions": 1,
                    "updated_parameter_count": int(sync_event.get("updated_parameter_count", 0)),
                    "transport_method": sync_event.get("transport_method"),
                    "bucket_update_counts": sync_event.get("bucket_update_counts"),
                    "worker_rank": sync_event.get("rank"),
                    "worker_pid": sync_event.get("pid"),
                }
                result["graph_receipt"] = graph
                result["observer_events"] = [
                    row for row in events
                    if row.get("event") in (
                        "precision_pair_worker_startup",
                        "precision_pair_weight_sync_complete",
                        "precision_pair_graph_phase_summary",
                    )
                ]
                result["status"] = "complete"
                validate_cell(result, expected_arm=arm)
            except BaseException as exc:
                result["status"] = "failed"
                result["error"] = f"{type(exc).__name__}: {exc}"
                result["traceback"] = traceback.format_exc()
        try:
            _atomic_write(output_path, result)
        except OSError:
            pass


def _validate_effective_config(effective: dict[str, Any], recipe: dict[str, Any], precision: str) -> None:
    if effective.get("max_num_seqs") != BATCH_SIZE:
        raise RuntimeError("effective ATOM Config max_num_seqs is not 64")
    if effective.get("enforce_eager") is not False:
        raise RuntimeError("effective ATOM Config did not retain graph execution")
    compile_config = effective.get("compilation_config")
    if not isinstance(compile_config, dict) or compile_config.get("cudagraph_capture_sizes") != graph_capture_sizes():
        raise RuntimeError("effective ATOM Config does not confirm graph capture sizes 1 through 64")
    online_quant = effective.get("online_quant_config")
    if precision == "bf16" and online_quant not in (None, {}, ""):
        raise RuntimeError("effective BF16 ATOM Config retained online quantization")
    if precision == "mxfp4" and online_quant != {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]}:
        raise RuntimeError("effective MXFP4 ATOM Config does not match FINAL layer policy")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    try:
        result = asyncio.run(_run_arm(args.arm, Path(args.model), output))
    except BaseException as exc:
        result = {
            "schema": CELL_SCHEMA,
            "status": "failed",
            "arm": args.arm,
            "precision": arm_precision(args.arm),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "cleanup": {"server_shutdown": False},
        }
        try:
            _atomic_write(output, result)
        except OSError:
            pass
    if result.get("status") != "complete" or result.get("cleanup", {}).get("server_shutdown") is not True:
        print(f"NATIVE_PRECISION_PAIR_NO_GO {result.get('error', result.get('status'))}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps({
        "status": result["status"],
        "arm": args.arm,
        "precision": result["precision"],
        "contexts": [row["context_tokens"] for row in result["contexts"]],
        "batches_per_context": WARMUP_COUNT + TIMED_REQUEST_COUNT,
        "batch_size": BATCH_SIZE,
        "output_tokens": OUTPUT_TOKENS,
        "performance_qualified": False,
        "final_acceptance": False,
    }, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
