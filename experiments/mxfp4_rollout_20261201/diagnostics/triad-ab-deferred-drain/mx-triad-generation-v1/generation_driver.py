"""Run one native-MXFP4 natural generation (A) or teacher-forced replay (B).

The public interface is intentionally small and uses the same pinned FINAL
serving recipe in both modes.  Raw IDs, chosen-token logprobs, and B logits stay
under ``--private-root``; the public result contains hashes and receipts only.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import importlib.util
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

from generation_contract import token_sha256, validated_generation
import triad_precision_gate as triad_precision


RESULT_SCHEMA = "mx-logprob-triad-serving-v1"
SCHEDULE_SCHEMA = "mx-logprob-triad-schedule-v1"
DEFAULT_DATASET = "/dataroot/data_cached/qwen3-8b-maxprompt1024/dapo-math-17k.filtered.parquet"
NATIVE_ENV_KEYS = (
    "LUMEN_ATOM_NATIVE_MXFP4_GRAPH",
    "LUMEN_ATOM_MXFP4_2D",
    "ATOM_USE_FP4_NON_SHUFFLE_TRITON_GEMM",
    "LUMEN_FAST_QUANT_DISPATCH",
    "LUMEN_ATOM_MAIN_AITER_COMPAT",
    "LUMENRL_ATOM_OP_ALIGNMENT",
    "LUMEN_ATOM_ALIGNED_GRAPH",
    "ATOM_ALIGNED_KV_PACK",
    "ATOM_FORCE_ATTN_TRITON",
    "LUMEN_ATOM_RL_PATCH",
    "LUMEN_ATOM_MAIN_LIFECYCLE",
    "LUMEN_ATOM_CLEAN_MAIN_RECIPE",
    "LUMEN_DISABLE_HF_ATTN_PATCH",
)
TOKENIZER_ASSET_MATCHER = "hf-tokenizer-assets-v1"


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path, value: Mapping[str, Any], *, refuse_existing: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if refuse_existing and path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(dict(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _load_precision_pair_driver():
    root_value = os.environ.get("NATIVE_PRECISION_PAIR_ROOT")
    if not root_value:
        raise RuntimeError("NATIVE_PRECISION_PAIR_ROOT is required")
    root = Path(root_value).resolve(strict=True)
    path = (root / "precision_pair_driver.py").resolve(strict=True)
    contract = (root / "precision_pair_contract.py").resolve(strict=True)
    if not path.is_relative_to(root) or not contract.is_relative_to(root):
        raise RuntimeError("read-only precision-pair helpers escaped their pinned root")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    existing = sys.modules.get("precision_pair_contract")
    if existing is not None and Path(existing.__file__).resolve() != contract:
        raise RuntimeError("precision_pair_contract is already imported from an unpinned location")
    spec = importlib.util.spec_from_file_location("_mx_triad_precision_pair_driver", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the original precision-pair helper")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if Path(module.__file__).resolve() != path:
        raise RuntimeError("precision-pair helper imported from an unexpected source")
    return module


def _load_b_adapter():
    here = Path(__file__).resolve().parent
    default = here.parent / "mx-triad-atom-v1"
    root = Path(os.environ.get("TRIAD_ATOM_ADAPTER_ROOT", default)).resolve(strict=True)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module("atom_teacher_forced_b1")
    if Path(module.__file__).resolve().parent != root:
        raise RuntimeError("B adapter imported from an unpinned source directory")
    return module


def _checkpoint_manifest(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    artifacts = {"config.json": checkpoint["config_sha256"]}
    if checkpoint.get("index_sha256"):
        artifacts["model.safetensors.index.json"] = checkpoint["index_sha256"]
    return {
        "artifacts": artifacts,
        "shards": dict(checkpoint["shard_sha256"]),
        "hashing_method": checkpoint["hashing_method"],
    }


def _runtime_identity_manifest(gate: Any, identity: Mapping[str, Any], torch_version: str) -> dict[str, Any]:
    runtime = dict(identity["runtime"])
    runtime["torch_version"] = torch_version
    gpu = identity["gpu_map"]
    receipt = identity["model_source_receipt"]
    return {
        "image": runtime["image_expected"],
        "source_hashes": dict(runtime["source_hashes"]),
        "model_config_sha256": identity["model_config_sha256"],
        "trusted_target_names_sha256": canonical_sha256(identity["inventory"]["target_names"]),
        "model_mount": {
            key: receipt.get(key)
            for key in ("source_asset", "mount_read_only", "outer_mount_verified", "image_id", "config_sha256")
        },
        "selected_gpu_map_sha256": gpu["sha256"],
        "selected_gpu": {"uuid": gpu["unique_id"], "pci": gpu["pci"], "render": gpu["render"]},
    }


def tokenizer_asset_hashes(model_root: Path) -> dict[str, str]:
    """Hash tokenizer assets by checkpoint-relative POSIX path."""
    root = model_root.resolve(strict=True)
    hashes: dict[str, str] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        name = path.name.lower()
        selected = (
            name in {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"}
            or name.startswith("chat_template")
            or name.startswith("vocab")
            or name.startswith("merges")
            or path.suffix.lower() in {".model", ".tiktoken"}
        )
        if not selected:
            continue
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise RuntimeError("tokenizer asset resolves outside the read-only checkpoint")
        relative = path.relative_to(root).as_posix()
        hashes[relative] = sha256_file(resolved)
    if not hashes:
        raise RuntimeError("read-only checkpoint contains no recognized tokenizer assets")
    return dict(sorted(hashes.items()))


def _native_environment() -> dict[str, str | None]:
    return {name: os.environ.get(name) for name in NATIVE_ENV_KEYS}


def _validate_live_route(helper: Any, effective: Mapping[str, Any], recipe: Mapping[str, Any]) -> int:
    helper._validate_effective_config(dict(effective), dict(recipe), "mxfp4")
    true_vocab = effective.get("true_vocab_size", 0)
    if true_vocab not in (0, None):
        raise RuntimeError("native FINAL3 route must not enable the legacy true-vocabulary mask")
    compile_config = effective.get("compilation_config")
    sizes = compile_config.get("cudagraph_capture_sizes") if isinstance(compile_config, Mapping) else None
    if sizes != list(range(1, 65)):
        raise RuntimeError("effective native route must retain capture sizes 1..64")
    if os.environ.get("LUMEN_ATOM_NATIVE_MXFP4_GRAPH") != "1" or os.environ.get("LUMENRL_ATOM_OP_ALIGNMENT") != "0":
        raise RuntimeError("effective recipe is not native MXFP4 with alignment disabled")
    return int(effective.get("vocab_size") or 0)


def _load_base_policy(helper: Any, runtime: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(runtime["source_paths"]["final_base_config"]).resolve(strict=True)
    import yaml

    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    policy = value.get("policy", {}) if isinstance(value, dict) else {}
    return dict(policy) if isinstance(policy, Mapping) else {}


def select_final_prompt(dataset_path: Path, *, seed: int, tokenizer: Any, base_policy: Mapping[str, Any]):
    """Select FINAL's first torch.randperm row and reuse RLTrainer prompt formatting."""
    from datasets import load_dataset
    import torch
    from lumenrl.trainer.rl_trainer import RLTrainer

    dataset_path = dataset_path.resolve(strict=True)
    dataset = load_dataset("parquet", data_files=str(dataset_path), split="train")
    if len(dataset) <= 0:
        raise RuntimeError("FINAL DAPO dataset has no rows")
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    selected_index = int(torch.randperm(len(dataset), generator=generator)[0].item())
    row = dataset[selected_index]
    owner = SimpleNamespace(
        _tokenizer=tokenizer,
        config=SimpleNamespace(
            policy=SimpleNamespace(enable_thinking=base_policy.get("enable_thinking")),
        ),
    )
    prompt_text, ground_truth = RLTrainer._extract_prompt_gt(owner, row)
    tokenizer.padding_side = "left"
    encoded = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=True,
        max_length=1024,
    )
    prompt_ids = encoded.get("input_ids") if isinstance(encoded, Mapping) else None
    if hasattr(prompt_ids, "tolist"):
        prompt_ids = prompt_ids.tolist()
    if isinstance(prompt_ids, list) and prompt_ids and isinstance(prompt_ids[0], list):
        if len(prompt_ids) != 1:
            raise RuntimeError("single FINAL sample tokenization unexpectedly returned multiple rows")
        prompt_ids = prompt_ids[0]
    if not isinstance(prompt_ids, list) or not prompt_ids:
        raise RuntimeError("FINAL production tokenizer returned no prompt IDs")
    prompt_ids = [int(value) for value in prompt_ids]
    return {
        "dataset_path": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "dataset_rows": len(dataset),
        "selected_row_index": selected_index,
        "selected_raw_row_sha256": canonical_sha256(dict(row)),
        "prompt_text_sha256": hashlib.sha256(str(prompt_text).encode("utf-8")).hexdigest(),
        "ground_truth_sha256": hashlib.sha256(str(ground_truth).encode("utf-8")).hexdigest(),
        "prompt_token_ids": prompt_ids,
        "prompt_token_ids_sha256": token_sha256(prompt_ids),
        "enable_thinking": base_policy.get("enable_thinking"),
        "tokenizer_padding_side": tokenizer.padding_side,
        "tokenizer_args": {"add_special_tokens": False, "truncation": True, "max_length": 1024},
    }


def _phase(path: Path, value: str) -> None:
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    temporary.write_text(value + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _private_schedule(
    *,
    run_id: str,
    private_root: Path,
    identity: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
    runtime_manifest: Mapping[str, Any],
    tokenizer_hashes: Mapping[str, str],
    serving_config: Mapping[str, Any],
    prompt_record: Mapping[str, Any],
    generated: Mapping[str, Any],
    eos_token_id: int,
) -> dict[str, Any]:
    prompt = list(prompt_record["prompt_token_ids"])
    response = list(generated["response_token_ids"])
    return {
        "schema": SCHEDULE_SCHEMA,
        "run_id": run_id,
        "scratch_root": str(private_root.resolve()),
        "arm": "mxfp4_native",
        "prompt_token_ids": prompt,
        "response_token_ids": response,
        "prompt_token_ids_sha256": token_sha256(prompt),
        "response_token_ids_sha256": token_sha256(response),
        "attention_mask": [1] * (len(prompt) + len(response)),
        "temperature": 1.0,
        "top_k": -1,
        "top_p": 1.0,
        "max_new_tokens": 256,
        "eos_token_id": int(eos_token_id),
        "identity": {
            "checkpoint_identity_sha256": checkpoint["checkpoint_identity_sha256"],
            "model_config_sha256": identity["model_config_sha256"],
            "runtime_identity_sha256": canonical_sha256(runtime_manifest),
            "tokenizer_identity_sha256": canonical_sha256(tokenizer_hashes),
        },
        "checkpoint_manifest": _checkpoint_manifest(checkpoint),
        "runtime_identity_manifest": dict(runtime_manifest),
        "tokenizer_files_sha256": dict(tokenizer_hashes),
        "tokenizer_asset_manifest_schema": TOKENIZER_ASSET_MATCHER,
        "serving_config": dict(serving_config),
        "serving_config_sha256": _serving_config_sha256(serving_config),
        "serving_config_semantic_sha256": _serving_config_semantic_sha256(serving_config),
        "serving_graph_size": 64,
        "generation_logprobs": list(generated["generation_logprobs"]),
        "stop_reason": generated["stop_reason"],
        "source_sample": {key: value for key, value in prompt_record.items() if key != "prompt_token_ids"},
    }


def _normalize_effective_engine_config(effective: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize only known per-process fields while retaining semantic settings."""
    if not effective:
        return {}
    if effective.get("tensor_parallel_size", 1) != 1:
        raise RuntimeError("effective serving config must retain tensor_parallel_size=1")
    if effective.get("true_vocab_size") not in (None, 0):
        raise RuntimeError("effective serving config must not enable a true-vocabulary mask")
    online_quant = effective.get("online_quant_config")
    expected_quant = {"global_quant_config": "mxfp4_2d", "exclude_layer": ["lm_head"]}
    if not isinstance(online_quant, Mapping) or dict(online_quant) != expected_quant:
        raise RuntimeError("effective serving config must retain MXFP4-2D while excluding lm_head")
    raw_quant = effective.get("quant_config")
    if isinstance(raw_quant, Mapping):
        quant_class = raw_quant.get("__class__") or raw_quant.get("class")
    elif isinstance(raw_quant, str):
        match = re.fullmatch(r"<(.+?) object at 0x[0-9a-fA-F]+>", raw_quant.strip())
        quant_class = match.group(1) if match else None
    else:
        quant_class = None
    if not isinstance(quant_class, str) or not quant_class:
        raise RuntimeError("effective QuantizationConfig lacks a stable type receipt")

    normalized = dict(effective)
    # These are process-allocation values. Keep all other Config and
    # ParallelConfig fields in the semantic hash so TP/DP changes remain visible.
    normalized.pop("port", None)
    parallel = normalized.get("parallel_config")
    if isinstance(parallel, Mapping):
        parallel = dict(parallel)
        parallel.pop("data_parallel_base_port", None)
        normalized["parallel_config"] = parallel
    normalized["quant_config"] = {
        "class": quant_class,
        "online_quant_config": dict(online_quant),
        "semantic_source": "validated effective online_quant_config",
    }
    return normalized


def _make_serving_config(
    requested: Mapping[str, Any],
    effective: Mapping[str, Any],
    recipe: Mapping[str, Any],
    *,
    worker_inventory: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    serving = {
        "requested_engine_config": dict(requested),
        "effective_engine_config": _normalize_effective_engine_config(effective),
        # Preserve the entire observer conversion for audit, including raw
        # process ports and the original QuantizationConfig repr. It is omitted
        # only from the cross-run semantic digest below.
        "effective_engine_config_raw": dict(effective),
        "serving_recipe": _stable_recipe(recipe),
        "native_environment": _native_environment(),
        "tokenizer_true_vocab_size": None,
        "main_logprob_normalization": "finite sampler-input support observed by B; no external true-vocab mask override",
    }
    if worker_inventory is not None:
        serving["worker_inventory_semantics_sha256"] = triad_precision.worker_inventory_semantics_sha256(dict(worker_inventory))
    return serving


def _serving_config_sha256(serving_config: Mapping[str, Any]) -> str:
    """Digest the complete persisted config receipt, including raw effective config."""
    return canonical_sha256(serving_config)


def _serving_config_semantic_sha256(serving_config: Mapping[str, Any]) -> str:
    """Digest the cross-run recipe after only the documented volatile raw receipt is excluded."""
    semantic = {key: value for key, value in serving_config.items() if key != "effective_engine_config_raw"}
    return canonical_sha256(semantic)


def _worker_startup_inventory(events: list[dict[str, Any]], *, expected_arm: str) -> dict[str, Any]:
    starts = [row for row in events if row.get("event") == "precision_pair_worker_startup"]
    if len(starts) != 1 or starts[0].get("rank") != 0 or starts[0].get("world_size") != 1:
        raise RuntimeError(f"expected exactly one real TP1 worker startup receipt; got {len(starts)}")
    inventory = starts[0].get("worker_inventory")
    triad_precision.validate_worker_inventory(inventory, precision="mxfp4", expected_arm=expected_arm)
    return inventory


def _verify_live_schedule(schedule: Mapping[str, Any], *, identity: Mapping[str, Any], checkpoint: Mapping[str, Any],
                          runtime_manifest: Mapping[str, Any], tokenizer_hashes: Mapping[str, str]) -> None:
    expected = {
        "checkpoint_identity_sha256": checkpoint["checkpoint_identity_sha256"],
        "model_config_sha256": identity["model_config_sha256"],
        "runtime_identity_sha256": canonical_sha256(runtime_manifest),
        "tokenizer_identity_sha256": canonical_sha256(tokenizer_hashes),
    }
    if schedule.get("identity") != expected:
        raise RuntimeError("A schedule identities differ from this B worker's locally reverified identities")
    if schedule.get("checkpoint_manifest") != _checkpoint_manifest(checkpoint):
        raise RuntimeError("A checkpoint artifact/shard map differs from B's read-only checkpoint")
    if schedule.get("runtime_identity_manifest") != dict(runtime_manifest):
        raise RuntimeError("A runtime identity manifest differs from B's live runtime")
    if schedule.get("tokenizer_files_sha256") != dict(tokenizer_hashes):
        raise RuntimeError("A tokenizer asset map differs from B's read-only tokenizer files")


def _setup_runtime_environment(mode: str, run_id: str, private_root: Path, graph_dir: Path,
                               expected_graph_sha: str, schedule_path: Path) -> None:
    os.environ["TRIAD_MODE"] = mode
    os.environ["TRIAD_RUN_ID"] = run_id
    os.environ["TRIAD_PRIVATE_ROOT"] = str(private_root.resolve())
    os.environ["LUMEN_MX_LOGPROB_TRIAD_EXPECTED_REGION_GRAPH_SHA256"] = expected_graph_sha
    os.environ["LUMEN_MX_LOGPROB_TRIAD_GRAPH_RECEIPT_DIR"] = str(graph_dir.resolve())
    if mode == "teacher-forced":
        adapter = _load_b_adapter()
        output_root = Path(os.environ.get(adapter.B_OUTPUT_ROOT_ENV, private_root / "b")).resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(output_root, 0o700)
        except OSError:
            pass
        os.environ[adapter.B_OUTPUT_ROOT_ENV] = str(output_root)
        os.environ[adapter.CONFIG_ENV] = str(schedule_path.resolve())
        os.environ[adapter.GRAPH_RECEIPT_DIR_ENV] = str(graph_dir.resolve())
    else:
        os.environ.pop("LUMEN_MX_LOGPROB_TRIAD_B_CONFIG", None)
    _activate_startup_dispatcher_after_setup()


def _verify_startup_dispatcher() -> None:
    if not getattr(sys, "_mx_logprob_triad_startup_dispatcher_v1", False):
        raise RuntimeError("triad sitecustomize did not install its guarded startup dispatcher")


def _activate_startup_dispatcher_after_setup() -> None:
    """Refresh the B hook only after the private schedule path is available."""
    callback = getattr(sys, "_mx_logprob_triad_startup_dispatcher_activate_v1", None)
    if not callable(callback):
        raise RuntimeError("triad sitecustomize did not expose its guarded activation callback")
    result = callback()
    if os.environ.get("TRIAD_MODE") == "teacher-forced" and result not in {
        "precision-observer-refreshed",
    }:
        raise RuntimeError(f"teacher-forced startup dispatcher returned an unexpected state: {result!r}")


def _load_tokenizer(model_path: Path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), trust_remote_code=True, local_files_only=True,
    )
    tokenizer.padding_side = "left"
    return tokenizer


def _effective_support(effective: Mapping[str, Any], model_config: Mapping[str, Any], tokenizer: Any) -> dict[str, Any]:
    padded = int(model_config.get("vocab_size", 0))
    tokenizer_size = int(len(tokenizer))
    true_vocab = effective.get("true_vocab_size", 0) or 0
    support = int(true_vocab) if int(true_vocab) > 0 else padded
    if padded <= 0 or support <= 0 or support > padded:
        raise RuntimeError("cannot establish the live native serving sampler support width")
    if int(true_vocab) != 0:
        raise RuntimeError("native main path must leave true_vocab_size disabled; use width counterfactuals offline")
    return {
        "padded_model_vocab_size": padded,
        "tokenizer_vocab_size": tokenizer_size,
        "effective_true_vocab_size": int(true_vocab),
        "native_sampler_support_width": support,
        "counterfactual_true_vocab_width": tokenizer_size,
    }


def _one_generation_output(outputs: Any):
    if not isinstance(outputs, list) or len(outputs) != 1 or not isinstance(outputs[0], dict):
        raise RuntimeError("ATOMRayServer.generate_batch must return exactly one public output")
    return outputs[0]


async def run(args: argparse.Namespace) -> dict[str, Any]:
    mode = args.mode
    helper = _load_precision_pair_driver()
    adapter = _load_b_adapter()
    output_path = Path(args.output).resolve()
    schedule_path = Path(args.schedule).resolve()
    private_root = Path(args.private_root).resolve()
    private_root.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(private_root, 0o700)
    except OSError:
        pass
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite public result {output_path}")
    if mode == "generation":
        if schedule_path.exists():
            raise FileExistsError(f"refusing to overwrite private schedule {schedule_path}")
        if schedule_path.parent != private_root:
            raise ValueError("generation schedule must be directly under --private-root")
        schedule: dict[str, Any] | None = None
        run_id = os.environ.get("TRIAD_RUN_ID") or f"triad-{output_path.stem}"
    else:
        schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
        schedule = adapter.validate_schedule(schedule)
        run_id = str(schedule["run_id"])
        if os.environ.get("TRIAD_RUN_ID") not in (None, "", run_id):
            raise RuntimeError("TRIAD_RUN_ID differs from the shared A schedule")
    if os.environ.get("TRIAD_MODE") not in (None, "", mode):
        raise RuntimeError("TRIAD_MODE environment differs from the selected driver mode")
    os.environ["TRIAD_MODE"] = mode
    os.environ["TRIAD_RUN_ID"] = run_id
    os.environ["TRIAD_PRIVATE_ROOT"] = str(private_root)
    _verify_startup_dispatcher()

    gate, identity = helper._check_environment("B1", Path(args.model), output_path)
    runtime = identity["runtime"]
    checkpoint = helper._checkpoint_hashes(identity["model_path"])
    requested_config, recipe = helper._generate_serving_config(
        gate, runtime, "mxfp4", private_root,
    )
    requested_config = dict(requested_config)
    requested_config["model"] = str(identity["model_path"])
    model_config = json.loads(identity["model_config_path"].read_text(encoding="utf-8"))

    import torch

    if int(torch.cuda.device_count()) != 1:
        raise RuntimeError("triad requires exactly one approved visible GPU")
    torch.cuda.set_device(0)
    gpu_properties = torch.cuda.get_device_properties(0)
    arch = str(getattr(gpu_properties, "gcnArchName", ""))
    if not arch.startswith("gfx950"):
        raise RuntimeError(f"triad selected a non-gfx950 device: {arch}")
    runtime_manifest = _runtime_identity_manifest(gate, identity, str(torch.__version__))
    tokenizer_hashes = tokenizer_asset_hashes(identity["model_path"])
    if schedule is not None:
        _verify_live_schedule(
            schedule, identity=identity, checkpoint=checkpoint,
            runtime_manifest=runtime_manifest, tokenizer_hashes=tokenizer_hashes,
        )
    tokenizer = _load_tokenizer(identity["model_path"])
    model_vocab = int(model_config.get("vocab_size", 0))
    eos_id = model_config.get("eos_token_id")
    if type(eos_id) is not int or eos_id < 0 or eos_id >= model_vocab:
        raise RuntimeError("Qwen3 model config must provide one in-range EOS token ID")
    if getattr(tokenizer, "eos_token_id", eos_id) != eos_id:
        raise RuntimeError("tokenizer EOS ID differs from the read-only model config")

    base_policy = _load_base_policy(helper, runtime)
    prompt_record = None
    if schedule is None:
        prompt_record = select_final_prompt(
            Path(args.dataset or DEFAULT_DATASET), seed=10086,
            tokenizer=tokenizer, base_policy=base_policy,
        )
        prompt_ids = prompt_record["prompt_token_ids"]
    else:
        prompt_ids = list(schedule["prompt_token_ids"])
        if schedule["eos_token_id"] != eos_id:
            raise RuntimeError("shared schedule EOS token differs from B tokenizer/model")

    serving_recipe = _make_serving_config(requested_config, {}, recipe)
    if schedule is not None:
        # Compare the requested recipe before launching the engine.  The
        # effective dataclass is checked after launch and then bound below.
        expected_requested = schedule["serving_config"].get("requested_engine_config")
        expected_recipe = schedule["serving_config"].get("serving_recipe")
        if expected_requested != dict(requested_config) or expected_recipe != _stable_recipe(recipe):
            # The generated YAML may carry a fresh temporary checkpoint path;
            # only remove volatile generator output hashes from this semantic
            # check.  All serving values and source pins remain byte-bound.
            if _stable_recipe(expected_recipe or {}) != _stable_recipe(recipe):
                raise RuntimeError("A and B FINAL serving recipes differ")
            if canonical_sha256(expected_requested) != canonical_sha256(dict(requested_config)):
                raise RuntimeError("A and B requested ATOM engine configs differ")

    graph_root = private_root / run_id / "graph-receipts"
    if mode == "teacher-forced":
        b_root = Path(os.environ.get(adapter.B_OUTPUT_ROOT_ENV, private_root / "b")).resolve()
        graph_root = b_root / run_id / "graph-receipts"
    graph_root.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(graph_root, 0o700)
    except OSError:
        pass
    _setup_runtime_environment(
        mode, run_id, private_root, graph_root,
        runtime_manifest.get("source_hashes", {}).get("region_graph", ""),
        schedule_path,
    )
    if not runtime_manifest.get("source_hashes", {}).get("region_graph"):
        raise RuntimeError("runtime identity does not pin atom.utils.region_graph")

    phase_path = Path(os.environ[helper.PHASE_ENV]).resolve()
    if phase_path.exists():
        raise RuntimeError("triad phase file must be fresh before the public serving run")
    phase_path.parent.mkdir(parents=True, exist_ok=True)
    _phase(phase_path, "setup")

    # A and B share this exact live public serving setup and one same-checkpoint
    # SHM refit.  The B hook remains inactive until its explicit sample phase.
    from lumenrl.engine.inference.atom_ray_server import ATOMRayServer

    server = None
    worker_inventory = None
    shutdown_ok = False
    public_result: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "status": "running",
        "mode": mode,
        "run_id": run_id,
        "schedule_sha256": canonical_sha256(schedule) if schedule is not None else None,
        "identity": {
            "checkpoint_identity_sha256": checkpoint["checkpoint_identity_sha256"],
            "model_config_sha256": identity["model_config_sha256"],
            "runtime_identity_sha256": canonical_sha256(runtime_manifest),
            "tokenizer_identity_sha256": canonical_sha256(tokenizer_hashes),
        },
        "checkpoint_manifest": _checkpoint_manifest(checkpoint),
        "runtime_identity_manifest": runtime_manifest,
        "tokenizer_files_sha256": tokenizer_hashes,
        "tokenizer_asset_manifest_schema": TOKENIZER_ASSET_MATCHER,
        "private_root": str(private_root),
        "private_artifacts": {},
        "precision_receipts": {},
        "graph_receipt": {},
        "cleanup": {"server_shutdown": False},
    }
    try:
        engine_kwargs = dict(requested_config)
        server = ATOMRayServer(
            model_name=str(identity["model_path"]), engine_kwargs=engine_kwargs,
            replica_rank=0, base_seed=10086,
        )
        _phase(phase_path, "engine_startup")
        if not await server.launch():
            raise RuntimeError("ATOMRayServer.launch returned false")
        expected_arm = os.environ.get("NATIVE_MXFP4_FIXED_WORKLOAD_ARM", "B1")
        startup_events = helper._read_events(Path(identity["events_path"]))
        worker_inventory = _worker_startup_inventory(startup_events, expected_arm=expected_arm)
        effective = gate._effective_engine_config(server.engine)
        vocab_size = _validate_live_route(helper, effective, recipe)
        if vocab_size and vocab_size != model_vocab:
            raise RuntimeError("effective ATOM vocab_size differs from the read-only checkpoint config")
        support_receipt = _effective_support(effective, model_config, tokenizer)
        serving_config = _make_serving_config(
            requested_config, effective, recipe, worker_inventory=worker_inventory,
        )
        serving_config["vocab_support"] = support_receipt
        if schedule is not None and _serving_config_semantic_sha256(serving_config) != schedule.get("serving_config_semantic_sha256"):
            raise RuntimeError("live effective serving config semantic hash differs from A schedule")

        eos_values = model_config.get("eos_token_id")
        excluded = {int(eos_values)} if isinstance(eos_values, int) else {int(value) for value in eos_values or []}
        bos = model_config.get("bos_token_id")
        if isinstance(bos, int):
            excluded.add(bos)
        short_prompt = helper._deterministic_tokens(model_vocab, seed=0xD1A600, count=128, excluded=excluded)
        sampling_short = {"max_tokens": 2, "do_sample": False, "seed": 10086, "ignore_eos": True}

        _phase(phase_path, "refit_pre")
        pre = await server.generate(short_prompt, dict(sampling_short), request_id=f"{run_id}-refit-pre")
        pre_tokens = helper._tokens_from_output(pre, 2, "pre-refit short request")
        bucket_mb = int(recipe["public_weight_sync_bucket_size_mb"])
        refit_started_ns = time.time_ns()
        server.engine.load_weights(
            gate._load_safetensors(identity["model_path"]),
            bucket_size_mb=bucket_mb, num_gpus=1, mode="shm",
        )
        torch.cuda.synchronize()
        refit_finished_ns = time.time_ns()
        _phase(phase_path, "refit_post")
        post = await server.generate(short_prompt, dict(sampling_short), request_id=f"{run_id}-refit-post")
        post_tokens = helper._tokens_from_output(post, 2, "post-refit short request")
        if helper.token_ids_sha256(pre_tokens) != helper.token_ids_sha256(post_tokens):
            raise RuntimeError("same-checkpoint public SHM refit changed the short-request token sequence")

        request = {
            "max_tokens": 256,
            "temperature": 1.0,
            "top_k": -1,
            "top_p": 1.0,
            "logprobs": 0,
            "seed": 10086,
            "ignore_eos": False,
        }
        sample_start_ns = time.time_ns()
        if mode == "generation":
            _phase(phase_path, "generation_sample")
        else:
            _phase(phase_path, "teacher_forced")
        outputs = await server.generate_batch([list(prompt_ids)], dict(request))
        sample_end_ns = time.time_ns()
        output = _one_generation_output(outputs)

        if mode == "generation":
            generated = validated_generation(
                output, prompt_ids, vocab_size=model_vocab, eos_id=eos_id,
            )
            schedule_value = _private_schedule(
                run_id=run_id, private_root=private_root, identity=identity,
                checkpoint=checkpoint, runtime_manifest=runtime_manifest,
                tokenizer_hashes=tokenizer_hashes, serving_config=serving_config,
                prompt_record=prompt_record, generated=generated,
                eos_token_id=eos_id,
            )
            adapter.validate_schedule(schedule_value)
            write_json_atomic(schedule_path, schedule_value, refuse_existing=True)
            public_result["schedule_sha256"] = canonical_sha256(schedule_value)
            public_result["private_artifacts"]["schedule"] = {
                "path": str(schedule_path), "sha256": sha256_file(schedule_path),
                "prompt_token_ids_sha256": schedule_value["prompt_token_ids_sha256"],
                "response_token_ids_sha256": schedule_value["response_token_ids_sha256"],
                "response_token_count": len(generated["response_token_ids"]),
                "stop_reason": generated["stop_reason"],
            }
        else:
            target = schedule["response_token_ids"]
            if output.get("prompt_token_ids") != prompt_ids or output.get("token_ids") != target:
                raise RuntimeError("B public ATOM output differs from the teacher-forced A token schedule")
            b_receipt_path = Path(os.environ[adapter.B_OUTPUT_ROOT_ENV]) / run_id / "b.receipt.json"
            if not b_receipt_path.is_file():
                raise RuntimeError("B worker did not emit its private teacher-forced logits receipt")
            b_receipt = json.loads(b_receipt_path.read_text(encoding="utf-8"))
            if b_receipt.get("status") != "complete" or b_receipt.get("run_id") != run_id:
                raise RuntimeError("B worker receipt is incomplete or bound to a different run")
            public_result["private_artifacts"]["b_receipt"] = {
                "path": str(b_receipt_path), "sha256": sha256_file(b_receipt_path),
                "sampler_input_logits_path": str(b_receipt_path.with_name("b.sampler-input-logits.npy")),
                "sampler_input_logits_sha256": b_receipt.get("logits_sha256"),
                "sampler_support": b_receipt.get("sampler_support"),
            }
            public_result["graph_receipt"]["b_observer"] = b_receipt.get("graph_observation")

        public_result["serving_config_sha256"] = _serving_config_sha256(serving_config)
        public_result["serving_config_semantic_sha256"] = _serving_config_semantic_sha256(serving_config)
        public_result["serving_config"] = serving_config
        public_result["vocab_support"] = support_receipt
        public_result["public_refit"] = {
            "method": "AsyncLLMEngine.load_weights(mode='shm')",
            "bucket_size_mb": bucket_mb,
            "source": "same read-only checkpoint safetensors",
            "status": "returned_successfully",
            "started_unix_ns": refit_started_ns,
            "finished_unix_ns": refit_finished_ns,
            "short_request_pre_sha256": helper.token_ids_sha256(pre_tokens),
            "short_request_post_sha256": helper.token_ids_sha256(post_tokens),
            "short_request_hashes_match": True,
        }
        public_result["sample_window"] = {
            "started_unix_ns": sample_start_ns,
            "finished_unix_ns": sample_end_ns,
            "request": request,
            "response_token_count": len(schedule["response_token_ids"] if schedule is not None else generated["response_token_ids"]),
        }
    except BaseException as exc:
        public_result["status"] = "failed"
        public_result["error_type"] = type(exc).__name__
    finally:
        if server is not None and server.engine is not None:
            engine = server.engine
            shutdown = getattr(engine, "shutdown", None)
            if not callable(shutdown):
                shutdown = getattr(engine, "close", None)
            try:
                if not callable(shutdown):
                    raise RuntimeError("AsyncLLMEngine exposes neither shutdown() nor close()")
                closed = shutdown()
                if hasattr(closed, "__await__"):
                    await closed
                shutdown_ok = True
            except BaseException as exc:
                public_result["cleanup"]["shutdown_error_type"] = type(exc).__name__
            finally:
                server.engine = None
        else:
            shutdown_ok = True
        public_result["cleanup"]["server_shutdown"] = shutdown_ok
        if not shutdown_ok:
            public_result["status"] = "failed"

    if not shutdown_ok:
        public_result["error_type"] = public_result.get("error_type", "ServerShutdownError")
        public_result["status"] = "failed"
    if public_result.get("status") == "failed":
        public_result["cleanup"]["server_shutdown"] = shutdown_ok
        return public_result

    events = helper._read_events(Path(identity["events_path"]))
    try:
        final_inventory, sync_event = helper._worker_events(events)
        triad_precision.validate_worker_receipts(
            final_inventory,
            {
                "status": "complete",
                "load_weights_calls": 1,
                "worker_update_completions": sync_event.get("worker_update_completions"),
                "updated_parameter_count": sync_event.get("updated_parameter_count"),
                "transport_method": sync_event.get("transport_method"),
                "bucket_update_counts": sync_event.get("bucket_update_counts"),
                "worker_rank": sync_event.get("rank"),
                "worker_pid": sync_event.get("pid"),
            },
            precision="mxfp4",
            expected_arm=os.environ.get("NATIVE_MXFP4_FIXED_WORKLOAD_ARM", "B1"),
        )
        if triad_precision.worker_inventory_semantics(final_inventory) != triad_precision.worker_inventory_semantics(worker_inventory):
            raise RuntimeError("worker precision inventory changed after engine startup")
        public_result["precision_receipts"] = {
            "worker_inventory": final_inventory,
            "weight_sync": {
                "status": "complete",
                "load_weights_calls": 1,
                "worker_update_completions": sync_event.get("worker_update_completions"),
                "updated_parameter_count": int(sync_event.get("updated_parameter_count", 0)),
                "transport_method": sync_event.get("transport_method"),
                "bucket_update_counts": sync_event.get("bucket_update_counts"),
                "worker_rank": sync_event.get("rank"),
                "worker_pid": sync_event.get("pid"),
            },
            "selected_gpu": {
                "uuid": identity["gpu_map"]["unique_id"],
                "pci": identity["gpu_map"]["pci"],
                "render": identity["gpu_map"]["render"],
                "arch": arch,
            },
            "model_source_receipt": identity["model_source_receipt"],
        }
    except Exception as exc:
        raise RuntimeError(f"native precision/refit receipts failed validation: {type(exc).__name__}") from exc

    try:
        graph_rows = adapter.read_graph_receipts(graph_root, run_id=run_id)
        replay_rows = [
            row for row in graph_rows
            if row.get("event") == "graph_replay_success"
            and sample_start_ns <= int(row.get("time_ns", 0)) <= sample_end_ns
            and row.get("segments", 0) > 0
        ]
        expected_replays = max(0, public_result["sample_window"]["response_token_count"] - 1)
        if expected_replays <= 0 or len(replay_rows) < expected_replays:
            raise RuntimeError("native ReqGraph evidence lacks a successful batch-one replay for each decode segment")
        public_result["graph_receipt"]["sample_window"] = {
            "schema": "mx-logprob-triad-native-reqgraph-event-v1",
            "run_id": run_id,
            "batch_one_request_key": [1, 0],
            "graph_replay_count": len(replay_rows),
            "expected_decode_replays": expected_replays,
            "segments_by_replay": [int(row["segments"]) for row in replay_rows],
            "graph_source_sha256": sorted({row["graph_source_sha256"] for row in replay_rows}),
            "receipt_files_sha256": {
                path.name: sha256_file(path) for path in sorted(graph_root.glob("worker-*.jsonl"))
            },
        }
    except Exception as exc:
        public_result["status"] = "failed"
        public_result["error_type"] = type(exc).__name__
        public_result["cleanup"]["server_shutdown"] = shutdown_ok
        return public_result
    public_result["cleanup"]["server_shutdown"] = shutdown_ok
    public_result["status"] = "complete"
    return public_result


def _stable_recipe(recipe: Mapping[str, Any]) -> dict[str, Any]:
    volatile = {"generated_config_sha256", "generator_stdout_sha256", "diagnostic_deltas"}
    return {key: value for key, value in recipe.items() if key not in volatile}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("generation", "teacher-forced"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--schedule", required=True)
    parser.add_argument("--private-root", required=True)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_path = Path(args.output).resolve()
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "status": "failed",
        "mode": args.mode,
        "cleanup": {"server_shutdown": False},
    }
    try:
        result = asyncio.run(run(args))
    except BaseException as exc:
        result.update({
            "status": "failed",
            "error_type": type(exc).__name__,
            "error_summary": str(exc)[:1000],
        })
    try:
        write_json_atomic(output_path, result)
    except OSError:
        pass
    if result.get("status") != "complete":
        return 1
    print(json.dumps({
        "schema": result["schema"], "status": result["status"], "mode": result["mode"],
        "run_id": result.get("run_id"), "schedule_sha256": result.get("schedule_sha256"),
        "output": str(output_path),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

