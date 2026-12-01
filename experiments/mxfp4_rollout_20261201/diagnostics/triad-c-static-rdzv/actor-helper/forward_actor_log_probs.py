#!/usr/bin/env python3
"""Run one no-update Lumen actor forward on a private fixed G-group."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from collections import Counter
import inspect
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.link(tmp, path)
        tmp.unlink()
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _load_config(path: Path, OmegaConf: Any, data_root: str) -> tuple[dict[str, Any], bytes]:
    os.environ["DATA_ROOT"] = data_root
    raw = path.read_bytes()
    cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(cfg, dict):
        raise TypeError("resolved config must be a mapping")
    return cfg, raw


def _validate_inputs(torch: Any, cfg: dict[str, Any], config_raw: bytes, batch_path: Path,
                     arm: str, data_root: str, model_path: str, one_gpu: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = torch.load(batch_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("batch"), dict):
        raise TypeError("selected input is not an mxfp4-loss-replay batch snapshot")
    batch = payload["batch"]
    tensors = batch.get("tensors")
    meta = batch.get("meta")
    if not isinstance(tensors, dict) or not isinstance(meta, dict):
        raise TypeError("selected snapshot lacks tensors/meta mappings")
    required = {
        "input_ids", "attention_mask", "old_log_probs", "response_mask", "advantages",
        "dapo_sample_mask", "rollout_log_probs", "rollout_is_weights", "rewards",
    }
    missing = sorted(required - tensors.keys())
    if missing:
        raise KeyError(f"selected input is missing fields: {missing}")
    if "actor_new_log_probs" in tensors:
        raise ValueError("input already has actor_new_log_probs; refusing stale-result reuse")
    ids = tensors["input_ids"]
    attention = tensors["attention_mask"]
    response = tensors["response_mask"]
    if not all(torch.is_tensor(x) for x in (ids, attention, response)):
        raise TypeError("input_ids and masks must be tensors")
    if ids.ndim != 2 or attention.shape != ids.shape or response.ndim != 2:
        raise ValueError("selected input tensor shapes are incompatible")
    if int(ids.shape[0]) != 16:
        raise ValueError(f"expected one complete G=16 group; got {ids.shape[0]} rows")
    if response.shape != (ids.shape[0], ids.shape[1] - 1):
        raise ValueError("response_mask must have exact shape [B,S-1]")
    if not bool(((attention == 0) | (attention == 1)).all()):
        raise ValueError("attention_mask must be binary")
    if not bool(((response == 0) | (response == 1)).all()):
        raise ValueError("response_mask must be binary")
    active = attention.bool()
    if not bool(active.any(dim=1).all()) or bool((active.cumsum(dim=1).gt(0) & ~active).any()):
        raise ValueError("attention_mask must be nonempty contiguous left-padded 0*1*")
    if bool((response.bool() & ~active[:, 1:]).any()):
        raise ValueError("response_mask includes positions outside shifted active attention")
    response_count = int(response.gt(0).sum())
    recorded_count = int(meta.get("selected_group_response_tokens", meta.get("batch_num_tokens", 0)))
    if response_count <= 0 or response_count != recorded_count:
        raise ValueError(f"selected response token count mismatch: tensor={response_count} metadata={recorded_count}")
    for key in ("input_ids", "attention_mask", "old_log_probs", "response_mask", "advantages",
                "dapo_sample_mask", "rollout_log_probs", "rollout_is_weights", "rewards"):
        if not torch.is_tensor(tensors[key]):
            raise TypeError(f"{key} must be a tensor")

    policy = cfg.get("policy") or {}
    quant = cfg.get("quantization") or {}
    training_quant = quant.get("training") or {}
    rollout_quant = quant.get("rollout") or {}
    if model_path:
        policy["model_name"] = model_path
    model_name = str(policy.get("model_name", ""))
    if not model_name or not Path(model_name).is_dir():
        raise ValueError(f"model path is unavailable: {model_name!r}")
    if str(policy.get("training_backend", "")).lower() not in ("fsdp", "fsdp2"):
        raise ValueError("diagnostic currently requires the Lumen FSDP2 backend")
    mxfp4_flag = bool(training_quant.get("mxfp4", False))
    rollout_precision = str(rollout_quant.get("precision", ""))
    if arm == "mxfp4" and not mxfp4_flag:
        raise ValueError("MXFP4 arm config does not enable quantization.training.mxfp4")
    if arm == "bf16" and mxfp4_flag:
        raise ValueError("BF16 arm config unexpectedly enables quantization.training.mxfp4")
    if arm == "mxfp4" and rollout_precision != "mxfp4":
        raise ValueError(f"MXFP4 arm config rollout.precision must be mxfp4, got {rollout_precision!r}")
    if arm == "bf16" and rollout_precision != "bf16":
        raise ValueError(f"BF16 arm config rollout.precision must be bf16, got {rollout_precision!r}")
    if int(cfg.get("cluster", {}).get("gpus_per_node", 1)) < 1:
        raise ValueError("config must specify at least one GPU")
    if one_gpu and int(cfg.get("cluster", {}).get("gpus_per_node", 1)) != 1:
        # Worker initialization only depends on backend/model/quant/optimizer fields.
        # The runner intentionally masks the unused seven GPUs.
        cfg["cluster"]["gpus_per_node"] = 1
        if isinstance(cfg.get("controller"), dict):
            actor_cfg = cfg["controller"].get("ray", {}).get("actor", {})
            if isinstance(actor_cfg, dict) and "num_workers" in actor_cfg:
                actor_cfg["num_workers"] = 1
    safe = {
        "arm": arm,
        "config_sha256": hashlib.sha256(config_raw).hexdigest(),
        "batch_sha256": sha256_file(batch_path),
        "batch_rows": int(ids.shape[0]),
        "response_tokens": response_count,
        "sequence_width": int(ids.shape[1]),
        "model_path": model_name,
        "training_mxfp4_enabled": mxfp4_flag,
        "rollout_precision": rollout_precision,
        "optimizer_step_will_run": False,
        "actor_method": "LumenActorWorker.compute_log_probs",
        "actor_init_forward_only": False,
        "single_visible_gpu": one_gpu,
        "data_root": data_root,
    }
    return payload, safe


def source_receipt(modules: list[Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for module in modules:
        file = getattr(module, "__file__", None)
        if file and Path(file).is_file():
            result[str(getattr(module, "__name__", Path(file).name))] = sha256_file(Path(file))
    return result


def install_mxfp4_gemm_receipt() -> tuple[Any, dict[str, Any]]:
    """Count actual calls to the Lumen MXFP4 public AITER GEMM binding."""
    import importlib
    # The frozen Lumen runtime imports this symbol inside _gemm_mxfp4_aiter.
    # Wrap its actual defining module before that lazy import executes.
    linear_module = importlib.import_module("aiter.ops.triton.gemm.basic.gemm_afp4wfp4")

    original = getattr(linear_module, "gemm_afp4wfp4", None)
    if not callable(original):
        raise RuntimeError("Lumen MXFP4 public GEMM binding gemm_afp4wfp4 is unavailable")
    source_path = inspect.getsourcefile(inspect.unwrap(original)) or getattr(linear_module, "__file__", None)
    if not source_path or not Path(source_path).is_file():
        raise RuntimeError("cannot identify source for the MXFP4 public GEMM binding")
    import importlib
    original_impl = inspect.unwrap(original)
    if not original_impl.__module__.startswith("aiter."):
        raise RuntimeError("Lumen GEMM binding is not an AITER public implementation")
    canonical = inspect.unwrap(getattr(importlib.import_module(original_impl.__module__), original_impl.__name__))
    source_resolved = Path(source_path).resolve()
    image_roots = (Path('/app/aiter-test'), Path('/usr/local/lib/python3.12/dist-packages/aiter'))
    if original_impl is not canonical or not any(source_resolved.is_relative_to(p) for p in image_roots):
        raise RuntimeError("Lumen GEMM binding differs from canonical fixed-image AITER implementation")
    counts: dict[str, Any] = {"attempts": 0, "returns": 0, "exceptions": 0, "shape_signatures": {}}

    def counted(*args: Any, **kwargs: Any) -> Any:
        counts["attempts"] += 1
        if len(args) >= 2 and hasattr(args[0], "shape") and hasattr(args[1], "shape"):
            signature = f"x={tuple(args[0].shape)};w={tuple(args[1].shape)}"
        else:
            signature = "shape_unavailable"
        signatures = counts["shape_signatures"]
        signatures[signature] = signatures.get(signature, 0) + 1
        try:
            result = original(*args, **kwargs)
        except BaseException:
            counts["exceptions"] += 1
            raise
        counts["returns"] += 1
        return result

    counted.__name__ = getattr(original, "__name__", "gemm_afp4wfp4")
    counted.__qualname__ = getattr(original, "__qualname__", counted.__name__)
    counted.__module__ = getattr(original, "__module__", "lumen.ops.quantize.linear")
    linear_module.gemm_afp4wfp4 = counted
    identity = {
        "module": getattr(original, "__module__", None),
        "qualname": getattr(original, "__qualname__", None),
        "source_path": str(source_path),
        "source_sha256": sha256_file(Path(source_path)),
        "canonical_aiter_function_identity_verified": True,
        "count_scope": "actual Lumen MXFP4 actor-forward public gemm_afp4wfp4 attempts, returns and Python exceptions",
        "wrapper_installed_before_model_initialization": True,
    }
    return (linear_module, original), {"counts": counts, "identity": identity}


def module_class_counts(module: Any) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for submodule in module.modules():
        cls = type(submodule)
        counts[f"{cls.__module__}.{cls.__qualname__}"] += 1
    return dict(sorted(counts.items()))


def run_preflight(args: argparse.Namespace) -> int:
    import torch
    from omegaconf import OmegaConf

    config, raw = _load_config(args.config, OmegaConf, args.data_root)
    payload, safe = _validate_inputs(torch, config, raw, args.batch, args.arm, args.data_root, args.model_path, one_gpu=True)
    # Verify the imported target worker and protocol definitions while remaining
    # CPU-only; the GPU path must use these same modules after the KFD gate.
    from lumenrl.workers.actor_worker import LumenActorWorker
    from lumenrl.core.protocol import DataProto
    import lumenrl.workers.actor_worker as actor_module
    import lumenrl.engine.training.fsdp_engine as fsdp_module
    import lumenrl.engine.training.fsdp_backend as backend_module
    import lumenrl.engine.training.packing as packing_module
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preflight unexpectedly initialized HIP/CUDA")
    # The image's AITER imports query the GPU architecture. Validate and wrap
    # that binding in run_forward after fresh KFD, before model initialization.
    del payload
    print(json.dumps({
        "status": "cpu_preflight_pass", **safe, "cuda_initialized": False,
        "actor_worker_class": f"{LumenActorWorker.__module__}.{LumenActorWorker.__qualname__}",
        "dataproto_class": f"{DataProto.__module__}.{DataProto.__qualname__}",
        "source_modules_sha256": source_receipt([actor_module, fsdp_module, backend_module, packing_module]),
    }, sort_keys=True))
    return 0


def run_forward(args: argparse.Namespace) -> int:
    import torch
    import torch.distributed as dist
    from omegaconf import OmegaConf
    from datetime import timedelta

    config, raw = _load_config(args.config, OmegaConf, args.data_root)
    payload, safe = _validate_inputs(torch, config, raw, args.batch, args.arm, args.data_root, args.model_path, one_gpu=True)
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != 1 or rank != 0 or local_rank != 0:
        raise RuntimeError(f"expected exactly one process on GPU0; got rank={rank}, local_rank={local_rank}, world={world}")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"runner must expose exactly one GPU; visible device count={torch.cuda.device_count()}")
    torch.cuda.set_device(0)
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=args.timeout_minutes))
    try:
        # Import after device and process group are ready; this is the actual
        # worker implementation mounted in the target Lumen-RL checkout.
        gemm_receipt_pair = None
        gemm_receipt = None
        if args.arm == "mxfp4":
            gemm_receipt_pair, gemm_receipt = install_mxfp4_gemm_receipt()
        from lumenrl.workers.actor_worker import LumenActorWorker
        from lumenrl.core.protocol import DataProto
        import lumenrl.workers.actor_worker as actor_module
        import lumenrl.engine.training.fsdp_engine as fsdp_module
        import lumenrl.engine.training.fsdp_backend as backend_module
        import lumenrl.engine.training.packing as packing_module

        worker = LumenActorWorker(rank=rank, world_size=world, config=config)
        # MXFP4 rejects forward_only=True; initialize normally and never call
        # train_step/update_policy, so parameters and optimizer state are not updated.
        worker.init_model(forward_only=False)
        model_classes = module_class_counts(worker._engine.module)
        tensors = payload["batch"]["tensors"]
        batch = DataProto(tensors=tensors, meta=payload["batch"]["meta"])
        started = time.monotonic()
        result = worker.compute_log_probs(batch)
        torch.cuda.synchronize(0)
        elapsed = time.monotonic() - started
        if gemm_receipt is not None:
            linear_module, original_gemm = gemm_receipt_pair
            linear_module.gemm_afp4wfp4 = original_gemm
            gemm_counts = gemm_receipt["counts"]
            if gemm_counts["attempts"] <= 0 or gemm_counts["returns"] <= 0 or gemm_counts["exceptions"]:
                raise RuntimeError(f"MXFP4 actor forward did not prove successful public GEMM dispatch: {gemm_counts}")
        else:
            gemm_counts = None
        result_tensors = result.tensors if hasattr(result, "tensors") else result
        log_probs = result_tensors.get("log_probs")
        if not torch.is_tensor(log_probs):
            raise TypeError("compute_log_probs returned no log_probs tensor")
        expected_log_probs_shape = (int(tensors["input_ids"].shape[0]), int(tensors["input_ids"].shape[1]) - 1)
        if tuple(log_probs.shape) != expected_log_probs_shape:
            raise ValueError(
                f"compute_log_probs returned shape {tuple(log_probs.shape)}, expected exact [B,S-1]={expected_log_probs_shape}"
            )
        returned_ids = result_tensors.get("input_ids")
        returned_input_ids_identity = "not_returned; original source batch tensors and row order retained"
        if returned_ids is not None:
            if not torch.is_tensor(returned_ids) or tuple(returned_ids.shape) != tuple(tensors["input_ids"].shape):
                raise ValueError("compute_log_probs returned incompatible input_ids")
            if not torch.equal(returned_ids.detach().cpu(), tensors["input_ids"].detach().cpu()):
                raise ValueError("compute_log_probs changed row identity/order or input token values")
            returned_input_ids_identity = "verified_equal"
        response = tensors["response_mask"].to(dtype=torch.bool)
        response_lp = log_probs.detach().float().cpu()[response.cpu()]
        if response_lp.numel() != safe["response_tokens"] or not torch.isfinite(response_lp).all():
            raise ValueError("actor forward returned a nonfinite/misaligned sampled response log-prob")
        actor_new = log_probs.detach().to(device="cpu", dtype=torch.float32).contiguous()

        out_tensors = dict(tensors)
        out_tensors["actor_new_log_probs"] = actor_new
        out_batch = {"tensors": out_tensors, "ragged": {}, "meta": dict(payload["batch"]["meta"])}
        output_payload = {
            "schema_version": 1,
            "rank": 0,
            "sequence": int(payload.get("sequence", 0)),
            "capture_site": "private_fixed_group_actor_forward",
            "batch": out_batch,
            "provenance": {
                **safe,
                "forward_elapsed_seconds": elapsed,
                "model_weight_source": "configured_base_model_before_any_optimizer_step",
                "optimizer_step_applied": False,
                "engine_initialized_with_forward_only": False,
                "data_parallel_world_size": 1,
                "returned_input_ids_identity": returned_input_ids_identity,
                "model_module_class_counts": model_classes,
                "mxfp4_gemm_dispatch_receipt": gemm_receipt,
                "source_modules_sha256": source_receipt([actor_module, fsdp_module, backend_module, packing_module]),
            },
        }
        output = args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            torch.save(output_payload, tmp)
            os.chmod(tmp, 0o600)
            os.link(tmp, output)
            tmp.unlink()
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        receipt = {
            "schema": "mxfp4-fixed-group-actor-forward/v1",
            "status": "forward_passed",
            **safe,
            "forward_elapsed_seconds": elapsed,
            "output_snapshot_sha256": sha256_file(output),
            "sampled_log_probs_finite": True,
            "sampled_log_prob_count": int(response_lp.numel()),
            "optimizer_step_applied": False,
            "optimizer_step_count": 0,
            "returned_input_ids_identity": returned_input_ids_identity,
            "source_modules_sha256": output_payload["provenance"]["source_modules_sha256"],
            "model_module_class_counts": model_classes,
            "mxfp4_gemm_dispatch_receipt": gemm_receipt,
        }
        _atomic_json(args.receipt, receipt)
        worker._engine = None
        return 0
    finally:
        torch.cuda.synchronize(0)
        dist.destroy_process_group()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("bf16", "mxfp4"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--model-path", required=True, help="mounted local base model directory shared by both arms")
    parser.add_argument("--timeout-minutes", type=int, default=20)
    parser.add_argument("--cpu-preflight", action="store_true")
    args = parser.parse_args()
    if args.timeout_minutes <= 0:
        raise ValueError("timeout-minutes must be positive")
    if args.cpu_preflight:
        return run_preflight(args)
    return run_forward(args)


if __name__ == "__main__":
    raise SystemExit(main())
